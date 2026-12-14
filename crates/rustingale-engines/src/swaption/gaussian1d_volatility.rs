//! The smiles a Gaussian one-factor model implies
//! (`ql/termstructures/volatility/gaussian1dsmilesection.{hpp,cpp}` and
//! `ql/termstructures/volatility/swaption/gaussian1dswaptionvolatility.{hpp,cpp}`).

use std::sync::{Arc, PoisonError, RwLock};

use rustingale_core::{OptionType, QL_MAX_REAL, QlError, Rate, Real, Result, Time, Volatility};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex, SwapIndex};
use rustingale_instruments::{CapFloorType, PricingEngine, SwapType};
use rustingale_math::interpolations::Extrapolator;
use rustingale_models::{Gaussian1dCapFloorPricer, Gaussian1dModel, Gaussian1dSwaptionPricer};
use rustingale_termstructures::{
    SmileSection, SwaptionVolatilityStructure, TermStructure, TermStructureHeader,
    VolatilityTermStructure, black_formula_implied_std_dev, date_from_time,
};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Period, TimeUnit};

use super::{Gaussian1dSwaptionEngine, MakeSwaption};
use crate::capfloor::{Gaussian1dCapFloorEngine, MakeCapFloor};

/// What the options of a smile are on, and the engine pricing them.
enum Underlying<M> {
    Swap(Arc<SwapIndex>, Arc<Gaussian1dSwaptionEngine<M>>),
    Ibor(Arc<IborIndex>, Arc<Gaussian1dCapFloorEngine<M>>),
}

/// The log-normal smile of a swap or Ibor rate in a Gaussian one-factor
/// model (`QuantLib::Gaussian1dSmileSection`).
///
/// Curves attached to the index adjust the model's own; without them the
/// model's is used. Where no volatility gives the model's price, asking for
/// it is an error; C++ returns zero.
///
/// C++ cannot build a section on an Ibor index: it asks for the
/// at-the-money strike of a cap without the engine that takes. It would
/// also start the caplet on the fixing date rather than on the value date.
pub struct Gaussian1dSmileSection<M> {
    underlying: Underlying<M>,
    fixing_date: Date,
    reference_date: Date,
    exercise_time: Time,
    day_counter: DayCounter,
    atm: Rate,
    annuity: Real,
}

impl<M> std::fmt::Debug for Gaussian1dSmileSection<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gaussian1dSmileSection")
            .field("fixing_date", &self.fixing_date)
            .field("atm", &self.atm)
            .field("annuity", &self.annuity)
            .finish_non_exhaustive()
    }
}

impl<M: Gaussian1dModel + 'static> Gaussian1dSmileSection<M> {
    fn with_underlying(
        underlying: Underlying<M>,
        fixing_date: Date,
        reference_date: Date,
        day_counter: DayCounter,
        atm: Rate,
        annuity: Real,
    ) -> Self {
        Self {
            underlying,
            fixing_date,
            reference_date,
            exercise_time: day_counter.year_fraction(reference_date, fixing_date),
            day_counter,
            atm,
            annuity,
        }
    }

    /// The smile of the swap rate fixing on `fixing_date`, priced with
    /// `engine` or with C++'s default settings.
    ///
    /// # Errors
    /// Returns an error if the model cannot give the forward swap rate.
    pub fn on_swap_rate(
        fixing_date: Date,
        index: Arc<SwapIndex>,
        model: &Arc<RwLock<M>>,
        day_counter: DayCounter,
        engine: Option<Arc<Gaussian1dSwaptionEngine<M>>>,
    ) -> Result<Self> {
        let (reference_date, atm, annuity) = {
            let model = model
                .read()
                .map_err(|_| QlError::InvalidOperation("model lock poisoned".into()))?;
            (
                model.term_structure().reference_date(),
                model.swap_rate(fixing_date, None, 0.0, &index, false)?,
                model.swap_annuity(fixing_date, None, 0.0, &index)?,
            )
        };
        let engine = engine.unwrap_or_else(|| {
            let discount_curve = index.discounting_term_structure().cloned();
            let pricer = Gaussian1dSwaptionPricer::with_params(
                Arc::clone(model),
                64,
                7.0,
                true,
                false,
                discount_curve,
            );
            Arc::new(Gaussian1dSwaptionEngine::new(pricer, reference_date))
        });
        Ok(Self::with_underlying(
            Underlying::Swap(index, engine),
            fixing_date,
            reference_date,
            day_counter,
            atm,
            annuity,
        ))
    }

    /// The smile of the Ibor rate fixing on `fixing_date`, priced with
    /// `engine` or with C++'s default settings.
    ///
    /// # Errors
    /// Returns an error if the model cannot give the forward rate.
    pub fn on_ibor_rate(
        fixing_date: Date,
        index: Arc<IborIndex>,
        model: &Arc<RwLock<M>>,
        day_counter: DayCounter,
        engine: Option<Arc<Gaussian1dCapFloorEngine<M>>>,
    ) -> Result<Self> {
        let start = index.value_date(fixing_date)?;
        let end = index.maturity_date(start)?;
        let (reference_date, atm, discount, index) = {
            let model = model
                .read()
                .map_err(|_| QlError::InvalidOperation("model lock poisoned".into()))?;
            let curve = model.term_structure();
            let index = if index.forwarding_term_structure().is_some() {
                index
            } else {
                Arc::new(index.clone_with_forwarding(Some(Arc::clone(curve))))
            };
            (
                curve.reference_date(),
                model.forward_rate(fixing_date, None, 0.0, &index)?,
                model.zerobond_date(end, None, 0.0, None)?,
                index,
            )
        };
        let annuity = index.day_counter().year_fraction(start, end) * discount;
        let engine = engine.unwrap_or_else(|| {
            let pricer = Gaussian1dCapFloorPricer::new(Arc::clone(model));
            Arc::new(Gaussian1dCapFloorEngine::new(pricer, reference_date))
        });
        Ok(Self::with_underlying(
            Underlying::Ibor(index, engine),
            fixing_date,
            reference_date,
            day_counter,
            atm,
            annuity,
        ))
    }

    /// The model's price of the option.
    fn model_price(&self, strike: Rate, option_type: OptionType) -> Result<Real> {
        match &self.underlying {
            Underlying::Swap(index, engine) => {
                let swaption = MakeSwaption::from_fixing_date(
                    Arc::clone(index),
                    self.fixing_date,
                    Some(strike),
                    self.reference_date,
                )
                .with_underlying_type(match option_type {
                    OptionType::Call => SwapType::Payer,
                    OptionType::Put => SwapType::Receiver,
                })
                .build()?;
                Ok(engine.calculate(&swaption)?.value)
            }
            Underlying::Ibor(index, engine) => {
                let kind = match option_type {
                    OptionType::Call => CapFloorType::Cap,
                    OptionType::Put => CapFloorType::Floor,
                };
                let caplet =
                    MakeCapFloor::new(kind, index.tenor(), Arc::clone(index), self.reference_date)
                        .with_strike(strike)
                        .with_effective_date(index.value_date(self.fixing_date)?, false)
                        .build()?;
                Ok(engine.calculate(&caplet)?.value)
            }
        }
    }
}

impl<M: Gaussian1dModel + 'static> SmileSection for Gaussian1dSmileSection<M> {
    /// Zero, the volatilities being log-normal.
    fn min_strike(&self) -> Rate {
        0.0
    }

    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }

    fn atm_level(&self) -> Option<Real> {
        Some(self.atm)
    }

    fn exercise_date(&self) -> Option<Date> {
        Some(self.fixing_date)
    }

    fn reference_date(&self) -> Option<Date> {
        Some(self.reference_date)
    }

    fn exercise_time(&self) -> Time {
        self.exercise_time
    }

    fn day_counter(&self) -> &DayCounter {
        &self.day_counter
    }

    fn option_price(&self, strike: Rate, option_type: OptionType, discount: Real) -> Result<Real> {
        Ok(self.model_price(strike, option_type)? / self.annuity * discount)
    }

    fn volatility_impl(&self, strike: Rate) -> Result<Volatility> {
        let option_type = if strike >= self.atm {
            OptionType::Call
        } else {
            OptionType::Put
        };
        let price = self.option_price(strike, option_type, 1.0)?;
        let std_dev = black_formula_implied_std_dev(
            option_type,
            strike,
            self.atm,
            price,
            1.0,
            0.0,
            None,
            1.0e-6,
            100,
        )?;
        Ok(std_dev / self.exercise_time.sqrt())
    }
}

/// The log-normal swaption volatilities of a Gaussian one-factor model
/// (`QuantLib::Gaussian1dSwaptionVolatility`).
pub struct Gaussian1dSwaptionVolatility<M> {
    header: TermStructureHeader,
    convention: BusinessDayConvention,
    index: Arc<SwapIndex>,
    model: Arc<RwLock<M>>,
    engine: Option<Arc<Gaussian1dSwaptionEngine<M>>>,
}

impl<M> std::fmt::Debug for Gaussian1dSwaptionVolatility<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gaussian1dSwaptionVolatility")
            .field("header", &self.header)
            .field("convention", &self.convention)
            .field("index", &self.index)
            .finish_non_exhaustive()
    }
}

impl<M: Gaussian1dModel + 'static> Gaussian1dSwaptionVolatility<M> {
    /// The volatilities of swap rates on `index`, whatever its own tenor,
    /// priced with `engine` or with C++'s default settings.
    pub fn new(
        calendar: Calendar,
        convention: BusinessDayConvention,
        index: Arc<SwapIndex>,
        model: Arc<RwLock<M>>,
        day_counter: DayCounter,
        engine: Option<Arc<Gaussian1dSwaptionEngine<M>>>,
    ) -> Self {
        let reference_date = model
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .term_structure()
            .reference_date();
        Self {
            header: TermStructureHeader::from_reference_date(reference_date, calendar, day_counter),
            convention,
            index,
            model,
            engine,
        }
    }
}

impl<M: Gaussian1dModel + 'static> Extrapolator for Gaussian1dSwaptionVolatility<M> {
    fn enable_extrapolation(&mut self) {
        self.header.enable_extrapolation();
    }

    fn disable_extrapolation(&mut self) {
        self.header.disable_extrapolation();
    }

    fn allows_extrapolation(&self) -> bool {
        self.header.allows_extrapolation()
    }
}

impl<M: Gaussian1dModel + 'static> TermStructure for Gaussian1dSwaptionVolatility<M> {
    fn day_counter(&self) -> &DayCounter {
        self.header.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.header.reference_date()
    }

    fn max_date(&self) -> Date {
        Date::max_date()
    }

    fn calendar(&self) -> &Calendar {
        self.header.calendar()
    }
}

impl<M: Gaussian1dModel + 'static> VolatilityTermStructure for Gaussian1dSwaptionVolatility<M> {
    fn business_day_convention(&self) -> BusinessDayConvention {
        self.convention
    }

    fn min_strike(&self) -> Rate {
        0.0
    }

    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }
}

impl<M: Gaussian1dModel + 'static> SwaptionVolatilityStructure for Gaussian1dSwaptionVolatility<M> {
    fn max_swap_tenor(&self) -> Period {
        Period::new(100, TimeUnit::Years)
    }

    fn smile_section_date_impl(
        &self,
        option_date: Date,
        swap_tenor: Period,
    ) -> Result<Arc<dyn SmileSection>> {
        Ok(Arc::new(Gaussian1dSmileSection::on_swap_rate(
            option_date,
            Arc::new(self.index.clone_with_tenor(swap_tenor)),
            &self.model,
            self.header.day_counter().clone(),
            self.engine.clone(),
        )?))
    }

    /// The swap length is rounded to whole months.
    fn smile_section_impl(
        &self,
        option_time: Time,
        swap_length: Time,
    ) -> Result<Arc<dyn SmileSection>> {
        let option_date = self.index.fixing_calendar().adjust(
            date_from_time(self, option_time)?,
            BusinessDayConvention::Following,
        );
        #[expect(
            clippy::cast_possible_truncation,
            reason = "swap lengths are at most max_swap_tenor"
        )]
        let months = (swap_length * 12.0).round() as i32;
        self.smile_section_date_impl(option_date, Period::new(months, TimeUnit::Months))
    }

    fn volatility_impl(
        &self,
        option_time: Time,
        swap_length: Time,
        strike: Rate,
    ) -> Result<Volatility> {
        self.smile_section_impl(option_time, swap_length)?
            .volatility(strike)
    }

    fn volatility_date_impl(
        &self,
        option_date: Date,
        swap_tenor: Period,
        strike: Rate,
    ) -> Result<Volatility> {
        self.smile_section_date_impl(option_date, swap_tenor)?
            .volatility(strike)
    }
}
