//! Black and Bachelier cap/floor engines
//! (`ql/pricingengines/capfloor/{black,bachelier}capfloorengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{OptionType, Quote, Real, Result, SimpleQuote, Volatility, ql_require};
use rustingale_instruments::{CapFloor, CapFloorResults, CapFloorType, Instrument, PricingEngine};
use rustingale_termstructures::YieldTermStructure;
use rustingale_termstructures::black_formula::{
    bachelier_black_formula, bachelier_black_formula_asset_itm_probability,
    bachelier_black_formula_std_dev_derivative, black_formula, black_formula_asset_itm_probability,
    black_formula_std_dev_derivative,
};
use rustingale_termstructures::volatility::{
    ConstantOptionletVolatility, OptionletVolatilityStructure, VolatilityType,
};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter};

/// The optionlet formula: shifted lognormal or normal.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Model {
    Black { displacement: Real },
    Bachelier,
}

impl Model {
    fn price(
        self,
        option_type: OptionType,
        strike: Real,
        forward: Real,
        std_dev: Real,
        discount: Real,
    ) -> Result<Real> {
        match self {
            Self::Black { displacement } => black_formula(
                option_type,
                strike,
                forward,
                std_dev,
                discount,
                displacement,
            ),
            Self::Bachelier => {
                bachelier_black_formula(option_type, strike, forward, std_dev, discount)
            }
        }
    }

    fn std_dev_derivative(
        self,
        strike: Real,
        forward: Real,
        std_dev: Real,
        discount: Real,
    ) -> Result<Real> {
        match self {
            Self::Black { displacement } => {
                black_formula_std_dev_derivative(strike, forward, std_dev, discount, displacement)
            }
            Self::Bachelier => {
                bachelier_black_formula_std_dev_derivative(strike, forward, std_dev, discount)
            }
        }
    }

    fn asset_itm_probability(
        self,
        option_type: OptionType,
        strike: Real,
        forward: Real,
        std_dev: Real,
    ) -> Result<Real> {
        match self {
            Self::Black { displacement } => black_formula_asset_itm_probability(
                option_type,
                strike,
                forward,
                std_dev,
                displacement,
            ),
            Self::Bachelier => {
                bachelier_black_formula_asset_itm_probability(option_type, strike, forward, std_dev)
            }
        }
    }
}

/// A constant optionlet volatility from the evaluation date (C++'s
/// `ConstantOptionletVolatility(0, NullCalendar(), Following, v, dc)`).
fn constant_vol(
    evaluation_date: Date,
    volatility: Arc<dyn Quote>,
    day_counter: DayCounter,
    vol_type: VolatilityType,
    displacement: Real,
) -> Arc<dyn OptionletVolatilityStructure> {
    Arc::new(ConstantOptionletVolatility::with_quote(
        evaluation_date,
        Calendar::new(NullCalendar::new()),
        BusinessDayConvention::Following,
        volatility,
        day_counter,
        vol_type,
        displacement,
    ))
}

/// Prices each optionlet paid after the curve's reference date; the
/// caplets and floorlets fixed in the past count at their intrinsic
/// value.
fn calculate(
    cap_floor: &CapFloor,
    discount_curve: &dyn YieldTermStructure,
    vol: &dyn OptionletVolatilityStructure,
    model: Model,
    evaluation_date: Date,
) -> Result<CapFloorResults> {
    let optionlets = cap_floor.optionlets(evaluation_date)?;
    let n = optionlets.len();
    let mut results = CapFloorResults {
        optionlets_price: vec![0.0; n],
        optionlets_vega: vec![0.0; n],
        optionlets_delta: vec![0.0; n],
        optionlets_discount_factor: vec![0.0; n],
        optionlets_atm_forward: optionlets.iter().map(|o| o.forward).collect(),
        ..CapFloorResults::default()
    };
    let mut std_devs = vec![0.0; n];
    let cap_floor_type = cap_floor.cap_floor_type();
    let today = vol.reference_date();
    let settlement = discount_curve.reference_date();
    for (i, optionlet) in optionlets.iter().enumerate() {
        // settlement and NPV dates are not handled yet: optionlets paid
        // by the curve's reference date are discarded
        if optionlet.end_date <= settlement {
            continue;
        }
        let discount = discount_curve.discount(optionlet.end_date, false)?;
        results.optionlets_discount_factor[i] = discount;
        let discounted_accrual =
            discount * optionlet.nominal * optionlet.gearing * optionlet.accrual_time;
        let forward = optionlet.forward.ok_or_else(|| {
            rustingale_core::QlError::MissingData(
                "no forward for an optionlet still to be paid".into(),
            )
        })?;
        let fixing_date = optionlet.fixing_date;
        let sqrt_time = if fixing_date > today {
            vol.time_from_reference(fixing_date).sqrt()
        } else {
            0.0
        };
        let (mut value, mut vega, mut delta) = (0.0, 0.0, 0.0);
        if let Some(strike) = optionlet.cap_rate {
            if sqrt_time > 0.0 {
                std_devs[i] = vol.black_variance(fixing_date, strike, false)?.sqrt();
                vega =
                    model.std_dev_derivative(strike, forward, std_devs[i], discounted_accrual)?
                        * sqrt_time;
                delta =
                    model.asset_itm_probability(OptionType::Call, strike, forward, std_devs[i])?;
            }
            // a caplet fixed in the past is worth its intrinsic value
            value = model.price(
                OptionType::Call,
                strike,
                forward,
                std_devs[i],
                discounted_accrual,
            )?;
        }
        if let Some(strike) = optionlet.floor_rate {
            let (mut floorlet_vega, mut floorlet_delta) = (0.0, 0.0);
            if sqrt_time > 0.0 {
                std_devs[i] = vol.black_variance(fixing_date, strike, false)?.sqrt();
                floorlet_vega =
                    model.std_dev_derivative(strike, forward, std_devs[i], discounted_accrual)?
                        * sqrt_time;
                floorlet_delta =
                    -model.asset_itm_probability(OptionType::Put, strike, forward, std_devs[i])?;
            }
            let floorlet = model.price(
                OptionType::Put,
                strike,
                forward,
                std_devs[i],
                discounted_accrual,
            )?;
            if cap_floor_type == CapFloorType::Floor {
                (value, vega, delta) = (floorlet, floorlet_vega, floorlet_delta);
            } else {
                // a collar is long a cap and short a floor
                value -= floorlet;
                vega -= floorlet_vega;
                delta -= floorlet_delta;
            }
        }
        results.optionlets_price[i] = value;
        results.optionlets_vega[i] = vega;
        results.optionlets_delta[i] = delta;
        results.value += value;
        results.vega += vega;
    }
    if cap_floor_type != CapFloorType::Collar {
        results.optionlets_std_dev = Some(std_devs);
    }
    Ok(results)
}

/// Prices caps, floors and collars with the (shifted) Black formula on an
/// optionlet volatility surface (`QuantLib::BlackCapFloorEngine`).
#[derive(Clone)]
pub struct BlackCapFloorEngine {
    discount_curve: Arc<dyn YieldTermStructure>,
    vol: Arc<dyn OptionletVolatilityStructure>,
    displacement: Real,
    evaluation_date: Date,
}

impl std::fmt::Debug for BlackCapFloorEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlackCapFloorEngine")
            .field("displacement", &self.displacement)
            .field("evaluation_date", &self.evaluation_date)
            .finish_non_exhaustive()
    }
}

impl BlackCapFloorEngine {
    /// An engine at the constant volatility `volatility` on `day_counter`
    /// (C++'s default Actual/365 Fixed) with `displacement`.
    pub fn new(
        discount_curve: Arc<dyn YieldTermStructure>,
        volatility: Volatility,
        day_counter: DayCounter,
        displacement: Real,
        evaluation_date: Date,
    ) -> Self {
        Self::with_quote(
            discount_curve,
            Arc::new(SimpleQuote::new(volatility)),
            day_counter,
            displacement,
            evaluation_date,
        )
    }

    /// An engine at the constant volatility quoted by `volatility`.
    pub fn with_quote(
        discount_curve: Arc<dyn YieldTermStructure>,
        volatility: Arc<dyn Quote>,
        day_counter: DayCounter,
        displacement: Real,
        evaluation_date: Date,
    ) -> Self {
        Self {
            discount_curve,
            vol: constant_vol(
                evaluation_date,
                volatility,
                day_counter,
                VolatilityType::ShiftedLognormal,
                displacement,
            ),
            displacement,
            evaluation_date,
        }
    }

    /// An engine on an optionlet surface stripped with a shifted lognormal
    /// model; `displacement`, if given, must be the surface's.
    ///
    /// # Errors
    /// Returns an error for a normal surface or a different displacement.
    #[expect(clippy::float_cmp, reason = "C++ compares the displacements exactly")]
    pub fn with_surface(
        discount_curve: Arc<dyn YieldTermStructure>,
        volatility: Arc<dyn OptionletVolatilityStructure>,
        displacement: Option<Real>,
        evaluation_date: Date,
    ) -> Result<Self> {
        ql_require!(
            volatility.volatility_type() == VolatilityType::ShiftedLognormal,
            "BlackCapFloorEngine should only be used for vol surfaces stripped with shifted log \
             normal model. Options were stripped with model {:?}",
            volatility.volatility_type()
        );
        let model_displacement = volatility.displacement();
        if let Some(displacement) = displacement {
            ql_require!(
                model_displacement == displacement,
                "Displacement used for stripping and provided for pricing differ. Model \
                 displacement was : {model_displacement}"
            );
        }
        Ok(Self {
            discount_curve,
            vol: volatility,
            displacement: model_displacement,
            evaluation_date,
        })
    }

    /// The displacement.
    pub const fn displacement(&self) -> Real {
        self.displacement
    }
}

impl PricingEngine<CapFloor> for BlackCapFloorEngine {
    type Results = CapFloorResults;

    fn calculate(&self, instrument: &CapFloor) -> Result<CapFloorResults> {
        if instrument.is_expired(self.evaluation_date)? {
            return Ok(CapFloorResults::default());
        }
        calculate(
            instrument,
            &*self.discount_curve,
            &*self.vol,
            Model::Black {
                displacement: self.displacement,
            },
            self.evaluation_date,
        )
    }
}

/// Prices caps, floors and collars with the Bachelier (normal) formula on
/// an optionlet volatility surface (`QuantLib::BachelierCapFloorEngine`).
#[derive(Clone)]
pub struct BachelierCapFloorEngine {
    discount_curve: Arc<dyn YieldTermStructure>,
    vol: Arc<dyn OptionletVolatilityStructure>,
    evaluation_date: Date,
}

impl std::fmt::Debug for BachelierCapFloorEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BachelierCapFloorEngine")
            .field("evaluation_date", &self.evaluation_date)
            .finish_non_exhaustive()
    }
}

impl BachelierCapFloorEngine {
    /// An engine at the constant normal volatility `volatility` on
    /// `day_counter` (C++'s default Actual/365 Fixed).
    pub fn new(
        discount_curve: Arc<dyn YieldTermStructure>,
        volatility: Volatility,
        day_counter: DayCounter,
        evaluation_date: Date,
    ) -> Self {
        Self::with_quote(
            discount_curve,
            Arc::new(SimpleQuote::new(volatility)),
            day_counter,
            evaluation_date,
        )
    }

    /// An engine at the constant normal volatility quoted by `volatility`.
    pub fn with_quote(
        discount_curve: Arc<dyn YieldTermStructure>,
        volatility: Arc<dyn Quote>,
        day_counter: DayCounter,
        evaluation_date: Date,
    ) -> Self {
        Self {
            discount_curve,
            vol: constant_vol(
                evaluation_date,
                volatility,
                day_counter,
                VolatilityType::Normal,
                0.0,
            ),
            evaluation_date,
        }
    }

    /// An engine on an optionlet surface stripped with a normal model.
    ///
    /// # Errors
    /// Returns an error for a shifted lognormal surface.
    pub fn with_surface(
        discount_curve: Arc<dyn YieldTermStructure>,
        volatility: Arc<dyn OptionletVolatilityStructure>,
        evaluation_date: Date,
    ) -> Result<Self> {
        ql_require!(
            volatility.volatility_type() == VolatilityType::Normal,
            "BachelierCapFloorEngine should only be used for vol surfaces stripped with normal \
             model. Options were stripped with model {:?}",
            volatility.volatility_type()
        );
        Ok(Self {
            discount_curve,
            vol: volatility,
            evaluation_date,
        })
    }
}

impl PricingEngine<CapFloor> for BachelierCapFloorEngine {
    type Results = CapFloorResults;

    fn calculate(&self, instrument: &CapFloor) -> Result<CapFloorResults> {
        if instrument.is_expired(self.evaluation_date)? {
            return Ok(CapFloorResults::default());
        }
        calculate(
            instrument,
            &*self.discount_curve,
            &*self.vol,
            Model::Bachelier,
            self.evaluation_date,
        )
    }
}
