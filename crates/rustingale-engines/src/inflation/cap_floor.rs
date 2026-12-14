//! Year-on-year inflation cap/floor engines
//! (`ql/pricingengines/inflation/inflationcapfloorengines.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{OptionType, QlError, Rate, Real, Result};
use rustingale_indexes::YoYInflationIndex;
use rustingale_instruments::{
    CapFloorType, PricingEngine, YoYInflationCapFloor, YoYInflationCapFloorResults,
};
use rustingale_termstructures::{
    YieldTermStructure, YoYInflationTermStructure, YoYOptionletVolatilitySurface,
    bachelier_black_formula, black_formula,
};
use rustingale_time::{Period, TimeUnit};

/// The model an optionlet is priced with: C++'s three engine classes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum YoYOptionletFormula {
    /// Black's formula on the YoY rate (`YoYInflationBlackCapFloorEngine`).
    Black,
    /// Black's formula on one plus the YoY rate
    /// (`YoYInflationUnitDisplacedBlackCapFloorEngine`).
    UnitDisplacedBlack,
    /// Bachelier's formula (`YoYInflationBachelierCapFloorEngine`).
    Bachelier,
}

impl YoYOptionletFormula {
    fn price(
        self,
        option_type: OptionType,
        strike: Rate,
        forward: Rate,
        std_dev: Real,
        discount: Real,
    ) -> Result<Real> {
        match self {
            Self::Black => black_formula(option_type, strike, forward, std_dev, discount, 0.0),
            Self::UnitDisplacedBlack => black_formula(
                option_type,
                strike + 1.0,
                forward + 1.0,
                std_dev,
                discount,
                0.0,
            ),
            Self::Bachelier => {
                bachelier_black_formula(option_type, strike, forward, std_dev, discount)
            }
        }
    }
}

/// Prices a [`YoYInflationCapFloor`] optionlet by optionlet
/// (`QuantLib::YoYInflationCapFloorEngine`).
///
/// Each optionlet paid after the nominal curve's reference date is worth
/// the formula on the index curve's forward YoY rate at the fixing date,
/// with the surface's total variance to the fixing (none once fixed),
/// discounted on the nominal curve and scaled by nominal, gearing and
/// accrual. The fixing is taken as natural: no convexity adjustment.
#[derive(Clone)]
pub struct YoYInflationCapFloorEngine {
    index: Arc<YoYInflationIndex>,
    volatility: Arc<dyn YoYOptionletVolatilitySurface>,
    nominal_term_structure: Arc<dyn YieldTermStructure>,
    formula: YoYOptionletFormula,
}

impl std::fmt::Debug for YoYInflationCapFloorEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("YoYInflationCapFloorEngine")
            .field("index", &self.index)
            .field("formula", &self.formula)
            .finish_non_exhaustive()
    }
}

impl YoYInflationCapFloorEngine {
    /// An engine using `formula`, forecasting on `index`'s YoY curve with
    /// `volatility`, discounting on `nominal_term_structure`.
    pub fn new(
        index: Arc<YoYInflationIndex>,
        volatility: Arc<dyn YoYOptionletVolatilitySurface>,
        nominal_term_structure: Arc<dyn YieldTermStructure>,
        formula: YoYOptionletFormula,
    ) -> Self {
        Self {
            index,
            volatility,
            nominal_term_structure,
            formula,
        }
    }

    /// `QuantLib::YoYInflationBlackCapFloorEngine`.
    pub fn black(
        index: Arc<YoYInflationIndex>,
        volatility: Arc<dyn YoYOptionletVolatilitySurface>,
        nominal_term_structure: Arc<dyn YieldTermStructure>,
    ) -> Self {
        Self::new(
            index,
            volatility,
            nominal_term_structure,
            YoYOptionletFormula::Black,
        )
    }

    /// `QuantLib::YoYInflationUnitDisplacedBlackCapFloorEngine`.
    pub fn unit_displaced_black(
        index: Arc<YoYInflationIndex>,
        volatility: Arc<dyn YoYOptionletVolatilitySurface>,
        nominal_term_structure: Arc<dyn YieldTermStructure>,
    ) -> Self {
        Self::new(
            index,
            volatility,
            nominal_term_structure,
            YoYOptionletFormula::UnitDisplacedBlack,
        )
    }

    /// `QuantLib::YoYInflationBachelierCapFloorEngine`.
    pub fn bachelier(
        index: Arc<YoYInflationIndex>,
        volatility: Arc<dyn YoYOptionletVolatilitySurface>,
        nominal_term_structure: Arc<dyn YieldTermStructure>,
    ) -> Self {
        Self::new(
            index,
            volatility,
            nominal_term_structure,
            YoYOptionletFormula::Bachelier,
        )
    }

    /// The optionlet formula.
    pub const fn formula(&self) -> YoYOptionletFormula {
        self.formula
    }
}

impl PricingEngine<YoYInflationCapFloor> for YoYInflationCapFloorEngine {
    type Results = YoYInflationCapFloorResults;

    fn calculate(&self, instrument: &YoYInflationCapFloor) -> Result<YoYInflationCapFloorResults> {
        price_yoy_inflation_cap_floor(
            instrument,
            &self.index,
            self.volatility.as_ref(),
            self.nominal_term_structure.as_ref(),
            self.formula,
        )
    }
}

/// [`YoYInflationCapFloorEngine`]'s calculation on a borrowed `volatility`,
/// for use while that surface is being built.
///
/// # Errors
/// Returns an error if `index` has no YoY curve, or a rate, a discount or a
/// volatility cannot be calculated.
pub fn price_yoy_inflation_cap_floor(
    instrument: &YoYInflationCapFloor,
    index: &YoYInflationIndex,
    volatility: &dyn YoYOptionletVolatilitySurface,
    nominal_term_structure: &dyn YieldTermStructure,
    formula: YoYOptionletFormula,
) -> Result<YoYInflationCapFloorResults> {
    let yoy_ts: &dyn YoYInflationTermStructure = index
        .yoy_inflation_term_structure()
        .ok_or_else(|| QlError::InvalidOperation("no YoY inflation term structure set".into()))?
        .as_ref();
    let kind = instrument.cap_floor_type();
    let settlement = nominal_term_structure.reference_date();
    let vol_base_date = volatility.base_date()?;
    let zero_lag = Period::new(0, TimeUnit::Days);
    let optionlets = instrument.optionlets()?;
    let n = optionlets.len();
    let mut values = vec![0.0; n];
    let mut std_devs = vec![0.0; n];
    let mut forwards = vec![0.0; n];
    for (i, o) in optionlets.iter().enumerate() {
        if o.pay_date <= settlement {
            // expired optionlets are worth nothing
            continue;
        }
        let d = o.nominal
            * o.gearing
            * nominal_term_structure.discount(o.pay_date, false)?
            * o.accrual_time;
        let forward = yoy_ts.yoy_rate(o.fixing_date, false)?;
        forwards[i] = forward;
        let fixed = o.fixing_date <= vol_base_date
            || volatility.time_from_base(o.fixing_date, zero_lag)?.sqrt() <= 0.0;
        let std_dev = |strike: Rate| -> Result<Real> {
            if fixed {
                Ok(0.0)
            } else {
                Ok(volatility
                    .total_variance(o.fixing_date, strike, zero_lag, false)?
                    .sqrt())
            }
        };
        if let Some(strike) = o.cap_rate {
            std_devs[i] = std_dev(strike)?;
            values[i] = formula.price(OptionType::Call, strike, forward, std_devs[i], d)?;
        }
        if let Some(strike) = o.floor_rate {
            std_devs[i] = std_dev(strike)?;
            let floorlet = formula.price(OptionType::Put, strike, forward, std_devs[i], d)?;
            if kind == CapFloorType::Floor {
                values[i] = floorlet;
            } else {
                // a collar is long a cap and short a floor
                values[i] -= floorlet;
            }
        }
    }
    Ok(YoYInflationCapFloorResults {
        value: values.iter().sum(),
        optionlets_price: values,
        optionlets_atm_forward: forwards,
        optionlets_std_dev: (kind != CapFloorType::Collar).then_some(std_devs),
    })
}
