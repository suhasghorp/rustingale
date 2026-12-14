//! Single-factor Markov Functional interest-rate model (`QuantLib::MarkovFunctional`)
//! matching `ql/models/shortrate/onefactormodels/markovfunctional.{hpp,cpp}`.

use crate::calibration::model::{
    CalibratedModel, CalibratedModelBase, CalibrationResult, TermStructureConsistentModel,
};
use crate::calibration::parameter::{ConstantParameter, PiecewiseConstantParameter};
use crate::processes::gsr_mf::MfStateProcess;
use crate::shortrate::gaussian1d::{
    Gaussian1dModel, gaussian_shifted_polynomial_integral, integrate_gaussian_cubic_payoff,
};
use rustingale_core::constants::{M_1_SQRTPI, M_SQRT2};
use rustingale_core::{
    Compounding, OptionType, QL_EPSILON, QlError, Rate, Real, Result, Size, Time, ql_require,
};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex, SwapIndex};
use rustingale_math::integrals::GaussHermiteIntegration;
use rustingale_math::interpolations::{
    BoundaryCondition, CubicInterpolation, DerivativeApprox, Extrapolator, FlatExtrapolator,
};
use rustingale_math::optimization::{Constraint, NoConstraint, PositiveConstraint};
use rustingale_math::solvers1d::Brent;
use rustingale_math::{Array, Matrix};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_termstructures::YieldTermStructure;
use rustingale_termstructures::volatility::{
    AtmSmileSection, KahaleSmileSection, OptionletVolatilityStructure,
    SabrInterpolatedSmileSection, SmileSection, SmileSectionUtils, SwaptionVolatilityStructure,
    VolatilityType,
};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, Frequency, Period, Schedule, TimeUnit};
use std::collections::BTreeMap;
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign};
use std::sync::Arc;

/// Bitflags controlling [`MarkovFunctional`] smile pretreatment and numerical adjustments
/// (`QuantLib::MarkovFunctional::ModelSettings::Adjustments`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MarkovFunctionalAdjustments(u32);

impl MarkovFunctionalAdjustments {
    /// No smile pretreatment or numerical adjustments.
    pub const ADJUST_NONE: Self = Self(0);
    /// Multiplicative correction so integrated digital call prices match market annuity.
    pub const ADJUST_DIGITALS: Self = Self(1 << 0);
    /// Multiplicative numeraire correction matching the initial yield term structure.
    pub const ADJUST_YTS: Self = Self(1 << 1);
    /// Flat payoff extrapolation outside `[z.first(), z.last()]`.
    pub const EXTRAPOLATE_PAYOFF_FLAT: Self = Self(1 << 2);
    /// Disable payoff extrapolation beyond `[z.first(), z.last()]`.
    pub const NO_PAYOFF_EXTRAPOLATION: Self = Self(1 << 3);
    /// Apply Kahale $C^1$ arbitrage-free wing extrapolation.
    pub const KAHALE_SMILE: Self = Self(1 << 4);
    /// Use exponential wing extrapolation in Kahale smile pretreatment.
    pub const SMILE_EXPONENTIAL_EXTRAPOLATION: Self = Self(1 << 5);
    /// Also interpolate interior points using Kahale's arbitrage-free call functions.
    pub const KAHALE_INTERPOLATION: Self = Self(1 << 6);
    /// Drop interior arbitrage points before building the Kahale smile.
    pub const SMILE_DELETE_ARBITRAGE_POINTS: Self = Self(1 << 7);
    /// Fit a parametric SABR smile before Kahale wing extrapolation.
    pub const SABR_SMILE: Self = Self(1 << 8);
    /// Use a user-supplied [`CustomSmileFactory`] implementation.
    pub const CUSTOM_SMILE: Self = Self(1 << 9);

    /// Returns the raw bitmask value.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Creates flags from raw bits.
    #[must_use]
    pub const fn from_bits_truncate(bits: u32) -> Self {
        Self(bits & ((1 << 10) - 1))
    }

    /// Returns `true` if all bits in `other` are set in `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Inserts all flags in `other`.
    pub const fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    /// Removes all flags in `other`.
    pub const fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }
}

impl Default for MarkovFunctionalAdjustments {
    fn default() -> Self {
        Self::KAHALE_SMILE | Self::SMILE_EXPONENTIAL_EXTRAPOLATION
    }
}

impl BitOr for MarkovFunctionalAdjustments {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for MarkovFunctionalAdjustments {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for MarkovFunctionalAdjustments {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for MarkovFunctionalAdjustments {
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

/// Arbitrage-free custom smile section supporting direct digital-call inversion
/// (`QuantLib::MarkovFunctional::CustomSmileSection`).
pub trait CustomSmileSection: SmileSection {
    /// Inverts a discounted digital call price back into an underlying rate.
    fn inverse_digital_call(&self, price: Real, discount: Real) -> Result<Real>;
}

/// Factory producing custom arbitrage-free smile sections per calibration slice
/// (`QuantLib::MarkovFunctional::CustomSmileFactory`).
pub trait CustomSmileFactory: Send + Sync {
    /// Builds a [`CustomSmileSection`] from `source` centered at `atm`.
    fn smile_section(
        &self,
        source: Arc<dyn SmileSection>,
        atm: Real,
    ) -> Result<Arc<dyn CustomSmileSection>>;
}

/// Numerical and calibration settings for [`MarkovFunctional`]
/// (`QuantLib::MarkovFunctional::ModelSettings`).
#[derive(Clone)]
pub struct MarkovFunctionalSettings {
    /// Half-width grid count; total state nodes equal `2 * y_grid_points + 1`.
    pub y_grid_points: Size,
    /// Number of standard deviations covered by the $y$-grid.
    pub y_std_devs: Real,
    /// Number of Gauss-Hermite quadrature nodes per expectation step.
    pub gauss_hermite_points: Size,
    /// Finite-difference bump for market digital option evaluation.
    pub digital_gap: Real,
    /// Root-finding tolerance when inverting market digital prices to rates.
    pub market_rate_accuracy: Real,
    /// Lower rate bracket for digital inversion (must be `0.0` with Kahale).
    pub lower_rate_bound: Real,
    /// Upper rate bracket for digital inversion.
    pub upper_rate_bound: Real,
    /// Smile pretreatment and numerical adjustment bitflags.
    pub adjustments: MarkovFunctionalAdjustments,
    /// Optional moneyness checkpoints for smile analysis and diagnostic outputs.
    pub smile_moneyness_checkpoints: Vec<Real>,
    /// Optional custom smile factory used when `CUSTOM_SMILE` is enabled.
    pub custom_smile_factory: Option<Arc<dyn CustomSmileFactory>>,
}

impl std::fmt::Debug for MarkovFunctionalSettings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MarkovFunctionalSettings")
            .field("y_grid_points", &self.y_grid_points)
            .field("y_std_devs", &self.y_std_devs)
            .field("gauss_hermite_points", &self.gauss_hermite_points)
            .field("digital_gap", &self.digital_gap)
            .field("market_rate_accuracy", &self.market_rate_accuracy)
            .field("lower_rate_bound", &self.lower_rate_bound)
            .field("upper_rate_bound", &self.upper_rate_bound)
            .field("adjustments", &self.adjustments)
            .field(
                "smile_moneyness_checkpoints",
                &self.smile_moneyness_checkpoints,
            )
            .field(
                "has_custom_smile_factory",
                &self.custom_smile_factory.is_some(),
            )
            .finish()
    }
}

impl Default for MarkovFunctionalSettings {
    fn default() -> Self {
        Self {
            y_grid_points: 64,
            y_std_devs: 7.0,
            gauss_hermite_points: 32,
            digital_gap: 1.0e-5,
            market_rate_accuracy: 1.0e-7,
            lower_rate_bound: 0.0,
            upper_rate_bound: 2.0,
            adjustments: MarkovFunctionalAdjustments::default(),
            smile_moneyness_checkpoints: Vec::new(),
            custom_smile_factory: None,
        }
    }
}

impl MarkovFunctionalSettings {
    /// Validates and normalizes `adjustments` and numerical bounds.
    pub fn validate(&mut self) -> Result<()> {
        if self
            .adjustments
            .contains(MarkovFunctionalAdjustments::KAHALE_INTERPOLATION)
        {
            self.adjustments
                .insert(MarkovFunctionalAdjustments::KAHALE_SMILE);
        }
        if self
            .adjustments
            .contains(MarkovFunctionalAdjustments::KAHALE_SMILE)
            && self
                .adjustments
                .contains(MarkovFunctionalAdjustments::SMILE_DELETE_ARBITRAGE_POINTS)
        {
            self.adjustments
                .insert(MarkovFunctionalAdjustments::KAHALE_INTERPOLATION);
        }
        ql_require!(
            !(self
                .adjustments
                .contains(MarkovFunctionalAdjustments::SABR_SMILE)
                && self
                    .adjustments
                    .contains(MarkovFunctionalAdjustments::KAHALE_SMILE)
                && self
                    .adjustments
                    .contains(MarkovFunctionalAdjustments::CUSTOM_SMILE)),
            "only one of KahaleSmile, SabrSmile, and CustomSmile can be specified at the same time"
        );
        ql_require!(
            self.y_grid_points > 0,
            "at least one grid point ({}) for state process discretization must be given",
            self.y_grid_points
        );
        ql_require!(
            self.y_std_devs > 0.0,
            "multiple of standard deviations ({}) must be positive",
            self.y_std_devs
        );
        ql_require!(
            self.gauss_hermite_points > 0,
            "number of Gauss-Hermite integration points ({}) must be positive",
            self.gauss_hermite_points
        );
        ql_require!(
            self.digital_gap > 0.0,
            "digital gap ({}) must be positive",
            self.digital_gap
        );
        ql_require!(
            self.market_rate_accuracy > 0.0,
            "market rate accuracy ({}) must be positive",
            self.market_rate_accuracy
        );
        ql_require!(
            !self
                .adjustments
                .contains(MarkovFunctionalAdjustments::KAHALE_SMILE)
                || self.lower_rate_bound == 0.0,
            "if Kahale extrapolation is used, lower_rate_bound ({}) must be zero",
            self.lower_rate_bound
        );
        ql_require!(
            self.lower_rate_bound < self.upper_rate_bound,
            "lower_rate_bound ({}) must be strictly less than upper_rate_bound ({})",
            self.lower_rate_bound,
            self.upper_rate_bound
        );
        ql_require!(
            !self
                .adjustments
                .contains(MarkovFunctionalAdjustments::CUSTOM_SMILE)
                || self.custom_smile_factory.is_some(),
            "missing CustomSmileFactory"
        );
        Ok(())
    }

    /// Builder setter for `y_grid_points`.
    #[must_use]
    pub const fn with_y_grid_points(mut self, n: Size) -> Self {
        self.y_grid_points = n;
        self
    }

    /// Builder setter for `y_std_devs`.
    #[must_use]
    pub const fn with_y_std_devs(mut self, s: Real) -> Self {
        self.y_std_devs = s;
        self
    }

    /// Builder setter for `gauss_hermite_points`.
    #[must_use]
    pub const fn with_gauss_hermite_points(mut self, n: Size) -> Self {
        self.gauss_hermite_points = n;
        self
    }

    /// Builder setter for `digital_gap`.
    #[must_use]
    pub const fn with_digital_gap(mut self, d: Real) -> Self {
        self.digital_gap = d;
        self
    }

    /// Builder setter for `market_rate_accuracy`.
    #[must_use]
    pub const fn with_market_rate_accuracy(mut self, a: Real) -> Self {
        self.market_rate_accuracy = a;
        self
    }

    /// Builder setter for `lower_rate_bound`.
    #[must_use]
    pub const fn with_lower_rate_bound(mut self, l: Real) -> Self {
        self.lower_rate_bound = l;
        self
    }

    /// Builder setter for `upper_rate_bound`.
    #[must_use]
    pub const fn with_upper_rate_bound(mut self, u: Real) -> Self {
        self.upper_rate_bound = u;
        self
    }

    /// Builder setter replacing `adjustments`.
    #[must_use]
    pub const fn with_adjustments(mut self, a: MarkovFunctionalAdjustments) -> Self {
        self.adjustments = a;
        self
    }

    /// Adds flag(s) to `adjustments`.
    #[must_use]
    pub fn add_adjustment(mut self, a: MarkovFunctionalAdjustments) -> Self {
        self.adjustments.insert(a);
        self
    }

    /// Removes flag(s) from `adjustments`.
    #[must_use]
    pub fn remove_adjustment(mut self, a: MarkovFunctionalAdjustments) -> Self {
        self.adjustments.remove(a);
        self
    }

    /// Builder setter for `smile_moneyness_checkpoints`.
    #[must_use]
    pub fn with_smile_moneyness_checkpoints(mut self, m: Vec<Real>) -> Self {
        self.smile_moneyness_checkpoints = m;
        self
    }

    /// Builder setter for `custom_smile_factory`.
    #[must_use]
    pub fn with_custom_smile_factory(mut self, f: Arc<dyn CustomSmileFactory>) -> Self {
        self.custom_smile_factory = Some(f);
        self
    }
}

type PretreatedSmile = (
    Arc<dyn SmileSection>,
    Option<Arc<dyn CustomSmileSection>>,
    (Size, Size),
);

struct PointSmileOutput {
    strikes: Vec<Real>,
    mkt_raw_call: Vec<Real>,
    mkt_raw_put: Vec<Real>,
    mkt_call: Vec<Real>,
    mkt_put: Vec<Real>,
    mdl_call: Vec<Real>,
    mdl_put: Vec<Real>,
    vega: Vec<Real>,
}

#[derive(Clone)]
struct CalibrationPoint {
    is_caplet: bool,
    tenor: Period,
    payment_dates: Vec<Date>,
    year_fractions: Vec<Real>,
    atm: Real,
    annuity: Real,
    smile_section: Option<Arc<dyn SmileSection>>,
    raw_smile_section: Option<Arc<dyn SmileSection>>,
    custom_smile_section: Option<Arc<dyn CustomSmileSection>>,
    min_rate_digital: Real,
    max_rate_digital: Real,
}

/// Calibration diagnostics and smile fit report (`QuantLib::MarkovFunctional::ModelOutputs`).
#[derive(Debug, Clone)]
pub struct MarkovFunctionalOutputs {
    /// Model settings used for this calibration run.
    pub settings: MarkovFunctionalSettings,
    /// Calibrated expiry dates in chronological order.
    pub expiries: Vec<Date>,
    /// Underlying swap/caplet tenors per expiry.
    pub tenors: Vec<Period>,
    /// Market ATM rates per expiry.
    pub atm: Vec<Real>,
    /// Present-value annuities per expiry.
    pub annuity: Vec<Real>,
    /// Yield-curve numeraire adjustment factors per expiry.
    pub adjustment_factors: Vec<Real>,
    /// Digital annuity correction factors per expiry.
    pub digitals_adjustment_factors: Vec<Real>,
    /// Diagnostic warnings collected during numeraire tabulation.
    pub messages: Vec<String>,
    /// Checkpoint strikes per expiry.
    pub smile_strikes: Vec<Vec<Real>>,
    /// Raw (un-pretreated) market call premia per expiry and checkpoint strike.
    pub market_raw_call_premium: Vec<Vec<Real>>,
    /// Raw (un-pretreated) market put premia per expiry and checkpoint strike.
    pub market_raw_put_premium: Vec<Vec<Real>>,
    /// Pretreated market call premia per expiry and checkpoint strike.
    pub market_call_premium: Vec<Vec<Real>>,
    /// Pretreated market put premia per expiry and checkpoint strike.
    pub market_put_premium: Vec<Vec<Real>>,
    /// Implied model call premia per expiry and checkpoint strike.
    pub model_call_premium: Vec<Vec<Real>>,
    /// Implied model put premia per expiry and checkpoint strike.
    pub model_put_premium: Vec<Vec<Real>>,
    /// Market option vega per expiry and checkpoint strike.
    pub market_vega: Vec<Vec<Real>>,
    /// Market continuous zero-coupon rates at each calibration expiry.
    pub market_zero_rate: Vec<Real>,
    /// Model-implied continuous zero-coupon rates at each calibration expiry.
    pub model_zero_rate: Vec<Real>,
}

/// Single-factor Markov Functional short-rate model (`QuantLib::MarkovFunctional`).
#[derive(Clone)]
pub struct MarkovFunctional {
    base: CalibratedModelBase,
    term_structure: Arc<dyn YieldTermStructure>,
    settings: MarkovFunctionalSettings,
    caplet_calibrated: bool,
    discrete_numeraire: Matrix,
    numeraire_slices: Vec<FlatExtrapolator>,
    reversion: ConstantParameter,
    vol_step_dates: Vec<Date>,
    vol_step_times: Vec<Time>,
    vol_step_times_array: Array,
    volatilities: Vec<Real>,
    numeraire_date: Date,
    numeraire_time: Time,
    swaption_vol: Option<Arc<dyn SwaptionVolatilityStructure>>,
    caplet_vol: Option<Arc<dyn OptionletVolatilityStructure>>,
    swap_index_base: Option<SwapIndex>,
    ibor_index: IborIndex,
    calibration_points: BTreeMap<Date, CalibrationPoint>,
    times: Vec<Time>,
    y: Array,
    normal_integral_x: Array,
    normal_integral_w: Array,
    state_process: Arc<MfStateProcess>,
    arbitrage_indices: Vec<(Size, Size)>,
    forced_arbitrage_indices: Vec<(Size, Size)>,
    digitals_adjustment_factors: Vec<Real>,
    adjustment_factors: Vec<Real>,
    messages: Vec<String>,
}

impl std::fmt::Debug for MarkovFunctional {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MarkovFunctional")
            .field("caplet_calibrated", &self.caplet_calibrated)
            .field("numeraire_date", &self.numeraire_date)
            .field("numeraire_time", &self.numeraire_time)
            .field("calibration_points", &self.calibration_points.len())
            .field("volatilities", &self.volatility().as_slice())
            .finish_non_exhaustive()
    }
}

fn build_flat_cubic_slice(y: &[Real], row: &[Real]) -> Result<FlatExtrapolator> {
    let mut cubic = CubicInterpolation::new(
        y.to_vec(),
        row.to_vec(),
        DerivativeApprox::Spline,
        true,
        BoundaryCondition::Lagrange,
        0.0,
        BoundaryCondition::Lagrange,
        0.0,
    )?;
    Extrapolator::enable_extrapolation(&mut cubic);
    let mut flat = FlatExtrapolator::new(cubic.into())?;
    flat.enable_extrapolation();
    Ok(flat)
}

fn compute_hermite_nodes(n: Size) -> Result<(Array, Array)> {
    let gh = GaussHermiteIntegration::with_order(n)?;
    let mut x = gh.x().clone();
    let mut w = gh.weights().clone();
    for i in 0..x.len() {
        w[i] *= (-x[i] * x[i]).exp() * M_1_SQRTPI;
        x[i] *= M_SQRT2;
    }
    Ok((x, w))
}

fn build_swaption_point(
    swap_idx: &SwapIndex,
    expiry: Date,
    tenor: Period,
) -> Result<CalibrationPoint> {
    let idx = swap_idx.clone_with_tenor(tenor);
    let (fixed_sched, _): (Schedule, Schedule) = idx.fixed_and_floating_schedules(expiry)?;
    let cal = fixed_sched.calendar();
    let bdc = idx.ibor_index().business_day_convention();
    let dc = idx.day_counter();
    let dates = fixed_sched.dates();
    let mut payment_dates = Vec::with_capacity(dates.len().saturating_sub(1));
    let mut year_fractions = Vec::with_capacity(dates.len().saturating_sub(1));
    for k in 1..dates.len() {
        let start = if k == 1 { expiry } else { dates[k - 1] };
        year_fractions.push(dc.year_fraction(start, dates[k]));
        payment_dates.push(cal.adjust(dates[k], bdc));
    }
    Ok(CalibrationPoint {
        is_caplet: false,
        tenor,
        payment_dates,
        year_fractions,
        atm: 0.0,
        annuity: 0.0,
        smile_section: None,
        raw_smile_section: None,
        custom_smile_section: None,
        min_rate_digital: 0.0,
        max_rate_digital: 0.0,
    })
}

fn build_caplet_point(ibor_idx: &IborIndex, expiry: Date) -> Result<CalibrationPoint> {
    let value_date = ibor_idx.value_date(expiry)?;
    let end_date = ibor_idx.fixing_calendar().advance_period(
        value_date,
        ibor_idx.tenor(),
        ibor_idx.business_day_convention(),
        ibor_idx.end_of_month(),
    )?;
    let yf = ibor_idx.day_counter().year_fraction(expiry, end_date);
    Ok(CalibrationPoint {
        is_caplet: true,
        tenor: ibor_idx.tenor(),
        payment_dates: vec![end_date],
        year_fractions: vec![yf],
        atm: 0.0,
        annuity: 0.0,
        smile_section: None,
        raw_smile_section: None,
        custom_smile_section: None,
        min_rate_digital: 0.0,
        max_rate_digital: 0.0,
    })
}

impl MarkovFunctional {
    /// Creates a swaption-smile-calibrated `MarkovFunctional` model.
    #[allow(
    clippy::too_many_arguments,
    reason = "matches QuantLib MarkovFunctional constructor signatures"
)]
    pub fn from_swaption_vol(
        term_structure: Arc<dyn YieldTermStructure>,
        reversion: Real,
        vol_step_dates: Vec<Date>,
        volatilities: Vec<Real>,
        swaption_vol: Arc<dyn SwaptionVolatilityStructure>,
        swaption_expiries: &[Date],
        swaption_tenors: &[Period],
        swap_index_base: SwapIndex,
        mut settings: MarkovFunctionalSettings,
    ) -> Result<Self> {
        ql_require!(
            swaption_expiries.len() == swaption_tenors.len(),
            "number of swaption expiries ({}) differs from number of swaption tenors ({})",
            swaption_expiries.len(),
            swaption_tenors.len()
        );
        ql_require!(
            !swaption_expiries.is_empty(),
            "need at least one swaption expiry to calibrate numeraire"
        );
        settings.validate()?;
        let ibor_index = swap_index_base.ibor_index().clone();
        Self::build(
            term_structure,
            reversion,
            vol_step_dates,
            volatilities,
            Some(swaption_vol),
            None,
            swaption_expiries,
            swaption_tenors,
            Some(swap_index_base),
            ibor_index,
            settings,
        )
    }

    /// Creates a caplet-smile-calibrated `MarkovFunctional` model.
    #[allow(
    clippy::too_many_arguments,
    reason = "matches QuantLib MarkovFunctional constructor signatures"
)]
    pub fn from_caplet_vol(
        term_structure: Arc<dyn YieldTermStructure>,
        reversion: Real,
        vol_step_dates: Vec<Date>,
        volatilities: Vec<Real>,
        caplet_vol: Arc<dyn OptionletVolatilityStructure>,
        caplet_expiries: &[Date],
        ibor_index: IborIndex,
        mut settings: MarkovFunctionalSettings,
    ) -> Result<Self> {
        ql_require!(
            !caplet_expiries.is_empty(),
            "need at least one caplet expiry to calibrate numeraire"
        );
        settings.validate()?;
        Self::build(
            term_structure,
            reversion,
            vol_step_dates,
            volatilities,
            None,
            Some(caplet_vol),
            caplet_expiries,
            &[],
            None,
            ibor_index,
            settings,
        )
    }

    #[allow(
    clippy::too_many_arguments,
    reason = "matches QuantLib MarkovFunctional constructor signatures"
)]
    fn build(
        term_structure: Arc<dyn YieldTermStructure>,
        reversion: Real,
        vol_step_dates: Vec<Date>,
        volatilities: Vec<Real>,
        swaption_vol: Option<Arc<dyn SwaptionVolatilityStructure>>,
        caplet_vol: Option<Arc<dyn OptionletVolatilityStructure>>,
        expiries: &[Date],
        tenors: &[Period],
        swap_index_base: Option<SwapIndex>,
        ibor_index: IborIndex,
        settings: MarkovFunctionalSettings,
    ) -> Result<Self> {
        let caplet_calibrated = caplet_vol.is_some();
        let (normal_integral_x, normal_integral_w) =
            compute_hermite_nodes(settings.gauss_hermite_points)?;

        let mut calibration_points = BTreeMap::new();
        if caplet_calibrated {
            for &exp in expiries {
                ql_require!(
                    !calibration_points.contains_key(&exp),
                    "caplet expiry ({exp}) occurs more than once in calibration set"
                );
                calibration_points.insert(exp, build_caplet_point(&ibor_index, exp)?);
            }
        } else {
            let swap_base = swap_index_base
                .as_ref()
                .ok_or_else(|| QlError::InvalidArgument("missing swap_index_base".into()))?;
            for (&exp, &ten) in expiries.iter().zip(tenors.iter()) {
                ql_require!(
                    !calibration_points.contains_key(&exp),
                    "swaption expiry ({exp}) occurs more than once in calibration set"
                );
                calibration_points.insert(exp, build_swaption_point(swap_base, exp, ten)?);
            }
        }

        let reversion_param = ConstantParameter::with_value(reversion, Arc::new(NoConstraint))?;
        let mut model = Self {
            base: CalibratedModelBase::new(1),
            term_structure,
            settings,
            caplet_calibrated,
            discrete_numeraire: Matrix::default(),
            numeraire_slices: Vec::new(),
            reversion: reversion_param,
            vol_step_dates,
            vol_step_times: Vec::new(),
            vol_step_times_array: Array::default(),
            volatilities,
            numeraire_date: Date::min_date(),
            numeraire_time: 0.0,
            swaption_vol,
            caplet_vol,
            swap_index_base,
            ibor_index,
            calibration_points,
            times: Vec::new(),
            y: Array::default(),
            normal_integral_x,
            normal_integral_w,
            state_process: Arc::new(MfStateProcess::new(
                reversion,
                Array::default(),
                Array::from_elem(1, 1.0),
            )?),
            arbitrage_indices: Vec::new(),
            forced_arbitrage_indices: Vec::new(),
            digitals_adjustment_factors: Vec::new(),
            adjustment_factors: Vec::new(),
            messages: Vec::new(),
        };
        model.initialize()?;
        Ok(model)
    }

    fn chain_calibration_points(&mut self) -> Result<()> {
        let mut done = false;
        self.numeraire_date = Date::min_date();
        while !done {
            let mut numeraire_known = self.numeraire_date;
            done = true;
            let mut next_point: Option<(Date, Option<Period>)> = None;
            for (idx, (&exp, point)) in self.calibration_points.iter().rev().enumerate() {
                if let Some(&last_pay) = point.payment_dates.last()
                    && last_pay > self.numeraire_date
                {
                    self.numeraire_date = last_pay;
                    numeraire_known = last_pay;
                    done = idx == 0;
                    if !done {
                        break;
                    }
                }
                for &pay in point.payment_dates.iter().rev() {
                    if pay < numeraire_known {
                        if self.caplet_calibrated {
                            next_point = Some((pay, None));
                        } else {
                            let swap_base = self.swap_index_base.as_ref().ok_or_else(|| {
                                QlError::InvalidOperation("missing swap_index_base".into())
                            })?;
                            let days =
                                Real::from(numeraire_known.serial_number() - pay.serial_number());
                            let mut months = ((days / 365.25) * 12.0).floor().max(1.0) as i32;
                            let val_date = swap_base.value_date(pay)?;
                            while swap_base
                                .clone_with_tenor(Period::new(months, TimeUnit::Months))
                                .maturity_date(val_date)?
                                < numeraire_known
                            {
                                months += 1;
                            }
                            next_point = Some((pay, Some(Period::new(months, TimeUnit::Months))));
                        }
                        done = false;
                        break;
                    }
                }
                if !done {
                    break;
                }
                numeraire_known = exp;
            }
            if let Some((exp, maybe_tenor)) = next_point {
                ql_require!(
                    !self.calibration_points.contains_key(&exp),
                    "expiry ({exp}) occurs more than once while chaining numeraire calibration set"
                );
                let pt = match maybe_tenor {
                    None => build_caplet_point(&self.ibor_index, exp)?,
                    Some(ten) => {
                        let swap_base = self.swap_index_base.as_ref().ok_or_else(|| {
                            QlError::InvalidOperation("missing swap_index_base".into())
                        })?;
                        build_swaption_point(swap_base, exp, ten)?
                    }
                };
                self.calibration_points.insert(exp, pt);
            }
        }
        Ok(())
    }

    fn update_times1(&mut self) -> Result<()> {
        self.vol_step_times.clear();
        for (j, &date) in self.vol_step_dates.iter().enumerate() {
            let t = self.term_structure.time_from_reference(date);
            if j == 0 {
                ql_require!(t > 0.0, "volsteptimes must be positive ({t})");
            } else {
                ql_require!(
                    t > self.vol_step_times[j - 1],
                    "volsteptimes must be strictly increasing ({}@{} , {t}@{j})",
                    self.vol_step_times[j - 1],
                    j - 1
                );
            }
            self.vol_step_times.push(t);
        }
        self.vol_step_times_array = Array::from_vec(self.vol_step_times.clone());
        Ok(())
    }

    fn update_times2(&mut self) -> Result<()> {
        self.numeraire_time = self.term_structure.time_from_reference(self.numeraire_date);
        self.times.clear();
        self.times.push(0.0);
        for &exp in self.calibration_points.keys() {
            self.times
                .push(self.term_structure.time_from_reference(exp));
        }
        self.times.push(self.numeraire_time);
        ql_require!(
            self.volatilities.len() == self.vol_step_times.len() + 1,
            "there must be n+1 volatilities ({}) for n volatility step times ({})",
            self.volatilities.len(),
            self.vol_step_times.len()
        );
        Ok(())
    }

    fn initialize(&mut self) -> Result<()> {
        self.messages.push("initializing".to_string());
        self.update_times1()?;
        self.chain_calibration_points()?;
        self.update_times2()?;

        let rev_val = self.reversion.value(0.0);
        let sigma_p = PiecewiseConstantParameter::with_values(
            &self.vol_step_times,
            Array::from_vec(self.volatilities.clone()),
            Arc::new(PositiveConstraint),
        )?
        .into_parameter();
        self.state_process = Arc::new(MfStateProcess::new(
            rev_val,
            self.vol_step_times_array.clone(),
            sigma_p.params().clone(),
        )?);
        self.base.set_argument(0, sigma_p)?;

        self.y = self.y_grid_standard(self.settings.y_std_devs, self.settings.y_grid_points)?;
        let n_rows = self.times.len();
        let n_cols = 2 * self.settings.y_grid_points + 1;
        self.discrete_numeraire = Matrix::from_elem(n_rows, n_cols, 1.0);
        self.numeraire_slices.clear();
        for i in 0..n_rows {
            let row = self.discrete_numeraire.row(i);
            self.numeraire_slices
                .push(build_flat_cubic_slice(self.y.as_slice(), row.as_slice())?);
        }

        self.update_smiles()?;
        self.update_numeraire_tabulation()?;
        Ok(())
    }

    fn pretreat_smile(
        &self,
        expiry: Date,
        atm: Real,
        raw_section: Arc<dyn SmileSection>,
        forced: Option<(Size, Size)>,
    ) -> Result<PretreatedSmile> {
        let adj = self.settings.adjustments;
        let (forced_left, forced_right) = match forced {
            Some((l, r)) => (Some(l), Some(r)),
            None => (None, None),
        };
        if adj.contains(MarkovFunctionalAdjustments::KAHALE_SMILE) {
            let k_sec = Arc::new(KahaleSmileSection::new(
                raw_section,
                Some(atm),
                adj.contains(MarkovFunctionalAdjustments::KAHALE_INTERPOLATION),
                adj.contains(MarkovFunctionalAdjustments::SMILE_EXPONENTIAL_EXTRAPOLATION),
                adj.contains(MarkovFunctionalAdjustments::SMILE_DELETE_ARBITRAGE_POINTS),
                &self.settings.smile_moneyness_checkpoints,
                self.settings.digital_gap,
                forced_left,
                forced_right,
            )?);
            let indices = k_sec.core_indices();
            return Ok((k_sec, None, indices));
        }

        if adj.contains(MarkovFunctionalAdjustments::SABR_SMILE) {
            let ssutils = SmileSectionUtils::new(
                raw_section.as_ref(),
                &self.settings.smile_moneyness_checkpoints,
                Some(atm),
                false,
            )?;
            let mut k = ssutils.strike_grid().to_vec();
            if !k.is_empty() {
                k.remove(0);
            }
            ql_require!(
                raw_section.volatility_type() == VolatilityType::ShiftedLognormal,
                "MarkovFunctional: SABR calibration to normal input volatilities is not supported"
            );
            ql_require!(
                k.len() >= 4,
                "for sabr calibration at least 4 points are needed (is {})",
                k.len()
            );
            let mut v = Vec::with_capacity(k.len());
            for &strike in &k {
                v.push(raw_section.volatility(strike)?);
            }
            let sabr_sec = Arc::new(SabrInterpolatedSmileSection::new(
                expiry,
                self.term_structure.reference_date(),
                atm,
                k,
                false,
                raw_section.volatility(atm)?,
                &v,
                [Some(0.03), Some(0.80), Some(0.50), Some(0.00)],
                [false, false, false, false],
                true,
                None,
                None,
                DayCounter::new(Actual365Fixed::new()),
                raw_section.shift(),
            )?);
            let k_sec = Arc::new(KahaleSmileSection::new(
                sabr_sec,
                Some(atm),
                false,
                adj.contains(MarkovFunctionalAdjustments::SMILE_EXPONENTIAL_EXTRAPOLATION),
                adj.contains(MarkovFunctionalAdjustments::SMILE_DELETE_ARBITRAGE_POINTS),
                &self.settings.smile_moneyness_checkpoints,
                self.settings.digital_gap,
                forced_left,
                forced_right,
            )?);
            let indices = k_sec.core_indices();
            return Ok((k_sec, None, indices));
        }

        if adj.contains(MarkovFunctionalAdjustments::CUSTOM_SMILE) {
            let factory =
                self.settings.custom_smile_factory.as_ref().ok_or_else(|| {
                    QlError::InvalidOperation("missing CustomSmileFactory".into())
                })?;
            let custom = factory.smile_section(raw_section, atm)?;
            return Ok((
                custom.clone() as Arc<dyn SmileSection>,
                Some(custom),
                (Size::MAX, Size::MAX),
            ));
        }

        Ok((raw_section, None, (0, 0)))
    }

    fn update_smiles(&mut self) -> Result<()> {
        self.messages.push("updating smiles".to_string());
        self.arbitrage_indices.clear();
        let expiries: Vec<Date> = self.calibration_points.keys().rev().copied().collect();

        for (point_index, expiry) in expiries.into_iter().enumerate() {
            let (is_caplet, tenor, pay_dates, yfs) = {
                let pt = &self.calibration_points[&expiry];
                (
                    pt.is_caplet,
                    pt.tenor,
                    pt.payment_dates.clone(),
                    pt.year_fractions.clone(),
                )
            };
            let (atm, annuity, base_smile) = if is_caplet {
                let ann = yfs[0] * self.term_structure.discount(pay_dates[0], true)?;
                let atm_rate = (self.term_structure.discount(expiry, true)?
                    - self.term_structure.discount(pay_dates[0], true)?)
                    / ann;
                let cap_v = self
                    .caplet_vol
                    .as_ref()
                    .ok_or_else(|| QlError::InvalidOperation("missing caplet_vol".into()))?;
                (atm_rate, ann, cap_v.smile_section(expiry, true)?)
            } else {
                let mut ann = 0.0;
                for (&pd, &yf) in pay_dates.iter().zip(yfs.iter()) {
                    ann += yf * self.term_structure.discount(pd, true)?;
                }
                let atm_rate = (self.term_structure.discount(expiry, true)?
                    - self
                        .term_structure
                        .discount(pay_dates[pay_dates.len() - 1], true)?)
                    / ann;
                let swp_v = self
                    .swaption_vol
                    .as_ref()
                    .ok_or_else(|| QlError::InvalidOperation("missing swaption_vol".into()))?;
                (atm_rate, ann, swp_v.smile_section(expiry, tenor, true)?)
            };

            let raw_section: Arc<dyn SmileSection> =
                Arc::new(AtmSmileSection::new(base_smile, Some(atm)));
            let forced = self.forced_arbitrage_indices.get(point_index).copied();
            let (smile_section, custom_smile, arb_idx) =
                self.pretreat_smile(expiry, atm, Arc::clone(&raw_section), forced)?;
            self.arbitrage_indices.push(arb_idx);

            let (min_dig, max_dig) = if self
                .settings
                .adjustments
                .contains(MarkovFunctionalAdjustments::CUSTOM_SMILE)
            {
                (0.0, 0.0)
            } else {
                let shift = smile_section.shift();
                let lo = smile_section.digital_option_price(
                    self.settings.lower_rate_bound - shift,
                    OptionType::Call,
                    annuity,
                    self.settings.digital_gap,
                )?;
                let hi = smile_section.digital_option_price(
                    self.settings.upper_rate_bound - shift,
                    OptionType::Call,
                    annuity,
                    self.settings.digital_gap,
                )?;
                (lo, hi)
            };

            if let Some(pt) = self.calibration_points.get_mut(&expiry) {
                pt.atm = atm;
                pt.annuity = annuity;
                pt.raw_smile_section = Some(raw_section);
                pt.smile_section = Some(smile_section);
                pt.custom_smile_section = custom_smile;
                pt.min_rate_digital = min_dig;
                pt.max_rate_digital = max_dig;
            }
        }
        Ok(())
    }

    fn compute_integral_increment(
        &self,
        annuity_spline: &CubicInterpolation,
        discrete_deflated_annuities: &Array,
        j: Size,
    ) -> Real {
        let adj = self.settings.adjustments;
        let ca = annuity_spline.a_coefficients();
        let cb = annuity_spline.b_coefficients();
        let cc = annuity_spline.c_coefficients();
        let n = self.y.len();
        if j == n - 1 {
            if adj.contains(MarkovFunctionalAdjustments::NO_PAYOFF_EXTRAPOLATION) {
                0.0
            } else if adj.contains(MarkovFunctionalAdjustments::EXTRAPOLATE_PAYOFF_FLAT) {
                gaussian_shifted_polynomial_integral(
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    discrete_deflated_annuities[j - 1],
                    self.y[j - 1],
                    self.y[j],
                    100.0,
                )
            } else {
                gaussian_shifted_polynomial_integral(
                    0.0,
                    cc[j - 1],
                    cb[j - 1],
                    ca[j - 1],
                    discrete_deflated_annuities[j - 1],
                    self.y[j - 1],
                    self.y[j],
                    100.0,
                )
            }
        } else {
            gaussian_shifted_polynomial_integral(
                0.0,
                cc[j],
                cb[j],
                ca[j],
                discrete_deflated_annuities[j],
                self.y[j],
                self.y[j],
                self.y[j + 1],
            )
        }
    }

    fn invert_swap_rate(
        &self,
        pt: &CalibrationPoint,
        t_idx: Time,
        j: Size,
        digital: Real,
        prev_rate: Real,
        msgs: &mut Vec<String>,
    ) -> Result<Real> {
        let adj = self.settings.adjustments;
        let mut check = true;
        let mut swap_rate = if adj.contains(MarkovFunctionalAdjustments::CUSTOM_SMILE) {
            pt.custom_smile_section
                .as_ref()
                .ok_or_else(|| QlError::InvalidOperation("missing CustomSmileSection".into()))?
                .inverse_digital_call(digital, pt.annuity)?
        } else if digital >= pt.min_rate_digital {
            check = false;
            let raw_shift = pt.raw_smile_section.as_ref().map_or(0.0, |s| s.shift());
            self.settings.lower_rate_bound - raw_shift
        } else if digital <= pt.max_rate_digital {
            check = false;
            self.settings.upper_rate_bound
        } else {
            let raw_shift = pt.raw_smile_section.as_ref().map_or(0.0, |s| s.shift());
            self.market_swap_rate(pt, digital, prev_rate, raw_shift)?
        };
        if check && j < self.y.len() - 1 && swap_rate > prev_rate {
            msgs.push(format!(
                "WARNING: swap rate decreasing in y at t={t_idx}, j={j}: {swap_rate} > {prev_rate}, resetting"
            ));
            swap_rate = prev_rate;
        }
        Ok(swap_rate)
    }

    fn update_numeraire_slice(&mut self, idx: Size, expiry: Date, numeraire0: Real) -> Result<()> {
        let pt = self.calibration_points[&expiry].clone();
        let t_idx = self.times[idx];
        let normalization = self.term_structure.discount_time(t_idx, true)? / numeraire0;

        let mut discrete_deflated_annuities = Array::from_elem(self.y.len(), 0.0);
        let mut deflated_final_payments = Array::from_elem(self.y.len(), 0.0);
        for (&pd, &yf) in pt.payment_dates.iter().zip(pt.year_fractions.iter()) {
            let t_pay = self.term_structure.time_from_reference(pd);
            deflated_final_payments = self.deflated_zerobond_array(t_pay, t_idx, &self.y)?;
            for k in 0..self.y.len() {
                discrete_deflated_annuities[k] += deflated_final_payments[k] * yf;
            }
        }

        let annuity_spline = CubicInterpolation::new(
            self.y.as_slice().to_vec(),
            discrete_deflated_annuities.as_slice().to_vec(),
            DerivativeApprox::Spline,
            true,
            BoundaryCondition::Lagrange,
            0.0,
            BoundaryCondition::Lagrange,
            0.0,
        )?;

        let adj = self.settings.adjustments;
        let mut digitals_corr = 1.0;
        self.digitals_adjustment_factors.insert(0, digitals_corr);
        let mut digital = 0.0;
        let max_c = usize::from(adj.contains(MarkovFunctionalAdjustments::ADJUST_DIGITALS)) + 1;
        let mut new_row = vec![1.0; self.y.len()];

        for c in 0..max_c {
            if c == 1 {
                digitals_corr = pt.annuity / digital;
                self.digitals_adjustment_factors[0] = digitals_corr;
            }
            digital = 0.0;
            let mut swap_rate0 = self.settings.upper_rate_bound / 2.0;
            for j in (0..self.y.len()).rev() {
                let mut integral = self.compute_integral_increment(
                    &annuity_spline,
                    &discrete_deflated_annuities,
                    j,
                );
                if integral < 0.0 {
                    self.messages.push(format!(
                        "WARNING: integral for digitalPrice is negative for j={j} ({integral}) --- reset to zero"
                    ));
                    integral = 0.0;
                }
                digital += integral * numeraire0 * digitals_corr;
                let mut msgs = Vec::new();
                let swap_rate =
                    self.invert_swap_rate(&pt, t_idx, j, digital, swap_rate0, &mut msgs)?;
                self.messages.extend(msgs);
                swap_rate0 = swap_rate;
                let num = 1.0
                    / (swap_rate * discrete_deflated_annuities[j] + deflated_final_payments[j])
                        .max(1.0e-6);
                new_row[j] = num * normalization;
            }
        }

        for (j, &val) in new_row.iter().enumerate() {
            self.discrete_numeraire[(idx, j)] = val;
        }

        if adj.contains(MarkovFunctionalAdjustments::ADJUST_YTS) {
            let row_before = self.discrete_numeraire.row(idx);
            self.numeraire_slices[idx] =
                build_flat_cubic_slice(self.y.as_slice(), row_before.as_slice())?;
            let model_def_zb = self.deflated_zerobond(t_idx, 0.0, 0.0)?;
            let mkt_def_zb = self.term_structure.discount_time(t_idx, true)?
                / self
                    .term_structure
                    .discount_time(self.numeraire_time, true)?;
            let factor = model_def_zb / mkt_def_zb;
            for j in 0..self.y.len() {
                self.discrete_numeraire[(idx, j)] *= factor;
            }
            self.adjustment_factors.insert(0, factor);
        } else {
            self.adjustment_factors.insert(0, 1.0);
        }
        let row_after = self.discrete_numeraire.row(idx);
        self.numeraire_slices[idx] =
            build_flat_cubic_slice(self.y.as_slice(), row_after.as_slice())?;
        Ok(())
    }

    fn update_numeraire_tabulation(&mut self) -> Result<()> {
        self.messages
            .push("updating numeraire tabulation".to_string());
        self.adjustment_factors.clear();
        self.digitals_adjustment_factors.clear();
        let numeraire0 = self
            .term_structure
            .discount_time(self.numeraire_time, true)?;
        let expiries: Vec<Date> = self.calibration_points.keys().rev().copied().collect();
        let mut idx = self.times.len() - 2;
        for expiry in expiries {
            self.update_numeraire_slice(idx, expiry, numeraire0)?;
            idx = idx.saturating_sub(1);
        }
        Ok(())
    }

    fn market_swap_rate(
        &self,
        pt: &CalibrationPoint,
        digital_price: Real,
        guess: Real,
        shift: Real,
    ) -> Result<Real> {
        let smile = pt
            .smile_section
            .as_ref()
            .ok_or_else(|| QlError::InvalidOperation("missing SmileSection".into()))?;
        let lo = self.settings.lower_rate_bound - shift;
        let hi = self.settings.upper_rate_bound;
        let start = guess.min(hi - 1.0e-5).max(lo + 1.0e-5);
        let gap = self.settings.digital_gap;
        let annuity = pt.annuity;

        let solver = Brent::new();
        let mut inner_err: Option<QlError> = None;
        let sol = solver.solve_with_bracket(
            |strike| {
                if inner_err.is_some() {
                    return 0.0;
                }
                match smile.digital_option_price(strike, OptionType::Call, annuity, gap) {
                    Ok(v) => v - digital_price,
                    Err(e) => {
                        inner_err = Some(e);
                        0.0
                    }
                }
            },
            self.settings.market_rate_accuracy,
            start,
            lo,
            hi,
        );
        if let Some(err) = inner_err {
            return Err(err);
        }
        sol
    }

    /// Evaluates the numeraire vector $N(t, y_j)$ across `y`.
    pub fn numeraire_array(&self, t: Time, y: &Array) -> Result<Array> {
        let d_num0 = self
            .term_structure
            .discount_time(self.numeraire_time, true)?;
        if t < QL_EPSILON {
            return Ok(Array::from_elem(y.len(), d_num0));
        }
        let inv_norm = d_num0 / self.term_structure.discount_time(t, true)?;
        let last_t = self.times[self.times.len() - 1];
        let tz = t.min(last_t);
        let upper = self.times[..self.times.len() - 1].partition_point(|&ti| ti <= t);
        let i = upper.min(self.times.len() - 1).max(1);
        let ta = self.times[i - 1];
        let tb = self.times[i];
        let dt = tb - ta;
        let mut res = Array::new(y.len());
        for (j, &yj) in y.iter().enumerate() {
            let na = self.numeraire_slices[i - 1].value_with_extrapolation(yj, true)?;
            let nb = self.numeraire_slices[i].value_with_extrapolation(yj, true)?;
            res[j] = inv_norm / ((tz - ta) / nb + (tb - tz) / na) * dt;
        }
        Ok(res)
    }

    /// Evaluates the deflated zero-coupon bond $P(t, T, y) / N(t, y)$ across `y`.
    pub fn deflated_zerobond_array(&self, t_mat: Time, t: Time, y: &Array) -> Result<Array> {
        let mut result = Array::from_elem(y.len(), 0.0);
        let sd_0_t = self.state_process.std_deviation(0.0, 0.0, t);
        let sd_0_big = self.state_process.std_deviation(0.0, 0.0, t_mat);
        let sd_t_big = self.state_process.std_deviation(t, 0.0, t_mat - t);
        let n_gh = self.settings.gauss_hermite_points;
        let mut ya = Array::new(n_gh);
        for (j, &yj) in y.iter().enumerate() {
            for i in 0..n_gh {
                ya[i] = (yj * sd_0_t + sd_t_big * self.normal_integral_x[i]) / sd_0_big;
            }
            let res = self.numeraire_array(t_mat, &ya)?;
            let mut sum = 0.0;
            for i in 0..n_gh {
                sum += self.normal_integral_w[i] / res[i];
            }
            result[j] = sum;
        }
        Ok(result)
    }

    /// Evaluates the zero-coupon bond $P(t, T, y)$ across `y`.
    pub fn zerobond_array(&self, t_mat: Time, t: Time, y: &Array) -> Result<Array> {
        let def = self.deflated_zerobond_array(t_mat, t, y)?;
        let num = self.numeraire_array(t, y)?;
        let mut out = Array::new(y.len());
        for i in 0..y.len() {
            out[i] = def[i] * num[i];
        }
        Ok(out)
    }

    /// Evaluates the deflated zero-coupon bond $P(t, T, y) / N(t, y)$ at scalar `y`.
    pub fn deflated_zerobond(&self, t_mat: Time, t: Time, y: Real) -> Result<Real> {
        let ya = Array::from_elem(1, y);
        Ok(self.deflated_zerobond_array(t_mat, t, &ya)?[0])
    }

    /// Returns the calibrated model settings.
    #[must_use]
    pub const fn model_settings(&self) -> &MarkovFunctionalSettings {
        &self.settings
    }

    /// Returns the terminal numeraire calibration date.
    #[must_use]
    pub const fn numeraire_date(&self) -> Date {
        self.numeraire_date
    }

    /// Returns the terminal numeraire time in years from reference date.
    #[must_use]
    pub const fn numeraire_time(&self) -> Time {
        self.numeraire_time
    }

    /// Returns the calibrated piecewise state-process volatility vector.
    #[must_use]
    pub fn volatility(&self) -> &Array {
        self.base.arguments()[0].params()
    }

    /// Returns the `(left_index, right_index)` arbitrage-free core indices detected per slice.
    #[must_use]
    pub fn arbitrage_indices(&self) -> &[(Size, Size)] {
        &self.arbitrage_indices
    }

    /// Overrides the core smile indices and rebuilds smiles and numeraire tabulation.
    pub fn force_arbitrage_indices(&mut self, indices: Vec<(Size, Size)>) -> Result<()> {
        self.forced_arbitrage_indices = indices;
        self.update_smiles()?;
        self.update_numeraire_tabulation()
    }

    /// Returns the calibration parameter mask fixing the first volatility (`FixedFirstVolatility`).
    #[must_use]
    pub fn fixed_first_volatility(&self) -> Vec<bool> {
        let mut mask = vec![false; self.volatilities.len()];
        if !mask.is_empty() {
            mask[0] = true;
        }
        mask
    }

    fn forward_rate_internal(
        &self,
        fixing: Date,
        reference_date: Option<Date>,
        y: Real,
        zero_fixing_days: bool,
    ) -> Result<Rate> {
        let value_date = if zero_fixing_days {
            fixing
        } else {
            self.ibor_index.value_date(fixing)?
        };
        let std_val = self.ibor_index.value_date(fixing)?;
        let end_date = self.ibor_index.fixing_calendar().advance_period(
            std_val,
            self.ibor_index.tenor(),
            self.ibor_index.business_day_convention(),
            self.ibor_index.end_of_month(),
        )?;
        let dcf = self
            .ibor_index
            .day_counter()
            .year_fraction(value_date, end_date);
        let d_val = self.zerobond_date(value_date, reference_date, y, None)?;
        let d_end = self.zerobond_date(end_date, reference_date, y, None)?;
        Ok((d_val - d_end) / (dcf * d_end))
    }

    fn swap_annuity_internal(
        &self,
        fixing: Date,
        tenor: Period,
        reference_date: Option<Date>,
        y: Real,
        zero_fixing_days: bool,
    ) -> Result<Real> {
        let swap_base = self
            .swap_index_base
            .as_ref()
            .ok_or_else(|| QlError::InvalidOperation("no swap index given".into()))?
            .clone_with_tenor(tenor);
        let (fixed_sched, _) = swap_base.fixed_and_floating_schedules(fixing)?;
        let cal = fixed_sched.calendar();
        let bdc = swap_base.ibor_index().business_day_convention();
        let dc = swap_base.day_counter();
        let dates = fixed_sched.dates();
        let mut annuity = 0.0;
        for j in 1..dates.len() {
            let start = if j == 1 && zero_fixing_days {
                fixing
            } else {
                dates[j - 1]
            };
            let pay = cal.adjust(dates[j], bdc);
            annuity += self.zerobond_date(pay, reference_date, y, None)?
                * dc.year_fraction(start, dates[j]);
        }
        Ok(annuity)
    }

    fn swap_rate_internal(
        &self,
        fixing: Date,
        tenor: Period,
        reference_date: Option<Date>,
        y: Real,
        zero_fixing_days: bool,
    ) -> Result<Rate> {
        let swap_base = self
            .swap_index_base
            .as_ref()
            .ok_or_else(|| QlError::InvalidOperation("no swap index given".into()))?
            .clone_with_tenor(tenor);
        let (fixed_sched, _) = swap_base.fixed_and_floating_schedules(fixing)?;
        let cal = fixed_sched.calendar();
        let bdc = swap_base.ibor_index().business_day_convention();
        let annuity =
            self.swap_annuity_internal(fixing, tenor, reference_date, y, zero_fixing_days)?;
        let dates = fixed_sched.dates();
        let first = if zero_fixing_days { fixing } else { dates[0] };
        let last = cal.adjust(dates[dates.len() - 1], bdc);
        Ok((self.zerobond_date(first, reference_date, y, None)?
            - self.zerobond_date(last, reference_date, y, None)?)
            / annuity)
    }

    fn swaption_price_internal(
        &self,
        option_type: OptionType,
        expiry: Date,
        tenor: Period,
        strike: Rate,
        zero_fixing_days: bool,
    ) -> Result<Real> {
        let fixing_time = self.term_structure.time_from_reference(expiry);
        let yg = self.y_grid(
            self.settings.y_std_devs,
            self.settings.y_grid_points,
            fixing_time,
            0.0,
            0.0,
        )?;
        let z = self.y_grid_standard(self.settings.y_std_devs, self.settings.y_grid_points)?;
        let sign = option_type.sign();
        let mut p = Vec::with_capacity(yg.len());
        for &yi in yg.as_slice() {
            let ann =
                self.swap_annuity_internal(expiry, tenor, Some(expiry), yi, zero_fixing_days)?;
            let atm = self.swap_rate_internal(expiry, tenor, Some(expiry), yi, zero_fixing_days)?;
            let num = self.numeraire(fixing_time, yi, None)?;
            p.push(ann * (sign * (atm - strike)).max(0.0) / num);
        }
        let price = integrate_gaussian_cubic_payoff(
            z.as_slice(),
            &p,
            !self
                .settings
                .adjustments
                .contains(MarkovFunctionalAdjustments::NO_PAYOFF_EXTRAPOLATION),
            self.settings
                .adjustments
                .contains(MarkovFunctionalAdjustments::EXTRAPOLATE_PAYOFF_FLAT),
            option_type,
        )?;
        Ok(self.numeraire(0.0, 0.0, None)? * price)
    }

    fn caplet_price_internal(
        &self,
        option_type: OptionType,
        expiry: Date,
        strike: Rate,
        zero_fixing_days: bool,
    ) -> Result<Real> {
        let fixing_time = self.term_structure.time_from_reference(expiry);
        let yg = self.y_grid(
            self.settings.y_std_devs,
            self.settings.y_grid_points,
            fixing_time,
            0.0,
            0.0,
        )?;
        let z = self.y_grid_standard(self.settings.y_std_devs, self.settings.y_grid_points)?;
        let value_date = self.ibor_index.value_date(expiry)?;
        let end_date = self.ibor_index.fixing_calendar().advance_period(
            value_date,
            self.ibor_index.tenor(),
            self.ibor_index.business_day_convention(),
            self.ibor_index.end_of_month(),
        )?;
        let start = if zero_fixing_days { expiry } else { value_date };
        let dcf = self.ibor_index.day_counter().year_fraction(start, end_date);
        let sign = option_type.sign();
        let mut p = Vec::with_capacity(yg.len());
        for &yi in yg.as_slice() {
            let ann = self.zerobond_date(end_date, Some(expiry), yi, None)? * dcf;
            let atm = self.forward_rate_internal(expiry, Some(expiry), yi, zero_fixing_days)?;
            let num = self.numeraire(fixing_time, yi, None)?;
            p.push(ann * (sign * (atm - strike)).max(0.0) / num);
        }
        let price = integrate_gaussian_cubic_payoff(
            z.as_slice(),
            &p,
            !self
                .settings
                .adjustments
                .contains(MarkovFunctionalAdjustments::NO_PAYOFF_EXTRAPOLATION),
            self.settings
                .adjustments
                .contains(MarkovFunctionalAdjustments::EXTRAPOLATE_PAYOFF_FLAT),
            option_type,
        )?;
        Ok(self.numeraire(0.0, 0.0, None)? * price)
    }

    fn evaluate_point_smile_output(
        &self,
        expiry: Date,
        pt: &CalibrationPoint,
    ) -> Result<PointSmileOutput> {
        let sec = pt
            .smile_section
            .as_ref()
            .ok_or_else(|| QlError::InvalidOperation("missing SmileSection".into()))?;
        let raw_sec = pt
            .raw_smile_section
            .as_ref()
            .ok_or_else(|| QlError::InvalidOperation("missing raw SmileSection".into()))?;
        let ssutils = SmileSectionUtils::new(
            sec.as_ref(),
            &self.settings.smile_moneyness_checkpoints,
            Some(pt.atm),
            false,
        )?;
        let shift = sec.shift();
        let money = ssutils.money_grid();
        let mut out = PointSmileOutput {
            strikes: Vec::with_capacity(money.len()),
            mkt_raw_call: Vec::with_capacity(money.len()),
            mkt_raw_put: Vec::with_capacity(money.len()),
            mkt_call: Vec::with_capacity(money.len()),
            mkt_put: Vec::with_capacity(money.len()),
            mdl_call: Vec::with_capacity(money.len()),
            mdl_put: Vec::with_capacity(money.len()),
            vega: Vec::with_capacity(money.len()),
        };

        for &m_val in money {
            let k = if sec.volatility_type() == VolatilityType::Normal {
                pt.atm + m_val
            } else {
                m_val * (pt.atm + shift) - shift
            };
            out.strikes.push(k);
            out.mkt_raw_call.push(
                raw_sec
                    .option_price(k, OptionType::Call, pt.annuity)
                    .unwrap_or(0.0),
            );
            out.mkt_raw_put.push(
                raw_sec
                    .option_price(k, OptionType::Put, pt.annuity)
                    .unwrap_or(0.0),
            );
            out.mkt_call
                .push(sec.option_price(k, OptionType::Call, pt.annuity)?);
            out.mkt_put
                .push(sec.option_price(k, OptionType::Put, pt.annuity)?);
            if pt.is_caplet {
                out.mdl_call
                    .push(self.caplet_price_internal(OptionType::Call, expiry, k, true)?);
                out.mdl_put
                    .push(self.caplet_price_internal(OptionType::Put, expiry, k, true)?);
            } else {
                out.mdl_call.push(self.swaption_price_internal(
                    OptionType::Call,
                    expiry,
                    pt.tenor,
                    k,
                    true,
                )?);
                out.mdl_put.push(self.swaption_price_internal(
                    OptionType::Put,
                    expiry,
                    pt.tenor,
                    k,
                    true,
                )?);
            }
            out.vega.push(sec.vega(k, pt.annuity)?);
        }
        Ok(out)
    }

    /// Computes detailed smile-fit and yield-curve diagnostic outputs (`QuantLib::MarkovFunctional::modelOutputs`).
    pub fn model_outputs(&self) -> Result<MarkovFunctionalOutputs> {
        let n_pts = self.calibration_points.len();
        let mut expiries = Vec::with_capacity(n_pts);
        let mut tenors = Vec::with_capacity(n_pts);
        let mut atm = Vec::with_capacity(n_pts);
        let mut annuity = Vec::with_capacity(n_pts);
        let mut market_zero_rate = Vec::with_capacity(n_pts);
        let mut model_zero_rate = Vec::with_capacity(n_pts);
        for i in 1..(self.times.len() - 1) {
            let ti = self.times[i];
            let zr = self
                .term_structure
                .zero_rate_time(ti, Compounding::Continuous, Frequency::Annual, true)?
                .rate();
            market_zero_rate.push(zr);
            model_zero_rate.push(-(self.zerobond(ti, 1.0e-10, 0.0, None)?).ln() / ti);
        }

        let mut smile_strikes = Vec::with_capacity(n_pts);
        let mut market_call_premium = Vec::with_capacity(n_pts);
        let mut market_put_premium = Vec::with_capacity(n_pts);
        let mut model_call_premium = Vec::with_capacity(n_pts);
        let mut model_put_premium = Vec::with_capacity(n_pts);
        let mut market_vega = Vec::with_capacity(n_pts);
        let mut market_raw_call_premium = Vec::with_capacity(n_pts);
        let mut market_raw_put_premium = Vec::with_capacity(n_pts);

        for (&exp, pt) in &self.calibration_points {
            expiries.push(exp);
            tenors.push(pt.tenor);
            atm.push(pt.atm);
            annuity.push(pt.annuity);
            let out = self.evaluate_point_smile_output(exp, pt)?;
            smile_strikes.push(out.strikes);
            market_raw_call_premium.push(out.mkt_raw_call);
            market_raw_put_premium.push(out.mkt_raw_put);
            market_call_premium.push(out.mkt_call);
            market_put_premium.push(out.mkt_put);
            model_call_premium.push(out.mdl_call);
            model_put_premium.push(out.mdl_put);
            market_vega.push(out.vega);
        }

        Ok(MarkovFunctionalOutputs {
            settings: self.settings.clone(),
            expiries,
            tenors,
            atm,
            annuity,
            adjustment_factors: self.adjustment_factors.clone(),
            digitals_adjustment_factors: self.digitals_adjustment_factors.clone(),
            messages: self.messages.clone(),
            smile_strikes,
            market_raw_call_premium,
            market_raw_put_premium,
            market_call_premium,
            market_put_premium,
            model_call_premium,
            model_put_premium,
            market_vega,
            market_zero_rate,
            model_zero_rate,
        })
    }
}

impl TermStructureConsistentModel for MarkovFunctional {
    fn term_structure(&self) -> &Arc<dyn YieldTermStructure> {
        &self.term_structure
    }
}

impl CalibratedModel for MarkovFunctional {
    fn params(&self) -> Array {
        self.base.params()
    }

    fn set_params(&mut self, params: &Array) -> Result<()> {
        self.base.set_params_only(params)?;
        self.generate_arguments()
    }

    fn constraint_test(&self, params: &Array) -> bool {
        self.base.constraint_test(params)
    }

    fn constraint(&self) -> Arc<dyn Constraint> {
        self.base.constraint()
    }

    fn generate_arguments(&mut self) -> Result<()> {
        let vols = self.base.arguments()[0].params().clone();
        self.volatilities = vols.as_slice().to_vec();
        let proc = Arc::make_mut(&mut self.state_process);
        proc.set_vols(vols)?;
        self.update_numeraire_tabulation()
    }

    fn record_calibration_result(&mut self, result: &CalibrationResult) {
        self.base.record_calibration_result(result);
    }
}

impl Gaussian1dModel for MarkovFunctional {
    fn state_process(&self) -> Arc<dyn StochasticProcess1D> {
        Arc::clone(&self.state_process) as Arc<dyn StochasticProcess1D>
    }

    fn numeraire_impl(
        &self,
        t: Time,
        y: Real,
        yts: Option<&Arc<dyn YieldTermStructure>>,
    ) -> Result<Real> {
        if t == 0.0 {
            let curve = yts.unwrap_or(&self.term_structure);
            return curve.discount_time(self.numeraire_time, true);
        }
        let ya = Array::from_elem(1, y);
        let base_num = self.numeraire_array(t, &ya)?[0];
        let mult = match yts {
            None => 1.0,
            Some(curve) => {
                (curve.discount_time(self.numeraire_time, true)? / curve.discount_time(t, true)?)
                    * (self.term_structure.discount_time(t, true)?
                        / self
                            .term_structure
                            .discount_time(self.numeraire_time, true)?)
            }
        };
        Ok(base_num * mult)
    }

    fn zerobond_impl(
        &self,
        t_mat: Time,
        t: Time,
        y: Real,
        yts: Option<&Arc<dyn YieldTermStructure>>,
    ) -> Result<Real> {
        if t == 0.0 {
            let curve = yts.unwrap_or(&self.term_structure);
            return curve.discount_time(t_mat, true);
        }
        let ya = Array::from_elem(1, y);
        let base_zb = self.zerobond_array(t_mat, t, &ya)?[0];
        let mult = match yts {
            None => 1.0,
            Some(curve) => {
                (curve.discount_time(t_mat, true)? / curve.discount_time(t, true)?)
                    * (self.term_structure.discount_time(t, true)?
                        / self.term_structure.discount_time(t_mat, true)?)
            }
        };
        Ok(base_zb * mult)
    }
}
