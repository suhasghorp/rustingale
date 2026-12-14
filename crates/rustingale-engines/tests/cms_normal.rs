//! Port of `test-suite/cms_normal.cpp`: Hagan CMS pricers on normal
//! swaption volatilities.
//!
//! The C++ fixture uses today's date; a fixed date is used here.

use std::sync::Arc;

use rustingale_cashflows::{
    AnalyticHaganPricer, CappedFlooredCmsCoupon, CashFlow, CmsCouponPricer, Coupon,
    FloatingRateCoupon, FloatingRateCouponPricer, NumericHaganPricer, YieldCurveModel,
    set_coupon_pricer,
};
use rustingale_core::{Compounding, Quote, Real, SimpleQuote, Spread};
use rustingale_engines::{DiscountingSwapEngine, MakeCms};
use rustingale_indexes::ibor::Euribor;
use rustingale_indexes::{
    IborIndex, Index, InterestRateIndex, SwapIndex, SwapIndexAtmStrikeProvider,
};
use rustingale_instruments::{PricingEngine, Swap};
use rustingale_math::{Extrapolator, Matrix};
use rustingale_termstructures::volatility::VolatilityType;
use rustingale_termstructures::volatility::swaption::{
    InterpolatedSwaptionVolatilityCube, SabrSwaptionVolatilityCube, SwaptionAtmStrikeProvider,
    SwaptionVolatilityMatrix, SwaptionVolatilityStructure,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::{Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Month, Period, TimeUnit,
};

fn years(n: i32) -> Period {
    Period::new(n, TimeUnit::Years)
}

fn quote(v: Real) -> Arc<dyn Quote> {
    Arc::new(SimpleQuote::new(v))
}

const YIELD_CURVE_MODELS: [YieldCurveModel; 4] = [
    YieldCurveModel::Standard,
    YieldCurveModel::ExactYield,
    YieldCurveModel::ParallelShifts,
    YieldCurveModel::NonParallelShifts,
];

/// C++'s pass criterion: `round(10 (difference - tol)) / 10 > 0` fails.
fn within(difference: Real, tol: Real) -> bool {
    (10.0 * (difference - tol)).round() / 10.0 <= 0.0
}

type Pricers = Vec<Arc<dyn FloatingRateCouponPricer>>;

struct CommonVars {
    today: Date,
    term_structure: Arc<dyn YieldTermStructure>,
    ibor_index: Arc<IborIndex>,
    atm_vol: Arc<dyn SwaptionVolatilityStructure>,
    sabr_vol_cube1: Arc<dyn SwaptionVolatilityStructure>,
    sabr_vol_cube2: Arc<dyn SwaptionVolatilityStructure>,
}

impl CommonVars {
    #[expect(clippy::too_many_lines, reason = "the C++ fixture's market data")]
    fn new() -> Self {
        let calendar = Calendar::new(Target::new());
        let today = calendar.adjust(
            Date::new(8, Month::December, 2026).unwrap(),
            BusinessDayConvention::Following,
        );
        let term_structure: Arc<dyn YieldTermStructure> = Arc::new(
            FlatForward::new(
                today,
                0.02,
                DayCounter::new(Actual365Fixed::new()),
                Compounding::Continuous,
                Frequency::Annual,
            )
            .unwrap(),
        );

        let atm_option_tenors = [
            Period::new(1, TimeUnit::Months),
            Period::new(6, TimeUnit::Months),
            years(1),
            years(5),
            years(10),
            years(30),
        ];
        let atm_swap_tenors = [years(1), years(5), years(10), years(30)];
        let m = Matrix::from_rows(&[
            &[0.0085, 0.0120, 0.0102, 0.0095],
            &[0.0106, 0.0104, 0.0095, 0.0092],
            &[0.0104, 0.0099, 0.0092, 0.0088],
            &[0.0091, 0.0086, 0.0080, 0.0070],
            &[0.0077, 0.0073, 0.0068, 0.0060],
            &[0.0057, 0.0055, 0.0050, 0.0039],
        ])
        .unwrap();
        let atm_vol: Arc<dyn SwaptionVolatilityStructure> = Arc::new(
            SwaptionVolatilityMatrix::from_eval_date(
                today,
                calendar,
                BusinessDayConvention::Following,
                &atm_option_tenors,
                &atm_swap_tenors,
                &m,
                DayCounter::new(Actual365Fixed::new()),
                false,
                VolatilityType::Normal,
                None,
            )
            .unwrap(),
        );

        let option_tenors = [years(1), years(10), years(30)];
        let swap_tenors = [years(2), years(10), years(30)];
        let strike_spreads: [Spread; 5] = [-0.020, -0.005, 0.000, 0.005, 0.020];
        let vol_spreads_matrix = [
            [-0.0016, -0.0008, 0.0000, 0.0009, 0.0038],
            [0.0009, -0.0003, 0.0000, 0.0007, 0.0035],
            [0.0025, 0.0002, 0.0000, 0.0002, 0.0024],
            [-0.0009, -0.0003, 0.0000, 0.0003, 0.0013],
            [-0.0001, -0.0001, 0.0000, 0.0001, 0.0007],
            [0.0003, 0.0000, 0.0000, 0.0001, 0.0005],
            [-0.0004, -0.0001, 0.0000, 0.0001, 0.0006],
            [-0.0001, 0.0000, 0.0000, 0.0000, 0.0002],
            [-0.0002, -0.0001, 0.0000, 0.0001, 0.0002],
        ];
        let vol_spreads = || -> Vec<Vec<Arc<dyn Quote>>> {
            vol_spreads_matrix
                .iter()
                .map(|row| row.iter().map(|&v| quote(v)).collect())
                .collect()
        };

        let ibor_index = Arc::new(
            Euribor::with_forwarding(
                Period::new(6, TimeUnit::Months),
                Some(Arc::clone(&term_structure)),
            )
            .unwrap()
            .into_ibor(),
        );
        let make_index =
            |name: &str, tenor: Period| swap_index(name, tenor, &ibor_index, &term_structure);
        let provider: Arc<dyn SwaptionAtmStrikeProvider> =
            Arc::new(SwapIndexAtmStrikeProvider::new(
                (*make_index("swapIndexBase", years(2))).clone(),
                (*make_index("shortSwapIndexBase", years(1))).clone(),
            ));

        let mut cube2 = InterpolatedSwaptionVolatilityCube::new(
            Arc::clone(&atm_vol),
            &option_tenors,
            &swap_tenors,
            &strike_spreads,
            vol_spreads(),
            Arc::clone(&provider),
            false,
        )
        .unwrap();
        cube2.enable_extrapolation();

        let guess = (0..option_tenors.len() * swap_tenors.len())
            .map(|_| vec![quote(0.01), quote(0.0), quote(0.3), quote(0.5)])
            .collect();
        let mut cube1 = SabrSwaptionVolatilityCube::new(
            Arc::clone(&atm_vol),
            &option_tenors,
            &swap_tenors,
            &strike_spreads,
            vol_spreads(),
            provider,
            false,
            guess,
            vec![false, true, false, false],
            false,
        )
        .unwrap();
        cube1.enable_extrapolation();

        Self {
            today,
            term_structure,
            ibor_index,
            atm_vol,
            sabr_vol_cube1: Arc::new(cube1),
            sabr_vol_cube2: Arc::new(cube2),
        }
    }

    fn pricers(vol: &Arc<dyn SwaptionVolatilityStructure>) -> (Pricers, Pricers) {
        let zero = quote(0.0);
        let numerical = YIELD_CURVE_MODELS
            .iter()
            .map(|&model| -> Arc<dyn FloatingRateCouponPricer> {
                Arc::new(NumericHaganPricer::new(
                    Arc::clone(vol),
                    model,
                    Arc::clone(&zero),
                    0.0,
                    1.0,
                    1.0e-6,
                    None,
                ))
            })
            .collect();
        let analytic = YIELD_CURVE_MODELS
            .iter()
            .map(|&model| -> Arc<dyn FloatingRateCouponPricer> {
                let pricer: Arc<dyn CmsCouponPricer> = Arc::new(AnalyticHaganPricer::new(
                    Arc::clone(vol),
                    model,
                    Arc::clone(&zero),
                ));
                pricer
            })
            .collect();
        (numerical, analytic)
    }

    fn cms10y(&self) -> Arc<SwapIndex> {
        swap_index("CMS10Y", years(10), &self.ibor_index, &self.term_structure)
    }

    fn coupon(
        &self,
        swap_index: &Arc<SwapIndex>,
        cap: Option<Real>,
        floor: Option<Real>,
    ) -> CappedFlooredCmsCoupon {
        let start = self.term_structure.reference_date() + years(20);
        let payment = start + years(1);
        CappedFlooredCmsCoupon::new(
            payment,
            1.0,
            start,
            payment,
            Some(swap_index.fixing_days()),
            Arc::clone(swap_index),
            1.0,
            0.0,
            cap,
            floor,
            Some(start),
            Some(payment),
            Some(self.ibor_index.day_counter().clone()),
            false,
            None,
            BusinessDayConvention::Preceding,
        )
        .unwrap()
    }
}

/// A swap index with annual 30/360 (Eurobond) fixed legs on Euribor 6M,
/// discounting on `curve`, as the C++ fixture builds them.
fn swap_index(
    name: &str,
    tenor: Period,
    ibor: &Arc<IborIndex>,
    curve: &Arc<dyn YieldTermStructure>,
) -> Arc<SwapIndex> {
    Arc::new(SwapIndex::with_discounting(
        name,
        tenor,
        ibor.fixing_days(),
        ibor.currency().clone(),
        ibor.fixing_calendar(),
        years(1),
        BusinessDayConvention::ModifiedFollowing,
        DayCounter::new(Thirty360::new(Thirty360Convention::EurobondBasis)),
        (**ibor).clone(),
        Some(Arc::clone(curve)),
    ))
}

#[test]
fn test_fair_rate() {
    let vars = CommonVars::new();
    let coupon = vars.coupon(&vars.cms10y(), None, None);
    let (numerical, analytic) = CommonVars::pricers(&vars.atm_vol);
    for j in 0..YIELD_CURVE_MODELS.len() {
        coupon.set_pricer(Some(Arc::clone(&numerical[j]))).unwrap();
        let rate0 = coupon.rate(vars.today).unwrap();
        coupon.set_pricer(Some(Arc::clone(&analytic[j]))).unwrap();
        let rate1 = coupon.rate(vars.today).unwrap();
        let difference = (rate1 - rate0).abs();
        assert!(
            within(difference, 2.0e-4),
            "model {j}: numerical {rate0}, analytic {rate1}, difference {difference}"
        );
    }
}

#[test]
fn test_cms_swap() {
    let vars = CommonVars::new();
    let swap_index = vars.cms10y();
    let swaps: Vec<Swap> = [1, 5, 6, 10]
        .iter()
        .map(|&n| {
            MakeCms::new(
                years(n),
                Arc::clone(&swap_index),
                Some(Arc::clone(&vars.ibor_index)),
                vars.today,
            )
            .with_ibor_spread(0.0)
            .build()
            .unwrap()
        })
        .collect();
    let engine = DiscountingSwapEngine::new(Arc::clone(&vars.term_structure), vars.today);
    let (numerical, analytic) = CommonVars::pricers(&vars.atm_vol);
    for j in 0..YIELD_CURVE_MODELS.len() {
        for swap in &swaps {
            set_coupon_pricer(&swap.legs()[0], Arc::clone(&numerical[j])).unwrap();
            let price_num = engine.calculate(swap).unwrap().value;
            set_coupon_pricer(&swap.legs()[0], Arc::clone(&analytic[j])).unwrap();
            let price_an = engine.calculate(swap).unwrap().value;
            let difference = (price_num - price_an).abs();
            assert!(
                within(difference, 2.0e-4),
                "model {j}: numerical {price_num}, analytic {price_an}, difference {difference}"
            );
        }
    }
}

#[test]
fn test_parity() {
    let vars = CommonVars::new();
    let swaption_vols = [
        Arc::clone(&vars.atm_vol),
        Arc::clone(&vars.sabr_vol_cube1),
        Arc::clone(&vars.sabr_vol_cube2),
    ];
    let swap_index = vars.cms10y();
    let plain = vars.coupon(&swap_index, None, None);
    let discount = vars.term_structure.discount(plain.date(), false).unwrap();
    let curve = vars.term_structure.as_ref();
    for strike in [-0.005, 0.005, 0.015, 0.025, 0.035] {
        let capped = vars.coupon(&swap_index, Some(strike), None);
        let floored = vars.coupon(&swap_index, None, Some(strike));
        for vol in &swaption_vols {
            let (numerical, analytic) = CommonVars::pricers(vol);
            for j in 0..YIELD_CURVE_MODELS.len() {
                for (k, pricer) in [&numerical[j], &analytic[j]].into_iter().enumerate() {
                    for c in [&plain, &capped, &floored] {
                        c.set_pricer(Some(Arc::clone(pricer))).unwrap();
                    }
                    let plain_price = plain.price(curve, vars.today).unwrap();
                    let capped_price = capped.price(curve, vars.today).unwrap();
                    let floored_price = floored.price(curve, vars.today).unwrap();
                    let difference = (capped_price + floored_price
                        - plain_price
                        - strike * plain.accrual_period() * discount)
                        .abs();
                    assert!(
                        difference <= 4.0e-5,
                        "strike {strike}, model {j}, pricer {k}: capped {capped_price}, floored \
                         {floored_price}, plain {plain_price}, difference {difference}"
                    );
                }
            }
        }
    }
}

/// The C++ swap and coupon checks pass far inside their tolerance (their
/// rounded comparison would accept differences up to 0.05): the strict
/// 2bp bound holds too (Rust-only).
#[test]
fn test_hagan_pricers_agree_strictly() {
    let vars = CommonVars::new();
    let coupon = vars.coupon(&vars.cms10y(), None, None);
    let (numerical, analytic) = CommonVars::pricers(&vars.atm_vol);
    for j in 0..YIELD_CURVE_MODELS.len() {
        coupon.set_pricer(Some(Arc::clone(&numerical[j]))).unwrap();
        let rate0 = coupon.rate(vars.today).unwrap();
        coupon.set_pricer(Some(Arc::clone(&analytic[j]))).unwrap();
        let rate1 = coupon.rate(vars.today).unwrap();
        assert!(
            (rate1 - rate0).abs() <= 2.0e-4,
            "model {j}: {rate0} vs {rate1}"
        );
    }
    assert!(within(0.049, 0.0));
    assert!(!within(0.051, 0.0));
}
