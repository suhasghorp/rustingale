//! Port of `test-suite/cms.cpp`: Hagan and linear TSR CMS pricers, CMS
//! swaps built with `MakeCms`, and `CmsMarket` calibration.
//!
//! The C++ fixture uses today's date; a fixed date is used here.

use std::sync::Arc;

use rustingale_cashflows::{
    AnalyticHaganPricer, CappedFlooredCmsCoupon, CmsCouponPricer, Coupon, FloatingRateCoupon,
    FloatingRateCouponPricer, LinearTsrPricer, LinearTsrSettings, NumericHaganPricer,
    YieldCurveModel, set_coupon_pricer,
};
use rustingale_core::{Compounding, Quote, Real, SimpleQuote, Spread};
use rustingale_engines::{
    CmsCalibrationType, CmsMarket, CmsMarketCalibration, DiscountingSwapEngine, MakeCms,
};
use rustingale_indexes::ibor::Euribor;
use rustingale_indexes::swap::EuriborSwapIsdaFixA;
use rustingale_indexes::{
    IborIndex, Index, InterestRateIndex, SwapIndex, SwapIndexAtmStrikeProvider,
};
use rustingale_instruments::{PricingEngine, Swap};
use rustingale_math::{Array, EndCriteria, Extrapolator, LevenbergMarquardt, Matrix, Simplex};
use rustingale_termstructures::volatility::VolatilityType;
use rustingale_termstructures::volatility::swaption::{
    InterpolatedSwaptionVolatilityCube, SabrSwaptionVolatilityCube, SwaptionAtmStrikeProvider,
    SwaptionVolatilityMatrix, SwaptionVolatilityStructure,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_termstructures::{
    SwaptionVolatilityDiscrete, TermStructure, VolatilityTermStructure,
};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Month, Period, TimeUnit,
};

fn years(n: i32) -> Period {
    Period::new(n, TimeUnit::Years)
}

fn quote(v: Real) -> Arc<dyn Quote> {
    Arc::new(SimpleQuote::new(v))
}

const YIELD_CURVE_MODELS: [YieldCurveModel; 5] = [
    YieldCurveModel::Standard,
    YieldCurveModel::ExactYield,
    YieldCurveModel::ParallelShifts,
    YieldCurveModel::NonParallelShifts,
    YieldCurveModel::NonParallelShifts,
];

type Pricers = Vec<Arc<dyn CmsCouponPricer>>;

struct CommonVars {
    today: Date,
    term_structure: Arc<dyn YieldTermStructure>,
    ibor_index: Arc<IborIndex>,
    atm_vol: Arc<dyn SwaptionVolatilityStructure>,
    sabr_vol_cube1: Arc<SabrSwaptionVolatilityCube>,
    atm_calibrated_cube: Arc<SabrSwaptionVolatilityCube>,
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
                0.05,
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
            &[0.1300, 0.1560, 0.1390, 0.1220],
            &[0.1440, 0.1580, 0.1460, 0.1260],
            &[0.1600, 0.1590, 0.1470, 0.1290],
            &[0.1640, 0.1470, 0.1370, 0.1220],
            &[0.1400, 0.1300, 0.1250, 0.1100],
            &[0.1130, 0.1090, 0.1070, 0.0930],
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
                VolatilityType::ShiftedLognormal,
                None,
            )
            .unwrap(),
        );

        let option_tenors = [years(1), years(10), years(30)];
        let swap_tenors = [years(2), years(10), years(30)];
        let strike_spreads: [Spread; 5] = [-0.020, -0.005, 0.000, 0.005, 0.020];
        let vol_spreads_matrix = [
            [0.0599, 0.0049, 0.0000, -0.0001, 0.0127],
            [0.0729, 0.0086, 0.0000, -0.0024, 0.0098],
            [0.0738, 0.0102, 0.0000, -0.0039, 0.0065],
            [0.0465, 0.0063, 0.0000, -0.0032, -0.0010],
            [0.0558, 0.0084, 0.0000, -0.0050, -0.0057],
            [0.0576, 0.0083, 0.0000, -0.0043, -0.0014],
            [0.0437, 0.0059, 0.0000, -0.0030, -0.0006],
            [0.0533, 0.0078, 0.0000, -0.0045, -0.0046],
            [0.0545, 0.0079, 0.0000, -0.0042, -0.0020],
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
        let swap_index_base =
            EuriborSwapIsdaFixA::with_forwarding(years(10), Some(Arc::clone(&term_structure)))
                .unwrap()
                .into_swap_index();
        let short_swap_index_base =
            EuriborSwapIsdaFixA::with_forwarding(years(2), Some(Arc::clone(&term_structure)))
                .unwrap()
                .into_swap_index();
        let provider: Arc<dyn SwaptionAtmStrikeProvider> = Arc::new(
            SwapIndexAtmStrikeProvider::new(swap_index_base, short_swap_index_base),
        );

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

        let sabr_cube = |is_atm_calibrated: bool| {
            let guess = (0..option_tenors.len() * swap_tenors.len())
                .map(|_| vec![quote(0.2), quote(0.5), quote(0.4), quote(0.0)])
                .collect();
            SabrSwaptionVolatilityCube::new(
                Arc::clone(&atm_vol),
                &option_tenors,
                &swap_tenors,
                &strike_spreads,
                vol_spreads(),
                Arc::clone(&provider),
                false,
                guess,
                vec![false, true, false, false],
                is_atm_calibrated,
            )
            .unwrap()
        };
        let mut cube1 = sabr_cube(false);
        let atm_calibrated_cube = Arc::new(sabr_cube(true));
        cube1.enable_extrapolation();

        Self {
            today,
            term_structure,
            ibor_index,
            atm_vol,
            sabr_vol_cube1: Arc::new(cube1),
            atm_calibrated_cube,
            sabr_vol_cube2: Arc::new(cube2),
        }
    }

    /// The numerical pricers (numeric Hagan for the first four models,
    /// linear TSR for the last) and the analytic Hagan ones, on `vol`.
    fn pricers(vol: &Arc<dyn SwaptionVolatilityStructure>) -> (Pricers, Pricers) {
        let zero = quote(0.0);
        let n = YIELD_CURVE_MODELS.len();
        let numerical = YIELD_CURVE_MODELS
            .iter()
            .enumerate()
            .map(|(j, &model)| -> Arc<dyn CmsCouponPricer> {
                if j < n - 1 {
                    Arc::new(NumericHaganPricer::new(
                        Arc::clone(vol),
                        model,
                        Arc::clone(&zero),
                        0.0,
                        1.0,
                        1.0e-6,
                        None,
                    ))
                } else {
                    Arc::new(
                        LinearTsrPricer::new(
                            Arc::clone(vol),
                            Arc::clone(&zero),
                            None,
                            LinearTsrSettings::default(),
                            None,
                        )
                        .unwrap(),
                    )
                }
            })
            .collect();
        let analytic = YIELD_CURVE_MODELS
            .iter()
            .map(|&model| -> Arc<dyn CmsCouponPricer> {
                Arc::new(AnalyticHaganPricer::new(
                    Arc::clone(vol),
                    model,
                    Arc::clone(&zero),
                ))
            })
            .collect();
        (numerical, analytic)
    }

    /// The 10Y swap index the C++ tests build by hand from the Euribor 6M
    /// conventions.
    fn swap_index(&self) -> Arc<SwapIndex> {
        Arc::new(SwapIndex::new(
            "EuriborSwapIsdaFixA",
            years(10),
            self.ibor_index.fixing_days(),
            self.ibor_index.currency().clone(),
            self.ibor_index.fixing_calendar(),
            years(1),
            BusinessDayConvention::Unadjusted,
            self.ibor_index.day_counter().clone(),
            (*self.ibor_index).clone(),
        ))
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

fn as_floating(p: &Arc<dyn CmsCouponPricer>) -> Arc<dyn FloatingRateCouponPricer> {
    Arc::clone(p) as _
}

#[test]
fn test_fair_rate() {
    let vars = CommonVars::new();
    let swap_index = vars.swap_index();
    let coupon = vars.coupon(&swap_index, None, None);
    let (numerical, analytic) = CommonVars::pricers(&vars.atm_vol);
    for j in 0..YIELD_CURVE_MODELS.len() {
        coupon.set_pricer(Some(as_floating(&numerical[j]))).unwrap();
        let rate0 = coupon.rate(vars.today).unwrap();
        coupon.set_pricer(Some(as_floating(&analytic[j]))).unwrap();
        let rate1 = coupon.rate(vars.today).unwrap();
        let difference = (rate1 - rate0).abs();
        assert!(
            difference <= 2.0e-4,
            "model {j}: numerical {rate0}, analytic {rate1}, difference {difference}"
        );
    }
}

#[test]
fn test_cms_swap() {
    let vars = CommonVars::new();
    let swap_index = vars.swap_index();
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
            .with_forward_start(Period::new(10, TimeUnit::Days))
            .build()
            .unwrap()
        })
        .collect();
    let engine = DiscountingSwapEngine::new(Arc::clone(&vars.term_structure), vars.today);
    let (numerical, analytic) = CommonVars::pricers(&vars.atm_vol);
    for j in 0..YIELD_CURVE_MODELS.len() {
        for swap in &swaps {
            set_coupon_pricer(&swap.legs()[0], as_floating(&numerical[j])).unwrap();
            let price_num = engine.calculate(swap).unwrap().value;
            set_coupon_pricer(&swap.legs()[0], as_floating(&analytic[j])).unwrap();
            let price_an = engine.calculate(swap).unwrap().value;
            let difference = (price_num - price_an).abs();
            assert!(
                difference <= 2.0e-4,
                "model {j}: numerical {price_num}, analytic {price_an}, difference {difference}"
            );
        }
    }
}

#[test]
fn test_parity() {
    let vars = CommonVars::new();
    let cube1: Arc<dyn SwaptionVolatilityStructure> = Arc::clone(&vars.sabr_vol_cube1) as _;
    let swaption_vols = [
        Arc::clone(&vars.atm_vol),
        cube1,
        Arc::clone(&vars.sabr_vol_cube2),
    ];
    let swap_index = Arc::new(
        EuriborSwapIsdaFixA::with_forwarding(years(10), Some(Arc::clone(&vars.term_structure)))
            .unwrap()
            .into_swap_index(),
    );
    let swaplet = vars.coupon(&swap_index, None, None);
    let discount = vars
        .term_structure
        .discount(rustingale_cashflows::CashFlow::date(&swaplet), false)
        .unwrap();
    let n = YIELD_CURVE_MODELS.len();
    for strike in [0.02, 0.07] {
        let caplet = vars.coupon(&swap_index, Some(strike), None);
        let floorlet = vars.coupon(&swap_index, None, Some(strike));
        for vol in &swaption_vols {
            let (numerical, analytic) = CommonVars::pricers(vol);
            for j in 0..n {
                for (k, pricer) in [&numerical[j], &analytic[j]].into_iter().enumerate() {
                    for c in [&swaplet, &caplet, &floorlet] {
                        c.set_pricer(Some(as_floating(pricer))).unwrap();
                    }
                    let curve = vars.term_structure.as_ref();
                    let swaplet_price = swaplet
                        .accrual_period()
                        .mul_add(strike * discount, swaplet.price(curve, vars.today).unwrap());
                    let caplet_price = caplet.price(curve, vars.today).unwrap();
                    let floorlet_price = floorlet.price(curve, vars.today).unwrap();
                    let difference = (caplet_price + floorlet_price - swaplet_price).abs();
                    let tol = if k == 0 && j == n - 1 { 1.0e-7 } else { 2.0e-5 };
                    assert!(
                        difference <= tol,
                        "strike {strike}, model {j}, pricer {k}: caplet {caplet_price}, \
                         floorlet {floorlet_price}, swaplet {swaplet_price}, difference \
                         {difference}"
                    );
                }
            }
        }
    }
}

fn calibration_market(vars: &CommonVars) -> CmsMarket {
    let swap_lengths = vec![years(1), years(5), years(10), years(20)];
    let calibration_tenor = years(2);
    let swap_indexes = vec![Arc::new(
        EuriborSwapIsdaFixA::with_forwarding(
            calibration_tenor,
            Some(Arc::clone(&vars.term_structure)),
        )
        .unwrap()
        .into_swap_index(),
    )];
    let bid_ask = [
        [0.01, 0.011],
        [0.012, 0.013],
        [0.014, 0.015],
        [0.016, 0.017],
    ]
    .iter()
    .map(|row| row.iter().map(|&v| quote(v)).collect())
    .collect();
    let (_, analytic) = CommonVars::pricers(&vars.atm_vol);
    CmsMarket::new(
        swap_lengths,
        swap_indexes,
        Arc::clone(&vars.ibor_index),
        bid_ask,
        vec![Arc::clone(&analytic[0])],
        Arc::clone(&vars.term_structure),
        vars.today,
    )
    .unwrap()
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "C++'s checks of every calibration variant"
)]
fn test_cms_market_calibration() {
    let vars = CommonVars::new();
    assert_eq!(
        vars.sabr_vol_cube1.swap_tenors()[0],
        years(2),
        "the calibration tenor is the cube's first swap tenor"
    );
    let market = calibration_market(&vars);
    let weights = Matrix::from_elem(4, 1, 1.0);
    let end_criteria = EndCriteria::new(20, Some(10), 1e-6, 1e-6, Some(1e-6)).unwrap();
    let mut method = LevenbergMarquardt::new(1e-8, 1e-8, 1e-8, false);
    let mut simplex = Simplex::new(0.1);

    let round_trip = CmsMarketCalibration::beta_transform_direct(
        CmsMarketCalibration::beta_transform_inverse(0.5),
    );
    assert!((round_trip - 0.5).abs() <= 0.5 * 1e-14);
    assert_eq!(CmsMarketCalibration::beta_transform_direct(20.0), 0.000_001);
    assert_eq!(
        CmsMarketCalibration::beta_transform_direct(-20.0),
        0.000_001
    );
    let round_trip = CmsMarketCalibration::reversion_transform_direct(
        CmsMarketCalibration::reversion_transform_inverse(0.01),
    );
    assert!((round_trip - 0.01).abs() <= 0.01 * 1e-14);

    for calibration_type in [
        CmsCalibrationType::OnSpread,
        CmsCalibrationType::OnPrice,
        CmsCalibrationType::OnForwardCmsPrice,
    ] {
        let calibration = CmsMarketCalibration::new(
            Arc::clone(&vars.sabr_vol_cube1),
            market.clone(),
            weights.clone(),
            calibration_type,
        )
        .unwrap();
        let guess = Array::from(vec![0.5, 0.01]);
        let result = calibration
            .compute(&end_criteria, &mut method, &guess, false)
            .unwrap();
        let p = &result.parameters;
        assert_eq!(p.len(), 2);
        assert!(p[0] > 0.0 && p[0] < 1.0, "beta {}", p[0]);
        assert!(p[1] >= 0.0, "mean reversion {}", p[1]);
        assert!(
            result.error.is_finite() && result.error < 1.0,
            "error {}",
            result.error
        );
    }

    let fixed_calibration = CmsMarketCalibration::new(
        Arc::clone(&vars.sabr_vol_cube1),
        market.clone(),
        weights,
        CmsCalibrationType::OnSpread,
    )
    .unwrap();
    let fixed_guess = Array::from(vec![0.5, 0.01]);
    let fixed = fixed_calibration
        .compute(&end_criteria, &mut method, &fixed_guess, true)
        .unwrap();
    assert_eq!(fixed.parameters.len(), 2);
    assert_eq!(fixed.parameters[1], fixed_guess[1]);

    let matrix_guess = Matrix::from_elem(4, 1, 0.5);
    let matrix = fixed_calibration
        .compute_per_length(&end_criteria, &mut method, &matrix_guess, true, Some(0.01))
        .unwrap()
        .parameters;
    assert_eq!((matrix.rows(), matrix.columns()), (4, 2));
    assert_eq!(matrix[(0, 1)], 0.01);

    let free_matrix = fixed_calibration
        .compute_per_length(
            &end_criteria,
            &mut simplex,
            &matrix_guess,
            false,
            Some(0.01),
        )
        .unwrap()
        .parameters;
    assert_eq!((free_matrix.rows(), free_matrix.columns()), (4, 2));

    let mut parametric_guess = Matrix::from_elem(3, 1, 0.5);
    parametric_guess[(2, 0)] = 0.1;
    let parametric = fixed_calibration
        .compute_parametric(
            &end_criteria,
            &mut method,
            &parametric_guess,
            true,
            Some(0.01),
        )
        .unwrap()
        .parameters;
    assert_eq!((parametric.rows(), parametric.columns()), (3, 2));
    assert_eq!(parametric[(0, 1)], 0.01);

    let free_parametric = fixed_calibration
        .compute_parametric(
            &end_criteria,
            &mut method,
            &parametric_guess,
            false,
            Some(0.01),
        )
        .unwrap()
        .parameters;
    assert_eq!((free_parametric.rows(), free_parametric.columns()), (3, 2));
    assert!(free_parametric[(0, 1)] >= 0.0);

    let cube = || Arc::clone(&vars.sabr_vol_cube1);
    assert!(
        CmsMarketCalibration::new(
            cube(),
            market.clone(),
            Matrix::from_elem(2, 1, 1.0),
            CmsCalibrationType::OnSpread
        )
        .is_err()
    );
    assert!(
        CmsMarketCalibration::new(
            cube(),
            market,
            Matrix::from_elem(1, 2, 1.0),
            CmsCalibrationType::OnSpread
        )
        .is_err()
    );
    assert!(
        fixed_calibration
            .compute(&end_criteria, &mut method, &Array::from(vec![0.5]), false)
            .is_err()
    );
    assert!(
        fixed_calibration
            .compute_per_length(
                &end_criteria,
                &mut method,
                &Matrix::from_elem(5, 1, 0.5),
                true,
                Some(0.01)
            )
            .is_err()
    );
    assert!(
        fixed_calibration
            .compute_parametric(
                &end_criteria,
                &mut method,
                &Matrix::from_elem(2, 1, 0.5),
                true,
                Some(0.01)
            )
            .is_err()
    );
}

#[test]
fn test_sabr_cube_recalibration_initializes_lazily() {
    let vars = CommonVars::new();
    let cube = &vars.sabr_vol_cube1;
    let beta = vec![0.5; cube.option_tenors().len()];
    cube.recalibration_vec(&beta, cube.swap_tenors()[0])
        .unwrap();
}

/// The forward CMS legs of a market add up to the spot ones, the market
/// legs reproduce the quoted spreads, and repricing on another volatility
/// moves the model spreads (Rust-only).
#[test]
fn test_cms_market_consistency() {
    let vars = CommonVars::new();
    let market = calibration_market(&vars);
    let browse = market.browse();
    assert_eq!((browse.rows(), browse.columns()), (4, 14));
    let (mut mkt_spot, mut mdl_spot) = (0.0, 0.0);
    for i in 0..4 {
        assert_eq!(browse[(i, 0)], 2.0);
        assert!((browse[(i, 4)] - Real::midpoint(browse[(i, 2)], browse[(i, 3)])).abs() < 1e-12);
        assert!((browse[(i, 6)] - (browse[(i, 5)] - browse[(i, 4)])).abs() < 1e-10);
        mkt_spot += browse[(i, 11)];
        mdl_spot += browse[(i, 12)];
        assert!((browse[(i, 8)] - mkt_spot).abs() < 1e-12);
        assert!((browse[(i, 9)] - mdl_spot).abs() < 1e-12);
        assert!((browse[(i, 10)] - (browse[(i, 9)] - browse[(i, 8)])).abs() < 1e-12);
        assert!((browse[(i, 13)] - (browse[(i, 12)] - browse[(i, 11)])).abs() < 1e-12);
        let outside = if browse[(i, 5)] > browse[(i, 3)] {
            browse[(i, 5)] - browse[(i, 3)]
        } else if browse[(i, 5)] < browse[(i, 2)] {
            browse[(i, 2)] - browse[(i, 5)]
        } else {
            0.0
        };
        assert!((browse[(i, 7)] - outside).abs() < 1e-10);
    }
    let weights = Matrix::from_elem(4, 1, 1.0);
    let errors = market.weighted_spread_errors(&weights);
    let rms = (errors.iter().map(|e| e * e).sum::<Real>() / 4.0).sqrt();
    assert!((rms - market.weighted_spread_error(&weights)).abs() < 1e-14);

    let cube: Arc<dyn SwaptionVolatilityStructure> = Arc::clone(&vars.sabr_vol_cube1) as _;
    let repriced = market.reprice(&cube, Some(0.02)).unwrap();
    assert!((0..4).all(|i| {
        (repriced.implied_cms_spreads()[(i, 0)] - market.implied_cms_spreads()[(i, 0)]).abs() > 1e-7
    }));
    // Repricing on the original structure restores the spreads.
    let back = repriced.reprice(&vars.atm_vol, Some(0.0)).unwrap();
    for i in 0..4 {
        assert!(
            (back.implied_cms_spreads()[(i, 0)] - market.implied_cms_spreads()[(i, 0)]).abs()
                < 1e-14
        );
    }
}

/// Size checks of `CmsMarket` (Rust-only).
#[test]
fn test_cms_market_errors() {
    let vars = CommonVars::new();
    let index = Arc::new(
        EuriborSwapIsdaFixA::with_forwarding(years(2), Some(Arc::clone(&vars.term_structure)))
            .unwrap()
            .into_swap_index(),
    );
    let (_, analytic) = CommonVars::pricers(&vars.atm_vol);
    let build = |rows: usize, cols: usize, pricers: usize| {
        CmsMarket::new(
            vec![years(1), years(2)],
            vec![Arc::clone(&index)],
            Arc::clone(&vars.ibor_index),
            (0..rows)
                .map(|_| (0..cols).map(|_| quote(0.01)).collect())
                .collect(),
            vec![Arc::clone(&analytic[0]); pricers],
            Arc::clone(&vars.term_structure),
            vars.today,
        )
    };
    assert!(build(2, 2, 1).is_ok());
    assert!(build(2, 3, 1).is_err());
    assert!(build(3, 2, 1).is_err());
    assert!(build(2, 2, 2).is_err());
}

/// `MakeCms`: legs, direction, ATM spread and the discount curve
/// (Rust-only).
#[test]
fn test_make_cms() {
    let vars = CommonVars::new();
    let swap_index = vars.swap_index();
    let pricer = Arc::clone(&CommonVars::pricers(&vars.atm_vol).1[0]);
    let make = || {
        MakeCms::new(years(5), Arc::clone(&swap_index), None, vars.today)
            .with_cms_coupon_pricer(Arc::clone(&pricer))
    };
    let pay = make().build().unwrap();
    let receive = make().receive_cms(true).build().unwrap();
    // Quarterly CMS against semiannual Euribor.
    assert_eq!(pay.legs()[0].len(), 20);
    assert_eq!(pay.legs()[1].len(), 10);
    assert_eq!(receive.legs()[0].len(), 10);
    assert_eq!(receive.legs()[1].len(), 20);
    let first = pay.legs()[0][0].as_coupon().unwrap();
    assert_eq!(first.day_counter(), &DayCounter::new(Actual360::new()));
    let floating = pay.legs()[0][0].as_floating_coupon().unwrap();
    assert_eq!(floating.fixing_days(), swap_index.fixing_days());
    let spot = vars
        .ibor_index
        .fixing_calendar()
        .advance(
            vars.today,
            2,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    assert_eq!(first.accrual_start_date(), spot);

    let engine = make().pricing_engine().unwrap();
    let pay_npv = engine.calculate(&pay).unwrap().value;
    let receive_npv = engine.calculate(&receive).unwrap().value;
    assert!((pay_npv + receive_npv).abs() < 1e-12);
    assert!(pay_npv.abs() > 1e-4);

    let atm = make().with_atm_spread(true).build().unwrap();
    assert!(engine.calculate(&atm).unwrap().value.abs() < 1e-10);
    assert!(
        MakeCms::new(years(5), Arc::clone(&swap_index), None, vars.today)
            .with_atm_spread(true)
            .build()
            .is_err()
    );

    let forward = make().with_effective_date(spot + years(1)).build().unwrap();
    assert_eq!(
        forward.legs()[0][0]
            .as_coupon()
            .unwrap()
            .accrual_start_date(),
        spot + years(1)
    );
    // The hand-built index has no curve: the engine needs one given.
    let bare = Arc::new(SwapIndex::new(
        "bare",
        years(10),
        2,
        vars.ibor_index.currency().clone(),
        vars.ibor_index.fixing_calendar(),
        years(1),
        BusinessDayConvention::Unadjusted,
        vars.ibor_index.day_counter().clone(),
        Euribor::new(Period::new(6, TimeUnit::Months))
            .unwrap()
            .into_ibor(),
    ));
    let without = MakeCms::new(years(5), Arc::clone(&bare), None, vars.today);
    assert!(without.pricing_engine().is_err());
    assert!(
        without
            .with_discounting_term_structure(Arc::clone(&vars.term_structure))
            .pricing_engine()
            .is_ok()
    );
}

/// The market's values against swaps priced independently: the quotes,
/// the spot CMS leg implied by the mid spread, the model spread that
/// prices the first swap at par, the forward legs' starts, the
/// in-bid-ask column of `browse` and the weights (Rust-only).
#[test]
fn test_cms_market_values() {
    let vars = CommonVars::new();
    let market = calibration_market(&vars);
    let browse = market.browse();
    let index = Arc::new(
        EuriborSwapIsdaFixA::with_forwarding(years(2), Some(Arc::clone(&vars.term_structure)))
            .unwrap()
            .into_swap_index(),
    );
    let pricer = Arc::clone(&market.pricers()[0]);
    let engine = DiscountingSwapEngine::new(Arc::clone(&vars.term_structure), vars.today);
    let make = |length: i32| {
        MakeCms::new(
            years(length),
            Arc::clone(&index),
            Some(Arc::clone(&vars.ibor_index)),
            vars.today,
        )
    };
    let bid_ask = [
        [0.01, 0.011],
        [0.012, 0.013],
        [0.014, 0.015],
        [0.016, 0.017],
    ];
    for (i, (length, [bid, ask])) in [1, 5, 10, 20].into_iter().zip(bid_ask).enumerate() {
        assert!((browse[(i, 1)] - Real::from(length)).abs() < 1e-12);
        assert!((browse[(i, 2)] - bid * 1e4).abs() < 1e-9);
        assert!((browse[(i, 3)] - ask * 1e4).abs() < 1e-9);
        // The market CMS leg is worth minus the Ibor leg at the mid spread.
        let mid = Real::midpoint(bid, ask);
        let swap = make(length)
            .with_ibor_spread(mid)
            .with_cms_coupon_pricer(Arc::clone(&pricer))
            .build()
            .unwrap();
        let float_npv = engine.calculate(&swap).unwrap().leg_npv(1).unwrap();
        assert!(
            (browse[(i, 8)] + float_npv).abs() < 1e-12,
            "length {length}"
        );
    }
    // The first forward swap is the spot one: at the model spread, its
    // value is zero with the pricer.
    let spread = market.implied_cms_spreads()[(0, 0)];
    let swap = make(1)
        .with_ibor_spread(spread)
        .with_cms_coupon_pricer(Arc::clone(&pricer))
        .build()
        .unwrap();
    assert!(engine.calculate(&swap).unwrap().value.abs() < 1e-12);
    // The second forward CMS leg runs from 1Y to 5Y.
    let forward = make(4)
        .with_forward_start(years(1))
        .with_cms_coupon_pricer(Arc::clone(&pricer))
        .build()
        .unwrap();
    let forward_npv = engine.calculate(&forward).unwrap().leg_npv(0).unwrap();
    assert!((browse[(1, 12)] - forward_npv).abs() < 1e-12);

    // Quotes around the model spreads: inside the bid-ask, no excess error.
    let spreads = market.implied_cms_spreads();
    let inside = CmsMarket::new(
        vec![years(1), years(5), years(10), years(20)],
        vec![Arc::clone(&index)],
        Arc::clone(&vars.ibor_index),
        (0..4)
            .map(|i| vec![quote(spreads[(i, 0)] - 1e-4), quote(spreads[(i, 0)] + 1e-4)])
            .collect(),
        vec![Arc::clone(&pricer)],
        Arc::clone(&vars.term_structure),
        vars.today,
    )
    .unwrap();
    let inside_browse = inside.browse();
    for i in 0..4 {
        assert!(inside_browse[(i, 7)].abs() < 1e-12);
        assert!(inside_browse[(i, 6)].abs() < 1e-9);
    }

    // Weights scale the errors by their square roots.
    let unit = market.weighted_spread_errors(&Matrix::from_elem(4, 1, 1.0));
    let four = market.weighted_spread_errors(&Matrix::from_elem(4, 1, 4.0));
    for i in 0..4 {
        assert!((four[i] - 2.0 * unit[i]).abs() < 1e-15);
    }
    let spot = market.weighted_spot_npv_errors(&Matrix::from_elem(4, 1, 1.0));
    let rms = (spot.iter().map(|e| e * e).sum::<Real>() / 4.0).sqrt();
    assert!((rms - market.weighted_spot_npv_error(&Matrix::from_elem(4, 1, 1.0))).abs() < 1e-15);
}

/// Repricing passes the mean reversion to the pricers: it moves the
/// non-parallel-shifts Hagan spreads (Rust-only).
#[test]
fn test_cms_market_reprice_mean_reversion() {
    let vars = CommonVars::new();
    let index = Arc::new(
        EuriborSwapIsdaFixA::with_forwarding(years(2), Some(Arc::clone(&vars.term_structure)))
            .unwrap()
            .into_swap_index(),
    );
    let pricer: Arc<dyn CmsCouponPricer> = Arc::new(AnalyticHaganPricer::new(
        Arc::clone(&vars.atm_vol),
        YieldCurveModel::NonParallelShifts,
        quote(0.0),
    ));
    let market = CmsMarket::new(
        vec![years(10)],
        vec![index],
        Arc::clone(&vars.ibor_index),
        vec![vec![quote(0.01), quote(0.011)]],
        vec![pricer],
        Arc::clone(&vars.term_structure),
        vars.today,
    )
    .unwrap();
    let same = market.reprice(&vars.atm_vol, None).unwrap();
    let moved = market.reprice(&vars.atm_vol, Some(0.05)).unwrap();
    let base = market.implied_cms_spreads()[(0, 0)];
    assert!((same.implied_cms_spreads()[(0, 0)] - base).abs() < 1e-15);
    assert!((moved.implied_cms_spreads()[(0, 0)] - base).abs() > 1e-7);
}

/// The fitted parameters reproduce the returned market: re-applying them
/// to the cube and repricing gives the same spreads, and the error is the
/// calibration type's (Rust-only).
#[test]
fn test_cms_market_calibration_consistency() {
    let vars = CommonVars::new();
    let market = calibration_market(&vars);
    let cube = Arc::clone(&vars.sabr_vol_cube1);
    let vol: Arc<dyn SwaptionVolatilityStructure> = Arc::clone(&cube) as _;
    let weights = Matrix::from_elem(4, 1, 1.0);
    let end_criteria = EndCriteria::new(20, Some(10), 1e-6, 1e-6, Some(1e-6)).unwrap();
    let mut method = LevenbergMarquardt::new(1e-8, 1e-8, 1e-8, false);
    let tenor = years(2);
    let lengths = market.swap_lengths().to_vec();
    let close = |a: &CmsMarket, b: &CmsMarket| {
        (0..4).all(|i| {
            (a.implied_cms_spreads()[(i, 0)] - b.implied_cms_spreads()[(i, 0)]).abs() < 1e-12
        })
    };

    let on_price = CmsMarketCalibration::new(
        Arc::clone(&cube),
        market.clone(),
        weights.clone(),
        CmsCalibrationType::OnPrice,
    )
    .unwrap();
    let result = on_price
        .compute(
            &end_criteria,
            &mut method,
            &Array::from(vec![0.5, 0.01]),
            false,
        )
        .unwrap();
    let (beta, reversion) = (result.parameters[0], result.parameters[1]);
    assert!((result.error - result.cms_market.weighted_spot_npv_error(&weights)).abs() < 1e-15);
    cube.recalibration(beta, tenor).unwrap();
    assert!(close(
        &market.reprice(&vol, Some(reversion)).unwrap(),
        &result.cms_market
    ));

    let on_spread = CmsMarketCalibration::new(
        Arc::clone(&cube),
        market.clone(),
        weights.clone(),
        CmsCalibrationType::OnSpread,
    )
    .unwrap();
    let mut guess = Matrix::from_elem(3, 1, 0.5);
    guess[(2, 0)] = 0.1;
    let result = on_spread
        .compute_parametric(&end_criteria, &mut method, &guess, false, Some(0.01))
        .unwrap();
    let p = &result.parameters;
    let betas: Vec<Real> = lengths
        .iter()
        .map(|&length| {
            let t = cube.time_from_reference(cube.option_date_from_tenor(length).unwrap());
            (p[(1, 0)] - p[(0, 0)]).mul_add((-p[(2, 0)] * t).exp(), p[(0, 0)])
        })
        .collect();
    cube.recalibration_with_lengths(&lengths, &betas, tenor)
        .unwrap();
    assert!(close(
        &market.reprice(&vol, Some(p[(0, 1)])).unwrap(),
        &result.cms_market
    ));

    // One iteration stays near the guess: the mean reversion starts from
    // the transformed guess.
    let short = EndCriteria::new(3, Some(2), 1e-6, 1e-6, Some(1e-6)).unwrap();
    let result = on_spread
        .compute(&short, &mut method, &Array::from(vec![0.5, 0.01]), false)
        .unwrap();
    assert!(
        (result.parameters[1] - 0.01).abs() < 0.005,
        "{}",
        result.parameters[1]
    );

    assert!(
        CmsMarketCalibration::new(
            cube,
            market,
            Matrix::from_elem(4, 2, 1.0),
            CmsCalibrationType::OnSpread
        )
        .is_err()
    );
}

/// The ATM strike provider picks the short index up to its tenor and the
/// long one beyond (Rust-only).
#[test]
fn test_swap_index_atm_strike_provider() {
    let vars = CommonVars::new();
    let build = |fixed: i32| {
        SwapIndex::new(
            "provider",
            years(5),
            2,
            vars.ibor_index.currency().clone(),
            vars.ibor_index.fixing_calendar(),
            Period::new(fixed, TimeUnit::Months),
            BusinessDayConvention::ModifiedFollowing,
            DayCounter::new(Actual365Fixed::new()),
            (*vars.ibor_index).clone(),
        )
    };
    let (long, short) = (build(12), build(3));
    let provider = SwapIndexAtmStrikeProvider::new(long.clone(), short.clone());
    let date = vars.today + years(1);
    let at = |index: &SwapIndex, tenor: Period| {
        index.clone_with_tenor(tenor).forecast_fixing(date).unwrap()
    };
    assert_eq!(provider.short_swap_tenor(), years(5));
    assert!((provider.atm_strike(date, years(2)).unwrap() - at(&short, years(2))).abs() < 1e-15);
    assert!((provider.atm_strike(date, years(10)).unwrap() - at(&long, years(10))).abs() < 1e-15);
    assert!((at(&short, years(2)) - at(&long, years(2))).abs() > 1e-6);
    assert!((provider.swap_length(date, years(10)).unwrap() - 10.0).abs() < 1e-12);
}

/// The CMS leg pays Actual/360 whatever the swap index's day counter
/// (Rust-only).
#[test]
fn test_make_cms_day_counter() {
    let vars = CommonVars::new();
    let index = Arc::new(
        EuriborSwapIsdaFixA::with_forwarding(years(10), Some(Arc::clone(&vars.term_structure)))
            .unwrap()
            .into_swap_index(),
    );
    assert_ne!(index.day_counter(), &DayCounter::new(Actual360::new()));
    let swap = MakeCms::new(years(2), index, None, vars.today)
        .build()
        .unwrap();
    for flow in &swap.legs()[0] {
        assert_eq!(
            flow.as_coupon().unwrap().day_counter(),
            &DayCounter::new(Actual360::new())
        );
    }
}

/// After section recalibrations, an ATM-calibrated cube recalibrates its
/// dense parameters (Rust-only).
#[test]
fn test_update_after_recalibration() {
    let vars = CommonVars::new();
    let cube = &vars.atm_calibrated_cube;
    let before = cube.dense_sabr_parameters().unwrap();
    cube.recalibration(0.9, years(2)).unwrap();
    let recalibrated = cube.dense_sabr_parameters().unwrap();
    cube.update_after_recalibration().unwrap();
    let after = cube.dense_sabr_parameters().unwrap();
    let differs = |a: &Matrix, b: &Matrix| {
        (0..a.rows()).any(|i| (0..a.columns()).any(|j| (a[(i, j)] - b[(i, j)]).abs() > 1e-10))
    };
    assert!(differs(&recalibrated, &after));
    assert!(differs(&before, &after));
}

/// The parametric fit's decay is squared: re-applying the fitted
/// `betaInf`, `beta0` and decay reproduces the market, with betas kept
/// apart by a short fit (Rust-only).
#[test]
fn test_parametric_calibration_decay() {
    let vars = CommonVars::new();
    let market = calibration_market(&vars);
    let cube = Arc::clone(&vars.sabr_vol_cube1);
    let vol: Arc<dyn SwaptionVolatilityStructure> = Arc::clone(&cube) as _;
    let calibration = CmsMarketCalibration::new(
        Arc::clone(&cube),
        market.clone(),
        Matrix::from_elem(4, 1, 1.0),
        CmsCalibrationType::OnSpread,
    )
    .unwrap();
    let mut guess = Matrix::from_elem(3, 1, 0.2);
    guess[(1, 0)] = 0.8;
    guess[(2, 0)] = 0.3;
    let short = EndCriteria::new(3, Some(2), 1e-6, 1e-6, Some(1e-6)).unwrap();
    let mut method = LevenbergMarquardt::new(1e-8, 1e-8, 1e-8, false);
    let result = calibration
        .compute_parametric(&short, &mut method, &guess, true, Some(0.01))
        .unwrap();
    let p = &result.parameters;
    let lengths = market.swap_lengths().to_vec();
    let betas: Vec<Real> = lengths
        .iter()
        .map(|&length| {
            let t = cube.time_from_reference(cube.option_date_from_tenor(length).unwrap());
            (p[(1, 0)] - p[(0, 0)]).mul_add((-p[(2, 0)] * t).exp(), p[(0, 0)])
        })
        .collect();
    assert!((betas[0] - betas[3]).abs() > 0.05, "{betas:?}");
    cube.recalibration_with_lengths(&lengths, &betas, years(2))
        .unwrap();
    let repriced = market.reprice(&vol, Some(0.01)).unwrap();
    for i in 0..4 {
        assert!(
            (repriced.implied_cms_spreads()[(i, 0)]
                - result.cms_market.implied_cms_spreads()[(i, 0)])
                .abs()
                < 1e-12
        );
    }
}
