#![allow(clippy::unwrap_used, reason = "integration tests unwrap deterministic fixture setup")]

//! End-to-end reproduction of ORE `Examples/Legacy/Example_1` (`Swap_20y` exposure profile)
//! using an explicit evaluation date (`asof_date`) and path-local `FixingHistory` (zero global state).

use rustingale_core::{Real, SimpleQuote};
use rustingale_currencies::{CHFCurrency, EURCurrency, GBPCurrency, JPYCurrency, USDCurrency};
use rustingale_engines::DiscountingSwapEngine;
use rustingale_indexes::{
    CHFLibor, Euribor, FixingHistory, GBPLibor, IborIndex, Index, InterestRateIndex, JPYLibor,
    USDLibor,
};
use rustingale_instruments::{PricingEngine, SwapType, VanillaSwap, VanillaSwapTerms};
use rustingale_math::interpolations::{Extrapolator, LogLinear};
use rustingale_math::optimization::{EndCriteria, LevenbergMarquardt};
use rustingale_math::randomnumbers::sobol::DirectionIntegers;
use rustingale_math::randomnumbers::sobol_brownian_bridge::SobolBrownianGeneratorOrdering;
use rustingale_math::{Matrix, SalvagingAlgorithm};
use rustingale_models::calibration::CalibrationErrorType;
use rustingale_models::shortrate::swaption_helper::{SwaptionHelper, SwaptionHelperTerms};
use rustingale_termstructures::{InterpolatedDiscountCurve, VolatilityType, YieldTermStructure};
use rustingale_time::calendars::{
    JointCalendar, JointCalendarRule, NullCalendar, Switzerland, Target, UnitedKingdom,
    UnitedKingdomMarket, UnitedStates, UnitedStatesMarket,
};
use rustingale_time::daycounters::{
    Actual360, Actual365Fixed, ActualActual, ActualActualConvention, Thirty360,
    Thirty360Convention,
};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Month, Period,
    Schedule, TimeUnit,
};
use std::collections::BTreeSet;
use std::sync::Arc;

use rustingale_ore::models::cross_asset_model::{
    AssetType, CamParametrization, CrossAssetModel, Discretization, SharedCrossAssetModel,
};
use rustingale_ore::models::fx_bs::FxBsPiecewiseConstantParametrization;
use rustingale_ore::models::ir_lgm1f::IrLgm1fPiecewiseConstantParametrization;
use rustingale_ore::models::ir_model::IrMeasure;
use rustingale_ore::pricing_engines::analytic_cc_lgm_fx_option_engine::AnalyticCcLgmFxOptionEngine;
use rustingale_ore::pricing_engines::analytic_lgm_swaption_engine::{
    AnalyticLgmSwaptionEngine, FloatSpreadMapping,
};
use rustingale_ore::pricing_engines::fx_eq_option_helper::FxEqOptionHelper;
use rustingale_ore::simulation::{
    CrossAssetModelScenarioGenerator, DateGrid, DynamicYieldTermStructure, SequenceType,
    apply_projected_fixings, build_lgm_simulated_discount_curve,
};
use rustingale_ore::xva::{ExposureCalculator, ExposureProfile, NpvCube};

type FxSpec<'a> = (
    usize,
    &'a Arc<SimpleQuote>,
    &'a Arc<dyn YieldTermStructure>,
    [Real; 6],
);

fn d(y: i32, m: u8, day: u8) -> Date {
    let month = match m {
        1 => Month::January,
        2 => Month::February,
        3 => Month::March,
        4 => Month::April,
        5 => Month::May,
        6 => Month::June,
        7 => Month::July,
        8 => Month::August,
        9 => Month::September,
        10 => Month::October,
        11 => Month::November,
        12 => Month::December,
        _ => panic!("invalid month {m}"),
    };
    Date::new(i32::from(day), month, y).unwrap()
}

fn build_discount_curve(
    asof: Date,
    pillars: &[((i32, u8, u8), Real)],
) -> Arc<dyn YieldTermStructure> {
    let dc = DayCounter::new(Actual365Fixed::new());
    let mut dates = Vec::with_capacity(pillars.len() + 1);
    let mut dfs = Vec::with_capacity(pillars.len() + 1);
    dates.push(asof);
    dfs.push(1.0);
    for &((y, m, day), df) in pillars {
        dates.push(d(y, m, day));
        dfs.push(df);
    }
    let mut curve = InterpolatedDiscountCurve::with_interpolator(
        dates,
        dfs,
        dc,
        Calendar::new(NullCalendar::new()),
        &LogLinear,
    )
    .unwrap();
    curve.enable_extrapolation();
    Arc::new(curve)
}

#[expect(
    clippy::too_many_arguments,
    reason = "helper for Example_1 per-currency LGM calibration"
)]
fn calibrate_lgm_currency(
    shared_cam: &mut SharedCrossAssetModel,
    ccy_idx: usize,
    asof: Date,
    yts: &Arc<dyn YieldTermStructure>,
    index: &Arc<IborIndex>,
    fixed_tenor: Period,
    fixed_dc: &DayCounter,
    float_dc: &DayCounter,
    coterm_vols: &[(i32, i32, Real)],
    vol_type: VolatilityType,
) {
    let eng = Arc::new(
        AnalyticLgmSwaptionEngine::from_shared_model(
            shared_cam,
            ccy_idx,
            None,
            FloatSpreadMapping::ProRata,
            0.0,
        )
        .unwrap(),
    );

    let mut basket = Vec::with_capacity(coterm_vols.len());
    for &(exp_y, term_y, vol) in coterm_vols {
        let mut h = SwaptionHelper::from_terms(
            &SwaptionHelperTerms {
                error_type: CalibrationErrorType::RelativePriceError,
                strike: None,
                nominal: 1.0,
                volatility_type: vol_type,
                shift: 0.0,
                ..SwaptionHelperTerms::new(
                    Period::new(exp_y, TimeUnit::Years),
                    Period::new(term_y, TimeUnit::Years),
                    Arc::clone(index),
                    fixed_tenor,
                    fixed_dc.clone(),
                    float_dc.clone(),
                )
            },
            Arc::new(SimpleQuote::new(vol)),
            yts,
            asof,
        )
        .unwrap();
        h.set_pricer(eng.clone());
        basket.push(h);
    }

    let mut lm = LevenbergMarquardt::new(1.0e-8, 1.0e-8, 1.0e-8, false);
    let ec = EndCriteria::new(1000, Some(500), 1.0e-8, 1.0e-8, Some(1.0e-8)).unwrap();
    shared_cam
        .calibrate_ir_lgm1f_volatilities_iterative(ccy_idx, &mut basket, &mut lm, &ec, None, &[])
        .unwrap();
}

#[expect(
    clippy::too_many_lines,
    reason = "self-contained Example_1 5-ccy IR+FX fixture matching ORE market_20160205_flat"
)]
fn calibrate_all_example_1(asof: Date) -> (Arc<CrossAssetModel>, Vec<Arc<dyn YieldTermStructure>>) {
    let eur_yts = build_discount_curve(
        asof,
        &[
            ((2016, 5, 5), 0.995_037_462_944_926),
            ((2016, 8, 5), 0.989_990_100_098_999),
            ((2017, 2, 6), 0.980_179_124_133_947),
            ((2018, 2, 5), 0.961_169_452_258_427),
            ((2019, 2, 5), 0.942_325_561_711_822),
            ((2020, 2, 5), 0.923_850_023_805_460),
            ((2021, 2, 5), 0.905_736_435_118_999),
            ((2023, 2, 6), 0.870_521_227_543_639),
            ((2026, 2, 5), 0.820_359_466_910_539),
            ((2028, 2, 7), 0.788_420_643_268_876),
            ((2031, 2, 5), 0.743_030_673_795_904),
            ((2036, 2, 5), 0.672_991_149_566_563),
        ],
    );
    let usd_yts = build_discount_curve(
        asof,
        &[
            ((2016, 5, 5), 0.998_001_602_216_325),
            ((2016, 8, 5), 0.995_969_571_635_129),
            ((2017, 2, 6), 0.991_460_348_355_224),
            ((2018, 2, 5), 0.981_710_217_397_989),
            ((2019, 2, 5), 0.969_851_116_294_851),
            ((2020, 2, 5), 0.955_903_870_620_914),
            ((2021, 2, 5), 0.939_947_414_906_609),
            ((2023, 2, 6), 0.904_188_702_357_360),
            ((2026, 2, 5), 0.844_303_242_048_709),
            ((2028, 2, 7), 0.803_425_283_219_657),
            ((2031, 2, 5), 0.745_227_190_802_125),
            ((2036, 2, 5), 0.656_121_657_630_776),
        ],
    );
    let gbp_yts = build_discount_curve(
        asof,
        &[
            ((2016, 5, 5), 0.998_346_000_520_617),
            ((2016, 8, 5), 0.995_559_064_675_477),
            ((2017, 2, 6), 0.991_439_984_654_858),
            ((2018, 2, 5), 0.983_617_203_784_738),
            ((2019, 2, 5), 0.974_306_527_718_323),
            ((2020, 2, 5), 0.963_426_097_444_366),
            ((2021, 2, 5), 0.951_119_965_677_405),
            ((2023, 2, 6), 0.919_436_761_145_048),
            ((2026, 2, 5), 0.864_216_698_097_348),
            ((2028, 2, 7), 0.829_105_396_058_739),
            ((2031, 2, 5), 0.780_141_097_348_832),
            ((2036, 2, 5), 0.708_943_237_631_009),
        ],
    );
    let chf_yts = build_discount_curve(
        asof,
        &[
            ((2016, 5, 5), 1.002_172_112_943_998),
            ((2016, 8, 5), 1.004_197_009_316_194),
            ((2017, 2, 6), 1.008_786_078_895_608),
            ((2018, 2, 5), 1.017_077_733_607_163),
            ((2019, 2, 5), 1.024_489_323_662_854),
            ((2020, 2, 5), 1.028_994_650_038_925),
            ((2021, 2, 5), 1.032_201_260_862_152),
            ((2023, 2, 6), 1.028_853_737_222_669),
            ((2026, 2, 5), 1.016_343_418_849_086),
            ((2028, 2, 7), 1.000_375_694_550_156),
            ((2031, 2, 5), 0.982_174_018_062_448),
            ((2036, 2, 5), 0.946_309_415_705_404),
        ],
    );
    let jpy_yts = build_discount_curve(
        asof,
        &[
            ((2016, 5, 5), 0.999_982_250_528_391),
            ((2016, 8, 5), 1.000_146_892_513_551),
            ((2017, 2, 6), 1.000_500_044_101_700),
            ((2018, 2, 5), 1.001_195_257_802_572),
            ((2019, 2, 5), 1.002_512_058_379_763),
            ((2020, 2, 5), 1.003_012_379_265_936),
            ((2021, 2, 5), 1.001_474_140_777_455),
            ((2023, 2, 6), 0.996_831_527_469_765),
            ((2026, 2, 5), 0.980_201_026_930_948),
            ((2028, 2, 7), 0.963_150_113_335_059),
            ((2031, 2, 5), 0.928_186_586_576_045),
            ((2036, 2, 5), 0.864_403_107_198_069),
        ],
    );

    let coterm_years = [
        (1, 19),
        (2, 18),
        (4, 16),
        (6, 14),
        (8, 12),
        (10, 10),
        (12, 8),
        (14, 6),
        (16, 4),
        (18, 2),
        (19, 1),
    ];

    let dc_a365 = DayCounter::new(Actual365Fixed::new());
    let euribor6m = Arc::new(
        Euribor::with_forwarding(Period::new(6, TimeUnit::Months), Some(Arc::clone(&eur_yts)))
            .unwrap()
            .into_ibor(),
    );
    let usdlibor3m = Arc::new(
        USDLibor::with_forwarding(Period::new(3, TimeUnit::Months), Some(Arc::clone(&usd_yts)))
            .unwrap()
            .into_ibor(),
    );
    let gbplibor6m = Arc::new(
        GBPLibor::with_forwarding(Period::new(6, TimeUnit::Months), Some(Arc::clone(&gbp_yts)))
            .unwrap()
            .into_ibor(),
    );
    let chflibor6m = Arc::new(
        CHFLibor::with_forwarding(Period::new(6, TimeUnit::Months), Some(Arc::clone(&chf_yts)))
            .unwrap()
            .into_ibor(),
    );
    let jpylibor6m = Arc::new(
        JPYLibor::with_forwarding(Period::new(6, TimeUnit::Months), Some(Arc::clone(&jpy_yts)))
            .unwrap()
            .into_ibor(),
    );

    // Swaption alpha step times = intermediate swaption expiry times matching LgmBuilder::Bootstrap.
    let ir_grid_for = |idx: &IborIndex| -> Vec<Real> {
        coterm_years[..coterm_years.len() - 1]
            .iter()
            .map(|&(exp_y, _)| {
                let d_ex = idx
                    .fixing_calendar()
                    .advance(
                        asof,
                        exp_y,
                        TimeUnit::Years,
                        BusinessDayConvention::Following,
                        false,
                    )
                    .unwrap();
                dc_a365.year_fraction(asof, d_ex)
            })
            .collect()
    };

    let init_alpha = vec![0.01; coterm_years.len()];
    let kappa_val = [0.03];

    let ir_eur = Box::new(
        IrLgm1fPiecewiseConstantParametrization::new(
            EURCurrency::new(),
            Arc::clone(&eur_yts),
            ir_grid_for(&euribor6m),
            &init_alpha,
            Vec::new(),
            &kappa_val,
            None,
            None,
            None,
        )
        .unwrap(),
    );
    let ir_usd = Box::new(
        IrLgm1fPiecewiseConstantParametrization::new(
            USDCurrency::new(),
            Arc::clone(&usd_yts),
            ir_grid_for(&usdlibor3m),
            &init_alpha,
            Vec::new(),
            &kappa_val,
            None,
            None,
            None,
        )
        .unwrap(),
    );
    let ir_gbp = Box::new(
        IrLgm1fPiecewiseConstantParametrization::new(
            GBPCurrency::new(),
            Arc::clone(&gbp_yts),
            ir_grid_for(&gbplibor6m),
            &init_alpha,
            Vec::new(),
            &kappa_val,
            None,
            None,
            None,
        )
        .unwrap(),
    );
    let ir_chf = Box::new(
        IrLgm1fPiecewiseConstantParametrization::new(
            CHFCurrency::new(),
            Arc::clone(&chf_yts),
            ir_grid_for(&chflibor6m),
            &init_alpha,
            Vec::new(),
            &kappa_val,
            None,
            None,
            None,
        )
        .unwrap(),
    );
    let ir_jpy = Box::new(
        IrLgm1fPiecewiseConstantParametrization::new(
            JPYCurrency::new(),
            Arc::clone(&jpy_yts),
            ir_grid_for(&jpylibor6m),
            &init_alpha,
            Vec::new(),
            &kappa_val,
            None,
            None,
            None,
        )
        .unwrap(),
    );

    let fx_exp_times: Vec<Real> = [1, 2, 3, 4, 5]
        .iter()
        .map(|&y| {
            let d_exp = Calendar::new(NullCalendar::new())
                .advance(
                    asof,
                    y,
                    TimeUnit::Years,
                    BusinessDayConvention::Unadjusted,
                    false,
                )
                .unwrap();
            dc_a365.year_fraction(asof, d_exp)
        })
        .collect();
    let init_sigma = vec![0.10; 6];
    let fx_usd_spot = Arc::new(SimpleQuote::new(1.0 / 1.132_337));
    let fx_gbp_spot = Arc::new(SimpleQuote::new(1.0 / 0.811_938));
    let fx_chf_spot = Arc::new(SimpleQuote::new(1.0 / 1.125_046));
    let fx_jpy_spot = Arc::new(SimpleQuote::new(1.0 / 128.150_46));

    let fx_usd = Box::new(
        FxBsPiecewiseConstantParametrization::new(
            USDCurrency::new(),
            fx_usd_spot.clone(),
            fx_exp_times.clone(),
            &init_sigma,
            None,
        )
        .unwrap(),
    );
    let fx_gbp = Box::new(
        FxBsPiecewiseConstantParametrization::new(
            GBPCurrency::new(),
            fx_gbp_spot.clone(),
            fx_exp_times.clone(),
            &init_sigma,
            None,
        )
        .unwrap(),
    );
    let fx_chf = Box::new(
        FxBsPiecewiseConstantParametrization::new(
            CHFCurrency::new(),
            fx_chf_spot.clone(),
            fx_exp_times.clone(),
            &init_sigma,
            None,
        )
        .unwrap(),
    );
    let fx_jpy = Box::new(
        FxBsPiecewiseConstantParametrization::new(
            JPYCurrency::new(),
            fx_jpy_spot.clone(),
            fx_exp_times,
            &init_sigma,
            None,
        )
        .unwrap(),
    );

    // 9 factors: IR 0..5 (EUR, USD, GBP, CHF, JPY), FX 5..9 (USDEUR, GBPEUR, CHFEUR, JPYEUR).
    let mut corr = Matrix::identity(9);
    for &(i, j, c) in &[(0, 1, 0.3), (0, 2, 0.3), (1, 2, 0.3)] {
        corr[(i, j)] = c;
        corr[(j, i)] = c;
    }

    let cam = CrossAssetModel::new(
        vec![
            CamParametrization::IrLgm1f(ir_eur),
            CamParametrization::IrLgm1f(ir_usd),
            CamParametrization::IrLgm1f(ir_gbp),
            CamParametrization::IrLgm1f(ir_chf),
            CamParametrization::IrLgm1f(ir_jpy),
            CamParametrization::FxBs(fx_usd),
            CamParametrization::FxBs(fx_gbp),
            CamParametrization::FxBs(fx_chf),
            CamParametrization::FxBs(fx_jpy),
        ],
        Some(corr),
        SalvagingAlgorithm::None,
        IrMeasure::Lgm,
        Discretization::Exact,
        None,
        true,
    )
    .unwrap();
    let mut shared_cam = SharedCrossAssetModel::from_model(cam);

    let dc_30_360 = DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis));
    let dc_a360 = DayCounter::new(Actual360::new());

    let eur_vols: Vec<_> = coterm_years.iter().map(|&(e, t)| (e, t, 0.0050)).collect();
    let usd_q = [
        0.433_356,
        0.415_769_2,
        0.379_77,
        0.365_586_9,
        0.354_627_33,
        0.343_264,
        0.335_710_53,
        0.323_141_6,
        0.309_107,
        0.303_046_6,
        0.302_042_8,
    ];
    let usd_vols: Vec<_> = coterm_years
        .iter()
        .zip(usd_q)
        .map(|(&(e, t), v)| (e, t, v))
        .collect();
    let gbp_q = [
        0.539_055,
        0.518_346_8,
        0.468_239_4,
        0.433_978_6,
        0.417_590_8,
        0.406_772,
        0.410_046_8,
        0.411_158_7,
        0.426_447_6,
        0.465_638_2,
        0.516_833_8,
    ];
    let gbp_vols: Vec<_> = coterm_years
        .iter()
        .zip(gbp_q)
        .map(|(&(e, t), v)| (e, t, v))
        .collect();
    let chf_q = [
        0.007_34,
        0.007_184_2,
        0.007_501_2,
        0.007_950_1,
        0.007_979_93,
        0.007_863,
        0.007_412_07,
        0.006_878_9,
        0.006_478_6,
        0.006_865_8,
        0.007_254_4,
    ];
    let chf_vols: Vec<_> = coterm_years
        .iter()
        .zip(chf_q)
        .map(|(&(e, t), v)| (e, t, v))
        .collect();
    let jpy_q = [
        0.823_465,
        0.768_758,
        0.651_475_8,
        0.576_690_5,
        0.517_302_4,
        0.448_872,
        0.438_647_2,
        0.408_652_6,
        0.396_266_6,
        0.446_717_2,
        0.477_664_2,
    ];
    let jpy_vols: Vec<_> = coterm_years
        .iter()
        .zip(jpy_q)
        .map(|(&(e, t), v)| (e, t, v))
        .collect();

    calibrate_lgm_currency(
        &mut shared_cam,
        0,
        asof,
        &eur_yts,
        &euribor6m,
        Period::new(1, TimeUnit::Years),
        &dc_30_360,
        &dc_a360,
        &eur_vols,
        VolatilityType::Normal,
    );
    calibrate_lgm_currency(
        &mut shared_cam,
        1,
        asof,
        &usd_yts,
        &usdlibor3m,
        Period::new(1, TimeUnit::Years),
        &dc_30_360,
        &dc_a360,
        &usd_vols,
        VolatilityType::ShiftedLognormal,
    );
    calibrate_lgm_currency(
        &mut shared_cam,
        2,
        asof,
        &gbp_yts,
        &gbplibor6m,
        Period::new(6, TimeUnit::Months),
        &dc_a365,
        &dc_a365,
        &gbp_vols,
        VolatilityType::ShiftedLognormal,
    );
    calibrate_lgm_currency(
        &mut shared_cam,
        3,
        asof,
        &chf_yts,
        &chflibor6m,
        Period::new(1, TimeUnit::Years),
        &dc_30_360,
        &dc_a360,
        &chf_vols,
        VolatilityType::Normal,
    );
    calibrate_lgm_currency(
        &mut shared_cam,
        4,
        asof,
        &jpy_yts,
        &jpylibor6m,
        Period::new(6, TimeUnit::Months),
        &dc_a365,
        &dc_a360,
        &jpy_vols,
        VolatilityType::ShiftedLognormal,
    );

    let mut lm = LevenbergMarquardt::new(1.0e-8, 1.0e-8, 1.0e-8, false);
    let ec = EndCriteria::new(1000, Some(500), 1.0e-8, 1.0e-8, Some(1.0e-8)).unwrap();
    let fx_specs: [FxSpec<'_>; 4] = [
        (
            0,
            &fx_usd_spot,
            &usd_yts,
            [0.120_825, 0.120_465, 0.122_993, 0.126_920, 0.129_360, 0.136_280],
        ),
        (
            1,
            &fx_gbp_spot,
            &gbp_yts,
            [0.129_775, 0.129_230, 0.130_450, 0.131_050, 0.131_458, 0.132_277],
        ),
        (
            2,
            &fx_chf_spot,
            &chf_yts,
            [0.092_903, 0.098_825, 0.104_950, 0.110_022, 0.118_632, 0.138_440],
        ),
        (
            3,
            &fx_jpy_spot,
            &jpy_yts,
            [0.137_662, 0.138_448, 0.138_607, 0.138_796, 0.142_413, 0.155_666],
        ),
    ];
    let fx_exp_yrs = [1, 2, 3, 4, 5, 10];
    for (fx_idx, spot, for_yts, vols) in fx_specs {
        let mut eng = AnalyticCcLgmFxOptionEngine::from_shared(&shared_cam, fx_idx);
        eng.set_cache(true);
        let eng = Arc::new(eng);
        let mut helpers = Vec::new();
        for (&yr, &v) in fx_exp_yrs.iter().zip(&vols) {
            let exp_date = Calendar::new(NullCalendar::new())
                .advance(
                    asof,
                    yr,
                    TimeUnit::Years,
                    BusinessDayConvention::Unadjusted,
                    false,
                )
                .unwrap();
            let mut h = FxEqOptionHelper::from_date(
                exp_date,
                None,
                &(spot.clone() as Arc<dyn rustingale_core::Quote>),
                Arc::new(SimpleQuote::new(v)),
                &eur_yts,
                for_yts,
                CalibrationErrorType::RelativePriceError,
            )
            .unwrap();
            h.set_pricing_engine(eng.clone());
            helpers.push(h);
        }
        shared_cam
            .calibrate_bs_volatilities_iterative(
                AssetType::Fx,
                fx_idx,
                &mut helpers,
                &mut lm,
                &ec,
                None,
                &[],
            )
            .unwrap();
    }

    let snap = shared_cam.snapshot();
    (
        Arc::new(snap),
        vec![eur_yts, usd_yts, gbp_yts, chf_yts, jpy_yts],
    )
}

#[expect(clippy::too_many_lines, reason = "end-to-end simulation driver")]
fn run_example_1() -> (ExposureProfile, Real, Real) {
    let asof = d(2016, 2, 5);
    let (model, initial_curves) = calibrate_all_example_1(asof);

    let joint_cal = Calendar::new(JointCalendar::quad(
        Target::new(),
        UnitedStates::new(UnitedStatesMarket::Settlement),
        UnitedKingdom::new(UnitedKingdomMarket::Settlement),
        Switzerland::new(),
        JointCalendarRule::JoinHolidays,
    ));
    let dc_isda = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let date_grid = DateGrid::from_grid_spec(asof, "81,3M", joint_cal, dc_isda).unwrap();
    let tenors = CrossAssetModelScenarioGenerator::default_sim_tenors().unwrap();

    let n_samples = 1000;
    let mut scen_gen = CrossAssetModelScenarioGenerator::new(
        model,
        initial_curves,
        date_grid.clone(),
        tenors,
        SequenceType::SobolBrownianBridge {
            ordering: SobolBrownianGeneratorOrdering::Steps,
            direction_integers: DirectionIntegers::JoeKuoD7,
        },
        42,
        true,
    )
    .unwrap();

    let sim_curve_dc = DayCounter::new(Actual365Fixed::new());
    let t0_sim_curve: Arc<dyn YieldTermStructure> = Arc::new(
        build_lgm_simulated_discount_curve(
            asof,
            0.0,
            0.0,
            scen_gen.model().ir_lgm1f(0).unwrap(),
            scen_gen.initial_curves()[0].as_ref(),
            scen_gen.tenors(),
            &Calendar::new(NullCalendar::new()),
            &sim_curve_dc,
            true,
        )
        .unwrap(),
    );
    let dyn_curve = Arc::new(DynamicYieldTermStructure::new(
        Arc::clone(&t0_sim_curve),
        true,
    ));
    let dyn_curve_trait: Arc<dyn YieldTermStructure> = dyn_curve.clone();

    let path_fixings = FixingHistory::new();
    let euribor6m = Arc::new(
        Euribor::with_forwarding(
            Period::new(6, TimeUnit::Months),
            Some(Arc::clone(&dyn_curve_trait)),
        )
        .unwrap()
        .into_ibor()
        .with_fixing_history(path_fixings.clone()),
    );

    let target = Calendar::new(Target::new());
    let fixed_schedule = Schedule::new(
        d(2016, 3, 1),
        d(2036, 3, 1),
        Period::new(1, TimeUnit::Years),
        target.clone(),
        BusinessDayConvention::Following,
        BusinessDayConvention::Following,
        DateGenerationRule::Forward,
        false,
        None,
        None,
    )
    .unwrap();
    let float_schedule = Schedule::new(
        d(2016, 3, 1),
        d(2036, 3, 1),
        Period::new(6, TimeUnit::Months),
        target,
        BusinessDayConvention::ModifiedFollowing,
        BusinessDayConvention::ModifiedFollowing,
        DateGenerationRule::Forward,
        false,
        None,
        None,
    )
    .unwrap();

    let swap = VanillaSwap::new(VanillaSwapTerms {
        swap_type: SwapType::Receiver,
        nominal: 10_000_000.0,
        fixed_schedule,
        fixed_rate: 0.02,
        fixed_day_count: DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis)),
        floating_schedule: float_schedule.clone(),
        ibor_index: Arc::clone(&euribor6m),
        spread: 0.0,
        floating_day_count: DayCounter::new(Actual360::new()),
        payment_convention: Some(BusinessDayConvention::ModifiedFollowing),
        use_indexed_coupons: None,
    })
    .unwrap();
    let trade_maturity = swap.fixed_vs_floating().maturity_date().unwrap();

    let mut fixing_dates = BTreeSet::new();
    for dt in float_schedule.dates().windows(2) {
        if let Ok(fd) = euribor6m.fixing_date(dt[0]) {
            fixing_dates.insert(fd);
        }
    }

    let t0_engine = DiscountingSwapEngine::new(Arc::clone(&dyn_curve_trait), asof)
        .with_include_settlement_date_flows(true);
    let t0_npv = t0_engine.calculate(&swap).unwrap().value;

    let mut cube = NpvCube::new(
        asof,
        date_grid.dates().to_vec(),
        vec!["Swap_20y".to_string()],
        n_samples,
    )
    .unwrap();
    cube.set_t0(0, t0_npv).unwrap();

    let mut sample0_numeraire = 0.0;

    for sample_idx in 0..n_samples {
        path_fixings.clear_history(&euribor6m.name());
        dyn_curve.update(Arc::clone(&t0_sim_curve)).unwrap();
        let mut prev_date = asof;

        let path = scen_gen.next_path().unwrap();
        for (date_idx, step) in path.steps.iter().enumerate() {
            apply_projected_fixings(&euribor6m, &fixing_dates, prev_date, step.date).unwrap();

            let param = scen_gen.model().ir_lgm1f(0).unwrap();
            let sim_curve = Arc::new(
                build_lgm_simulated_discount_curve(
                    step.date,
                    step.time,
                    step.ir_states[0],
                    param,
                    scen_gen.initial_curves()[0].as_ref(),
                    scen_gen.tenors(),
                    &Calendar::new(NullCalendar::new()),
                    &sim_curve_dc,
                    true,
                )
                .unwrap(),
            );
            dyn_curve.update(sim_curve).unwrap();

            let engine = DiscountingSwapEngine::new(Arc::clone(&dyn_curve_trait), step.date)
                .with_include_settlement_date_flows(true);
            let npv = engine.calculate(&swap).unwrap().value;
            cube.set(0, date_idx, sample_idx, npv / step.numeraire)
                .unwrap();

            if date_idx == 0 && sample_idx == 0 {
                sample0_numeraire = step.numeraire;
            }
            prev_date = step.date;
        }
    }

    let calc = ExposureCalculator::new(0.95, false).unwrap();
    let profile = calc
        .compute_trade_exposure(&cube, 0, trade_maturity, scen_gen.initial_curves()[0].as_ref())
        .unwrap();
    (profile, t0_npv, sample0_numeraire)
}

#[test]
fn test_example_1_swap_20y_exposure() {
    let (profile, t0_npv, sample0_numeraire) = run_example_1();

    assert_eq!(profile.rows.len(), 82);
    assert_eq!(profile.rows[0].date, d(2016, 2, 5));
    assert_eq!(profile.rows[1].date, d(2016, 5, 6));
    assert_eq!(profile.rows[81].date, d(2036, 5, 6));

    // Exact t0 NPV and sample 0 step 0 numeraire match vs ORE Example_1 Output.
    assert!((t0_npv - 597.9564).abs() < 1.0, "t0_npv={t0_npv}");
    assert!(
        (sample0_numeraire - 1.005_029_35).abs() < 1.0e-6,
        "sample0_numeraire={sample0_numeraire}"
    );

    // Post-maturity (2036-05-06 > 2036-03-03) exposure collapses to zero.
    assert!((profile.rows[81].epe).abs() < 1.0e-9);
    assert!((profile.rows[81].ene).abs() < 1.0e-9);
    assert!((profile.rows[81].pfe).abs() < 1.0e-9);
    assert!((profile.rows[81].time_weighted_basel_epe).abs() < 1.0e-9);
    assert!((profile.rows[81].time_weighted_basel_eepe).abs() < 1.0e-9);

    let rel_diff = |got: Real, exp: Real| (got - exp).abs() / exp;
    let benchmarks: [(usize, Real, Real, Real, Real); 8] = [
        (1, 162_395.0, 161_787.0, 687_597.0, 0.06),
        (2, 223_660.0, 222_857.0, 947_969.0, 0.065),
        (4, 366_189.0, 264_126.0, 1_501_715.0, 0.07),
        (8, 457_523.0, 362_585.0, 1_890_320.0, 0.03),
        (20, 579_645.0, 493_138.0, 2_726_487.0, 0.075),
        (40, 525_417.0, 447_752.0, 2_684_865.0, 0.03),
        (60, 326_804.0, 261_450.0, 1_840_321.0, 0.065),
        (80, 72_629.0, 7_031.0, 306_503.0, 0.05),
    ];
    for &(row_idx, exp_epe, exp_ene, exp_pfe, tol) in &benchmarks {
        let r = &profile.rows[row_idx];
        assert!(
            rel_diff(r.epe, exp_epe) < tol,
            "row {row_idx} ({}) EPE got={:.0} exp={exp_epe:.0}",
            r.date,
            r.epe
        );
        assert!(
            rel_diff(r.ene, exp_ene) < tol,
            "row {row_idx} ({}) ENE got={:.0} exp={exp_ene:.0}",
            r.date,
            r.ene
        );
        assert!(
            rel_diff(r.pfe, exp_pfe) < tol,
            "row {row_idx} ({}) PFE got={:.0} exp={exp_pfe:.0}",
            r.date,
            r.pfe
        );
    }
}
