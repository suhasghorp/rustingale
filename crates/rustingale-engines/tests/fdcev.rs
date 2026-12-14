//! Port of `test-suite/fdcev.cpp`: the CEV density's (local) martingale
//! property and the FD CEV engine against the analytic one.
//!
//! The C++ tests only check the martingale gap and the FD-analytic agreement
//! to 0.01; here the values are also checked against C++'s own, printed by a
//! reference program built on QuantLib 1.44.

use std::sync::Arc;

use rustingale_core::OptionType::{Call, Put};
use rustingale_core::{CashOrNothingPayoff, OptionType, PlainVanillaPayoff, QL_EPSILON, Real};
use rustingale_engines::{AnalyticCevEngine, CevCalculator, FdCevVanillaEngine};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::Array;
use rustingale_math::distributions::InverseCumulativeNormal;
use rustingale_math::integrals::Integrator;
use rustingale_math::integrals::gauss_lobatto::GaussLobattoIntegral;
use rustingale_math::randomnumbers::{InverseCumulativeRng, MersenneTwisterUniformRng};
use rustingale_math::statistics::GeneralStatistics;
use rustingale_methods::finitedifferences::{
    Fdm1dMesher, FdmCellAveragingInnerValue, FdmInnerValueCalculator, FdmLinearOp,
    FdmLinearOpComposite, FdmMesher, FdmMesherComposite, Uniform1dMesher,
};
use rustingale_models::finitedifferences::{FdmCev1dMesher, FdmCevOp};
use rustingale_models::rnd::{CevRndCalculator, RiskNeutralDensityCalculator};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure, ZeroCurve};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, Exercise, Month, Period, TimeUnit};

fn close(calculated: Real, expected: Real, tolerance: Real, what: &str) {
    assert!(
        (calculated - expected).abs() <= tolerance,
        "{what}: calculated {calculated}, expected {expected}, difference {:e}, tolerance {tolerance:e}",
        (calculated - expected).abs()
    );
}

/// `(beta, E[F_1])` from C++, for `f0 = 2.1`, `alpha = 1.75`.
const MARTINGALE_CASES: [(Real, Real); 5] = [
    (-2.4, 2.100_000_000_000_001),
    (0.23, 2.100_000_000_000_191_5),
    (0.9, 2.099_999_999_993_312_5),
    (1.1, 2.092_740_781_252_955_7),
    (1.5, 0.561_271_658_484_989_94),
];

#[test]
fn test_local_martingale() {
    let t = 1.0;
    let (f0, alpha) = (2.1, 1.75);
    for (beta, cpp_expectation) in MARTINGALE_CASES {
        let rnd = CevRndCalculator::new(f0, alpha, beta).unwrap();
        let eps = 1e-10;
        let tol = 100.0 * eps;
        let upper_bound = 10.0 * rnd.invcdf(1.0 - eps, t).unwrap();
        let expectation = GaussLobattoIntegral::with_defaults(10_000, eps)
            .unwrap()
            .integrate(&|f| f * rnd.pdf(f, t).unwrap(), QL_EPSILON, upper_bound)
            .unwrap();
        let diff = expectation - f0;
        if beta < 1.0 {
            assert!(diff.abs() <= tol, "beta {beta}: E[F_t] - F_0 = {diff:e}");
        } else {
            assert!(
                diff < -tol,
                "beta {beta}: E[F_t] - F_0 = {diff:e} should be negative"
            );
        }
        close(expectation, cpp_expectation, 1e-9, "E[F_t] against C++");

        if beta > 1.2 {
            // C++ PseudoRandom::rng_type: Mersenne twister through the inverse normal
            let mut rng =
                InverseCumulativeRng::<MersenneTwisterUniformRng, InverseCumulativeNormal>::new(
                    MersenneTwisterUniformRng::new(42),
                );
            let n_steps = 2000;
            let sqrt_dt = (t / Real::from(n_steps)).sqrt();
            let mut stat = GeneralStatistics::new();
            for _ in 0..5000 {
                let mut f: Real = f0;
                for _ in 0..n_steps {
                    f += alpha * f.powf(beta) * rng.next().value * sqrt_dt;
                    f = f.max(0.0);
                    if f == 0.0 {
                        break; // absorbing boundary
                    }
                }
                stat.add(f - f0);
            }
            let calculated = stat.mean().unwrap();
            let error = stat.error_estimate().unwrap();
            assert!(
                (calculated - diff).abs() <= 2.35 * error,
                "beta {beta}: MC {calculated} against {diff}, error {error}"
            );
            close(
                calculated,
                -1.545_741_309_307_717_2,
                1e-10,
                "MC mean against C++",
            );
            close(
                error,
                0.015_575_745_732_629_468,
                1e-12,
                "MC error against C++",
            );
        }
    }
}

/// `(type, beta, analytic, fd npv, fd delta, fd gamma, fd theta)` from C++.
type OpCase = (OptionType, Real, Real, Real, Real, Real, Real);
const OP_CASES: [OpCase; 12] = [
    (
        Call,
        -2.0,
        0.006_216_645_596_156_709_7,
        0.006_216_653_459_788_544_8,
        0.074_458_973_289_722_633,
        0.804_663_775_858_150_52,
        -0.010_703_333_634_250_406,
    ),
    (
        Call,
        -0.5,
        0.101_437_717_092_921_67,
        0.101_435_834_460_624_04,
        0.279_579_772_108_686_18,
        0.605_099_105_268_112_06,
        -0.065_899_774_157_086_241,
    ),
    (
        Call,
        0.45,
        0.284_944_398_875_828_51,
        0.284_940_157_918_555_26,
        0.404_187_229_491_659_47,
        0.321_891_717_747_282_54,
        -0.133_965_339_011_249_13,
    ),
    (
        Call,
        0.6,
        0.328_507_773_197_129_09,
        0.328_502_926_210_962_61,
        0.430_120_768_979_667_56,
        0.287_897_960_348_035_66,
        -0.148_173_228_727_849_83,
    ),
    (
        Call,
        0.9,
        0.431_615_301_026_333_16,
        0.431_609_000_437_506_77,
        0.492_150_648_498_915_32,
        0.228_490_220_159_025_01,
        -0.179_849_015_416_965_3,
    ),
    (
        Call,
        1.45,
        0.463_743_985_265_096_08,
        0.468_381_648_819_934_55,
        0.339_063_511_173_917_14,
        -0.059_095_753_047_156_516,
        0.210_759_332_518_491_19,
    ),
    (
        Put,
        -2.0,
        0.178_358_240_881_168_22,
        0.178_359_140_183_031_09,
        -0.786_253_459_074_399_47,
        0.804_663_744_453_443_57,
        0.015_123_293_595_131_116,
    ),
    (
        Put,
        -0.5,
        0.273_579_312_377_933_2,
        0.273_578_491_690_681_94,
        -0.581_133_472_194_315_55,
        0.605_097_822_722_569_07,
        -0.040_072_950_486_626_7,
    ),
    (
        Put,
        0.45,
        0.457_085_994_160_839_61,
        0.457_082_741_033_565_17,
        -0.456_525_702_598_674_09,
        0.321_891_582_842_830_59,
        -0.108_138_624_227_992_57,
    ),
    (
        Put,
        0.6,
        0.500_649_368_482_140_48,
        0.500_645_455_446_273_15,
        -0.430_591_878_584_715_98,
        0.287_897_942_715_032_22,
        -0.122_346_583_590_445_78,
    ),
    (
        Put,
        0.9,
        0.603_756_896_311_344_66,
        0.603_751_337_604_918_17,
        -0.368_561_032_247_765_04,
        0.228_490_221_445_329_63,
        -0.154_022_412_420_107_06,
    ),
    (
        Put,
        1.45,
        0.864_070_001_299_691_36,
        0.866_260_249_435_725_1,
        -0.201_704_881_896_284_58,
        0.146_153_924_235_666_14,
        -0.225_154_985_508_845_27,
    ),
];

#[test]
fn test_fdm_cev_op() {
    let today = Date::new(22, Month::February, 2018).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let maturity = today + Period::new(12, TimeUnit::Months);
    let strike = 2.3;
    let r_ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.15, dc).unwrap());
    let (f0, alpha) = (2.1, 0.75);
    for (option_type, beta, cpp_npv, cpp_fd_npv, cpp_delta, cpp_gamma, cpp_theta) in OP_CASES {
        let option =
            VanillaOption::european(PlainVanillaPayoff::new(option_type, strike), maturity);
        let analytic = |f: Real| {
            AnalyticCevEngine::new(f, alpha, beta, Arc::clone(&r_ts))
                .unwrap()
                .calculate(&option)
                .unwrap()
                .value
        };
        let analytic_npv = analytic(f0);
        let eps = 1e-3;
        let analytic_delta =
            (analytic(f0 * (1.0 + eps)) - analytic(f0 * (1.0 - eps))) / (2.0 * eps * f0);

        let fd: OptionResults = FdCevVanillaEngine::new(f0, alpha, beta, Arc::clone(&r_ts))
            .with_t_grid(100)
            .with_x_grid(1000)
            .with_damping_steps(1)
            .with_scaling_factor(1.0)
            .with_eps(1e-6)
            .calculate(&option)
            .unwrap();
        let (npv, delta) = (fd.value, fd.delta.unwrap());
        let case = format!("{option_type:?} beta {beta}");
        close(
            npv,
            analytic_npv,
            0.01,
            &format!("{case}: FD npv against analytic"),
        );
        close(
            delta,
            analytic_delta,
            0.01,
            &format!("{case}: FD delta against analytic"),
        );

        // QuantLib's non-central chi-squared (Ding) against C++'s Boost one
        close(
            analytic_npv,
            cpp_npv,
            1e-12,
            &format!("{case}: analytic npv against C++"),
        );
        close(
            npv,
            cpp_fd_npv,
            1e-12,
            &format!("{case}: FD npv against C++"),
        );
        close(
            delta,
            cpp_delta,
            1e-12,
            &format!("{case}: FD delta against C++"),
        );
        // the second difference amplifies rounding: 1.1e-10 seen
        close(
            fd.gamma.unwrap(),
            cpp_gamma,
            1e-9,
            &format!("{case}: FD gamma against C++"),
        );
        close(
            fd.theta.unwrap(),
            cpp_theta,
            1e-12,
            &format!("{case}: FD theta against C++"),
        );
    }
}

#[test]
fn cev_calculator_rejects_beta_one() {
    assert!(CevCalculator::new(2.1, 0.75, 1.0).is_err());
}

// Beyond C++'s test suite: references from the same QuantLib 1.44 program.

fn today() -> Date {
    Date::new(22, Month::February, 2018).unwrap()
}

fn maturity() -> Date {
    today() + Period::new(12, TimeUnit::Months)
}

fn flat_curve() -> Arc<dyn YieldTermStructure> {
    Arc::new(
        FlatForward::continuous(today(), 0.15, DayCounter::new(Actual365Fixed::new())).unwrap(),
    )
}

/// Zero rates 2%, 5%, 10% at today, six months and two years: the
/// operator's and boundaries' discounting then depend on the times.
fn sloped_curve() -> Arc<dyn YieldTermStructure> {
    let dates = vec![
        today(),
        today() + Period::new(6, TimeUnit::Months),
        today() + Period::new(2, TimeUnit::Years),
    ];
    Arc::new(
        ZeroCurve::new(
            dates,
            vec![0.02, 0.05, 0.10],
            DayCounter::new(Actual365Fixed::new()),
        )
        .unwrap(),
    )
}

/// `(npv, delta, gamma, theta)`
type Greeks = (Real, Real, Real, Real);

fn check_greeks(results: &OptionResults, expected: Greeks, tolerance: Real, case: &str) {
    let (npv, delta, gamma, theta) = expected;
    close(results.value, npv, tolerance, &format!("{case}: npv"));
    close(
        results.delta.unwrap(),
        delta,
        tolerance,
        &format!("{case}: delta"),
    );
    close(
        results.gamma.unwrap(),
        gamma,
        100.0 * tolerance,
        &format!("{case}: gamma"),
    );
    close(
        results.theta.unwrap(),
        theta,
        tolerance,
        &format!("{case}: theta"),
    );
}

/// C++'s default grid but 100 time steps.
fn engine(beta: Real, curve: &Arc<dyn YieldTermStructure>) -> FdCevVanillaEngine {
    FdCevVanillaEngine::new(2.1, 0.75, beta, Arc::clone(curve)).with_t_grid(100)
}

#[test]
fn test_american_and_bermudan_puts() {
    let payoff = PlainVanillaPayoff::new(Put, 2.3);
    let american = VanillaOption::new(
        payoff,
        Exercise::american(today(), maturity(), false).unwrap(),
    );
    let cases: [(Real, Greeks); 3] = [
        (
            0.45,
            (
                0.480_531_863_711_426_7,
                -0.497_468_230_911_208_84,
                0.391_231_608_445_683_28,
                -0.142_556_928_778_983_77,
            ),
        ),
        (
            1.45,
            (
                0.906_352_485_045_190_5,
                -0.228_190_310_237_449_21,
                0.175_332_445_061_592_57,
                -0.289_083_270_015_906_67,
            ),
        ),
        (
            -0.5,
            (
                0.289_844_379_552_972_21,
                -0.640_313_826_002_586_79,
                0.752_664_449_057_027_01,
                -0.061_201_383_081_672_792,
            ),
        ),
    ];
    for (beta, expected) in cases {
        let results = engine(beta, &flat_curve()).calculate(&american).unwrap();
        check_greeks(
            &results,
            expected,
            1e-11,
            &format!("American put beta {beta}"),
        );
    }

    let bermudan = VanillaOption::new(
        payoff,
        Exercise::bermudan(
            vec![today() + Period::new(6, TimeUnit::Months), maturity()],
            false,
        )
        .unwrap(),
    );
    let cases: [(Real, Greeks); 2] = [
        (
            0.45,
            (
                0.470_493_957_760_852_84,
                -0.484_958_087_035_107_51,
                0.370_270_099_965_179_4,
                -0.132_838_216_586_559_45,
            ),
        ),
        (
            1.45,
            (
                0.889_346_748_992_608_24,
                -0.220_978_974_132_776_84,
                0.166_437_634_759_523_69,
                -0.272_732_752_181_664_32,
            ),
        ),
    ];
    for (beta, expected) in cases {
        let results = FdCevVanillaEngine::new(2.1, 0.75, beta, flat_curve())
            .with_x_grid(200)
            .with_scaling_factor(1.5)
            .calculate(&bermudan)
            .unwrap();
        check_greeks(
            &results,
            expected,
            1e-11,
            &format!("Bermudan put beta {beta}, scaling 1.5"),
        );
    }
}

#[test]
fn test_sloped_curve() {
    let cases: [(OptionType, Real, Real, Greeks); 6] = [
        (
            Call,
            0.45,
            0.309_679_015_824_507_41,
            (
                0.309_687_019_599_218_07,
                0.439_287_571_827_262_14,
                0.349_820_073_929_556_5,
                -0.185_737_945_796_841_3,
            ),
        ),
        (
            Put,
            0.45,
            0.496_763_373_406_680_7,
            (
                0.496_777_223_683_725_51,
                -0.496_163_310_809_085_38,
                0.349_819_506_988_669_2,
                -0.181_965_029_908_098_71,
            ),
        ),
        (
            Call,
            1.45,
            0.503_999_311_858_774_89,
            (
                0.504_197_011_373_265_89,
                0.365_493_845_017_792_97,
                -0.064_174_598_934_903_904,
                0.164_481_732_541_179_51,
            ),
        ),
        (
            Put,
            1.45,
            0.939_075_653_571_894_49,
            (
                0.939_217_576_443_192_93,
                -0.221_258_553_978_648_05,
                0.158_314_219_140_320_71,
                -0.364_712_958_649_816_01,
            ),
        ),
        (
            Call,
            -0.5,
            0.110_243_024_676_929_47,
            (
                0.110_245_553_919_381_12,
                0.303_861_742_768_021_53,
                0.657_622_576_167_749_55,
                -0.085_904_438_485_682_674,
            ),
        ),
        (
            Put,
            -0.5,
            0.297_327_382_259_103_16,
            (
                0.297_335_823_571_651_56,
                -0.631_589_241_986_308_61,
                0.657_615_289_319_586_57,
                -0.082_130_857_351_486_786,
            ),
        ),
    ];
    let curve = sloped_curve();
    for (option_type, beta, analytic, fd) in cases {
        let option = VanillaOption::european(PlainVanillaPayoff::new(option_type, 2.3), maturity());
        let case = format!("{option_type:?} beta {beta} on a sloped curve");
        let value = AnalyticCevEngine::new(2.1, 0.75, beta, Arc::clone(&curve))
            .unwrap()
            .calculate(&option)
            .unwrap()
            .value;
        close(value, analytic, 1e-12, &format!("{case}: analytic npv"));
        check_greeks(
            &engine(beta, &curve).calculate(&option).unwrap(),
            fd,
            1e-11,
            &case,
        );
    }
}

#[test]
fn test_strike_far_out_of_the_money() {
    // the strike is outside the beta = 0.45 grid, which is then uniform
    let option = VanillaOption::european(PlainVanillaPayoff::new(Call, 30.0), maturity());
    let cases: [(Real, Real, Greeks); 2] = [
        (
            0.45,
            -8.032_370_757_139_051_4e-33,
            (
                -1.301_882_168_267_452_9e-31,
                -1.324_802_274_534_992_2e-30,
                -1.321_433_204_126_501_4e-29,
                6.761_169_860_566_400_8e-30,
            ),
        ),
        (
            1.45,
            0.048_370_332_189_483_604,
            (
                0.048_601_651_129_639_482,
                0.045_847_827_962_221_213,
                0.000_798_975_188_279_970_12,
                0.002_161_461_816_295_149_9,
            ),
        ),
    ];
    for (beta, analytic, fd) in cases {
        let case = format!("call struck at 30, beta {beta}");
        let value = AnalyticCevEngine::new(2.1, 0.75, beta, flat_curve())
            .unwrap()
            .calculate(&option)
            .unwrap()
            .value;
        close(value, analytic, 1e-12, &format!("{case}: analytic npv"));
        let results = FdCevVanillaEngine::new(2.1, 0.75, beta, flat_curve())
            .with_x_grid(200)
            .calculate(&option)
            .unwrap();
        check_greeks(&results, fd, 1e-11, &case);
    }
}

#[test]
fn test_cev_mesher() {
    // (beta, scaling 1: first, second, middle, last; scaling 2: first, middle, last)
    let cases: [(Real, [Real; 4], [Real; 3]); 5] = [
        (
            -2.0,
            [
                1.103_350_603_353_992_8,
                1.344_649_309_928_303_9,
                2.214_662_649_571_524_7,
                2.608_978_190_703_826_1,
            ],
            [
                0.551_675_301_676_996_41,
                2.476_972_056_057_692_7,
                5.217_956_381_407_652_2,
            ],
        ),
        (
            -0.5,
            [
                2.220_446_049_250_313_1e-16,
                0.499_655_093_684_932_22,
                2.260_769_787_943_406_3,
                3.753_131_670_936_281_4,
            ],
            [
                2.220_446_049_250_313_1e-16,
                2.704_714_280_855_862_2,
                7.506_263_341_872_562_8,
            ],
        ),
        (
            0.45,
            [
                0.0,
                0.510_835_197_896_8,
                2.690_276_039_524_025_7,
                7.395_862_625_815_551_5,
            ],
            [0.0, 3.838_382_541_904_925_1, 14.791_725_251_631_103],
        ),
        (
            0.9,
            [
                0.073_659_753_545_005_757,
                0.618_264_144_725_219_07,
                4.440_507_986_659_730_1,
                17.961_353_439_881_243,
            ],
            [
                0.036_829_876_772_502_879,
                8.131_027_956_686_956_8,
                35.922_706_879_762_487,
            ],
        ),
        (
            1.45,
            [
                0.189_402_899_205_168_87,
                2.387_224_049_177_914_4,
                30.320_976_155_444_281,
                132.603_249_206_445_53,
            ],
            [
                0.094_701_449_602_584_434,
                60.921_187_810_968_767,
                265.206_498_412_891_05,
            ],
        ),
    ];
    for (beta, unscaled, scaled) in cases {
        let mesher = |scaling| {
            FdmCev1dMesher::new(20, 2.1, 0.75, beta, 1.0, 1e-4, scaling, Some((2.3, 0.1))).unwrap()
        };
        let m = mesher(1.0);
        let x = m.locations();
        assert_eq!(x.len(), 20);
        for (calculated, expected) in [x[0], x[1], x[10], x[19]].into_iter().zip(unscaled) {
            close(
                calculated,
                expected,
                1e-10 * expected.max(1.0),
                &format!("beta {beta}: grid"),
            );
        }
        let m = mesher(2.0);
        let x = m.locations();
        for (calculated, expected) in [x[0], x[10], x[19]].into_iter().zip(scaled) {
            close(
                calculated,
                expected,
                1e-10 * expected.max(1.0),
                &format!("beta {beta}: scaled grid"),
            );
        }
    }
}

#[test]
fn test_lower_quantile_failure_matches_cpp() {
    // C++ throws too: the quantile search steps to a negative forward,
    // whose transformed variable is NaN (Boost reports a NaN non-centrality)
    assert!(FdmCev1dMesher::new(20, 2.1, 0.75, 0.6, 1.0, 1e-4, 1.0, Some((2.3, 0.1))).is_err());
    let option = VanillaOption::european(PlainVanillaPayoff::new(Put, 2.3), maturity());
    assert!(
        FdCevVanillaEngine::new(2.1, 0.75, 0.6, flat_curve())
            .calculate(&option)
            .is_err()
    );
}

#[test]
fn test_expired_and_unsupported_options() {
    let yesterday = today() - Period::new(1, TimeUnit::Days);
    let expired = VanillaOption::european(PlainVanillaPayoff::new(Call, 2.3), yesterday);
    let analytic = AnalyticCevEngine::new(2.1, 0.75, 0.6, flat_curve()).unwrap();
    assert_eq!(analytic.calculate(&expired).unwrap().value, 0.0);
    let fd = FdCevVanillaEngine::new(2.1, 0.75, 0.6, flat_curve());
    let results = fd.calculate(&expired).unwrap();
    assert_eq!(results.value, 0.0);
    assert_eq!(results.delta, Some(0.0));

    // expiring today is not expired: the intrinsic value
    let today_call = VanillaOption::european(PlainVanillaPayoff::new(Call, 2.0), today());
    close(
        analytic.calculate(&today_call).unwrap().value,
        0.1,
        1e-12,
        "analytic at expiry",
    );
    let results = fd.calculate(&today_call).unwrap();
    close(results.value, 0.1, 1e-12, "FD at expiry");
    assert!(results.delta.is_none());

    let american = VanillaOption::new(
        PlainVanillaPayoff::new(Put, 2.3),
        Exercise::american(today(), maturity(), false).unwrap(),
    );
    assert!(analytic.calculate(&american).is_err());
    let digital = VanillaOption::european(CashOrNothingPayoff::new(Call, 2.3, 1.0), maturity());
    assert!(analytic.calculate(&digital).is_err());
    assert!(fd.calculate(&digital).is_err());
    assert!(AnalyticCevEngine::new(2.1, 0.75, 1.0, flat_curve()).is_err());
}

#[test]
fn test_cell_averaging_inner_value() {
    // max(2.2 - x, 0)^1.5 on 0, 0.5, ..., 4: smooth enough for Simpson to
    // converge on the cell holding the kink, at an accuracy set by the
    // payoff at the cell's ends; references from C++.
    let payoff: Arc<dyn Fn(Real) -> Real + Send + Sync> =
        Arc::new(|x: Real| (2.2 - x).max(0.0).powf(1.5));
    let mesher: Arc<dyn FdmMesher> = Arc::new(
        FdmMesherComposite::from_1d(Arc::new(Uniform1dMesher::new(0.0, 4.0, 9).unwrap())).unwrap(),
    );
    let plain = FdmCellAveragingInnerValue::new(Arc::clone(&payoff), Arc::clone(&mesher), 0);
    let mapped = FdmCellAveragingInnerValue::with_mapping(payoff, Arc::clone(&mesher), 0, |x| {
        x.exp() / 10.0
    });
    let expected_plain = [
        3.263_127_334_322_092_1,
        2.222_525_613_164_837_7,
        1.321_677_656_465_530_4,
        0.595_045_648_023_367_57,
        0.108_672_902_952_642_74,
        0.0,
        0.0,
        0.0,
        0.0,
    ];
    let expected_mapped = [
        3.043_189_116_699_782_2,
        2.899_736_558_882_256_8,
        2.671_942_143_768_873_3,
        2.310_584_123_431_425_9,
        1.755_735_377_500_135_6,
        0.965_981_167_939_000_68,
        0.148_511_121_793_451_86,
        0.0,
        0.0,
    ];
    for iter in mesher.layout() {
        let i = iter.index();
        let x = mesher.location(&iter, 0);
        close(
            plain.inner_value(&iter, 0.0).unwrap(),
            (2.2 - x).max(0.0).powf(1.5),
            1e-15,
            "inner",
        );
        close(
            plain.avg_inner_value(&iter, 0.0).unwrap(),
            expected_plain[i],
            1e-14,
            &format!("cell {i}"),
        );
        close(
            mapped.avg_inner_value(&iter, 0.0).unwrap(),
            expected_mapped[i],
            1e-14,
            &format!("mapped cell {i}"),
        );
    }
}

#[test]
fn test_cell_averaging_bump() {
    // zero at both ends of the cell around 2 but positive inside: the
    // accuracy is then absolute, 1e-4 (the exact average is 0.021333...)
    let payoff: Arc<dyn Fn(Real) -> Real + Send + Sync> =
        Arc::new(|x: Real| (0.04 - (x - 2.0) * (x - 2.0)).max(0.0));
    let mesher: Arc<dyn FdmMesher> = Arc::new(
        FdmMesherComposite::from_1d(Arc::new(Uniform1dMesher::new(0.0, 4.0, 9).unwrap())).unwrap(),
    );
    let calculator = FdmCellAveragingInnerValue::new(payoff, Arc::clone(&mesher), 0);
    for iter in mesher.layout() {
        let expected = if iter.index() == 4 {
            0.021_338_602_701_822_921
        } else {
            0.0
        };
        close(
            calculator.avg_inner_value(&iter, 0.0).unwrap(),
            expected,
            1e-15,
            "bump cell",
        );
    }
}

#[test]
fn test_cev_op_in_other_directions() {
    let mesher: Arc<dyn FdmMesher> = Arc::new(
        FdmMesherComposite::from_1d(Arc::new(Uniform1dMesher::new(0.5, 4.0, 8).unwrap())).unwrap(),
    );
    let mut op = FdmCevOp::new(&mesher, sloped_curve(), 0.75, 0.6, 0).unwrap();
    op.set_time(0.2, 0.3).unwrap();
    let r: Array = (0..8).map(|i| (Real::from(i) * 0.7).sin() + 2.0).collect();
    let dt = 0.01;
    assert_eq!(op.size(), 1);
    assert_eq!(op.apply_mixed(&r).unwrap(), Array::new(8));
    assert_eq!(op.apply_direction(1, &r).unwrap(), Array::new(8));
    assert_eq!(op.apply_direction(0, &r).unwrap(), op.apply(&r).unwrap());
    assert_eq!(op.solve_splitting(1, &r, dt).unwrap(), r);
    let solved = op.solve_splitting(0, &r, dt).unwrap();
    assert_ne!(solved, r);
    assert_eq!(op.preconditioner(&r, dt).unwrap(), solved);
    let decomposition = op.to_matrix_decomp().unwrap();
    assert_eq!(decomposition.len(), 1);
    assert_eq!(
        decomposition[0].prod(&r).unwrap(),
        op.to_matrix().unwrap().prod(&r).unwrap()
    );
    assert_eq!(
        op.to_matrix().unwrap().prod(&r).unwrap(),
        op.apply(&r).unwrap()
    );
}
