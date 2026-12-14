//! Port of `test-suite/fdsabr.cpp`: the FD SABR engine against put-call
//! parity and Monte Carlo, the CEV limit, Hagan's approximation and
//! published reference values.
//!
//! Every case is also checked against C++'s own values, printed by a
//! reference program built on QuantLib 1.44.

use std::sync::Arc;

use rustingale_core::OptionType::{Call, Put};
use rustingale_core::{OptionType, Payoff, PlainVanillaPayoff, Real, SimpleQuote, Time};
use rustingale_engines::{AnalyticCevEngine, FdSabrVanillaEngine, vanilla_implied_volatility};
use rustingale_instruments::{PricingEngine, VanillaOption};
use rustingale_math::functions::richardson_extrapolation::RichardsonExtrapolation;
use rustingale_math::interpolations::{VolatilityType, sabr_volatility};
use rustingale_math::randomnumbers::{
    DirectionIntegers, SobolBrownianBridgeRsg, SobolBrownianGeneratorOrdering,
};
use rustingale_math::statistics::GeneralStatistics;
use rustingale_methods::finitedifferences::FdmSchemeDesc;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month, Period, TimeUnit};

fn close(calculated: Real, expected: Real, tolerance: Real, what: &str) {
    assert!(
        (calculated - expected).abs() <= tolerance,
        "{what}: calculated {calculated}, expected {expected}, difference {:e}, tolerance {tolerance:e}",
        (calculated - expected).abs()
    );
}

fn a365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn flat(today: Date, rate: Real) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today, rate, a365()).unwrap())
}

/// The Black-Scholes process the implied volatilities are taken against.
fn bs_process(
    today: Date,
    f0: Real,
    r_ts: &Arc<dyn YieldTermStructure>,
) -> GeneralizedBlackScholesProcess {
    GeneralizedBlackScholesProcess::with_constant_vol(
        SimpleQuote::new(f0).into_arc(),
        Arc::clone(r_ts),
        Arc::clone(r_ts),
        Arc::new(BlackConstantVol::new(
            today,
            Calendar::new(NullCalendar::new()),
            0.2,
            a365(),
        )),
    )
    .unwrap()
}

fn implied_vol(
    option: &VanillaOption,
    value: Real,
    process: &GeneralizedBlackScholesProcess,
    accuracy: Real,
) -> Real {
    vanilla_implied_volatility(option, value, process, accuracy, 100, 1e-7, 4.0).unwrap()
}

/// C++'s test-local `SabrMonteCarloPricer`: an Euler scheme on Sobol
/// Brownian-bridge paths, absorbing the forward at zero.
struct SabrMonteCarloPricer {
    f0: Real,
    maturity: Time,
    payoff: PlainVanillaPayoff,
    alpha: Real,
    beta: Real,
    nu: Real,
    rho: Real,
}

impl SabrMonteCarloPricer {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a positive step count, as C++ truncates it"
    )]
    fn value(&self, dt: Real) -> Real {
        const N_SIMS: usize = 64 * 1024;
        let time_steps = (self.maturity / dt + 1e-8) as usize;
        let sqrt_dt = dt.sqrt();
        let w = self.rho.mul_add(-self.rho, 1.0).sqrt();
        let mut rsg = SobolBrownianBridgeRsg::new(
            2,
            time_steps,
            SobolBrownianGeneratorOrdering::Diagonal,
            12345,
            DirectionIntegers::JoeKuoD7,
        )
        .unwrap();
        let mut stats = GeneralStatistics::new();
        for _ in 0..N_SIMS {
            let mut f = self.f0;
            let mut a = self.alpha.ln();
            let n = &rsg.next_sequence().value;
            for j in 0..time_steps {
                if f <= 0.0 {
                    break;
                }
                let r1 = n[j];
                let r2 = self.rho * r1 + n[j + time_steps] * w;
                f += a.exp() * f.powf(self.beta) * r1 * sqrt_dt;
                a += -0.5 * self.nu * self.nu * dt + self.nu * r2 * sqrt_dt;
            }
            stats.add(self.payoff.value(f.max(0.0)));
        }
        stats.mean().unwrap()
    }
}

/// `(beta, C++ put, C++ call, C++ put implied vol, C++ MC at dt 1/4 and
/// 1/8, C++ extrapolated MC, C++ MC implied vol)`
const OP_CASES: [[Real; 8]; 2] = [
    [
        0.25,
        0.596_706_993_952_496_7,
        0.096_674_435_066_342_52,
        0.405_165_524_086_638_25,
        0.579_975_436_503_993_2,
        0.587_114_774_917_219_5,
        0.597_605_826_561_299_1,
        0.406_904_849_307_855_86,
    ],
    [
        0.6,
        0.611_630_347_556_289_6,
        0.111_598_983_940_754_71,
        0.433_680_746_093_033_1,
        0.596_023_033_537_811,
        0.605_167_975_362_592,
        0.612_847_304_868_704_9,
        0.435_975_516_769_633_64,
    ],
];

#[test]
fn test_fdm_sabr_op() {
    let today = Date::new(22, Month::February, 2018).unwrap();
    let maturity_date = today + Period::new(2, TimeUnit::Years);
    let maturity_time = a365().year_fraction(today, maturity_date);
    let strike = 1.5;
    let put_payoff = PlainVanillaPayoff::new(Put, strike);
    let put = VanillaOption::european(put_payoff, maturity_date);
    let call = VanillaOption::european(PlainVanillaPayoff::new(Call, strike), maturity_date);
    let r_ts = flat(today, 0.0);
    let (f0, alpha, nu, rho) = (1.0, 0.35, 1.0, 0.25);
    let process = bs_process(today, f0, &r_ts);

    for [
        beta,
        cpp_put,
        cpp_call,
        cpp_put_vol,
        cpp_mc_4,
        cpp_mc_8,
        cpp_mc,
        cpp_mc_vol,
    ] in OP_CASES
    {
        let engine = FdSabrVanillaEngine::new(f0, alpha, beta, nu, rho, Arc::clone(&r_ts))
            .unwrap()
            .with_t_grid(100)
            .with_f_grid(400)
            .with_x_grid(100);
        let pde_put = engine.calculate(&put).unwrap().value;
        let pde_call = engine.calculate(&call).unwrap().value;
        close(
            pde_put,
            cpp_put,
            1e-11,
            &format!("beta {beta}: put against C++"),
        );
        close(
            pde_call,
            cpp_call,
            1e-11,
            &format!("beta {beta}: call against C++"),
        );
        // put-call parity
        close(
            pde_call - pde_put,
            f0 - strike,
            1e-4,
            &format!("beta {beta}: put-call parity"),
        );

        let put_pde_vol = implied_vol(&put, pde_put, &process, 1e-6);
        close(
            put_pde_vol,
            cpp_put_vol,
            1e-9,
            &format!("beta {beta}: PDE vol against C++"),
        );

        let mc = SabrMonteCarloPricer {
            f0,
            maturity: maturity_time,
            payoff: put_payoff,
            alpha,
            beta,
            nu,
            rho,
        };
        close(
            mc.value(0.25),
            cpp_mc_4,
            1e-12,
            &format!("beta {beta}: MC dt 1/4 against C++"),
        );
        close(
            mc.value(0.125),
            cpp_mc_8,
            1e-12,
            &format!("beta {beta}: MC dt 1/8 against C++"),
        );
        let mc_npv = RichardsonExtrapolation::new(|dt| mc.value(dt), 0.25, None)
            .extrapolate_unknown_order(4.0, 2.0)
            .unwrap();
        close(
            mc_npv,
            cpp_mc,
            1e-11,
            &format!("beta {beta}: extrapolated MC against C++"),
        );
        let put_mc_vol = implied_vol(&put, mc_npv, &process, 1e-6);
        close(
            put_mc_vol,
            cpp_mc_vol,
            1e-9,
            &format!("beta {beta}: MC vol against C++"),
        );
        close(
            put_pde_vol,
            put_mc_vol,
            5e-3,
            &format!("beta {beta}: PDE against MC vol"),
        );
    }
}

/// `(type, strike, beta, C++ FD, C++ analytic)`
const CEV_CASES: [(OptionType, Real, Real, Real, Real); 8] = [
    (
        Put,
        0.9,
        0.1,
        0.036_465_627_899_613_77,
        0.036_475_308_016_040_07,
    ),
    (
        Put,
        0.9,
        0.9,
        0.039_264_798_220_614_04,
        0.039_272_581_846_582_805,
    ),
    (
        Put,
        1.5,
        0.1,
        0.324_303_565_501_436_24,
        0.324_269_063_559_714,
    ),
    (
        Put,
        1.5,
        0.9,
        0.351_540_362_035_796_7,
        0.351_501_061_483_601_94,
    ),
    (
        Call,
        0.9,
        0.1,
        0.321_858_217_334_885_23,
        0.321_844_135_366_254_2,
    ),
    (
        Call,
        0.9,
        0.9,
        0.324_654_481_676_209_3,
        0.324_641_409_196_796_85,
    ),
    (
        Call,
        1.5,
        0.1,
        0.038_910_524_160_048_483,
        0.038_900_236_209_499_797,
    ),
    (
        Call,
        1.5,
        0.9,
        0.066_147_793_538_514_37,
        0.066_132_234_133_387_58,
    ),
];

#[test]
fn test_fdm_sabr_cev_pricing() {
    let today = Date::new(3, Month::January, 2019).unwrap();
    let maturity_date = today + Period::new(12, TimeUnit::Months);
    let (f0, alpha, nu, rho) = (1.2, 0.35, 1e-3, 0.25);
    let r_ts = flat(today, 0.05);

    for (option_type, strike, beta, cpp_fd, cpp_analytic) in CEV_CASES {
        let case = format!("{option_type:?} {strike}, beta {beta}");
        let option =
            VanillaOption::european(PlainVanillaPayoff::new(option_type, strike), maturity_date);
        let calculated = FdSabrVanillaEngine::new(f0, alpha, beta, nu, rho, Arc::clone(&r_ts))
            .unwrap()
            .with_t_grid(100)
            .with_f_grid(400)
            .with_x_grid(3)
            .calculate(&option)
            .unwrap()
            .value;
        let expected = AnalyticCevEngine::new(f0, alpha, beta, Arc::clone(&r_ts))
            .unwrap()
            .calculate(&option)
            .unwrap()
            .value;
        close(
            calculated,
            cpp_fd,
            1e-11,
            &format!("{case}: FD against C++"),
        );
        close(
            expected,
            cpp_analytic,
            1e-12,
            &format!("{case}: analytic against C++"),
        );
        close(
            calculated,
            expected,
            5e-5,
            &format!("{case}: FD against analytic"),
        );
    }
}

/// `(type, strike, C++ FD, C++ FD implied vol, C++ Hagan vol)`
const APPROXIMATION_CASES: [(OptionType, Real, Real, Real, Real); 6] = [
    (
        Put,
        90.0,
        0.755_690_105_865_820_4,
        0.146_008_898_266_584_06,
        0.144_856_907_887_364_88,
    ),
    (
        Put,
        100.0,
        4.863_549_442_144_982,
        0.177_602_903_775_202_08,
        0.177_143_646_969_575_88,
    ),
    (
        Put,
        110.0,
        12.039_290_863_905_176,
        0.206_353_769_438_642_73,
        0.205_952_557_499_285_26,
    ),
    (
        Call,
        90.0,
        10.523_199_021_785_949,
        0.146_817_329_564_555_09,
        0.144_856_907_887_364_88,
    ),
    (
        Call,
        100.0,
        4.863_072_124_765_088,
        0.177_585_446_911_596_45,
        0.177_143_646_969_575_88,
    ),
    (
        Call,
        110.0,
        2.270_246_226_015_799_2,
        0.205_750_120_561_602_8,
        0.205_952_557_499_285_26,
    ),
];

#[test]
fn test_fdm_sabr_vs_vol_approximation() {
    let today = Date::new(8, Month::January, 2019).unwrap();
    let maturity_date = today + Period::new(6, TimeUnit::Months);
    let maturity_time = a365().year_fraction(today, maturity_date);
    let r_ts = flat(today, 0.05);
    let f0 = 100.0;
    let process = bs_process(today, f0, &r_ts);
    let (alpha, beta, nu, rho) = (0.35, 0.85, 0.75, 0.85);
    let engine = FdSabrVanillaEngine::new(f0, alpha, beta, nu, rho, Arc::clone(&r_ts))
        .unwrap()
        .with_t_grid(25)
        .with_f_grid(100)
        .with_x_grid(50);

    for (option_type, strike, cpp_npv, cpp_vol, cpp_hagan) in APPROXIMATION_CASES {
        let case = format!("{option_type:?} {strike}");
        let option =
            VanillaOption::european(PlainVanillaPayoff::new(option_type, strike), maturity_date);
        let npv = engine.calculate(&option).unwrap().value;
        close(npv, cpp_npv, 1e-11, &format!("{case}: FD against C++"));
        // C++'s default accuracy 1e-4
        let fdm_vol = implied_vol(&option, npv, &process, 1e-4);
        close(
            fdm_vol,
            cpp_vol,
            1e-9,
            &format!("{case}: FD vol against C++"),
        );
        let hagan_vol = sabr_volatility(
            strike,
            f0,
            maturity_time,
            alpha,
            beta,
            nu,
            rho,
            VolatilityType::ShiftedLognormal,
        )
        .unwrap();
        close(
            hagan_vol,
            cpp_hagan,
            1e-15,
            &format!("{case}: Hagan against C++"),
        );
        close(
            fdm_vol,
            hagan_vol,
            2.5e-3,
            &format!("{case}: FD against Hagan"),
        );
    }
}

/// Chen, Oosterlee and Weide's Monte Carlo values at `dt` 1/16 and 1/32,
/// by maturity and strike.
const OOSTERLEE_REFERENCE: [[(Real, Real); 3]; 3] = [
    [(0.0610, 0.0604), (0.0468, 0.0463), (0.0347, 0.0343)],
    [(0.0632, 0.0625), (0.0512, 0.0506), (0.0406, 0.0400)],
    [(0.0635, 0.0630), (0.0523, 0.0520), (0.0422, 0.0421)],
];

/// C++'s FD values, by maturity and strike.
const OOSTERLEE_CPP: [[Real; 3]; 3] = [
    [
        0.059_898_382_786_370_746,
        0.045_959_691_144_126_07,
        0.034_118_608_822_793_293,
    ],
    [
        0.061_773_778_788_087_03,
        0.050_065_715_433_972_15,
        0.039_646_548_715_311_314,
    ],
    [
        0.062_478_843_324_891_85,
        0.051_634_950_315_330_05,
        0.041_841_576_965_713_4,
    ],
];

#[test]
fn test_oosterlee_test_case_iv() {
    let today = Date::new(8, Month::January, 2019).unwrap();
    let r_ts = flat(today, 0.0);
    let (f0, alpha, nu, beta, rho) = (0.07, 0.4, 0.8, 0.4, -0.6);
    let strikes = [0.4 * f0, f0, 1.6 * f0];

    for (i, years) in [2, 5, 10].into_iter().enumerate() {
        let maturity_date = today + Period::new(years, TimeUnit::Years);
        let maturity_time = a365().year_fraction(today, maturity_date);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a positive step count, as C++ truncates it"
        )]
        let time_steps = (5.0 * maturity_time) as usize;
        let engine = FdSabrVanillaEngine::new(f0, alpha, beta, nu, rho, Arc::clone(&r_ts))
            .unwrap()
            .with_t_grid(time_steps)
            .with_f_grid(200)
            .with_x_grid(21);
        for (j, strike) in strikes.into_iter().enumerate() {
            let case = format!("{years}Y, strike {strike}");
            let option =
                VanillaOption::european(PlainVanillaPayoff::new(Call, strike), maturity_date);
            let calculated = engine.calculate(&option).unwrap().value;
            close(
                calculated,
                OOSTERLEE_CPP[i][j],
                1e-11,
                &format!("{case}: against C++"),
            );
            let (coarse, fine) = OOSTERLEE_REFERENCE[i][j];
            let reference = RichardsonExtrapolation::new(
                |dt| if dt > 1.0 / 24.0 { coarse } else { fine },
                1.0 / 16.0,
                Some(1.0),
            )
            .extrapolate(2.0)
            .unwrap();
            close(
                calculated,
                reference,
                0.00035,
                &format!("{case}: against reference"),
            );
        }
    }
}

/// BENCHOP-SLV reference values, and C++'s FD values, by problem and strike.
const BENCHOP_REFERENCE: [[Real; 3]; 2] = [
    [
        0.221_383_196_830_866,
        0.193_836_689_413_803,
        0.166_240_814_653_231,
    ],
    [
        0.052_450_313_614_407,
        0.046_585_753_491_306,
        0.039_291_470_612_989,
    ],
];
const BENCHOP_CPP: [[Real; 3]; 2] = [
    [
        0.221_359_455_580_639_6,
        0.193_812_756_431_240_7,
        0.166_213_485_869_357_3,
    ],
    [
        0.052_520_486_994_602_884,
        0.046_651_380_521_344_973,
        0.039_345_754_333_475_605,
    ],
];

#[test]
fn test_bench_op_sabr_case() {
    let today = Date::new(8, Month::January, 2019).unwrap();
    let r_ts = flat(today, 0.0);
    // (years, f0, alpha, nu, beta, rho)
    let problems = [
        (2, 0.5, 0.5, 0.4, 0.5, 0.0),
        (10, 0.07, 0.4, 0.8, 0.5, -0.6),
    ];
    let factor: Real = 2.0;

    for (i, (years, f0, alpha, nu, beta, rho)) in problems.into_iter().enumerate() {
        let maturity = today + Period::new(years * 365, TimeUnit::Days);
        let t = a365().year_fraction(today, maturity);
        let strikes = [
            f0 * (-0.1 * t.sqrt()).exp(),
            f0,
            f0 * (0.1 * t.sqrt()).exp(),
        ];
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "positive grid sizes, as C++ truncates them"
        )]
        let engine = FdSabrVanillaEngine::new(f0, alpha, beta, nu, rho, Arc::clone(&r_ts))
            .unwrap()
            .with_t_grid((10.0 * factor) as usize)
            .with_f_grid((400.0 * factor) as usize)
            .with_x_grid((25.0 * factor.sqrt()) as usize);
        for (j, strike) in strikes.into_iter().enumerate() {
            let case = format!("problem {i}, strike {strike}");
            let option = VanillaOption::european(PlainVanillaPayoff::new(Call, strike), maturity);
            let calculated = engine.calculate(&option).unwrap().value;
            close(
                calculated,
                BENCHOP_CPP[i][j],
                1e-11,
                &format!("{case}: against C++"),
            );
            close(
                calculated,
                BENCHOP_REFERENCE[i][j],
                2e-4,
                &format!("{case}: against reference"),
            );
        }
    }
}

/// Rust-only: expiry and parameter checks.
#[test]
fn test_expiry_and_parameters() {
    let today = Date::new(8, Month::January, 2019).unwrap();
    let r_ts = flat(today, 0.05);
    let engine = FdSabrVanillaEngine::new(1.0, 0.35, 0.5, 0.4, 0.2, Arc::clone(&r_ts)).unwrap();

    let expired = VanillaOption::european(PlainVanillaPayoff::new(Put, 1.5), today - 1);
    assert_eq!(engine.calculate(&expired).unwrap().value, 0.0);
    // expiring today: the exercise value
    let today_put = VanillaOption::european(PlainVanillaPayoff::new(Put, 1.5), today);
    close(
        engine.calculate(&today_put).unwrap().value,
        0.5,
        1e-15,
        "expiring today",
    );

    // beta must be below 1; the other parameters as for SABR
    assert!(FdSabrVanillaEngine::new(1.0, 0.35, 1.0, 0.4, 0.2, Arc::clone(&r_ts)).is_err());
    assert!(FdSabrVanillaEngine::new(1.0, 0.35, 0.999, 0.4, 0.2, Arc::clone(&r_ts)).is_ok());
    assert!(FdSabrVanillaEngine::new(1.0, 0.0, 0.5, 0.4, 0.2, Arc::clone(&r_ts)).is_err());
    assert!(FdSabrVanillaEngine::new(1.0, 0.35, 0.5, -0.1, 0.2, Arc::clone(&r_ts)).is_err());
    assert!(FdSabrVanillaEngine::new(1.0, 0.35, 0.5, 0.4, 1.0, Arc::clone(&r_ts)).is_err());
}

/// Rust-only: every builder option, and American exercise, against C++.
/// C++'s CEV inverse CDF fails at the default `eps` 1e-4 for these
/// parameters (as does this port's), so `eps` is 1e-3.
#[test]
fn test_engine_options_and_american_exercise() {
    let today = Date::new(8, Month::January, 2019).unwrap();
    let r_ts = flat(today, 0.05);
    let maturity = today + Period::new(1, TimeUnit::Years);
    let engine = || {
        FdSabrVanillaEngine::new(1.0, 0.35, 0.6, 0.4, 0.2, Arc::clone(&r_ts))
            .unwrap()
            .with_t_grid(20)
            .with_f_grid(100)
            .with_x_grid(20)
            .with_eps(1e-3)
    };
    let tuned = engine()
        .with_damping_steps(2)
        .with_scaling_factor(2.0)
        .with_scheme(FdmSchemeDesc::douglas());
    // (type, C++ tuned European, C++ American, C++ European with 1x scaling,
    // no damping and Douglas)
    let cases = [
        (
            Put,
            0.192_808_671_545_714_85,
            0.195_172_591_045_622_3,
            0.192_902_853_960_972_62,
        ),
        (
            Call,
            0.097_571_759_621_296_69,
            0.098_374_722_188_123_29,
            0.097_647_331_238_754_48,
        ),
    ];
    for (option_type, cpp_tuned, cpp_american, cpp_douglas) in cases {
        let payoff = PlainVanillaPayoff::new(option_type, 1.1);
        let european = VanillaOption::european(payoff, maturity);
        let american =
            VanillaOption::new(payoff, Exercise::american(today, maturity, false).unwrap());
        let case = format!("{option_type:?}");
        close(
            tuned.calculate(&european).unwrap().value,
            cpp_tuned,
            1e-11,
            &format!("{case}: tuned against C++"),
        );
        close(
            engine().calculate(&american).unwrap().value,
            cpp_american,
            1e-11,
            &format!("{case}: American against C++"),
        );
        close(
            engine()
                .with_scheme(FdmSchemeDesc::douglas())
                .calculate(&european)
                .unwrap()
                .value,
            cpp_douglas,
            1e-11,
            &format!("{case}: Douglas against C++"),
        );
    }
    // C++ fails for beta 0.5 here too, in its CEV mesher
    let beta_half = FdSabrVanillaEngine::new(1.0, 0.35, 0.5, 0.4, 0.2, Arc::clone(&r_ts))
        .unwrap()
        .with_t_grid(20)
        .with_f_grid(100)
        .with_x_grid(20);
    assert!(
        beta_half
            .calculate(&VanillaOption::european(
                PlainVanillaPayoff::new(Put, 1.1),
                maturity
            ))
            .is_err()
    );
}
