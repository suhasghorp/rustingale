//! Port of QuantLib `test-suite/zabr.cpp`, with reference prices and
//! volatilities of all four evaluations generated with QuantLib 1.44.

use rustingale_core::{OptionType, Real};
use rustingale_math::interpolations::ZabrEvaluation;
use rustingale_termstructures::volatility::smiles::SabrSmileSection;
use rustingale_termstructures::volatility::{
    SmileSection, VolatilityType, ZabrFullFd, ZabrLocalVolatility, ZabrModel,
    ZabrShortMaturityLognormal, ZabrShortMaturityNormal, ZabrSmileEvaluation, ZabrSmileSection,
};

const TAU: Real = 5.0;
const FORWARD: Real = 0.03;
const ALPHA: Real = 0.08;
const BETA: Real = 0.70;
const NU: Real = 0.20;
const RHO: Real = -0.30;

fn section<E: ZabrSmileEvaluation>(gamma: Real, refinement: usize) -> ZabrSmileSection<E> {
    ZabrSmileSection::from_time(
        TAU,
        FORWARD,
        &[ALPHA, BETA, NU, RHO, gamma],
        &[],
        refinement,
    )
    .unwrap()
}

fn call(section: &dyn SmileSection, strike: Real) -> Real {
    section.option_price(strike, OptionType::Call, 1.0).unwrap()
}

#[test]
fn test_consistency() {
    let sabr = SabrSmileSection::from_time(
        TAU,
        FORWARD,
        &[ALPHA, BETA, NU, RHO],
        0.0,
        VolatilityType::ShiftedLognormal,
    )
    .unwrap();
    let evaluations: [(&str, Box<dyn SmileSection>); 4] = [
        (
            "lognormal expansion",
            Box::new(section::<ZabrShortMaturityLognormal>(1.0, 5)),
        ),
        (
            "normal expansion",
            Box::new(section::<ZabrShortMaturityNormal>(1.0, 5)),
        ),
        (
            "local volatility",
            Box::new(section::<ZabrLocalVolatility>(1.0, 5)),
        ),
        // Fewer intermediate strikes than recommended, as in C++, for speed.
        ("full PDE", Box::new(section::<ZabrFullFd>(1.0, 2))),
    ];
    for i in 1..=7000 {
        let strike = Real::from(i) * 0.0001;
        let expected = call(&sabr, strike);
        for (name, zabr) in &evaluations {
            let price = call(zabr.as_ref(), strike);
            assert!(
                (price - expected).abs() <= 1e-4,
                "{name} at {strike}: {price} against Hagan's {expected}"
            );
        }
    }
}

const STRIKES: [Real; 5] = [0.003, 0.015, 0.03, 0.045, 0.09];

fn check_reference<E: ZabrSmileEvaluation>(
    gamma: Real,
    refinement: usize,
    reference: [(Real, Real); 5],
    tolerance: Real,
) {
    let zabr = section::<E>(gamma, refinement);
    for (strike, (price, volatility)) in STRIKES.into_iter().zip(reference) {
        let calculated = call(&zabr, strike);
        assert!(
            (calculated - price).abs() <= tolerance,
            "price for gamma {gamma} at {strike}: {calculated} against {price}"
        );
        let calculated = zabr.volatility(strike).unwrap();
        // The implied volatility is solved to 1e-6 in standard deviation.
        assert!(
            (calculated - volatility).abs() <= 1e-6,
            "volatility for gamma {gamma} at {strike}: {calculated} against {volatility}"
        );
    }
}

#[test]
fn test_evaluations_match_quantlib_for_sabr_and_for_square_root_volatility() {
    check_reference::<ZabrShortMaturityLognormal>(
        1.0,
        5,
        [
            (0.027_025_178_431_401, 0.435_093_417_662_39),
            (0.015_899_656_536_093, 0.282_990_846_826_23),
            (0.006_063_778_208_134_6, 0.229_062_296_544_24),
            (0.001_780_888_840_222_7, 0.208_155_505_248_43),
            (5.124_409_213_331_3e-5, 0.199_589_857_150_81),
        ],
        1e-12,
    );
    check_reference::<ZabrShortMaturityNormal>(
        0.5,
        5,
        [
            (0.027_025_672_955_929, 0.436_168_472_704_7),
            (0.015_932_974_214_51, 0.286_342_029_500_11),
            (0.006_130_133_510_488_7, 0.231_625_371_297_88),
            (0.001_822_440_281_580_3, 0.210_053_029_886_29),
            (5.064_862_847_698_7e-5, 0.199_316_203_596_07),
        ],
        1e-11,
    );
    check_reference::<ZabrLocalVolatility>(
        1.0,
        5,
        [
            (0.027_026_196_578_276, 0.437_292_043_777),
            (0.015_930_371_585_082, 0.286_081_492_058_72),
            (0.006_151_712_223_027_6, 0.232_459_290_971_71),
            (0.001_856_813_286_833_3, 0.211_613_830_724_22),
            (5.824_188_268_964_3e-5, 0.202_649_493_205_09),
        ],
        1e-11,
    );
    check_reference::<ZabrFullFd>(
        0.5,
        2,
        [
            (0.027_014_852_834_68, 0.408_270_554_593_03),
            (0.015_858_791_854_449, 0.278_819_947_254_55),
            (0.006_038_180_723_425_4, 0.228_074_058_358_57),
            (0.001_754_484_528_300_8, 0.206_943_360_465_34),
            (4.239_828_262_374_5e-5, 0.195_266_020_235_92),
        ],
        // The damping steps use an iterative solver with tolerance 1e-8.
        1e-8,
    );
}

/// What a calibration compares with quotes is the section's volatility,
/// which C++ always gives as a Black volatility.
#[test]
fn test_evaluated_volatility_is_the_sections_black_volatility() {
    fn check<E: ZabrSmileEvaluation>(tolerance: Real) {
        let model = ZabrModel::new(TAU, FORWARD, ALPHA, BETA, NU, RHO, 0.5).unwrap();
        let zabr = section::<E>(0.5, 2);
        for strike in [0.015, 0.03, 0.045] {
            let calculated = <E as ZabrEvaluation>::evaluate_volatility(&model, strike).unwrap();
            let expected = zabr.volatility(strike).unwrap();
            assert!(
                (calculated - expected).abs() <= tolerance,
                "{calculated} against {expected} at {strike}"
            );
        }
    }
    check::<ZabrShortMaturityLognormal>(1e-14);
    check::<ZabrShortMaturityNormal>(1e-6);
    // These are grid strikes, so the section's spline goes through the prices.
    check::<ZabrLocalVolatility>(1e-5);
    check::<ZabrFullFd>(1e-6);
}

#[test]
fn test_local_volatility_grid_reaches_the_forward() {
    // C++ throws here: its grid would end at 0.15, below the forward.
    let zabr = ZabrSmileSection::<ZabrLocalVolatility>::from_time(
        1.0,
        0.2,
        &[0.08, 0.7, 0.2, -0.3, 1.0],
        &[0.25, 0.5],
        5,
    )
    .unwrap();
    let price = call(&zabr, 0.1);
    assert!((0.1..0.1001).contains(&price), "{price}");
}
