//! Port of `reference/QuantLib/test-suite/functions.cpp`, plus coverage of
//! additional special functions in `rustingale_math::functions`.

use num_complex::Complex64;
use rustingale_core::{Natural, QL_EPSILON, Real, Size};
use rustingale_math::Array;
use rustingale_math::functions::{
    AbcdMathFunction, BSpline, BernsteinPolynomial, CumulativeGammaDistribution, Factorial,
    GammaFunction, GaussianKernel, KernelFunction, LogGrid, PascalTriangle, PolynomialFunction,
    PrimeNumbers, Quadratic, RichardsonExtrapolation, TransformedGrid, beta, expm1,
    incomplete_beta_default, incomplete_gamma_function_default, log1p, modified_bessel_function_i,
    modified_bessel_function_i_exponentially_weighted, modified_bessel_function_k,
    modified_bessel_function_k_exponentially_weighted,
};

#[test]
fn test_factorial() {
    let mut expected = 1.0;
    let calculated = Factorial::get(0);
    assert_eq!(calculated, expected, "Factorial(0) = {calculated}");

    for i in 1..171_u32 {
        expected *= Real::from(i);
        let calculated = Factorial::get(i);
        let rel_err = (calculated - expected).abs() / expected;
        assert!(
            rel_err <= 1.0e-9,
            "Factorial({i}): calculated={calculated:.16e}, expected={expected:.16e}, rel_err={rel_err:.16e}"
        );
    }
}

#[test]
fn test_gamma_function() {
    let gamma = GammaFunction;
    let mut expected = 0.0;
    let calculated = gamma.log_value(1.0).unwrap();
    assert!(
        calculated.abs() <= 1.0e-15,
        "GammaFunction(1): calculated={calculated:.16e}, expected={expected:.16e}"
    );

    for i in 2..9000_usize {
        expected += (i as Real).ln();
        let calculated = gamma.log_value((i + 1) as Real).unwrap();
        let rel_err = (calculated - expected).abs() / expected;
        assert!(
            rel_err <= 1.0e-9,
            "GammaFunction({i}): calculated={calculated:.16e}, expected={expected:.16e}, rel_err={rel_err:.16e}"
        );
    }
}

#[test]
fn test_gamma_values() {
    // Reference results calculated with R (from QuantLib test-suite/functions.cpp).
    let tasks: [[Real; 3]; 10] = [
        [0.0001, 9_999.422_883_231_624, 1e3],
        [1.2, 0.918_168_742_399_760_7, 1e3],
        [7.3, 1_271.423_633_663_909, 1e3],
        [-1.1, 9.714_806_382_902_895, 1e3],
        [-4.001, -41.604_022_830_442_53, 1e3],
        [-4.999, -8.347_576_090_315_059, 1e3],
        [-19.000_001, 8.220_610_833_201_313e-12, 1e8],
        [-19.5, 5.811_045_977_502_255e-18, 1e3],
        [-21.000_001, 1.957_288_098_276_488e-14, 1e8],
        [-21.5, 1.318_444_918_321_553e-20, 1e6],
    ];

    let gamma = GammaFunction;
    for task in tasks {
        let x = task[0];
        let expected = task[1];
        let calculated = gamma.value(x);
        let tol = task[2] * QL_EPSILON * expected.abs();
        assert!(
            (calculated - expected).abs() <= tol,
            "GammaFunction({x}): calculated={calculated:.16e}, expected={expected:.16e}, rel_err={:.16e}",
            (calculated - expected).abs() / expected.abs()
        );
    }
}

#[test]
fn test_cumulative_gamma_distribution() {
    let check_close_pct = |calc: Real, exp: Real, pct: Real| {
        // Boost BOOST_CHECK_CLOSE uses percentage tolerance: |calc - exp| / |exp| <= pct / 100
        let tol = (pct / 100.0) * exp.abs();
        assert!(
            (calc - exp).abs() <= tol,
            "calculated={calc:.16e}, expected={exp:.16e}, tol={tol:.16e}"
        );
    };

    let exponential = CumulativeGammaDistribution::new(1.0).unwrap();
    assert_eq!(exponential.value(-1.0).unwrap(), 0.0);
    assert_eq!(exponential.value(0.0).unwrap(), 0.0);
    check_close_pct(
        exponential.value(0.5).unwrap(),
        1.0 - (-0.5_f64).exp(),
        1.0e-5,
    );
    check_close_pct(
        exponential.value(2.0).unwrap(),
        1.0 - (-2.0_f64).exp(),
        1.0e-5,
    );

    let shape_two = CumulativeGammaDistribution::new(2.0).unwrap();
    check_close_pct(
        shape_two.value(1.0).unwrap(),
        1.0 - 2.0 * (-1.0_f64).exp(),
        1.0e-5,
    );
    check_close_pct(
        shape_two.value(4.0).unwrap(),
        1.0 - 5.0 * (-4.0_f64).exp(),
        1.0e-5,
    );

    let err0 = CumulativeGammaDistribution::new(0.0).unwrap_err();
    assert!(
        err0.to_string()
            .contains("invalid parameter for gamma distribution"),
        "unexpected error: {err0}"
    );
    let err_neg = CumulativeGammaDistribution::new(-1.0).unwrap_err();
    assert!(
        err_neg
            .to_string()
            .contains("invalid parameter for gamma distribution"),
        "unexpected error: {err_neg}"
    );
    let err_gamma = GammaFunction.log_value(0.0).unwrap_err();
    assert!(
        err_gamma.to_string().contains("positive argument required"),
        "unexpected error: {err_gamma}"
    );
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "QuantLib test port preserves upstream test suite"
)]
fn test_modified_bessel_functions() {
    let r: [[Real; 4]; 7] = [
        [-1.3, 2.0, 1.207_988_843_653_950_5, 0.160_824_363_611_043],
        [1.3, 2.0, 1.290_819_215_135_878_8, 0.160_824_363_611_043],
        [0.001, 2.0, 2.279_470_596_577_379_4, 0.113_893_896_360_336_2],
        [1.2, 0.5, 0.176_891_878_349_957_2, 2.108_657_923_233_819_2],
        [2.3, 0.1, 0.000_379_549_589_884_252, 572.096_866_928_290_2],
        [-2.3, 1.1, 1.072_220_179_027_469_7, 1.881_525_536_841_073_7],
        [-10.0001, 1.1, 13_857.771_561_428_255, 69_288_858.947_442_34],
    ];

    for row in r {
        let nu = row[0];
        let x = row[1];
        let expected_i = row[2];
        let expected_k = row[3];
        let tol_i = 5e4 * QL_EPSILON * expected_i.abs();
        let tol_k = 5e4 * QL_EPSILON * expected_k.abs().max(expected_i.abs());

        let calculated_i = modified_bessel_function_i(nu, x).unwrap();
        let calculated_k = modified_bessel_function_k(nu, x).unwrap();

        assert!(
            (expected_i - calculated_i).abs() <= tol_i,
            "I({nu}, {x}): calc={calculated_i:.16e}, exp={expected_i:.16e}, diff={:.16e}, tol={tol_i:.16e}",
            (expected_i - calculated_i).abs()
        );
        assert!(
            (expected_k - calculated_k).abs() <= tol_k,
            "K({nu}, {x}): calc={calculated_k:.16e}, exp={expected_k:.16e}, diff={:.16e}, tol={tol_k:.16e}",
            (expected_k - calculated_k).abs()
        );
    }

    let c: [[Real; 7]; 17] = [
        [
            -1.3,
            2.0,
            0.0,
            1.207_988_843_653_950_5,
            0.0,
            0.160_824_363_611_043,
            0.0,
        ],
        [
            1.2,
            1.5,
            0.3,
            0.789_155_087_126_357_5,
            0.272_140_873_163_212_3,
            0.275_126_507_673_411,
            -0.131_631_440_566_372_7,
        ],
        [
            1.2,
            -1.5,
            0.0,
            -0.665_059_752_435_578_1,
            -0.483_194_193_809_164_3,
            -0.251_112_360_556_051,
            -2.400_130_904_230_102,
        ],
        [
            -11.2,
            1.5,
            0.3,
            12_780_719.202_526_59,
            16_401_053.267_706_33,
            -34_155_172.656_724_53,
            -43_830_147.367_599_21,
        ],
        [
            1.2,
            -1.5,
            2.0,
            -0.386_980_377_852_057_4,
            0.975_670_179_685_372_8,
            -3.111_629_716_783_005,
            0.630_785_987_187_906_2,
        ],
        [
            1.2,
            0.0,
            9.9999,
            -0.035_078_380_782_526_47,
            0.107_960_155_045_146_6,
            -0.059_799_399_954_514_53,
            0.392_981_447_387_820_3,
        ],
        [
            1.2,
            0.0,
            10.1,
            -0.027_820_468_915_192_93,
            0.085_622_599_176_785_58,
            -0.020_356_850_346_911_33,
            0.394_983_438_968_667_6,
        ],
        [
            1.2,
            0.0,
            12.1,
            0.070_921_106_207_412_07,
            -0.218_272_721_012_810_4,
            0.336_850_586_296_695_8,
            -0.129_903_806_431_336_6,
        ],
        [
            1.2,
            0.0,
            14.1,
            -0.030_143_786_767_687_97,
            0.092_773_036_283_033_72,
            -0.237_531_022_649_052,
            -0.235_192_303_458_164_4,
        ],
        [
            1.2,
            0.0,
            16.1,
            -0.038_232_102_847_926_57,
            0.117_666_313_526_656_2,
            -0.109_123_940_244_822_8,
            0.293_053_565_196_613_9,
        ],
        [
            1.2,
            0.0,
            18.1,
            0.056_267_423_947_337_54,
            -0.173_173_324_361_983,
            0.294_163_658_815_464_2,
            -0.020_233_555_779_543_48,
        ],
        [
            1.2,
            0.0,
            180.1,
            -0.001_230_682_086_826_484,
            0.003_787_649_998_122_361,
            0.022_845_096_287_234_54,
            0.090_554_195_809_807_78,
        ],
        [
            1.2,
            0.0,
            21.0,
            -0.047_464_159_650_140_21,
            0.146_079_662_761_096_9,
            -0.269_382_517_133_685_9,
            -0.048_308_044_481_267_82,
        ],
        [
            1.2,
            10.0,
            0.0,
            2_609.784_936_867_044,
            0.0,
            1.904_394_919_838_336e-5,
            0.0,
        ],
        [
            1.2,
            14.0,
            0.0,
            122_690.487_345_428_6,
            0.0,
            2.902_060_692_576_643e-7,
            0.0,
        ],
        [
            1.2,
            20.0,
            10.0,
            -37_452_017.911_689_36,
            -13_917_587.221_513_63,
            -3.821_534_367_487_143e-10,
            4.083_211_255_351_664e-10,
        ],
        [
            1.2,
            9.0,
            9.0,
            -621.733_505_129_369_4,
            618.145_573_667_033_2,
            -4.480_795_479_964_915e-5,
            -3.489_034_389_148_745e-8,
        ],
    ];

    for row in c {
        let nu = row[0];
        let z = Complex64::new(row[1], row[2]);
        let expected_i = Complex64::new(row[3], row[4]);
        let expected_k = Complex64::new(row[5], row[6]);

        let tol_i = 5e4 * QL_EPSILON * expected_i.norm();
        let tol_k = 1e6 * QL_EPSILON * expected_k.norm();

        let calculated_i = modified_bessel_function_i(nu, z).unwrap();
        let calculated_k = modified_bessel_function_k(nu, z).unwrap();

        assert!(
            (expected_i - calculated_i).norm() <= tol_i,
            "I({nu}, {z}): calc={calculated_i}, exp={expected_i}"
        );
        if expected_k.norm() > 1e-4 {
            assert!(
                (expected_k - calculated_k).norm() <= tol_k,
                "K({nu}, {z}): calc={calculated_k}, exp={expected_k}, diff={}",
                calculated_k - expected_k
            );
        }
    }
}

#[test]
fn test_modified_bessel_functions_regression_cases() {
    let r: [[Real; 4]; 8] = [
        // integer order: the I_(-nu) - I_nu quotient is 0/0 here
        [0.0, 2.0, 2.279_585_302_336_067, 0.113_893_872_749_533_4],
        [1.0, 2.0, 1.590_636_854_637_329, 0.139_865_881_816_522_4],
        [2.0, 2.0, 0.688_948_447_698_738_2, 0.253_759_754_566_055_9],
        [5.0, 2.0, 0.009_825_679_323_131_702, 9.431_049_100_596_468],
        // large argument: the same quotient used to collapse to exactly zero
        [0.5, 13.0, 48_951.573_283_216_44, 7.857_058_697_340_969e-7],
        [0.5, 14.0, 128_223.844_663_274_9, 2.785_307_663_176_792e-7],
        [2.3, 20.0, 38_035_457.612_159_77, 6.531_642_087_006_757e-10],
        [1.2, 30.0, 762_821_352_844.865_8, 2.183_426_121_339_329e-14],
    ];

    for row in r {
        let nu = row[0];
        let x = row[1];
        let expected_i = row[2];
        let expected_k = row[3];

        let tol_i = 5e4 * QL_EPSILON * expected_i.abs();
        let tol_k = 5e4 * QL_EPSILON * expected_k.abs();

        let calculated_i = modified_bessel_function_i(nu, x).unwrap();
        let calculated_k = modified_bessel_function_k(nu, x).unwrap();

        assert!(
            (expected_i - calculated_i).abs() <= tol_i,
            "I({nu}, {x}): calc={calculated_i:.16e}, exp={expected_i:.16e}"
        );
        assert!(
            (expected_k - calculated_k).abs() <= tol_k,
            "K({nu}, {x}): calc={calculated_k:.16e}, exp={expected_k:.16e}"
        );
    }
}

#[test]
fn test_weighted_modified_bessel_functions() {
    let mut nu = -5.0;
    while nu <= 5.0 {
        let mut x = 0.1;
        while x <= 15.0 {
            let calculated_i = modified_bessel_function_i_exponentially_weighted(nu, x).unwrap();
            let expected_i = modified_bessel_function_i(nu, x).unwrap() * (-x).exp();
            let calculated_k = modified_bessel_function_k_exponentially_weighted(nu, x).unwrap();
            let expected_k = modified_bessel_function_k(nu, x).unwrap() * (-x).exp();

            let tol_i = QL_EPSILON.max(1e3 * QL_EPSILON * expected_i.abs() * x.exp().max(1.0));
            let tol_k = QL_EPSILON.max(1e3 * QL_EPSILON * expected_k.abs() * x.exp().max(1.0));

            let diff_i = (expected_i - calculated_i).abs();
            assert_ne!(
                diff_i.partial_cmp(&tol_i),
                Some(std::cmp::Ordering::Greater),
                "weighted I({nu}, {x}): calc={calculated_i}, exp={expected_i}, tol={tol_i}"
            );
            let diff_k = (expected_k - calculated_k).abs();
            assert_ne!(
                diff_k.partial_cmp(&tol_k),
                Some(std::cmp::Ordering::Greater),
                "weighted K({nu}, {x}): calc={calculated_k}, exp={expected_k}, tol={tol_k}"
            );
            x += 0.5;
        }
        nu += 0.5;
    }

    let mut nu = -5.0;
    while nu <= 5.0 {
        let mut x = -5.0;
        while x <= 5.0 {
            let mut y = -5.0;
            while y <= 5.0 {
                let z = Complex64::new(x, y);
                let calculated_i =
                    modified_bessel_function_i_exponentially_weighted(nu, z).unwrap();
                let expected_i = modified_bessel_function_i(nu, z).unwrap() * (-z).exp();
                let calculated_k =
                    modified_bessel_function_k_exponentially_weighted(nu, z).unwrap();
                let expected_k = modified_bessel_function_k(nu, z).unwrap() * (-z).exp();

                let tol_i = QL_EPSILON.max(1e3 * QL_EPSILON * calculated_i.norm());
                let tol_k = QL_EPSILON.max(1e3 * QL_EPSILON * calculated_k.norm());

                let diff_i = (calculated_i - expected_i).norm();
                assert_ne!(
                    diff_i.partial_cmp(&tol_i),
                    Some(std::cmp::Ordering::Greater),
                    "weighted complex I({nu}, {z}): calc={calculated_i}, exp={expected_i}, tol={tol_i}"
                );
                let diff_k = (expected_k - calculated_k).norm();
                assert_ne!(
                    diff_k.partial_cmp(&tol_k),
                    Some(std::cmp::Ordering::Greater),
                    "weighted complex K({nu}, {z}): calc={calculated_k}, exp={expected_k}, tol={tol_k}"
                );
                y += 0.5;
            }
            x += 0.5;
        }
        nu += 0.5;
    }
}

#[test]
fn test_expm1() {
    let z = Complex64::new(1.2, 0.5);
    assert!((z.exp() - 1.0 - expm1(z)).norm() < 10.0 * QL_EPSILON);

    let calculated = expm1(Complex64::new(5e-6, 5e-5));
    // scipy reference value
    let expected = Complex64::new(4.998_762_493_771_078e-6, 5.000_024_997_979_157e-5);
    let tol = 2.2e-14_f64.max(100.0 * QL_EPSILON);
    assert!((calculated.re - expected.re).abs() <= tol * expected.re.abs());
    assert!((calculated.im - expected.im).abs() <= tol * expected.im.abs());
}

#[test]
fn test_log1p() {
    let z = Complex64::new(1.2, 0.57);
    assert!(((1.0 + z).ln() - log1p(z)).norm() < 10.0 * QL_EPSILON);

    let calculated = log1p(Complex64::new(5e-6, 5e-5));
    // scipy reference value
    let expected = Complex64::new(5.001_237_487_540_198_4e-6, 4.999_974_995_958_395e-5);
    let tol = 2.2e-14_f64.max(100.0 * QL_EPSILON);
    assert!((calculated.re - expected.re).abs() <= tol * expected.re.abs());
    assert!((calculated.im - expected.im).abs() <= tol * expected.im.abs());
}

// --- Additional unit tests for the other special functions in `rustingale_math::functions` ---

#[test]
fn test_beta_and_incomplete_beta() {
    // B(2, 3) = 1!*2! / 4! = 1/12
    assert!((beta(2.0, 3.0).unwrap() - 1.0 / 12.0).abs() < 1e-12);
    // I_0.5(a, a) = 0.5 by symmetry
    assert!((incomplete_beta_default(3.5, 3.5, 0.5).unwrap() - 0.5).abs() < 1e-12);
    // I_x(1, 1) = x
    assert!((incomplete_beta_default(1.0, 1.0, 0.37).unwrap() - 0.37).abs() < 1e-12);
    // Boundary values
    assert_eq!(incomplete_beta_default(2.0, 3.0, 0.0).unwrap(), 0.0);
    assert_eq!(incomplete_beta_default(2.0, 3.0, 1.0).unwrap(), 1.0);
    assert!(incomplete_beta_default(0.0, 1.0, 0.5).is_err());
    assert!(incomplete_beta_default(1.0, 1.0, 1.5).is_err());
}

#[test]
fn test_incomplete_gamma_function() {
    // P(1, x) = 1 - exp(-x)
    for &x in &[0.0, 0.5, 1.5, 3.0, 8.0] {
        let calc = incomplete_gamma_function_default(1.0, x).unwrap();
        let exp = 1.0 - (-x).exp();
        assert!((calc - exp).abs() < 1e-10, "x={x}: calc={calc}, exp={exp}");
    }
    // P(2, x) = 1 - (1 + x) exp(-x)
    for &x in &[0.5, 2.0, 5.0] {
        let calc = incomplete_gamma_function_default(2.0, x).unwrap();
        let exp = 1.0 - (1.0 + x) * (-x).exp();
        assert!((calc - exp).abs() < 1e-10, "x={x}: calc={calc}, exp={exp}");
    }
    assert!(incomplete_gamma_function_default(0.0, 1.0).is_err());
    assert!(incomplete_gamma_function_default(1.0, -0.5).is_err());
}

#[test]
fn test_bernstein_bspline_abcd_polynomial_quadratic() {
    // Partition of unity for Bernstein polynomials
    for n in 1..=6_u32 {
        let x = 0.35;
        let sum: Real = (0..=n).map(|i| BernsteinPolynomial::get(i, n, x)).sum();
        assert!((sum - 1.0).abs() < 1e-14);
    }

    // B-spline partition of unity on interior knots
    let knots = vec![-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let p: Natural = 3;
    let n: Natural = (knots.len() as Natural) - p - 2;
    let bspline = BSpline::new(p, n, knots).unwrap();
    let sum: Real = (0..=n).map(|i| bspline.value(i, 1.25).unwrap()).sum();
    assert!((sum - 1.0).abs() < 1e-14);

    // AbcdMathFunction derivative & definite integral consistency
    let abcd = AbcdMathFunction::new(0.002, 0.001, 0.16, 0.0005).unwrap();
    let t = 2.0;
    let h = 1e-6;
    let fd = (abcd.value(t + h) - abcd.value(t - h)) / (2.0 * h);
    assert!((abcd.derivative(t) - fd).abs() < 1e-9);
    let prim_fd = (abcd.primitive(t + h) - abcd.primitive(t - h)) / (2.0 * h);
    assert!((abcd.value(t) - prim_fd).abs() < 1e-9);
    let rolled = AbcdMathFunction::from_vec(abcd.definite_integral_coefficients(1.0, 3.0)).unwrap();
    assert!((rolled.value(0.5) - abcd.definite_integral(0.5, 2.5)).abs() < 1e-12);

    // PolynomialFunction evaluation, derivative, primitive, rolling integral/derivative
    let poly = PolynomialFunction::new(vec![1.0, -2.0, 3.0, 0.5]).unwrap();
    assert!((poly.value(2.0) - (1.0 - 4.0 + 12.0 + 4.0)).abs() < 1e-14);
    assert!((poly.derivative(2.0) - (-2.0 + 12.0 + 6.0)).abs() < 1e-14);
    let int_coeffs = poly.definite_integral_coefficients(0.0, 2.0);
    let int_poly = PolynomialFunction::new(int_coeffs).unwrap();
    assert!((int_poly.value(1.5) - poly.definite_integral(1.5, 3.5)).abs() < 1e-12);
    let recovered = int_poly.definite_derivative_coefficients(0.0, 2.0).unwrap();
    for (a, b) in recovered.iter().zip(poly.coefficients().iter()) {
        assert!((a - b).abs() < 1e-12);
    }

    // Quadratic roots and turning point
    let q = Quadratic::new(1.0, -5.0, 6.0);
    assert_eq!(q.turning_point(), 2.5);
    assert_eq!(q.discriminant(), 1.0);
    let (has_roots, r1, r2) = q.roots();
    assert!(has_roots);
    assert!((r1 - 2.0).abs() < 1e-14);
    assert!((r2 - 3.0).abs() < 1e-14);
    let q_no_real = Quadratic::new(1.0, 0.0, 1.0);
    assert_eq!(q_no_real.roots(), (false, 0.0, 0.0));
}

#[test]
fn test_pascal_primes_richardson_kernel_grid() {
    assert_eq!(PascalTriangle::get(0), vec![1]);
    assert_eq!(PascalTriangle::get(5), vec![1, 5, 10, 10, 5, 1]);

    let first_ten: Vec<_> = (0..10_usize).map(PrimeNumbers::get).collect();
    assert_eq!(first_ten, vec![2, 3, 5, 7, 11, 13, 17, 19, 23, 29]);
    assert_eq!(PrimeNumbers::get(24), 97);
    assert_eq!(PrimeNumbers::get(99), 541);

    // Richardson extrapolation for f(h) = 3.0 + 2.0 * h^2 + 0.5 * h^3
    let f = |h: Real| 3.0 + 2.0 * h * h + 0.5 * h * h * h;
    let re_known = RichardsonExtrapolation::new(f, 0.1, Some(2.0));
    assert!((re_known.extrapolate_default().unwrap() - 3.0).abs() < 5e-4);
    let re_unknown = RichardsonExtrapolation::new(f, 0.1, None);
    assert!((re_unknown.extrapolate_unknown_order(4.0, 2.0).unwrap() - 3.0).abs() < 5e-4);

    // Gaussian kernel
    let kernel = GaussianKernel::new(0.0, 1.0).unwrap();
    assert!((kernel.value(0.0) - 1.0).abs() < 1e-14);
    let k_ref: &dyn KernelFunction = &kernel;
    assert!((k_ref.value(0.0) - 1.0).abs() < 1e-14);
    assert!(kernel.derivative(0.0).abs() < 1e-14);

    // TransformedGrid & LogGrid
    let g = Array::from_increment(5, 0.0, 0.5);
    let tg = TransformedGrid::new(g.clone());
    assert_eq!(tg.len(), 5 as Size);
    assert!((tg.dxm(2) - 0.5).abs() < 1e-14);
    assert!((tg.dxp(2) - 0.5).abs() < 1e-14);
    assert!((tg.dx(2) - 1.0).abs() < 1e-14);

    let lg = LogGrid::new(g);
    assert!((lg.grid(2) - 1.0_f64.exp()).abs() < 1e-14);
}
