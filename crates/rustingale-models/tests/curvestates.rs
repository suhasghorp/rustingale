//! Port of `reference/QuantLib/test-suite/curvestates.cpp`: LMM, coterminal-swap and
//! constant-maturity-swap curve states checked through their drift calculators.

mod common;

use rustingale_core::{Rate, Real, Size, Time};
use rustingale_math::Matrix;
use rustingale_models::marketmodels::{
    CmSwapCurveState, CmsmmDriftCalculator, CoterminalSwapCurveState, CurveState,
    EvolutionDescription, LmmCurveState, LmmDriftCalculator, SmmDriftCalculator,
};

const TOL: Real = 1.0e-4;
const SPANNING_FWDS: Size = 1;

const EXPECTED_DRIFTS: [Real; 19] = [
    -0.0825792,
    -0.0787625,
    -0.0748546,
    -0.0708555,
    -0.0667655,
    -0.0625846,
    -0.0583128,
    -0.0539504,
    -0.0494972,
    -0.0449536,
    -0.0403194,
    -0.0355949,
    -0.0307801,
    -0.025875,
    -0.0208799,
    -0.0157948,
    -0.0106197,
    -0.00535471,
    0.0,
];
const EXPECTED_DISCOUNT_RATIOS: [Real; 19] = [
    1.58379, 1.55274, 1.52154, 1.49025, 1.45888, 1.42748, 1.39607, 1.36468, 1.33335, 1.3021,
    1.27096, 1.23996, 1.20913, 1.17848, 1.14806, 1.11788, 1.08796, 1.05833, 1.029,
];
const EXPECTED_FORWARD_RATES: [Real; 19] = [
    0.04, 0.041, 0.042, 0.043, 0.044, 0.045, 0.046, 0.047, 0.048, 0.049, 0.05, 0.051, 0.052, 0.053,
    0.054, 0.055, 0.056, 0.057, 0.058,
];
const EXPECTED_SWAP_ANNUITY: [Real; 19] = [
    0.776368, 0.760772, 0.745125, 0.729442, 0.713739, 0.698034, 0.68234, 0.666673, 0.651048,
    0.635479, 0.619979, 0.604563, 0.589242, 0.574031, 0.558939, 0.54398, 0.529163, 0.5145, 0.5,
];
const EXPECTED_COT_DRIFTS: [Real; 19] = [
    -0.0472372,
    -0.0447452,
    -0.042233,
    -0.0397016,
    -0.0371516,
    -0.034584,
    -0.0319995,
    -0.0293991,
    -0.0267836,
    -0.0241539,
    -0.0215109,
    -0.0188555,
    -0.0161887,
    -0.0135113,
    -0.0108244,
    -0.00812878,
    -0.00542554,
    -0.00271562,
    0.0,
];
const EXPECTED_COT_SWAP_ANNUITY: [Real; 19] = [
    12.0934, 11.317, 10.5563, 9.81115, 9.08171, 8.36797, 7.66994, 6.9876, 6.32092, 5.66988, 5.0344,
    4.41442, 3.80986, 3.22061, 2.64658, 2.08764, 1.54366, 1.0145, 0.5,
];

struct CommonVars {
    rate_times: Vec<Time>,
    accruals: Vec<Real>,
    todays_forwards: Vec<Rate>,
    displacements: Vec<Real>,
    todays_discounts: Vec<Real>,
    n: Size,
    numeraire: Size,
    pseudo: Matrix,
    taus: Vec<Time>,
    first_alive_rates: Vec<Size>,
}

impl CommonVars {
    fn new() -> Self {
        let dates = common::semiannual_dates(10);
        let rate_times = common::simple_times(&dates[1..]);
        let n = rate_times.len() - 1;
        let accruals: Vec<Real> = rate_times.windows(2).map(|w| w[1] - w[0]).collect();
        let todays_forwards: Vec<Rate> = (0..n).map(|i| 0.04 + 0.0010 * i as Real).collect();
        let mut todays_discounts = vec![0.95; rate_times.len()];
        for i in 1..rate_times.len() {
            todays_discounts[i] =
                todays_discounts[i - 1] / (1.0 + todays_forwards[i - 1] * accruals[i - 1]);
        }
        let evolution = EvolutionDescription::with_evolution_times(
            rate_times.clone(),
            rate_times[..n].to_vec(),
        )
        .unwrap();
        Self {
            taus: evolution.rate_taus().to_vec(),
            first_alive_rates: evolution.first_alive_rate().to_vec(),
            accruals,
            todays_forwards,
            displacements: vec![0.0; n],
            todays_discounts,
            n,
            numeraire: n,
            pseudo: Matrix::from_elem(n, n, 0.1),
            rate_times,
        }
    }
}

fn check(what: &str, i: Size, actual: Real, expected: Real) {
    assert!(
        (actual - expected).abs() <= TOL,
        "{what} mismatch at {i}: {actual} vs expected {expected}"
    );
}

#[test]
fn lmm_curve_state() {
    let vars = CommonVars::new();
    let mut calc = LmmDriftCalculator::new(
        &vars.pseudo,
        &vars.displacements,
        &vars.taus,
        vars.numeraire,
        vars.first_alive_rates[0],
    )
    .unwrap();
    let mut cs = LmmCurveState::new(vars.rate_times.clone()).unwrap();
    cs.set_on_forward_rates(&vars.todays_forwards).unwrap();

    let mut drifts = vec![0.0; vars.n];
    calc.compute(&cs, &mut drifts);

    for i in 0..vars.n {
        check("LMM drift", i, drifts[i], EXPECTED_DRIFTS[i]);
        check(
            "LMM discount ratio",
            i,
            cs.discount_ratio(i, vars.n),
            EXPECTED_DISCOUNT_RATIOS[i],
        );
        check(
            "LMM forward rate",
            i,
            cs.forward_rate(i),
            EXPECTED_FORWARD_RATES[i],
        );
    }
}

#[test]
fn coterminal_swap_curve_state() {
    let vars = CommonVars::new();
    let n = vars.n;
    let mut cot_rates = vec![0.0; n];
    let mut cot_annuity = vec![0.0; n];
    for i in 1..=n {
        cot_annuity[n - i] = if i == 1 {
            vars.accruals[n - 1] * vars.todays_discounts[n]
        } else {
            cot_annuity[n - i + 1] + vars.accruals[n - i] * vars.todays_discounts[n - i + 1]
        };
        let floating_leg = vars.todays_discounts[n - i] - vars.todays_discounts[n];
        cot_rates[n - i] = floating_leg / cot_annuity[n - i];
    }

    let mut calc = SmmDriftCalculator::new(
        &vars.pseudo,
        &vars.displacements,
        &vars.taus,
        vars.numeraire,
        vars.first_alive_rates[0],
    )
    .unwrap();
    let mut cs = CoterminalSwapCurveState::new(vars.rate_times.clone()).unwrap();
    cs.set_on_coterminal_swap_rates(&cot_rates).unwrap();

    let mut drifts = vec![0.0; n];
    calc.compute(&cs, &mut drifts);

    for i in 0..n {
        check("COT drift", i, drifts[i], EXPECTED_COT_DRIFTS[i]);
        check(
            "COT discount ratio",
            i,
            cs.discount_ratio(i, n),
            EXPECTED_DISCOUNT_RATIOS[i],
        );
        check(
            "COT forward rate",
            i,
            cs.forward_rate(i),
            EXPECTED_FORWARD_RATES[i],
        );
        check("COT swap rate", i, cs.coterminal_swap_rate(i), cot_rates[i]);
        check(
            "COT swap annuity",
            i,
            cs.coterminal_swap_annuity(vars.numeraire, i),
            EXPECTED_COT_SWAP_ANNUITY[i],
        );
    }
}

#[test]
fn cm_swap_curve_state() {
    let vars = CommonVars::new();
    let mut calc = CmsmmDriftCalculator::new(
        &vars.pseudo,
        &vars.displacements,
        &vars.taus,
        vars.numeraire,
        vars.first_alive_rates[0],
        SPANNING_FWDS,
    )
    .unwrap();
    let mut cs = CmSwapCurveState::new(vars.rate_times.clone(), SPANNING_FWDS).unwrap();
    cs.set_on_cm_swap_rates(&vars.todays_forwards).unwrap();

    let mut drifts = vec![0.0; vars.n];
    calc.compute(&cs, &mut drifts);

    for i in 0..vars.n {
        check("CMS drift", i, drifts[i], EXPECTED_DRIFTS[i]);
        check(
            "CMS discount ratio",
            i,
            cs.discount_ratio(i, vars.n),
            EXPECTED_DISCOUNT_RATIOS[i],
        );
        check(
            "CMS forward rate",
            i,
            cs.forward_rate(i),
            EXPECTED_FORWARD_RATES[i],
        );
        check(
            "CMS swap rate",
            i,
            cs.cm_swap_rate(i, SPANNING_FWDS),
            EXPECTED_FORWARD_RATES[i],
        );
        check(
            "CMS swap annuity",
            i,
            cs.cm_swap_annuity(vars.numeraire, i, SPANNING_FWDS),
            EXPECTED_SWAP_ANNUITY[i],
        );
    }
}

#[test]
fn curve_states_agree_across_representations() {
    // Every representation of the same curve must expose identical derived quantities.
    let vars = CommonVars::new();
    let mut lmm = LmmCurveState::new(vars.rate_times.clone()).unwrap();
    lmm.set_on_forward_rates(&vars.todays_forwards).unwrap();
    let mut cot = CoterminalSwapCurveState::new(vars.rate_times.clone()).unwrap();
    cot.set_on_coterminal_swap_rates(lmm.coterminal_swap_rates())
        .unwrap();
    let mut cms = CmSwapCurveState::new(vars.rate_times.clone(), 3).unwrap();
    cms.set_on_cm_swap_rates(&lmm.cm_swap_rates(3)).unwrap();

    let states: [&dyn CurveState; 3] = [&lmm, &cot, &cms];
    for cs in states {
        for i in 0..vars.n {
            assert!((cs.forward_rate(i) - lmm.forward_rate(i)).abs() < 1e-14);
            assert!((cs.coterminal_swap_rate(i) - lmm.coterminal_swap_rate(i)).abs() < 1e-14);
            for span in 1..4 {
                assert!((cs.cm_swap_rate(i, span) - lmm.cm_swap_rate(i, span)).abs() < 1e-14);
                assert!(
                    (cs.cm_swap_annuity(vars.n, i, span) - lmm.cm_swap_annuity(vars.n, i, span))
                        .abs()
                        < 1e-12
                );
            }
            assert!((cs.swap_rate(i, vars.n) - lmm.coterminal_swap_rate(i)).abs() < 1e-14);
        }
        let boxed: Box<dyn CurveState> = cs.boxed_clone();
        assert_eq!(boxed.forward_rates(), cs.forward_rates());
    }
}

#[test]
fn curve_states_are_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<LmmCurveState>();
    assert_send_sync::<CoterminalSwapCurveState>();
    assert_send_sync::<CmSwapCurveState>();
    assert_send_sync::<Box<dyn CurveState>>();
    assert_send_sync::<LmmDriftCalculator>();
    assert_send_sync::<SmmDriftCalculator>();
    assert_send_sync::<CmsmmDriftCalculator>();
}
