//! Regression tests for Layer 3 fixes in `rustingale-models`.

use std::sync::{Arc, RwLock};

use rustingale_core::SimpleQuote;
use rustingale_models::calibration::TermStructureFittingImpl;
use rustingale_models::marketmodels::curve_state::{
    constant_maturity_from_discount_ratios, coterminal_from_discount_ratios,
};
use rustingale_models::processes::HestonProcess;
use rustingale_models::{HestonModel, HestonSlvMcModel, MtBrownianGeneratorFactory};
use rustingale_termstructures::FlatForward;
use rustingale_termstructures::volatility::LocalConstantVol;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, Month};

#[test]
fn curve_state_discount_ratio_helpers_reject_empty_and_oob_indices() {
    let mut empty_rates = [];
    let mut empty_annuities = [];
    assert!(
        coterminal_from_discount_ratios(
            0,
            &[1.0],
            &[],
            &mut empty_rates,
            &mut empty_annuities,
        )
        .is_err()
    );
    assert!(
        constant_maturity_from_discount_ratios(
            1,
            0,
            &[1.0],
            &[],
            &mut empty_rates,
            &mut empty_annuities,
        )
        .is_err()
    );

    let ds = [1.0, 0.98, 0.95];
    let taus = [0.5, 0.5];
    let mut rates = [0.0; 2];
    let mut annuities = [0.0; 2];
    assert!(
        coterminal_from_discount_ratios(2, &ds, &taus, &mut rates, &mut annuities).is_err()
    );
    assert!(
        constant_maturity_from_discount_ratios(1, 2, &ds, &taus, &mut rates, &mut annuities)
            .is_err()
    );
}

#[test]
fn heston_pdf_rejects_invalid_eps_and_t_without_looping() {
    let ref_date = Date::new(15, Month::January, 2025).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let r_ts = Arc::new(FlatForward::continuous(ref_date, 0.03, dc.clone()).unwrap());
    let q_ts = Arc::new(FlatForward::continuous(ref_date, 0.01, dc).unwrap());
    let spot = Arc::new(SimpleQuote::new(100.0));
    let process = HestonProcess::new(r_ts, q_ts, spot, 0.04, 1.5, 0.04, 0.3, -0.5);

    assert!(process.pdf(4.6, 0.04, 1.0, 0.0).is_err());
    assert!(process.pdf(4.6, 0.04, 1.0, -1e-4).is_err());
    assert!(process.pdf(4.6, 0.04, 1.0, f64::NAN).is_err());
    assert!(process.pdf(4.6, 0.04, 0.0, 1e-6).is_err());
    assert!(process.pdf(4.6, 0.04, -0.5, 1e-6).is_err());
}

#[test]
fn heston_slv_mc_model_rejects_fewer_paths_than_bins() {
    let ref_date = Date::new(15, Month::January, 2025).unwrap();
    let end_date = Date::new(15, Month::January, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let r_ts = Arc::new(FlatForward::continuous(ref_date, 0.03, dc.clone()).unwrap());
    let q_ts = Arc::new(FlatForward::continuous(ref_date, 0.01, dc.clone()).unwrap());
    let spot = Arc::new(SimpleQuote::new(100.0));
    let process = Arc::new(HestonProcess::new(
        r_ts, q_ts, spot, 0.04, 1.5, 0.04, 0.3, -0.5,
    ));
    let model = Arc::new(RwLock::new(HestonModel::new(process).unwrap()));
    let local_vol = Arc::new(LocalConstantVol::new(ref_date, 0.2, dc));
    let factory = Arc::new(MtBrownianGeneratorFactory::new(42));

    let res = HestonSlvMcModel::new(local_vol, model, factory, end_date, 12, 50, 10, &[], 0.8);
    assert!(res.is_err());
}

#[test]
fn term_structure_fitting_impl_canonicalizes_signed_zero_and_updates_lookup() {
    let ref_date = Date::new(15, Month::January, 2025).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let curve = Arc::new(FlatForward::continuous(ref_date, 0.03, dc).unwrap());
    let fitting = TermStructureFittingImpl::new(curve);

    fitting.set(-0.0, 0.025);
    assert!((fitting.try_value(0.0).unwrap() - 0.025).abs() < 1e-15);

    fitting.set(1.5, 0.04);
    fitting.change(0.05).unwrap();
    assert!((fitting.try_value(1.5).unwrap() - 0.05).abs() < 1e-15);
    assert!(fitting.try_value(2.0).is_err());
}
