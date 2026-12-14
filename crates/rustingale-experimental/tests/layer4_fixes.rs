//! Regression tests for Layer 4 fixes in `rustingale-experimental`.

use std::sync::Arc;

use rustingale_core::{Real, Result, Size};
use rustingale_experimental::credit::LossDistribution;
use rustingale_experimental::finitedifferences::{
    FdmExtOuJumpOp, FdmVppStepCondition, VppPrices, VppTerms,
};
use rustingale_experimental::processes::{
    ExtOuWithJumpsProcess, ExtendedOrnsteinUhlenbeckProcess,
};
use rustingale_experimental::termstructures::BasisSwapTerms;
use rustingale_methods::finitedifferences::{
    Fdm1dMesher, FdmInnerValueCalculator, FdmLinearOpIterator, FdmMesher, FdmMesherComposite,
    Uniform1dMesher,
};
use rustingale_termstructures::FlatForward;
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{BusinessDayConvention, Date, DayCounter, Month, Period, TimeUnit};

#[derive(Debug)]
struct SinglePointMesher(Vec<Real>);

impl Fdm1dMesher for SinglePointMesher {
    fn size(&self) -> Size {
        1
    }
    fn dplus(&self, _index: Size) -> Option<Real> {
        None
    }
    fn dminus(&self, _index: Size) -> Option<Real> {
        None
    }
    fn location(&self, index: Size) -> Real {
        self.0[index]
    }
    fn locations(&self) -> &[Real] {
        &self.0
    }
}

#[derive(Debug)]
struct ZeroInner;

impl FdmInnerValueCalculator for ZeroInner {
    fn inner_value(
        &self,
        _iter: &FdmLinearOpIterator,
        _t: rustingale_core::Time,
    ) -> Result<Real> {
        Ok(0.0)
    }

    fn avg_inner_value(
        &self,
        _iter: &FdmLinearOpIterator,
        _t: rustingale_core::Time,
    ) -> Result<Real> {
        Ok(0.0)
    }
}

#[test]
fn loss_distribution_guards_invalid_tranche_bounds() {
    let dist = LossDistribution::new(vec![(0.0, 0.9), (1.0, 0.1)]).unwrap();
    assert_eq!(dist.tranche_expected_value(0.5, 0.2), 0.0);
    assert_eq!(dist.tranche_expected_value(f64::NAN, 0.5), 0.0);
    assert!(dist.tranche_expected_shortfall(0.5, 0.2, 0.95).is_err());
    assert!(dist.tranche_expected_shortfall(f64::NAN, 0.5, 0.95).is_err());
}

#[test]
fn vpp_and_jump_op_reject_degenerate_dimensions() {
    let mesher: Arc<dyn FdmMesher> = Arc::new(
        FdmMesherComposite::from_2d(
            Arc::new(Uniform1dMesher::new(0.0, 1.0, 2).unwrap()),
            Arc::new(SinglePointMesher(vec![0.0])),
        )
        .unwrap(),
    );
    let inner: Arc<dyn FdmInnerValueCalculator> = Arc::new(ZeroInner);
    let prices = VppPrices {
        fuel: Arc::clone(&inner),
        spark_spread: inner,
        fuel_cost_addon: 0.0,
    };
    let terms = VppTerms {
        heat_rate: 1.0,
        p_min: 1.0,
        p_max: 2.0,
        t_min_up: 0,
        t_min_down: 1,
        start_up_fuel: 0.0,
        start_up_fix_cost: 0.0,
        max_starts: None,
    };
    assert!(FdmVppStepCondition::new(terms, prices, Arc::clone(&mesher), 1).is_err());

    let ref_date = Date::new(15, Month::January, 2025).unwrap();
    let r_ts = Arc::new(
        FlatForward::continuous(ref_date, 0.03, DayCounter::new(Actual365Fixed::new())).unwrap(),
    );
    let ou = ExtendedOrnsteinUhlenbeckProcess::new(1.0, 1.0, 0.0, |_| 0.0).unwrap();
    let proc = ExtOuWithJumpsProcess::new(ou, 0.0, 1.0, 1.0, 2.0).unwrap();
    assert!(FdmExtOuJumpOp::new(&mesher, &proc, r_ts, 4).is_err());
}

#[test]
fn basis_swap_terms_implements_debug() {
    let terms = BasisSwapTerms::new(
        Period::new(5, TimeUnit::Years),
        2,
        NullCalendar::new().into(),
        BusinessDayConvention::ModifiedFollowing,
        false,
    );
    assert!(format!("{terms:?}").contains("BasisSwapTerms"));
}
