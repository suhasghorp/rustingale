//! `testMultiCurveTwoPiecewiseYieldCurves` of QuantLib
//! `test-suite/piecewiseyieldcurve.cpp`; it needs the Ibor-Ibor basis-swap
//! helper. The other cases are in `rustingale-engines`.

use std::sync::Arc;

use rustingale_core::{Quote, SimpleQuote};
use rustingale_engines::{
    DiscountingSwapEngine, FraHelperOptions, FraRateHelper, FraStart, MakeVanillaSwap,
    SwapRateHelper, SwapRateHelperTerms,
};
use rustingale_experimental::termstructures::{BasisSwapRateHelper, BasisSwapTerms, IborBasisLeg};
use rustingale_indexes::{Euribor3M, Euribor6M, Index, InterestRateIndex};
use rustingale_instruments::PricingEngine;
use rustingale_math::interpolations::LogLinear;
use rustingale_termstructures::bootstrap::{BootstrapHelper, GlobalBootstrap};
use rustingale_termstructures::yields::{
    FlatForward, MultiCurve, MultiCurveBootstrappedSpec, RelinkableYieldTermStructure,
    YieldBootstrapTrait, YieldTermStructure,
};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::{Actual360, Thirty360, Thirty360Convention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Month, Period, TimeUnit,
};

type Helper = Arc<dyn BootstrapHelper<dyn YieldTermStructure>>;

const TOLERANCE: f64 = 1.0e-10;

#[test]
#[expect(clippy::too_many_lines, reason = "one scenario")]
fn test_multi_curve_two_piecewise_yield_curves() {
    let today = Date::from_ymd(2025, Month::October, 23).unwrap();
    let calendar = Calendar::new(Target::new());
    let settlement = calendar
        .advance(
            today,
            2,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let act360 = DayCounter::new(Actual360::new());
    let thirty360 = DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis));
    let discount_curve: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(settlement, 0.02, act360.clone()).unwrap());

    let int_curve_3m = Arc::new(RelinkableYieldTermStructure::empty(
        act360.clone(),
        calendar.clone(),
    ));
    let int_curve_6m = Arc::new(RelinkableYieldTermStructure::empty(
        act360.clone(),
        calendar.clone(),
    ));
    let euribor3m = Arc::new(Euribor3M::with_forwarding(Some(int_curve_3m.clone())).into_ibor());
    let euribor6m = Arc::new(Euribor6M::with_forwarding(Some(int_curve_6m.clone())).into_ibor());

    let rate: Arc<dyn Quote> = Arc::new(SimpleQuote::new(0.03));
    let basis: Arc<dyn Quote> = Arc::new(SimpleQuote::new(0.0020));
    let basis_helper = |tenor, bootstrap_base_curve| -> Helper {
        let terms = BasisSwapTerms {
            discount_curve: Some(Arc::clone(&discount_curve)),
            bootstrap_base_curve,
            ..BasisSwapTerms::new(
                tenor,
                euribor3m.fixing_days(),
                euribor3m.fixing_calendar(),
                euribor3m.business_day_convention(),
                euribor3m.end_of_month(),
            )
        };
        Arc::new(
            BasisSwapRateHelper::ibor_ibor(
                Arc::clone(&basis),
                terms,
                IborBasisLeg::new(Arc::clone(&euribor3m)),
                IborBasisLeg::new(Arc::clone(&euribor6m)),
                today,
            )
            .unwrap(),
        )
    };

    let mut helpers_3m: Vec<Helper> = (1..=9)
        .map(|i| {
            Arc::new(
                FraRateHelper::new(
                    Arc::clone(&rate),
                    FraStart::Period(Period::new(i, TimeUnit::Months)),
                    &euribor3m,
                    FraHelperOptions::default(),
                    today,
                )
                .unwrap(),
            ) as Helper
        })
        .collect();
    helpers_3m.extend((2..=10).map(|i| basis_helper(Period::new(i, TimeUnit::Years), true)));

    let mut helpers_6m: Vec<Helper> = (1..=3)
        .map(|i| basis_helper(Period::new(6 * i, TimeUnit::Months), false))
        .collect();
    helpers_6m.extend((2..=10).map(|i| {
        let terms = SwapRateHelperTerms {
            discount_curve: Some(Arc::clone(&discount_curve)),
            ..SwapRateHelperTerms::tenor(
                Period::new(i, TimeUnit::Years),
                euribor6m.fixing_calendar(),
                Frequency::Annual,
                BusinessDayConvention::Following,
                thirty360.clone(),
            )
        };
        Arc::new(
            SwapRateHelper::new(Arc::clone(&rate), Arc::clone(&euribor6m), terms, today).unwrap(),
        ) as Helper
    }));

    let spec = |helpers: &[Helper]| {
        MultiCurveBootstrappedSpec::from_reference_date(
            today,
            helpers.to_vec(),
            act360.clone(),
            LogLinear,
            YieldBootstrapTrait::Discount,
            GlobalBootstrap::new().with_accuracy(TOLERANCE),
        )
    };
    let mut multi_curve = MultiCurve::with_accuracy(TOLERANCE).unwrap();
    let curve_3m = multi_curve
        .add_bootstrapped_curve(int_curve_3m, spec(&helpers_3m))
        .unwrap();
    let curve_6m = multi_curve
        .add_bootstrapped_curve(int_curve_6m, spec(&helpers_6m))
        .unwrap();
    multi_curve.solve().unwrap();

    for (name, helpers, curve) in [
        ("3M", &helpers_3m, &*curve_3m),
        ("6M", &helpers_6m, &*curve_6m),
    ] {
        for (i, helper) in helpers.iter().enumerate() {
            let error = helper.quote_error(curve).unwrap();
            assert!(error.abs() <= TOLERANCE, "{name} helper {i}: error {error}");
        }
    }

    let engine = DiscountingSwapEngine::new(discount_curve.clone(), today);
    for i in 2..=10 {
        let swap = MakeVanillaSwap::new(
            Period::new(i, TimeUnit::Years),
            Arc::clone(&euribor6m),
            today,
        )
        .with_fixed_rate(0.0)
        .with_fixed_leg_tenor(Period::new(1, TimeUnit::Years))
        .with_fixed_leg_convention(BusinessDayConvention::Following)
        .with_fixed_leg_termination_date_convention(BusinessDayConvention::Following)
        .with_fixed_leg_day_count(thirty360.clone())
        .build()
        .unwrap();
        let rate = swap.fair_rate(&engine.calculate(&swap).unwrap()).unwrap();
        assert!((rate - 0.03).abs() <= TOLERANCE, "{i}Y swap: {rate}");
    }
}
