//! Port of QuantLib `test-suite/overnightindexedfundingratehelper.cpp`.

use std::sync::Arc;

use rustingale_core::{Integer, Real, SimpleQuote, Spread};
use rustingale_experimental::{
    FundingPeriod, OvernightFundingTerms, OvernightIndexedFundingRateHelper,
};
use rustingale_indexes::OvernightIndex;
use rustingale_indexes::ibor::{Aonia, Sofr};
use rustingale_math::interpolations::LogLinear;
use rustingale_termstructures::YieldTermStructure;
use rustingale_termstructures::bootstrap::{BootstrapHelper, PillarChoice};
use rustingale_termstructures::yields::{FlatForward, PiecewiseYieldCurve, YieldBootstrapTrait};
use rustingale_time::calendars::{Australia, UnitedStates, UnitedStatesMarket};
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{BusinessDayConvention, Calendar, Date, Month, Period, TimeUnit};

type Curve = Arc<dyn YieldTermStructure>;

const FOLLOWING: BusinessDayConvention = BusinessDayConvention::Following;
const MODIFIED: BusinessDayConvention = BusinessDayConvention::ModifiedFollowing;

fn september_2025() -> Date {
    Date::new(30, Month::September, 2025).unwrap()
}

fn us_calendar() -> Calendar {
    UnitedStates::new(UnitedStatesMarket::Settlement).into()
}

fn flat_curve(reference: Date, rate: Real) -> Curve {
    Arc::new(FlatForward::continuous(reference, rate, Actual365Fixed::new().into()).unwrap())
}

fn months(n: Integer) -> Period {
    Period::new(n, TimeUnit::Months)
}

fn sofr(rate: Real) -> Arc<OvernightIndex> {
    let projection = flat_curve(september_2025(), rate);
    Arc::new(Sofr::with_forwarding(Some(projection)).into_overnight())
}

/// Quarterly Act/360 payments lagged by two days, as in the C++ tests.
fn us_terms(period: FundingPeriod) -> OvernightFundingTerms {
    OvernightFundingTerms {
        payment_lag: 2,
        telescopic_value_dates: true,
        ..OvernightFundingTerms::new(
            period,
            us_calendar(),
            MODIFIED,
            false,
            months(3),
            Actual360::new().into(),
        )
    }
}

fn dated_terms() -> OvernightFundingTerms {
    let start = Date::new(2, Month::October, 2025).unwrap();
    us_terms(FundingPeriod::Dates {
        start,
        end: start + months(24),
    })
}

fn helper(
    margin: Spread,
    index: &Arc<OvernightIndex>,
    terms: &OvernightFundingTerms,
) -> rustingale_core::Result<OvernightIndexedFundingRateHelper> {
    OvernightIndexedFundingRateHelper::new(
        Arc::new(SimpleQuote::new(margin)),
        index,
        terms,
        september_2025(),
    )
}

fn bootstrap(reference: Date, helpers: &[Arc<OvernightIndexedFundingRateHelper>]) -> Curve {
    let helpers = helpers
        .iter()
        .map(|h| Arc::clone(h) as Arc<dyn BootstrapHelper<dyn YieldTermStructure>>)
        .collect();
    Arc::new(
        PiecewiseYieldCurve::new(
            reference,
            helpers,
            Actual365Fixed::new().into(),
            LogLinear,
            YieldBootstrapTrait::Discount,
        )
        .unwrap(),
    )
}

/// `testUsdCofStyleBootstrap`.
#[test]
fn usd_cof_style_bootstrap() {
    let mut quotes = vec![
        (months(3), 0.0008750000),
        (months(6), 0.0020333333),
        (months(9), 0.0026166667),
        (months(12), 0.0032250000),
        (months(24), 0.0053769087),
        (months(36), 0.0068085774),
        (months(48), 0.0076010466),
    ];
    quotes.extend(
        [5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30, 40]
            .map(|n| (Period::new(n, TimeUnit::Years), 0.0083935157)),
    );
    let index = sofr(0.04);
    let helpers: Vec<_> = quotes
        .iter()
        .map(|&(tenor, margin)| {
            let terms = us_terms(FundingPeriod::Tenor {
                tenor,
                settlement_days: 2,
            });
            Arc::new(helper(margin, &index, &terms).unwrap())
        })
        .collect();
    let curve = bootstrap(september_2025(), &helpers);
    let calendar = us_calendar();
    let two_days = |d| {
        calendar
            .advance(d, 2, TimeUnit::Days, FOLLOWING, false)
            .unwrap()
    };
    let start = two_days(september_2025());
    for ((tenor, margin), helper) in quotes.into_iter().zip(&helpers) {
        let maturity = calendar.adjust(start + tenor, MODIFIED);
        assert_eq!(helper.pillar_date(), two_days(maturity));
        let calculated = helper.implied_quote(curve.as_ref()).unwrap();
        assert!(
            (calculated - margin).abs() < 1.0e-11,
            "{tenor}: {calculated} instead of {margin}"
        );
    }
}

/// `testLaggedCashFlowsAndDatedConstructor`.
#[test]
fn lagged_cash_flows_and_dated_constructor() {
    let calendar = us_calendar();
    let helper = helper(0.003, &sofr(0.041), &dated_terms()).unwrap();
    let discount_curve = flat_curve(september_2025(), 0.047);
    let FundingPeriod::Dates { start, end } = dated_terms().period else {
        unreachable!("the terms are dated");
    };
    let lagged = |d| {
        calendar
            .advance(d, 2, TimeUnit::Days, FOLLOWING, false)
            .unwrap()
    };
    let maturity = calendar.adjust(end, MODIFIED);
    let (expected_initial, expected_final) = (lagged(start), lagged(maturity));

    let overnight_leg = helper.swap().leg(0).unwrap();
    let exchanges = helper.swap().leg(1).unwrap();
    let exchange_dates: Vec<_> = exchanges.iter().map(|cf| cf.date()).collect();
    assert_eq!(exchange_dates, [expected_initial, expected_final]);
    assert_eq!(overnight_leg.last().unwrap().date(), expected_final);
    assert_eq!(helper.maturity_date(), maturity);
    assert_eq!(helper.pillar_date(), expected_final);

    let discount = |d| discount_curve.discount(d, false).unwrap();
    let mut overnight_npv = 0.0;
    let mut annuity = 0.0;
    for cf in overnight_leg {
        let coupon = cf.as_coupon().unwrap();
        overnight_npv += cf.amount(september_2025()).unwrap() * discount(cf.date());
        annuity += coupon.nominal() * coupon.accrual_period() * discount(cf.date());
    }
    let expected =
        (100.0 * discount(expected_initial) - 100.0 * discount(expected_final) - overnight_npv)
            / annuity;
    let calculated = helper.implied_quote(discount_curve.as_ref()).unwrap();
    assert!((calculated - expected).abs() < 1.0e-13);
}

/// `testSameDayOvernightPillar`.
#[test]
fn same_day_overnight_pillar() {
    let today = Date::new(15, Month::July, 2026).unwrap();
    let index = Aonia::with_forwarding(Some(flat_curve(today, 0.04))).into_overnight();
    let margin = 0.0004;
    let terms = OvernightFundingTerms {
        telescopic_value_dates: true,
        ..OvernightFundingTerms::new(
            FundingPeriod::Tenor {
                tenor: Period::new(1, TimeUnit::Days),
                settlement_days: 0,
            },
            Australia::default().into(),
            FOLLOWING,
            false,
            months(12),
            Actual365Fixed::new().into(),
        )
    };
    let helper = OvernightIndexedFundingRateHelper::new(
        Arc::new(SimpleQuote::new(margin)),
        &Arc::new(index),
        &terms,
        today,
    );
    let helpers = [Arc::new(helper.unwrap())];
    assert_eq!(
        helpers[0].pillar_date(),
        Date::new(16, Month::July, 2026).unwrap()
    );
    let curve = bootstrap(today, &helpers);
    let implied = helpers[0].implied_quote(curve.as_ref()).unwrap();
    assert!((implied - margin).abs() < 1.0e-11);
}

/// Not in QuantLib's suite: the pillar choices.
#[test]
fn pillar_choices() {
    let index = sofr(0.04);
    let with_pillar = |pillar, custom_pillar_date| {
        let terms = OvernightFundingTerms {
            pillar,
            custom_pillar_date,
            ..dated_terms()
        };
        helper(0.003, &index, &terms)
    };
    let maturity = with_pillar(PillarChoice::MaturityDate, None).unwrap();
    assert_eq!(maturity.pillar_date(), maturity.maturity_date());
    let start = maturity.earliest_date();
    let last = maturity.latest_relevant_date();
    for date in [start, last] {
        let helper = with_pillar(PillarChoice::CustomDate, Some(date)).unwrap();
        assert_eq!(helper.pillar_date(), date);
        assert_eq!(helper.latest_relevant_date(), last);
    }
    for date in [None, Some(start - 1), Some(last + 1)] {
        assert!(with_pillar(PillarChoice::CustomDate, date).is_err());
    }
}

/// Not in QuantLib's suite: rejected arguments.
#[test]
fn bad_terms_are_rejected() {
    let index = sofr(0.04);
    let start = Date::new(2, Month::October, 2025).unwrap();
    let no_curve = Arc::new(Sofr::new().into_overnight());
    assert!(helper(0.003, &no_curve, &dated_terms()).is_err());
    let no_payment_tenor = OvernightFundingTerms {
        payment_tenor: months(0),
        ..dated_terms()
    };
    assert!(helper(0.003, &index, &no_payment_tenor).is_err());
    let empty = us_terms(FundingPeriod::Dates { start, end: start });
    assert!(helper(0.003, &index, &empty).is_err());
}
