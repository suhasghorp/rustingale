//! Integration tests for `PiecewiseYieldCurve`, `PiecewiseSpreadYieldCurve`,
//! `IterativeBootstrap`, `LocalBootstrap`, `GlobalBootstrap`, and `MultiCurve`,
//! ported from `reference/QuantLib/test-suite/piecewiseyieldcurve.cpp`.
//!
//! Note: `testLogCubicDiscountConsistency` and `testSplineForwardConsistency`
//! are commented out in QuantLib C++ as unstable and are omitted here too.

use rustingale_cashflows::{
    AverageBMALeg, BlackIborCouponPricer, CashFlows, FloatingRateCoupon, FloatingRateCouponPricer,
    IborCoupon, IborLeg, Leg, set_coupon_pricer,
};
use rustingale_core::{
    Compounding, DiscountFactor, Integer, Natural, Quote, Rate, Real, Result, SimpleQuote,
};
use rustingale_currencies::{Currency, MXNCurrency};
use rustingale_engines::{
    BMASwapRateHelper, DepositRateHelper, DiscountingBondEngine, FraHelperOptions, FraRateHelper,
    FraStart, FuturesConvAdjustmentQuote, FuturesRateHelper, FxSwapRateHelper, FxSwapTenor,
    OisRateHelper, OisRateHelperTerms, SwapRateHelper, SwapRateHelperTerms, fixed_rate_bond_helper,
};
use rustingale_indexes::{
    BMAIndex, Estr, Euribor, Euribor1M, Euribor3M, Euribor6M, FixingHistory, IborIndex, Index,
    InterestRateIndex, JPYLibor, USDLibor,
};
use rustingale_instruments::{
    BondPriceType, FixedRateBond, FixedRateBondTerms, FuturesType, PricingEngine,
};
use rustingale_math::array::Array;
use rustingale_math::interpolations::{
    BackwardFlat, BoundaryCondition, ConvexMonotone, Cubic, DerivativeApprox, Extrapolator,
    ForwardFlat, Interpolator, Linear, LogCubic, LogLinear,
};
use rustingale_termstructures::TermStructure;
use rustingale_termstructures::bootstrap::{
    BootstrapHelper, BootstrapQuote, GlobalBootstrap, IterativeBootstrap, LocalBootstrap,
    SimpleQuoteVariables,
};
use rustingale_termstructures::yields::{
    DiscountCurve, FlatForward, MultiCurve, MultiCurveBootstrappedSpec, PiecewiseSpreadYieldCurve,
    PiecewiseYieldCurve, RelinkableYieldTermStructure, SpreadDiscountCurve, YieldBootstrapSolver,
    YieldBootstrapTrait, YieldTermStructure, ZeroSpreadedTermStructure,
};
use rustingale_termstructures::{
    ConstantOptionletVolatility, OptionletVolatilityStructure, VolatilityType,
};
use rustingale_time::calendars::{
    Canada, Japan, JointCalendar, JointCalendarRule, Mexico, Target, UnitedStates,
    UnitedStatesMarket, WeekendsOnly,
};
use rustingale_time::daycounters::{
    Actual360, Actual365Fixed, Actual365FixedConvention, ActualActual, ActualActualConvention,
    Thirty360, Thirty360Convention,
};
use rustingale_time::{
    Asx, BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, Imm,
    MakeSchedule, Month, Period, Schedule, TimeUnit,
};
use std::sync::Arc;

fn simple_quote(value: Real) -> Arc<dyn Quote> {
    Arc::new(SimpleQuote::new(value))
}

#[derive(Clone, Copy)]
struct Datum {
    n: Integer,
    units: TimeUnit,
    rate: Rate,
}

#[derive(Clone, Copy)]
struct BondDatum {
    n: Integer,
    units: TimeUnit,
    length: Integer,
    frequency: Frequency,
    coupon: Rate,
    price: Real,
}

const DEPOSIT_DATA: [Datum; 6] = [
    Datum {
        n: 1,
        units: TimeUnit::Weeks,
        rate: 4.559,
    },
    Datum {
        n: 1,
        units: TimeUnit::Months,
        rate: 4.581,
    },
    Datum {
        n: 2,
        units: TimeUnit::Months,
        rate: 4.573,
    },
    Datum {
        n: 3,
        units: TimeUnit::Months,
        rate: 4.557,
    },
    Datum {
        n: 6,
        units: TimeUnit::Months,
        rate: 4.496,
    },
    Datum {
        n: 9,
        units: TimeUnit::Months,
        rate: 4.490,
    },
];

const FRA_DATA: [Datum; 5] = [
    Datum {
        n: 1,
        units: TimeUnit::Months,
        rate: 4.581,
    },
    Datum {
        n: 2,
        units: TimeUnit::Months,
        rate: 4.573,
    },
    Datum {
        n: 3,
        units: TimeUnit::Months,
        rate: 4.557,
    },
    Datum {
        n: 6,
        units: TimeUnit::Months,
        rate: 4.496,
    },
    Datum {
        n: 9,
        units: TimeUnit::Months,
        rate: 4.490,
    },
];

const IMM_FUT_DATA: [Datum; 3] = [
    Datum {
        n: 1,
        units: TimeUnit::Months,
        rate: 4.581,
    },
    Datum {
        n: 2,
        units: TimeUnit::Months,
        rate: 4.573,
    },
    Datum {
        n: 3,
        units: TimeUnit::Months,
        rate: 4.557,
    },
];

const ASX_FUT_DATA: [Datum; 3] = [
    Datum {
        n: 1,
        units: TimeUnit::Months,
        rate: 4.581,
    },
    Datum {
        n: 2,
        units: TimeUnit::Months,
        rate: 4.573,
    },
    Datum {
        n: 3,
        units: TimeUnit::Months,
        rate: 4.557,
    },
];

const SWAP_DATA: [Datum; 15] = [
    Datum {
        n: 1,
        units: TimeUnit::Years,
        rate: 4.54,
    },
    Datum {
        n: 2,
        units: TimeUnit::Years,
        rate: 4.63,
    },
    Datum {
        n: 3,
        units: TimeUnit::Years,
        rate: 4.75,
    },
    Datum {
        n: 4,
        units: TimeUnit::Years,
        rate: 4.86,
    },
    Datum {
        n: 5,
        units: TimeUnit::Years,
        rate: 4.99,
    },
    Datum {
        n: 6,
        units: TimeUnit::Years,
        rate: 5.11,
    },
    Datum {
        n: 7,
        units: TimeUnit::Years,
        rate: 5.23,
    },
    Datum {
        n: 8,
        units: TimeUnit::Years,
        rate: 5.33,
    },
    Datum {
        n: 9,
        units: TimeUnit::Years,
        rate: 5.41,
    },
    Datum {
        n: 10,
        units: TimeUnit::Years,
        rate: 5.47,
    },
    Datum {
        n: 12,
        units: TimeUnit::Years,
        rate: 5.60,
    },
    Datum {
        n: 15,
        units: TimeUnit::Years,
        rate: 5.75,
    },
    Datum {
        n: 20,
        units: TimeUnit::Years,
        rate: 5.89,
    },
    Datum {
        n: 25,
        units: TimeUnit::Years,
        rate: 5.95,
    },
    Datum {
        n: 30,
        units: TimeUnit::Years,
        rate: 5.96,
    },
];

const BOND_DATA: [BondDatum; 5] = [
    BondDatum {
        n: 6,
        units: TimeUnit::Months,
        length: 5,
        frequency: Frequency::Semiannual,
        coupon: 4.75,
        price: 101.320,
    },
    BondDatum {
        n: 1,
        units: TimeUnit::Years,
        length: 3,
        frequency: Frequency::Semiannual,
        coupon: 2.75,
        price: 100.590,
    },
    BondDatum {
        n: 2,
        units: TimeUnit::Years,
        length: 5,
        frequency: Frequency::Semiannual,
        coupon: 5.00,
        price: 105.650,
    },
    BondDatum {
        n: 5,
        units: TimeUnit::Years,
        length: 11,
        frequency: Frequency::Semiannual,
        coupon: 5.50,
        price: 113.610,
    },
    BondDatum {
        n: 10,
        units: TimeUnit::Years,
        length: 11,
        frequency: Frequency::Semiannual,
        coupon: 3.75,
        price: 104.070,
    },
];

const BMA_DATA: [Datum; 10] = [
    Datum {
        n: 1,
        units: TimeUnit::Years,
        rate: 67.56,
    },
    Datum {
        n: 2,
        units: TimeUnit::Years,
        rate: 68.00,
    },
    Datum {
        n: 3,
        units: TimeUnit::Years,
        rate: 68.25,
    },
    Datum {
        n: 4,
        units: TimeUnit::Years,
        rate: 68.50,
    },
    Datum {
        n: 5,
        units: TimeUnit::Years,
        rate: 68.81,
    },
    Datum {
        n: 7,
        units: TimeUnit::Years,
        rate: 69.50,
    },
    Datum {
        n: 10,
        units: TimeUnit::Years,
        rate: 70.44,
    },
    Datum {
        n: 15,
        units: TimeUnit::Years,
        rate: 71.69,
    },
    Datum {
        n: 20,
        units: TimeUnit::Years,
        rate: 72.69,
    },
    Datum {
        n: 30,
        units: TimeUnit::Years,
        rate: 73.81,
    },
];

#[expect(clippy::too_many_arguments)]
fn make_swap_helper(
    quote: Arc<dyn Quote>,
    eval_date: Date,
    tenor: Period,
    calendar: Calendar,
    fixed_freq: Frequency,
    fixed_conv: BusinessDayConvention,
    fixed_dc: DayCounter,
    index: Arc<IborIndex>,
) -> Arc<dyn BootstrapHelper<dyn YieldTermStructure>> {
    Arc::new(
        SwapRateHelper::new(
            quote,
            index,
            SwapRateHelperTerms::tenor(tenor, calendar, fixed_freq, fixed_conv, fixed_dc),
            eval_date,
        )
        .unwrap(),
    )
}

#[expect(clippy::too_many_arguments)]
fn vanilla_swap_fair_rate(
    eval_date: Date,
    effective: Date,
    tenor: Period,
    fixed_calendar: Calendar,
    fixed_freq: Frequency,
    fixed_conv: BusinessDayConvention,
    fixed_dc: &DayCounter,
    float_calendar: Calendar,
    index: Arc<IborIndex>,
    disc_curve: &dyn YieldTermStructure,
) -> Result<Rate> {
    let termination = effective.checked_add_period(tenor)?;
    vanilla_swap_fair_rate_dates(
        eval_date,
        effective,
        termination,
        fixed_calendar,
        fixed_freq,
        fixed_conv,
        fixed_dc,
        float_calendar,
        index,
        disc_curve,
    )
}

#[expect(clippy::too_many_arguments)]
#[expect(clippy::needless_pass_by_value)]
fn vanilla_swap_fair_rate_dates(
    eval_date: Date,
    effective: Date,
    termination: Date,
    fixed_calendar: Calendar,
    fixed_freq: Frequency,
    fixed_conv: BusinessDayConvention,
    fixed_dc: &DayCounter,
    float_calendar: Calendar,
    index: Arc<IborIndex>,
    disc_curve: &dyn YieldTermStructure,
) -> Result<Rate> {
    let fixed_sched = MakeSchedule::new()
        .from(effective)
        .to(termination)
        .with_tenor(Period::from_frequency(fixed_freq)?)
        .with_calendar(fixed_calendar.clone())
        .with_convention(fixed_conv)
        .with_termination_date_convention(fixed_conv)
        .backwards()
        .build()?;
    let float_sched = MakeSchedule::new()
        .from(effective)
        .to(termination)
        .with_tenor(index.tenor())
        .with_calendar(float_calendar)
        .with_convention(index.business_day_convention())
        .with_termination_date_convention(index.business_day_convention())
        .end_of_month(index.end_of_month())
        .backwards()
        .build()?;

    let fixed_leg = rustingale_cashflows::FixedRateLeg::new(fixed_sched)
        .with_notional(1.0)
        .with_coupon_rate(
            0.0,
            fixed_dc.clone(),
            Compounding::Simple,
            Frequency::Annual,
        )?
        .with_payment_adjustment(index.business_day_convention())
        .with_payment_calendar(fixed_calendar)
        .build()?;
    let float_leg = IborLeg::new(float_sched, index.clone())
        .with_notional(1.0)
        .with_payment_adjustment(index.business_day_convention())
        .with_indexed_coupons(Some(false))
        .build()?;

    let float_npv = CashFlows::npv(&float_leg, disc_curve, false, None, None, eval_date)?;
    let fixed_bps = CashFlows::bps(&fixed_leg, disc_curve, false, None, None, eval_date)?;
    Ok(float_npv / (fixed_bps / 1.0e-4))
}

struct CommonVars {
    calendar: Calendar,
    settlement_days: Natural,
    today: Date,
    settlement: Date,
    fixed_leg_convention: BusinessDayConvention,
    fixed_leg_frequency: Frequency,
    fixed_leg_day_counter: DayCounter,
    bma_frequency: Frequency,
    bma_convention: BusinessDayConvention,
    bma_day_counter: DayCounter,
    rates: Vec<Arc<BootstrapQuote>>,
    fra_rates: Vec<Arc<BootstrapQuote>>,
    imm_fut_prices: Vec<Arc<BootstrapQuote>>,
    _asx_fut_prices: Vec<Arc<BootstrapQuote>>,
    _prices: Vec<Arc<BootstrapQuote>>,
    fractions: Vec<Arc<BootstrapQuote>>,
    instruments: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>>,
    imm_fut_helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>>,
    asx_fut_helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>>,
    bond_helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>>,
    bonds: Vec<FixedRateBond>,
}

impl CommonVars {
    #[expect(clippy::too_many_lines)]
    fn new(evaluation_date: Option<Date>) -> Self {
        let calendar = Calendar::new(Target::new());
        let settlement_days = 2;
        let default_today = Date::from_ymd(2023, Month::May, 15).unwrap();
        let today = calendar.adjust(
            evaluation_date.unwrap_or(default_today),
            BusinessDayConvention::Following,
        );
        let settlement = calendar
            .advance(
                today,
                settlement_days as Integer,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        let fixed_leg_convention = BusinessDayConvention::Unadjusted;
        let fixed_leg_frequency = Frequency::Annual;
        let fixed_leg_day_counter = DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis));
        let bond_settlement_days = 3;
        let bond_day_counter = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
        let bond_convention = BusinessDayConvention::Following;
        let bond_redemption = 100.0;
        let bma_frequency = Frequency::Quarterly;
        let bma_convention = BusinessDayConvention::Following;
        let bma_day_counter = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));

        let mut rates = Vec::with_capacity(DEPOSIT_DATA.len() + SWAP_DATA.len());
        for d in DEPOSIT_DATA {
            rates.push(Arc::new(BootstrapQuote::new(d.rate / 100.0)));
        }
        for d in SWAP_DATA {
            rates.push(Arc::new(BootstrapQuote::new(d.rate / 100.0)));
        }
        let fra_rates: Vec<Arc<BootstrapQuote>> = FRA_DATA
            .iter()
            .map(|d| Arc::new(BootstrapQuote::new(d.rate / 100.0)))
            .collect();
        let prices: Vec<Arc<BootstrapQuote>> = BOND_DATA
            .iter()
            .map(|d| Arc::new(BootstrapQuote::new(d.price)))
            .collect();
        let imm_fut_prices: Vec<Arc<BootstrapQuote>> = IMM_FUT_DATA
            .iter()
            .map(|d| Arc::new(BootstrapQuote::new(100.0 - d.rate)))
            .collect();
        let asx_fut_prices: Vec<Arc<BootstrapQuote>> = ASX_FUT_DATA
            .iter()
            .map(|d| Arc::new(BootstrapQuote::new(100.0 - d.rate)))
            .collect();
        let fractions: Vec<Arc<BootstrapQuote>> = BMA_DATA
            .iter()
            .map(|d| Arc::new(BootstrapQuote::new(d.rate / 100.0)))
            .collect();

        let euribor6m = Arc::new(Euribor6M::new().into_ibor());
        let mut instruments: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> =
            Vec::with_capacity(DEPOSIT_DATA.len() + SWAP_DATA.len());
        for (i, d) in DEPOSIT_DATA.iter().enumerate() {
            let idx = Euribor::new(Period::new(d.n, d.units)).unwrap().into_ibor();
            instruments.push(Arc::new(
                DepositRateHelper::from_index(rates[i].clone(), &idx, today).unwrap(),
            ));
        }
        for (i, d) in SWAP_DATA.iter().enumerate() {
            instruments.push(make_swap_helper(
                rates[i + DEPOSIT_DATA.len()].clone(),
                today,
                Period::new(d.n, d.units),
                calendar.clone(),
                fixed_leg_frequency,
                fixed_leg_convention,
                fixed_leg_day_counter.clone(),
                euribor6m.clone(),
            ));
        }

        let euribor3m = Euribor3M::new().into_ibor();
        let mut imm_date = today;
        let mut imm_fut_helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> =
            Vec::with_capacity(IMM_FUT_DATA.len());
        for q in &imm_fut_prices {
            imm_date = Imm::next_date(imm_date, false).unwrap();
            if euribor3m.fixing_date(imm_date).unwrap() < today {
                imm_date = Imm::next_date(imm_date, false).unwrap();
            }
            imm_fut_helpers.push(Arc::new(
                FuturesRateHelper::from_index(
                    q.clone(),
                    imm_date,
                    &euribor3m,
                    None,
                    FuturesType::Imm,
                )
                .unwrap(),
            ));
        }

        let mut asx_date = today;
        let mut asx_fut_helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = Vec::new();
        for q in &asx_fut_prices {
            asx_date = Asx::next_date(asx_date, false).unwrap();
            if euribor3m.fixing_date(asx_date).unwrap() < today {
                asx_date = Asx::next_date(asx_date, false).unwrap();
            }
            if euribor3m.fixing_calendar().is_business_day(asx_date) {
                asx_fut_helpers.push(Arc::new(
                    FuturesRateHelper::from_index(
                        q.clone(),
                        asx_date,
                        &euribor3m,
                        None,
                        FuturesType::Asx,
                    )
                    .unwrap(),
                ));
            }
        }

        let mut bond_helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> =
            Vec::with_capacity(BOND_DATA.len());
        let mut bonds = Vec::with_capacity(BOND_DATA.len());
        for (i, b) in BOND_DATA.iter().enumerate() {
            let maturity = calendar
                .advance(today, b.n, b.units, BusinessDayConvention::Following, false)
                .unwrap();
            let issue = calendar
                .advance(
                    maturity,
                    -b.length,
                    TimeUnit::Years,
                    BusinessDayConvention::Following,
                    false,
                )
                .unwrap();
            let sched = Schedule::new(
                issue,
                maturity,
                Period::from_frequency(b.frequency).unwrap(),
                calendar.clone(),
                bond_convention,
                bond_convention,
                DateGenerationRule::Backward,
                false,
                None,
                None,
            )
            .unwrap();
            let terms = FixedRateBondTerms {
                payment_convention: bond_convention,
                redemption: bond_redemption,
                issue_date: Some(issue),
                ..FixedRateBondTerms::new(
                    bond_settlement_days,
                    bond_redemption,
                    sched,
                    vec![b.coupon / 100.0],
                    bond_day_counter.clone(),
                )
            };
            bonds.push(FixedRateBond::new(terms.clone()).unwrap());
            bond_helpers.push(Arc::new(
                fixed_rate_bond_helper(prices[i].clone(), terms, BondPriceType::Clean, today)
                    .unwrap(),
            ));
        }

        Self {
            calendar,
            settlement_days,
            today,
            settlement,
            fixed_leg_convention,
            fixed_leg_frequency,
            fixed_leg_day_counter,
            bma_frequency,
            bma_convention,
            bma_day_counter,
            rates,
            fra_rates,
            imm_fut_prices,
            _asx_fut_prices: asx_fut_prices,
            _prices: prices,
            fractions,
            instruments,
            imm_fut_helpers,
            asx_fut_helpers,
            bond_helpers,
            bonds,
        }
    }

    fn fra_helpers(
        &self,
        use_indexed_fra: bool,
    ) -> Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> {
        let euribor3m = Euribor3M::new().into_ibor();
        FRA_DATA
            .iter()
            .enumerate()
            .map(|(i, d)| {
                Arc::new(
                    FraRateHelper::from_months(
                        self.fra_rates[i].clone(),
                        d.n as Natural,
                        (d.n + 3) as Natural,
                        euribor3m.fixing_days(),
                        euribor3m.fixing_calendar(),
                        euribor3m.business_day_convention(),
                        euribor3m.end_of_month(),
                        euribor3m.day_counter().clone(),
                        FraHelperOptions {
                            use_indexed_coupon: use_indexed_fra,
                            ..FraHelperOptions::default()
                        },
                        self.today,
                    )
                    .unwrap(),
                ) as Arc<dyn BootstrapHelper<dyn YieldTermStructure>>
            })
            .collect()
    }
}

#[expect(clippy::too_many_lines)]
fn test_curve_consistency<I: Interpolator + Clone + 'static>(
    vars: &CommonVars,
    trait_kind: YieldBootstrapTrait,
    interpolator: I,
    solver: YieldBootstrapSolver,
    tolerance: Real,
) {
    let dc = DayCounter::new(Actual360::new());

    // 1. Deposits + Swaps
    let ts: Arc<dyn YieldTermStructure> = Arc::new(
        PiecewiseYieldCurve::from_reference_date(
            vars.settlement,
            vars.instruments.clone(),
            dc.clone(),
            Vec::new(),
            Vec::new(),
            interpolator.clone(),
            trait_kind,
            solver.clone(),
        )
        .unwrap(),
    );

    for d in DEPOSIT_DATA {
        let idx = Euribor::with_forwarding(Period::new(d.n, d.units), Some(ts.clone()))
            .unwrap()
            .into_ibor();
        let expected = d.rate / 100.0;
        let estimated = idx.fixing(vars.today, vars.today, false).unwrap();
        assert!(
            (expected - estimated).abs() <= tolerance,
            "{} deposit: estimated={estimated}, expected={expected}",
            d.n
        );
    }

    let euribor6m = Arc::new(Euribor6M::with_forwarding(Some(ts.clone())).into_ibor());
    for d in SWAP_DATA {
        let estimated = vanilla_swap_fair_rate(
            vars.today,
            vars.settlement,
            Period::new(d.n, d.units),
            vars.calendar.clone(),
            vars.fixed_leg_frequency,
            vars.fixed_leg_convention,
            &vars.fixed_leg_day_counter,
            vars.calendar.clone(),
            euribor6m.clone(),
            &*ts,
        )
        .unwrap();
        let expected = d.rate / 100.0;
        assert!(
            (expected - estimated).abs() <= tolerance,
            "{}Y swap: estimated={estimated}, expected={expected}",
            d.n
        );
    }

    // 2. Bonds
    let bond_ts: Arc<dyn YieldTermStructure> = Arc::new(
        PiecewiseYieldCurve::from_reference_date(
            vars.settlement,
            vars.bond_helpers.clone(),
            dc.clone(),
            Vec::new(),
            Vec::new(),
            interpolator.clone(),
            trait_kind,
            solver.clone(),
        )
        .unwrap(),
    );
    let engine = DiscountingBondEngine::new(bond_ts, vars.today);
    for (i, b) in BOND_DATA.iter().enumerate() {
        let bond = vars.bonds[i].bond();
        let results = engine.calculate(bond).unwrap();
        let estimated = bond.clean_price(&results, vars.today).unwrap();
        assert!(
            (b.price - estimated).abs() <= tolerance,
            "bond {}: estimated={estimated}, expected={}",
            i + 1,
            b.price
        );
    }

    // 3. Indexed FRA
    let euribor3m_base = Euribor3M::new().into_ibor();
    let fra_indexed_ts: Arc<dyn YieldTermStructure> = Arc::new(
        PiecewiseYieldCurve::from_reference_date(
            vars.settlement,
            vars.fra_helpers(true),
            dc.clone(),
            Vec::new(),
            Vec::new(),
            interpolator.clone(),
            trait_kind,
            solver.clone(),
        )
        .unwrap(),
    );
    for d in FRA_DATA {
        let start = vars
            .calendar
            .advance(
                vars.settlement,
                d.n,
                d.units,
                euribor3m_base.business_day_convention(),
                euribor3m_base.end_of_month(),
            )
            .unwrap();
        let fixing = euribor3m_base.fixing_date(start).unwrap();
        let val_d = euribor3m_base.value_date(fixing).unwrap();
        let mat_d = euribor3m_base.maturity_date(val_d).unwrap();
        let t = euribor3m_base.day_counter().year_fraction(val_d, mat_d);
        let estimated = (fra_indexed_ts.discount(val_d, false).unwrap()
            / fra_indexed_ts.discount(mat_d, false).unwrap()
            - 1.0)
            / t;
        let expected = d.rate / 100.0;
        assert!(
            (expected - estimated).abs() <= tolerance,
            "FRA (indexed) {}M: estimated={estimated}, expected={expected}",
            d.n
        );
    }

    // 4. At-par FRA
    let fra_par_ts: Arc<dyn YieldTermStructure> = Arc::new(
        PiecewiseYieldCurve::from_reference_date(
            vars.settlement,
            vars.fra_helpers(false),
            dc.clone(),
            Vec::new(),
            Vec::new(),
            interpolator.clone(),
            trait_kind,
            solver.clone(),
        )
        .unwrap(),
    );
    for d in FRA_DATA {
        let start = vars
            .calendar
            .advance(
                vars.settlement,
                d.n,
                d.units,
                euribor3m_base.business_day_convention(),
                euribor3m_base.end_of_month(),
            )
            .unwrap();
        let end = vars
            .calendar
            .advance(
                vars.settlement,
                3 + d.n,
                TimeUnit::Months,
                euribor3m_base.business_day_convention(),
                euribor3m_base.end_of_month(),
            )
            .unwrap();
        let t = euribor3m_base.day_counter().year_fraction(start, end);
        let estimated = (fra_par_ts.discount(start, false).unwrap()
            / fra_par_ts.discount(end, false).unwrap()
            - 1.0)
            / t;
        let expected = d.rate / 100.0;
        assert!(
            (expected - estimated).abs() <= tolerance,
            "FRA (at par) {}M: estimated={estimated}, expected={expected}",
            d.n
        );
    }

    // 5. IMM Futures
    let imm_ts: Arc<dyn YieldTermStructure> = Arc::new(
        PiecewiseYieldCurve::from_reference_date(
            vars.settlement,
            vars.imm_fut_helpers.clone(),
            dc.clone(),
            Vec::new(),
            Vec::new(),
            interpolator.clone(),
            trait_kind,
            solver.clone(),
        )
        .unwrap(),
    );
    let mut imm_start = vars.today;
    for d in IMM_FUT_DATA {
        imm_start = Imm::next_date(imm_start, false).unwrap();
        if euribor3m_base.fixing_date(imm_start).unwrap() < vars.today {
            imm_start = Imm::next_date(imm_start, false).unwrap();
        }
        let end = euribor3m_base.maturity_date(imm_start).unwrap();
        let t = euribor3m_base.day_counter().year_fraction(imm_start, end);
        let estimated = (imm_ts.discount(imm_start, false).unwrap()
            / imm_ts.discount(end, false).unwrap()
            - 1.0)
            / t;
        let expected = d.rate / 100.0;
        assert!(
            (expected - estimated).abs() <= tolerance,
            "IMM future: estimated={estimated}, expected={expected}"
        );
    }

    // 6. ASX Futures
    let asx_ts: Arc<dyn YieldTermStructure> = Arc::new(
        PiecewiseYieldCurve::from_reference_date(
            vars.settlement,
            vars.asx_fut_helpers.clone(),
            dc,
            Vec::new(),
            Vec::new(),
            interpolator,
            trait_kind,
            solver,
        )
        .unwrap(),
    );
    let mut asx_start = vars.today;
    for d in ASX_FUT_DATA {
        asx_start = Asx::next_date(asx_start, false).unwrap();
        if euribor3m_base.fixing_date(asx_start).unwrap() < vars.today {
            asx_start = Asx::next_date(asx_start, false).unwrap();
        }
        if euribor3m_base.fixing_calendar().is_holiday(asx_start) {
            continue;
        }
        let end = euribor3m_base.maturity_date(asx_start).unwrap();
        let t = euribor3m_base.day_counter().year_fraction(asx_start, end);
        let estimated = (asx_ts.discount(asx_start, false).unwrap()
            / asx_ts.discount(end, false).unwrap()
            - 1.0)
            / t;
        let expected = d.rate / 100.0;
        assert!(
            (expected - estimated).abs() <= tolerance,
            "ASX future: estimated={estimated}, expected={expected}"
        );
    }
}

fn test_bma_curve_consistency<I: Interpolator + Clone + 'static>(
    vars: &CommonVars,
    trait_kind: YieldBootstrapTrait,
    interpolator: I,
    solver: YieldBootstrapSolver,
    tolerance: Real,
) {
    let bma_cal = JointCalendar::new(
        vec![
            BMAIndex::default().fixing_calendar(),
            USDLibor::new(Period::new(3, TimeUnit::Months))
                .unwrap()
                .fixing_calendar(),
        ],
        JointCalendarRule::JoinHolidays,
    )
    .into();
    let cal: Calendar = bma_cal;
    let today = cal.adjust(vars.today, BusinessDayConvention::Following);
    let settlement = cal
        .advance(
            today,
            vars.settlement_days as Integer,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();

    let risk_free: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::continuous(settlement, 0.04, DayCounter::new(Actual360::new())).unwrap(),
    );
    let history = FixingHistory::new();
    let bma_base = BMAIndex::new(None).with_fixing_history(history.clone());
    let w = today.weekday().number();
    let last_wed = if w >= 4 {
        today.checked_add_days(-(w - 4)).unwrap()
    } else {
        today.checked_add_days(4 - w - 7).unwrap()
    };
    let last_fixing = bma_base
        .fixing_calendar()
        .adjust(last_wed, BusinessDayConvention::Following);
    history
        .add_fixing(
            &bma_base.name(),
            last_fixing,
            0.03,
            |d| bma_base.is_valid_fixing_date(d),
            true,
        )
        .unwrap();

    let bma_index = Arc::new(bma_base);
    let libor_index = Arc::new(
        USDLibor::with_forwarding(Period::new(3, TimeUnit::Months), Some(risk_free.clone()))
            .unwrap()
            .into_ibor(),
    );

    let bma_helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = BMA_DATA
        .iter()
        .enumerate()
        .map(|(i, d)| {
            Arc::new(
                BMASwapRateHelper::new(
                    vars.fractions[i].clone(),
                    Period::new(d.n, d.units),
                    vars.settlement_days,
                    &cal,
                    Period::from_frequency(vars.bma_frequency).unwrap(),
                    vars.bma_convention,
                    vars.bma_day_counter.clone(),
                    bma_index.clone(),
                    libor_index.clone(),
                    today,
                )
                .unwrap(),
            ) as Arc<dyn BootstrapHelper<dyn YieldTermStructure>>
        })
        .collect();

    let bma_ts: Arc<dyn YieldTermStructure> = Arc::new(
        PiecewiseYieldCurve::from_reference_date(
            today,
            bma_helpers.clone(),
            DayCounter::new(Actual360::new()),
            Vec::new(),
            Vec::new(),
            interpolator,
            trait_kind,
            solver,
        )
        .unwrap(),
    );

    for (i, d) in BMA_DATA.iter().enumerate() {
        let expected = d.rate / 100.0;
        let estimated = bma_helpers[i].implied_quote(&*bma_ts).unwrap();
        assert!(
            (expected - estimated).abs() <= tolerance,
            "{}Y BMA swap: estimated={estimated}, expected={expected}",
            d.n
        );
    }
    let _ = history;
    let _ = risk_free;
}

#[test]
fn test_log_linear_discount_consistency() {
    let vars = CommonVars::new(None);
    let solver = YieldBootstrapSolver::Iterative(IterativeBootstrap::default());
    test_curve_consistency(
        &vars,
        YieldBootstrapTrait::Discount,
        LogLinear,
        solver.clone(),
        1.0e-9,
    );
    test_bma_curve_consistency(
        &vars,
        YieldBootstrapTrait::Discount,
        LogLinear,
        solver,
        1.0e-9,
    );
}

#[test]
fn test_linear_discount_consistency() {
    let vars = CommonVars::new(None);
    let solver = YieldBootstrapSolver::Iterative(IterativeBootstrap::default());
    test_curve_consistency(
        &vars,
        YieldBootstrapTrait::Discount,
        Linear,
        solver.clone(),
        1.0e-9,
    );
    test_bma_curve_consistency(&vars, YieldBootstrapTrait::Discount, Linear, solver, 1.0e-9);
}

#[test]
fn test_linear_zero_consistency() {
    let vars = CommonVars::new(None);
    let solver = YieldBootstrapSolver::Iterative(IterativeBootstrap::default());
    test_curve_consistency(
        &vars,
        YieldBootstrapTrait::ZeroYield,
        Linear,
        solver.clone(),
        1.0e-9,
    );
    test_bma_curve_consistency(
        &vars,
        YieldBootstrapTrait::ZeroYield,
        Linear,
        solver,
        1.0e-9,
    );
}

#[test]
fn test_spline_zero_consistency() {
    let vars = CommonVars::new(None);
    let solver = YieldBootstrapSolver::Iterative(IterativeBootstrap::default());
    let cubic = Cubic::new(
        DerivativeApprox::Spline,
        true,
        BoundaryCondition::SecondDerivative,
        0.0,
        BoundaryCondition::SecondDerivative,
        0.0,
    );
    test_curve_consistency(
        &vars,
        YieldBootstrapTrait::ZeroYield,
        cubic,
        solver.clone(),
        1.0e-9,
    );
    test_bma_curve_consistency(&vars, YieldBootstrapTrait::ZeroYield, cubic, solver, 1.0e-9);
}

#[test]
fn test_linear_forward_consistency() {
    let vars = CommonVars::new(None);
    let solver = YieldBootstrapSolver::Iterative(IterativeBootstrap::default());
    test_curve_consistency(
        &vars,
        YieldBootstrapTrait::ForwardRate,
        Linear,
        solver.clone(),
        1.0e-9,
    );
    test_bma_curve_consistency(
        &vars,
        YieldBootstrapTrait::ForwardRate,
        Linear,
        solver,
        1.0e-9,
    );
}

#[test]
fn test_flat_forward_consistency() {
    let vars = CommonVars::new(None);
    let solver = YieldBootstrapSolver::Iterative(IterativeBootstrap::default());
    test_curve_consistency(
        &vars,
        YieldBootstrapTrait::ForwardRate,
        BackwardFlat,
        solver.clone(),
        1.0e-9,
    );
    test_bma_curve_consistency(
        &vars,
        YieldBootstrapTrait::ForwardRate,
        BackwardFlat,
        solver,
        1.0e-9,
    );
}

#[test]
fn test_convex_monotone_forward_consistency() {
    let vars = CommonVars::new(None);
    let solver = YieldBootstrapSolver::Iterative(IterativeBootstrap::default());
    test_curve_consistency(
        &vars,
        YieldBootstrapTrait::ForwardRate,
        ConvexMonotone::default(),
        solver.clone(),
        1.0e-9,
    );
    test_bma_curve_consistency(
        &vars,
        YieldBootstrapTrait::ForwardRate,
        ConvexMonotone::default(),
        solver,
        1.0e-9,
    );
}

#[test]
fn test_local_bootstrap_consistency() {
    let vars = CommonVars::new(None);
    let solver = YieldBootstrapSolver::Local(LocalBootstrap::default());
    test_curve_consistency(
        &vars,
        YieldBootstrapTrait::ForwardRate,
        ConvexMonotone::default(),
        solver.clone(),
        1.0e-6,
    );
    test_bma_curve_consistency(
        &vars,
        YieldBootstrapTrait::ForwardRate,
        ConvexMonotone::default(),
        solver,
        1.0e-7,
    );
}

#[test]
fn test_par_fra_regression() {
    let vars = CommonVars::new(Some(Date::from_ymd(2023, Month::February, 23).unwrap()));
    let euribor3m = Euribor3M::new().into_ibor();
    let ts: Arc<dyn YieldTermStructure> = Arc::new(
        PiecewiseYieldCurve::from_reference_date(
            vars.settlement,
            vars.fra_helpers(false),
            DayCounter::new(Actual360::new()),
            Vec::new(),
            Vec::new(),
            Linear,
            YieldBootstrapTrait::ZeroYield,
            YieldBootstrapSolver::Iterative(IterativeBootstrap::default()),
        )
        .unwrap(),
    );

    let tolerance = 1.0e-6;
    for d in FRA_DATA {
        let start = vars
            .calendar
            .advance(
                vars.settlement,
                d.n,
                d.units,
                euribor3m.business_day_convention(),
                euribor3m.end_of_month(),
            )
            .unwrap();
        let end = vars
            .calendar
            .advance(
                vars.settlement,
                3 + d.n,
                TimeUnit::Months,
                euribor3m.business_day_convention(),
                euribor3m.end_of_month(),
            )
            .unwrap();
        let t = euribor3m.day_counter().year_fraction(start, end);
        let estimated =
            (ts.discount(start, false).unwrap() / ts.discount(end, false).unwrap() - 1.0) / t;
        let expected = d.rate / 100.0;
        assert!(
            (expected - estimated).abs() <= tolerance,
            "FRA {}M: estimated={estimated}, expected={expected}",
            d.n
        );
    }
}

#[test]
fn test_observability_rebootstrap_and_eval_date_change() {
    let vars = CommonVars::new(None);
    let mut insts = vars.instruments.clone();
    let solver = YieldBootstrapSolver::Iterative(IterativeBootstrap::default());
    let mut curve = PiecewiseYieldCurve::from_settlement_days(
        vars.today,
        vars.settlement_days,
        vars.calendar.clone(),
        insts.clone(),
        DayCounter::new(Actual360::new()),
        Vec::new(),
        Vec::new(),
        LogLinear,
        YieldBootstrapTrait::Discount,
        solver.clone(),
    )
    .unwrap();

    for i in 0..(DEPOSIT_DATA.len() + SWAP_DATA.len()) {
        let t = DayCounter::new(Actual360::new())
            .year_fraction(vars.settlement, insts[i].pillar_date());
        let d0 = curve.discount_time(t, false).unwrap();
        let old_val = vars.rates[i].value().unwrap();
        vars.rates[i].set_value(old_val * 1.01);
        curve.rebootstrap_with_initial(&mut insts, &solver).unwrap();
        let d1 = curve.discount_time(t, true).unwrap();
        assert_ne!(
            d0, d1,
            "rate bump at instrument {i} did not change discount"
        );
        vars.rates[i].set_value(old_val);
        curve.rebootstrap_with_initial(&mut insts, &solver).unwrap();
    }

    let shifted_today = vars
        .calendar
        .advance(
            vars.today,
            15,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let vars_shifted = CommonVars::new(Some(shifted_today));
    let shifted_curve = PiecewiseYieldCurve::from_settlement_days(
        vars_shifted.today,
        vars_shifted.settlement_days,
        vars_shifted.calendar.clone(),
        vars_shifted.instruments,
        DayCounter::new(Actual360::new()),
        Vec::new(),
        Vec::new(),
        LogLinear,
        YieldBootstrapTrait::Discount,
        YieldBootstrapSolver::Iterative(IterativeBootstrap::default()),
    )
    .unwrap();
    assert_ne!(curve.reference_date(), shifted_curve.reference_date());
}

#[test]
fn test_libor_fixing() {
    let vars = CommonVars::new(None);
    let history = FixingHistory::new();
    let euribor6m_base = Euribor6M::new()
        .with_fixing_history(history.clone())
        .into_ibor();

    let swap_helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = SWAP_DATA
        .iter()
        .enumerate()
        .map(|(i, d)| {
            make_swap_helper(
                vars.rates[i + DEPOSIT_DATA.len()].clone(),
                vars.today,
                Period::new(d.n, d.units),
                vars.calendar.clone(),
                vars.fixed_leg_frequency,
                vars.fixed_leg_convention,
                vars.fixed_leg_day_counter.clone(),
                Arc::new(euribor6m_base.clone()),
            )
        })
        .collect();

    let curve: Arc<dyn YieldTermStructure> = Arc::new(
        PiecewiseYieldCurve::from_reference_date(
            vars.settlement,
            swap_helpers.clone(),
            DayCounter::new(Actual360::new()),
            Vec::new(),
            Vec::new(),
            LogLinear,
            YieldBootstrapTrait::Discount,
            YieldBootstrapSolver::Iterative(IterativeBootstrap::default()),
        )
        .unwrap(),
    );

    let index_before = Arc::new(euribor6m_base.clone_with_forwarding(Some(curve.clone())));
    for d in SWAP_DATA {
        let est = vanilla_swap_fair_rate(
            vars.today,
            vars.settlement,
            Period::new(d.n, d.units),
            vars.calendar.clone(),
            vars.fixed_leg_frequency,
            vars.fixed_leg_convention,
            &vars.fixed_leg_day_counter,
            vars.calendar.clone(),
            index_before.clone(),
            &*curve,
        )
        .unwrap();
        assert!((d.rate / 100.0 - est).abs() <= 1.0e-9);
    }

    history
        .add_fixing(
            &euribor6m_base.name(),
            vars.today,
            0.0425,
            |d| euribor6m_base.is_valid_fixing_date(d),
            true,
        )
        .unwrap();

    let curve_after: Arc<dyn YieldTermStructure> = Arc::new(
        PiecewiseYieldCurve::from_reference_date(
            vars.settlement,
            swap_helpers,
            DayCounter::new(Actual360::new()),
            Vec::new(),
            Vec::new(),
            LogLinear,
            YieldBootstrapTrait::Discount,
            YieldBootstrapSolver::Iterative(IterativeBootstrap::default()),
        )
        .unwrap(),
    );
    let index_after = Arc::new(euribor6m_base.clone_with_forwarding(Some(curve_after.clone())));
    for d in SWAP_DATA {
        let est = vanilla_swap_fair_rate(
            vars.today,
            vars.settlement,
            Period::new(d.n, d.units),
            vars.calendar.clone(),
            vars.fixed_leg_frequency,
            vars.fixed_leg_convention,
            &vars.fixed_leg_day_counter,
            vars.calendar.clone(),
            index_after.clone(),
            &*curve_after,
        )
        .unwrap();
        assert!((d.rate / 100.0 - est).abs() <= 1.0e-9);
    }
}

#[test]
fn test_jpy_libor() {
    let mut vars = CommonVars::new(Some(Date::from_ymd(2007, Month::October, 4).unwrap()));
    vars.today = Date::from_ymd(2007, Month::October, 4).unwrap();
    vars.calendar = Calendar::new(Japan::new());
    vars.settlement = vars
        .calendar
        .advance(
            vars.today,
            vars.settlement_days as Integer,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();

    let jpy_libor_base = Arc::new(
        JPYLibor::new(Period::new(6, TimeUnit::Months))
            .unwrap()
            .into_ibor(),
    );
    let helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = SWAP_DATA
        .iter()
        .enumerate()
        .map(|(i, d)| {
            make_swap_helper(
                vars.rates[i + DEPOSIT_DATA.len()].clone(),
                vars.today,
                Period::new(d.n, d.units),
                vars.calendar.clone(),
                vars.fixed_leg_frequency,
                vars.fixed_leg_convention,
                vars.fixed_leg_day_counter.clone(),
                jpy_libor_base.clone(),
            )
        })
        .collect();

    let curve: Arc<dyn YieldTermStructure> = Arc::new(
        PiecewiseYieldCurve::from_reference_date(
            vars.settlement,
            helpers,
            DayCounter::new(Actual360::new()),
            Vec::new(),
            Vec::new(),
            LogLinear,
            YieldBootstrapTrait::Discount,
            YieldBootstrapSolver::Iterative(IterativeBootstrap::default()),
        )
        .unwrap(),
    );

    let jpy6m = Arc::new(jpy_libor_base.clone_with_forwarding(Some(curve.clone())));
    for d in SWAP_DATA {
        let est = vanilla_swap_fair_rate(
            vars.today,
            vars.settlement,
            Period::new(d.n, d.units),
            vars.calendar.clone(),
            vars.fixed_leg_frequency,
            vars.fixed_leg_convention,
            &vars.fixed_leg_day_counter,
            vars.calendar.clone(),
            jpy6m.clone(),
            &*curve,
        )
        .unwrap();
        assert!(
            (d.rate / 100.0 - est).abs() <= 1.0e-9,
            "{}Y JPY swap: est={est}, expected={}",
            d.n,
            d.rate / 100.0
        );
    }
}

#[test]
fn test_ca365_futures() {
    let vars = CommonVars::new(None);
    let index = IborIndex::new(
        "foo",
        Period::new(3, TimeUnit::Months),
        2,
        Currency::default(),
        Calendar::new(Canada::default()),
        BusinessDayConvention::ModifiedFollowing,
        true,
        DayCounter::new(Actual365Fixed::with_convention(
            Actual365FixedConvention::Canadian,
        )),
    );

    let mut imm_date = vars.today;
    let mut helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> =
        Vec::with_capacity(vars.imm_fut_prices.len());
    for q in &vars.imm_fut_prices {
        imm_date = Imm::next_date(imm_date, false).unwrap();
        if index.fixing_date(imm_date).unwrap() < vars.today {
            imm_date = Imm::next_date(imm_date, false).unwrap();
        }
        helpers.push(Arc::new(
            FuturesRateHelper::from_index(q.clone(), imm_date, &index, None, FuturesType::Imm)
                .unwrap(),
        ));
    }

    let curve = PiecewiseYieldCurve::from_reference_date(
        vars.settlement,
        helpers,
        DayCounter::new(Actual360::new()),
        Vec::new(),
        Vec::new(),
        LogLinear,
        YieldBootstrapTrait::Discount,
        YieldBootstrapSolver::Iterative(IterativeBootstrap::default()),
    )
    .unwrap();
    assert_ne!(curve.nodes(), Vec::<(Date, Real)>::new());
}

#[test]
#[expect(clippy::too_many_lines)]
fn test_default_instantiation() {
    let vars = CommonVars::new(None);
    let dc = DayCounter::new(Actual360::new());
    let iter_solver = YieldBootstrapSolver::Iterative(IterativeBootstrap::default());

    let spline_log_cubic = LogCubic::new(
        DerivativeApprox::Spline,
        false,
        BoundaryCondition::SecondDerivative,
        0.0,
        BoundaryCondition::SecondDerivative,
        0.0,
    );

    assert!(
        PiecewiseYieldCurve::from_reference_date(
            vars.settlement,
            vars.instruments.clone(),
            dc.clone(),
            Vec::new(),
            Vec::new(),
            LogLinear,
            YieldBootstrapTrait::Discount,
            iter_solver.clone()
        )
        .is_ok()
    );
    assert!(
        PiecewiseYieldCurve::from_reference_date(
            vars.settlement,
            vars.instruments.clone(),
            dc.clone(),
            Vec::new(),
            Vec::new(),
            spline_log_cubic,
            YieldBootstrapTrait::Discount,
            iter_solver.clone()
        )
        .is_ok()
    );
    assert!(
        PiecewiseYieldCurve::from_reference_date(
            vars.settlement,
            vars.instruments.clone(),
            dc.clone(),
            Vec::new(),
            Vec::new(),
            LogCubic::monotonic(),
            YieldBootstrapTrait::Discount,
            iter_solver.clone()
        )
        .is_ok()
    );
    assert!(
        PiecewiseYieldCurve::from_reference_date(
            vars.settlement,
            vars.instruments.clone(),
            dc.clone(),
            Vec::new(),
            Vec::new(),
            LogCubic::kruger(),
            YieldBootstrapTrait::Discount,
            iter_solver.clone()
        )
        .is_ok()
    );
    assert!(
        PiecewiseYieldCurve::from_reference_date(
            vars.settlement,
            vars.instruments.clone(),
            dc.clone(),
            Vec::new(),
            Vec::new(),
            BackwardFlat,
            YieldBootstrapTrait::ForwardRate,
            iter_solver.clone()
        )
        .is_ok()
    );
    assert!(
        PiecewiseYieldCurve::from_reference_date(
            vars.settlement,
            vars.instruments.clone(),
            dc.clone(),
            Vec::new(),
            Vec::new(),
            ForwardFlat,
            YieldBootstrapTrait::ZeroYield,
            iter_solver.clone()
        )
        .is_ok()
    );
    // In C++ `PiecewiseYieldCurve<ForwardRate, ForwardFlat>` is instantiated lazily and not solved at runtime.
    {
        type FwdFlatCtor = fn(
            Date,
            Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>>,
            DayCounter,
            Vec<Arc<dyn Quote>>,
            Vec<Date>,
            ForwardFlat,
            YieldBootstrapTrait,
            YieldBootstrapSolver,
        ) -> Result<PiecewiseYieldCurve<ForwardFlat>>;
        let fwd_flat_fn: FwdFlatCtor = PiecewiseYieldCurve::from_reference_date;
        let _ = fwd_flat_fn;
    }
    assert!(
        PiecewiseYieldCurve::from_reference_date(
            vars.settlement,
            vars.instruments,
            dc,
            Vec::new(),
            Vec::new(),
            ConvexMonotone::default(),
            YieldBootstrapTrait::ForwardRate,
            iter_solver
        )
        .is_ok()
    );
}

#[test]
fn test_swap_rate_helper_last_relevant_date() {
    let today = Date::from_ymd(2016, Month::December, 22).unwrap();
    let flat3m: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::continuous(today, 0.02, DayCounter::new(Actual365Fixed::new())).unwrap(),
    );
    let usd_libor3m = Arc::new(
        USDLibor::with_forwarding(Period::new(3, TimeUnit::Months), Some(flat3m))
            .unwrap()
            .into_ibor(),
    );
    let us_gov = Calendar::new(UnitedStates::new(UnitedStatesMarket::GovernmentBond));
    let helper = make_swap_helper(
        simple_quote(0.02),
        today,
        Period::new(50, TimeUnit::Years),
        us_gov.clone(),
        Frequency::Semiannual,
        BusinessDayConvention::ModifiedFollowing,
        DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis)),
        usd_libor3m,
    );

    let curve = PiecewiseYieldCurve::from_reference_date(
        today,
        vec![helper],
        DayCounter::new(Actual365Fixed::new()),
        Vec::new(),
        Vec::new(),
        LogLinear,
        YieldBootstrapTrait::Discount,
        YieldBootstrapSolver::Iterative(IterativeBootstrap::default()),
    )
    .unwrap();
    assert!(curve.discount_time(1.0, false).is_ok());
}

#[test]
fn test_swap_rate_helper_spot_date() {
    let usd_libor3m = Arc::new(
        USDLibor::new(Period::new(3, TimeUnit::Months))
            .unwrap()
            .into_ibor(),
    );
    let eval_date = Date::from_ymd(2019, Month::October, 11).unwrap();
    let helper = SwapRateHelper::new(
        simple_quote(0.02),
        usd_libor3m,
        SwapRateHelperTerms::tenor(
            Period::new(5, TimeUnit::Years),
            Calendar::new(UnitedStates::new(UnitedStatesMarket::GovernmentBond)),
            Frequency::Semiannual,
            BusinessDayConvention::ModifiedFollowing,
            DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis)),
        ),
        eval_date,
    )
    .unwrap();
    assert_eq!(
        helper.swap().start_date().unwrap(),
        Date::from_ymd(2019, Month::October, 15).unwrap()
    );
}

#[test]
#[expect(clippy::too_many_lines)]
fn test_bad_previous_curve() {
    let data = [
        Datum {
            n: 1,
            units: TimeUnit::Weeks,
            rate: -0.003_488,
        },
        Datum {
            n: 2,
            units: TimeUnit::Weeks,
            rate: -0.003_3,
        },
        Datum {
            n: 6,
            units: TimeUnit::Months,
            rate: -0.003_39,
        },
        Datum {
            n: 2,
            units: TimeUnit::Years,
            rate: -0.003_36,
        },
        Datum {
            n: 8,
            units: TimeUnit::Years,
            rate: 0.003_02,
        },
        Datum {
            n: 50,
            units: TimeUnit::Years,
            rate: 0.011_85,
        },
    ];

    let today = Date::from_ymd(2017, Month::October, 12).unwrap();
    let test_date = Date::from_ymd(2016, Month::December, 16).unwrap();
    let euribor1m = Arc::new(Euribor1M::new().into_ibor());
    let target = Calendar::new(Target::new());
    let dc30 = DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis));

    let helpers_today: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = data
        .iter()
        .map(|d| {
            make_swap_helper(
                simple_quote(d.rate),
                today,
                Period::new(d.n, d.units),
                target.clone(),
                Frequency::Monthly,
                BusinessDayConvention::Unadjusted,
                dc30.clone(),
                euribor1m.clone(),
            )
        })
        .collect();

    let curve_today = PiecewiseYieldCurve::from_reference_date(
        test_date,
        helpers_today,
        DayCounter::new(Actual360::new()),
        Vec::new(),
        Vec::new(),
        BackwardFlat,
        YieldBootstrapTrait::ForwardRate,
        YieldBootstrapSolver::Iterative(IterativeBootstrap::default()),
    )
    .unwrap();
    let _ = curve_today.discount_time(1.0, false).unwrap();

    let mut helpers_test_date: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = data
        .iter()
        .map(|d| {
            make_swap_helper(
                simple_quote(d.rate),
                test_date,
                Period::new(d.n, d.units),
                target.clone(),
                Frequency::Monthly,
                BusinessDayConvention::Unadjusted,
                dc30.clone(),
                euribor1m.clone(),
            )
        })
        .collect();

    let mut curve_rebuilt = curve_today;
    curve_rebuilt
        .rebootstrap_with_initial(
            &mut helpers_test_date,
            &YieldBootstrapSolver::Iterative(IterativeBootstrap::default()),
        )
        .unwrap();
    let curve_rebuilt: Arc<dyn YieldTermStructure> = Arc::new(curve_rebuilt);
    let idx = Arc::new(euribor1m.clone_with_forwarding(Some(curve_rebuilt.clone())));
    let sett = target
        .advance(
            test_date,
            idx.fixing_days() as Integer,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    for d in data {
        let est = vanilla_swap_fair_rate(
            test_date,
            sett,
            Period::new(d.n, d.units),
            target.clone(),
            Frequency::Monthly,
            BusinessDayConvention::Unadjusted,
            &dc30,
            target.clone(),
            idx.clone(),
            &*curve_rebuilt,
        )
        .unwrap();
        assert!(
            (d.rate - est).abs() <= 1.0e-9,
            "{:?} swap: est={est}, expected={}",
            d.units,
            d.rate
        );
    }
}

#[test]
fn test_construction_with_explicit_bootstrap() {
    let vars = CommonVars::new(None);
    let dc = DayCounter::new(Actual360::new());

    let yts1 = PiecewiseYieldCurve::from_reference_date(
        vars.settlement,
        vars.instruments.clone(),
        dc.clone(),
        Vec::new(),
        Vec::new(),
        Linear,
        YieldBootstrapTrait::ForwardRate,
        YieldBootstrapSolver::Iterative(IterativeBootstrap::default()),
    )
    .unwrap();
    assert!(yts1.discount_time(1.0, true).is_ok());

    let yts2 = PiecewiseYieldCurve::from_reference_date(
        vars.settlement,
        vars.instruments,
        dc,
        Vec::new(),
        Vec::new(),
        ConvexMonotone::default(),
        YieldBootstrapTrait::ForwardRate,
        YieldBootstrapSolver::Local(LocalBootstrap::default()),
    )
    .unwrap();
    assert!(yts2.discount_time(1.0, true).is_ok());
}

#[test]
fn test_large_rates() {
    let data = [
        Datum {
            n: 1,
            units: TimeUnit::Weeks,
            rate: 2.418_633,
        },
        Datum {
            n: 2,
            units: TimeUnit::Weeks,
            rate: 1.361_540,
        },
        Datum {
            n: 3,
            units: TimeUnit::Weeks,
            rate: 1.195_362,
        },
        Datum {
            n: 1,
            units: TimeUnit::Months,
            rate: 0.829_009,
        },
    ];
    let today = Date::from_ymd(2017, Month::October, 12).unwrap();
    let cal = Calendar::new(WeekendsOnly::new());
    let helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = data
        .iter()
        .map(|d| {
            Arc::new(
                DepositRateHelper::new(
                    simple_quote(d.rate),
                    Period::new(d.n, d.units),
                    0,
                    cal.clone(),
                    BusinessDayConvention::Following,
                    false,
                    DayCounter::new(Actual360::new()),
                    today,
                )
                .unwrap(),
            ) as Arc<dyn BootstrapHelper<dyn YieldTermStructure>>
        })
        .collect();

    let ib = IterativeBootstrap::default().with_max_value(3.0);
    let curve = PiecewiseYieldCurve::from_reference_date(
        today,
        helpers,
        DayCounter::new(Actual360::new()),
        Vec::new(),
        Vec::new(),
        BackwardFlat,
        YieldBootstrapTrait::ForwardRate,
        YieldBootstrapSolver::Iterative(ib),
    )
    .unwrap();
    assert!(curve.discount_time(0.01, false).is_ok());
}

#[test]
#[expect(clippy::too_many_lines)]
fn test_global_bootstrap() {
    let today = Date::from_ymd(2019, Month::September, 26).unwrap();
    let cal = Calendar::new(Target::new());

    let ref_mkt_rate = [
        -0.373, -0.388, -0.402, -0.418, -0.431, -0.441, -0.45, -0.457, -0.463, -0.469, -0.461,
        -0.463, -0.479, -0.4511, -0.45418, -0.439, -0.4124, -0.37703, -0.3335, -0.28168, -0.22725,
        -0.1745, -0.12425, -0.07746, 0.0385, 0.1435, 0.17525, 0.17275, 0.1515, 0.1225, 0.095,
        0.0644,
    ];
    let ref_date = [
        Date::from_ymd(2020, Month::March, 31).unwrap(),
        Date::from_ymd(2020, Month::April, 30).unwrap(),
        Date::from_ymd(2020, Month::May, 29).unwrap(),
        Date::from_ymd(2020, Month::June, 30).unwrap(),
        Date::from_ymd(2020, Month::July, 31).unwrap(),
        Date::from_ymd(2020, Month::August, 31).unwrap(),
        Date::from_ymd(2020, Month::September, 30).unwrap(),
        Date::from_ymd(2020, Month::October, 30).unwrap(),
        Date::from_ymd(2020, Month::November, 30).unwrap(),
        Date::from_ymd(2020, Month::December, 31).unwrap(),
        Date::from_ymd(2021, Month::January, 29).unwrap(),
        Date::from_ymd(2021, Month::February, 26).unwrap(),
        Date::from_ymd(2021, Month::March, 31).unwrap(),
        Date::from_ymd(2021, Month::September, 30).unwrap(),
        Date::from_ymd(2022, Month::September, 30).unwrap(),
        Date::from_ymd(2023, Month::September, 29).unwrap(),
        Date::from_ymd(2024, Month::September, 30).unwrap(),
        Date::from_ymd(2025, Month::September, 30).unwrap(),
        Date::from_ymd(2026, Month::September, 30).unwrap(),
        Date::from_ymd(2027, Month::September, 30).unwrap(),
        Date::from_ymd(2028, Month::September, 29).unwrap(),
        Date::from_ymd(2029, Month::September, 28).unwrap(),
        Date::from_ymd(2030, Month::September, 30).unwrap(),
        Date::from_ymd(2031, Month::September, 30).unwrap(),
        Date::from_ymd(2034, Month::September, 29).unwrap(),
        Date::from_ymd(2039, Month::September, 30).unwrap(),
        Date::from_ymd(2044, Month::September, 30).unwrap(),
        Date::from_ymd(2049, Month::September, 30).unwrap(),
        Date::from_ymd(2054, Month::September, 30).unwrap(),
        Date::from_ymd(2059, Month::September, 30).unwrap(),
        Date::from_ymd(2064, Month::September, 30).unwrap(),
        Date::from_ymd(2069, Month::September, 30).unwrap(),
    ];
    let ref_zero_rate = [
        -0.00373354,
        -0.00381005,
        -0.00387689,
        -0.00394124,
        -0.00407706,
        -0.00413633,
        -0.00411935,
        -0.00416370,
        -0.00420557,
        -0.00424431,
        -0.00427824,
        -0.00430977,
        -0.00434401,
        -0.00445243,
        -0.00448506,
        -0.00433690,
        -0.00407401,
        -0.00372752,
        -0.00330050,
        -0.00279139,
        -0.00225477,
        -0.00173422,
        -0.00123688,
        -0.00077237,
        0.00038554,
        0.00144248,
        0.00175995,
        0.00172873,
        0.00150782,
        0.00121145,
        0.000933912,
        0.000628946,
    ];

    let index = Arc::new(Euribor6M::new().into_ibor());
    let mut helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = Vec::new();
    helpers.push(Arc::new(
        DepositRateHelper::new(
            simple_quote(ref_mkt_rate[0] / 100.0),
            Period::new(6, TimeUnit::Months),
            2,
            cal.clone(),
            BusinessDayConvention::ModifiedFollowing,
            true,
            DayCounter::new(Actual360::new()),
            today,
        )
        .unwrap(),
    ));
    for i in 0..12 {
        helpers.push(Arc::new(
            FraRateHelper::new(
                simple_quote(ref_mkt_rate[1 + i] / 100.0),
                FraStart::Period(Period::new((i + 1) as Integer, TimeUnit::Months)),
                &index,
                FraHelperOptions::default(),
                today,
            )
            .unwrap(),
        ));
    }
    let swap_tenors = [
        2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 20, 25, 30, 35, 40, 45, 50,
    ];
    for (i, &yr) in swap_tenors.iter().enumerate() {
        helpers.push(make_swap_helper(
            simple_quote(ref_mkt_rate[13 + i] / 100.0),
            today,
            Period::new(yr, TimeUnit::Years),
            cal.clone(),
            Frequency::Annual,
            BusinessDayConvention::ModifiedFollowing,
            DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis)),
            index.clone(),
        ));
    }

    let mut additional_helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> =
        Vec::with_capacity(7);
    for i in 0..7 {
        additional_helpers.push(Arc::new(
            FraRateHelper::new(
                simple_quote(-0.004),
                FraStart::Period(Period::new((12 + i) as Integer, TimeUnit::Months)),
                &index,
                FraHelperOptions::default(),
                today,
            )
            .unwrap(),
        ));
    }

    let additional_helpers_pen = additional_helpers.clone();
    let cal_dates = cal.clone();
    let gb = GlobalBootstrap::new()
        .with_accuracy(1.0e-12)
        .with_additional_helpers(additional_helpers)
        .with_additional_dates(move || {
            let settl = cal_dates
                .advance(
                    today,
                    2,
                    TimeUnit::Days,
                    BusinessDayConvention::Following,
                    false,
                )
                .unwrap();
            let mut dates = Vec::with_capacity(7);
            dates.push(today - 1);
            for i in 0..5 {
                dates.push(
                    cal_dates
                        .advance(
                            settl,
                            (1 + i) as Integer,
                            TimeUnit::Months,
                            BusinessDayConvention::Following,
                            false,
                        )
                        .unwrap(),
                );
            }
            dates.push(today - 2);
            dates
        })
        .with_additional_penalties(
            move |_times, _data, ts: &(dyn YieldTermStructure + 'static)| {
                let mut errors = Array::from(vec![0.0; 5]);
                let a = additional_helpers_pen[0].implied_quote(ts)?;
                let b = additional_helpers_pen[6].implied_quote(ts)?;
                for k in 0..5 {
                    let kf = k as Real;
                    errors[k] = (5.0 - kf) / 6.0 * a + (1.0 + kf) / 6.0 * b
                        - additional_helpers_pen[1 + k].implied_quote(ts)?;
                }
                Ok(errors)
            },
        );

    let mut curve = PiecewiseYieldCurve::from_settlement_days(
        today,
        2,
        cal,
        helpers.clone(),
        DayCounter::new(Actual365Fixed::new()),
        Vec::new(),
        Vec::new(),
        Linear,
        YieldBootstrapTrait::SimpleZeroYield,
        YieldBootstrapSolver::Global(gb),
    )
    .unwrap();
    curve.enable_extrapolation();

    for (i, &expected_d) in ref_date.iter().enumerate() {
        assert_eq!(helpers[i].pillar_date(), expected_d);
    }
    let dc360 = DayCounter::new(Actual360::new());
    for (i, &expected_zr) in ref_zero_rate.iter().enumerate() {
        let actual_zr = curve
            .zero_rate(
                ref_date[i],
                &dc360,
                Compounding::Continuous,
                Frequency::NoFrequency,
                false,
            )
            .unwrap()
            .rate();
        assert!(
            (expected_zr - actual_zr).abs() <= 1.0e-6,
            "pillar {i}: actual={actual_zr}, expected={expected_zr}"
        );
    }
}

#[test]
#[expect(clippy::too_many_lines)]
fn test_global_bootstrap_penalty() {
    let today = Date::from_ymd(2019, Month::September, 26).unwrap();
    let cal = Calendar::new(Target::new());

    let ref_mkt_rate = [
        -0.373, -0.388, -0.402, -0.418, -0.431, -0.441, -0.45, -0.457, -0.463, -0.469, -0.461,
        -0.463, -0.479, -0.4511, -0.45418, -0.439, -0.4124, -0.37703, -0.3335, -0.28168, -0.22725,
        -0.1745, -0.12425, -0.07746, 0.0385, 0.1435, 0.17525, 0.17275, 0.1515, 0.1225, 0.095,
        0.0644,
    ];
    let ref_date = [
        Date::from_ymd(2020, Month::March, 31).unwrap(),
        Date::from_ymd(2020, Month::April, 30).unwrap(),
        Date::from_ymd(2020, Month::May, 29).unwrap(),
        Date::from_ymd(2020, Month::June, 30).unwrap(),
        Date::from_ymd(2020, Month::July, 31).unwrap(),
        Date::from_ymd(2020, Month::August, 31).unwrap(),
        Date::from_ymd(2020, Month::September, 30).unwrap(),
        Date::from_ymd(2020, Month::October, 30).unwrap(),
        Date::from_ymd(2020, Month::November, 30).unwrap(),
        Date::from_ymd(2020, Month::December, 31).unwrap(),
        Date::from_ymd(2021, Month::January, 29).unwrap(),
        Date::from_ymd(2021, Month::February, 26).unwrap(),
        Date::from_ymd(2021, Month::March, 31).unwrap(),
        Date::from_ymd(2021, Month::September, 30).unwrap(),
        Date::from_ymd(2022, Month::September, 30).unwrap(),
        Date::from_ymd(2023, Month::September, 29).unwrap(),
        Date::from_ymd(2024, Month::September, 30).unwrap(),
        Date::from_ymd(2025, Month::September, 30).unwrap(),
        Date::from_ymd(2026, Month::September, 30).unwrap(),
        Date::from_ymd(2027, Month::September, 30).unwrap(),
        Date::from_ymd(2028, Month::September, 29).unwrap(),
        Date::from_ymd(2029, Month::September, 28).unwrap(),
        Date::from_ymd(2030, Month::September, 30).unwrap(),
        Date::from_ymd(2031, Month::September, 30).unwrap(),
        Date::from_ymd(2034, Month::September, 29).unwrap(),
        Date::from_ymd(2039, Month::September, 30).unwrap(),
        Date::from_ymd(2044, Month::September, 30).unwrap(),
        Date::from_ymd(2049, Month::September, 30).unwrap(),
        Date::from_ymd(2054, Month::September, 30).unwrap(),
        Date::from_ymd(2059, Month::September, 30).unwrap(),
        Date::from_ymd(2064, Month::September, 30).unwrap(),
        Date::from_ymd(2069, Month::September, 30).unwrap(),
    ];
    let ref_zero_rate_np = [
        -0.00373354,
        -0.00386194,
        -0.00395205,
        -0.00403303,
        -0.00408033,
        -0.00410875,
        -0.00411935,
        -0.00419161,
        -0.00424817,
        -0.00429923,
        -0.00428029,
        -0.00429178,
        -0.00434401,
        -0.00445243,
        -0.00448506,
        -0.0043369,
        -0.00407401,
        -0.00372752,
        -0.0033005,
        -0.00279139,
        -0.00225477,
        -0.00173422,
        -0.00123688,
        -0.00077236,
        0.00038550,
        0.00144208,
        0.00175947,
        0.00172834,
        0.00150757,
        0.00121131,
        0.00093384,
        0.00062891,
    ];
    let ref_zero_rate_gp = [
        -0.00377892,
        -0.00386127,
        -0.00394737,
        -0.00402914,
        -0.00409541,
        -0.00413252,
        -0.00415463,
        -0.00419484,
        -0.00424238,
        -0.00427875,
        -0.00429712,
        -0.00431898,
        -0.00436027,
        -0.00445297,
        -0.00448502,
        -0.00433694,
        -0.00407406,
        -0.00372755,
        -0.00330018,
        -0.00279133,
        -0.00225491,
        -0.00173429,
        -0.00123643,
        -0.00077298,
        0.00038547,
        0.00144206,
        0.00175948,
        0.00172834,
        0.00150756,
        0.00121135,
        0.00093379,
        0.00062895,
    ];

    let index = Arc::new(Euribor6M::new().into_ibor());
    let mut helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = Vec::new();
    helpers.push(Arc::new(
        DepositRateHelper::new(
            simple_quote(ref_mkt_rate[0] / 100.0),
            Period::new(6, TimeUnit::Months),
            2,
            cal.clone(),
            BusinessDayConvention::ModifiedFollowing,
            true,
            DayCounter::new(Actual360::new()),
            today,
        )
        .unwrap(),
    ));
    for i in 0..12 {
        helpers.push(Arc::new(
            FraRateHelper::new(
                simple_quote(ref_mkt_rate[1 + i] / 100.0),
                FraStart::Period(Period::new((i + 1) as Integer, TimeUnit::Months)),
                &index,
                FraHelperOptions::default(),
                today,
            )
            .unwrap(),
        ));
    }
    let swap_tenors = [
        2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 20, 25, 30, 35, 40, 45, 50,
    ];
    for (i, &yr) in swap_tenors.iter().enumerate() {
        helpers.push(make_swap_helper(
            simple_quote(ref_mkt_rate[13 + i] / 100.0),
            today,
            Period::new(yr, TimeUnit::Years),
            cal.clone(),
            Frequency::Annual,
            BusinessDayConvention::ModifiedFollowing,
            DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis)),
            index.clone(),
        ));
    }

    let curve_np = PiecewiseYieldCurve::from_settlement_days(
        today,
        2,
        cal.clone(),
        helpers.clone(),
        DayCounter::new(Actual365Fixed::new()),
        Vec::new(),
        Vec::new(),
        BackwardFlat,
        YieldBootstrapTrait::ForwardRate,
        YieldBootstrapSolver::Global(GlobalBootstrap::new().with_accuracy(1.0e-12)),
    )
    .unwrap();

    for (i, &d) in ref_date.iter().enumerate() {
        assert_eq!(helpers[i].pillar_date(), d);
    }
    let dc360 = DayCounter::new(Actual360::new());
    for (i, &expected) in ref_zero_rate_np.iter().enumerate() {
        let actual = curve_np
            .zero_rate(
                ref_date[i],
                &dc360,
                Compounding::Continuous,
                Frequency::NoFrequency,
                false,
            )
            .unwrap()
            .rate();
        assert!(
            (expected - actual).abs() <= 1.0e-6,
            "NP pillar {i}: actual={actual}, expected={expected}"
        );
    }

    let gb_gp = GlobalBootstrap::new()
        .with_accuracy(1.0e-12)
        .with_additional_penalties(|times, data, _ts: &(dyn YieldTermStructure + 'static)| {
            let mut errors = Array::from(vec![0.0; times.len() - 1]);
            for i in 0..(times.len() - 1) {
                errors[i] = 0.01 * (data[i + 1] - data[i]) / (times[i + 1] - times[i]);
            }
            Ok(errors)
        });
    let curve_gp = PiecewiseYieldCurve::from_settlement_days(
        today,
        2,
        cal,
        helpers,
        DayCounter::new(Actual365Fixed::new()),
        Vec::new(),
        Vec::new(),
        BackwardFlat,
        YieldBootstrapTrait::ForwardRate,
        YieldBootstrapSolver::Global(gb_gp),
    )
    .unwrap();
    for (i, &expected) in ref_zero_rate_gp.iter().enumerate() {
        let actual = curve_gp
            .zero_rate(
                ref_date[i],
                &dc360,
                Compounding::Continuous,
                Frequency::NoFrequency,
                false,
            )
            .unwrap()
            .rate();
        assert!(
            (expected - actual).abs() <= 1.0e-6,
            "GP pillar {i}: actual={actual}, expected={expected}"
        );
    }
}

#[test]
fn test_global_bootstrap_variables() {
    let vars = CommonVars::new(Some(Date::from_ymd(2019, Month::September, 25).unwrap()));
    let act365 = DayCounter::new(Actual365Fixed::new());

    let curve = PiecewiseYieldCurve::from_reference_date(
        vars.settlement,
        vars.instruments.clone(),
        act365.clone(),
        Vec::new(),
        Vec::new(),
        LogLinear,
        YieldBootstrapTrait::Discount,
        YieldBootstrapSolver::Global(GlobalBootstrap::default()),
    )
    .unwrap();

    let mut helpers = vars.instruments.clone();
    let first_swap = helpers.remove(DEPOSIT_DATA.len());

    let euribor3m = Euribor3M::new().into_ibor();
    let mut imm_date = vars.today;
    let vol = Arc::new(BootstrapQuote::empty());
    let mr = simple_quote(0.03);
    for q in &vars.imm_fut_prices {
        imm_date = Imm::next_date(imm_date, true).unwrap();
        if euribor3m.fixing_date(imm_date).unwrap() < vars.today {
            imm_date = Imm::next_date(imm_date, true).unwrap();
        }
        let conv_adj: Arc<dyn Quote> = Arc::new(
            FuturesConvAdjustmentQuote::new(
                &euribor3m,
                imm_date,
                q.clone(),
                vol.clone(),
                mr.clone(),
                vars.today,
            )
            .unwrap(),
        );
        helpers.push(Arc::new(
            FuturesRateHelper::from_index(
                q.clone(),
                imm_date,
                &euribor3m,
                Some(conv_adj),
                FuturesType::Imm,
            )
            .unwrap(),
        ));
    }

    let first_swap_pen = first_swap.clone();
    let additional_vars =
        Arc::new(SimpleQuoteVariables::new(vec![vol], vec![1.0], vec![Some(0.0)]).unwrap());
    let gb = GlobalBootstrap::new()
        .with_accuracy(1.0e-12)
        .with_additional_helpers(vec![first_swap])
        .with_additional_penalties(
            move |_times, _data, ts: &(dyn YieldTermStructure + 'static)| {
                Ok(Array::from(vec![1.0e4 * first_swap_pen.quote_error(ts)?]))
            },
        )
        .with_additional_variables(additional_vars);

    let curve_futures = PiecewiseYieldCurve::from_reference_date(
        vars.settlement,
        helpers,
        act365,
        Vec::new(),
        Vec::new(),
        LogLinear,
        YieldBootstrapTrait::Discount,
        YieldBootstrapSolver::Global(gb),
    )
    .unwrap();

    assert_ne!(curve.dates(), curve_futures.dates());
    for h in &vars.instruments {
        let d = h.pillar_date();
        let df1 = curve.discount(d, false).unwrap();
        let df2 = curve_futures.discount(d, false).unwrap();
        let rel_pct = ((df1 - df2) / df1).abs() * 100.0;
        assert!(
            rel_pct <= 1.0e-6,
            "at {d}: df1={df1}, df2={df2}, rel_pct={rel_pct}"
        );
    }
}

#[test]
#[expect(clippy::too_many_lines)]
fn test_global_bootstrap_initial_guess_fn() {
    let vars = CommonVars::new(Some(Date::from_ymd(2019, Month::September, 25).unwrap()));
    let cal = Euribor6M::new().fixing_calendar();
    let mut pillar_dates = vec![Date::from_ymd(2019, Month::October, 1).unwrap()];
    for _ in 0..8 {
        let next = cal.adjust(
            *pillar_dates.last().unwrap() + 45,
            BusinessDayConvention::Following,
        );
        pillar_dates.push(next);
    }
    for h in &vars.instruments {
        if h.pillar_date() > *pillar_dates.last().unwrap() {
            pillar_dates.push(h.pillar_date());
        }
    }

    let insts_pen = vars.instruments.clone();
    let pillar_dates_cb = pillar_dates;
    let guess_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let guess_calls_cb = Arc::clone(&guess_calls);

    let gb = GlobalBootstrap::new()
        .with_accuracy(1.0e-12)
        .with_additional_helpers(vars.instruments.clone())
        .with_additional_dates(move || pillar_dates_cb.clone())
        .with_additional_penalties(
            move |times, data, ts: &(dyn YieldTermStructure + 'static)| {
                let n_inst = insts_pen.len();
                let mut errors = Array::from(vec![0.0; n_inst + times.len() - 2]);
                for (i, h) in insts_pen.iter().enumerate() {
                    errors[i] = h.quote_error(ts)?;
                }
                let mut rates = vec![0.0; data.len() - 1];
                for i in 0..(times.len() - 1) {
                    rates[i] = (data[i] / data[i + 1] - 1.0) / (times[i + 1] - times[i]);
                }
                for i in 0..(times.len() - 2) {
                    errors[n_inst + i] =
                        1.0e-2 * (rates[i + 1] - rates[i]) / (times[i + 1] - times[i]);
                }
                Ok(errors)
            },
        )
        .with_initial_guess_fn(move |times, _data| {
            guess_calls_cb.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(Array::from(vec![1.0; times.len() - 1]))
        });

    let curve = PiecewiseYieldCurve::from_reference_date(
        vars.settlement,
        Vec::new(),
        DayCounter::new(Actual365Fixed::new()),
        Vec::new(),
        Vec::new(),
        LogLinear,
        YieldBootstrapTrait::Discount,
        YieldBootstrapSolver::Global(gb),
    )
    .unwrap();

    let expected_dates = [
        Date::from_ymd(2019, Month::September, 27).unwrap(),
        Date::from_ymd(2019, Month::October, 1).unwrap(),
        Date::from_ymd(2019, Month::November, 15).unwrap(),
        Date::from_ymd(2019, Month::December, 30).unwrap(),
        Date::from_ymd(2020, Month::February, 13).unwrap(),
        Date::from_ymd(2020, Month::March, 30).unwrap(),
        Date::from_ymd(2020, Month::May, 14).unwrap(),
        Date::from_ymd(2020, Month::June, 29).unwrap(),
        Date::from_ymd(2020, Month::August, 13).unwrap(),
        Date::from_ymd(2020, Month::September, 28).unwrap(),
        Date::from_ymd(2021, Month::September, 27).unwrap(),
        Date::from_ymd(2022, Month::September, 27).unwrap(),
        Date::from_ymd(2023, Month::September, 27).unwrap(),
        Date::from_ymd(2024, Month::September, 27).unwrap(),
        Date::from_ymd(2025, Month::September, 29).unwrap(),
        Date::from_ymd(2026, Month::September, 28).unwrap(),
        Date::from_ymd(2027, Month::September, 27).unwrap(),
        Date::from_ymd(2028, Month::September, 27).unwrap(),
        Date::from_ymd(2029, Month::September, 27).unwrap(),
        Date::from_ymd(2031, Month::September, 29).unwrap(),
        Date::from_ymd(2034, Month::September, 27).unwrap(),
        Date::from_ymd(2039, Month::September, 27).unwrap(),
        Date::from_ymd(2044, Month::September, 27).unwrap(),
        Date::from_ymd(2049, Month::September, 27).unwrap(),
    ];
    let expected_dfs = [
        1.0,
        0.9994923431162580,
        0.9938069118457880,
        0.9882401711181712,
        0.9828381250775845,
        0.9774079566030049,
        0.9721182498392723,
        0.9667951580943512,
        0.9617336341824015,
        0.9564548068987965,
        0.9135007024272714,
        0.8698607442445871,
        0.8266650007699866,
        0.7829682196126155,
        0.7399209887960153,
        0.6973589159124343,
        0.6565792747227167,
        0.6180250998622848,
        0.5818438569698231,
        0.5127051907762759,
        0.4218543471337612,
        0.3050840671400172,
        0.2225943633033588,
        0.165544906093695,
    ];

    let nodes = curve.nodes();
    assert_eq!(nodes.len(), expected_dates.len());
    // Verify that our global optimum reaches at least as low a sum-of-squares objective
    // as C++ `expectedDFs` (within `accuracy = 1e-12`), and stays within `2e-9` of C++ nodes.
    let exp_curve = DiscountCurve::new(
        expected_dates.to_vec(),
        expected_dfs.to_vec(),
        DayCounter::new(Actual365Fixed::new()),
    )
    .unwrap();
    let norm_ours: Real = vars
        .instruments
        .iter()
        .map(|h| h.quote_error(&curve).unwrap().powi(2))
        .sum();
    let norm_exp: Real = vars
        .instruments
        .iter()
        .map(|h| h.quote_error(&exp_curve).unwrap().powi(2))
        .sum();
    let ts_vec: Vec<Real> = expected_dates
        .iter()
        .map(|&d| curve.time_from_reference(d))
        .collect();
    let mut pen_ours = 0.0;
    let mut pen_exp = 0.0;
    for i in 0..(ts_vec.len() - 2) {
        let r1_o = (nodes[i].1 / nodes[i + 1].1 - 1.0) / (ts_vec[i + 1] - ts_vec[i]);
        let r2_o = (nodes[i + 1].1 / nodes[i + 2].1 - 1.0) / (ts_vec[i + 2] - ts_vec[i + 1]);
        pen_ours += (1.0e-2 * (r2_o - r1_o) / (ts_vec[i + 1] - ts_vec[i])).powi(2);
        let r1_e = (expected_dfs[i] / expected_dfs[i + 1] - 1.0) / (ts_vec[i + 1] - ts_vec[i]);
        let r2_e =
            (expected_dfs[i + 1] / expected_dfs[i + 2] - 1.0) / (ts_vec[i + 2] - ts_vec[i + 1]);
        pen_exp += (1.0e-2 * (r2_e - r1_e) / (ts_vec[i + 1] - ts_vec[i])).powi(2);
    }
    assert!(
        norm_ours + pen_ours <= norm_exp + pen_exp + 1.0e-15,
        "total objective ours={} exceeded expected={}",
        norm_ours + pen_ours,
        norm_exp + pen_exp
    );
    for (i, &(d, df)) in nodes.iter().enumerate() {
        assert_eq!(d, expected_dates[i]);
        assert!(
            (df - expected_dfs[i]).abs() <= 2.0e-9,
            "node {i} ({d}): df={df}, expected={}",
            expected_dfs[i]
        );
    }
    assert_eq!(guess_calls.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[test]
fn test_multi_curve_piecewise_yield_curve_and_spreaded_curve() {
    let vars = CommonVars::new(Some(Date::from_ymd(2025, Month::October, 23).unwrap()));
    let accuracy = 1.0e-10;

    let int_curve_ois = Arc::new(RelinkableYieldTermStructure::empty(
        DayCounter::new(Actual360::new()),
        Calendar::new(Target::new()),
    ));
    let int_curve_3m = Arc::new(RelinkableYieldTermStructure::empty(
        DayCounter::new(Actual360::new()),
        Calendar::new(Target::new()),
    ));

    let euribor3m = Arc::new(Euribor3M::with_forwarding(Some(int_curve_3m.clone())).into_ibor());
    let q = simple_quote(0.03);
    let b = simple_quote(-0.01);

    let mut helpers_3m: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = Vec::new();
    for i in 1..=10 {
        helpers_3m.push(Arc::new(
            SwapRateHelper::new(
                q.clone(),
                euribor3m.clone(),
                SwapRateHelperTerms {
                    discount_curve: Some(int_curve_ois.clone()),
                    ..SwapRateHelperTerms::tenor(
                        Period::new(i, TimeUnit::Years),
                        euribor3m.fixing_calendar(),
                        Frequency::Annual,
                        BusinessDayConvention::Following,
                        DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis)),
                    )
                },
                vars.today,
            )
            .unwrap(),
        ));
    }

    let spec_3m = MultiCurveBootstrappedSpec::from_reference_date(
        vars.today,
        helpers_3m,
        DayCounter::new(Actual360::new()),
        LogLinear,
        YieldBootstrapTrait::Discount,
        GlobalBootstrap::new().with_accuracy(accuracy),
    );
    let ois_spreaded: Arc<dyn YieldTermStructure> = Arc::new(
        ZeroSpreadedTermStructure::continuous(int_curve_3m.clone(), b.clone()),
    );

    let mut multi_curve = MultiCurve::with_accuracy(accuracy).unwrap();
    let curve_3m = multi_curve
        .add_bootstrapped_curve(int_curve_3m, spec_3m)
        .unwrap();
    let curve_ois = multi_curve
        .add_non_bootstrapped_curve(int_curve_ois, ois_spreaded)
        .unwrap();
    multi_curve.solve().unwrap();

    let tolerance = 1.0e-10;
    let z_ois = curve_ois
        .zero_rate_time(1.0, Compounding::Continuous, Frequency::NoFrequency, false)
        .unwrap()
        .rate();
    let z_3m = curve_3m
        .zero_rate_time(1.0, Compounding::Continuous, Frequency::NoFrequency, false)
        .unwrap()
        .rate();
    assert!(((z_ois - z_3m) - b.value().unwrap()).abs() <= tolerance);

    for i in 1..=10 {
        let sett = euribor3m
            .fixing_calendar()
            .advance(
                vars.today,
                euribor3m.fixing_days() as Integer,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        let est = vanilla_swap_fair_rate(
            vars.today,
            sett,
            Period::new(i, TimeUnit::Years),
            euribor3m.fixing_calendar(),
            Frequency::Annual,
            BusinessDayConvention::Following,
            &DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis)),
            euribor3m.fixing_calendar(),
            euribor3m.clone(),
            &*curve_ois,
        )
        .unwrap();
        assert!(
            (est - 0.03).abs() <= tolerance,
            "tenor {i}Y: est={est}, expected=0.03"
        );
    }
}

#[test]
fn test_global_bootstrap_instrument_weights() {
    let vars = CommonVars::new(Some(Date::from_ymd(2025, Month::October, 23).unwrap()));
    let cal = Calendar::new(Target::new());
    let helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = vec![
        Arc::new(
            DepositRateHelper::new(
                simple_quote(0.01),
                Period::new(6, TimeUnit::Months),
                2,
                cal.clone(),
                BusinessDayConvention::ModifiedFollowing,
                true,
                DayCounter::new(Actual360::new()),
                vars.today,
            )
            .unwrap(),
        ),
        Arc::new(
            DepositRateHelper::new(
                simple_quote(0.02),
                Period::new(6, TimeUnit::Months),
                2,
                cal.clone(),
                BusinessDayConvention::ModifiedFollowing,
                true,
                DayCounter::new(Actual360::new()),
                vars.today,
            )
            .unwrap(),
        ),
    ];

    let w1 = 0.1;
    let w2 = 0.9;
    let curve1 = PiecewiseYieldCurve::from_reference_date(
        vars.today,
        helpers.clone(),
        DayCounter::new(Actual360::new()),
        Vec::new(),
        Vec::new(),
        LogLinear,
        YieldBootstrapTrait::Discount,
        YieldBootstrapSolver::Global(
            GlobalBootstrap::new()
                .with_accuracy(1.0e-10)
                .with_instrument_weights(vec![w1, w2]),
        ),
    )
    .unwrap();

    let d0 = helpers[0].pillar_date();
    let d1 = helpers[1].pillar_date();
    let h0 = helpers[0].clone();
    let h1 = helpers[1].clone();
    let curve2 = PiecewiseYieldCurve::from_reference_date(
        vars.today,
        Vec::new(),
        DayCounter::new(Actual360::new()),
        Vec::new(),
        Vec::new(),
        LogLinear,
        YieldBootstrapTrait::Discount,
        YieldBootstrapSolver::Global(
            GlobalBootstrap::new()
                .with_accuracy(1.0e-10)
                .with_additional_helpers(helpers)
                .with_additional_dates(move || vec![d0, d1])
                .with_additional_penalties(
                    move |_times, _data, ts: &(dyn YieldTermStructure + 'static)| {
                        Ok(Array::from(vec![
                            w1 * h0.quote_error(ts)?,
                            w2 * h1.quote_error(ts)?,
                        ]))
                    },
                ),
        ),
    )
    .unwrap();

    let df1 = curve1.discount_time(0.3, false).unwrap();
    let df2 = curve2.discount_time(0.3, false).unwrap();
    assert!((df1 - df2).abs() <= 1.0e-13, "df1={df1}, df2={df2}");
}

#[expect(clippy::too_many_lines)]
fn check_piecewise_spread_yield_curve_impl(solver: YieldBootstrapSolver) {
    let vars = CommonVars::new(Some(Date::from_ymd(2019, Month::September, 23).unwrap()));
    let dc = DayCounter::new(Actual365Fixed::new());

    let mut base = PiecewiseYieldCurve::from_reference_date(
        vars.settlement,
        vars.instruments.clone(),
        dc.clone(),
        Vec::new(),
        Vec::new(),
        LogLinear,
        YieldBootstrapTrait::Discount,
        YieldBootstrapSolver::Iterative(IterativeBootstrap::default()),
    )
    .unwrap();
    base.enable_extrapolation();
    let base_arc: Arc<dyn YieldTermStructure> = Arc::new(base);

    let spread_swap_data = [
        Datum {
            n: 1,
            units: TimeUnit::Years,
            rate: 4.44,
        },
        Datum {
            n: 3,
            units: TimeUnit::Years,
            rate: 4.55,
        },
        Datum {
            n: 6,
            units: TimeUnit::Years,
            rate: 4.81,
        },
        Datum {
            n: 9,
            units: TimeUnit::Years,
            rate: 5.01,
        },
        Datum {
            n: 15,
            units: TimeUnit::Years,
            rate: 5.25,
        },
        Datum {
            n: 30,
            units: TimeUnit::Years,
            rate: 5.36,
        },
    ];
    let euribor3m_base = Arc::new(Euribor3M::new().into_ibor());
    let helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = spread_swap_data
        .iter()
        .map(|d| {
            make_swap_helper(
                simple_quote(d.rate / 100.0),
                vars.today,
                Period::new(d.n, d.units),
                vars.calendar.clone(),
                vars.fixed_leg_frequency,
                vars.fixed_leg_convention,
                vars.fixed_leg_day_counter.clone(),
                euribor3m_base.clone(),
            )
        })
        .collect();

    let mut curve =
        PiecewiseSpreadYieldCurve::new(base_arc.clone(), helpers.clone(), LogLinear, solver)
            .unwrap();
    curve.enable_extrapolation();
    let curve_arc: Arc<dyn YieldTermStructure> = Arc::new(curve.clone());

    let euribor3m = Arc::new(euribor3m_base.clone_with_forwarding(Some(curve_arc.clone())));
    for d in spread_swap_data {
        let est = vanilla_swap_fair_rate(
            vars.today,
            vars.settlement,
            Period::new(d.n, d.units),
            vars.calendar.clone(),
            vars.fixed_leg_frequency,
            vars.fixed_leg_convention,
            &vars.fixed_leg_day_counter,
            vars.calendar.clone(),
            euribor3m.clone(),
            &*curve_arc,
        )
        .unwrap();
        assert!(
            (d.rate / 100.0 - est).abs() <= 1.0e-9,
            "{}Y swap: est={est}, expected={}",
            d.n,
            d.rate / 100.0
        );
    }

    let mut prev = vars.settlement;
    for h in &helpers {
        let pillar = h.pillar_date();
        let mid = prev + (pillar - prev) / 2;
        let r1 = curve
            .forward_rate(
                prev,
                pillar,
                &dc,
                Compounding::Continuous,
                Frequency::Annual,
                true,
            )
            .unwrap()
            .rate();
        let r2 = curve
            .forward_rate(
                prev,
                mid,
                &dc,
                Compounding::Continuous,
                Frequency::Annual,
                true,
            )
            .unwrap()
            .rate();
        assert!((r1 - r2).abs() > 1.0e-4);
        prev = pillar;
    }

    let max_date = curve.max_date();
    assert_eq!(max_date, base_arc.max_date());
    let d_minus = max_date
        .checked_add_period(Period::new(-1, TimeUnit::Years))
        .unwrap();
    let d_plus = max_date
        .checked_add_period(Period::new(1, TimeUnit::Years))
        .unwrap();
    let r1 = curve
        .forward_rate(
            d_minus,
            max_date,
            &dc,
            Compounding::Continuous,
            Frequency::Annual,
            true,
        )
        .unwrap()
        .rate();
    let r2 = curve
        .forward_rate(
            max_date,
            d_plus,
            &dc,
            Compounding::Continuous,
            Frequency::Annual,
            true,
        )
        .unwrap()
        .rate();
    let br1 = base_arc
        .forward_rate(
            d_minus,
            max_date,
            &dc,
            Compounding::Continuous,
            Frequency::Annual,
            true,
        )
        .unwrap()
        .rate();
    let br2 = base_arc
        .forward_rate(
            max_date,
            d_plus,
            &dc,
            Compounding::Continuous,
            Frequency::Annual,
            true,
        )
        .unwrap()
        .rate();
    assert!(((r1 - br1) - (r2 - br2)).abs() <= 1.0e-9);

    assert_eq!(curve.dates().len(), helpers.len() + 1);
    assert_eq!(curve.times().len(), helpers.len() + 1);
    assert_eq!(curve.data().len(), helpers.len() + 1);
    let nodes = curve.nodes();
    assert_eq!(nodes.len(), helpers.len() + 1);
    assert_eq!(curve.dates()[0], vars.settlement);
    assert!((curve.times()[0] - 0.0).abs() < 1e-15);
    assert!((curve.data()[0] - 1.0).abs() < 1e-15);
    assert_eq!(nodes[0], (vars.settlement, 1.0));
    for i in 0..helpers.len() {
        assert_eq!(curve.dates()[i + 1], helpers[i].pillar_date());
        assert!(
            (curve.times()[i + 1] - curve.time_from_reference(helpers[i].pillar_date())).abs()
                < 1e-15
        );
        assert_eq!(nodes[i + 1], (curve.dates()[i + 1], curve.data()[i + 1]));
    }

    let mut raw_curve = SpreadDiscountCurve::new(
        curve.base_curve().clone(),
        curve.dates().to_vec(),
        curve.data().to_vec(),
    )
    .unwrap();
    raw_curve.enable_extrapolation();

    let max_years = spread_swap_data.last().unwrap().n;
    for yr in 0..(max_years + 3) {
        let d = vars
            .settlement
            .checked_add_period(Period::new(yr, TimeUnit::Years))
            .unwrap();
        let d1 = curve.discount(d, true).unwrap();
        let d2 = raw_curve.discount(d, true).unwrap();
        assert!((d1 - d2).abs() <= 1.0e-9);
    }
}

#[test]
fn test_piecewise_spread_yield_curve() {
    check_piecewise_spread_yield_curve_impl(YieldBootstrapSolver::Iterative(
        IterativeBootstrap::default(),
    ));
    check_piecewise_spread_yield_curve_impl(YieldBootstrapSolver::Global(
        GlobalBootstrap::default(),
    ));
}

#[test]
#[expect(clippy::too_many_lines)]
fn test_iterative_bootstrap_retries() {
    let asof = Date::from_ymd(2019, Month::September, 25).unwrap();
    let ts_dc = DayCounter::new(Actual365Fixed::new());

    let usd_dates = vec![
        Date::from_ymd(2019, Month::September, 25).unwrap(),
        Date::from_ymd(2019, Month::September, 26).unwrap(),
        Date::from_ymd(2019, Month::October, 8).unwrap(),
        Date::from_ymd(2019, Month::October, 16).unwrap(),
        Date::from_ymd(2019, Month::October, 22).unwrap(),
        Date::from_ymd(2019, Month::October, 30).unwrap(),
        Date::from_ymd(2019, Month::December, 2).unwrap(),
        Date::from_ymd(2019, Month::December, 31).unwrap(),
        Date::from_ymd(2020, Month::January, 29).unwrap(),
        Date::from_ymd(2020, Month::March, 2).unwrap(),
        Date::from_ymd(2020, Month::March, 31).unwrap(),
        Date::from_ymd(2020, Month::April, 29).unwrap(),
        Date::from_ymd(2020, Month::May, 29).unwrap(),
        Date::from_ymd(2020, Month::July, 1).unwrap(),
        Date::from_ymd(2020, Month::July, 29).unwrap(),
        Date::from_ymd(2020, Month::August, 31).unwrap(),
        Date::from_ymd(2020, Month::September, 30).unwrap(),
    ];
    let usd_dfs = vec![
        1.000000000,
        0.999940837,
        0.999309357,
        0.998894646,
        0.998574816,
        0.998162528,
        0.996552511,
        0.995197584,
        0.993915264,
        0.992530008,
        0.991329696,
        0.990179606,
        0.989005698,
        0.987751691,
        0.986703371,
        0.985495036,
        0.984413446,
    ];
    let usd_yts: Arc<dyn YieldTermStructure> = Arc::new(
        DiscountCurve::with_interpolator(
            usd_dates,
            usd_dfs,
            ts_dc.clone(),
            Calendar::new(rustingale_time::calendars::NullCalendar::new()),
            &LogLinear,
        )
        .unwrap(),
    );

    let ars_spot = simple_quote(56.881);
    let ars_fwd_points = [
        (Period::new(1, TimeUnit::Months), 8.5157),
        (Period::new(2, TimeUnit::Months), 12.7180),
        (Period::new(3, TimeUnit::Months), 17.8310),
        (Period::new(6, TimeUnit::Months), 30.3680),
        (Period::new(9, TimeUnit::Months), 45.5520),
        (Period::new(1, TimeUnit::Years), 60.7370),
    ];

    let us_cal = Calendar::new(UnitedStates::new(UnitedStatesMarket::GovernmentBond));
    let start_date = us_cal
        .advance(
            us_cal.adjust(asof, BusinessDayConvention::Following),
            2,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();

    let mut instruments: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = Vec::new();
    let mut dated_instruments: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = Vec::new();
    for (p, pts) in ars_fwd_points {
        let ars_fwd = simple_quote(pts);
        instruments.push(Arc::new(
            FxSwapRateHelper::new(
                ars_fwd.clone(),
                ars_spot.clone(),
                &FxSwapTenor {
                    tenor: p,
                    fixing_days: 2,
                    calendar: us_cal.clone(),
                    convention: BusinessDayConvention::Following,
                    end_of_month: false,
                    trading_calendar: None,
                },
                true,
                usd_yts.clone(),
                asof,
            )
            .unwrap(),
        ));
        let end_d = us_cal
            .advance_period(start_date, p, BusinessDayConvention::Following, false)
            .unwrap();
        dated_instruments.push(Arc::new(FxSwapRateHelper::from_dates(
            ars_fwd,
            ars_spot.clone(),
            start_date,
            end_d,
            true,
            usd_yts.clone(),
        )));
    }

    let fail_res = PiecewiseYieldCurve::from_reference_date(
        asof,
        instruments.clone(),
        ts_dc.clone(),
        Vec::new(),
        Vec::new(),
        LogLinear,
        YieldBootstrapTrait::Discount,
        YieldBootstrapSolver::Iterative(IterativeBootstrap::default()),
    );
    let err = fail_res.unwrap_err().to_string();
    assert!(
        err.contains("1st iteration: failed at 1st alive instrument"),
        "unexpected error: {err}"
    );

    let ib = IterativeBootstrap::default().with_max_attempts(5);
    let ars_yts = PiecewiseYieldCurve::from_reference_date(
        asof,
        instruments,
        ts_dc.clone(),
        Vec::new(),
        Vec::new(),
        LogLinear,
        YieldBootstrapTrait::Discount,
        YieldBootstrapSolver::Iterative(ib),
    )
    .unwrap();

    let spot_date = Date::from_ymd(2019, Month::September, 27).unwrap();
    let spot_df_ars = ars_yts.discount(spot_date, false).unwrap();

    let one_year_fwd_date = Date::from_ymd(2020, Month::September, 28).unwrap();
    let spot_df_usd = usd_yts.discount(spot_date, false).unwrap();
    let one_year_df_usd = usd_yts.discount(one_year_fwd_date, false).unwrap();
    let one_year_df_ars = ars_yts.discount(one_year_fwd_date, false).unwrap();

    let calc_fwd = (spot_df_ars * ars_spot.value().unwrap() / one_year_df_ars)
        / (spot_df_usd / one_year_df_usd);
    let exp_fwd = ars_spot.value().unwrap() + ars_fwd_points[5].1;
    assert!(
        (calc_fwd - exp_fwd).abs() <= 1.0e-10,
        "calc_fwd={calc_fwd}, exp_fwd={exp_fwd}"
    );

    let dated_ars_yts = PiecewiseYieldCurve::from_reference_date(
        asof,
        dated_instruments,
        ts_dc,
        Vec::new(),
        Vec::new(),
        LogLinear,
        YieldBootstrapTrait::Discount,
        YieldBootstrapSolver::Iterative(ib),
    )
    .unwrap();
    assert_eq!(ars_yts.dates(), dated_ars_yts.dates());
    for &d in ars_yts.dates() {
        let df1 = ars_yts.discount(d, false).unwrap();
        let df2 = dated_ars_yts.discount(d, false).unwrap();
        assert!(((df1 - df2) / df1).abs() * 100.0 <= 1.0e-6);
    }
}

#[test]
#[expect(clippy::too_many_lines)]
fn test_custom_futures_helpers() {
    let vars = CommonVars::new(None);
    let start_date1 = vars.today + 60;
    let price1 = 97.0;
    let length1 = 2;
    let convention = BusinessDayConvention::ModifiedFollowing;
    let end_of_month = true;
    let dc = DayCounter::new(Actual360::new());
    let target = Calendar::new(Target::new());

    let start_date2 = vars.today + 120;
    let end_date2 = start_date2 + 45;
    let price2 = 96.5;

    let start_date3 = vars.today + 180;
    let index = Euribor3M::new().into_ibor();
    let price3 = 96.0;

    let helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = vec![
        Arc::new(
            FuturesRateHelper::from_length(
                simple_quote(price1),
                start_date1,
                length1,
                &target,
                convention,
                end_of_month,
                &dc,
                None,
                FuturesType::Custom,
            )
            .unwrap(),
        ),
        Arc::new(
            FuturesRateHelper::from_dates(
                simple_quote(price2),
                start_date2,
                Some(end_date2),
                &dc,
                None,
                FuturesType::Custom,
            )
            .unwrap(),
        ),
        Arc::new(
            FuturesRateHelper::from_index(
                simple_quote(price3),
                start_date3,
                &index,
                None,
                FuturesType::Custom,
            )
            .unwrap(),
        ),
    ];

    let curve = PiecewiseYieldCurve::from_reference_date(
        vars.today,
        helpers,
        dc.clone(),
        Vec::new(),
        Vec::new(),
        BackwardFlat,
        YieldBootstrapTrait::ForwardRate,
        YieldBootstrapSolver::Iterative(IterativeBootstrap::default()),
    )
    .unwrap();

    let end_date1 = target
        .advance(
            start_date1,
            length1 as Integer,
            TimeUnit::Months,
            convention,
            end_of_month,
        )
        .unwrap();
    let calc1 = curve
        .forward_rate(
            start_date1,
            end_date1,
            &dc,
            Compounding::Simple,
            Frequency::Annual,
            false,
        )
        .unwrap()
        .rate();
    assert!((calc1 - (100.0 - price1) / 100.0).abs() <= 1.0e-8);

    let calc2 = curve
        .forward_rate(
            start_date2,
            end_date2,
            &dc,
            Compounding::Simple,
            Frequency::Annual,
            false,
        )
        .unwrap()
        .rate();
    assert!((calc2 - (100.0 - price2) / 100.0).abs() <= 1.0e-8);

    let end_date3 = index
        .fixing_calendar()
        .advance_period(
            start_date3,
            index.tenor(),
            index.business_day_convention(),
            false,
        )
        .unwrap();
    let calc3 = curve
        .forward_rate(
            start_date3,
            end_date3,
            &dc,
            Compounding::Simple,
            Frequency::Annual,
            false,
        )
        .unwrap()
        .rate();
    assert!((calc3 - (100.0 - price3) / 100.0).abs() <= 1.0e-8);
}

#[test]
fn test_swap_helpers_with_once_frequency() {
    let today = Date::from_ymd(2023, Month::May, 15).unwrap();
    let mex = Calendar::new(Mexico::default());
    let index = Arc::new(IborIndex::new(
        "TestIndex",
        Period::new(4, TimeUnit::Weeks),
        1,
        MXNCurrency::new(),
        mex.clone(),
        BusinessDayConvention::Following,
        false,
        DayCounter::new(Actual360::new()),
    ));
    let r = simple_quote(0.02);

    assert!(
        SwapRateHelper::new(
            r.clone(),
            index,
            SwapRateHelperTerms::tenor(
                Period::new(4, TimeUnit::Weeks),
                mex,
                Frequency::Once,
                BusinessDayConvention::Following,
                DayCounter::new(Actual360::new())
            ),
            today
        )
        .is_ok()
    );

    assert!(
        OisRateHelper::new(
            r,
            Arc::new(Estr::new().into_overnight()),
            OisRateHelperTerms {
                payment_frequency: Frequency::Once,
                ..OisRateHelperTerms::tenor(Some(2), Period::new(4, TimeUnit::Weeks))
            },
            today
        )
        .is_ok()
    );
}

#[test]
fn test_deposit_for_dates() {
    let vars = CommonVars::new(None);
    let fixing_date = vars
        .calendar
        .adjust(vars.today, BusinessDayConvention::Following);
    let helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = DEPOSIT_DATA
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let idx = Euribor::new(Period::new(d.n, d.units)).unwrap().into_ibor();
            Arc::new(
                DepositRateHelper::from_fixing_date(vars.rates[i].clone(), fixing_date, &idx)
                    .unwrap(),
            ) as Arc<dyn BootstrapHelper<dyn YieldTermStructure>>
        })
        .collect();

    let curve: Arc<dyn YieldTermStructure> = Arc::new(
        PiecewiseYieldCurve::from_reference_date(
            vars.settlement,
            helpers,
            DayCounter::new(Actual365Fixed::new()),
            Vec::new(),
            Vec::new(),
            Linear,
            YieldBootstrapTrait::ZeroYield,
            YieldBootstrapSolver::Iterative(IterativeBootstrap::default()),
        )
        .unwrap(),
    );

    for d in DEPOSIT_DATA {
        let idx = Euribor::with_forwarding(Period::new(d.n, d.units), Some(curve.clone()))
            .unwrap()
            .into_ibor();
        let expected = d.rate / 100.0;
        let estimated = idx.fixing(vars.today, vars.today, false).unwrap();
        assert!((expected - estimated).abs() <= 1.0e-9);
    }
}

#[test]
fn test_fra_for_dates() {
    let vars = CommonVars::new(None);
    let euribor6m = Euribor6M::new().into_ibor();
    let helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = FRA_DATA
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let start = vars
                .calendar
                .advance(
                    vars.settlement,
                    d.n,
                    d.units,
                    euribor6m.business_day_convention(),
                    euribor6m.end_of_month(),
                )
                .unwrap();
            let end = vars
                .calendar
                .advance(
                    vars.settlement,
                    d.n + 3,
                    d.units,
                    euribor6m.business_day_convention(),
                    euribor6m.end_of_month(),
                )
                .unwrap();
            Arc::new(
                FraRateHelper::new(
                    vars.fra_rates[i].clone(),
                    FraStart::Dates { start, end },
                    &euribor6m,
                    FraHelperOptions {
                        use_indexed_coupon: false,
                        ..FraHelperOptions::default()
                    },
                    vars.today,
                )
                .unwrap(),
            ) as Arc<dyn BootstrapHelper<dyn YieldTermStructure>>
        })
        .collect();

    let curve: Arc<dyn YieldTermStructure> = Arc::new(
        PiecewiseYieldCurve::from_reference_date(
            vars.settlement,
            helpers,
            DayCounter::new(Actual365Fixed::new()),
            Vec::new(),
            Vec::new(),
            Linear,
            YieldBootstrapTrait::ZeroYield,
            YieldBootstrapSolver::Iterative(IterativeBootstrap::default()),
        )
        .unwrap(),
    );

    for d in FRA_DATA {
        let start = vars
            .calendar
            .advance(
                vars.settlement,
                d.n,
                d.units,
                euribor6m.business_day_convention(),
                euribor6m.end_of_month(),
            )
            .unwrap();
        let end = vars
            .calendar
            .advance(
                vars.settlement,
                d.n + 3,
                d.units,
                euribor6m.business_day_convention(),
                euribor6m.end_of_month(),
            )
            .unwrap();
        let t = euribor6m.day_counter().year_fraction(start, end);
        let estimated =
            (curve.discount(start, false).unwrap() / curve.discount(end, false).unwrap() - 1.0) / t;
        assert!((d.rate / 100.0 - estimated).abs() <= 1.0e-9);
    }
}

#[test]
#[expect(clippy::too_many_lines)]
fn test_dated_swap_helpers() {
    let today = Date::from_ymd(2024, Month::October, 28).unwrap();
    let dated_swaps = [
        (
            Date::from_ymd(2024, Month::November, 1).unwrap(),
            Date::from_ymd(2025, Month::November, 1).unwrap(),
            4.54,
        ),
        (
            Date::from_ymd(2024, Month::October, 15).unwrap(),
            Date::from_ymd(2026, Month::October, 15).unwrap(),
            4.63,
        ),
        (
            Date::from_ymd(2024, Month::October, 28).unwrap(),
            Date::from_ymd(2029, Month::November, 1).unwrap(),
            4.99,
        ),
        (
            Date::from_ymd(2024, Month::November, 4).unwrap(),
            Date::from_ymd(2034, Month::November, 4).unwrap(),
            5.47,
        ),
        (
            Date::from_ymd(2024, Month::October, 11).unwrap(),
            Date::from_ymd(2044, Month::October, 11).unwrap(),
            5.89,
        ),
    ];

    let history = FixingHistory::new();
    let euribor6m_base = Euribor6M::new()
        .with_fixing_history(history.clone())
        .into_ibor();
    for (d, val) in [
        (Date::from_ymd(2024, Month::October, 9).unwrap(), 0.0447),
        (Date::from_ymd(2024, Month::October, 11).unwrap(), 0.045),
        (Date::from_ymd(2024, Month::October, 24).unwrap(), 0.0442),
    ] {
        history
            .add_fixing(
                &euribor6m_base.name(),
                d,
                val,
                |dt| euribor6m_base.is_valid_fixing_date(dt),
                true,
            )
            .unwrap();
    }

    let cal = Calendar::new(Target::new());
    let dc30 = DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis));
    let euribor6m_arc = Arc::new(euribor6m_base.clone());

    let helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = dated_swaps
        .iter()
        .map(|&(start, end, q)| {
            Arc::new(
                SwapRateHelper::new(
                    simple_quote(q / 100.0),
                    euribor6m_arc.clone(),
                    SwapRateHelperTerms::dates(
                        start,
                        end,
                        cal.clone(),
                        Frequency::Annual,
                        BusinessDayConvention::Unadjusted,
                        dc30.clone(),
                    ),
                    today,
                )
                .unwrap(),
            ) as Arc<dyn BootstrapHelper<dyn YieldTermStructure>>
        })
        .collect();

    let curve: Arc<dyn YieldTermStructure> = Arc::new(
        PiecewiseYieldCurve::from_reference_date(
            today,
            helpers,
            DayCounter::new(Actual365Fixed::new()),
            Vec::new(),
            Vec::new(),
            Linear,
            YieldBootstrapTrait::ZeroYield,
            YieldBootstrapSolver::Iterative(IterativeBootstrap::default()),
        )
        .unwrap(),
    );

    let euribor6m_fwd = Arc::new(euribor6m_base.clone_with_forwarding(Some(curve.clone())));
    for (start, end, q) in dated_swaps {
        let est = vanilla_swap_fair_rate_dates(
            today,
            start,
            end,
            cal.clone(),
            Frequency::Annual,
            BusinessDayConvention::Unadjusted,
            &dc30,
            cal.clone(),
            euribor6m_fwd.clone(),
            &*curve,
        )
        .unwrap();
        assert!(
            (q / 100.0 - est).abs() <= 1.0e-9,
            "swap {start}..{end}: est={est}, expected={}",
            q / 100.0
        );
    }
}

#[test]
#[expect(clippy::too_many_lines)]
fn test_swap_rate_helper_with_coupon_pricer() {
    let today = Date::from_ymd(2020, Month::June, 15).unwrap();
    let swap_data = [
        Datum {
            n: 2,
            units: TimeUnit::Years,
            rate: 0.015,
        },
        Datum {
            n: 5,
            units: TimeUnit::Years,
            rate: 0.020,
        },
        Datum {
            n: 10,
            units: TimeUnit::Years,
            rate: 0.025,
        },
        Datum {
            n: 20,
            units: TimeUnit::Years,
            rate: 0.030,
        },
    ];
    let target = Calendar::new(Target::new());
    let vol: Arc<dyn OptionletVolatilityStructure> = Arc::new(ConstantOptionletVolatility::new(
        today,
        target.clone(),
        BusinessDayConvention::Following,
        0.20,
        DayCounter::new(Actual365Fixed::new()),
        VolatilityType::ShiftedLognormal,
        0.0,
    ));
    let pricer_concrete = Arc::new(BlackIborCouponPricer::new(Some(vol)));
    let pricer: Arc<dyn FloatingRateCouponPricer> = pricer_concrete.clone();

    let relinkable = Arc::new(RelinkableYieldTermStructure::new_empty());
    let index = Arc::new(Euribor6M::with_forwarding(Some(relinkable.clone())).into_ibor());
    let dc30 = DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis));

    let mut concrete_helpers = Vec::with_capacity(swap_data.len());
    for d in swap_data {
        let h = SwapRateHelper::new(
            simple_quote(d.rate),
            index.clone(),
            SwapRateHelperTerms {
                coupon_pricer: Some(pricer.clone()),
                ..SwapRateHelperTerms::tenor(
                    Period::new(d.n, d.units),
                    target.clone(),
                    Frequency::Annual,
                    BusinessDayConvention::ModifiedFollowing,
                    dc30.clone(),
                )
            },
            today,
        )
        .unwrap();
        for cf in h.swap().floating_leg() {
            let ic = cf.as_any().downcast_ref::<IborCoupon>().unwrap();
            assert!(
                ic.pricer().is_some(),
                "pricer not attached to floating leg coupon"
            );
        }
        concrete_helpers.push(h);
    }

    let rate_helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = concrete_helpers
        .into_iter()
        .map(|h| Arc::new(h) as Arc<dyn BootstrapHelper<dyn YieldTermStructure>>)
        .collect();
    let curve: Arc<dyn YieldTermStructure> = Arc::new(
        PiecewiseYieldCurve::from_reference_date(
            today,
            rate_helpers,
            DayCounter::new(Actual365Fixed::new()),
            Vec::new(),
            Vec::new(),
            LogLinear,
            YieldBootstrapTrait::Discount,
            YieldBootstrapSolver::Iterative(IterativeBootstrap::default()),
        )
        .unwrap(),
    );
    relinkable.link_to(curve.clone());

    for d in swap_data {
        let start = target
            .advance(
                today,
                index.fixing_days() as Integer,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        let mat = start.checked_add_period(Period::new(d.n, d.units)).unwrap();
        let fixed_sched = MakeSchedule::new()
            .from(start)
            .to(mat)
            .with_tenor(Period::new(1, TimeUnit::Years))
            .with_calendar(target.clone())
            .with_convention(BusinessDayConvention::ModifiedFollowing)
            .with_termination_date_convention(BusinessDayConvention::ModifiedFollowing)
            .backwards()
            .build()
            .unwrap();
        let float_sched = MakeSchedule::new()
            .from(start)
            .to(mat)
            .with_tenor(index.tenor())
            .with_calendar(target.clone())
            .with_convention(index.business_day_convention())
            .with_termination_date_convention(index.business_day_convention())
            .backwards()
            .build()
            .unwrap();
        let fixed_leg = rustingale_cashflows::FixedRateLeg::new(fixed_sched)
            .with_notional(1.0)
            .with_coupon_rate(d.rate, dc30.clone(), Compounding::Simple, Frequency::Annual)
            .unwrap()
            .with_payment_adjustment(BusinessDayConvention::ModifiedFollowing)
            .build()
            .unwrap();
        let float_leg = IborLeg::new(float_sched, index.clone())
            .with_notional(1.0)
            .build()
            .unwrap();
        let pricer_dyn: Arc<dyn FloatingRateCouponPricer> = pricer_concrete.clone();
        set_coupon_pricer(&float_leg, pricer_dyn).unwrap();
        let fixed_npv = CashFlows::npv(&fixed_leg, &*curve, false, None, None, today).unwrap();
        let float_npv = CashFlows::npv(&float_leg, &*curve, false, None, None, today).unwrap();
        let npv = float_npv - fixed_npv;
        assert!(npv.abs() <= 1.0e-6, "tenor {}Y NPV={npv}", d.n);
    }
}

#[test]
fn test_helper_dates_from_non_business_evaluation_date() {
    let today = Date::from_ymd(2026, Month::June, 20).unwrap(); // Saturday
    let euribor6m = Euribor6M::new().into_ibor();
    let cal = euribor6m.fixing_calendar();
    let expected_spot = cal
        .advance(
            today,
            euribor6m.fixing_days() as Integer,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();

    let depo = DepositRateHelper::new(
        simple_quote(0.03),
        Period::new(6, TimeUnit::Months),
        euribor6m.fixing_days(),
        cal.clone(),
        euribor6m.business_day_convention(),
        euribor6m.end_of_month(),
        euribor6m.day_counter().clone(),
        today,
    )
    .unwrap();
    assert_eq!(depo.earliest_date(), expected_spot);

    let fra = FraRateHelper::new(
        simple_quote(0.03),
        FraStart::Period(Period::new(3, TimeUnit::Months)),
        &euribor6m,
        FraHelperOptions::default(),
        today,
    )
    .unwrap();
    let expected_fra_start = cal
        .advance(
            expected_spot,
            3,
            TimeUnit::Months,
            euribor6m.business_day_convention(),
            euribor6m.end_of_month(),
        )
        .unwrap();
    assert_eq!(fra.earliest_date(), expected_fra_start);

    let bma_cal: Calendar = JointCalendar::new(
        vec![
            BMAIndex::default().fixing_calendar(),
            USDLibor::new(Period::new(3, TimeUnit::Months))
                .unwrap()
                .fixing_calendar(),
        ],
        JointCalendarRule::JoinHolidays,
    )
    .into();
    let bma_helper = BMASwapRateHelper::new(
        simple_quote(0.75),
        Period::new(5, TimeUnit::Years),
        3,
        &bma_cal,
        Period::from_frequency(Frequency::Quarterly).unwrap(),
        BusinessDayConvention::Following,
        DayCounter::new(Actual360::new()),
        Arc::new(BMAIndex::default()),
        Arc::new(
            USDLibor::new(Period::new(3, TimeUnit::Months))
                .unwrap()
                .into_ibor(),
        ),
        today,
    )
    .unwrap();
    let expected_bma_start = bma_cal
        .advance(
            today,
            3,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    assert_eq!(bma_helper.earliest_date(), expected_bma_start);
}

#[test]
fn test_bma_helper_swap() {
    let today = Date::from_ymd(2024, Month::January, 15).unwrap();
    let bma_cal: Calendar = JointCalendar::new(
        vec![
            BMAIndex::default().fixing_calendar(),
            USDLibor::new(Period::new(3, TimeUnit::Months))
                .unwrap()
                .fixing_calendar(),
        ],
        JointCalendarRule::JoinHolidays,
    )
    .into();
    let bma_index = Arc::new(BMAIndex::default());
    let usd3m = Arc::new(
        USDLibor::new(Period::new(3, TimeUnit::Months))
            .unwrap()
            .into_ibor(),
    );

    let helper1 = BMASwapRateHelper::new(
        simple_quote(0.75),
        Period::new(5, TimeUnit::Years),
        2,
        &bma_cal,
        Period::from_frequency(Frequency::Quarterly).unwrap(),
        BusinessDayConvention::Following,
        DayCounter::new(Actual360::new()),
        bma_index.clone(),
        usd3m.clone(),
        today,
    )
    .unwrap();
    assert_eq!(
        helper1.swap().start_date().unwrap(),
        helper1.earliest_date()
    );
    assert_eq!(helper1.swap().bma_leg().len(), 20);

    let next_month = bma_cal
        .advance(
            today,
            1,
            TimeUnit::Months,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let helper2 = BMASwapRateHelper::new(
        simple_quote(0.75),
        Period::new(5, TimeUnit::Years),
        2,
        &bma_cal,
        Period::from_frequency(Frequency::Quarterly).unwrap(),
        BusinessDayConvention::Following,
        DayCounter::new(Actual360::new()),
        bma_index,
        usd3m,
        next_month,
    )
    .unwrap();
    assert_ne!(
        helper2.swap().start_date().unwrap(),
        helper1.swap().start_date().unwrap()
    );
    assert_eq!(
        helper2.swap().start_date().unwrap(),
        helper2.earliest_date()
    );

    let _ = AverageBMALeg::new;
    let _ = Leg::new();
    let _ = DiscountFactor::default();
}
