//! Italian government bonds, amortizing floating-rate bonds and the
//! Rendistato index. QuantLib has no tests for them; the expected values
//! come from C++ programs run against QuantLib 1.44.

use std::sync::Arc;

use rustingale_cashflows::{AnalyticHaganPricer, YieldCurveModel, set_coupon_pricer};
use rustingale_core::{Compounding, Quote, Real, SimpleQuote};
use rustingale_engines::{
    DiscountingBondEngine, RendistatoCalculator, RendistatoEquivalentSwapLengthQuote,
    RendistatoEquivalentSwapSpreadQuote,
};
use rustingale_indexes::{Euribor, EuriborSwapIsdaFixA, IborIndex, Index};
use rustingale_instruments::{
    AmortizingCmsRateBond, AmortizingCmsRateBondTerms, AmortizingFloatingRateBond,
    AmortizingFloatingRateBondTerms, Bond, Btp, Ccteu, ExCoupon, PricingEngine, RendistatoBasket,
    RendistatoBond, YieldSolverOptions, placeholder_start_date,
};
use rustingale_termstructures::{
    ConstantSwaptionVolatility, FlatForward, VolatilityType, YieldTermStructure,
};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::{Actual360, Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, InterestRate,
    Month, Period, Schedule, TimeUnit,
};

fn date(day: i32, month: Month, year: i32) -> Date {
    Date::new(day, month, year).unwrap()
}

fn today() -> Date {
    date(15, Month::March, 2011)
}

fn target() -> Calendar {
    Calendar::new(Target::new())
}

fn flat(rate: Real) -> Arc<dyn YieldTermStructure> {
    let day_counter = DayCounter::new(Actual365Fixed::new());
    Arc::new(FlatForward::continuous(today(), rate, day_counter).unwrap())
}

fn euribor_6m() -> Arc<IborIndex> {
    let tenor = Period::new(6, TimeUnit::Months);
    let index = Euribor::with_forwarding(tenor, Some(flat(0.03)))
        .unwrap()
        .into_ibor();
    index
        .add_fixing(date(13, Month::October, 2010), 0.0124, false)
        .unwrap();
    index
        .add_fixing(date(11, Month::March, 2011), 0.013, false)
        .unwrap();
    Arc::new(index)
}

fn assert_close(actual: Real, expected: Real, tolerance: Real) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "got {actual}, expected {expected}"
    );
}

fn solver() -> YieldSolverOptions {
    YieldSolverOptions {
        accuracy: 1.0e-8,
        ..YieldSolverOptions::default()
    }
}

/// The clean and dirty prices on the 2.5% curve.
fn prices(bond: &Bond) -> (Real, Real) {
    let results = DiscountingBondEngine::new(flat(0.025), today())
        .calculate(bond)
        .unwrap();
    (
        bond.clean_price(&results, today()).unwrap(),
        bond.dirty_price(&results, today()).unwrap(),
    )
}

fn assert_flows(bond: &Bond, expected: &[(Date, Real)]) {
    assert_eq!(bond.cashflows().len(), expected.len());
    for (flow, &(date, amount)) in bond.cashflows().iter().zip(expected) {
        assert_eq!(flow.date(), date);
        assert_close(flow.amount(today()).unwrap(), amount, 1e-12);
    }
}

#[test]
fn btp_matches_cpp() {
    let maturity = date(1, Month::August, 2021);
    let btp = Btp::new(
        maturity,
        0.0375,
        date(1, Month::February, 2011),
        Some(date(1, Month::March, 2011)),
    )
    .unwrap();
    let bond = btp.bond();
    let settlement = bond.settlement_date(today()).unwrap();
    let later = date(27, Month::June, 2011);
    assert_eq!(settlement, date(17, Month::March, 2011));

    // rounded to five decimals
    let accrued = |d| bond.accrued_amount(Some(d), today()).unwrap();
    assert_close(accrued(settlement), 0.4558, 1e-15);
    assert_close(accrued(later), 1.51243, 1e-15);

    let y = |btp: &Btp, d| btp.yield_rate(91.5, d, today(), solver()).unwrap();
    assert_close(y(&btp, settlement), 0.048_551_879_339_834_8, 1e-14);
    assert_close(y(&btp, later), 0.048_796_864_963_707_6, 1e-14);
    assert_close(
        bond.settlement_value_at(91.5, today()).unwrap(),
        91.9558,
        1e-12,
    );
    let five_percent = InterestRate::new(
        0.05,
        Btp::day_counter(),
        Compounding::Compounded,
        Frequency::Annual,
    )
    .unwrap();
    assert_close(
        bond.clean_price_from_yield(&five_percent, settlement, today())
            .unwrap(),
        90.420_952_014_936,
        1e-11,
    );
    let (clean, dirty) = prices(bond);
    assert_close(clean, 111.191_885_527_059, 1e-10);
    assert_close(dirty, 111.647_685_527_059, 1e-10);

    // the non-par redemption, on a bond whose start is not known
    let start = placeholder_start_date(maturity, today()).unwrap();
    assert_eq!(start, date(1, Month::August, 2010));
    let btp = Btp::with_redemption(maturity, 0.0375, 99.999, start, None).unwrap();
    assert_close(y(&btp, settlement), 0.048_551_064_972_638_5, 1e-14);
    assert!(placeholder_start_date(maturity, maturity).is_err());
}

#[test]
fn ccteu_matches_cpp() {
    let ccteu = Ccteu::new(
        date(15, Month::October, 2017),
        0.0080,
        euribor_6m(),
        date(15, Month::October, 2010),
        None,
    )
    .unwrap();
    let bond = ccteu.bond();
    assert_close(bond.accrued_amount(None, today()).unwrap(), 0.867, 1e-15);
    let (clean, dirty) = prices(bond);
    assert_close(clean, 107.813_957_063_562, 1e-10);
    assert_close(dirty, 108.680_957_063_562, 1e-10);
    let flows = bond.cashflows();
    assert_eq!(flows.len(), 15);
    for (flow, amount) in flows
        .iter()
        .zip([1.031_333_333_333_33, 1.922_269_790_443_85])
    {
        assert_close(flow.amount(today()).unwrap(), amount, 1e-12);
    }
}

fn schedule(start: Date, end: Date, tenor: Period, convention: BusinessDayConvention) -> Schedule {
    let rule = DateGenerationRule::Backward;
    Schedule::new(
        start,
        end,
        tenor,
        target(),
        convention,
        convention,
        rule,
        false,
        None,
        None,
    )
    .unwrap()
}

#[test]
fn amortizing_floater_matches_cpp() {
    let terms = AmortizingFloatingRateBondTerms {
        fixing_days: Some(2),
        gearings: vec![1.1],
        spreads: vec![0.002],
        ex_coupon: Some(ExCoupon {
            period: Period::new(7, TimeUnit::Days),
            calendar: Some(target()),
            convention: BusinessDayConvention::Unadjusted,
            end_of_month: false,
        }),
        redemptions: vec![100.0, 101.0],
        payment_lag: 1,
        ..AmortizingFloatingRateBondTerms::new(
            2,
            vec![100.0, 90.0, 90.0, 60.0, 30.0],
            schedule(
                today(),
                date(15, Month::March, 2014),
                Period::new(6, TimeUnit::Months),
                BusinessDayConvention::ModifiedFollowing,
            ),
            euribor_6m(),
            DayCounter::new(Actual360::new()),
        )
    };
    let floater = AmortizingFloatingRateBond::new(terms).unwrap();
    let bond = floater.bond();
    let dates = [
        date(16, Month::September, 2011),
        date(16, Month::March, 2012),
        date(18, Month::September, 2012),
        date(18, Month::March, 2013),
        date(17, Month::September, 2013),
        date(18, Month::March, 2014),
    ];
    assert_flows(
        bond,
        &[
            (dates[0], 0.833_111_111_111_111),
            // C++ ignores the first of the two redemptions: 10.1
            (dates[0], 10.0),
            (dates[1], 1.583_063_501_267_06),
            (dates[2], 1.618_107_419_476_98),
            (dates[2], 30.3),
            (dates[3], 1.037_858_460_647_76),
            (dates[3], 30.3),
            (dates[4], 0.536_448_473_806_547),
            (dates[5], 0.527_687_833_755_692),
            (dates[5], 30.3),
        ],
    );
    assert_eq!(bond.notionals(), [100.0, 90.0, 60.0, 30.0, 0.0]);
    let discount_curve = flat(0.025);
    let value = DiscountingBondEngine::new(Arc::clone(&discount_curve), today())
        .calculate(bond)
        .unwrap()
        .value;
    let first_redemption = 0.1 * discount_curve.discount(dates[0], false).unwrap();
    assert_close(value, 101.968_449_436_61 - first_redemption, 1e-10);
}

#[test]
fn amortizing_cms_bond_matches_cpp() {
    let discount_curve = flat(0.025);
    let index = EuriborSwapIsdaFixA::with_curves(
        Period::new(5, TimeUnit::Years),
        Some(flat(0.03)),
        Some(Arc::clone(&discount_curve)),
    )
    .unwrap()
    .into_swap_index();
    let terms = AmortizingCmsRateBondTerms {
        fixing_days: Some(2),
        gearings: vec![0.9],
        spreads: vec![0.001],
        redemptions: vec![102.0],
        ..AmortizingCmsRateBondTerms::new(
            2,
            vec![100.0, 80.0, 50.0],
            schedule(
                date(15, Month::September, 2011),
                date(15, Month::September, 2014),
                Period::new(1, TimeUnit::Years),
                BusinessDayConvention::Following,
            ),
            Arc::new(index),
            DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis)),
        )
    };
    let bond = AmortizingCmsRateBond::new(terms).unwrap();
    let volatility = ConstantSwaptionVolatility::new(
        today(),
        target(),
        BusinessDayConvention::Following,
        0.2,
        DayCounter::new(Actual365Fixed::new()),
        VolatilityType::ShiftedLognormal,
        0.0,
    );
    let pricer = AnalyticHaganPricer::new(
        Arc::new(volatility),
        YieldCurveModel::Standard,
        Arc::new(SimpleQuote::new(0.0)),
    );
    set_coupon_pricer(bond.bond().cashflows(), Arc::new(pricer)).unwrap();
    let dates = [
        date(17, Month::September, 2012),
        date(16, Month::September, 2013),
        date(15, Month::September, 2014),
    ];
    assert_flows(
        bond.bond(),
        &[
            (dates[0], 2.859_499_048_959_36),
            (dates[0], 20.4),
            (dates[1], 2.272_684_829_931_36),
            (dates[1], 30.6),
            (dates[2], 1.423_867_963_997_77),
            (dates[2], 51.0),
        ],
    );
    let value = DiscountingBondEngine::new(discount_curve, today())
        .calculate(bond.bond())
        .unwrap()
        .value;
    assert_close(value, 101.293_656_228_267, 1e-10);
}

fn basket(prices: [Real; 3]) -> RendistatoBasket {
    let bonds = [
        ((1, Month::August, 2014), 0.0425, (1, Month::February, 2004)),
        ((1, Month::March, 2020), 0.0425, (1, Month::September, 2009)),
        ((1, Month::August, 2023), 0.0475, (1, Month::February, 2008)),
    ]
    .into_iter()
    .zip([20_000.0, 15_000.0, 10_000.0])
    .zip(prices)
    .map(
        |(((end, rate, start), outstanding), price)| RendistatoBond {
            btp: Arc::new(
                Btp::new(
                    date(end.0, end.1, end.2),
                    rate,
                    date(start.0, start.1, start.2),
                    None,
                )
                .unwrap(),
            ),
            outstanding,
            clean_price: Arc::new(SimpleQuote::new(price)),
        },
    )
    .collect();
    RendistatoBasket::new(bonds).unwrap()
}

#[test]
fn rendistato_matches_cpp() {
    let basket = basket([101.2, 96.4, 94.1]);
    assert_close(basket.outstanding(), 45_000.0, 0.0);
    assert_close(basket.weights().nth(1).unwrap(), 1.0 / 3.0, 1e-15);

    let calculator =
        RendistatoCalculator::new(&basket, &euribor_6m(), &flat(0.025), today()).unwrap();
    assert_close(calculator.yield_rate(), 0.045_541_733_180_791_3, 1e-12);
    assert_close(calculator.duration(), 5.708_046_660_314_37, 1e-9);
    for (y, expected) in calculator.yields().iter().zip([
        0.039_037_418_436_027_8,
        0.048_026_751_791_789_9,
        0.054_822_834_753_820_4,
    ]) {
        assert_close(*y, expected, 1e-12);
    }
    for (d, expected) in calculator.durations().iter().zip([
        3.049_996_792_385_35,
        7.154_955_720_789_71,
        8.853_782_805_459_42,
    ]) {
        assert_close(*d, expected, 1e-9);
    }

    // one, two, ... years up to the first swap longer than the basket
    let expected = [
        (0.030_500_487_434_344_5, 0.973_060_992_829_766),
        (0.030_459_006_079_646_3, 1.914_855_362_491_52),
        (0.030_445_103_219_085_6, 2.828_850_539_604_84),
        (0.030_438_153_960_728_8, 3.715_866_928_679_2),
        (0.030_450_048_149_287_3, 4.576_491_247_867_88),
        (0.030_444_734_500_765_9, 5.411_769_855_560_57),
        (0.030_440_974_695_747, 6.222_424_267_884_72),
    ];
    assert_eq!(calculator.swaps().len(), expected.len());
    for (swap, (rate, duration)) in calculator.swaps().iter().zip(expected) {
        assert_close(swap.rate, rate, 1e-14);
        assert_close(swap.duration, duration, 1e-9);
    }
    let equivalent = calculator.equivalent_swap();
    assert_close(equivalent.length, 6.0, 0.0);
    assert_close(equivalent.bond_yield, 0.030_456_104_498_193_8, 1e-12);

    let calculator = Arc::new(calculator);
    let length = RendistatoEquivalentSwapLengthQuote::new(Arc::clone(&calculator));
    let spread = RendistatoEquivalentSwapSpreadQuote::new(calculator);
    assert!(length.is_valid() && spread.is_valid());
    assert_close(length.value().unwrap(), 6.0, 0.0);
    assert_close(spread.value().unwrap(), 0.015_096_998_680_025_4, 1e-12);
}

#[test]
fn rendistato_baskets_are_checked() {
    assert!(RendistatoBasket::new(Vec::new()).is_err());
    let with_outstanding = |amount| {
        let mut bond = basket([100.0; 3]).bonds()[0].clone();
        bond.outstanding = amount;
        RendistatoBasket::new(vec![bond])
    };
    assert!(with_outstanding(1.0).is_ok());
    assert!(with_outstanding(0.0).is_err());
    assert!(with_outstanding(-1.0).is_err());
}
