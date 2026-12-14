//! Port of QuantLib `test-suite/rangeaccrual.cpp`, with reference rates
//! generated with QuantLib 1.44. The swaption volatility structures that the
//! C++ fixture also builds are not used by its test cases.

use std::sync::Arc;

use rustingale_cashflows::{
    Coupon, FloatingRateCoupon, RangeAccrualFloatersCoupon, RangeAccrualPricerByBgm,
};
use rustingale_core::{Rate, Real};
use rustingale_indexes::{Euribor6M, IborIndex, Index, InterestRateIndex};
use rustingale_math::interpolations::Linear;
use rustingale_termstructures::volatility::{
    FlatSmileSection, InterpolatedSmileSection, SmileSection, VolatilityType,
};
use rustingale_termstructures::yields::{YieldTermStructure, ZeroCurve};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{BusinessDayConvention, Date, DayCounter, MakeSchedule, Period, TimeUnit};

#[path = "rangeaccrual/data.rs"]
mod data;

const INFINITE_LOWER_STRIKE: Rate = 1e-9;
const INFINITE_UPPER_STRIKE: Rate = 1.0;

struct Contract {
    nominal: Real,
    gearing: Real,
    spread: Rate,
    lower: Rate,
    upper: Rate,
}

impl Contract {
    /// One plain floating payment while the index is in `[lower, upper]`.
    const fn unit(lower: Rate, upper: Rate) -> Self {
        Self {
            nominal: 1.0,
            gearing: 1.0,
            spread: 0.0,
            lower,
            upper,
        }
    }
}

struct Market {
    today: Date,
    start: Date,
    end: Date,
    curve: Arc<dyn YieldTermStructure>,
    index: Arc<IborIndex>,
    /// Smiles at the start and at the end of the accrual period: one flat
    /// pair and one interpolated pair.
    smiles: [[Arc<dyn SmileSection>; 2]; 2],
}

impl Market {
    fn new() -> Self {
        let date = |serial| Date::from_serial(serial).unwrap();
        let today = date(39_147); // 6 March 2007
        let (start, end) = (date(42_800), date(42_984)); // 6 March and 6 September 2017
        let curve: Arc<dyn YieldTermStructure> = Arc::new(
            ZeroCurve::new(
                data::CURVE_DATES.map(date).to_vec(),
                data::ZERO_RATES.to_vec(),
                DayCounter::new(Actual365Fixed::new()),
            )
            .unwrap(),
        );
        let index = Arc::new(Euribor6M::with_forwarding(Some(Arc::clone(&curve))).into_ibor());

        let day_counter = index.day_counter().clone();
        let flat = |expiry| -> Arc<dyn SmileSection> {
            Arc::new(
                FlatSmileSection::from_date(
                    expiry,
                    0.1,
                    day_counter.clone(),
                    today,
                    None,
                    VolatilityType::ShiftedLognormal,
                    0.0,
                )
                .unwrap(),
            )
        };
        let strikes: Vec<Rate> = (0..1000).map(|i| 0.003 + Real::from(i) / 1000.0).collect();
        let interpolated = |expiry, std_devs: &[Real]| -> Arc<dyn SmileSection> {
            Arc::new(
                InterpolatedSmileSection::from_date(
                    expiry,
                    strikes.clone(),
                    std_devs,
                    Some(0.0),
                    day_counter.clone(),
                    &Linear,
                    today,
                    VolatilityType::ShiftedLognormal,
                    0.0,
                    false,
                )
                .unwrap(),
            )
        };
        let smiles = [
            [flat(start), flat(end)],
            [
                interpolated(start, &data::STD_DEVS_ON_EXPIRY),
                interpolated(end, &data::STD_DEVS_ON_PAYMENT),
            ],
        ];
        Self {
            today,
            start,
            end,
            curve,
            index,
            smiles,
        }
    }

    fn coupon(&self, contract: &Contract) -> RangeAccrualFloatersCoupon {
        let observations = MakeSchedule::new()
            .from(self.start)
            .to(self.end)
            .with_tenor(Period::new(1, TimeUnit::Days))
            .with_calendar(Target::new())
            .with_convention(BusinessDayConvention::ModifiedFollowing)
            .with_termination_date_convention(BusinessDayConvention::ModifiedFollowing)
            .forwards()
            .build()
            .unwrap();
        RangeAccrualFloatersCoupon::new(
            self.end,
            contract.nominal,
            Arc::clone(&self.index),
            self.start,
            self.end,
            2,
            self.index.day_counter().clone(),
            contract.gearing,
            contract.spread,
            Some(self.start),
            Some(self.end),
            observations,
            contract.lower,
            contract.upper,
        )
        .unwrap()
    }

    fn pricer(
        &self,
        smile: usize,
        correlation: Real,
        with_smile: bool,
        by_call_spread: bool,
    ) -> Arc<RangeAccrualPricerByBgm> {
        let [on_expiry, on_payment] = &self.smiles[smile];
        Arc::new(RangeAccrualPricerByBgm::new(
            correlation,
            Arc::clone(on_expiry),
            Arc::clone(on_payment),
            with_smile,
            by_call_spread,
        ))
    }

    /// The four pricers of the C++ cases.
    fn smile_pricers(&self) -> impl Iterator<Item = (String, Arc<RangeAccrualPricerByBgm>)> {
        [(0, true), (0, false), (1, true), (1, false)]
            .into_iter()
            .map(|(smile, by_call_spread)| {
                (
                    format!("smile {smile}, call spread {by_call_spread}"),
                    self.pricer(smile, 1.0, true, by_call_spread),
                )
            })
    }

    fn price(&self, pricer: &Arc<RangeAccrualPricerByBgm>, lower: Rate, upper: Rate) -> Real {
        let coupon = self.coupon(&Contract::unit(lower, upper));
        coupon.set_pricer(Some(pricer.clone())).unwrap();
        coupon.price(self.curve.as_ref(), self.today).unwrap()
    }
}

#[test]
fn test_infinite_range() {
    let market = Market::new();
    let coupon = market.coupon(&Contract::unit(
        INFINITE_LOWER_STRIKE,
        INFINITE_UPPER_STRIKE,
    ));
    let fixing = market
        .index
        .fixing(coupon.fixing_date().unwrap(), market.today, false)
        .unwrap();
    for (name, pricer) in market.smile_pricers() {
        coupon.set_pricer(Some(pricer)).unwrap();
        let rate = coupon.rate(market.today).unwrap();
        assert!(
            (rate - fixing).abs() <= 2e-8,
            "{name}: rate {rate} against fixing {fixing}"
        );
    }
}

#[test]
fn test_price_monotonicity_with_respect_to_lower_strike() {
    let market = Market::new();
    for (name, pricer) in market.smile_pricers() {
        let mut previous = 100.0;
        for k in 1..100 {
            let strike = 0.005 + Real::from(k) * 0.001;
            let price = market.price(&pricer, strike, INFINITE_UPPER_STRIKE);
            assert!(
                price < previous,
                "{name}: {price} at {strike} is not below {previous}"
            );
            previous = price;
        }
    }
}

#[test]
fn test_price_monotonicity_with_respect_to_upper_strike() {
    let market = Market::new();
    for (name, pricer) in market.smile_pricers() {
        let mut previous = 0.0;
        for k in 1..95 {
            let strike = 0.006 + Real::from(k) * 0.001;
            let price = market.price(&pricer, 0.004, strike);
            assert!(
                price >= previous,
                "{name}: {price} at {strike} is below {previous}"
            );
            previous = price;
        }
    }
}

/// Rates with gearing 0.8 and spread 1% in three ranges, for every mode of
/// the pricer and two correlations.
#[test]
fn test_rates_match_quantlib() {
    // Smile, with smile, by call spread, correlation, rates in each range.
    type Row = (usize, bool, bool, Real, [Rate; 3]);
    const RANGES: [(Rate, Rate); 3] = [(0.03, 0.05), (0.045, 0.06), (0.004, 0.04)];
    const FLAT_CORRELATED: [Rate; 3] = [
        0.028_657_193_570_899,
        0.021_924_883_306_713_4,
        0.022_062_820_181_737_1,
    ];
    const FLAT_DECORRELATED: [Rate; 3] = [
        0.029_151_181_379_351_4,
        0.021_645_193_684_814_5,
        0.022_923_303_472_288_1,
    ];
    let rows: [Row; 12] = [
        (0, true, true, 1.0, FLAT_CORRELATED),
        (0, true, true, 0.6, FLAT_DECORRELATED),
        (0, true, false, 1.0, FLAT_CORRELATED),
        (0, true, false, 0.6, FLAT_DECORRELATED),
        (0, false, true, 1.0, FLAT_CORRELATED),
        (0, false, true, 0.6, FLAT_DECORRELATED),
        (0, false, false, 1.0, FLAT_CORRELATED),
        (0, false, false, 0.6, FLAT_DECORRELATED),
        (
            1,
            true,
            true,
            1.0,
            [
                0.026_862_227_828_161_7,
                0.026_088_874_274_462_5,
                0.018_919_451_313_024_6,
            ],
        ),
        (
            1,
            true,
            true,
            0.6,
            [
                0.027_540_368_796_878_9,
                0.025_942_242_535_449_7,
                0.019_496_051_770_961_4,
            ],
        ),
        (
            1,
            true,
            false,
            1.0,
            [
                0.026_869_403_793_300_2,
                0.026_100_046_520_352_4,
                0.018_944_526_990_242_5,
            ],
        ),
        (
            1,
            true,
            false,
            0.6,
            [
                0.027_548_346_200_308_8,
                0.025_953_704_237_277_7,
                0.019_520_989_209_170_7,
            ],
        ),
    ];
    let market = Market::new();
    for (smile, with_smile, by_call_spread, correlation, rates) in rows {
        let pricer = market.pricer(smile, correlation, with_smile, by_call_spread);
        for ((lower, upper), expected) in RANGES.into_iter().zip(rates) {
            let coupon = market.coupon(&Contract {
                nominal: 100.0,
                gearing: 0.8,
                spread: 0.01,
                lower,
                upper,
            });
            assert_eq!(coupon.observations_no(), 128);
            coupon.set_pricer(Some(pricer.clone())).unwrap();
            let rate = coupon.rate(market.today).unwrap();
            // A call spread divides rounding errors by its width of 1e-8.
            assert!(
                (rate - expected).abs() <= 1e-10,
                "smile {smile} ({with_smile}), call spread {by_call_spread}, correlation \
                 {correlation}, range {lower}-{upper}: {rate} against {expected}"
            );
        }
    }
}
