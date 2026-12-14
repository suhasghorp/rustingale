//! `HistoricalRatesAnalysis` and `HistoricalForwardRatesAnalysis`, which QuantLib doesn't
//! test. The expected values come from `tools/quantlib-defects/historical_rates.cpp`, run
//! against QuantLib 1.44.

use std::sync::Arc;

use rustingale_core::{Real, Size};
use rustingale_engines::historical_forward_rates::{
    HistoricalForwardRatesAnalysis, HistoricalForwardRatesTerms,
};
use rustingale_indexes::{
    Euribor, EuriborSwapIsdaFixA, FixingHistory, IborIndex, Index, InterestRateIndex, SwapIndex,
};
use rustingale_math::interpolations::LogLinear;
use rustingale_math::statistics::SequenceStatistics;
use rustingale_models::marketmodels::HistoricalRatesAnalysis;
use rustingale_termstructures::yields::YieldBootstrapTrait;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, Month, Period, TimeUnit};

struct History {
    ibor: Vec<IborIndex>,
    swaps: Vec<SwapIndex>,
}

const START: (u32, Month, i32) = (1, Month::January, 2024);
const END: (u32, Month, i32) = (30, Month::June, 2024);

fn date((d, m, y): (u32, Month, i32)) -> Date {
    Date::new(d.try_into().unwrap(), m, y).unwrap()
}

impl History {
    /// Daily fixings of four indexes over half a year, but for a swap rate on 6 February.
    fn new() -> Self {
        let history = FixingHistory::default();
        let ibor: Vec<IborIndex> = [3, 6]
            .map(|n| {
                Euribor::new(Period::new(n, TimeUnit::Months))
                    .unwrap()
                    .into_ibor()
                    .with_fixing_history(history.clone())
            })
            .into();
        let swaps: Vec<SwapIndex> = [2, 5]
            .map(|n| {
                EuriborSwapIsdaFixA::new(Period::new(n, TimeUnit::Years))
                    .unwrap()
                    .with_fixing_history(history.clone())
                    .into()
            })
            .into();
        let result = Self { ibor, swaps };
        let calendar = result.ibor[0].fixing_calendar();
        let mut n = 0;
        let mut day = date(START);
        while day <= date(END) {
            if calendar.is_business_day(day) {
                n += 1;
                for (i, index) in result.all().iter().enumerate() {
                    if n == 26 && i == 2 {
                        continue;
                    }
                    let rate = 0.03
                        + 0.002 * i as Real
                        + 0.003 * (0.1 * Real::from(n) + i as Real).sin()
                        + 0.0001 * Real::from((n * 7 + 3 * i as i32) % 11);
                    index.add_fixing(day, rate, false).unwrap();
                }
            }
            day += 1;
        }
        result
    }

    fn all(&self) -> Vec<Arc<dyn InterestRateIndex>> {
        let mut all: Vec<Arc<dyn InterestRateIndex>> = Vec::new();
        for index in &self.ibor {
            all.push(Arc::new(index.clone()));
        }
        for index in &self.swaps {
            all.push(Arc::new(index.clone()));
        }
        all
    }
}

#[track_caller]
fn assert_close(found: &[Real], expected: &[Real], tolerance: Real) {
    assert_eq!(found.len(), expected.len());
    for (f, e) in found.iter().zip(expected) {
        assert!(
            (f - e).abs() < tolerance,
            "{found:?}, expected {expected:?}"
        );
    }
}

/// The correlations below the diagonal, row by row.
fn correlations(statistics: &SequenceStatistics) -> Vec<Real> {
    let matrix = statistics.correlation().unwrap();
    (0..matrix.rows())
        .flat_map(|i| (0..i).map(move |j| (i, j)))
        .map(|ij: (Size, Size)| matrix[ij])
        .collect()
}

const WEEK: Period = Period::new(1, TimeUnit::Weeks);

#[test]
fn test_historical_rates_analysis() {
    let history = History::new();
    let analysis =
        HistoricalRatesAnalysis::new(date(START), date(END), WEEK, &history.all()).unwrap();
    let statistics = analysis.statistics();
    assert_eq!(statistics.samples(), 24);
    let [(skipped, reason)] = analysis.skipped_dates() else {
        panic!("{:?}", analysis.skipped_dates());
    };
    assert_eq!(*skipped, date((6, Month::February, 2024)));
    assert!(reason.to_string().contains("Missing"), "{reason}");
    assert_close(
        &statistics.mean().unwrap(),
        &[
            -0.001_411_012_763_085_86,
            -0.000_568_390_553_012_184,
            0.001_706_549_489_713_84,
            0.001_328_745_496_325_02,
        ],
        1e-14,
    );
    assert_close(
        &statistics.standard_deviation().unwrap(),
        &[
            0.036_422_969_956_421_5,
            0.037_792_324_898_635_3,
            0.032_638_556_879_098_9,
            0.034_889_586_537_948_7,
        ],
        1e-14,
    );
    assert_close(
        &correlations(statistics),
        &[
            0.468_076_709_861_642,
            -0.267_372_729_962_333,
            0.541_123_620_757_953,
            -0.868_236_400_379_126,
            -0.420_754_277_373_214,
            0.341_076_416_986_99,
        ],
        1e-12,
    );
}

#[test]
fn test_historical_rates_analysis_errors() {
    let history = History::new();
    let standing_still = Period::new(0, TimeUnit::Weeks);
    assert!(
        HistoricalRatesAnalysis::new(date(START), date(END), standing_still, &history.all())
            .is_err()
    );
    assert!(HistoricalRatesAnalysis::new(date(START), date(END), WEEK, &[]).is_err());
}

#[test]
fn test_historical_forward_rates_analysis() {
    let history = History::new();
    let mut terms = HistoricalForwardRatesTerms {
        start_date: date(START),
        end_date: date(END),
        step: WEEK,
        forward_index: Arc::new(history.ibor[1].clone()),
        initial_gap: Period::new(1, TimeUnit::Months),
        horizon: Period::new(4, TimeUnit::Years),
        ibor_indexes: history.ibor.clone(),
        swap_indexes: history.swaps.clone(),
        curve_day_counter: DayCounter::new(Actual365Fixed::new()),
        curve_accuracy: 1e-12,
    };
    let analyze = |terms: &HistoricalForwardRatesTerms| {
        HistoricalForwardRatesAnalysis::new(terms, YieldBootstrapTrait::Discount, &LogLinear)
            .unwrap()
    };
    let analysis = analyze(&terms);
    let statistics = analysis.statistics();
    assert_eq!(statistics.samples(), 24);
    assert_eq!(analysis.skipped_dates().len(), 1);
    assert_eq!(analysis.failed_dates(), []);
    let periods = analysis.fixing_periods();
    assert_eq!(periods.len(), 8);
    assert_eq!(periods[7], Period::new(43, TimeUnit::Months));
    assert_close(
        &statistics.mean().unwrap(),
        &[
            2.662_333_257_948_12e-5,
            0.002_745_927_126_080_73,
            0.002_758_495_891_825_68,
            0.002_397_534_469_035_05,
            0.001_825_831_472_881_86,
            0.001_811_993_521_707_16,
            0.001_825_831_472_881_82,
            0.001_814_274_080_151_6,
        ],
        1e-11,
    );
    assert_close(
        &statistics.standard_deviation().unwrap(),
        &[
            0.037_729_621_467_335_7,
            0.037_982_049_518_631_7,
            0.037_976_853_128_678_6,
            0.034_524_262_007_916_2,
            0.054_927_646_218_973_9,
            0.054_896_454_079_857_3,
            0.054_927_646_218_972_6,
            0.054_900_542_857_427,
        ],
        1e-11,
    );
    assert_close(
        &correlations(statistics)[..6],
        &[
            0.499_661_338_868_777,
            0.499_205_491_093_36,
            0.999_998_926_174_109,
            0.346_064_359_582_925,
            0.968_403_558_675_637,
            0.968_518_585_462_622,
        ],
        1e-9,
    );

    // The last rates end beyond the curve.
    terms.horizon = Period::new(6, TimeUnit::Years);
    let analysis = analyze(&terms);
    assert_eq!(analysis.statistics().samples(), 0);
    assert_eq!(analysis.skipped_dates().len(), 1);
    assert_eq!(analysis.failed_dates().len(), 25);
}
