//! Port of QuantLib `test-suite/bermudanswaption.cpp`.
//!
//! C++ relinks one curve handle; here each fixture builds its own curve,
//! indexes and swaps, and the evaluation date goes to the engines. The
//! cached values are C++'s at-par-coupon ones (the library default).

use std::sync::Arc;

use rustingale_core::{Rate, Real};
use rustingale_engines::{
    DiscountingSwapEngine, FdG2SwaptionEngine, FdHullWhiteSwaptionEngine, MakeVanillaSwap,
    TreeSwaptionEngine,
};
use rustingale_indexes::ibor::{Eonia, Euribor};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex, OvernightIndex, RateAveragingType};
use rustingale_instruments::{
    OvernightIndexedSwap, OvernightIndexedSwapTerms, PricingEngine, SettlementMethod,
    SettlementType, SwapType, Swaption, SwaptionUnderlying, VanillaSwap, VanillaSwapTerms,
};
use rustingale_models::{G2, HullWhite};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::daycounters::{Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Exercise, Frequency,
    Month, Period, Schedule, TimeUnit,
};

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

fn act365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn flat(reference: Date, rate: Rate) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(reference, rate, act365()).unwrap())
}

/// C++ `CommonVars`: a payer 1x5 swap of 1000, annual unadjusted 30/360
/// fixed leg against semiannual Euribor 6M.
struct CommonVars {
    today: Date,
    calendar: Calendar,
    start: Date,
    maturity: Date,
    index: Arc<IborIndex>,
    term_structure: Arc<dyn YieldTermStructure>,
}

const NOMINAL: Real = 1000.0;

impl CommonVars {
    /// The suite's market as of `today`, settling on `settlement`, on a
    /// flat 4.875825% curve.
    fn new(today: Date, settlement: Date) -> Self {
        let term_structure = flat(settlement, 0.048_758_25);
        let index = Arc::new(
            Euribor::with_forwarding(
                Period::new(6, TimeUnit::Months),
                Some(Arc::clone(&term_structure)),
            )
            .unwrap()
            .into_ibor(),
        );
        let calendar = index.fixing_calendar();
        let advance = |d: Date| {
            calendar
                .advance(
                    d,
                    1,
                    TimeUnit::Years,
                    BusinessDayConvention::Following,
                    false,
                )
                .unwrap()
        };
        let start = advance(settlement);
        let maturity = calendar
            .advance(
                start,
                5,
                TimeUnit::Years,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        Self {
            today,
            calendar,
            start,
            maturity,
            index,
            term_structure,
        }
    }

    fn schedule(&self, frequency: Frequency, convention: BusinessDayConvention) -> Schedule {
        Schedule::new(
            self.start,
            self.maturity,
            Period::from_frequency(frequency).unwrap(),
            self.calendar.clone(),
            convention,
            convention,
            DateGenerationRule::Forward,
            false,
            None,
            None,
        )
        .unwrap()
    }

    fn fixed_schedule(&self) -> Schedule {
        self.schedule(Frequency::Annual, BusinessDayConvention::Unadjusted)
    }

    fn floating_schedule(&self) -> Schedule {
        self.schedule(
            Frequency::Semiannual,
            BusinessDayConvention::ModifiedFollowing,
        )
    }

    fn make_swap(&self, fixed_rate: Rate) -> VanillaSwap {
        VanillaSwap::new(vanilla_terms(self, fixed_rate)).unwrap()
    }

    fn atm_rate(&self) -> Rate {
        let swap = self.make_swap(0.0);
        let results = DiscountingSwapEngine::new(Arc::clone(&self.term_structure), self.today)
            .calculate(&swap)
            .unwrap();
        swap.fair_rate(&results).unwrap()
    }

    fn eonia(&self) -> Arc<OvernightIndex> {
        Arc::new(Eonia::with_forwarding(Some(Arc::clone(&self.term_structure))).into_overnight())
    }

    /// C++'s OIS with the vanilla swap's schedules, rate averaging and
    /// lockout as given.
    fn make_ois(
        &self,
        fixed_rate: Rate,
        averaging: RateAveragingType,
        lockout: u32,
    ) -> OvernightIndexedSwap {
        let mut terms = OvernightIndexedSwapTerms::new(
            SwapType::Payer,
            NOMINAL,
            self.floating_schedule(),
            fixed_rate,
            DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis)),
            self.eonia(),
        );
        terms.fixed_schedule = self.fixed_schedule();
        terms.averaging_method = averaging;
        terms.lockout_days = lockout;
        // the C++ cases taking only the default arguments pay Following,
        // the one naming them ModifiedFollowing
        OvernightIndexedSwap::new(terms).unwrap()
    }

    fn hull_white(&self) -> Arc<HullWhite> {
        Arc::new(HullWhite::new(Arc::clone(&self.term_structure), 0.048_696, 0.005_890_4).unwrap())
    }
}

/// The suite's payer swap terms.
fn vanilla_terms(vars: &CommonVars, fixed_rate: Rate) -> VanillaSwapTerms {
    VanillaSwapTerms {
        swap_type: SwapType::Payer,
        nominal: NOMINAL,
        fixed_schedule: vars.fixed_schedule(),
        fixed_rate,
        fixed_day_count: DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis)),
        floating_schedule: vars.floating_schedule(),
        ibor_index: Arc::clone(&vars.index),
        spread: 0.0,
        floating_day_count: vars.index.day_counter().clone(),
        payment_convention: None,
        use_indexed_coupons: None,
    }
}

/// Bermudan exercise on the fixed coupons' accrual starts.
fn exercise_on_fixed_starts(swap: &rustingale_instruments::FixedVsFloatingSwap) -> Exercise {
    let dates = swap
        .fixed_leg()
        .iter()
        .map(|cf| cf.as_coupon().unwrap().accrual_start_date())
        .collect();
    Exercise::bermudan(dates, false).unwrap()
}

fn bermudan(swap: impl Into<SwaptionUnderlying>, exercise: &Exercise) -> Swaption {
    Swaption::physical(swap, exercise.clone())
}

fn npv(
    engine: &impl PricingEngine<Swaption, Results = rustingale_instruments::SwaptionResults>,
    swaption: &Swaption,
) -> Real {
    engine.calculate(swaption).unwrap().value
}

fn feb_2002() -> CommonVars {
    CommonVars::new(
        date(15, Month::February, 2002),
        date(19, Month::February, 2002),
    )
}

#[test]
fn test_cached_values() {
    let vars = feb_2002();
    let atm_rate = vars.atm_rate();
    let swaps = [
        vars.make_swap(0.8 * atm_rate),
        vars.make_swap(atm_rate),
        vars.make_swap(1.2 * atm_rate),
    ];
    let model = vars.hull_white();
    let exercise = exercise_on_fixed_starts(swaps[1].fixed_vs_floating());
    let tree = TreeSwaptionEngine::new(Arc::clone(&model), 50, vars.today);
    let fdm = FdHullWhiteSwaptionEngine::new(Arc::clone(&model), vars.today);
    let tolerance = 1.0e-4;

    let tree_values = [42.2460, 12.9069, 2.4985];
    let fdm_values = [42.2091, 12.8864, 2.4437];
    for ((swap, tree_value), fdm_value) in swaps.iter().zip(tree_values).zip(fdm_values) {
        let swaption = bermudan(swap, &exercise);
        let calculated = npv(&tree, &swaption);
        assert!(
            (calculated - tree_value).abs() <= tolerance,
            "tree: {calculated} vs {tree_value}"
        );
        let calculated = npv(&fdm, &swaption);
        assert!(
            (calculated - fdm_value).abs() <= tolerance,
            "FD: {calculated} vs {fdm_value}"
        );
    }

    // exercise ten days earlier: the tree snaps the coupon dates onto it
    let shifted = Exercise::bermudan(
        exercise
            .dates()
            .iter()
            .map(|&d| {
                vars.calendar
                    .adjust(d - 10, BusinessDayConvention::Following)
            })
            .collect(),
        false,
    )
    .unwrap();
    let shifted_values = [42.1849, 12.7736, 2.4379];
    for (swap, expected) in swaps.iter().zip(shifted_values) {
        let calculated = npv(&tree, &bermudan(swap, &shifted));
        assert!(
            (calculated - expected).abs() <= tolerance,
            "shifted tree: {calculated} vs {expected}"
        );
    }
}

#[test]
fn test_cached_g2_values() {
    let vars = CommonVars::new(
        date(15, Month::September, 2016),
        date(19, Month::September, 2016),
    );
    let atm_rate = vars.atm_rate();
    let model = Arc::new(
        G2::new(
            Arc::clone(&vars.term_structure),
            0.1,
            0.01,
            0.2,
            0.013,
            -0.5,
        )
        .unwrap(),
    );
    let fdm = FdG2SwaptionEngine::new(Arc::clone(&model), vars.today)
        .with_t_grid(50)
        .with_grids(75, 75)
        .with_damping_steps(0)
        .with_inv_eps(1e-3);
    let tree = TreeSwaptionEngine::new(Arc::clone(&model), 50, vars.today);

    let expected_fdm = [103.227, 54.6502, 20.0469, 5.26924, 1.07093];
    let expected_tree = [103.248, 54.6726, 20.1685, 5.44118, 1.12737];
    let tol = 0.005;
    for (i, s) in [0.5, 0.75, 1.0, 1.25, 1.5].into_iter().enumerate() {
        let swap = vars.make_swap(s * atm_rate);
        let swaption = bermudan(&swap, &exercise_on_fixed_starts(swap.fixed_vs_floating()));
        let calculated = npv(&fdm, &swaption);
        assert!(
            (calculated - expected_fdm[i]).abs() <= tol,
            "G2 FD: {calculated} vs {}",
            expected_fdm[i]
        );
        let calculated = npv(&tree, &swaption);
        assert!(
            (calculated - expected_tree[i]).abs() <= tol,
            "G2 tree: {calculated} vs {}",
            expected_tree[i]
        );
    }
}

#[test]
fn test_tree_engine_time_snapping() {
    let today = date(8, Month::July, 2021);
    let term_structure = flat(today, 0.02);
    let index = Arc::new(
        Euribor::with_forwarding(
            Period::new(3, TimeUnit::Months),
            Some(Arc::clone(&term_structure)),
        )
        .unwrap()
        .into_ibor(),
    );
    let calendar = index.fixing_calendar();
    let effective_date = date(15, Month::May, 2025);
    let swap = MakeVanillaSwap::new(Period::new(10, TimeUnit::Years), Arc::clone(&index), today)
        .with_fixed_rate(0.05)
        .with_effective_date(effective_date)
        .with_nominal(10_000.0)
        .with_type(SwapType::Payer)
        .build()
        .unwrap();
    let model = Arc::new(HullWhite::with_defaults(Arc::clone(&term_structure)).unwrap());
    let fd = FdHullWhiteSwaptionEngine::new(Arc::clone(&model), today);
    let tree = TreeSwaptionEngine::new(Arc::clone(&model), 14 * 4 * 4, today);
    let initial_call_date = date(15, Month::May, 2030);
    for i in -10..=10 {
        let call_date = initial_call_date + i;
        if !calendar.is_business_day(call_date) {
            continue;
        }
        let exercise = Exercise::bermudan(vec![effective_date, call_date], false).unwrap();
        let swaption = bermudan(&swap, &exercise);
        let (npv_fd, npv_tree) = (npv(&fd, &swaption), npv(&tree, &swaption));
        assert!(
            (npv_tree - npv_fd).abs() <= 1.0,
            "at {call_date}: FD {npv_fd:.2}, tree {npv_tree:.2}"
        );
    }
}

fn rel_diff(a: Real, b: Real) -> Real {
    (a - b).abs() / b.abs().max(1e-10)
}

#[test]
fn test_bermudan_ois_swaption_with_hw() {
    let vars = feb_2002();
    let atm_rate = vars.atm_rate();
    let rates = [0.8 * atm_rate, atm_rate, 1.2 * atm_rate];
    let ois: Vec<_> = rates
        .iter()
        .map(|&r| vars.make_ois(r, RateAveragingType::Compound, 0))
        .collect();
    let exercise = exercise_on_fixed_starts(ois[1].fixed_vs_floating());
    let fdm = FdHullWhiteSwaptionEngine::new(vars.hull_white(), vars.today);
    let values: Vec<Real> = ois
        .iter()
        .map(|s| npv(&fdm, &bermudan(s, &exercise)))
        .collect();
    for v in &values {
        assert!(*v > 0.0, "non-positive OIS Bermudan value {v}");
    }
    assert!(
        values[0] > values[1] && values[1] > values[2],
        "not monotone: {values:?}"
    );
    for (&rate, &value) in rates.iter().zip(&values) {
        let vanilla = npv(&fdm, &bermudan(vars.make_swap(rate), &exercise));
        assert!(
            rel_diff(value, vanilla) <= 0.05,
            "OIS {value} vs vanilla {vanilla}"
        );
    }
}

#[test]
fn test_bermudan_ois_swaption_with_g2() {
    let vars = feb_2002();
    let atm_rate = vars.atm_rate();
    let ois = vars.make_ois(atm_rate, RateAveragingType::Compound, 0);
    let exercise = exercise_on_fixed_starts(ois.fixed_vs_floating());
    let model = Arc::new(G2::with_defaults(Arc::clone(&vars.term_structure)).unwrap());
    let fdm = FdG2SwaptionEngine::new(model, vars.today);
    let ois_value = npv(&fdm, &bermudan(&ois, &exercise));
    assert!(
        ois_value > 0.0,
        "non-positive OIS Bermudan value {ois_value}"
    );
    let vanilla = npv(&fdm, &bermudan(vars.make_swap(atm_rate), &exercise));
    assert!(
        rel_diff(ois_value, vanilla) <= 0.05,
        "OIS {ois_value} vs vanilla {vanilla}"
    );
}

#[test]
fn test_bermudan_ois_swaption_preserves_features() {
    let vars = feb_2002();
    let atm_rate = vars.atm_rate();
    let make = |averaging, lockout| {
        let mut ois = vars.make_ois(atm_rate, averaging, lockout);
        let mut terms = ois.terms().clone();
        terms.payment_adjustment = BusinessDayConvention::ModifiedFollowing;
        ois = OvernightIndexedSwap::new(terms).unwrap();
        ois
    };
    let compound = make(RateAveragingType::Compound, 0);
    let exercise = exercise_on_fixed_starts(compound.fixed_vs_floating());
    let fdm = FdHullWhiteSwaptionEngine::new(vars.hull_white(), vars.today);
    let compound_value = npv(&fdm, &bermudan(&compound, &exercise));
    let simple_value = npv(
        &fdm,
        &bermudan(make(RateAveragingType::Simple, 0), &exercise),
    );
    let avg_diff = (compound_value - simple_value).abs() / compound_value.max(1e-10);
    assert!(
        avg_diff >= 0.001,
        "simple {simple_value} vs compound {compound_value}"
    );
    let lockout_value = npv(
        &fdm,
        &bermudan(make(RateAveragingType::Compound, 5), &exercise),
    );
    let lock_diff = (lockout_value - compound_value).abs() / compound_value.max(1e-10);
    assert!(
        lock_diff >= 1e-8,
        "lockout {lockout_value} vs plain {compound_value}"
    );
}

// ---- Rust-only ----

/// A European swaption on the forward swap: the FD engine agrees with
/// Jamshidian's closed form, and the tree converges to it (slowly, as in
/// C++: 8.62 at 50 steps, 8.85 at 800, against 8.86).
#[test]
fn european_matches_jamshidian() {
    use rustingale_models::{JamshidianSwaptionPricer, SwaptionArguments, SwaptionPricer};
    let vars = feb_2002();
    let swap = vars.make_swap(vars.atm_rate());
    let base = swap.fixed_vs_floating();
    let exercise_date = vars.start;
    let model = vars.hull_white();
    let args = SwaptionArguments::from_legs(
        rustingale_models::SwapType::Payer,
        NOMINAL,
        0.0,
        base.fixed_leg(),
        base.floating_leg(),
        exercise_date,
        vars.today,
    )
    .unwrap();
    let jamshidian =
        JamshidianSwaptionPricer::new(Arc::new(std::sync::RwLock::new(model.as_ref().clone())))
            .npv(&args)
            .unwrap();
    let swaption = Swaption::physical(&swap, Exercise::european(exercise_date));
    let tree = npv(
        &TreeSwaptionEngine::new(Arc::clone(&model), 800, vars.today),
        &swaption,
    );
    let fd = npv(
        &FdHullWhiteSwaptionEngine::new(Arc::clone(&model), vars.today),
        &swaption,
    );
    assert!(
        (tree - jamshidian).abs() < 0.03,
        "tree {tree} vs Jamshidian {jamshidian}"
    );
    assert!(
        (fd - jamshidian).abs() < 0.005,
        "FD {fd} vs Jamshidian {jamshidian}"
    );
}

/// Payer minus receiver European swaptions is the forward swap's value
/// (to 1e-4 on the FD grid, which revalues the swap itself; the tree
/// takes the floating coupons at par instead of on Euribor's own dates), and a Bermudan is worth at least each of its European
/// exercises and at most the American one.
#[test]
fn parity_and_exercise_ordering() {
    let vars = feb_2002();
    let rate = vars.atm_rate() * 1.1;
    let payer = vars.make_swap(rate);
    let receiver = VanillaSwap::new(VanillaSwapTerms {
        swap_type: SwapType::Receiver,
        ..vanilla_terms(&vars, rate)
    })
    .unwrap();
    let model = vars.hull_white();
    let tree = TreeSwaptionEngine::new(Arc::clone(&model), 100, vars.today);
    let european = Exercise::european(vars.start);
    let swap_npv = DiscountingSwapEngine::new(Arc::clone(&vars.term_structure), vars.today)
        .calculate(&payer)
        .unwrap()
        .value;
    let parity = |engine: &dyn Fn(&Swaption) -> Real| {
        engine(&bermudan(&payer, &european)) - engine(&bermudan(&receiver, &european))
    };
    let fd_engine = FdHullWhiteSwaptionEngine::new(Arc::clone(&model), vars.today);
    let fd_parity = parity(&|s| npv(&fd_engine, s));
    assert!(
        (fd_parity - swap_npv).abs() < 1e-4,
        "FD parity {fd_parity} vs swap {swap_npv}"
    );
    let tree_parity = parity(&|s| npv(&tree, s));
    assert!(
        (tree_parity - swap_npv).abs() < 0.03,
        "tree parity {tree_parity} vs swap {swap_npv}"
    );

    let exercise = exercise_on_fixed_starts(payer.fixed_vs_floating());
    let berm = npv(&tree, &bermudan(&payer, &exercise));
    for &d in exercise.dates() {
        let euro = npv(&tree, &bermudan(&payer, &Exercise::european(d)));
        assert!(
            berm >= euro - 1e-10,
            "Bermudan {berm} < European {euro} on {d}"
        );
    }
    let berm_receiver = npv(&tree, &bermudan(&receiver, &exercise));
    assert!(berm_receiver > 0.0);
    let american =
        Exercise::american(vars.start, *exercise.dates().last().unwrap(), false).unwrap();
    let amer = npv(&tree, &bermudan(&payer, &american));
    assert!(amer >= berm - 1e-10, "American {amer} < Bermudan {berm}");

    // the FD engine agrees on the Bermudan within the tree's error (C++'s
    // cached tree and FD values differ by up to 0.04)
    let fd = npv(
        &FdHullWhiteSwaptionEngine::new(model, vars.today)
            .with_x_grid(200)
            .with_t_grid(200),
        &bermudan(&payer, &exercise),
    );
    assert!((fd - berm).abs() < 0.1, "FD {fd} vs tree {berm}");
}

/// Expired swaptions are worth nothing; unsupported inputs are errors.
#[test]
fn expiry_and_errors() {
    let vars = feb_2002();
    let swap = vars.make_swap(0.05);
    let model = vars.hull_white();
    let tree = TreeSwaptionEngine::new(Arc::clone(&model), 50, vars.today);
    let fd = FdHullWhiteSwaptionEngine::new(Arc::clone(&model), vars.today);
    let past = Swaption::physical(&swap, Exercise::european(date(1, Month::February, 2002)));
    assert!(npv(&tree, &past).abs() < 1e-15);
    assert!(npv(&fd, &past).abs() < 1e-15);

    let cash = Swaption::new(
        &swap,
        Exercise::european(vars.start),
        SettlementType::Cash,
        SettlementMethod::ParYieldCurve,
    )
    .unwrap();
    let err = tree.calculate(&cash).unwrap_err().to_string();
    assert!(err.contains("ParYieldCurve"), "{err}");

    let bare = Swaption::physical(
        swap.fixed_vs_floating().clone(),
        Exercise::european(vars.start),
    );
    let err = fd.calculate(&bare).unwrap_err().to_string();
    assert!(err.contains("vanilla or overnight-indexed"), "{err}");
    let g2 = Arc::new(G2::with_defaults(Arc::clone(&vars.term_structure)).unwrap());
    assert!(
        FdG2SwaptionEngine::new(g2, vars.today)
            .calculate(&bare)
            .is_err()
    );
    // the tree only needs the legs
    assert!(npv(&tree, &bare) > 0.0);

    // forwarding and discount curves must share their reference date
    let other = CommonVars::new(vars.today, date(20, Month::February, 2002));
    let shifted = Swaption::physical(other.make_swap(0.05), Exercise::european(other.start));
    let err = fd.calculate(&shifted).unwrap_err().to_string();
    assert!(err.contains("reference date"), "{err}");
}

/// The tree moves schedule dates within a week of an exercise onto it, so
/// its value jumps between five and six days away: before the coupon
/// date the swap starts on the exercise, after it the coupon is left out.
#[test]
fn tree_snaps_dates_within_a_week() {
    let vars = feb_2002();
    let swap = vars.make_swap(vars.atm_rate());
    let tree = TreeSwaptionEngine::new(vars.hull_white(), 50, vars.today);
    let starts = exercise_on_fixed_starts(swap.fixed_vs_floating());
    let value = |offset: i32| {
        let dates = starts.dates().iter().map(|&d| d + offset).collect();
        npv(
            &tree,
            &bermudan(&swap, &Exercise::bermudan(dates, false).unwrap()),
        )
    };
    let (before, on) = (value(-5), value(0));
    assert!(
        (before - on).abs() < 0.02,
        "snapped {before} vs on the dates {on}"
    );
    for (inside, outside) in [(-5, -6), (5, 6)] {
        let jump = (value(inside) - value(outside)).abs();
        assert!(
            jump > 0.05,
            "no snap between {inside} and {outside} days: {jump}"
        );
    }
}

/// An American exercise only applies within its window: a one-day window
/// is a European exercise.
#[test]
fn american_window_is_bounded() {
    let vars = feb_2002();
    let swap = vars.make_swap(vars.atm_rate() * 0.9);
    let tree = TreeSwaptionEngine::new(vars.hull_white(), 100, vars.today);
    let european = npv(&tree, &bermudan(&swap, &Exercise::european(vars.start)));
    let american = npv(
        &tree,
        &bermudan(
            &swap,
            &Exercise::american(vars.start, vars.start, false).unwrap(),
        ),
    );
    assert!(
        (american - european).abs() < 1e-10,
        "American {american} vs European {european}"
    );
}

/// The FD engines need forwarding and discount curves with one day
/// counter.
#[test]
fn fd_engines_check_the_day_counters() {
    use rustingale_time::daycounters::Actual360;
    let vars = feb_2002();
    let curve: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::continuous(
            vars.term_structure.reference_date(),
            0.05,
            DayCounter::new(Actual360::new()),
        )
        .unwrap(),
    );
    let index = Arc::new(
        Euribor::with_forwarding(Period::new(6, TimeUnit::Months), Some(curve))
            .unwrap()
            .into_ibor(),
    );
    let swap = VanillaSwap::new(VanillaSwapTerms {
        ibor_index: index,
        ..vanilla_terms(&vars, 0.05)
    })
    .unwrap();
    let swaption = bermudan(&swap, &Exercise::european(vars.start));
    let err = FdHullWhiteSwaptionEngine::new(vars.hull_white(), vars.today)
        .calculate(&swaption)
        .unwrap_err()
        .to_string();
    assert!(err.contains("day counter"), "{err}");
}
