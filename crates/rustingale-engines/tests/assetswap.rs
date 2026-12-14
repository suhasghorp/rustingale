//! Port of QuantLib `test-suite/assetswap.cpp`.
//!
//! The evaluation date, 24 April 2007, goes to the asset swaps (for the
//! bond's settlement and accrued) and to the engines.

use std::sync::Arc;

use rustingale_cashflows::{
    AnalyticHaganPricer, BlackIborCouponPricer, CmsLeg, FixedRateLeg, FloatingRateCouponPricer,
    IborLeg, Leg, SimpleCashFlow, YieldCurveModel, set_coupon_pricer,
};
use rustingale_core::{Compounding, Rate, Real, SimpleQuote, Spread};
use rustingale_engines::{DiscountingBondEngine, DiscountingSwapEngine};
use rustingale_indexes::ibor::{Estr, Euribor};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex, OvernightIndex, SwapIndex};
use rustingale_instruments::{
    AssetSwap, AssetSwapIndex, AssetSwapTerms, Bond, BondFunctions, CmsRateBond, CmsRateBondTerms,
    FixedRateBond, FixedRateBondTerms, FloatingRateBond, FloatingRateBondTerms, PricingEngine,
    SwapResults, ZeroCouponBond,
};
use rustingale_termstructures::volatility::VolatilityType;
use rustingale_termstructures::volatility::swaption::ConstantSwaptionVolatility;
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::{NullCalendar, Target};
use rustingale_time::daycounters::{
    Actual360, Actual365Fixed, ActualActual, ActualActualConvention, Thirty360, Thirty360Convention,
};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, Month,
    Period, Schedule, TimeUnit,
};

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

/// C++ `CommonVars`.
struct CommonVars {
    today: Date,
    face_amount: Real,
    spread: Spread,
    term_structure: Arc<dyn YieldTermStructure>,
    ibor_index: Arc<IborIndex>,
    swap_index: Arc<SwapIndex>,
    pricer: Arc<dyn FloatingRateCouponPricer>,
    cms_pricer: Arc<dyn FloatingRateCouponPricer>,
}

impl CommonVars {
    fn new() -> Self {
        let today = date(24, Month::April, 2007);
        let term_structure: Arc<dyn YieldTermStructure> = Arc::new(
            FlatForward::continuous(today, 0.05, DayCounter::new(Actual365Fixed::new())).unwrap(),
        );
        let ibor_index = Arc::new(
            Euribor::with_forwarding(
                Period::from_frequency(Frequency::Semiannual).unwrap(),
                Some(Arc::clone(&term_structure)),
            )
            .unwrap()
            .into_ibor(),
        );
        let swap_index = Arc::new(SwapIndex::new(
            "EuriborSwapIsdaFixA",
            Period::new(10, TimeUnit::Years),
            2,
            ibor_index.currency().clone(),
            ibor_index.fixing_calendar(),
            Period::from_frequency(Frequency::Annual).unwrap(),
            BusinessDayConvention::Unadjusted,
            ibor_index.day_counter().clone(),
            (*ibor_index).clone(),
        ));
        let swaption_vol = Arc::new(ConstantSwaptionVolatility::new(
            today,
            Calendar::new(NullCalendar::new()),
            BusinessDayConvention::Following,
            0.2,
            DayCounter::new(Actual365Fixed::new()),
            VolatilityType::ShiftedLognormal,
            0.0,
        ));
        let cms_pricer: Arc<dyn FloatingRateCouponPricer> = Arc::new(AnalyticHaganPricer::new(
            swaption_vol,
            YieldCurveModel::Standard,
            Arc::new(SimpleQuote::new(0.01)),
        ));
        Self {
            today,
            face_amount: 100.0,
            spread: 0.0,
            term_structure,
            ibor_index,
            swap_index,
            pricer: BlackIborCouponPricer::new(None).into_arc(),
            cms_pricer,
        }
    }

    fn ibor(&self) -> AssetSwapIndex {
        AssetSwapIndex::Ibor(Arc::clone(&self.ibor_index))
    }

    /// C++'s `DiscountingSwapEngine(termStructure, true, settlement, npvDate)`.
    fn swap_engine(&self, settlement: Date, npv_date: Date) -> DiscountingSwapEngine {
        DiscountingSwapEngine::new(Arc::clone(&self.term_structure), self.today)
            .with_include_settlement_date_flows(true)
            .with_settlement_date(settlement)
            .with_npv_date(npv_date)
    }

    fn bond_engine(&self) -> DiscountingBondEngine {
        DiscountingBondEngine::new(Arc::clone(&self.term_structure), self.today)
    }

    /// The clean price of `bond` on the flat curve.
    fn clean_price<B: AsRef<Bond> + rustingale_instruments::Instrument>(&self, bond: &B) -> Real {
        let results = self.bond_engine().calculate(bond).unwrap();
        bond.as_ref().clean_price(&results, self.today).unwrap()
    }

    fn fixed_bond(
        &self,
        schedule: Schedule,
        coupon: Rate,
        dc: DayCounter,
        issue: Date,
    ) -> FixedRateBond {
        let mut terms = FixedRateBondTerms::new(3, self.face_amount, schedule, vec![coupon], dc);
        terms.issue_date = Some(issue);
        FixedRateBond::new(terms).unwrap()
    }

    fn floating_bond(
        &self,
        schedule: Schedule,
        convention: BusinessDayConvention,
        spread: Spread,
        issue: Date,
    ) -> FloatingRateBond {
        let mut terms = FloatingRateBondTerms::new(
            3,
            self.face_amount,
            schedule,
            Arc::clone(&self.ibor_index),
            DayCounter::new(Actual360::new()),
        );
        terms.payment_convention = convention;
        terms.fixing_days = Some(2);
        terms.spreads = vec![spread];
        terms.issue_date = Some(issue);
        let bond = FloatingRateBond::new(terms).unwrap();
        set_coupon_pricer(bond.bond().cashflows(), Arc::clone(&self.pricer)).unwrap();
        bond
    }

    fn cms_bond(
        &self,
        schedule: Schedule,
        gearing: Real,
        caps: Vec<Rate>,
        floors: Vec<Rate>,
        issue: Date,
    ) -> CmsRateBond {
        let mut terms = CmsRateBondTerms::new(
            3,
            self.face_amount,
            schedule,
            Arc::clone(&self.swap_index),
            bond_basis(),
        );
        terms.fixing_days = Some(2);
        terms.gearings = vec![gearing];
        terms.caps = caps;
        terms.floors = floors;
        terms.issue_date = Some(issue);
        let bond = CmsRateBond::new(terms).unwrap();
        set_coupon_pricer(bond.bond().cashflows(), Arc::clone(&self.cms_pricer)).unwrap();
        bond
    }

    fn zero_bond(&self, maturity: Date, issue: Date) -> ZeroCouponBond {
        ZeroCouponBond::new(
            3,
            Calendar::new(Target::new()),
            self.face_amount,
            maturity,
            BusinessDayConvention::Following,
            100.0,
            Some(issue),
        )
        .unwrap()
    }
}

/// A borrowed bond, to price it with a bond engine.
struct BondRef<'a>(&'a Bond);

impl AsRef<Bond> for BondRef<'_> {
    fn as_ref(&self) -> &Bond {
        self.0
    }
}

impl rustingale_instruments::Instrument for BondRef<'_> {
    fn is_expired(&self, evaluation_date: Date) -> rustingale_core::Result<bool> {
        self.0.is_expired(evaluation_date)
    }
}

fn bond_basis() -> DayCounter {
    DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis))
}

/// A TARGET bond schedule, backward without end of month.
fn bond_schedule(
    start: Date,
    end: Date,
    frequency: Frequency,
    convention: BusinessDayConvention,
) -> Schedule {
    Schedule::new(
        start,
        end,
        Period::from_frequency(frequency).unwrap(),
        Calendar::new(Target::new()),
        convention,
        convention,
        DateGenerationRule::Backward,
        false,
        None,
        None,
    )
    .unwrap()
}

/// The bonds of the implied-value, market-spread and z-spread tests.
struct TestBonds {
    fixed1: FixedRateBond,
    fixed2: FixedRateBond,
    floating1: FloatingRateBond,
    floating2: FloatingRateBond,
    cms1: CmsRateBond,
    cms2: CmsRateBond,
    zero1: ZeroCouponBond,
    zero2: ZeroCouponBond,
}

impl TestBonds {
    fn new(vars: &CommonVars) -> Self {
        use BusinessDayConvention::{ModifiedFollowing, Unadjusted};
        let isda = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
        // DBR 4 01/04/37 (DE0001135275): maturity not on a business day
        let fixed1 = vars.fixed_bond(
            bond_schedule(
                date(4, Month::January, 2005),
                date(4, Month::January, 2037),
                Frequency::Annual,
                Unadjusted,
            ),
            0.04,
            isda,
            date(4, Month::January, 2005),
        );
        // IBRD 5 02/05/19 (IT0006527060): maturity on a business day
        let fixed2 = vars.fixed_bond(
            bond_schedule(
                date(5, Month::February, 2005),
                date(5, Month::February, 2019),
                Frequency::Annual,
                Unadjusted,
            ),
            0.05,
            bond_basis(),
            date(5, Month::February, 2005),
        );
        // ISPIM 0 09/29/13 (IT0003543847)
        let floating1 = vars.floating_bond(
            bond_schedule(
                date(29, Month::September, 2003),
                date(29, Month::September, 2013),
                Frequency::Semiannual,
                Unadjusted,
            ),
            BusinessDayConvention::Following,
            0.0056,
            date(29, Month::September, 2003),
        );
        // COE 0 09/24/18 (XS0090566539)
        let floating2 = vars.floating_bond(
            bond_schedule(
                date(24, Month::September, 2004),
                date(24, Month::September, 2018),
                Frequency::Semiannual,
                ModifiedFollowing,
            ),
            ModifiedFollowing,
            0.0025,
            date(24, Month::September, 2004),
        );
        // CRDIT 0 8/22/20 (XS0228052402): capped at 5.5%, floored at 2.5%
        let cms1 = vars.cms_bond(
            bond_schedule(
                date(22, Month::August, 2005),
                date(22, Month::August, 2020),
                Frequency::Annual,
                Unadjusted,
            ),
            1.0,
            vec![0.055],
            vec![0.025],
            date(22, Month::August, 2005),
        );
        // ISPIM 0 5/6/15 (XS0218766664): 84% of the CMS rate
        let cms2 = vars.cms_bond(
            bond_schedule(
                date(6, Month::May, 2005),
                date(6, Month::May, 2015),
                Frequency::Annual,
                Unadjusted,
            ),
            0.84,
            Vec::new(),
            Vec::new(),
            date(6, Month::May, 2005),
        );
        add_fixings(vars);
        // IBRD 0 12/20/15 (DE0004771662) and ISPIM 0 02/17/28 (IT0001200390)
        let zero1 = vars.zero_bond(
            date(20, Month::December, 2015),
            date(19, Month::December, 1985),
        );
        let zero2 = vars.zero_bond(
            date(17, Month::February, 2028),
            date(17, Month::February, 1998),
        );
        Self {
            fixed1,
            fixed2,
            floating1,
            floating2,
            cms1,
            cms2,
            zero1,
            zero2,
        }
    }

    /// Each bond with its name.
    fn all(&self) -> [(&Bond, &str); 8] {
        [
            (self.fixed1.bond(), "fixed bond 1"),
            (self.fixed2.bond(), "fixed bond 2"),
            (self.floating1.bond(), "floater 1"),
            (self.floating2.bond(), "floater 2"),
            (self.cms1.bond(), "cms bond 1"),
            (self.cms2.bond(), "cms bond 2"),
            (self.zero1.bond(), "zero cpn bond 1"),
            (self.zero2.bond(), "zero cpn bond 2"),
        ]
    }
}

/// An asset swap built and valued.
struct Priced {
    swap: AssetSwap,
    results: SwapResults,
}

impl Priced {
    fn new(terms: &AssetSwapTerms, today: Date, engine: &DiscountingSwapEngine) -> Self {
        let swap = AssetSwap::new(terms, today).unwrap();
        let results = engine.calculate(&swap).unwrap();
        Self { swap, results }
    }

    fn npv(&self) -> Real {
        self.results.value
    }

    fn fair_clean_price(&self) -> Real {
        self.swap.fair_clean_price(&self.results).unwrap()
    }

    fn fair_spread(&self) -> Spread {
        self.swap.fair_spread(&self.results).unwrap()
    }
}

fn check(calculated: Real, expected: Real, tolerance: Real, what: &str) {
    assert!(
        (calculated - expected).abs() <= tolerance,
        "{what}:\n    calculated: {calculated}\n    expected:   {expected}\n    error:      {}",
        (calculated - expected).abs()
    );
}

/// Terms with an explicit floating schedule, day counter and par flag.
fn terms(
    bond: &Bond,
    clean_price: Real,
    index: AssetSwapIndex,
    spread: Spread,
    schedule: Option<Schedule>,
    day_counter: DayCounter,
    par: bool,
) -> AssetSwapTerms {
    let mut terms = AssetSwapTerms::new(true, bond.clone(), clean_price, index, spread);
    terms.float_schedule = schedule;
    terms.floating_day_counter = Some(day_counter);
    terms.par_swap = par;
    terms
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "C++'s case: par, market and overnight swaps"
)]
fn test_consistency() {
    let vars = CommonVars::new();
    let today = vars.today;
    let bond_calendar = Calendar::new(Target::new());
    // DBR 4 01/04/37 (DE0001135275); its maturity is not a business day
    let bond_schedule = Schedule::new(
        date(4, Month::January, 2005),
        date(4, Month::January, 2037),
        Period::from_frequency(Frequency::Annual).unwrap(),
        bond_calendar,
        BusinessDayConvention::Unadjusted,
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Backward,
        false,
        None,
        None,
    )
    .unwrap();
    let mut bond_terms = FixedRateBondTerms::new(
        3,
        vars.face_amount,
        bond_schedule,
        vec![0.04],
        DayCounter::new(ActualActual::new(ActualActualConvention::ISDA)),
    );
    bond_terms.issue_date = Some(date(4, Month::January, 2005));
    let fixed = FixedRateBond::new(bond_terms).unwrap();
    let bond = fixed.bond();
    let settlement = bond.settlement_date(today).unwrap();
    let bond_price = 95.0;
    let tolerance = 1.0e-13;
    let ibor_dc = vars.ibor_index.day_counter().clone();

    // checks that the fair price and spread zero the NPV and are recovered
    let check_round_trip = |index: &dyn Fn() -> AssetSwapIndex,
                            schedule: Option<Schedule>,
                            dc: &DayCounter,
                            par: bool,
                            engine: &DiscountingSwapEngine,
                            fair_clean_price: Real,
                            fair_spread: Spread,
                            kind: &str| {
        let with_price = Priced::new(
            &terms(
                bond,
                fair_clean_price,
                index(),
                vars.spread,
                schedule.clone(),
                dc.clone(),
                par,
            ),
            today,
            engine,
        );
        check(
            with_price.npv(),
            0.0,
            tolerance,
            &format!("{kind} fair clean price doesn't zero the NPV"),
        );
        check(
            with_price.fair_clean_price(),
            fair_clean_price,
            tolerance,
            &format!("{kind} fair clean price doesn't equal input clean price at zero NPV"),
        );
        check(
            with_price.fair_spread(),
            vars.spread,
            tolerance,
            &format!("{kind} fair spread doesn't equal input spread at zero NPV"),
        );
        let with_spread = Priced::new(
            &terms(
                bond,
                bond_price,
                index(),
                fair_spread,
                schedule,
                dc.clone(),
                par,
            ),
            today,
            engine,
        );
        check(
            with_spread.npv(),
            0.0,
            tolerance,
            &format!("{kind} fair spread doesn't zero the NPV"),
        );
        check(
            with_spread.fair_clean_price(),
            bond_price,
            tolerance,
            &format!("{kind} fair clean price doesn't equal input clean price at zero NPV"),
        );
        check(
            with_spread.fair_spread(),
            fair_spread,
            tolerance,
            &format!("{kind} fair spread doesn't equal input spread at zero NPV"),
        );
    };

    for par in [true, false] {
        let kind = if par {
            "par asset swap"
        } else {
            "market asset swap"
        };
        let engine = vars.swap_engine(settlement, today);
        let asset_swap = Priced::new(
            &terms(
                bond,
                bond_price,
                vars.ibor(),
                vars.spread,
                None,
                ibor_dc.clone(),
                par,
            ),
            today,
            &engine,
        );
        let fair_clean_price = asset_swap.fair_clean_price();
        let fair_spread = asset_swap.fair_spread();
        check_round_trip(
            &|| vars.ibor(),
            None,
            &ibor_dc,
            par,
            &engine,
            fair_clean_price,
            fair_spread,
            kind,
        );

        // a different NPV date changes neither the fair price nor spread
        let engine = vars.swap_engine(settlement, settlement);
        let moved = Priced {
            results: engine.calculate(&asset_swap.swap).unwrap(),
            swap: asset_swap.swap.clone(),
        };
        check(
            moved.fair_clean_price(),
            fair_clean_price,
            tolerance,
            &format!("{kind} fair clean price changed with NpvDate"),
        );
        check(
            moved.fair_spread(),
            fair_spread,
            tolerance,
            &format!("{kind} fair spread changed with NpvDate"),
        );
        check_round_trip(
            &|| vars.ibor(),
            None,
            &ibor_dc,
            par,
            &engine,
            fair_clean_price,
            fair_spread,
            kind,
        );

        if par {
            // on an overnight index, with its explicit schedule
            let overnight: Arc<OvernightIndex> = Arc::new(
                Estr::with_forwarding(Some(Arc::clone(&vars.term_structure))).into_overnight(),
            );
            let overnight_schedule = Schedule::new(
                settlement,
                bond.maturity_date().unwrap(),
                Period::new(6, TimeUnit::Months),
                overnight.fixing_calendar(),
                overnight.business_day_convention(),
                overnight.business_day_convention(),
                DateGenerationRule::Backward,
                false,
                None,
                None,
            )
            .unwrap();
            let on_index = || AssetSwapIndex::Overnight(Arc::clone(&overnight));
            let on_dc = overnight.day_counter().clone();
            let engine = vars.swap_engine(settlement, today);
            let on_swap = Priced::new(
                &terms(
                    bond,
                    bond_price,
                    on_index(),
                    vars.spread,
                    Some(overnight_schedule.clone()),
                    on_dc.clone(),
                    true,
                ),
                today,
                &engine,
            );
            let (price, spread) = (on_swap.fair_clean_price(), on_swap.fair_spread());
            check_round_trip(
                &on_index,
                Some(overnight_schedule),
                &on_dc,
                true,
                &engine,
                price,
                spread,
                "overnight par asset swap",
            );
        }
    }
}

/// The zero-spread par asset swap of each bond at its curve price is worth
/// that price (with par coupons; C++ relaxes the tolerance to 1e-2 with
/// indexed ones).
fn check_implied_values(vars: &CommonVars, bonds: &[(&Bond, &str)]) {
    let tolerance = 1.0e-13;
    let engine = DiscountingSwapEngine::new(Arc::clone(&vars.term_structure), vars.today);
    let ibor_dc = vars.ibor_index.day_counter().clone();
    for &(bond, name) in bonds {
        let price = vars.clean_price(&BondRef(bond));
        let swap = Priced::new(
            &terms(
                bond,
                price,
                vars.ibor(),
                vars.spread,
                None,
                ibor_dc.clone(),
                true,
            ),
            vars.today,
            &engine,
        );
        check(
            swap.fair_clean_price(),
            price,
            tolerance,
            &format!("wrong zero spread asset swap price for {name}"),
        );
    }
}

/// The par and market asset swap spreads at `prices`.
fn asw_spreads(vars: &CommonVars, bond: &Bond, price: Real, par: bool) -> Spread {
    let engine = DiscountingSwapEngine::new(Arc::clone(&vars.term_structure), vars.today);
    Priced::new(
        &terms(
            bond,
            price,
            vars.ibor(),
            vars.spread,
            None,
            vars.ibor_index.day_counter().clone(),
            par,
        ),
        vars.today,
        &engine,
    )
    .fair_spread()
}

/// The market asset swap spread is the par one over the full price.
fn check_market_spreads(vars: &CommonVars, bonds: &[(&Bond, &str)]) {
    let tolerance = 1.0e-13;
    for (&(bond, name), price) in bonds.iter().zip(MARKET_PRICES) {
        let full_price = price + bond.accrued_amount(None, vars.today).unwrap();
        let par_spread = asw_spreads(vars, bond, price, true);
        let market_spread = asw_spreads(vars, bond, price, false);
        check(
            market_spread,
            100.0 * par_spread / full_price,
            tolerance,
            &format!("wrong asset swap spreads for {name}"),
        );
    }
}

/// With a zero z-spread the price on the curve is the engine's.
fn check_z_spread_prices(vars: &CommonVars, bonds: &[(&Bond, &str)]) {
    let tolerance = 1.0e-13;
    for (&(bond, name), frequency) in bonds.iter().zip(Z_SPREAD_FREQUENCIES) {
        let implied = vars.clean_price(&BondRef(bond));
        let settlement = bond.settlement_date(vars.today).unwrap();
        let clean = BondFunctions::clean_price_z_spread(
            bond,
            &*vars.term_structure,
            vars.spread,
            Compounding::Continuous,
            frequency,
            Some(settlement),
            vars.today,
        )
        .unwrap();
        check(
            clean,
            implied,
            tolerance,
            &format!("wrong clean price for {name}"),
        );
    }
}

/// The market prices of 7 June 2007, in [`TestBonds::all`] order.
const MARKET_PRICES: [Real; 8] = [89.22, 99.98, 101.64, 101.248, 88.45, 94.08, 70.436, 35.160];

/// The bonds' frequencies, for their z-spread compounding.
const Z_SPREAD_FREQUENCIES: [Frequency; 8] = [
    Frequency::Annual,
    Frequency::Annual,
    Frequency::Semiannual,
    Frequency::Semiannual,
    Frequency::Annual,
    Frequency::Annual,
    Frequency::Annual,
    Frequency::Annual,
];

/// The executable market prices of 4 September 2007.
const EXECUTABLE_PRICES: [Real; 8] = [
    91.832, 102.178, 101.33, 101.26, 87.02, 94.35, 72.277, 72.277,
];

/// The floater's current coupon is the March fixing plus its spread.
fn check_current_coupon(vars: &CommonVars, floater: &Bond) {
    let current = floater.next_coupon_rate(None, vars.today).unwrap();
    check(
        current,
        0.04013 + 0.0025,
        1.0e-13,
        "current coupon of floater 2",
    );
}

#[test]
fn test_implied_value() {
    let vars = CommonVars::new();
    let bonds = TestBonds::new(&vars);
    check_current_coupon(&vars, bonds.floating2.bond());
    check_implied_values(&vars, &bonds.all());
}

#[test]
fn test_market_asw_spread() {
    let vars = CommonVars::new();
    let bonds = TestBonds::new(&vars);
    check_market_spreads(&vars, &bonds.all());
}

#[test]
fn test_z_spread() {
    let vars = CommonVars::new();
    let bonds = TestBonds::new(&vars);
    check_z_spread_prices(&vars, &bonds.all());
}

/// The test bonds as generic [`Bond`]s: their coupon legs built directly,
/// plus a redemption flow on the adjusted maturity.
#[expect(clippy::too_many_lines, reason = "eight bonds")]
fn generic_bonds(vars: &CommonVars) -> Vec<Bond> {
    use BusinessDayConvention::{Following, ModifiedFollowing, Unadjusted};
    let target = || Calendar::new(Target::new());
    let generic = |start: Date, maturity: Date, convention: BusinessDayConvention, mut leg: Leg| {
        let redemption = target().adjust(maturity, convention);
        leg.push(Arc::new(SimpleCashFlow::new(100.0, redemption).unwrap()));
        Bond::with_redemption_flow(
            3,
            target(),
            vars.face_amount,
            Some(maturity),
            Some(start),
            leg,
        )
        .unwrap()
    };
    let fixed = |start: Date, maturity: Date, rate: Rate, dc: DayCounter| {
        let leg = FixedRateLeg::new(bond_schedule(
            start,
            maturity,
            Frequency::Annual,
            Unadjusted,
        ))
        .with_notionals(vec![vars.face_amount])
        .with_coupon_rate(rate, dc, Compounding::Simple, Frequency::Annual)
        .unwrap()
        .build()
        .unwrap();
        generic(start, maturity, Following, leg)
    };
    let floating =
        |start: Date, maturity: Date, convention: BusinessDayConvention, spread: Spread| {
            let leg = IborLeg::new(
                bond_schedule(start, maturity, Frequency::Semiannual, convention),
                Arc::clone(&vars.ibor_index),
            )
            .with_notionals(vec![vars.face_amount])
            .with_payment_day_counter(DayCounter::new(Actual360::new()))
            .with_payment_adjustment(if convention == Unadjusted {
                Following
            } else {
                convention
            })
            .with_fixing_days(2)
            .with_spreads(vec![spread])
            .build()
            .unwrap();
            set_coupon_pricer(&leg, Arc::clone(&vars.pricer)).unwrap();
            generic(
                start,
                maturity,
                if convention == Unadjusted {
                    Following
                } else {
                    convention
                },
                leg,
            )
        };
    let cms = |start: Date, maturity: Date, gearing: Real, caps: Vec<Rate>, floors: Vec<Rate>| {
        let leg = CmsLeg::new(
            bond_schedule(start, maturity, Frequency::Annual, Unadjusted),
            Arc::clone(&vars.swap_index),
        )
        .with_notionals(vec![vars.face_amount])
        .with_payment_day_counter(bond_basis())
        .with_fixing_days(2)
        .with_gearings(vec![gearing])
        .with_caps(caps)
        .with_floors(floors)
        .build()
        .unwrap();
        set_coupon_pricer(&leg, Arc::clone(&vars.cms_pricer)).unwrap();
        generic(start, maturity, Following, leg)
    };
    let zero = |start: Date, maturity: Date| generic(start, maturity, Following, Vec::new());
    let bonds = vec![
        fixed(
            date(4, Month::January, 2005),
            date(4, Month::January, 2037),
            0.04,
            DayCounter::new(ActualActual::new(ActualActualConvention::ISDA)),
        ),
        fixed(
            date(5, Month::February, 2005),
            date(5, Month::February, 2019),
            0.05,
            bond_basis(),
        ),
        floating(
            date(29, Month::September, 2003),
            date(29, Month::September, 2013),
            Unadjusted,
            0.0056,
        ),
        floating(
            date(24, Month::September, 2004),
            date(24, Month::September, 2018),
            ModifiedFollowing,
            0.0025,
        ),
        cms(
            date(22, Month::August, 2005),
            date(22, Month::August, 2020),
            1.0,
            vec![0.055],
            vec![0.025],
        ),
        cms(
            date(6, Month::May, 2005),
            date(6, Month::May, 2015),
            0.84,
            Vec::new(),
            Vec::new(),
        ),
        zero(
            date(19, Month::December, 1985),
            date(20, Month::December, 2015),
        ),
        zero(
            date(17, Month::February, 1998),
            date(17, Month::February, 2028),
        ),
    ];
    add_fixings(vars);
    bonds
}

/// The past fixings of the floaters and CMS bonds.
fn add_fixings(vars: &CommonVars) {
    vars.ibor_index
        .add_fixing(date(27, Month::March, 2007), 0.0402, false)
        .unwrap();
    vars.ibor_index
        .add_fixing(date(22, Month::March, 2007), 0.04013, false)
        .unwrap();
    vars.swap_index
        .add_fixing(date(18, Month::August, 2006), 0.04158, false)
        .unwrap();
    vars.swap_index
        .add_fixing(date(4, Month::May, 2006), 0.04217, false)
        .unwrap();
}

const BOND_NAMES: [&str; 8] = [
    "generic fixed bond 1",
    "generic fixed bond 2",
    "generic floater 1",
    "generic floater 2",
    "generic cms bond 1",
    "generic cms bond 2",
    "generic zero cpn bond 1",
    "generic zero cpn bond 2",
];

fn named(bonds: &[Bond]) -> Vec<(&Bond, &'static str)> {
    bonds.iter().zip(BOND_NAMES).collect()
}

#[test]
fn test_generic_bond_implied() {
    let vars = CommonVars::new();
    let bonds = generic_bonds(&vars);
    check_current_coupon(&vars, &bonds[3]);
    check_implied_values(&vars, &named(&bonds));
}

#[test]
fn test_masw_with_generic_bond() {
    let vars = CommonVars::new();
    let bonds = generic_bonds(&vars);
    check_market_spreads(&vars, &named(&bonds));
}

#[test]
fn test_z_spread_with_generic_bond() {
    let vars = CommonVars::new();
    let bonds = generic_bonds(&vars);
    check_z_spread_prices(&vars, &named(&bonds));
}

#[test]
fn test_specialized_bond_vs_generic_bond() {
    // the same clean and dirty prices
    let vars = CommonVars::new();
    let specialized = TestBonds::new(&vars);
    let generic = generic_bonds(&vars);
    let tolerance = 1.0e-13;
    for ((special, name), bond) in specialized.all().into_iter().zip(&generic) {
        let generic_clean = vars.clean_price(&BondRef(bond));
        let special_clean = vars.clean_price(&BondRef(special));
        check(
            generic_clean,
            special_clean,
            tolerance,
            &format!("wrong clean price for {name}"),
        );
        let generic_dirty = generic_clean + bond.accrued_amount(None, vars.today).unwrap();
        let special_dirty = special_clean + special.accrued_amount(None, vars.today).unwrap();
        check(
            generic_dirty,
            special_dirty,
            tolerance,
            &format!("wrong dirty price for {name}"),
        );
    }
}

#[test]
fn test_specialized_bond_vs_generic_bond_using_asw() {
    // the same asset swap fair prices, and spreads at a market price
    let vars = CommonVars::new();
    let specialized = TestBonds::new(&vars);
    let generic = generic_bonds(&vars);
    let tolerance = 1.0e-13;
    let engine = DiscountingSwapEngine::new(Arc::clone(&vars.term_structure), vars.today);
    let ibor_dc = vars.ibor_index.day_counter().clone();
    let fair_price = |bond: &Bond| {
        let price = vars.clean_price(&BondRef(bond));
        Priced::new(
            &terms(
                bond,
                price,
                vars.ibor(),
                vars.spread,
                None,
                ibor_dc.clone(),
                true,
            ),
            vars.today,
            &engine,
        )
        .fair_clean_price()
    };
    for (((special, name), bond), price) in specialized
        .all()
        .into_iter()
        .zip(&generic)
        .zip(EXECUTABLE_PRICES)
    {
        check(
            fair_price(bond),
            fair_price(special),
            tolerance,
            &format!("wrong clean price for {name}"),
        );
        check(
            asw_spreads(&vars, bond, price, true),
            asw_spreads(&vars, special, price, true),
            tolerance,
            &format!("wrong asw spread for {name}"),
        );
    }
}

// ---------------------------------------------------------------------------
// Rust-only checks.

/// The 4% DBR of the consistency test.
fn dbr(vars: &CommonVars) -> FixedRateBond {
    vars.fixed_bond(
        bond_schedule(
            date(4, Month::January, 2005),
            date(4, Month::January, 2037),
            Frequency::Annual,
            BusinessDayConvention::Unadjusted,
        ),
        0.04,
        DayCounter::new(ActualActual::new(ActualActualConvention::ISDA)),
        date(4, Month::January, 2005),
    )
}

#[test]
fn test_asset_swap_legs() {
    let vars = CommonVars::new();
    let fixed = dbr(&vars);
    let bond = fixed.bond();
    let eval = vars.today;
    let settlement = bond.settlement_date(eval).unwrap();
    let price = 95.0;
    let base = terms(
        bond,
        price,
        vars.ibor(),
        0.001,
        None,
        vars.ibor_index.day_counter().clone(),
        true,
    );
    let par = AssetSwap::new(&base, eval).unwrap();
    assert!(par.par_swap() && par.pay_bond_coupon());
    assert_eq!(par.spread(), 0.001);
    assert_eq!(par.clean_price(), price);
    assert_eq!(par.non_par_repayment(), 100.0);
    assert_eq!(par.upfront_date(), settlement);
    assert_eq!(par.swap().payer_signs(), &[-1.0, 1.0]);
    // the bond leg: the coupons from 2008 to 2037 and the redemption on
    // the adjusted maturity (4 January 2037 is a Sunday)
    let bond_leg = par.bond_leg();
    assert_eq!(bond_leg.len(), 31);
    assert_eq!(bond_leg[0].date(), date(4, Month::January, 2008));
    let last = bond_leg.last().unwrap();
    assert_eq!(last.date(), date(5, Month::January, 2037));
    assert!((last.amount(eval).unwrap() - 100.0).abs() < 1e-12);
    // the floating leg: the upfront (dirty - 100) on settlement, then the
    // coupons, then the notional back
    let accrued = bond.accrued_amount(Some(settlement), eval).unwrap();
    let floating = par.floating_leg();
    assert_eq!(floating[0].date(), settlement);
    assert!((floating[0].amount(eval).unwrap() - (price + accrued - 100.0)).abs() < 1e-12);
    let back = floating.last().unwrap();
    assert!((back.amount(eval).unwrap() - 100.0).abs() < 1e-12);
    assert_eq!(back.date(), date(5, Month::January, 2037));
    let coupon = floating[1].as_coupon().unwrap();
    assert!((coupon.nominal() - 100.0).abs() < 1e-12);
    // a market swap scales the notional by the dirty price; no upfront
    let mut market_terms = base.clone();
    market_terms.par_swap = false;
    let market = AssetSwap::new(&market_terms, eval).unwrap();
    let notional = (price + accrued) / 100.0 * 100.0;
    let first = market.floating_leg()[0].as_coupon().unwrap();
    assert!((first.nominal() - notional).abs() < 1e-12);
    assert!((market.floating_leg().last().unwrap().amount(eval).unwrap() - notional).abs() < 1e-12);
    assert_eq!(market.floating_leg().len(), floating.len() - 1);
    // receiving the bond's flows
    let mut receiver = base.clone();
    receiver.pay_bond_coupon = false;
    let received = AssetSwap::new(&receiver, eval).unwrap();
    assert!(!received.pay_bond_coupon());
    assert_eq!(received.swap().payer_signs(), &[1.0, -1.0]);
    // a gearing on the floating rate
    let mut geared = base;
    geared.gearing = 0.5;
    let geared = AssetSwap::new(&geared, eval).unwrap();
    let coupon = geared.floating_leg()[1].as_floating_coupon().unwrap();
    assert!((coupon.gearing() - 0.5).abs() < 1e-15);
}

#[test]
fn test_asset_swap_deal_maturity_and_repayment() {
    let vars = CommonVars::new();
    let fixed = dbr(&vars);
    let bond = fixed.bond();
    let eval = vars.today;
    let engine = DiscountingSwapEngine::new(Arc::clone(&vars.term_structure), eval);
    let mut base = terms(
        bond,
        95.0,
        vars.ibor(),
        0.0,
        None,
        vars.ibor_index.day_counter().clone(),
        true,
    );
    // cut short on 1 July 2010 (a Thursday): coupons to January 2010, the
    // accrued of the next one, and the redemption on the deal maturity
    let deal_maturity = date(1, Month::July, 2010);
    base.deal_maturity = Some(deal_maturity);
    let short = AssetSwap::new(&base, eval).unwrap();
    let leg = short.bond_leg();
    assert_eq!(leg.len(), 5);
    assert_eq!(leg[2].date(), date(4, Month::January, 2010));
    let next = bond
        .cashflows()
        .iter()
        .find(|cf| cf.date() == date(4, Month::January, 2011))
        .unwrap();
    let expected_accrued = next
        .as_coupon()
        .unwrap()
        .accrued_amount(deal_maturity, eval)
        .unwrap();
    assert_eq!(leg[3].date(), deal_maturity);
    assert!((leg[3].amount(eval).unwrap() - expected_accrued).abs() < 1e-12);
    assert_eq!(leg[4].date(), deal_maturity);
    assert_eq!(short.floating_leg().last().unwrap().date(), deal_maturity);
    // deal maturities outside the floating schedule
    let mut late = base.clone();
    late.deal_maturity = Some(date(1, Month::July, 2040));
    let err = AssetSwap::new(&late, eval)
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("cannot be later than (adjusted) bond maturity"),
        "{err}"
    );
    let mut early = base.clone();
    early.deal_maturity = Some(bond.settlement_date(eval).unwrap());
    let err = AssetSwap::new(&early, eval)
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(err.contains("must be later than swap start date"), "{err}");
    // a non-par repayment replaces the redemption; its fair value zeroes
    // the swap
    let mut repaid = base;
    repaid.deal_maturity = None;
    repaid.non_par_repayment = Some(102.0);
    let swap = AssetSwap::new(&repaid, eval).unwrap();
    assert_eq!(swap.non_par_repayment(), 102.0);
    assert!((swap.bond_leg().last().unwrap().amount(eval).unwrap() - 102.0).abs() < 1e-12);
    let results = engine.calculate(&swap).unwrap();
    let fair = swap.fair_non_par_repayment(&results).unwrap();
    repaid.non_par_repayment = Some(fair);
    let at_fair = engine
        .calculate(&AssetSwap::new(&repaid, eval).unwrap())
        .unwrap();
    assert!(at_fair.value.abs() < 1e-10, "{}", at_fair.value);
    // the floating leg's NPV and BPS
    assert_eq!(swap.floating_leg_npv(&results).unwrap(), results.leg_npv[1]);
    assert_eq!(swap.floating_leg_bps(&results).unwrap(), results.leg_bps[1]);
}

#[test]
fn test_asset_swap_errors_and_unavailable_results() {
    let vars = CommonVars::new();
    let fixed = dbr(&vars);
    let bond = fixed.bond();
    let eval = vars.today;
    // an overnight index needs its schedule
    let overnight =
        Arc::new(Estr::with_forwarding(Some(Arc::clone(&vars.term_structure))).into_overnight());
    let on_terms = terms(
        bond,
        95.0,
        AssetSwapIndex::Overnight(overnight),
        0.0,
        None,
        DayCounter::new(Actual360::new()),
        true,
    );
    let err = AssetSwap::new(&on_terms, eval)
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("floating schedule is needed when using an overnight index"),
        "{err}"
    );
    // results without the floating leg's BPS or discounts
    let swap = AssetSwap::new(
        &terms(
            bond,
            95.0,
            vars.ibor(),
            0.0,
            None,
            DayCounter::new(Actual360::new()),
            true,
        ),
        eval,
    )
    .unwrap();
    // (an expired swap's zero discounts would give C++'s NaN)
    let empty = SwapResults::expired(2);
    let err = swap.fair_spread(&empty).unwrap_err().to_string();
    assert!(err.contains("fair spread not available"), "{err}");
    let err = swap.fair_clean_price(&empty).unwrap_err().to_string();
    assert!(
        err.contains("fair clean price not available for seasoned deal"),
        "{err}"
    );
    let err = swap.fair_non_par_repayment(&empty).unwrap_err().to_string();
    assert!(
        err.contains("fair non par repayment not available for expired leg"),
        "{err}"
    );
}

#[test]
fn test_asset_swap_discards_flow_on_upfront_date() {
    // a floating schedule starting on a coupon date leaves that coupon out
    let vars = CommonVars::new();
    let fixed = dbr(&vars);
    let bond = fixed.bond();
    let start = date(4, Month::January, 2008);
    let schedule = bond_schedule(
        start,
        date(4, Month::January, 2037),
        Frequency::Semiannual,
        BusinessDayConvention::ModifiedFollowing,
    );
    let swap = AssetSwap::new(
        &terms(
            bond,
            95.0,
            vars.ibor(),
            0.0,
            Some(schedule),
            DayCounter::new(Actual360::new()),
            true,
        ),
        vars.today,
    )
    .unwrap();
    assert_eq!(swap.upfront_date(), start);
    assert_eq!(swap.bond_leg()[0].date(), date(5, Month::January, 2009));
}

#[test]
fn test_asset_swap_seasoned_results() {
    // a leg that has started has no start discount
    let vars = CommonVars::new();
    let fixed = dbr(&vars);
    let swap = AssetSwap::new(
        &terms(
            fixed.bond(),
            95.0,
            vars.ibor(),
            0.0,
            None,
            DayCounter::new(Actual360::new()),
            true,
        ),
        vars.today,
    )
    .unwrap();
    let results = SwapResults {
        leg_npv: vec![1.0, -1.0],
        leg_bps: vec![0.0, 0.01],
        start_discounts: vec![None, None],
        end_discounts: vec![None, None],
        ..SwapResults::default()
    };
    assert!(swap.fair_clean_price(&results).is_err());
    assert!(swap.fair_non_par_repayment(&results).is_err());
    assert!((swap.fair_spread(&results).unwrap() - 0.0).abs() < 1e-15);
}

#[test]
fn test_asset_swap_deal_maturity_on_coupon_date() {
    // a deal maturing on a coupon date keeps that coupon whole; the next
    // coupon has accrued nothing. 4 January 2009 is a Sunday: the
    // truncated floating leg and the final flows are paid on Monday.
    let vars = CommonVars::new();
    let fixed = dbr(&vars);
    let eval = vars.today;
    let mut base = terms(
        fixed.bond(),
        95.0,
        vars.ibor(),
        0.0,
        None,
        vars.ibor_index.day_counter().clone(),
        true,
    );
    base.deal_maturity = Some(date(4, Month::January, 2010));
    let swap = AssetSwap::new(&base, eval).unwrap();
    let leg = swap.bond_leg();
    assert_eq!(leg.len(), 5);
    assert_eq!(leg[2].date(), date(4, Month::January, 2010));
    assert!(leg[2].as_coupon().is_some());
    assert_eq!(leg[3].amount(eval).unwrap(), 0.0);
    // the floating coupons stop at the deal maturity
    let floating = swap.floating_leg();
    let coupons: Vec<_> = floating.iter().filter_map(|cf| cf.as_coupon()).collect();
    assert_eq!(
        coupons.last().unwrap().accrual_end_date(),
        date(4, Month::January, 2010)
    );
    let mut shifted = base;
    shifted.deal_maturity = Some(date(4, Month::January, 2009));
    let swap = AssetSwap::new(&shifted, eval).unwrap();
    assert_eq!(
        swap.floating_leg().last().unwrap().date(),
        date(5, Month::January, 2009)
    );
    assert_eq!(
        swap.bond_leg().last().unwrap().date(),
        date(5, Month::January, 2009)
    );
}

#[test]
fn test_asset_swap_takes_the_bond_redemption() {
    let vars = CommonVars::new();
    let mut bond_terms = FixedRateBondTerms::new(
        3,
        100.0,
        bond_schedule(
            date(4, Month::January, 2005),
            date(4, Month::January, 2037),
            Frequency::Annual,
            BusinessDayConvention::Unadjusted,
        ),
        vec![0.04],
        DayCounter::new(ActualActual::new(ActualActualConvention::ISDA)),
    );
    bond_terms.redemption = 101.5;
    let fixed = FixedRateBond::new(bond_terms).unwrap();
    let swap = AssetSwap::new(
        &terms(
            fixed.bond(),
            95.0,
            vars.ibor(),
            0.0,
            None,
            DayCounter::new(Actual360::new()),
            true,
        ),
        vars.today,
    )
    .unwrap();
    let last = swap.bond_leg().last().unwrap();
    assert!((last.amount(vars.today).unwrap() - 101.5).abs() < 1e-12);
    assert_eq!(swap.non_par_repayment(), 100.0);
}

#[test]
fn test_cms_rate_bond_terms() {
    let vars = CommonVars::new();
    let schedule = bond_schedule(
        date(22, Month::August, 2005),
        date(22, Month::August, 2020),
        Frequency::Annual,
        BusinessDayConvention::Unadjusted,
    );
    let make = |fixing_days: Option<u32>, in_arrears: bool| {
        let mut terms = CmsRateBondTerms::new(
            3,
            100.0,
            schedule.clone(),
            Arc::clone(&vars.swap_index),
            bond_basis(),
        );
        terms.fixing_days = fixing_days;
        terms.in_arrears = in_arrears;
        CmsRateBond::new(terms).unwrap()
    };
    let first = |bond: &CmsRateBond| {
        let c = bond.bond().cashflows()[0].as_floating_coupon().unwrap();
        (c.fixing_days(), c.is_in_arrears())
    };
    // the index's two fixing days by default
    assert_eq!(first(&make(None, false)), (2, false));
    assert_eq!(first(&make(Some(5), true)), (5, true));
    let bond = make(None, false);
    assert_eq!(bond.bond().redemptions().len(), 1);
    assert_eq!(
        bond.bond().maturity_date(),
        Some(date(22, Month::August, 2020))
    );
}
