//! Integration tests ported from QuantLib C++ `test-suite/digitalcoupon.cpp`
//! (all 8 test cases: asset-or-nothing, deep ITM/OTM asset-or-nothing,
//! cash-or-nothing, deep ITM/OTM cash-or-nothing, call/put parity,
//! and replication type ordering).

use std::sync::Arc;

use rustingale_cashflows::{
    BlackIborCouponPricer, DigitalCoupon, DigitalReplication, FloatingRateCoupon,
    FloatingRateCouponPricer, IborCoupon, ReplicationType,
};
use rustingale_core::{Compounding, Natural, OptionType, Position, Rate, Real, Volatility};
use rustingale_indexes::{Euribor6M, IborIndex, Index};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_termstructures::{
    BlackConstantVol, BlackVolTermStructure, ConstantOptionletVolatility, FlatForward,
    OptionletVolatilityStructure, VolatilityType, YieldTermStructure,
    black_formula_asset_itm_probability, black_formula_cash_itm_probability,
};
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Month, Period, TimeUnit,
};

struct CommonVars {
    today: Date,
    settlement: Date,
    nominal: Real,
    calendar: Calendar,
    index: Arc<IborIndex>,
    fixing_days: Natural,
    term_structure: Arc<dyn YieldTermStructure>,
    option_tolerance: Real,
    black_tolerance: Real,
}

impl CommonVars {
    fn new() -> Self {
        let fixing_days: Natural = 2;
        let nominal = 1_000_000.0;
        let base_index = Euribor6M::new().into_ibor();
        let calendar = base_index.fixing_calendar().clone();
        let today = calendar.adjust(
            Date::new(14, Month::March, 2006).unwrap(),
            BusinessDayConvention::Following,
        );
        let settlement = calendar
            .advance(
                today,
                fixing_days as i32,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        let term_structure: Arc<dyn YieldTermStructure> = Arc::new(
            FlatForward::new(
                settlement,
                0.05,
                DayCounter::new(Actual365Fixed::new()),
                Compounding::Continuous,
                Frequency::NoFrequency,
            )
            .unwrap(),
        );
        let index =
            Arc::new(Euribor6M::with_forwarding(Some(Arc::clone(&term_structure))).into_ibor());

        Self {
            today,
            settlement,
            nominal,
            calendar,
            index,
            fixing_days,
            term_structure,
            option_tolerance: 1.0e-4,
            black_tolerance: 1.0e-10,
        }
    }

    fn make_optionlet_vol(&self, caplet_vol: Volatility) -> Arc<dyn OptionletVolatilityStructure> {
        Arc::new(ConstantOptionletVolatility::new(
            self.today,
            self.calendar.clone(),
            BusinessDayConvention::Following,
            caplet_vol,
            DayCounter::new(Actual360::new()),
            VolatilityType::ShiftedLognormal,
            0.0,
        ))
    }

    fn make_underlying(
        &self,
        start_date: Date,
        end_date: Date,
        gearing: Real,
        spread: Rate,
    ) -> Arc<dyn FloatingRateCoupon> {
        Arc::new(
            IborCoupon::new(
                end_date,
                self.nominal,
                start_date,
                end_date,
                Some(self.fixing_days),
                Arc::clone(&self.index),
                gearing,
                spread,
                None,
                None,
                None,
                false,
                None,
                BusinessDayConvention::Preceding,
            )
            .unwrap(),
        )
    }

    fn period_dates(&self, k: i32) -> (Date, Date) {
        let start_date = self
            .calendar
            .advance_period(
                self.settlement,
                Period::new(k + 1, TimeUnit::Years),
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        let end_date = self
            .calendar
            .advance_period(
                self.settlement,
                Period::new(k + 2, TimeUnit::Years),
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        (start_date, end_date)
    }
}

fn make_call_digital(
    underlying: &Arc<dyn FloatingRateCoupon>,
    pricer: &Arc<dyn FloatingRateCouponPricer>,
    strike: Rate,
    position: Position,
    payoff: Option<Rate>,
    replication: DigitalReplication,
) -> DigitalCoupon {
    let cpn = DigitalCoupon::new(
        Arc::clone(underlying),
        Some(strike),
        position,
        false,
        payoff,
        None,
        position,
        false,
        None,
        replication,
        false,
    )
    .unwrap();
    cpn.set_pricer(Some(Arc::clone(pricer))).unwrap();
    cpn
}

fn make_put_digital(
    underlying: &Arc<dyn FloatingRateCoupon>,
    pricer: &Arc<dyn FloatingRateCouponPricer>,
    strike: Rate,
    position: Position,
    payoff: Option<Rate>,
    replication: DigitalReplication,
) -> DigitalCoupon {
    let cpn = DigitalCoupon::new(
        Arc::clone(underlying),
        None,
        Position::Long,
        false,
        None,
        Some(strike),
        position,
        false,
        payoff,
        replication,
        false,
    )
    .unwrap();
    cpn.set_pricer(Some(Arc::clone(pricer))).unwrap();
    cpn
}

fn check_replication_ordering(
    prices: [Real; 3],
    tolerance: Real,
    label: &str,
    caplet_vol: Volatility,
    strike: Rate,
    exercise_years: i32,
) {
    let [sub_price, central_price, over_price] = prices;
    assert!(
        !((sub_price > central_price && (central_price - sub_price).abs() > tolerance)
            || (central_price > over_price && (central_price - over_price).abs() > tolerance)),
        "{label}: vol={caplet_vol}, strike={strike}, exercise={exercise_years}y, \
         sub={sub_price:.20}, central={central_price:.20}, over={over_price:.20}"
    );
}

#[test]
#[expect(clippy::too_many_lines, reason = "ported QuantLib testAssetOrNothing")]
fn test_asset_or_nothing() {
    let vars = CommonVars::new();

    let vols = [0.05, 0.15, 0.30];
    let strikes = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07];
    let gearings = [1.0, 2.8];
    let spreads = [0.0, 0.005];

    let gap = 1.0e-7;
    let replication = DigitalReplication::new(ReplicationType::Central, gap);
    let phi = CumulativeNormalDistribution::standard();

    for &caplet_vol in &vols {
        let vol = vars.make_optionlet_vol(caplet_vol);
        let pricer: Arc<dyn FloatingRateCouponPricer> =
            Arc::new(BlackIborCouponPricer::new(Some(Arc::clone(&vol))));
        let vol_ts = BlackConstantVol::new(
            vars.today,
            vars.calendar.clone(),
            caplet_vol,
            DayCounter::new(Actual360::new()),
        );

        for &strike in &strikes {
            for k in 9..10 {
                let (start_date, end_date) = vars.period_dates(k);

                for h in 0..gearings.len() {
                    let gearing = gearings[h];
                    let spread = spreads[h];
                    let underlying = vars.make_underlying(start_date, end_date, gearing, spread);

                    // Floating Rate Coupon - Call Digital option
                    let digital_capped_coupon = DigitalCoupon::new(
                        Arc::clone(&underlying),
                        Some(strike),
                        Position::Short,
                        false,
                        None,
                        None,
                        Position::Short,
                        false,
                        None,
                        replication,
                        false,
                    )
                    .unwrap();
                    digital_capped_coupon
                        .set_pricer(Some(Arc::clone(&pricer)))
                        .unwrap();

                    // Check digital option price vs N(d1) price
                    let accrual_period = underlying.accrual_period();
                    let discount = vars.term_structure.discount(end_date, false).unwrap();
                    let exercise_date = underlying.fixing_date().unwrap();
                    let forward = underlying.rate(vars.today).unwrap();
                    let eff_fwd = (forward - spread) / gearing;
                    let eff_strike = (strike - spread) / gearing;
                    let std_dev = vol
                        .black_variance(exercise_date, eff_strike, false)
                        .unwrap()
                        .sqrt();
                    let d1 = (eff_fwd / eff_strike).ln() / std_dev + 0.5 * std_dev;
                    let d2 = d1 - std_dev;
                    let mut n_d1 = phi.value(d1);
                    let mut n_d2 = phi.value(d2);
                    let mut nd1_price = (gearing * eff_fwd * n_d1 + spread * n_d2)
                        * vars.nominal
                        * accrual_period
                        * discount;
                    let mut option_price =
                        digital_capped_coupon.call_option_rate(vars.today).unwrap()
                            * vars.nominal
                            * accrual_period
                            * discount;
                    let error = (nd1_price - option_price).abs();
                    assert!(
                        error <= vars.option_tolerance,
                        "Digital Call Option: vol={caplet_vol}, strike={strike}, exercise={}y, \
                         replication={option_price}, cox_rubinstein={nd1_price}, error={error}",
                        k + 1
                    );

                    // Check digital option price vs N(d1) price using Black asset-or-nothing formula
                    // (QuantLib C++ uses VanillaOption(AssetOrNothingPayoff) + AnalyticEuropeanEngine)
                    if spread == 0.0 {
                        let discount_at_fixing =
                            vars.term_structure.discount(exercise_date, false).unwrap();
                        let black_std_dev = vol_ts
                            .black_variance(exercise_date, eff_strike, false)
                            .unwrap()
                            .sqrt();
                        let itm_asset = black_formula_asset_itm_probability(
                            OptionType::Call,
                            eff_strike,
                            eff_fwd,
                            black_std_dev,
                            0.0,
                        )
                        .unwrap();
                        let call_opt_npv = discount_at_fixing * eff_fwd * itm_asset;
                        let call_vo =
                            vars.nominal * gearing * accrual_period * call_opt_npv * discount
                                / discount_at_fixing
                                * forward
                                / eff_fwd;
                        let black_err = (nd1_price - call_vo).abs();
                        assert!(
                            black_err <= vars.black_tolerance,
                            "Digital Call Option (Black): vol={caplet_vol}, strike={strike}, \
                             exercise={}y, black_aon={call_vo}, cox_rubinstein={nd1_price}, error={black_err}",
                            k + 1
                        );
                    }

                    // Floating Rate Coupon + Put Digital option
                    let digital_floored_coupon = DigitalCoupon::new(
                        Arc::clone(&underlying),
                        None,
                        Position::Long,
                        false,
                        None,
                        Some(strike),
                        Position::Long,
                        false,
                        None,
                        replication,
                        false,
                    )
                    .unwrap();
                    digital_floored_coupon
                        .set_pricer(Some(Arc::clone(&pricer)))
                        .unwrap();

                    // Check digital option price vs N(d1) price
                    n_d1 = phi.value(-d1);
                    n_d2 = phi.value(-d2);
                    nd1_price = (gearing * eff_fwd * n_d1 + spread * n_d2)
                        * vars.nominal
                        * accrual_period
                        * discount;
                    option_price = digital_floored_coupon.put_option_rate(vars.today).unwrap()
                        * vars.nominal
                        * accrual_period
                        * discount;
                    let put_err = (nd1_price - option_price).abs();
                    assert!(
                        put_err <= vars.option_tolerance,
                        "Digital Put Option: vol={caplet_vol}, strike={strike}, exercise={}y, \
                         replication={option_price}, cox_rubinstein={nd1_price}, error={put_err}",
                        k + 1
                    );

                    if spread == 0.0 {
                        let discount_at_fixing =
                            vars.term_structure.discount(exercise_date, false).unwrap();
                        let black_std_dev = vol_ts
                            .black_variance(exercise_date, eff_strike, false)
                            .unwrap()
                            .sqrt();
                        let itm_asset = black_formula_asset_itm_probability(
                            OptionType::Put,
                            eff_strike,
                            eff_fwd,
                            black_std_dev,
                            0.0,
                        )
                        .unwrap();
                        let put_opt_npv = discount_at_fixing * eff_fwd * itm_asset;
                        let put_vo =
                            vars.nominal * gearing * accrual_period * put_opt_npv * discount
                                / discount_at_fixing
                                * forward
                                / eff_fwd;
                        let black_err = (nd1_price - put_vo).abs();
                        assert!(
                            black_err <= vars.black_tolerance,
                            "Digital Put Option (Black): vol={caplet_vol}, strike={strike}, \
                             exercise={}y, black_aon={put_vo}, cox_rubinstein={nd1_price}, error={black_err}",
                            k + 1
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn test_asset_or_nothing_deep_in_the_money() {
    let vars = CommonVars::new();

    let gearing = 1.0;
    let spread = 0.0;
    let caplet_volatility = 0.0001;
    let volatility = vars.make_optionlet_vol(caplet_volatility);
    let pricer: Arc<dyn FloatingRateCouponPricer> =
        Arc::new(BlackIborCouponPricer::new(Some(volatility)));
    let replication = DigitalReplication::default();

    for k in 0..10 {
        let (start_date, end_date) = vars.period_dates(k);
        let underlying = vars.make_underlying(start_date, end_date, gearing, spread);

        // Floating Rate Coupon - Deep-in-the-money Call Digital option
        let strike = 0.001;
        let digital_capped_coupon = make_call_digital(
            &underlying,
            &pricer,
            strike,
            Position::Short,
            None,
            replication,
        );

        let accrual_period = underlying.accrual_period();
        let discount = vars.term_structure.discount(end_date, false).unwrap();

        let mut target_option_price = underlying.price(&*vars.term_structure, vars.today).unwrap();
        let mut target_price = 0.0;
        let mut digital_price = digital_capped_coupon
            .price(&*vars.term_structure, vars.today)
            .unwrap();
        let error = (target_price - digital_price).abs();
        let mut tolerance = 1.0e-8;
        assert!(
            error <= tolerance,
            "Floating Coupon - Digital Call Option: strike={strike}, exercise={}y, \
             coupon={digital_price}, target={target_price}, error={error}",
            k + 1
        );

        let mut replication_option_price =
            digital_capped_coupon.call_option_rate(vars.today).unwrap()
                * vars.nominal
                * accrual_period
                * discount;
        let opt_err = (target_option_price - replication_option_price).abs();
        let mut option_tolerance = 1.0e-8;
        assert!(
            opt_err <= option_tolerance,
            "Digital Call Option: strike={strike}, exercise={}y, \
             replication={replication_option_price}, target={target_option_price}, error={opt_err}",
            k + 1
        );

        // Floating Rate Coupon + Deep-in-the-money Put Digital option
        let strike = 0.99;
        let digital_floored_coupon = make_put_digital(
            &underlying,
            &pricer,
            strike,
            Position::Long,
            None,
            replication,
        );

        target_option_price = underlying.price(&*vars.term_structure, vars.today).unwrap();
        target_price =
            underlying.price(&*vars.term_structure, vars.today).unwrap() + target_option_price;
        digital_price = digital_floored_coupon
            .price(&*vars.term_structure, vars.today)
            .unwrap();
        let put_coupon_err = (target_price - digital_price).abs();
        tolerance = 2.5e-6;
        assert!(
            put_coupon_err <= tolerance,
            "Floating Coupon + Digital Put Option: strike={strike}, exercise={}y, \
             coupon={digital_price}, target={target_price}, error={put_coupon_err}",
            k + 1
        );

        replication_option_price = digital_floored_coupon.put_option_rate(vars.today).unwrap()
            * vars.nominal
            * accrual_period
            * discount;
        let put_opt_err = (target_option_price - replication_option_price).abs();
        option_tolerance = 2.5e-6;
        assert!(
            put_opt_err <= option_tolerance,
            "Digital Put Option: strike={strike}, exercise={}y, \
             replication={replication_option_price}, target={target_option_price}, error={put_opt_err}",
            k + 1
        );
    }
}

#[test]
fn test_asset_or_nothing_deep_out_the_money() {
    let vars = CommonVars::new();

    let gearing = 1.0;
    let spread = 0.0;
    let caplet_volatility = 0.0001;
    let volatility = vars.make_optionlet_vol(caplet_volatility);
    let pricer: Arc<dyn FloatingRateCouponPricer> =
        Arc::new(BlackIborCouponPricer::new(Some(volatility)));
    let replication = DigitalReplication::default();

    for k in 0..10 {
        let (start_date, end_date) = vars.period_dates(k);
        let underlying = vars.make_underlying(start_date, end_date, gearing, spread);

        // Floating Rate Coupon - Deep-out-of-the-money Call Digital option
        let strike = 0.99;
        let digital_capped_coupon = DigitalCoupon::new(
            Arc::clone(&underlying),
            Some(strike),
            Position::Short,
            false,
            None,
            None,
            Position::Long,
            false,
            None,
            replication,
            false,
        )
        .unwrap();
        digital_capped_coupon
            .set_pricer(Some(Arc::clone(&pricer)))
            .unwrap();

        let accrual_period = underlying.accrual_period();
        let discount = vars.term_structure.discount(end_date, false).unwrap();

        let mut target_price = underlying.price(&*vars.term_structure, vars.today).unwrap();
        let mut digital_price = digital_capped_coupon
            .price(&*vars.term_structure, vars.today)
            .unwrap();
        let error = (target_price - digital_price).abs();
        let mut tolerance = 1.0e-10;
        assert!(
            error <= tolerance,
            "Floating Coupon - Digital Call Option: strike={strike}, exercise={}y, \
             coupon={digital_price}, target={target_price}, error={error}",
            k + 1
        );

        let mut target_option_price = 0.0;
        let mut replication_option_price =
            digital_capped_coupon.call_option_rate(vars.today).unwrap()
                * vars.nominal
                * accrual_period
                * discount;
        let opt_err = (target_option_price - replication_option_price).abs();
        let option_tolerance = 1.0e-8;
        assert!(
            opt_err <= option_tolerance,
            "Digital Call Option: strike={strike}, exercise={}y, \
             replication={replication_option_price}, target={target_option_price}, error={opt_err}",
            k + 1
        );

        // Floating Rate Coupon - Deep-out-of-the-money Put Digital option
        let strike = 0.01;
        let digital_floored_coupon = DigitalCoupon::new(
            Arc::clone(&underlying),
            None,
            Position::Long,
            false,
            None,
            Some(strike),
            Position::Long,
            false,
            None,
            replication,
            false,
        )
        .unwrap();
        digital_floored_coupon
            .set_pricer(Some(Arc::clone(&pricer)))
            .unwrap();

        target_price = underlying.price(&*vars.term_structure, vars.today).unwrap();
        digital_price = digital_floored_coupon
            .price(&*vars.term_structure, vars.today)
            .unwrap();
        tolerance = 1.0e-8;
        let put_coupon_err = (target_price - digital_price).abs();
        assert!(
            put_coupon_err <= tolerance,
            "Floating Coupon + Digital Put Coupon: strike={strike}, exercise={}y, \
             coupon={digital_price}, target={target_price}, error={put_coupon_err}",
            k + 1
        );

        target_option_price = 0.0;
        replication_option_price = digital_floored_coupon.put_option_rate(vars.today).unwrap()
            * vars.nominal
            * accrual_period
            * discount;
        let put_opt_err = (target_option_price - replication_option_price).abs();
        assert!(
            put_opt_err <= option_tolerance,
            "Digital Put Coupon: strike={strike}, exercise={}y, \
             replication={replication_option_price}, target={target_option_price}, error={put_opt_err}",
            k + 1
        );
    }
}

#[test]
#[expect(clippy::too_many_lines, reason = "ported QuantLib testCashOrNothing")]
fn test_cash_or_nothing() {
    let vars = CommonVars::new();

    let vols = [0.05, 0.15, 0.30];
    let strikes = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07];
    let gearing = 3.0;
    let spread = -0.0002;
    let cash_rate = 0.01;

    let gap = 1.0e-8;
    let replication = DigitalReplication::new(ReplicationType::Central, gap);

    for &caplet_vol in &vols {
        let vol = vars.make_optionlet_vol(caplet_vol);
        let pricer: Arc<dyn FloatingRateCouponPricer> =
            Arc::new(BlackIborCouponPricer::new(Some(Arc::clone(&vol))));
        let vol_ts = BlackConstantVol::new(
            vars.today,
            vars.calendar.clone(),
            caplet_vol,
            DayCounter::new(Actual360::new()),
        );

        for &strike in &strikes {
            for k in 0..10 {
                let (start_date, end_date) = vars.period_dates(k);
                let underlying = vars.make_underlying(start_date, end_date, gearing, spread);

                // Floating Rate Coupon - Call Digital option
                let digital_capped_coupon = DigitalCoupon::new(
                    Arc::clone(&underlying),
                    Some(strike),
                    Position::Short,
                    false,
                    Some(cash_rate),
                    None,
                    Position::Short,
                    false,
                    None,
                    replication,
                    false,
                )
                .unwrap();
                digital_capped_coupon
                    .set_pricer(Some(Arc::clone(&pricer)))
                    .unwrap();

                let exercise_date = underlying.fixing_date().unwrap();
                let forward = underlying.rate(vars.today).unwrap();
                let eff_fwd = (forward - spread) / gearing;
                let eff_strike = (strike - spread) / gearing;
                let accrual_period = underlying.accrual_period();
                let discount = vars.term_structure.discount(end_date, false).unwrap();
                let std_dev = vol
                    .black_variance(exercise_date, eff_strike, false)
                    .unwrap()
                    .sqrt();
                let mut itm = black_formula_cash_itm_probability(
                    OptionType::Call,
                    eff_strike,
                    eff_fwd,
                    std_dev,
                    0.0,
                )
                .unwrap();
                let mut nd2_price = itm * vars.nominal * accrual_period * discount * cash_rate;
                let mut option_price = digital_capped_coupon.call_option_rate(vars.today).unwrap()
                    * vars.nominal
                    * accrual_period
                    * discount;
                let call_err = (nd2_price - option_price).abs();
                assert!(
                    call_err <= vars.option_tolerance,
                    "Digital Call Option: vol={caplet_vol}, strike={strike}, exercise={}y, \
                     replication={option_price}, reiner_rubinstein={nd2_price}, error={call_err}",
                    k + 1
                );

                // Check digital option price vs N(d2) price using Black cash-or-nothing formula
                let discount_at_fixing =
                    vars.term_structure.discount(exercise_date, false).unwrap();
                let black_std_dev = vol_ts
                    .black_variance(exercise_date, eff_strike, false)
                    .unwrap()
                    .sqrt();
                let black_itm = black_formula_cash_itm_probability(
                    OptionType::Call,
                    eff_strike,
                    eff_fwd,
                    black_std_dev,
                    0.0,
                )
                .unwrap();
                let call_opt_npv = discount_at_fixing * cash_rate * black_itm;
                let call_vo =
                    vars.nominal * accrual_period * call_opt_npv * discount / discount_at_fixing;
                let call_black_err = (nd2_price - call_vo).abs();
                assert!(
                    call_black_err <= vars.black_tolerance,
                    "Digital Call Option (Black): vol={caplet_vol}, strike={strike}, exercise={}y, \
                     black_con={call_vo}, reiner_rubinstein={nd2_price}, error={call_black_err}",
                    k + 1
                );

                // Floating Rate Coupon + Put Digital option
                let digital_floored_coupon = DigitalCoupon::new(
                    Arc::clone(&underlying),
                    None,
                    Position::Long,
                    false,
                    None,
                    Some(strike),
                    Position::Long,
                    false,
                    Some(cash_rate),
                    replication,
                    false,
                )
                .unwrap();
                digital_floored_coupon
                    .set_pricer(Some(Arc::clone(&pricer)))
                    .unwrap();

                itm = black_formula_cash_itm_probability(
                    OptionType::Put,
                    eff_strike,
                    eff_fwd,
                    std_dev,
                    0.0,
                )
                .unwrap();
                nd2_price = itm * vars.nominal * accrual_period * discount * cash_rate;
                option_price = digital_floored_coupon.put_option_rate(vars.today).unwrap()
                    * vars.nominal
                    * accrual_period
                    * discount;
                let put_err = (nd2_price - option_price).abs();
                assert!(
                    put_err <= vars.option_tolerance,
                    "Put Digital Option: vol={caplet_vol}, strike={strike}, exercise={}y, \
                     replication={option_price}, reiner_rubinstein={nd2_price}, error={put_err}",
                    k + 1
                );

                let black_put_itm = black_formula_cash_itm_probability(
                    OptionType::Put,
                    eff_strike,
                    eff_fwd,
                    black_std_dev,
                    0.0,
                )
                .unwrap();
                let put_opt_npv = discount_at_fixing * cash_rate * black_put_itm;
                let put_vo =
                    vars.nominal * accrual_period * put_opt_npv * discount / discount_at_fixing;
                let put_black_err = (nd2_price - put_vo).abs();
                assert!(
                    put_black_err <= vars.black_tolerance,
                    "Digital Put Option (Black): vol={caplet_vol}, strike={strike}, exercise={}y, \
                     black_con={put_vo}, reiner_rubinstein={nd2_price}, error={put_black_err}",
                    k + 1
                );
            }
        }
    }
}

#[test]
fn test_cash_or_nothing_deep_in_the_money() {
    let vars = CommonVars::new();

    let gearing = 1.0;
    let spread = 0.0;
    let caplet_volatility = 0.0001;
    let volatility = vars.make_optionlet_vol(caplet_volatility);
    let pricer: Arc<dyn FloatingRateCouponPricer> =
        Arc::new(BlackIborCouponPricer::new(Some(volatility)));
    let replication = DigitalReplication::default();
    let cash_rate = 0.01;

    for k in 0..10 {
        let (start_date, end_date) = vars.period_dates(k);
        let underlying = vars.make_underlying(start_date, end_date, gearing, spread);

        // Floating Rate Coupon - Deep-in-the-money Call Digital option
        let strike = 0.001;
        let digital_capped_coupon = make_call_digital(
            &underlying,
            &pricer,
            strike,
            Position::Short,
            Some(cash_rate),
            replication,
        );

        let accrual_period = underlying.accrual_period();
        let discount = vars.term_structure.discount(end_date, false).unwrap();

        let target_option_price = cash_rate * vars.nominal * accrual_period * discount;
        let mut target_price =
            underlying.price(&*vars.term_structure, vars.today).unwrap() - target_option_price;
        let mut digital_price = digital_capped_coupon
            .price(&*vars.term_structure, vars.today)
            .unwrap();

        let tolerance = 1.0e-7;
        let option_tolerance = 1.0e-7;

        let call_coupon_err = (target_price - digital_price).abs();
        assert!(
            call_coupon_err <= tolerance,
            "Floating Coupon - Digital Call Coupon: strike={strike}, exercise={}y, \
             coupon={digital_price}, target={target_price}, error={call_coupon_err}",
            k + 1
        );

        let mut replication_option_price =
            digital_capped_coupon.call_option_rate(vars.today).unwrap()
                * vars.nominal
                * accrual_period
                * discount;
        let call_opt_err = (target_option_price - replication_option_price).abs();
        assert!(
            call_opt_err <= option_tolerance,
            "Digital Call Option: strike={strike}, exercise={}y, \
             replication={replication_option_price}, target={target_option_price}, error={call_opt_err}",
            k + 1
        );

        // Floating Rate Coupon + Deep-in-the-money Put Digital option
        let strike = 0.99;
        let digital_floored_coupon = make_put_digital(
            &underlying,
            &pricer,
            strike,
            Position::Long,
            Some(cash_rate),
            replication,
        );

        target_price =
            underlying.price(&*vars.term_structure, vars.today).unwrap() + target_option_price;
        digital_price = digital_floored_coupon
            .price(&*vars.term_structure, vars.today)
            .unwrap();
        let put_coupon_err = (target_price - digital_price).abs();
        assert!(
            put_coupon_err <= tolerance,
            "Floating Coupon + Digital Put Option: strike={strike}, exercise={}y, \
             coupon={digital_price}, target={target_price}, error={put_coupon_err}",
            k + 1
        );

        replication_option_price = digital_floored_coupon.put_option_rate(vars.today).unwrap()
            * vars.nominal
            * accrual_period
            * discount;
        let put_opt_err = (target_option_price - replication_option_price).abs();
        assert!(
            put_opt_err <= option_tolerance,
            "Digital Put Coupon: strike={strike}, exercise={}y, \
             replication={replication_option_price}, target={target_option_price}, error={put_opt_err}",
            k + 1
        );
    }
}

#[test]
fn test_cash_or_nothing_deep_out_the_money() {
    let vars = CommonVars::new();

    let gearing = 1.0;
    let spread = 0.0;
    let caplet_volatility = 0.0001;
    let volatility = vars.make_optionlet_vol(caplet_volatility);
    let pricer: Arc<dyn FloatingRateCouponPricer> =
        Arc::new(BlackIborCouponPricer::new(Some(volatility)));
    let replication = DigitalReplication::default();
    let cash_rate = 0.01;

    for k in 0..10 {
        let (start_date, end_date) = vars.period_dates(k);
        let underlying = vars.make_underlying(start_date, end_date, gearing, spread);

        // Deep out-of-the-money Capped Digital Coupon
        let strike = 0.99;
        let digital_capped_coupon = make_call_digital(
            &underlying,
            &pricer,
            strike,
            Position::Short,
            Some(cash_rate),
            replication,
        );

        let accrual_period = underlying.accrual_period();
        let discount = vars.term_structure.discount(end_date, false).unwrap();

        let mut target_price = underlying.price(&*vars.term_structure, vars.today).unwrap();
        let mut digital_price = digital_capped_coupon
            .price(&*vars.term_structure, vars.today)
            .unwrap();
        let mut tolerance = 1.0e-10;
        let call_coupon_err = (target_price - digital_price).abs();
        assert!(
            call_coupon_err <= tolerance,
            "Floating Coupon + Digital Call Option: strike={strike}, exercise={}y, \
             coupon={digital_price}, target={target_price}, error={call_coupon_err}",
            k + 1
        );

        let mut target_option_price = 0.0;
        let mut replication_option_price =
            digital_capped_coupon.call_option_rate(vars.today).unwrap()
                * vars.nominal
                * accrual_period
                * discount;
        let option_tolerance = 1.0e-10;
        let call_opt_err = (target_option_price - replication_option_price).abs();
        assert!(
            call_opt_err <= option_tolerance,
            "Digital Call Option: strike={strike}, exercise={}y, \
             replication={replication_option_price}, target={target_option_price}, error={call_opt_err}",
            k + 1
        );

        // Deep out-of-the-money Floored Digital Coupon
        let strike = 0.01;
        let digital_floored_coupon = make_put_digital(
            &underlying,
            &pricer,
            strike,
            Position::Long,
            Some(cash_rate),
            replication,
        );

        target_price = underlying.price(&*vars.term_structure, vars.today).unwrap();
        digital_price = digital_floored_coupon
            .price(&*vars.term_structure, vars.today)
            .unwrap();
        tolerance = 1.0e-9;
        let put_coupon_err = (target_price - digital_price).abs();
        assert!(
            put_coupon_err <= tolerance,
            "Digital Floored Coupon: strike={strike}, exercise={}y, \
             coupon={digital_price}, target={target_price}, error={put_coupon_err}",
            k + 1
        );

        target_option_price = 0.0;
        replication_option_price = digital_floored_coupon.put_option_rate(vars.today).unwrap()
            * vars.nominal
            * accrual_period
            * discount;
        let put_opt_err = (target_option_price - replication_option_price).abs();
        assert!(
            put_opt_err <= option_tolerance,
            "Digital Put Option: strike={strike}, exercise={}y, \
             replication={replication_option_price}, target={target_option_price}, error={put_opt_err}",
            k + 1
        );
    }
}

#[test]
fn test_call_put_parity() {
    let vars = CommonVars::new();

    let vols = [0.05, 0.15, 0.30];
    let strikes = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07];
    let gearing = 1.0;
    let spread = 0.0;
    let replication = DigitalReplication::default();

    for &caplet_vol in &vols {
        let volatility = vars.make_optionlet_vol(caplet_vol);
        let pricer: Arc<dyn FloatingRateCouponPricer> =
            Arc::new(BlackIborCouponPricer::new(Some(volatility)));

        for &strike in &strikes {
            for k in 0..10 {
                let (start_date, end_date) = vars.period_dates(k);
                let underlying = vars.make_underlying(start_date, end_date, gearing, spread);

                // Cash-or-Nothing
                let cash_rate = 0.01;
                let cash_digital_call_coupon = make_call_digital(
                    &underlying,
                    &pricer,
                    strike,
                    Position::Long,
                    Some(cash_rate),
                    replication,
                );
                let cash_digital_put_coupon = make_put_digital(
                    &underlying,
                    &pricer,
                    strike,
                    Position::Short,
                    Some(cash_rate),
                    replication,
                );

                let mut digital_price = cash_digital_call_coupon
                    .price(&*vars.term_structure, vars.today)
                    .unwrap()
                    - cash_digital_put_coupon
                        .price(&*vars.term_structure, vars.today)
                        .unwrap();

                let accrual_period = underlying.accrual_period();
                let discount = vars.term_structure.discount(end_date, false).unwrap();
                let mut target_price = vars.nominal * accrual_period * discount * cash_rate;

                let cash_err = (target_price - digital_price).abs();
                assert!(
                    cash_err <= 1.0e-8,
                    "Cash-or-nothing parity: vol={caplet_vol}, strike={strike}, exercise={}y, \
                     price={digital_price}, target={target_price}, error={cash_err}",
                    k + 1
                );

                // Asset-or-Nothing
                let asset_digital_call_coupon = make_call_digital(
                    &underlying,
                    &pricer,
                    strike,
                    Position::Long,
                    None,
                    replication,
                );
                let asset_digital_put_coupon = make_put_digital(
                    &underlying,
                    &pricer,
                    strike,
                    Position::Short,
                    None,
                    replication,
                );

                digital_price = asset_digital_call_coupon
                    .price(&*vars.term_structure, vars.today)
                    .unwrap()
                    - asset_digital_put_coupon
                        .price(&*vars.term_structure, vars.today)
                        .unwrap();
                target_price =
                    vars.nominal * accrual_period * discount * underlying.rate(vars.today).unwrap();
                let asset_err = (target_price - digital_price).abs();
                assert!(
                    asset_err <= 1.0e-7,
                    "Asset-or-nothing parity: vol={caplet_vol}, strike={strike}, exercise={}y, \
                     price={digital_price}, target={target_price}, error={asset_err}",
                    k + 1
                );
            }
        }
    }
}

#[test]
#[expect(clippy::too_many_lines, reason = "ported QuantLib testReplicationType")]
fn test_replication_type() {
    let vars = CommonVars::new();

    let vols = [0.05, 0.15, 0.30];
    let strikes = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07];
    let gearing = 1.0;
    let spread = 0.0;

    let gap = 1.0e-4;
    let sub_replication = DigitalReplication::new(ReplicationType::Sub, gap);
    let central_replication = DigitalReplication::new(ReplicationType::Central, gap);
    let super_replication = DigitalReplication::new(ReplicationType::Super, gap);
    let replications = [sub_replication, central_replication, super_replication];
    let tolerance = 1.0e-9;

    for &caplet_vol in &vols {
        let volatility = vars.make_optionlet_vol(caplet_vol);
        let pricer: Arc<dyn FloatingRateCouponPricer> =
            Arc::new(BlackIborCouponPricer::new(Some(volatility)));

        for &strike in &strikes {
            for k in 0..10 {
                let (start_date, end_date) = vars.period_dates(k);
                let underlying = vars.make_underlying(start_date, end_date, gearing, spread);
                let cash_rate = 0.005;

                // Floating Rate Coupon + Call Digital option
                let prices = replications.map(|rep| {
                    make_call_digital(
                        &underlying,
                        &pricer,
                        strike,
                        Position::Long,
                        Some(cash_rate),
                        rep,
                    )
                    .price(&*vars.term_structure, vars.today)
                    .unwrap()
                });
                check_replication_ordering(
                    prices,
                    tolerance,
                    "Cash-or-nothing: Floating Rate Coupon + Call Digital option",
                    caplet_vol,
                    strike,
                    k + 1,
                );

                // Floating Rate Coupon - Call Digital option
                let prices = replications.map(|rep| {
                    make_call_digital(
                        &underlying,
                        &pricer,
                        strike,
                        Position::Short,
                        Some(cash_rate),
                        rep,
                    )
                    .price(&*vars.term_structure, vars.today)
                    .unwrap()
                });
                check_replication_ordering(
                    prices,
                    tolerance,
                    "Cash-or-nothing: Floating Rate Coupon - Call Digital option",
                    caplet_vol,
                    strike,
                    k + 1,
                );

                // Floating Rate Coupon + Put Digital option
                let prices = replications.map(|rep| {
                    make_put_digital(
                        &underlying,
                        &pricer,
                        strike,
                        Position::Long,
                        Some(cash_rate),
                        rep,
                    )
                    .price(&*vars.term_structure, vars.today)
                    .unwrap()
                });
                check_replication_ordering(
                    prices,
                    tolerance,
                    "Cash-or-nothing: Floating Rate Coupon + Put Digital option",
                    caplet_vol,
                    strike,
                    k + 1,
                );

                // Floating Rate Coupon - Put Digital option
                let prices = replications.map(|rep| {
                    make_put_digital(
                        &underlying,
                        &pricer,
                        strike,
                        Position::Short,
                        Some(cash_rate),
                        rep,
                    )
                    .price(&*vars.term_structure, vars.today)
                    .unwrap()
                });
                check_replication_ordering(
                    prices,
                    tolerance,
                    "Cash-or-nothing: Floating Rate Coupon - Put Digital option",
                    caplet_vol,
                    strike,
                    k + 1,
                );
            }
        }
    }
}
