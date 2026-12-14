//! Integration tests ported from QuantLib C++ `test-suite/equitycashflow.cpp`.

use std::sync::{Arc, RwLock};

use rustingale_cashflows::{
    CashFlow, EquityCashFlow, EquityCashFlowPricer, EquityQuantoCashFlowPricer, Leg,
    QuantoTermStructure, set_equity_cashflow_pricer,
};
use rustingale_core::{Compounding, QlError, Quote, Real, Result};
use rustingale_currencies::EURCurrency;
use rustingale_indexes::{EquityIndex, FixingHistory, Index};
use rustingale_termstructures::{
    BlackConstantVol, BlackVolTermStructure, FlatForward, YieldTermStructure,
};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::calendars::target::Target;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Month, Period, TimeUnit,
};

#[derive(Debug)]
struct MutableQuote(RwLock<Option<Real>>);

impl MutableQuote {
    fn new(val: Real) -> Arc<Self> {
        Arc::new(Self(RwLock::new(Some(val))))
    }

    fn set(&self, val: Option<Real>) {
        *self.0.write().unwrap() = val;
    }
}

impl Quote for MutableQuote {
    fn value(&self) -> Result<Real> {
        self.0
            .read()
            .unwrap()
            .ok_or_else(|| QlError::InvalidQuote("invalid MutableQuote".into()))
    }

    fn is_valid(&self) -> bool {
        self.0.read().unwrap().is_some()
    }
}

struct CommonVars {
    today: Date,
    #[allow(dead_code)]
    calendar: Calendar,
    day_count: DayCounter,
    notional: Real,
    equity_index: Arc<EquityIndex>,
    local_ccy_rate_q: Arc<MutableQuote>,
    dividend_rate_q: Arc<MutableQuote>,
    quanto_ccy_rate_q: Arc<MutableQuote>,
    eq_vol_q: Arc<MutableQuote>,
    fx_vol_q: Arc<MutableQuote>,
    spot_q: Arc<MutableQuote>,
    correlation: Real,
    local_ccy_interest_ts: Arc<dyn YieldTermStructure>,
    dividend_ts: Arc<dyn YieldTermStructure>,
    quanto_ccy_interest_ts: Arc<dyn YieldTermStructure>,
    equity_vol_ts: Arc<dyn BlackVolTermStructure>,
    fx_vol_ts: Arc<dyn BlackVolTermStructure>,
}

impl CommonVars {
    fn new() -> Self {
        let calendar = Calendar::new(Target::new());
        let day_count = DayCounter::new(Actual365Fixed::new());
        let notional = 1.0e7;

        let today = calendar.adjust(
            Date::new(27, Month::January, 2023).unwrap(),
            BusinessDayConvention::Following,
        );

        let local_ccy_rate_q = MutableQuote::new(0.0375);
        let dividend_rate_q = MutableQuote::new(0.005);
        let quanto_ccy_rate_q = MutableQuote::new(0.001);
        let eq_vol_q = MutableQuote::new(0.4);
        let fx_vol_q = MutableQuote::new(0.2);
        let spot_q = MutableQuote::new(8700.0);
        let correlation = 0.4;

        let local_ccy_interest_ts: Arc<dyn YieldTermStructure> = Arc::new(
            FlatForward::with_quote(
                today,
                Arc::clone(&local_ccy_rate_q) as Arc<dyn Quote>,
                day_count.clone(),
                Compounding::Continuous,
                Frequency::Annual,
            )
            .unwrap(),
        );
        let dividend_ts: Arc<dyn YieldTermStructure> = Arc::new(
            FlatForward::with_quote(
                today,
                Arc::clone(&dividend_rate_q) as Arc<dyn Quote>,
                day_count.clone(),
                Compounding::Continuous,
                Frequency::Annual,
            )
            .unwrap(),
        );
        let quanto_ccy_interest_ts: Arc<dyn YieldTermStructure> = Arc::new(
            FlatForward::with_quote(
                today,
                Arc::clone(&quanto_ccy_rate_q) as Arc<dyn Quote>,
                day_count.clone(),
                Compounding::Continuous,
                Frequency::Annual,
            )
            .unwrap(),
        );

        let null_cal = Calendar::new(NullCalendar::new());
        let equity_vol_ts: Arc<dyn BlackVolTermStructure> = Arc::new(BlackConstantVol::with_quote(
            today,
            null_cal.clone(),
            Arc::clone(&eq_vol_q) as Arc<dyn Quote>,
            day_count.clone(),
        ));
        let fx_vol_ts: Arc<dyn BlackVolTermStructure> = Arc::new(BlackConstantVol::with_quote(
            today,
            null_cal,
            Arc::clone(&fx_vol_q) as Arc<dyn Quote>,
            day_count.clone(),
        ));

        let history = FixingHistory::new();
        let equity_index = Arc::new(
            EquityIndex::with_curves(
                "eqIndex",
                calendar.clone(),
                EURCurrency::new(),
                Some(Arc::clone(&local_ccy_interest_ts)),
                Some(Arc::clone(&dividend_ts)),
                Some(Arc::clone(&spot_q) as Arc<dyn Quote>),
            )
            .with_fixing_history(history),
        );
        equity_index
            .add_fixing(Date::new(5, Month::January, 2023).unwrap(), 9010.0, false)
            .unwrap();
        equity_index.add_fixing(today, 8690.0, false).unwrap();

        Self {
            today,
            calendar,
            day_count,
            notional,
            equity_index,
            local_ccy_rate_q,
            dividend_rate_q,
            quanto_ccy_rate_q,
            eq_vol_q,
            fx_vol_q,
            spot_q,
            correlation,
            local_ccy_interest_ts,
            dividend_ts,
            quanto_ccy_interest_ts,
            equity_vol_ts,
            fx_vol_ts,
        }
    }

    fn create_equity_quanto_cashflow_with_dates(
        &self,
        index: Arc<EquityIndex>,
        start: Date,
        end: Date,
        use_quanto_pricer: bool,
    ) -> Result<EquityCashFlow> {
        let cf = EquityCashFlow::new(self.notional, index, start, end, end, true)?;
        if use_quanto_pricer {
            let pricer: Arc<dyn EquityCashFlowPricer> = Arc::new(EquityQuantoCashFlowPricer::new(
                Arc::clone(&self.quanto_ccy_interest_ts),
                Arc::clone(&self.equity_vol_ts),
                Arc::clone(&self.fx_vol_ts),
                self.correlation,
            ));
            cf.set_pricer(Some(pricer));
        }
        Ok(cf)
    }

    fn create_equity_quanto_cashflow_for_index(
        &self,
        index: Arc<EquityIndex>,
        use_quanto_pricer: bool,
    ) -> Result<EquityCashFlow> {
        let start = Date::new(5, Month::January, 2023).unwrap();
        let end = Date::new(5, Month::April, 2023).unwrap();
        self.create_equity_quanto_cashflow_with_dates(index, start, end, use_quanto_pricer)
    }

    fn create_equity_quanto_cashflow(&self, use_quanto_pricer: bool) -> Result<EquityCashFlow> {
        self.create_equity_quanto_cashflow_for_index(
            Arc::clone(&self.equity_index),
            use_quanto_pricer,
        )
    }
}

fn bump_market_data(vars: &CommonVars) {
    vars.local_ccy_rate_q.set(Some(0.04));
    vars.dividend_rate_q.set(Some(0.01));
    vars.quanto_ccy_rate_q.set(Some(0.03));
    vars.eq_vol_q.set(Some(0.45));
    vars.fx_vol_q.set(Some(0.25));
    vars.spot_q.set(Some(8710.0));
}

fn check_quanto_correction(include_dividend: bool, bump_data: bool) {
    let tolerance = 1.0e-6;

    let vars = CommonVars::new();
    let equity_index = if include_dividend {
        Arc::clone(&vars.equity_index)
    } else {
        Arc::new(vars.equity_index.clone_with(
            Some(Arc::clone(&vars.local_ccy_interest_ts)),
            None,
            Some(Arc::clone(&vars.spot_q) as Arc<dyn Quote>),
        ))
    };

    let cf = vars
        .create_equity_quanto_cashflow_for_index(equity_index, true)
        .unwrap();

    if bump_data {
        bump_market_data(&vars);
    }

    let strike = vars
        .equity_index
        .fixing(cf.fixing_date(), vars.today, false)
        .unwrap();
    let index_start = vars
        .equity_index
        .fixing(cf.base_date(), vars.today, false)
        .unwrap();

    let time = vars
        .local_ccy_interest_ts
        .time_from_reference(cf.fixing_date());
    let rf = vars
        .local_ccy_interest_ts
        .zero_rate_time(time, Compounding::Continuous, Frequency::Annual, false)
        .unwrap()
        .rate();
    let q = if include_dividend {
        vars.dividend_ts
            .zero_rate_time(time, Compounding::Continuous, Frequency::Annual, false)
            .unwrap()
            .rate()
    } else {
        0.0
    };
    let eq_vol = vars
        .equity_vol_ts
        .black_vol(cf.fixing_date(), strike, false)
        .unwrap();
    let fx_vol = vars
        .fx_vol_ts
        .black_vol(cf.fixing_date(), 1.0, false)
        .unwrap();
    let rho = vars.correlation;
    let spot = vars.spot_q.value().unwrap();

    let quanto_forward = spot * ((rf - q - rho * eq_vol * fx_vol) * time).exp();
    let expected_amount = (quanto_forward / index_start - 1.0) * vars.notional;

    let actual_amount = cf.amount(vars.today).unwrap();

    assert!(
        (actual_amount - expected_amount).abs() <= tolerance,
        "could not replicate equity quanto correction: actual={actual_amount}, expected={expected_amount}, \
         index_start={index_start}, index_end={quanto_forward}, rf={rf}, eq_vol={eq_vol}, fx_vol={fx_vol}, rho={rho}, spot={spot}"
    );
}

#[test]
fn test_simple_equity_cash_flow() {
    let tolerance = 1.0e-6;
    let vars = CommonVars::new();

    let cf = vars.create_equity_quanto_cashflow(false).unwrap();

    let index_start = vars
        .equity_index
        .fixing(cf.base_date(), vars.today, false)
        .unwrap();
    let index_end = vars
        .equity_index
        .fixing(cf.fixing_date(), vars.today, false)
        .unwrap();

    let expected_amount = (index_end / index_start - 1.0) * vars.notional;
    let actual_amount = cf.amount(vars.today).unwrap();

    assert!(
        (actual_amount - expected_amount).abs() <= tolerance,
        "could not replicate simple equity cash flow: actual={actual_amount}, expected={expected_amount}, \
         index_start={index_start}, index_end={index_end}"
    );
}

#[test]
fn test_quanto_correction() {
    check_quanto_correction(true, false);
    check_quanto_correction(false, false);

    // Checks whether dynamic quote/market-data updates are reflected when market data is bumped.
    check_quanto_correction(false, true);
}

#[test]
fn test_error_when_base_date_after_fixing_date() {
    let vars = CommonVars::new();

    let end = Date::new(5, Month::January, 2023).unwrap();
    let start = Date::new(5, Month::April, 2023).unwrap();

    let err = vars
        .create_equity_quanto_cashflow_with_dates(Arc::clone(&vars.equity_index), start, end, true)
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("Fixing date cannot fall before base date."),
        "unexpected error: {err}"
    );
}

#[test]
fn test_error_when_quanto_curve_handle_is_empty() {
    let vars = CommonVars::new();
    let cf = vars.create_equity_quanto_cashflow(false).unwrap();
    let pricer: Arc<dyn EquityCashFlowPricer> = Arc::new(EquityQuantoCashFlowPricer::from_handles(
        None,
        Some(Arc::clone(&vars.equity_vol_ts)),
        Some(Arc::clone(&vars.fx_vol_ts)),
        Some(MutableQuote::new(vars.correlation)),
    ));
    cf.set_pricer(Some(pricer));
    let err = cf.amount(vars.today).unwrap_err();
    assert!(
        err.to_string()
            .contains("Quanto currency term structure handle cannot be empty."),
        "unexpected error: {err}"
    );
}

#[test]
fn test_error_when_equity_vol_handle_is_empty() {
    let vars = CommonVars::new();
    let cf = vars.create_equity_quanto_cashflow(false).unwrap();
    let pricer: Arc<dyn EquityCashFlowPricer> = Arc::new(EquityQuantoCashFlowPricer::from_handles(
        Some(Arc::clone(&vars.quanto_ccy_interest_ts)),
        None,
        Some(Arc::clone(&vars.fx_vol_ts)),
        Some(MutableQuote::new(vars.correlation)),
    ));
    cf.set_pricer(Some(pricer));
    let err = cf.amount(vars.today).unwrap_err();
    assert!(
        err.to_string()
            .contains("Equity volatility term structure handle cannot be empty."),
        "unexpected error: {err}"
    );
}

#[test]
fn test_error_when_fx_vol_handle_is_empty() {
    let vars = CommonVars::new();
    let cf = vars.create_equity_quanto_cashflow(false).unwrap();
    let pricer: Arc<dyn EquityCashFlowPricer> = Arc::new(EquityQuantoCashFlowPricer::from_handles(
        Some(Arc::clone(&vars.quanto_ccy_interest_ts)),
        Some(Arc::clone(&vars.equity_vol_ts)),
        None,
        Some(MutableQuote::new(vars.correlation)),
    ));
    cf.set_pricer(Some(pricer));
    let err = cf.amount(vars.today).unwrap_err();
    assert!(
        err.to_string()
            .contains("FX volatility term structure handle cannot be empty."),
        "unexpected error: {err}"
    );
}

#[test]
fn test_error_when_correlation_handle_is_empty() {
    let vars = CommonVars::new();
    let cf = vars.create_equity_quanto_cashflow(false).unwrap();
    let pricer: Arc<dyn EquityCashFlowPricer> = Arc::new(EquityQuantoCashFlowPricer::from_handles(
        Some(Arc::clone(&vars.quanto_ccy_interest_ts)),
        Some(Arc::clone(&vars.equity_vol_ts)),
        Some(Arc::clone(&vars.fx_vol_ts)),
        None,
    ));
    cf.set_pricer(Some(pricer));
    let err = cf.amount(vars.today).unwrap_err();
    assert!(
        err.to_string()
            .contains("Correlation handle cannot be empty."),
        "unexpected error: {err}"
    );
}

#[test]
fn test_error_when_inconsistent_market_data_reference_date() {
    let vars = CommonVars::new();

    let mismatched_quanto_ts: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::continuous(
            Date::new(26, Month::January, 2023).unwrap(),
            0.02,
            vars.day_count.clone(),
        )
        .unwrap(),
    );

    let start = Date::new(5, Month::January, 2023).unwrap();
    let end = Date::new(5, Month::April, 2023).unwrap();
    let cf = EquityCashFlow::new(
        vars.notional,
        Arc::clone(&vars.equity_index),
        start,
        end,
        end,
        true,
    )
    .unwrap();
    let pricer: Arc<dyn EquityCashFlowPricer> = Arc::new(EquityQuantoCashFlowPricer::new(
        mismatched_quanto_ts,
        Arc::clone(&vars.equity_vol_ts),
        Arc::clone(&vars.fx_vol_ts),
        vars.correlation,
    ));
    cf.set_pricer(Some(pricer));

    let err = cf.amount(vars.today).unwrap_err();
    assert!(
        err.to_string().contains(
            "Quanto currency term structure, equity and FX volatility need to have the same reference date."
        ),
        "unexpected error: {err}"
    );
}

#[test]
fn test_equity_cashflow_quanto_past_fixing_and_leg_pricer() {
    let vars = CommonVars::new();
    let past_start = Date::new(5, Month::January, 2023).unwrap();
    let past_end = vars.today;
    let cf = EquityCashFlow::new(
        100_000.0,
        Arc::clone(&vars.equity_index),
        past_start,
        past_end,
        past_end,
        true,
    )
    .unwrap();
    let plain = cf.amount(vars.today).unwrap();
    let pricer: Arc<dyn EquityCashFlowPricer> = Arc::new(EquityQuantoCashFlowPricer::new(
        Arc::clone(&vars.quanto_ccy_interest_ts),
        Arc::clone(&vars.equity_vol_ts),
        Arc::clone(&vars.fx_vol_ts),
        vars.correlation,
    ));
    cf.set_pricer(Some(Arc::clone(&pricer)));
    assert!((cf.amount(vars.today).unwrap() - plain).abs() < 1e-12);

    // QuantoTermStructure at t = 0 returns discount = 1.0
    let qts = QuantoTermStructure::new(
        Arc::clone(&vars.dividend_ts),
        Arc::clone(&vars.quanto_ccy_interest_ts),
        Arc::clone(&vars.local_ccy_interest_ts),
        Arc::clone(&vars.equity_vol_ts),
        vars.spot_q.value().unwrap(),
        Arc::clone(&vars.fx_vol_ts),
        1.0,
        vars.correlation,
        vars.spot_q.value().unwrap(),
    );
    assert!((qts.discount(vars.today, false).unwrap() - 1.0).abs() < 1e-12);

    // set_equity_cashflow_pricer on a Leg
    let d1 = vars
        .today
        .checked_add_period(Period::new(6, TimeUnit::Months))
        .unwrap();
    let leg: Leg = vec![Arc::new(
        EquityCashFlow::new(
            100_000.0,
            Arc::clone(&vars.equity_index),
            vars.today,
            d1,
            d1,
            true,
        )
        .unwrap(),
    )];
    set_equity_cashflow_pricer(&leg, pricer);
    assert!(leg[0].as_equity_cashflow().unwrap().pricer().is_some());
}
