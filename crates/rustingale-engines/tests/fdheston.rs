//! Port of `test-suite/fdheston.cpp`: the finite-difference Heston engines
//! for vanilla and barrier options and the Heston variance mesher.
//!
//! Besides C++'s checks, values are compared with C++'s own, printed by a
//! reference program built on QuantLib 1.44.

use std::sync::{Arc, RwLock};

use BarrierType::{DownIn, DownOut, UpIn, UpOut};
use rustingale_cashflows::dividend_vector;
use rustingale_core::OptionType::{Call, Put};
use rustingale_core::{
    OptionType, PlainVanillaPayoff, QL_MAX_REAL, Rate, Real, Result, SimpleQuote, Time, Volatility,
};
use rustingale_engines::{
    AnalyticBarrierEngine, AnalyticEuropeanEngine, AnalyticHestonEngine, FdHestonBarrierEngine,
    FdHestonVanillaEngine,
};
use rustingale_instruments::{
    BarrierOption, BarrierType, OptionResults, PricingEngine, VanillaOption,
};
use rustingale_math::interpolations::Extrapolator;
use rustingale_methods::finitedifferences::{Fdm1dMesher, FdmSchemeDesc};
use rustingale_models::equity::HestonModel;
use rustingale_models::finitedifferences::{
    FdmHestonSolver, FdmHestonVarianceMesher, FdmHestonVarianceMesherParams,
};
use rustingale_models::processes::{GeneralizedBlackScholesProcess, HestonProcess};
use rustingale_termstructures::TermStructure;
use rustingale_termstructures::volatility::{
    BlackConstantVol, LocalConstantVol, LocalVolTermStructure, VolatilityTermStructure,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Exercise, Month, Period, TimeUnit,
};

fn close(calculated: Real, expected: Real, tolerance: Real, what: &str) {
    assert!(
        (calculated - expected).abs() <= tolerance,
        "{what}: calculated {calculated}, expected {expected}, difference {:e}, tolerance {tolerance:e}",
        (calculated - expected).abs()
    );
}

fn a365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn a360() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn flat(today: Date, rate: Real, dc: &DayCounter) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today, rate, dc.clone()).unwrap())
}

#[expect(clippy::too_many_arguments, reason = "C++'s HestonProcess constructor")]
fn heston(
    r_ts: &Arc<dyn YieldTermStructure>,
    q_ts: &Arc<dyn YieldTermStructure>,
    s0: Real,
    v0: Real,
    kappa: Real,
    theta: Real,
    sigma: Real,
    rho: Real,
) -> Arc<HestonProcess> {
    Arc::new(HestonProcess::new(
        Arc::clone(r_ts),
        Arc::clone(q_ts),
        SimpleQuote::new(s0).into_arc(),
        v0,
        kappa,
        theta,
        sigma,
        rho,
    ))
}

fn model(process: &Arc<HestonProcess>) -> Arc<RwLock<HestonModel>> {
    Arc::new(RwLock::new(HestonModel::new(Arc::clone(process)).unwrap()))
}

/// `(npv, delta, gamma, theta)`
type Greeks = (Real, Real, Real, Real);

fn check_greeks(results: &OptionResults, expected: Greeks, tolerance: Real, case: &str) {
    let (npv, delta, gamma, theta) = expected;
    close(results.value, npv, tolerance, &format!("{case}: npv"));
    close(
        results.delta.unwrap(),
        delta,
        tolerance,
        &format!("{case}: delta"),
    );
    close(
        results.gamma.unwrap(),
        gamma,
        tolerance,
        &format!("{case}: gamma"),
    );
    close(
        results.theta.unwrap(),
        theta,
        tolerance,
        &format!("{case}: theta"),
    );
}

/// C++'s `ParableLocalVolatility`: `alpha ((s0 - s)² + 25)`.
#[derive(Debug)]
struct ParableLocalVolatility {
    reference_date: Date,
    s0: Real,
    alpha: Real,
    dc: DayCounter,
    calendar: Calendar,
}

impl Extrapolator for ParableLocalVolatility {
    fn enable_extrapolation(&mut self) {}

    fn disable_extrapolation(&mut self) {}

    fn allows_extrapolation(&self) -> bool {
        false
    }
}

impl TermStructure for ParableLocalVolatility {
    fn day_counter(&self) -> &DayCounter {
        &self.dc
    }

    fn reference_date(&self) -> Date {
        self.reference_date
    }

    fn max_date(&self) -> Date {
        Date::max_date()
    }

    fn calendar(&self) -> &Calendar {
        &self.calendar
    }
}

impl VolatilityTermStructure for ParableLocalVolatility {
    fn business_day_convention(&self) -> BusinessDayConvention {
        BusinessDayConvention::Following
    }

    fn min_strike(&self) -> Rate {
        0.0
    }

    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }
}

impl LocalVolTermStructure for ParableLocalVolatility {
    fn local_vol_impl(&self, _t: Time, s: Real) -> Result<Volatility> {
        Ok(self.alpha * ((self.s0 - s).powi(2) + 25.0))
    }
}

#[test]
fn test_fdm_heston_variance_mesher() {
    let today = Date::new(22, Month::February, 2018).unwrap();
    let dc = a365();
    let rate = flat(today, 0.02, &dc);
    let process = heston(&rate, &rate, 100.0, 0.09, 1.0, 0.09, 0.2, -0.5);
    let defaults = FdmHestonVarianceMesherParams::default();
    let mesher = FdmHestonVarianceMesher::new(5, &process, 1.0, &defaults).unwrap();

    let expected = [
        0.0,
        6.652_314e-02,
        9.000_000e-02,
        1.095_781e-01,
        2.563_610e-01,
    ];
    // the quantiles come from the non-central chi-squared inverse, whose CDF
    // here uses Benton and Krishnamoorthy's series at large non-centrality
    // where C++ uses Ding's: the grid agrees to 1e-10
    let cpp = [
        0.0,
        0.06652313564983492,
        0.09,
        0.10957806655052589,
        0.2563609650349704,
    ];
    for (i, &x) in mesher.locations().iter().enumerate() {
        close(x, expected[i], 1e-6, &format!("variance mesh point {i}"));
        close(
            x,
            cpp[i],
            1e-9,
            &format!("variance mesh point {i} against C++"),
        );
    }
    close(
        mesher.vola_estimate(),
        0.2964260550157813,
        1e-10,
        "vola estimate against C++",
    );

    let l_vol: Arc<dyn LocalVolTermStructure> =
        Arc::new(LocalConstantVol::new(today, 2.5, dc.clone()));
    let const_slv_mesher =
        FdmHestonVarianceMesher::with_leverage_function(5, &process, Some(&l_vol), 1.0, &defaults)
            .unwrap();
    close(
        const_slv_mesher.vola_estimate(),
        2.5 * mesher.vola_estimate(),
        1e-6,
        "constant leverage vola estimate",
    );

    let alpha = 0.01;
    let leverage_fct: Arc<dyn LocalVolTermStructure> = Arc::new(ParableLocalVolatility {
        reference_date: today,
        s0: 100.0,
        alpha,
        dc,
        calendar: Calendar::new(NullCalendar::new()),
    });
    let params = FdmHestonVarianceMesherParams {
        t_avg_steps: 1,
        epsilon: 0.01,
        ..defaults
    };
    let slv_mesher = FdmHestonVarianceMesher::with_leverage_function(
        5,
        &process,
        Some(&leverage_fct),
        0.5,
        &params,
    )
    .unwrap();
    let initial_vol_estimate = FdmHestonVarianceMesher::new(5, &process, 0.5, &params)
        .unwrap()
        .vola_estimate();
    // Mathematica's integral of the leverage function over the likely spots
    let leverage_avg = 0.455_881 / (1.0 - 0.02);
    let expected = Real::midpoint(
        leverage_avg,
        leverage_fct.local_vol_time(0.0, 100.0, true).unwrap(),
    ) * initial_vol_estimate;
    close(
        slv_mesher.vola_estimate(),
        expected,
        0.001,
        "parabolic leverage vola estimate",
    );
    close(
        slv_mesher.vola_estimate(),
        0.10073474854461499,
        1e-12,
        "parabolic leverage against C++",
    );
    close(
        initial_vol_estimate,
        0.280329671595966,
        1e-12,
        "initial vola estimate against C++",
    );
}

/// `(type, barrier, rebate, option type, strike, spot, q, r, t, vol, C++ FD Heston, C++ analytic)`:
/// Haug's data, page 72.
type BarrierCase = (
    BarrierType,
    Real,
    Real,
    OptionType,
    Real,
    Real,
    Rate,
    Rate,
    Time,
    Volatility,
    Real,
    Real,
);
const BARRIER_CASES: [BarrierCase; 72] = [
    (
        DownOut,
        95.0,
        3.0,
        Call,
        90.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        9.025345649184358,
        9.024726751535681,
    ),
    (
        DownOut,
        95.0,
        3.0,
        Call,
        100.0,
        100.0,
        0.0,
        0.08,
        1.0,
        0.3,
        8.72767144394107,
        8.728296757364495,
    ),
    (
        DownOut,
        95.0,
        3.0,
        Call,
        110.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        4.87967147934604,
        4.880971146087918,
    ),
    (
        DownOut, 100.0, 3.0, Call, 90.0, 100.0, 0.0, 0.08, 0.25, 0.25, 3.0, 3.0,
    ),
    (
        DownOut, 100.0, 3.0, Call, 100.0, 100.0, 0.04, 0.08, 0.5, 0.25, 3.0, 3.0,
    ),
    (
        DownOut, 100.0, 3.0, Call, 110.0, 100.0, 0.04, 0.08, 0.5, 0.25, 3.0, 3.0,
    ),
    (
        UpOut,
        105.0,
        3.0,
        Call,
        90.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        2.6815086374119246,
        2.6784755571324013,
    ),
    (
        UpOut,
        105.0,
        3.0,
        Call,
        100.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        2.3591016195489343,
        2.3588089488629933,
    ),
    (
        UpOut,
        105.0,
        3.0,
        Call,
        110.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        2.345333551158209,
        2.346189709301406,
    ),
    (
        DownIn,
        95.0,
        3.0,
        Call,
        90.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        7.780376822549178,
        7.77203592837209,
    ),
    (
        DownIn,
        95.0,
        3.0,
        Call,
        100.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        4.024740335676093,
        4.019155704102533,
    ),
    (
        DownIn,
        95.0,
        3.0,
        Call,
        110.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        2.0662646776978875,
        2.0629053656253804,
    ),
    (
        DownIn,
        100.0,
        3.0,
        Call,
        90.0,
        100.0,
        0.0,
        0.08,
        0.25,
        0.25,
        12.753699016586769,
        12.745852198326858,
    ),
    (
        DownIn,
        100.0,
        3.0,
        Call,
        100.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        7.865394049030538,
        7.860953638078826,
    ),
    (
        DownIn,
        100.0,
        3.0,
        Call,
        110.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        3.9920760496404704,
        3.9899995324194393,
    ),
    (
        UpIn,
        105.0,
        3.0,
        Call,
        90.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        14.12712110243014,
        14.121141707725828,
    ),
    (
        UpIn,
        105.0,
        3.0,
        Call,
        100.0,
        100.0,
        0.0,
        0.08,
        0.4,
        0.25,
        8.511891124346915,
        8.507745254716719,
    ),
    (
        UpIn,
        105.0,
        3.0,
        Call,
        110.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.15,
        2.429630072409359,
        2.427030300985357,
    ),
    (
        DownOut,
        95.0,
        3.0,
        Call,
        90.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        8.833974548346786,
        8.83340654030482,
    ),
    (
        DownOut,
        95.0,
        3.0,
        Call,
        100.0,
        100.0,
        0.0,
        0.08,
        0.4,
        0.35,
        7.481535145329751,
        7.482462928534617,
    ),
    (
        DownOut,
        95.0,
        3.0,
        Call,
        110.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        5.417090299913227,
        5.4182626959947005,
    ),
    (
        DownOut, 100.0, 3.0, Call, 90.0, 100.0, 0.04, 0.08, 0.5, 0.15, 3.0, 3.0,
    ),
    (
        DownOut, 100.0, 3.0, Call, 100.0, 100.0, 0.04, 0.08, 0.5, 0.3, 3.0, 3.0,
    ),
    (
        DownOut, 100.0, 3.0, Call, 110.0, 100.0, 0.0, 0.0, 1.0, 0.2, 3.0, 3.0,
    ),
    (
        UpOut,
        105.0,
        3.0,
        Call,
        90.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        2.6363954031424237,
        2.6339470203840003,
    ),
    (
        UpOut,
        105.0,
        3.0,
        Call,
        100.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        2.4398587422148044,
        2.4396136781709545,
    ),
    (
        UpOut,
        105.0,
        3.0,
        Call,
        110.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        2.43152179404167,
        2.432234940234715,
    ),
    (
        DownIn,
        95.0,
        3.0,
        Call,
        90.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        9.030156889183894,
        9.02057823870545,
    ),
    (
        DownIn,
        95.0,
        3.0,
        Call,
        100.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        5.154066863562236,
        5.14753218008774,
    ),
    (
        DownIn,
        95.0,
        3.0,
        Call,
        110.0,
        100.0,
        0.0,
        0.08,
        1.0,
        0.3,
        6.827168254381562,
        6.816938240947658,
    ),
    (
        DownIn,
        100.0,
        3.0,
        Call,
        90.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        14.902991812088743,
        14.892962857197745,
    ),
    (
        DownIn,
        100.0,
        3.0,
        Call,
        100.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        9.2232058184828,
        9.217729339018945,
    ),
    (
        DownIn,
        100.0,
        3.0,
        Call,
        110.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        5.319692309708461,
        5.316887684903577,
    ),
    (
        UpIn,
        105.0,
        3.0,
        Call,
        90.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        15.228999254418703,
        15.221224776589327,
    ),
    (
        UpIn,
        105.0,
        3.0,
        Call,
        100.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        9.745749921740382,
        9.740324600623573,
    ),
    (
        UpIn,
        105.0,
        3.0,
        Call,
        110.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        5.850573361139178,
        5.846861684444445,
    ),
    (
        DownOut,
        95.0,
        3.0,
        Put,
        90.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        2.2798207595808067,
        2.2807060841549083,
    ),
    (
        DownOut,
        95.0,
        3.0,
        Put,
        100.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        2.295867775480007,
        2.295557229685863,
    ),
    (
        DownOut,
        95.0,
        3.0,
        Put,
        110.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        2.6279042783938125,
        2.6247564463001387,
    ),
    (
        DownOut, 100.0, 3.0, Put, 90.0, 100.0, 0.04, 0.08, 0.5, 0.25, 3.0, 3.0,
    ),
    (
        DownOut, 100.0, 3.0, Put, 100.0, 100.0, 0.04, 0.08, 0.5, 0.25, 3.0, 3.0,
    ),
    (
        DownOut,
        100.0,
        3.0,
        Put,
        110.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        3.0,
        3.000000000000007,
    ),
    (
        UpOut,
        105.0,
        3.0,
        Put,
        90.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        3.7774103321865677,
        3.7786574249982436,
    ),
    (
        UpOut,
        105.0,
        3.0,
        Put,
        100.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        5.493021838160838,
        5.494130333205206,
    ),
    (
        UpOut,
        105.0,
        3.0,
        Put,
        110.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        7.517272293607365,
        7.516650610119989,
    ),
    (
        DownIn,
        95.0,
        3.0,
        Put,
        90.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        2.96435863436357,
        2.9631338331036607,
    ),
    (
        DownIn,
        95.0,
        3.0,
        Put,
        100.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        6.574475044186917,
        6.57319215431967,
    ),
    (
        DownIn,
        95.0,
        3.0,
        Put,
        110.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        11.98103482898856,
        11.979880361328057,
    ),
    (
        DownIn,
        100.0,
        3.0,
        Put,
        90.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        2.290319286540919,
        2.2899629379647095,
    ),
    (
        DownIn,
        100.0,
        3.0,
        Put,
        100.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        5.916482712263466,
        5.914872404711673,
    ),
    (
        DownIn,
        100.0,
        3.0,
        Put,
        110.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        11.655078999978914,
        11.65075982833433,
    ),
    (
        UpIn,
        105.0,
        3.0,
        Put,
        90.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        1.4696763298663384,
        1.4680370772107831,
    ),
    (
        UpIn,
        105.0,
        3.0,
        Put,
        100.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.25,
        3.380228249614615,
        3.3774736357507846,
    ),
    (
        UpIn,
        105.0,
        3.0,
        Put,
        110.0,
        100.0,
        0.0,
        0.04,
        1.0,
        0.15,
        5.604302924616793,
        5.601331568307204,
    ),
    (
        DownOut,
        95.0,
        3.0,
        Put,
        90.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        2.4169787172194166,
        2.4177306826211886,
    ),
    (
        DownOut,
        95.0,
        3.0,
        Put,
        100.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        2.426781632931276,
        2.426514020364534,
    ),
    (
        DownOut,
        95.0,
        3.0,
        Put,
        110.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        2.627092236178144,
        2.624528432919968,
    ),
    (
        DownOut, 100.0, 3.0, Put, 90.0, 100.0, 0.04, 0.08, 0.5, 0.3, 3.0, 3.0,
    ),
    (
        DownOut, 100.0, 3.0, Put, 100.0, 100.0, 0.04, 0.08, 0.5, 0.3, 3.0, 3.0,
    ),
    (
        DownOut,
        100.0,
        3.0,
        Put,
        110.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        3.0,
        3.000000000000007,
    ),
    (
        UpOut,
        105.0,
        3.0,
        Put,
        90.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        4.230551243702783,
        4.2316945500338194,
    ),
    (
        UpOut,
        105.0,
        3.0,
        Put,
        100.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        5.802991610231806,
        5.803941206290323,
    ),
    (
        UpOut,
        105.0,
        3.0,
        Put,
        110.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        7.563631689515324,
        7.563142466823664,
    ),
    (
        DownIn,
        95.0,
        3.0,
        Put,
        90.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        3.884772510357509,
        3.8833313337398683,
    ),
    (
        DownIn,
        95.0,
        3.0,
        Put,
        100.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        7.80788173774596,
        7.806156007099769,
    ),
    (
        DownIn,
        95.0,
        3.0,
        Put,
        110.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        13.316033410850263,
        13.314141469711025,
    ),
    (
        DownIn,
        100.0,
        3.0,
        Put,
        90.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        3.3406116021349845,
        3.340040094548531,
    ),
    (
        DownIn,
        100.0,
        3.0,
        Put,
        100.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        7.273523745235295,
        7.271648105651778,
    ),
    (
        DownIn,
        100.0,
        3.0,
        Put,
        110.0,
        100.0,
        0.04,
        0.08,
        1.0,
        0.15,
        9.039329360324245,
        9.035606901083028,
    ),
    (
        UpIn,
        105.0,
        3.0,
        Put,
        90.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        2.0724632039045883,
        2.070554484290294,
    ),
    (
        UpIn,
        105.0,
        3.0,
        Put,
        100.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        4.432934980475875,
        4.429915839137038,
    ),
    (
        UpIn,
        105.0,
        3.0,
        Put,
        110.0,
        100.0,
        0.04,
        0.08,
        0.5,
        0.3,
        8.380757177543527,
        8.376714453770386,
    ),
];

#[test]
fn test_fdm_heston_barrier_vs_black_scholes() {
    let dc = a365();
    let today = Date::new(28, Month::March, 2004).unwrap();
    for (
        i,
        &(
            barrier_type,
            barrier,
            rebate,
            option_type,
            strike,
            s,
            q,
            r,
            t,
            v,
            cpp_heston,
            cpp_analytic,
        ),
    ) in BARRIER_CASES.iter().enumerate()
    {
        let ex_date = today + (t * 365.0).round() as i32;
        let option = BarrierOption::new(
            barrier_type,
            barrier,
            rebate,
            PlainVanillaPayoff::new(option_type, strike),
            Exercise::european(ex_date),
        );
        let (q_ts, r_ts) = (flat(today, q, &dc), flat(today, r, &dc));
        let bs_process = Arc::new(
            GeneralizedBlackScholesProcess::with_constant_vol(
                SimpleQuote::new(s).into_arc(),
                Arc::clone(&q_ts),
                Arc::clone(&r_ts),
                Arc::new(BlackConstantVol::new(
                    today,
                    Calendar::new(NullCalendar::new()),
                    v,
                    dc.clone(),
                )),
            )
            .unwrap(),
        );
        let expected = AnalyticBarrierEngine::new(bs_process)
            .calculate(&option)
            .unwrap()
            .value;

        let v0 = v * v;
        let process = heston(&r_ts, &q_ts, s, v0, 1.0, v0, 0.005, 0.0);
        let calculated = FdHestonBarrierEngine::new(model(&process))
            .with_t_grid(200)
            .with_x_grid(101)
            .with_v_grid(3)
            .calculate(&option)
            .unwrap()
            .value;
        let case = format!("barrier case {i}");
        assert!(
            ((calculated - expected) / expected).abs() <= 0.0025,
            "{case}: Heston {calculated} against Black-Scholes {expected}"
        );
        close(
            expected,
            cpp_analytic,
            1e-12,
            &format!("{case}: analytic against C++"),
        );
        close(
            calculated,
            cpp_heston,
            1e-11,
            &format!("{case}: FD Heston against C++"),
        );
    }
}

fn hull_process(today: Date) -> Arc<HestonProcess> {
    let dc = a365();
    heston(
        &flat(today, 0.05, &dc),
        &flat(today, 0.0, &dc),
        100.0,
        0.04,
        2.5,
        0.04,
        0.66,
        -0.8,
    )
}

#[test]
fn test_fdm_heston_barrier() {
    let today = Date::new(28, Month::March, 2004).unwrap();
    let option = BarrierOption::new(
        UpOut,
        135.0,
        0.0,
        PlainVanillaPayoff::new(Call, 100.0),
        Exercise::european(Date::new(28, Month::March, 2005).unwrap()),
    );
    let results = FdHestonBarrierEngine::new(model(&hull_process(today)))
        .with_t_grid(50)
        .with_x_grid(400)
        .with_v_grid(100)
        .calculate(&option)
        .unwrap();
    close(results.value, 9.1530, 0.01, "npv");
    close(results.delta.unwrap(), 0.5218, 0.01, "delta");
    close(results.gamma.unwrap(), -0.0354, 0.01, "gamma");
    check_greeks(
        &results,
        (
            9.153202267489425,
            0.5217909090914999,
            -0.03549269229124611,
            -2.6429175020733373,
        ),
        1e-11,
        "against C++",
    );
}

#[test]
fn test_fdm_heston_american() {
    let today = Date::new(28, Month::March, 2004).unwrap();
    let option = VanillaOption::new(
        PlainVanillaPayoff::new(Put, 100.0),
        Exercise::american_until(Date::new(28, Month::March, 2005).unwrap(), false),
    );
    let results = FdHestonVanillaEngine::new(model(&hull_process(today)))
        .with_t_grid(200)
        .with_x_grid(100)
        .with_v_grid(50)
        .calculate(&option)
        .unwrap();
    close(results.value, 5.66032, 0.01, "npv");
    close(results.delta.unwrap(), -0.30065, 0.01, "delta");
    close(results.gamma.unwrap(), 0.02202, 0.01, "gamma");
    check_greeks(
        &results,
        (
            5.658445239757352,
            -0.30031229471116677,
            0.02196347963197547,
            -2.332387248302144,
        ),
        1e-11,
        "against C++",
    );
}

#[test]
fn test_fdm_heston_ikonen_toivanen() {
    // American puts from Ikonen and Toivanen, "Efficient numerical methods
    // for pricing American options under stochastic volatility"
    let today = Date::new(28, Month::March, 2004).unwrap();
    let dc = a360();
    let (r_ts, q_ts) = (flat(today, 0.10, &dc), flat(today, 0.0, &dc));
    let option = VanillaOption::new(
        PlainVanillaPayoff::new(Put, 10.0),
        Exercise::american_until(Date::new(26, Month::June, 2004).unwrap(), false),
    );
    let cases = [
        (8.0, 2.00000, 2.000000012383024),
        (9.0, 1.10763, 1.1071241209645628),
        (10.0, 0.520038, 0.519674167695236),
        (11.0, 0.213681, 0.21352219700538833),
        (12.0, 0.082046, 0.08198538161563194),
    ];
    for (s, expected, cpp) in cases {
        let process = heston(&r_ts, &q_ts, s, 0.0625, 5.0, 0.16, 0.9, 0.1);
        let calculated = FdHestonVanillaEngine::new(model(&process))
            .with_t_grid(100)
            .with_x_grid(400)
            .calculate(&option)
            .unwrap()
            .value;
        close(calculated, expected, 0.001, &format!("spot {s}"));
        close(calculated, cpp, 1e-11, &format!("spot {s} against C++"));
    }
}

/// `(spot, C++ analytic, C++ Hundsdorfer, C++ explicit Euler)`
const BLACK_SCHOLES_CASES: [(Real, Real, Real, Real); 5] = [
    (
        8.0,
        1.7796357247621133,
        1.7796878746963072,
        1.7796758630305825,
    ),
    (
        9.0,
        0.9370199826811615,
        0.9370467854080549,
        0.9370458325377478,
    ),
    (
        10.0,
        0.37854868125643193,
        0.3785554666997335,
        0.37857035208820555,
    ),
    (
        11.0,
        0.11565911449038757,
        0.11565900563629546,
        0.11566634692859719,
    ),
    (
        12.0,
        0.02729913357306404,
        0.027299556472712795,
        0.02729727746093521,
    ),
];

#[test]
fn test_fdm_heston_black_scholes() {
    let today = Date::new(28, Month::March, 2004).unwrap();
    let dc = a360();
    let (r_ts, q_ts) = (flat(today, 0.10, &dc), flat(today, 0.0, &dc));
    let option = VanillaOption::european(
        PlainVanillaPayoff::new(Put, 10.0),
        Date::new(26, Month::June, 2004).unwrap(),
    );
    for (s, cpp_bs, cpp_hundsdorfer, cpp_explicit) in BLACK_SCHOLES_CASES {
        let bs_process = Arc::new(
            GeneralizedBlackScholesProcess::with_constant_vol(
                SimpleQuote::new(s).into_arc(),
                Arc::clone(&q_ts),
                Arc::clone(&r_ts),
                Arc::new(BlackConstantVol::new(
                    today,
                    Calendar::new(NullCalendar::new()),
                    0.25,
                    dc.clone(),
                )),
            )
            .unwrap(),
        );
        let expected = AnalyticEuropeanEngine::new(bs_process)
            .calculate(&option)
            .unwrap()
            .value;
        close(
            expected,
            cpp_bs,
            1e-13,
            &format!("spot {s}: analytic against C++"),
        );

        let process = heston(&r_ts, &q_ts, s, 0.0625, 1.0, 0.0625, 0.0001, 0.0);
        let engine = FdHestonVanillaEngine::new(model(&process))
            .with_x_grid(400)
            .with_v_grid(3);
        let hundsdorfer = engine
            .clone()
            .with_t_grid(100)
            .calculate(&option)
            .unwrap()
            .value;
        close(
            hundsdorfer,
            expected,
            0.0001,
            &format!("spot {s}: Hundsdorfer"),
        );
        close(
            hundsdorfer,
            cpp_hundsdorfer,
            1e-12,
            &format!("spot {s}: Hundsdorfer against C++"),
        );
        let explicit = engine
            .with_t_grid(4000)
            .with_scheme(FdmSchemeDesc::explicit_euler())
            .calculate(&option)
            .unwrap()
            .value;
        close(
            explicit,
            expected,
            0.0001,
            &format!("spot {s}: explicit Euler"),
        );
        close(
            explicit,
            cpp_explicit,
            1e-12,
            &format!("spot {s}: explicit Euler against C++"),
        );
    }
}

#[test]
fn test_fdm_heston_european_with_dividends() {
    let today = Date::new(28, Month::March, 2004).unwrap();
    let option = VanillaOption::new(
        PlainVanillaPayoff::new(Put, 100.0),
        Exercise::american_until(Date::new(28, Month::March, 2005).unwrap(), false),
    );
    let dividends =
        dividend_vector(&[Date::new(28, Month::September, 2004).unwrap()], &[5.0]).unwrap();
    let results = FdHestonVanillaEngine::new(model(&hull_process(today)))
        .with_dividends(dividends)
        .with_t_grid(50)
        .with_x_grid(100)
        .with_v_grid(50)
        .calculate(&option)
        .unwrap();
    close(results.value, 7.38216, 0.01, "npv");
    close(results.delta.unwrap(), -0.397902, 0.01, "delta");
    close(results.gamma.unwrap(), 0.027747, 0.001, "gamma");
    check_greeks(
        &results,
        (
            7.382162879655817,
            -0.39790213121155915,
            0.027746971156778922,
            -1.4988103712703587,
        ),
        1e-11,
        "against C++",
    );
}

/// `(kappa, theta, sigma, rho, r, q, maturity, strike)`
type HestonCase = (Real, Real, Real, Real, Rate, Rate, Time, Real);

/// C++'s FD values by scheme (rows) and model (columns).
const CONVERGENCE_FD: [[Real; 4]; 6] = [
    [
        0.06294858722934321,
        2.0715293155778167,
        4.550817773020687,
        0.021633302095281623,
    ],
    [
        0.062073246632658875,
        2.071529140405033,
        4.550202433786048,
        0.021636744365795494,
    ],
    [
        0.06195240476062562,
        2.071531292431622,
        4.550294660116609,
        0.021635922061927715,
    ],
    [
        0.06241421183176689,
        2.071513767949334,
        4.550147682687416,
        0.021637407010548497,
    ],
    [
        0.062040639270647485,
        2.071549411160474,
        4.550410077707609,
        0.02163589796616842,
    ],
    [
        0.06191959438739669,
        2.071489633674502,
        4.550360671903504,
        0.0216357485762714,
    ],
];

#[test]
fn test_fdm_heston_convergence() {
    // in 't Hout and Foulon, "ADI finite difference schemes for option
    // pricing in the Heston model with correlation"
    let models: [HestonCase; 4] = [
        (1.5, 0.04, 0.3, -0.9, 0.025, 0.0, 1.0, 100.0),
        (3.0, 0.12, 0.04, 0.6, 0.01, 0.04, 1.0, 100.0),
        (0.6067, 0.0707, 0.2928, -0.7571, 0.03, 0.0, 3.0, 100.0),
        (2.5, 0.06, 0.5, -0.1, 0.0507, 0.0469, 0.25, 100.0),
    ];
    let cpp_analytic = [
        0.061796882640862694,
        2.077986553661935,
        4.544256769441434,
        0.02160995934283804,
    ];
    let schemes = [
        FdmSchemeDesc::hundsdorfer(),
        FdmSchemeDesc::modified_craig_sneyd(),
        FdmSchemeDesc::modified_hundsdorfer(),
        FdmSchemeDesc::craig_sneyd(),
        FdmSchemeDesc::tr_bdf2(),
        FdmSchemeDesc::crank_nicolson(),
    ];
    let today = Date::new(28, Month::March, 2004).unwrap();
    let dc = a365();
    for (si, scheme) in schemes.into_iter().enumerate() {
        for (mi, &(kappa, theta, sigma, rho, r, q, t, k)) in models.iter().enumerate() {
            let process = heston(
                &flat(today, r, &dc),
                &flat(today, q, &dc),
                75.0,
                0.04,
                kappa,
                theta,
                sigma,
                rho,
            );
            let option = VanillaOption::european(
                PlainVanillaPayoff::new(Call, k),
                today + Period::new((t * 365.0) as i32, TimeUnit::Days),
            );
            let calculated = FdHestonVanillaEngine::new(model(&process))
                .with_t_grid(60)
                .with_x_grid(101)
                .with_v_grid(51)
                .with_scheme(scheme)
                .calculate(&option)
                .unwrap()
                .value;
            let expected = AnalyticHestonEngine::with_laguerre(model(&process), 144)
                .calculate(&option)
                .unwrap()
                .value;
            let case = format!("scheme {si}, model {mi}");
            assert!(
                ((expected - calculated) / expected).abs() <= 0.02
                    || (expected - calculated).abs() <= 0.002,
                "{case}: FD {calculated} against analytic {expected}"
            );
            close(
                expected,
                cpp_analytic[mi],
                1e-12,
                &format!("{case}: analytic against C++"),
            );
            // Crank-Nicolson (scheme 5) solves its implicit step by BiCGStab
            // to a relative residual of 1e-8
            close(
                calculated,
                CONVERGENCE_FD[si][mi],
                if si == 5 { 1e-9 } else { 1e-11 },
                &format!("{case}: FD against C++"),
            );
        }
    }
}

#[test]
fn test_method_of_lines_and_cn() {
    let today = Date::new(21, Month::February, 2018).unwrap();
    let dc = a365();
    let zero = flat(today, 0.0, &dc);
    let model = model(&heston(&zero, &zero, 100.0, 0.09, 1.0, 0.09, 0.4, -0.75));
    let maturity = today + Period::new(3, TimeUnit::Months);
    let payoff = PlainVanillaPayoff::new(Put, 100.0);
    let option = VanillaOption::new(payoff, Exercise::american_until(maturity, false));
    let engine = FdHestonVanillaEngine::new(Arc::clone(&model))
        .with_t_grid(10)
        .with_x_grid(21)
        .with_v_grid(7);
    let expected = engine.calculate(&option).unwrap().value;
    let mol = engine
        .clone()
        .with_scheme(FdmSchemeDesc::method_of_lines(0.001, 0.01))
        .calculate(&option)
        .unwrap()
        .value;
    let cn = engine
        .with_scheme(FdmSchemeDesc::crank_nicolson())
        .calculate(&option)
        .unwrap()
        .value;
    close(mol, expected, 0.005, "method of lines");
    close(cn, expected, 0.005, "Crank-Nicolson");
    close(
        expected,
        5.8056693336124745,
        1e-11,
        "Hundsdorfer against C++",
    );
    close(mol, 5.805385343595352, 1e-11, "method of lines against C++");
    close(cn, 5.807253576342448, 1e-11, "Crank-Nicolson against C++");

    let barrier_option =
        BarrierOption::new(DownOut, 85.0, 10.0, payoff, Exercise::european(maturity));
    let engine = FdHestonBarrierEngine::new(model)
        .with_t_grid(100)
        .with_x_grid(31)
        .with_v_grid(11);
    let expected = engine.clone().calculate(&barrier_option).unwrap().value;
    let mol = engine
        .clone()
        .with_scheme(FdmSchemeDesc::method_of_lines(0.001, 0.01))
        .calculate(&barrier_option)
        .unwrap()
        .value;
    let cn = engine
        .with_scheme(FdmSchemeDesc::crank_nicolson())
        .calculate(&barrier_option)
        .unwrap()
        .value;
    close(mol, expected, 0.01, "barrier, method of lines");
    close(cn, expected, 0.01, "barrier, Crank-Nicolson");
    close(
        expected,
        4.105095482828076,
        1e-11,
        "barrier, Hundsdorfer against C++",
    );
    close(
        mol,
        4.110845812314105,
        1e-11,
        "barrier, method of lines against C++",
    );
    close(
        cn,
        4.105186490776609,
        1e-11,
        "barrier, Crank-Nicolson against C++",
    );
}

/// `(name, oscillates, C++ largest gamma jump, C++ gamma at 99 and 100)`
const SPURIOUS_CASES: [(&str, bool, Real, Real, Real); 7] = [
    (
        "Craig-Sneyd",
        true,
        0.8236431501416324,
        -0.146219330857019,
        0.12664485323728275,
    ),
    (
        "Hundsdorfer",
        true,
        0.1052377505289814,
        -0.029368211193111643,
        0.0035779139745524733,
    ),
    (
        "Mod. Hundsdorfer",
        true,
        0.35515758599867875,
        -0.1496869987832374,
        -0.02845435302693052,
    ),
    (
        "Douglas",
        true,
        0.9324182273981793,
        -0.13401122742794178,
        0.10212444993772363,
    ),
    (
        "Crank-Nicolson",
        true,
        1.9943205294483661,
        -0.0599633735618497,
        -1.113706358411702,
    ),
    (
        "Implicit",
        false,
        0.0009058721833492683,
        0.00398833030257135,
        0.007087015390318138,
    ),
    (
        "TR-BDF2",
        false,
        0.00040975293485360923,
        0.0016831529429955465,
        0.0021331444759864543,
    ),
];

#[test]
fn test_spurious_oscillations() {
    let today = Date::new(7, Month::June, 2018).unwrap();
    let dc = a365();
    let process = heston(
        &flat(today, 0.0, &dc),
        &flat(today, 0.1, &dc),
        100.0,
        0.005,
        1.0,
        0.005,
        0.4,
        -0.75,
    );
    let engine = FdHestonVanillaEngine::new(model(&process))
        .with_t_grid(6)
        .with_x_grid(200)
        .with_v_grid(13)
        .with_scheme(FdmSchemeDesc::tr_bdf2());
    let option = VanillaOption::european(
        PlainVanillaPayoff::new(Call, 100.0),
        today + Period::new(1, TimeUnit::Years),
    );
    let desc = engine.solver_desc(&option).unwrap().unwrap();

    let schemes = [
        FdmSchemeDesc::craig_sneyd(),
        FdmSchemeDesc::hundsdorfer(),
        FdmSchemeDesc::modified_hundsdorfer(),
        FdmSchemeDesc::douglas(),
        FdmSchemeDesc::crank_nicolson(),
        FdmSchemeDesc::implicit_euler(),
        FdmSchemeDesc::tr_bdf2(),
    ];
    for (scheme, (name, spurious, cpp_maximum, cpp_gamma_99, cpp_gamma_100)) in
        schemes.into_iter().zip(SPURIOUS_CASES)
    {
        let solver = FdmHestonSolver::new(&process, &desc, scheme, None, 1.0, None).unwrap();
        // C++ steps x from 99 by 0.1 while x < 101.001: 21 points
        let mut gammas = Vec::new();
        let mut x: Real = 99.0;
        while x < 101.001 {
            gammas.push(solver.gamma_at(x, 0.005).unwrap());
            x += 0.1;
        }
        assert_eq!(gammas.len(), 21);
        let maximum = gammas
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(Real::MIN, Real::max);
        assert_eq!(
            maximum > 0.01,
            spurious,
            "{name}: largest gamma jump {maximum}"
        );
        // gamma's second difference amplifies the grid's 1e-10 (above) in
        // the oscillating schemes; Crank-Nicolson solves its implicit step
        // by BiCGStab to a relative residual of 1e-8
        let tolerance = if name == "Crank-Nicolson" { 1e-6 } else { 1e-9 };
        close(
            maximum,
            cpp_maximum,
            tolerance,
            &format!("{name}: largest jump against C++"),
        );
        close(
            gammas[0],
            cpp_gamma_99,
            tolerance,
            &format!("{name}: gamma at 99 against C++"),
        );
        close(
            gammas[10],
            cpp_gamma_100,
            tolerance,
            &format!("{name}: gamma at 100 against C++"),
        );
    }
}

#[test]
fn test_american_call_put_parity() {
    // Battauz, De Donno and Sbuelz, "The put-call symmetry for American
    // options in the Heston stochastic volatility model"
    let today = Date::new(15, Month::April, 2022).unwrap();
    let dc = a365();
    // (spot, strike, days, r, q, v0, kappa, theta, sigma, rho, C++ call, C++ put)
    let cases = [
        (
            100.0,
            90.0,
            365,
            0.02,
            0.15,
            0.25,
            1.0,
            0.09,
            0.5,
            -0.75,
            16.366740205744346,
            16.362889889100966,
        ),
        (
            100.0,
            90.0,
            365,
            0.05,
            0.20,
            0.5,
            1.0,
            0.05,
            0.75,
            -0.9,
            19.675306489184266,
            19.65365363130792,
        ),
    ];
    for (spot, strike, days, r, q, v0, kappa, theta, sigma, rho, cpp_call, cpp_put) in cases {
        let maturity = today + Period::new(days, TimeUnit::Days);
        let t_grid = (dc.year_fraction(today, maturity) * 50.0) as usize;
        let exercise = Exercise::american(today, maturity, false).unwrap();
        let price = |option_type, s, k, r, q, kappa, theta, rho| {
            let process = heston(
                &flat(today, r, &dc),
                &flat(today, q, &dc),
                s,
                v0,
                kappa,
                theta,
                sigma,
                rho,
            );
            FdHestonVanillaEngine::new(model(&process))
                .with_t_grid(t_grid)
                .with_x_grid(200)
                .with_v_grid(25)
                .calculate(&VanillaOption::new(
                    PlainVanillaPayoff::new(option_type, k),
                    exercise.clone(),
                ))
                .unwrap()
                .value
        };
        let call = price(Call, spot, strike, r, q, kappa, theta, rho);
        let put_kappa = kappa - sigma * rho;
        let put = price(
            Put,
            strike,
            spot,
            q,
            r,
            put_kappa,
            kappa * theta / put_kappa,
            -rho,
        );
        close(put, call, 0.025, "American call/put symmetry");
        close(call, cpp_call, 1e-10, "call against C++");
        close(put, cpp_put, 1e-10, "put against C++");
    }
}

#[test]
fn test_solver_desc_of_expired_option() {
    let today = Date::new(7, Month::June, 2018).unwrap();
    let dc = a365();
    let process = heston(
        &flat(today, 0.0, &dc),
        &flat(today, 0.1, &dc),
        100.0,
        0.005,
        1.0,
        0.005,
        0.4,
        -0.75,
    );
    let engine = FdHestonVanillaEngine::new(model(&process));
    let expired = VanillaOption::european(PlainVanillaPayoff::new(Call, 100.0), today - 1);
    assert!(engine.solver_desc(&expired).unwrap().is_none());
    assert_eq!(engine.calculate(&expired).unwrap().value, 0.0);
    let live = VanillaOption::european(PlainVanillaPayoff::new(Call, 100.0), today + 30);
    let desc = engine.solver_desc(&live).unwrap().unwrap();
    assert_eq!(desc.time_steps, 100);
    assert_eq!(desc.damping_steps, 0);
    close(desc.maturity, 30.0 / 365.0, 1e-15, "maturity");

    // expiring today: the exercise value; its grid is degenerate
    let today_put = VanillaOption::european(PlainVanillaPayoff::new(Put, 110.0), today);
    let results = engine.calculate(&today_put).unwrap();
    close(results.value, 10.0, 1e-14, "expiring today");
    assert!(results.delta.is_none());
    assert!(engine.solver_desc(&today_put).is_err());
}
