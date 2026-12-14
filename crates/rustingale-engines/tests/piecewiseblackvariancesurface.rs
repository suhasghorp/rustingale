//! The case of `test-suite/piecewiseblackvariancesurface.cpp` that prices
//! with engines; the others are in `rustingale-termstructures/tests`.

use std::sync::Arc;

use rustingale_core::OptionType::Call;
use rustingale_core::{PlainVanillaPayoff, Quote, Real, SimpleQuote};
use rustingale_engines::{AnalyticEuropeanEngine, FdBlackScholesVanillaEngine};
use rustingale_instruments::{PricingEngine, VanillaOption};
use rustingale_math::interpolations::Extrapolator;
use rustingale_models::finitedifferences::FdmBlackScholesVolatility;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::{
    PiecewiseBlackVarianceSurface, SabrSmileSection, SmileSection, VolatilityType,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, Month, Period, TimeUnit};

#[test]
fn test_local_vol_fd_pricing_from_sabr_smiles() {
    const SPOT: Real = 100.0;
    let today = Date::new(15, Month::January, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let (r, q) = (0.03, 0.01);
    let flat = |rate| -> Arc<dyn YieldTermStructure> {
        Arc::new(FlatForward::continuous(today, rate, dc.clone()).unwrap())
    };
    let months = |n| today + Period::new(n, TimeUnit::Months);

    let dates = [3, 6, 12, 24].map(months);
    let smiles = dates
        .iter()
        .map(|&expiry| {
            let t = dc.year_fraction(today, expiry);
            let forward = SPOT * ((r - q) * t).exp();
            let parameters = [0.3, 0.7, 0.4, -0.4];
            Arc::new(
                SabrSmileSection::from_time(
                    t,
                    forward,
                    &parameters,
                    0.0,
                    VolatilityType::ShiftedLognormal,
                )
                .unwrap(),
            ) as Arc<dyn SmileSection>
        })
        .collect();
    let mut surface =
        PiecewiseBlackVarianceSurface::new(today, &dates, smiles, dc.clone()).unwrap();
    surface.enable_extrapolation();

    let spot: Arc<dyn Quote> = SimpleQuote::new(SPOT).into_arc();
    let process = Arc::new(GeneralizedBlackScholesProcess::new(
        spot,
        flat(q),
        flat(r),
        Arc::new(surface),
    ));
    let local_vol = FdBlackScholesVanillaEngine::new(Arc::clone(&process))
        .with_t_grid(100)
        .with_x_grid(200)
        .with_volatility(FdmBlackScholesVolatility::Local {
            illegal_local_vol_overwrite: None,
        });
    let analytic = AnalyticEuropeanEngine::new(process);
    for tenor in [6, 12] {
        for strike in [90.0, 100.0, 110.0] {
            let option =
                VanillaOption::european(PlainVanillaPayoff::new(Call, strike), months(tenor));
            let expected = analytic.calculate(&option).unwrap().value;
            let calculated = local_vol.calculate(&option).unwrap().value;
            assert!(
                (calculated - expected).abs() <= 0.01,
                "{tenor} months, strike {strike}: {calculated}, expected {expected}"
            );
        }
    }
}
