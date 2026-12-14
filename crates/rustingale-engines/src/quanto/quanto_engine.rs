//! Quanto engine wrapping a one-asset engine
//! (`ql/pricingengines/quanto/quantoengine.hpp`).

use std::fmt;
use std::sync::Arc;

use rustingale_cashflows::QuantoTermStructure;
use rustingale_core::{Quote, Result, StrikedTypePayoff, ql_require};
use rustingale_instruments::{OneAssetOption, OptionResults, PricingEngine, QuantoOptionResults};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::BlackVolTermStructure;
use rustingale_termstructures::yields::YieldTermStructure;

/// The exchange rate's at-the-money level for the volatility lookup (C++'s
/// fixed `exchangeRateATMlevel`).
const EXCHANGE_RATE_ATM_LEVEL: f64 = 1.0;

/// Prices an option on a foreign asset paid in domestic currency at a fixed
/// exchange rate (`QuantLib::QuantoEngine<Instr, Engine>`).
///
/// The wrapped engine, built by `factory` on the process, prices the option
/// with the dividend yield replaced by the quanto-adjusted yield
/// `q + r - r_f + ρ σ σ_fx` ([`QuantoTermStructure`]). Value, delta, gamma
/// and theta are the wrapped engine's; rho, dividend rho and vega are adjusted
/// for the dividend yield's dependence on them, and the quanto sensitivities
/// (`qvega`, `qrho`, `qlambda`) are added, all when the wrapped engine gives a
/// dividend rho. Only Black-Scholes processes are supported (as in C++, not
/// Merton's).
pub struct QuantoEngine<F> {
    process: Arc<GeneralizedBlackScholesProcess>,
    foreign_risk_free_rate: Arc<dyn YieldTermStructure>,
    exchange_rate_volatility: Arc<dyn BlackVolTermStructure>,
    correlation: Arc<dyn Quote>,
    factory: F,
}

impl<F> fmt::Debug for QuantoEngine<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QuantoEngine")
            .field("process", &self.process)
            .field("correlation", &self.correlation.value().ok())
            .finish_non_exhaustive()
    }
}

impl<F: Clone> Clone for QuantoEngine<F> {
    fn clone(&self) -> Self {
        Self {
            process: Arc::clone(&self.process),
            foreign_risk_free_rate: Arc::clone(&self.foreign_risk_free_rate),
            exchange_rate_volatility: Arc::clone(&self.exchange_rate_volatility),
            correlation: Arc::clone(&self.correlation),
            factory: self.factory.clone(),
        }
    }
}

impl<F> QuantoEngine<F> {
    /// Quanto engine over the engines `factory` builds on the quanto-adjusted
    /// process.
    pub const fn new(
        process: Arc<GeneralizedBlackScholesProcess>,
        foreign_risk_free_rate: Arc<dyn YieldTermStructure>,
        exchange_rate_volatility: Arc<dyn BlackVolTermStructure>,
        correlation: Arc<dyn Quote>,
        factory: F,
    ) -> Self {
        Self {
            process,
            foreign_risk_free_rate,
            exchange_rate_volatility,
            correlation,
            factory,
        }
    }
}

impl<I, F, E> PricingEngine<I> for QuantoEngine<F>
where
    I: OneAssetOption,
    F: Fn(Arc<GeneralizedBlackScholesProcess>) -> Result<E>,
    E: PricingEngine<I, Results = OptionResults>,
{
    type Results = QuantoOptionResults;

    fn calculate(&self, option: &I) -> Result<QuantoOptionResults> {
        let process = self.process.as_ref();
        let strike = option.payoff().strike();
        let spot = process.state_variable().value()?;
        ql_require!(spot > 0.0, "negative or null underlying");
        let correlation = self.correlation.value()?;

        let dividend_yield: Arc<dyn YieldTermStructure> = Arc::new(QuantoTermStructure::new(
            Arc::clone(process.dividend_yield()),
            Arc::clone(process.risk_free_rate()),
            Arc::clone(&self.foreign_risk_free_rate),
            Arc::clone(process.black_volatility()),
            strike,
            Arc::clone(&self.exchange_rate_volatility),
            EXCHANGE_RATE_ATM_LEVEL,
            correlation,
            spot,
        ));
        let quanto_process = Arc::new(GeneralizedBlackScholesProcess::new(
            Arc::clone(process.state_variable()),
            dividend_yield,
            Arc::clone(process.risk_free_rate()),
            Arc::clone(process.black_volatility()),
        ));
        let original = (self.factory)(quanto_process)?.calculate(option)?;

        let maturity = option.exercise().last_date()?;
        let exchange_rate_vol =
            self.exchange_rate_volatility
                .black_vol(maturity, EXCHANGE_RATE_ATM_LEVEL, false)?;
        let volatility = process
            .black_volatility()
            .black_vol(maturity, spot, false)?;
        let dividend_rho = original.dividend_rho;
        let rho_and_dividend_rho = original.rho.zip(dividend_rho);

        Ok(QuantoOptionResults {
            results: OptionResults {
                delta: original.delta,
                gamma: original.gamma,
                theta: original.theta,
                // the quanto dividend yield moves with the risk-free rate
                rho: rho_and_dividend_rho.map(|(rho, dividend_rho)| rho + dividend_rho),
                dividend_rho: rho_and_dividend_rho.map(|(_, dividend_rho)| dividend_rho),
                // ... and with the volatility
                vega: original.vega.zip(dividend_rho).map(|(vega, dividend_rho)| {
                    vega + correlation * exchange_rate_vol * dividend_rho
                }),
                ..OptionResults::from_value(original.value)
            },
            qvega: dividend_rho.map(|dividend_rho| correlation * volatility * dividend_rho),
            qrho: dividend_rho.map(|dividend_rho| -dividend_rho),
            qlambda: dividend_rho.map(|dividend_rho| exchange_rate_vol * volatility * dividend_rho),
        })
    }
}
