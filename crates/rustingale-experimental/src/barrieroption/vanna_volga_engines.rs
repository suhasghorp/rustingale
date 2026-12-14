//! Vanna-volga engines for barrier and double-barrier options
//! (`ql/experimental/barrieroption/vannavolgabarrierengine.{hpp,cpp}`,
//! `vannavolgadoublebarrierengine.hpp`).

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use rustingale_core::{
    PlainVanillaPayoff, QlError, Real, Result, Size, StrikedPayoff, StrikedTypePayoff, ql_require,
};
use rustingale_engines::AnalyticBarrierEngine;
use rustingale_instruments::{
    BarrierOption, BarrierType, DoubleBarrierOption, DoubleBarrierType, OptionResults,
    PricingEngine,
};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::{Exercise, ExerciseType};

use super::suo_wang_double_barrier_engine::no_touch;
use super::vanna_volga::{Sensitivities, Shifts, VannaVolgaInterpolation, VannaVolgaMarket};

/// Prices foreign-exchange barrier options with the vanna-volga adjustment
/// for the smile (`QuantLib::VannaVolgaBarrierEngine`).
///
/// The knock-out is worth its price at the at-the-money volatility
/// ([`AnalyticBarrierEngine`]) plus the cost of hedging its vega, vanna and
/// volga with the at-the-money and the two 25-delta options, times the
/// probability of not touching the barrier; the result is kept between zero
/// and the plain option's price. The knock-in is the plain option less the
/// knock-out.
///
/// The plain option is priced on the vanna-volga smile
/// ([`VannaVolgaInterpolation`]) or, better, given with
/// [`with_vanilla_price`](Self::with_vanilla_price).
///
/// European plain-vanilla options without a rebate (C++ takes a rebate, but
/// gets the knock-in and the bound on the knock-out wrong with it). The
/// additional results are C++'s: `Forward`, `StrikeVol`, `VanillaPrice`,
/// `BarrierInPrice`, `BarrierOutPrice` and, unless the barrier is already
/// touched, `lambda`, the probability above. `VanillaPrice` is always the one
/// the other two add up to.
#[derive(Debug, Clone)]
pub struct VannaVolgaBarrierEngine {
    market: VannaVolgaMarket,
    vanilla_price: Option<Real>,
}

impl VannaVolgaBarrierEngine {
    /// Engine on `market`.
    pub const fn new(market: VannaVolgaMarket) -> Self {
        Self {
            market,
            vanilla_price: None,
        }
    }

    /// Takes `price`, read on the market's own smile, for the plain option's
    /// price (C++ `adaptVanDelta` and `bsPriceWithSmile`).
    #[must_use]
    pub const fn with_vanilla_price(mut self, price: Real) -> Self {
        self.vanilla_price = Some(price);
        self
    }
}

impl PricingEngine<BarrierOption> for VannaVolgaBarrierEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &BarrierOption) -> Result<OptionResults> {
        let barrier = option.barrier();
        let down = option.barrier_type().is_down();
        let pricing = Pricing {
            market: &self.market,
            vanilla_price: self.vanilla_price,
            vega_shift: 0.0001,
            knock_in: option.barrier_type().is_knock_in(),
            exercise: option.exercise(),
            payoff: option.payoff(),
            rebate: option.rebate(),
        };
        let knock_out = BarrierOption::new(
            if down {
                BarrierType::DownOut
            } else {
                BarrierType::UpOut
            },
            barrier,
            0.0,
            *option.payoff(),
            option.exercise().clone(),
        );
        pricing.results(
            // on the barrier counts, as in C++
            |spot| {
                if down {
                    spot <= barrier
                } else {
                    spot >= barrier
                }
            },
            |process| {
                AnalyticBarrierEngine::new(process)
                    .calculate(&knock_out)
                    .map(|r| r.value)
            },
            |smile| {
                ql_require!(barrier > 0.0, "the barrier must be positive");
                let sign = if down { -1.0 } else { 1.0 };
                let vol = smile.atm_volatility();
                let std_dev = vol * self.market.maturity.sqrt();
                let drift = smile.drift(&self.market)?;
                let distance = (barrier / smile.spot()).ln();
                let moved = drift * self.market.maturity;
                let touch = phi(sign * (moved - distance) / std_dev)
                    + (2.0 * drift / (vol * vol) * distance).exp()
                        * phi(-sign * (distance + moved) / std_dev);
                Ok(1.0 - touch)
            },
        )
    }
}

/// Prices foreign-exchange double-barrier options with the vanna-volga
/// adjustment for the smile
/// (`QuantLib::VannaVolgaDoubleBarrierEngine<DoubleBarrierEngine>`).
///
/// As [`VannaVolgaBarrierEngine`], for knock-ins and knock-outs, with the
/// knock-out priced at the at-the-money volatility by the engine `factory`
/// builds: a [`SuoWangDoubleBarrierEngine`](super::SuoWangDoubleBarrierEngine)
/// or an [`AnalyticDoubleBarrierEngine`](rustingale_engines::AnalyticDoubleBarrierEngine).
///
/// C++ prices the plain option on a smile built with the foreign discount
/// factor for the domestic one, that is with the spot for the forward; here
/// the smile is the one of the single-barrier engine.
#[derive(Clone)]
pub struct VannaVolgaDoubleBarrierEngine<F> {
    market: VannaVolgaMarket,
    factory: F,
    vanilla_price: Option<Real>,
    series: Size,
}

impl<F> fmt::Debug for VannaVolgaDoubleBarrierEngine<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VannaVolgaDoubleBarrierEngine")
            .field("market", &self.market)
            .field("vanilla_price", &self.vanilla_price)
            .field("series", &self.series)
            .finish_non_exhaustive()
    }
}

impl<F> VannaVolgaDoubleBarrierEngine<F> {
    /// Engine on `market` over the engines of `factory`.
    pub const fn new(market: VannaVolgaMarket, factory: F) -> Self {
        Self {
            market,
            factory,
            vanilla_price: None,
            series: 5,
        }
    }

    /// Takes `price`, read on the market's own smile, for the plain option's
    /// price (C++ `adaptVanDelta` and `bsPriceWithSmile`).
    #[must_use]
    pub const fn with_vanilla_price(mut self, price: Real) -> Self {
        self.vanilla_price = Some(price);
        self
    }

    /// Sums the probability of touching neither barrier over `-series..=series`,
    /// C++'s default being 5. The engine of `factory` has its own setting.
    #[must_use]
    pub const fn with_series(mut self, series: Size) -> Self {
        self.series = series;
        self
    }
}

impl<F, E> PricingEngine<DoubleBarrierOption> for VannaVolgaDoubleBarrierEngine<F>
where
    F: Fn(Arc<GeneralizedBlackScholesProcess>) -> E,
    E: PricingEngine<DoubleBarrierOption, Results = OptionResults>,
{
    type Results = OptionResults;

    fn calculate(&self, option: &DoubleBarrierOption) -> Result<OptionResults> {
        let knock_in = match option.barrier_type() {
            DoubleBarrierType::KnockIn => true,
            DoubleBarrierType::KnockOut => false,
            DoubleBarrierType::Kiko | DoubleBarrierType::Koki => {
                return Err(QlError::InvalidArgument(
                    "only same type barrier supported".into(),
                ));
            }
        };
        let pricing = Pricing {
            market: &self.market,
            vanilla_price: self.vanilla_price,
            vega_shift: 0.001,
            knock_in,
            exercise: option.exercise(),
            payoff: option.payoff(),
            rebate: option.rebate(),
        };
        let (lo, hi) = (option.barrier_lo(), option.barrier_hi());
        let knock_out = DoubleBarrierOption::new(
            DoubleBarrierType::KnockOut,
            lo,
            hi,
            0.0,
            *option.payoff(),
            option.exercise().clone(),
        );
        pricing.results(
            |spot| option.triggered(spot),
            |process| {
                (self.factory)(process)
                    .calculate(&knock_out)
                    .map(|r| r.value)
            },
            |smile| {
                ql_require!(lo > 0.0, "the lower barrier must be positive");
                let std_dev = smile.atm_volatility() * self.market.maturity.sqrt();
                let tilt = smile.drift(&self.market)? * self.market.maturity / std_dev;
                let h = (hi / smile.spot()).ln() / std_dev;
                let l = (lo / smile.spot()).ln() / std_dev;
                Ok(no_touch(h, l, tilt, self.series))
            },
        )
    }
}

fn phi(x: Real) -> Real {
    CumulativeNormalDistribution::standard().value(x)
}

/// What the two engines have in common.
struct Pricing<'a> {
    market: &'a VannaVolgaMarket,
    vanilla_price: Option<Real>,
    vega_shift: Real,
    knock_in: bool,
    exercise: &'a Exercise,
    payoff: &'a StrikedPayoff,
    rebate: Real,
}

impl Pricing<'_> {
    /// The option's results, given whether a spot is beyond a barrier, the
    /// knock-out's Black-Scholes price on a process, and the probability of
    /// not touching a barrier.
    fn results(
        &self,
        touched: impl Fn(Real) -> bool,
        knock_out: impl Fn(Arc<GeneralizedBlackScholesProcess>) -> Result<Real>,
        survival: impl Fn(&VannaVolgaInterpolation) -> Result<Real>,
    ) -> Result<OptionResults> {
        if self.exercise.last_date()? < self.market.domestic_curve.reference_date() {
            return Ok(OptionResults::expired());
        }
        ql_require!(
            self.exercise.exercise_type() == ExerciseType::European,
            "this engine handles only european options"
        );
        let payoff = self.plain_payoff()?;
        ql_require!(
            self.rebate == 0.0,
            "this engine does not manage non-null rebates"
        );

        let smile = VannaVolgaInterpolation::from_market(self.market)?;
        let strike_vol = smile.value(payoff.strike())?;
        let smile_price = smile.black(payoff.option_type(), payoff.strike(), strike_vol)?;
        let vanilla = self.vanilla_price.unwrap_or(smile_price);
        let mut additional = BTreeMap::from([
            ("Forward".to_owned(), smile.forward()),
            ("StrikeVol".to_owned(), strike_vol),
            ("VanillaPrice".to_owned(), vanilla),
        ]);

        let out = if touched(smile.spot()) {
            0.0
        } else {
            let price = |spot, vol| knock_out(self.market.process(spot, vol)?);
            let (spot, vol) = (smile.spot(), smile.atm_volatility());
            let shifts = Shifts {
                vega: self.vega_shift,
                volga: 0.0001,
                vanna: 0.0001,
                spot: 0.0001,
            };
            let adjustment = smile.adjustment(Sensitivities::of(price, spot, vol, shifts)?)?;
            let lambda = survival(&smile)?;
            additional.insert("lambda".to_owned(), lambda);
            (price(spot, vol)? + lambda * (adjustment + vanilla - smile_price))
                .min(vanilla)
                .max(0.0)
        };
        let value = if self.knock_in { vanilla - out } else { out };
        additional.insert("BarrierInPrice".to_owned(), vanilla - out);
        additional.insert("BarrierOutPrice".to_owned(), out);
        Ok(OptionResults {
            additional_results: additional,
            ..OptionResults::from_value(value)
        })
    }

    fn plain_payoff(&self) -> Result<PlainVanillaPayoff> {
        match self.payoff {
            StrikedPayoff::PlainVanilla(payoff) => Ok(*payoff),
            _ => Err(QlError::InvalidArgument("non-plain payoff given".into())),
        }
    }
}
