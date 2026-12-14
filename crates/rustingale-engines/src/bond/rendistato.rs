//! The Rendistato index's yield and the swap equivalent to it
//! (`RendistatoCalculator` in `ql/instruments/bonds/btp.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::DurationType;
use rustingale_core::{Compounding, Quote, Rate, Real, Result, Size, Spread, Time};
use rustingale_indexes::IborIndex;
use rustingale_instruments::{
    Bond, BondFunctions, BondPrice, Btp, FixedRateBond, FixedRateBondTerms, RendistatoBasket,
    VanillaSwap, YieldSolverOptions,
};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::{Date, Frequency, InterestRate, Period, TimeUnit};

use crate::MakeVanillaSwap;

/// The longest swap looked at, in years.
const MAX_SWAP_LENGTH: i32 = 15;

/// A swap and the bond its fixed leg makes, at par.
#[derive(Debug, Clone)]
pub struct RendistatoSwap {
    /// The swap.
    pub swap: VanillaSwap,
    /// Its length in years.
    pub length: Time,
    /// Its fair rate.
    pub rate: Rate,
    /// The yield of the bond.
    pub bond_yield: Rate,
    /// The modified duration of the bond.
    pub duration: Time,
}

/// The yield and duration of a basket of BTPs, and the longest swap of a
/// whole number of years (up to 15) whose duration is not above the
/// basket's (`QuantLib::RendistatoCalculator`).
///
/// Everything is computed when it is created, as of the first bond's
/// settlement date.
#[derive(Debug, Clone)]
pub struct RendistatoCalculator {
    yields: Vec<Rate>,
    durations: Vec<Time>,
    weighted_yield: Rate,
    duration: Time,
    swaps: Vec<RendistatoSwap>,
    equivalent: Size,
}

/// The yield and the modified duration of `bond`.
fn yield_and_duration(
    bond: &Bond,
    clean_price: Real,
    settlement: Date,
    evaluation_date: Date,
) -> Result<(Rate, Time)> {
    let day_counter = Btp::day_counter();
    let y = BondFunctions::yield_rate(
        bond,
        BondPrice::clean(clean_price),
        &day_counter,
        Compounding::Compounded,
        Frequency::Annual,
        Some(settlement),
        evaluation_date,
        YieldSolverOptions::default(),
    )?;
    let duration = BondFunctions::duration(
        bond,
        &InterestRate::new(y, day_counter, Compounding::Compounded, Frequency::Annual)?,
        DurationType::Modified,
        Some(settlement),
        evaluation_date,
    )?;
    Ok((y, duration))
}

impl RendistatoCalculator {
    /// Values `basket` and looks for its equivalent swap against `euribor`,
    /// discounting on `discount_curve`.
    ///
    /// # Errors
    /// Returns an error if a bond or swap cannot be valued.
    pub fn new(
        basket: &RendistatoBasket,
        euribor: &Arc<IborIndex>,
        discount_curve: &Arc<dyn YieldTermStructure>,
        evaluation_date: Date,
    ) -> Result<Self> {
        let settlement = basket.bonds()[0]
            .btp
            .bond()
            .settlement_date(evaluation_date)?;
        let (yields, durations): (Vec<Rate>, Vec<Time>) = basket
            .bonds()
            .iter()
            .map(|bond| {
                let price = bond.clean_price.value()?;
                yield_and_duration(bond.btp.bond(), price, settlement, evaluation_date)
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .unzip();
        let average = |values: &[Real]| basket.weights().zip(values).map(|(w, x)| w * x).sum();
        let duration = average(&durations);

        let mut swaps: Vec<RendistatoSwap> = Vec::new();
        for years in 1..=MAX_SWAP_LENGTH {
            let swap = Self::swap(years, euribor, discount_curve, settlement, evaluation_date)?;
            let too_long = swap.duration > duration;
            swaps.push(swap);
            if too_long {
                break;
            }
        }
        // the last is too long unless the swaps ran out; the shortest will
        // do if all are
        let equivalent = match swaps.last() {
            Some(last) if last.duration > duration => swaps.len().saturating_sub(2),
            _ => swaps.len() - 1,
        };
        Ok(Self {
            weighted_yield: average(&yields),
            yields,
            durations,
            duration,
            swaps,
            equivalent,
        })
    }

    fn swap(
        years: i32,
        euribor: &Arc<IborIndex>,
        discount_curve: &Arc<dyn YieldTermStructure>,
        settlement: Date,
        evaluation_date: Date,
    ) -> Result<RendistatoSwap> {
        let maker = MakeVanillaSwap::new(
            Period::new(years, TimeUnit::Years),
            Arc::clone(euribor),
            evaluation_date,
        )
        .with_fixed_rate(0.05) // any will do
        .with_forward_start(Period::new(1, TimeUnit::Days))
        .with_discounting_term_structure(Arc::clone(discount_curve));
        let swap = maker.build()?;
        let rate = swap.fair_rate(&maker.pricing_engine()?.calculate(&swap)?)?;
        let bond = FixedRateBond::new(FixedRateBondTerms::new(
            2,
            100.0,
            swap.fixed_schedule().clone(),
            vec![rate],
            swap.fixed_vs_floating().fixed_day_count().clone(),
        ))?;
        // par is the value of the floating leg with the final payment
        let (bond_yield, duration) =
            yield_and_duration(bond.bond(), 100.0, settlement, evaluation_date)?;
        Ok(RendistatoSwap {
            swap,
            length: Time::from(years),
            rate,
            bond_yield,
            duration,
        })
    }

    /// The average yield, weighted by the amounts outstanding.
    pub const fn yield_rate(&self) -> Rate {
        self.weighted_yield
    }

    /// The average modified duration, weighted by the amounts outstanding.
    pub const fn duration(&self) -> Time {
        self.duration
    }

    /// Each bond's yield.
    pub fn yields(&self) -> &[Rate] {
        &self.yields
    }

    /// Each bond's modified duration.
    pub fn durations(&self) -> &[Time] {
        &self.durations
    }

    /// The swaps looked at, from one year up to the first that is too long.
    /// (C++ gives 15 of everything, with placeholders for the rest.)
    pub fn swaps(&self) -> &[RendistatoSwap] {
        &self.swaps
    }

    /// The equivalent swap.
    pub fn equivalent_swap(&self) -> &RendistatoSwap {
        &self.swaps[self.equivalent]
    }

    /// The average yield over the equivalent swap's rate.
    pub fn equivalent_swap_spread(&self) -> Spread {
        self.weighted_yield - self.equivalent_swap().rate
    }
}

macro_rules! calculator_quote {
    ($(#[$doc:meta])* $name:ident, |$calculator:ident| $value:expr) => {
        $(#[$doc])*
        #[derive(Debug, Clone)]
        pub struct $name(Arc<RendistatoCalculator>);

        impl $name {
            /// The quote on `calculator`.
            pub const fn new(calculator: Arc<RendistatoCalculator>) -> Self {
                Self(calculator)
            }
        }

        impl Quote for $name {
            fn value(&self) -> Result<Real> {
                let $calculator = &self.0;
                Ok($value)
            }

            fn is_valid(&self) -> bool {
                true
            }
        }
    };
}

calculator_quote!(
    /// The length of the swap equivalent to the basket, in years
    /// (`QuantLib::RendistatoEquivalentSwapLengthQuote`).
    RendistatoEquivalentSwapLengthQuote,
    |calculator| calculator.equivalent_swap().length
);
calculator_quote!(
    /// The basket's yield over the rate of the equivalent swap
    /// (`QuantLib::RendistatoEquivalentSwapSpreadQuote`).
    RendistatoEquivalentSwapSpreadQuote,
    |calculator| calculator.equivalent_swap_spread()
);
