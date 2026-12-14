//! Quotes of standard deviations implied by option prices
//! (`ql/quotes/impliedstddevquote`, `ql/quotes/eurodollarfuturesquote`).

use std::sync::Arc;

use rustingale_core::{Natural, OptionType, Quote, Real, Result};

use crate::black_formula::black_formula_implied_std_dev;

const ACCURACY: Real = 1.0e-6;
const MAX_ITERATIONS: Natural = 100;

/// The Black standard deviation implied by an undiscounted option price
/// (`QuantLib::ImpliedStdDevQuote`).
///
/// C++ starts each search from the last value found; here it always starts
/// from the given guess.
#[derive(Clone)]
pub struct ImpliedStdDevQuote {
    option_type: OptionType,
    forward: Arc<dyn Quote>,
    price: Arc<dyn Quote>,
    strike: Real,
    guess: Real,
    accuracy: Real,
    max_iterations: Natural,
}

impl std::fmt::Debug for ImpliedStdDevQuote {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImpliedStdDevQuote")
            .field("option_type", &self.option_type)
            .field("strike", &self.strike)
            .field("guess", &self.guess)
            .finish_non_exhaustive()
    }
}

impl ImpliedStdDevQuote {
    /// Quote for an option struck at `strike`, searching from `guess` to an
    /// accuracy of 1e-6 in at most 100 steps.
    pub fn new(
        option_type: OptionType,
        forward: Arc<dyn Quote>,
        price: Arc<dyn Quote>,
        strike: Real,
        guess: Real,
    ) -> Self {
        Self {
            option_type,
            forward,
            price,
            strike,
            guess,
            accuracy: ACCURACY,
            max_iterations: MAX_ITERATIONS,
        }
    }

    /// Sets the accuracy of the search.
    #[must_use]
    pub const fn with_accuracy(mut self, accuracy: Real) -> Self {
        self.accuracy = accuracy;
        self
    }

    /// Sets the largest number of steps of the search.
    #[must_use]
    pub const fn with_max_iterations(mut self, max_iterations: Natural) -> Self {
        self.max_iterations = max_iterations;
        self
    }
}

impl Quote for ImpliedStdDevQuote {
    /// The implied standard deviation, or zero if no standard deviation
    /// gives the price (as in C++).
    fn value(&self) -> Result<Real> {
        let (forward, price) = (self.forward.value()?, self.price.value()?);
        Ok(black_formula_implied_std_dev(
            self.option_type,
            self.strike,
            forward,
            price,
            1.0,
            0.0,
            Some(self.guess),
            self.accuracy,
            self.max_iterations,
        )
        .unwrap_or(0.0))
    }

    fn is_valid(&self) -> bool {
        self.price.is_valid() && self.forward.is_valid()
    }
}

/// The Black standard deviation of the rate implied by options on a
/// Eurodollar future (`QuantLib::EurodollarFuturesImpliedStdDevQuote`).
///
/// Forward, strike and option prices are those of the future, quoted as 100
/// minus the rate. The out-of-the-money option is the one used.
///
/// C++ starts each search from the last value found; here it always starts
/// from the given guess.
#[derive(Clone)]
pub struct EurodollarFuturesImpliedStdDevQuote {
    forward: Arc<dyn Quote>,
    call_price: Option<Arc<dyn Quote>>,
    put_price: Option<Arc<dyn Quote>>,
    /// The strike as a rate: 100 minus the price.
    strike: Real,
    guess: Real,
    accuracy: Real,
    max_iterations: Natural,
}

impl std::fmt::Debug for EurodollarFuturesImpliedStdDevQuote {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EurodollarFuturesImpliedStdDevQuote")
            .field("strike_rate", &self.strike)
            .field("guess", &self.guess)
            .finish_non_exhaustive()
    }
}

impl EurodollarFuturesImpliedStdDevQuote {
    /// Quote for options struck at the price `strike`, searching from 0.15
    /// to an accuracy of 1e-6 in at most 100 steps. An option that is not
    /// quoted can be left out; the quote is then valid only where the other
    /// one is used.
    pub fn new(
        forward: Arc<dyn Quote>,
        call_price: Option<Arc<dyn Quote>>,
        put_price: Option<Arc<dyn Quote>>,
        strike: Real,
    ) -> Self {
        Self {
            forward,
            call_price,
            put_price,
            strike: 100.0 - strike,
            guess: 0.15,
            accuracy: ACCURACY,
            max_iterations: MAX_ITERATIONS,
        }
    }

    /// Sets the starting point of the search.
    #[must_use]
    pub const fn with_guess(mut self, guess: Real) -> Self {
        self.guess = guess;
        self
    }

    /// Sets the accuracy of the search.
    #[must_use]
    pub const fn with_accuracy(mut self, accuracy: Real) -> Self {
        self.accuracy = accuracy;
        self
    }

    /// Sets the largest number of steps of the search.
    #[must_use]
    pub const fn with_max_iterations(mut self, max_iterations: Natural) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// The option used when the forward rate is `forward`: its type on the
    /// rate, and its price. A put on the future is a call on the rate.
    fn option(&self, forward: Real) -> (OptionType, Option<&Arc<dyn Quote>>) {
        if self.strike > forward {
            (OptionType::Call, self.put_price.as_ref())
        } else {
            (OptionType::Put, self.call_price.as_ref())
        }
    }
}

impl Quote for EurodollarFuturesImpliedStdDevQuote {
    /// The implied standard deviation.
    ///
    /// # Errors
    /// Returns an error if a quote needed is missing or invalid, or if no
    /// standard deviation gives the price.
    fn value(&self) -> Result<Real> {
        let forward = 100.0 - self.forward.value()?;
        let (option_type, price) = self.option(forward);
        let price = price
            .ok_or_else(|| {
                rustingale_core::QlError::InvalidQuote(format!(
                    "no price for the {option_type} on the rate"
                ))
            })?
            .value()?;
        black_formula_implied_std_dev(
            option_type,
            self.strike,
            forward,
            price,
            1.0,
            0.0,
            Some(self.guess),
            self.accuracy,
            self.max_iterations,
        )
    }

    fn is_valid(&self) -> bool {
        self.forward
            .value()
            .is_ok_and(|forward| self.option(100.0 - forward).1.is_some_and(Quote::is_valid))
    }
}
