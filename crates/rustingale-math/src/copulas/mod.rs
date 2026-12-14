//! Bivariate copula functions and copula random number generators matching `ql/math/copulas/`
//! and `ql/experimental/math/*copularng.hpp`.

pub mod alimikhailhaq;
pub mod clayton;
pub mod farliegumbelmorgenstern;
pub mod frank;
pub mod galambos;
pub mod gaussian;
pub mod gumbel;
pub mod huslerreiss;
pub mod independent;
pub mod marshallolkin;
pub mod max;
pub mod min;
pub mod plackett;

use rustingale_core::{Real, Result, ql_require};

/// Common interface for bivariate copulas on `[0, 1]^2`.
pub trait Copula {
    /// Evaluates the copula at `(x, y)` in `[0, 1]^2`, returning an error if out of domain.
    fn try_value(&self, x: Real, y: Real) -> Result<Real>;

    /// Evaluates the copula at `(x, y)` in `[0, 1]^2`.
    ///
    /// # Panics
    /// Panics if `x` or `y` is outside `[0, 1]`.
    fn value(&self, x: Real, y: Real) -> Real {
        self.try_value(x, y).unwrap_or_else(|e| panic!("{e}"))
    }
}

/// Validates that `(x, y)` lies in `[0, 1]^2`, matching QuantLib's copula argument checks.
#[inline]
pub(crate) fn validate_unit_interval(x: Real, y: Real) -> Result<()> {
    ql_require!(
        (0.0..=1.0).contains(&x),
        "1st argument ({x}) must be in [0,1]"
    );
    ql_require!(
        (0.0..=1.0).contains(&y),
        "2nd argument ({y}) must be in [0,1]"
    );
    Ok(())
}

pub use alimikhailhaq::AliMikhailHaqCopula;
pub use clayton::{ClaytonCopula, ClaytonCopulaRng};
pub use farliegumbelmorgenstern::{
    FarlieGumbelMorgensternCopula, FarlieGumbelMorgensternCopulaRng,
};
pub use frank::{FrankCopula, FrankCopulaRng};
pub use galambos::GalambosCopula;
pub use gaussian::GaussianCopula;
pub use gumbel::GumbelCopula;
pub use huslerreiss::HuslerReissCopula;
pub use independent::IndependentCopula;
pub use marshallolkin::MarshallOlkinCopula;
pub use max::MaxCopula;
pub use min::MinCopula;
pub use plackett::PlackettCopula;
