//! Market quote abstractions matching `ql/quote.hpp` and `ql/quotes/`
//! under the explicit-context immutable snapshot architecture.

use crate::errors::{QlError, Result};
use crate::types::Real;
use std::fmt;
use std::sync::Arc;

/// Purely abstract interface for market observables (`QuantLib::Quote`).
///
/// Unlike C++ QuantLib, quotes in Rustingale are immutable, `Send + Sync`
/// snapshots without hidden Observer graphs.
pub trait Quote: Send + Sync + fmt::Debug {
    /// Returns the current quote value, or an error if the quote is invalid.
    ///
    /// # Errors
    ///
    /// Returns [`QlError::InvalidQuote`] (or a specific child quote error) if the
    /// quote or any of its inputs has no valid value.
    fn value(&self) -> Result<Real>;

    /// Returns `true` if this quote holds a valid value.
    fn is_valid(&self) -> bool;
}

impl<T: Quote + ?Sized> Quote for Arc<T> {
    fn value(&self) -> Result<Real> {
        (**self).value()
    }

    fn is_valid(&self) -> bool {
        (**self).is_valid()
    }
}

impl<T: Quote + ?Sized> Quote for &T {
    fn value(&self) -> Result<Real> {
        (**self).value()
    }

    fn is_valid(&self) -> bool {
        (**self).is_valid()
    }
}

/// Immutable market quote storing a single optional value (`QuantLib::SimpleQuote`).
///
/// # Examples
///
/// ```
/// use rustingale_core::{Quote, SimpleQuote};
///
/// let q = SimpleQuote::new(0.05);
/// assert_eq!(q.value()?, 0.05);
/// let bumped = q.with_value(0.06);
/// assert_eq!(bumped.value()?, 0.06);
/// # Ok::<(), rustingale_core::QlError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SimpleQuote {
    value: Option<Real>,
}

impl SimpleQuote {
    /// Creates a valid `SimpleQuote` holding `value`.
    pub const fn new(value: Real) -> Self {
        Self { value: Some(value) }
    }

    /// Creates an empty (invalid) `SimpleQuote`.
    pub const fn empty() -> Self {
        Self { value: None }
    }

    /// Creates a `SimpleQuote` from an `Option<Real>`.
    pub const fn from_option(value: Option<Real>) -> Self {
        Self { value }
    }

    /// Returns a new `SimpleQuote` with an updated value (immutable bump helper).
    #[must_use]
    pub const fn with_value(self, value: Real) -> Self {
        Self { value: Some(value) }
    }

    /// Wraps this quote in an `Arc<dyn Quote>`.
    pub fn into_arc(self) -> Arc<dyn Quote> {
        Arc::new(self)
    }
}

impl Quote for SimpleQuote {
    fn value(&self) -> Result<Real> {
        self.value
            .ok_or_else(|| QlError::InvalidQuote("invalid SimpleQuote".into()))
    }

    fn is_valid(&self) -> bool {
        self.value.is_some()
    }
}

/// Market quote whose value is derived by applying a unary function to another quote
/// (`QuantLib::DerivedQuote`).
#[derive(Clone)]
pub struct DerivedQuote<Q, F> {
    element: Q,
    f: F,
}

impl<Q: fmt::Debug, F> fmt::Debug for DerivedQuote<Q, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DerivedQuote")
            .field("element", &self.element)
            .finish_non_exhaustive()
    }
}

impl<Q, F> DerivedQuote<Q, F> {
    /// Creates a `DerivedQuote` applying `f` to `element`.
    pub const fn new(element: Q, f: F) -> Self {
        Self { element, f }
    }

    /// Returns a reference to the underlying quote.
    pub const fn element(&self) -> &Q {
        &self.element
    }
}

impl<Q, F> Quote for DerivedQuote<Q, F>
where
    Q: Quote,
    F: Fn(Real) -> Real + Send + Sync,
{
    fn value(&self) -> Result<Real> {
        Ok((self.f)(self.element.value()?))
    }

    fn is_valid(&self) -> bool {
        self.element.is_valid()
    }
}

/// Market quote whose value combines two quotes via a binary function
/// (`QuantLib::CompositeQuote`).
#[derive(Clone)]
pub struct CompositeQuote<Q1, Q2, F> {
    element1: Q1,
    element2: Q2,
    f: F,
}

impl<Q1: fmt::Debug, Q2: fmt::Debug, F> fmt::Debug for CompositeQuote<Q1, Q2, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompositeQuote")
            .field("element1", &self.element1)
            .field("element2", &self.element2)
            .finish_non_exhaustive()
    }
}

impl<Q1, Q2, F> CompositeQuote<Q1, Q2, F> {
    /// Creates a `CompositeQuote` applying `f` to `element1` and `element2`.
    pub const fn new(element1: Q1, element2: Q2, f: F) -> Self {
        Self {
            element1,
            element2,
            f,
        }
    }
}

impl<Q1, Q2, F> CompositeQuote<Q1, Q2, F>
where
    Q1: Quote,
    Q2: Quote,
{
    /// Returns the value of the first underlying quote.
    ///
    /// # Errors
    ///
    /// Propagates any error from the first underlying quote.
    pub fn value1(&self) -> Result<Real> {
        self.element1.value()
    }

    /// Returns the value of the second underlying quote.
    ///
    /// # Errors
    ///
    /// Propagates any error from the second underlying quote.
    pub fn value2(&self) -> Result<Real> {
        self.element2.value()
    }
}

impl<Q1, Q2, F> Quote for CompositeQuote<Q1, Q2, F>
where
    Q1: Quote,
    Q2: Quote,
    F: Fn(Real, Real) -> Real + Send + Sync,
{
    fn value(&self) -> Result<Real> {
        Ok((self.f)(self.element1.value()?, self.element2.value()?))
    }

    fn is_valid(&self) -> bool {
        self.element1.is_valid() && self.element2.is_valid()
    }
}

/// Market quote whose value combines an arbitrary number of input quotes via a slice function
/// (`QuantLib::MultiCompositeQuote`).
#[derive(Clone)]
pub struct MultiCompositeQuote<F> {
    elements: Vec<Arc<dyn Quote>>,
    f: F,
}

impl<F> fmt::Debug for MultiCompositeQuote<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MultiCompositeQuote")
            .field("elements", &self.elements)
            .finish_non_exhaustive()
    }
}

impl<F> MultiCompositeQuote<F> {
    /// Creates a `MultiCompositeQuote` applying `f` to the slice of values from `elements`.
    pub fn new(elements: Vec<Arc<dyn Quote>>, f: F) -> Self {
        Self { elements, f }
    }

    /// Returns the number of underlying input quotes.
    pub fn len(&self) -> usize {
        self.elements.len()
    }

    /// Returns `true` if there are no underlying input quotes.
    pub fn is_empty(&self) -> bool {
        self.elements.is_empty()
    }

    /// Returns the value of the `i`-th input quote.
    ///
    /// # Errors
    ///
    /// Returns [`QlError::OutOfRange`] if `i >= self.len()`, or propagates any error
    /// from the selected underlying quote.
    pub fn input_value(&self, i: usize) -> Result<Real> {
        let elem = self.elements.get(i).ok_or_else(|| {
            QlError::OutOfRange(format!(
                "MultiCompositeQuote index {i} out of bounds (len {})",
                self.elements.len()
            ))
        })?;
        elem.value()
    }
}

impl<F> Quote for MultiCompositeQuote<F>
where
    F: Fn(&[Real]) -> Real + Send + Sync,
{
    fn value(&self) -> Result<Real> {
        let mut args = Vec::with_capacity(self.elements.len());
        for elem in &self.elements {
            args.push(elem.value()?);
        }
        Ok((self.f)(&args))
    }

    fn is_valid(&self) -> bool {
        self.elements.iter().all(Quote::is_valid)
    }
}
