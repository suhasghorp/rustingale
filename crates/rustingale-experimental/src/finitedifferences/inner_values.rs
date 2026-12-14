//! Values on the meshes of the energy engines
//! (`ql/experimental/finitedifferences/fdmexpextouinnervaluecalculator.hpp`,
//! `fdmextoujumpmodelinnervalue.hpp` and `fdmspreadpayoffinnervalue.hpp`).

use std::sync::Arc;

use rustingale_core::{QL_EPSILON, Real, Result, Size, Time, ql_require};
use rustingale_methods::finitedifferences::{
    FdmInnerValueCalculator, FdmLinearOpIterator, FdmMesher,
};

/// A deterministic log price added to a process, piecewise constant in time
/// (C++'s `Shape`, a vector of times and values).
///
/// The value at a time is that of the first time of the shape not before it.
/// With it a model fits a forward curve.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LogPriceShape(Vec<(Time, Real)>);

impl LogPriceShape {
    /// Shape of `points`, times with the values up to them.
    ///
    /// # Errors
    /// Returns an error if there are no points or the times are not
    /// increasing.
    pub fn new(points: Vec<(Time, Real)>) -> Result<Self> {
        ql_require!(!points.is_empty(), "no points given");
        ql_require!(
            points.is_sorted_by(|a, b| a.0 < b.0),
            "times of the shape must be increasing"
        );
        Ok(Self(points))
    }

    /// The value at `t`.
    ///
    /// # Errors
    /// Returns an error after the last time (undefined behaviour in C++).
    pub fn value(&self, t: Time) -> Result<Real> {
        let t = t - QL_EPSILON.sqrt();
        let point = self.0.get(self.0.partition_point(|point| point.0 < t));
        ql_require!(point.is_some(), "time ({t}) is after the end of the shape");
        Ok(point.map_or(0.0, |point| point.1))
    }
}

/// The value at `t` of a shape that may not be given.
pub(super) fn shape_value(shape: Option<&LogPriceShape>, t: Time) -> Result<Real> {
    shape.map_or(Ok(0.0), |shape| shape.value(t))
}

/// The price whose logarithm is the sum of some coordinates and a shape.
#[derive(Clone)]
pub(super) struct ExpPrice {
    mesher: Arc<dyn FdmMesher>,
    shape: Option<LogPriceShape>,
    directions: &'static [Size],
}

impl ExpPrice {
    pub(super) const fn new(
        mesher: Arc<dyn FdmMesher>,
        shape: Option<LogPriceShape>,
        directions: &'static [Size],
    ) -> Self {
        Self {
            mesher,
            shape,
            directions,
        }
    }

    pub(super) fn value(&self, iter: &FdmLinearOpIterator, t: Time) -> Result<Real> {
        let log_price: Real = self
            .directions
            .iter()
            .map(|&direction| self.mesher.location(iter, direction))
            .sum();
        Ok((log_price + shape_value(self.shape.as_ref(), t)?).exp())
    }
}

/// A function of the prices of one or two commodities.
pub(super) struct PriceFunction<const N: usize, F> {
    prices: [ExpPrice; N],
    function: F,
}

impl<const N: usize, F: Fn([Real; N]) -> Result<Real> + Send + Sync> PriceFunction<N, F> {
    pub(super) const fn new(prices: [ExpPrice; N], function: F) -> Self {
        Self { prices, function }
    }
}

impl<const N: usize, F: Fn([Real; N]) -> Result<Real> + Send + Sync> FdmInnerValueCalculator
    for PriceFunction<N, F>
{
    fn inner_value(&self, iter: &FdmLinearOpIterator, t: Time) -> Result<Real> {
        let mut prices = [0.0; N];
        for (value, price) in prices.iter_mut().zip(&self.prices) {
            *value = price.value(iter, t)?;
        }
        (self.function)(prices)
    }
}
