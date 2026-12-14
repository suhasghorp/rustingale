//! CMS spread quotes against model prices
//! (`ql/termstructures/volatility/swaption/cmsmarket.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{CashFlows, CmsCouponPricer};
use rustingale_core::{QlError, Quote, Real, Result, SimpleQuote, Size, ql_require};
use rustingale_indexes::{IborIndex, InterestRateIndex, SwapIndex};
use rustingale_instruments::PricingEngine;
use rustingale_math::{Array, Matrix};
use rustingale_termstructures::{SwaptionVolatilityStructure, YieldTermStructure};
use rustingale_time::{Date, Period, TimeUnit};

use crate::swap::{DiscountingSwapEngine, MakeCms};

/// The market and model values of a [`CmsMarket`], one row per swap
/// length and one column per swap index.
#[derive(Debug, Clone)]
struct Values {
    mkt_bid_spreads: Matrix,
    mkt_ask_spreads: Matrix,
    mkt_spreads: Matrix,
    mdl_spreads: Matrix,
    err_spreads: Matrix,
    mkt_spot_cms_leg_npv: Matrix,
    mdl_spot_cms_leg_npv: Matrix,
    err_spot_cms_leg_npv: Matrix,
    mkt_fwd_cms_leg_npv: Matrix,
    mdl_fwd_cms_leg_npv: Matrix,
    err_fwd_cms_leg_npv: Matrix,
}

/// Quoted spreads of CMS swaps (CMS leg against Ibor plus spread) over a
/// set of lengths and swap indexes, and the spreads and CMS-leg values a
/// set of CMS coupon pricers imply (`QuantLib::CmsMarket`).
///
/// The values are computed when the market is built; [`Self::reprice`]
/// gives the market under another volatility or mean reversion (C++
/// reprices in place). The CMS legs of the forward swaps, from each length
/// to the next, are priced with the pricers on the discount curve.
#[derive(Clone)]
pub struct CmsMarket {
    swap_lengths: Vec<Period>,
    swap_indexes: Vec<Arc<SwapIndex>>,
    ibor_index: Arc<IborIndex>,
    bid_ask_spreads: Vec<Vec<Arc<dyn Quote>>>,
    pricers: Vec<Arc<dyn CmsCouponPricer>>,
    discount_curve: Arc<dyn YieldTermStructure>,
    evaluation_date: Date,
    swap_tenors: Vec<Period>,
    /// Ibor-leg value and BPS of the spot swaps, per length and index.
    spot_float_leg_npv: Matrix,
    spot_float_leg_bps: Matrix,
    values: Values,
}

impl std::fmt::Debug for CmsMarket {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CmsMarket")
            .field("swap_lengths", &self.swap_lengths)
            .field("swap_tenors", &self.swap_tenors)
            .field("evaluation_date", &self.evaluation_date)
            .finish_non_exhaustive()
    }
}

impl CmsMarket {
    /// The market of `bid_ask_spreads` (per swap length, a bid and an ask
    /// for each swap index) on CMS swaps of `swap_lengths` against
    /// `ibor_index`, priced with one pricer per swap index.
    ///
    /// # Errors
    /// Returns an error if the quotes or pricers do not match the lengths
    /// and indexes, or if a swap cannot be built or priced.
    pub fn new(
        swap_lengths: Vec<Period>,
        swap_indexes: Vec<Arc<SwapIndex>>,
        ibor_index: Arc<IborIndex>,
        bid_ask_spreads: Vec<Vec<Arc<dyn Quote>>>,
        pricers: Vec<Arc<dyn CmsCouponPricer>>,
        discount_curve: Arc<dyn YieldTermStructure>,
        evaluation_date: Date,
    ) -> Result<Self> {
        let n_exercise = swap_lengths.len();
        let n_indexes = swap_indexes.len();
        let columns = bid_ask_spreads.first().map_or(0, Vec::len);
        ql_require!(
            2 * n_indexes == columns,
            "2*nSwapIndexes_ ({}) != bidAskSpreads columns() ({columns})",
            2 * n_indexes
        );
        ql_require!(
            n_exercise == bid_ask_spreads.len(),
            "nExercise_ ({n_exercise}) != bidAskSpreads rows() ({})",
            bid_ask_spreads.len()
        );
        ql_require!(
            n_indexes == pricers.len(),
            "nSwapIndexes_ ({n_indexes}) != pricers ({})",
            pricers.len()
        );
        let swap_tenors = swap_indexes.iter().map(|index| index.tenor()).collect();
        let mut spot_float_leg_npv = Matrix::zeros(n_exercise, n_indexes);
        let mut spot_float_leg_bps = Matrix::zeros(n_exercise, n_indexes);
        let reference = discount_curve.reference_date();
        for (i, &length) in swap_lengths.iter().enumerate() {
            for (j, index) in swap_indexes.iter().enumerate() {
                let spot = MakeCms::new(
                    length,
                    Arc::clone(index),
                    Some(Arc::clone(&ibor_index)),
                    evaluation_date,
                )
                .build()?;
                let leg = &spot.legs()[1];
                let curve = discount_curve.as_ref();
                spot_float_leg_npv[(i, j)] = CashFlows::npv(
                    leg,
                    curve,
                    false,
                    Some(reference),
                    Some(reference),
                    evaluation_date,
                )?;
                spot_float_leg_bps[(i, j)] = CashFlows::bps(
                    leg,
                    curve,
                    false,
                    Some(reference),
                    Some(reference),
                    evaluation_date,
                )?;
            }
        }
        let mut market = Self {
            swap_lengths,
            swap_indexes,
            ibor_index,
            bid_ask_spreads,
            pricers,
            discount_curve,
            evaluation_date,
            swap_tenors,
            spot_float_leg_npv,
            spot_float_leg_bps,
            values: Values::empty(n_exercise, n_indexes),
        };
        market.values = market.calculate()?;
        Ok(market)
    }

    /// The forward CMS-leg value of the swap from the previous length to
    /// `i`'s on index `j`.
    fn forward_cms_leg_npv(&self, i: Size, j: Size) -> Result<Real> {
        let start = if i > 0 {
            self.swap_lengths[i - 1]
        } else {
            Period::new(0, TimeUnit::Years)
        };
        let swap = MakeCms::new(
            self.swap_lengths[i] - start,
            Arc::clone(&self.swap_indexes[j]),
            Some(Arc::clone(&self.ibor_index)),
            self.evaluation_date,
        )
        .with_forward_start(start)
        .with_cms_coupon_pricer(Arc::clone(&self.pricers[j]))
        .with_discounting_term_structure(Arc::clone(&self.discount_curve))
        .build()?;
        DiscountingSwapEngine::new(Arc::clone(&self.discount_curve), self.evaluation_date)
            .calculate(&swap)?
            .leg_npv(0)
    }

    /// C++ `performCalculations`.
    fn calculate(&self) -> Result<Values> {
        let (n_exercise, n_indexes) = (self.swap_lengths.len(), self.swap_indexes.len());
        let mut v = Values::empty(n_exercise, n_indexes);
        for j in 0..n_indexes {
            let (mut mkt_prev, mut mdl_prev) = (0.0, 0.0);
            for i in 0..n_exercise {
                let ij = (i, j);
                v.mkt_bid_spreads[ij] = self.bid_ask_spreads[i][2 * j].value()?;
                v.mkt_ask_spreads[ij] = self.bid_ask_spreads[i][2 * j + 1].value()?;
                v.mkt_spreads[ij] = Real::midpoint(v.mkt_bid_spreads[ij], v.mkt_ask_spreads[ij]);
                let (float_npv, float_bps) =
                    (self.spot_float_leg_npv[ij], self.spot_float_leg_bps[ij]);
                v.mkt_spot_cms_leg_npv[ij] = -(float_npv + float_bps * v.mkt_spreads[ij] / 1e-4);
                v.mkt_fwd_cms_leg_npv[ij] = v.mkt_spot_cms_leg_npv[ij] - mkt_prev;
                mkt_prev = v.mkt_spot_cms_leg_npv[ij];
                v.mdl_fwd_cms_leg_npv[ij] = self.forward_cms_leg_npv(i, j)?;
                v.err_fwd_cms_leg_npv[ij] = v.mdl_fwd_cms_leg_npv[ij] - v.mkt_fwd_cms_leg_npv[ij];
                v.mdl_spot_cms_leg_npv[ij] = mdl_prev + v.mdl_fwd_cms_leg_npv[ij];
                mdl_prev = v.mdl_spot_cms_leg_npv[ij];
                v.err_spot_cms_leg_npv[ij] =
                    v.mdl_spot_cms_leg_npv[ij] - v.mkt_spot_cms_leg_npv[ij];
                let npv = float_npv + v.mdl_spot_cms_leg_npv[ij];
                v.mdl_spreads[ij] = -npv / float_bps * 1e-4;
                v.err_spreads[ij] = v.mdl_spreads[ij] - v.mkt_spreads[ij];
            }
        }
        Ok(v)
    }

    /// The market priced on `vol` and, if given, with `mean_reversion` in
    /// every pricer (C++ `reprice`).
    ///
    /// # Errors
    /// Returns an error if a mean reversion is given and a pricer does not
    /// take one, or if a swap cannot be priced.
    pub fn reprice(
        &self,
        vol: &Arc<dyn SwaptionVolatilityStructure>,
        mean_reversion: Option<Real>,
    ) -> Result<Self> {
        let quote: Option<Arc<dyn Quote>> =
            mean_reversion.map(|m| Arc::new(SimpleQuote::new(m)) as Arc<dyn Quote>);
        let pricers = self
            .pricers
            .iter()
            .enumerate()
            .map(|(j, pricer)| {
                let pricer = pricer.with_swaption_volatility(Arc::clone(vol));
                match &quote {
                    Some(q) => pricer.with_mean_reversion(Arc::clone(q)).ok_or_else(|| {
                        QlError::InvalidArgument(format!(
                            "mean reverting pricer required at index {j}"
                        ))
                    }),
                    None => Ok(pricer),
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let mut market = Self {
            pricers,
            ..self.clone()
        };
        market.values = market.calculate()?;
        Ok(market)
    }

    /// The tenors of the swap indexes.
    pub fn swap_tenors(&self) -> &[Period] {
        &self.swap_tenors
    }

    /// The CMS swap lengths.
    pub fn swap_lengths(&self) -> &[Period] {
        &self.swap_lengths
    }

    /// The pricers, one per swap index.
    pub fn pricers(&self) -> &[Arc<dyn CmsCouponPricer>] {
        &self.pricers
    }

    /// The spreads the pricers imply.
    pub const fn implied_cms_spreads(&self) -> &Matrix {
        &self.values.mdl_spreads
    }

    /// Model minus market spreads.
    pub const fn spread_errors(&self) -> &Matrix {
        &self.values.err_spreads
    }

    /// One row per swap index and length: index tenor and swap length (in
    /// their units), bid, ask, mid, model spread, error and the error
    /// outside the bid-ask (in basis points), and the market, model and
    /// error values of the spot and forward CMS legs.
    pub fn browse(&self) -> Matrix {
        let (n_exercise, n_indexes) = (self.swap_lengths.len(), self.swap_indexes.len());
        let v = &self.values;
        let mut result = Matrix::zeros(n_exercise * n_indexes, 14);
        for j in 0..n_indexes {
            for i in 0..n_exercise {
                let (row, ij) = (j * n_exercise + i, (i, j));
                result[(row, 0)] = Real::from(self.swap_tenors[j].length());
                result[(row, 1)] = Real::from(self.swap_lengths[i].length());
                result[(row, 2)] = v.mkt_bid_spreads[ij] * 10000.0;
                result[(row, 3)] = v.mkt_ask_spreads[ij] * 10000.0;
                result[(row, 4)] = v.mkt_spreads[ij] * 10000.0;
                result[(row, 5)] = v.mdl_spreads[ij] * 10000.0;
                result[(row, 6)] = v.err_spreads[ij] * 10000.0;
                result[(row, 7)] = if v.mdl_spreads[ij] > v.mkt_ask_spreads[ij] {
                    (v.mdl_spreads[ij] - v.mkt_ask_spreads[ij]) * 10000.0
                } else if v.mdl_spreads[ij] < v.mkt_bid_spreads[ij] {
                    (v.mkt_bid_spreads[ij] - v.mdl_spreads[ij]) * 10000.0
                } else {
                    0.0
                };
                result[(row, 8)] = v.mkt_spot_cms_leg_npv[ij];
                result[(row, 9)] = v.mdl_spot_cms_leg_npv[ij];
                result[(row, 10)] = v.err_spot_cms_leg_npv[ij];
                result[(row, 11)] = v.mkt_fwd_cms_leg_npv[ij];
                result[(row, 12)] = v.mdl_fwd_cms_leg_npv[ij];
                result[(row, 13)] = v.err_fwd_cms_leg_npv[ij];
            }
        }
        result
    }

    /// The weighted RMS spread error.
    pub fn weighted_spread_error(&self, weights: &Matrix) -> Real {
        self.weighted_mean(&self.values.err_spreads, weights)
    }

    /// The weighted RMS spot CMS-leg value error.
    pub fn weighted_spot_npv_error(&self, weights: &Matrix) -> Real {
        self.weighted_mean(&self.values.err_spot_cms_leg_npv, weights)
    }

    /// The weighted RMS forward CMS-leg value error.
    pub fn weighted_fwd_npv_error(&self, weights: &Matrix) -> Real {
        self.weighted_mean(&self.values.err_fwd_cms_leg_npv, weights)
    }

    /// The spread errors, each times the square root of its weight.
    pub fn weighted_spread_errors(&self, weights: &Matrix) -> Array {
        self.weighted_means(&self.values.err_spreads, weights)
    }

    /// The spot CMS-leg value errors, each times the square root of its
    /// weight.
    pub fn weighted_spot_npv_errors(&self, weights: &Matrix) -> Array {
        self.weighted_means(&self.values.err_spot_cms_leg_npv, weights)
    }

    /// The forward CMS-leg value errors, each times the square root of its
    /// weight.
    pub fn weighted_fwd_npv_errors(&self, weights: &Matrix) -> Array {
        self.weighted_means(&self.values.err_fwd_cms_leg_npv, weights)
    }

    fn weighted_mean(&self, var: &Matrix, weights: &Matrix) -> Real {
        let (n_exercise, n_indexes) = (self.swap_lengths.len(), self.swap_indexes.len());
        let mut mean = 0.0;
        for i in 0..n_exercise {
            for j in 0..n_indexes {
                mean += weights[(i, j)] * var[(i, j)] * var[(i, j)];
            }
        }
        #[expect(clippy::cast_precision_loss, reason = "small counts")]
        let n = (n_exercise * n_indexes) as Real;
        (mean / n).sqrt()
    }

    fn weighted_means(&self, var: &Matrix, weights: &Matrix) -> Array {
        let (n_exercise, n_indexes) = (self.swap_lengths.len(), self.swap_indexes.len());
        let mut result = Array::new(n_exercise * n_indexes);
        for i in 0..n_exercise {
            for j in 0..n_indexes {
                result[i * n_indexes + j] = weights[(i, j)].sqrt() * var[(i, j)];
            }
        }
        result
    }
}

impl Values {
    fn empty(rows: Size, columns: Size) -> Self {
        let zeros = || Matrix::zeros(rows, columns);
        Self {
            mkt_bid_spreads: zeros(),
            mkt_ask_spreads: zeros(),
            mkt_spreads: zeros(),
            mdl_spreads: zeros(),
            err_spreads: zeros(),
            mkt_spot_cms_leg_npv: zeros(),
            mdl_spot_cms_leg_npv: zeros(),
            err_spot_cms_leg_npv: zeros(),
            mkt_fwd_cms_leg_npv: zeros(),
            mdl_fwd_cms_leg_npv: zeros(),
            err_fwd_cms_leg_npv: zeros(),
        }
    }
}
