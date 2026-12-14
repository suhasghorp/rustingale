//! CMS-spread coupon pricer, matching
//! `ql/experimental/coupons/lognormalcmsspreadpricer.{hpp,cpp}`.

use super::{CmsSpreadCoupon, CmsSpreadCouponPricer};
use crate::{
    CashFlow, CmsCoupon, CmsCouponPricer, Coupon, FloatingRateCoupon, FloatingRateCouponPricer,
};
use rustingale_core::{OptionType, QlError, Quote, Rate, Real, Result, Size, Time, ql_require};
use rustingale_indexes::{Index, InterestRateIndex, SwapIndex};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_math::integrals::GaussHermiteIntegration;
use rustingale_termstructures::{VolatilityType, YieldTermStructure, bachelier_black_formula};
use rustingale_time::Date;
use std::any::Any;
use std::f64::consts::{PI, SQRT_2};
use std::fmt;
use std::sync::Arc;

/// Volatility convention of the joint model of the two swap rates.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub enum SpreadVolatility {
    /// The type and the shifts of the CMS pricer's volatility structure.
    #[default]
    Inherited,
    /// Normally distributed rates.
    ///
    /// Volatilities of another type are converted through the smile section,
    /// which therefore needs an at-the-money level; that of a swaption cube
    /// has one.
    Normal,
    /// Lognormally distributed rates, shifted by the given amounts.
    ///
    /// Volatilities are converted as for [`Normal`](Self::Normal).
    ShiftedLognormal {
        /// Shift of the first swap rate.
        shift1: Real,
        /// Shift of the second swap rate.
        shift2: Real,
    },
}

/// Prices CMS-spread coupons with two correlated swap rates
/// (`QuantLib::LognormalCmsSpreadPricer`).
///
/// The convexity-adjusted swap rates come from a CMS pricer. The spread option
/// is then a one-dimensional Gauss–Hermite integral for (shifted) lognormal
/// rates, and Bachelier's formula for normal ones.
///
/// References: Brigo and Mercurio, *Interest Rate Models: Theory and
/// Practice*, 2nd edition, 13.6.2; <http://ssrn.com/abstract=2686998>.
///
/// # Deviations from C++
///
/// - C++ rewrites options on a negative strike with the two rates exchanged,
///   but leaves each shift at its place, so the second rate gets the shift of
///   the first one. Here the shifts are exchanged too. This matters only when
///   they differ.
/// - That rewriting is needed when the strike *including the shifts* is
///   negative; C++ looks at the strike itself and returns NaN when the two
///   signs differ.
/// - C++ keeps the discount curve of the first coupon priced for all later
///   ones if no curve was given. Here each coupon uses its own index's curve.
/// - The two underlying CMS coupons fix with the convention of the spread
///   coupon, so always on its fixing date.
/// - An explicit volatility type also works without a cube whenever the smile
///   section can convert volatilities.
#[derive(Clone)]
pub struct LognormalCmsSpreadPricer {
    cms_pricer: Arc<dyn CmsCouponPricer>,
    correlation: Arc<dyn Quote>,
    coupon_discount_curve: Option<Arc<dyn YieldTermStructure>>,
    integration: Arc<GaussHermiteIntegration>,
    volatility: SpreadVolatility,
}

impl fmt::Debug for LognormalCmsSpreadPricer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LognormalCmsSpreadPricer")
            .field("volatility", &self.volatility)
            .field("integration_points", &self.integration.order())
            .finish_non_exhaustive()
    }
}

impl LognormalCmsSpreadPricer {
    /// Uses 16 integration points and the CMS pricer's volatility convention.
    ///
    /// Without a `coupon_discount_curve`, prices are discounted on the curve
    /// discounting the coupon's first swap index. Rates do not depend on it.
    ///
    /// # Errors
    ///
    /// Returns an error if the quadrature cannot be set up.
    pub fn new(
        cms_pricer: Arc<dyn CmsCouponPricer>,
        correlation: Arc<dyn Quote>,
        coupon_discount_curve: Option<Arc<dyn YieldTermStructure>>,
    ) -> Result<Self> {
        Ok(Self {
            cms_pricer,
            correlation,
            coupon_discount_curve,
            integration: Arc::new(GaussHermiteIntegration::with_order(16)?),
            volatility: SpreadVolatility::Inherited,
        })
    }

    /// Sets the number of integration points.
    ///
    /// # Errors
    ///
    /// Returns an error for fewer than 4 points.
    pub fn with_integration_points(mut self, points: Size) -> Result<Self> {
        ql_require!(
            points >= 4,
            "at least 4 integration points should be used ({points})"
        );
        self.integration = Arc::new(GaussHermiteIntegration::with_order(points)?);
        Ok(self)
    }

    /// Sets the volatility convention of the joint model.
    #[must_use]
    pub const fn with_volatility(mut self, volatility: SpreadVolatility) -> Self {
        self.volatility = volatility;
        self
    }

    /// The CMS coupon on one of the two swap indexes, with the dates of `coupon`.
    fn cms_coupon(coupon: &CmsSpreadCoupon, index: &Arc<SwapIndex>) -> Result<CmsCoupon> {
        CmsCoupon::new(
            coupon.date(),
            coupon.nominal(),
            coupon.accrual_start_date(),
            coupon.accrual_end_date(),
            Some(coupon.fixing_days()),
            Arc::clone(index),
            1.0,
            0.0,
            Some(coupon.reference_period_start()),
            Some(coupon.reference_period_end()),
            Some(coupon.day_counter().clone()),
            coupon.is_in_arrears(),
            None,
            coupon.fixing_convention(),
        )
    }

    fn context<'a>(
        &self,
        coupon: &'a dyn FloatingRateCoupon,
        eval_date: Date,
    ) -> Result<Context<'a>> {
        let coupon = coupon
            .as_any()
            .downcast_ref::<CmsSpreadCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("CMS spread coupon needed".into()))?;
        let index = coupon.swap_spread_index();
        let (gearing1, gearing2) = (index.gearing1(), index.gearing2());
        ql_require!(
            gearing1 > 0.0 && gearing2 < 0.0,
            "gearing1 ({gearing1}) should be positive while gearing2 ({gearing2}) should be \
             negative"
        );
        let fixing_date = coupon.fixing_date()?;
        let cms1 = Self::cms_coupon(coupon, index.swap_index1())?;
        let cms2 = Self::cms_coupon(coupon, index.swap_index2())?;
        let forwards = [cms1.index_fixing(eval_date)?, cms2.index_fixing(eval_date)?];
        if fixing_date <= eval_date {
            return Ok(Context {
                coupon,
                fixing_date,
                forwards,
                adjusted: forwards,
                is_fixed: true,
            });
        }
        // the CMS coupons have unit gearing and no spread
        let adjusted = [
            self.cms_pricer.swaplet_rate(&cms1, eval_date)?,
            self.cms_pricer.swaplet_rate(&cms2, eval_date)?,
        ];
        Ok(Context {
            coupon,
            fixing_date,
            forwards,
            adjusted,
            is_fixed: false,
        })
    }

    /// Price of one unit of nominal paid for a full year, without gearing.
    fn discount_accrual(&self, coupon: &dyn FloatingRateCoupon) -> Result<Real> {
        let coupon = coupon
            .as_any()
            .downcast_ref::<CmsSpreadCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("CMS spread coupon needed".into()))?;
        let index1 = coupon.swap_spread_index().swap_index1();
        let curve = self
            .coupon_discount_curve
            .as_ref()
            .or_else(|| {
                if index1.exogenous_discount() {
                    index1.discounting_term_structure()
                } else {
                    index1.forwarding_term_structure()
                }
            })
            .ok_or_else(|| {
                QlError::MissingData(format!("no discount curve for {}", index1.name()))
            })?;
        let discount = if coupon.date() > curve.reference_date() {
            curve.discount(coupon.date(), false)?
        } else {
            1.0
        };
        Ok(coupon.accrual_period() * discount)
    }

    /// The volatility convention with its shifts, and the two volatilities.
    fn volatilities(
        &self,
        context: &Context<'_>,
    ) -> Result<(VolatilityType, [Real; 2], [Real; 2])> {
        let surface = self.cms_pricer.swaption_volatility();
        let index = context.coupon.swap_spread_index();
        let date = context.fixing_date;
        let tenors = [index.swap_index1().tenor(), index.swap_index2().tenor()];
        let [rate1, rate2] = context.forwards;
        let (kind, shifts) = match self.volatility {
            SpreadVolatility::Inherited => {
                let kind = surface.volatility_type();
                let shifts = if kind == VolatilityType::ShiftedLognormal {
                    [
                        surface.shift(date, tenors[0], false)?,
                        surface.shift(date, tenors[1], false)?,
                    ]
                } else {
                    [0.0; 2]
                };
                let vols = [
                    surface.volatility(date, tenors[0], rate1, false)?,
                    surface.volatility(date, tenors[1], rate2, false)?,
                ];
                return Ok((kind, shifts, vols));
            }
            SpreadVolatility::Normal => (VolatilityType::Normal, [0.0; 2]),
            SpreadVolatility::ShiftedLognormal { shift1, shift2 } => {
                (VolatilityType::ShiftedLognormal, [shift1, shift2])
            }
        };
        let converted = |tenor, rate, shift| {
            surface
                .smile_section(date, tenor, false)?
                .volatility_for_type(rate, kind, shift)
        };
        let vols = [
            converted(tenors[0], rate1, shifts[0])?,
            converted(tenors[1], rate2, shifts[1])?,
        ];
        Ok((kind, shifts, vols))
    }

    /// Undiscounted option on the index.
    fn option_rate(&self, option: OptionType, strike: Rate, context: &Context<'_>) -> Result<Rate> {
        let index = context.coupon.swap_spread_index();
        let spread = index.combine(context.adjusted[0], context.adjusted[1]);
        if context.is_fixed {
            return Ok((option.sign() * (spread - strike)).max(0.0));
        }
        let time = self
            .cms_pricer
            .swaption_volatility()
            .time_from_reference(context.fixing_date);
        ql_require!(time > 0.0, "non-positive time to fixing ({time})");
        let (kind, shifts, vols) = self.volatilities(context)?;
        // keeps the conditional variance in the integrand positive
        let rho = self.correlation()?.clamp(-0.9999, 0.9999);
        let (g1, g2) = (index.gearing1(), index.gearing2());

        if kind == VolatilityType::Normal {
            let (v1, v2) = (g1 * vols[0], g2 * vols[1]);
            let std_dev = (time * (v1 * v1 + v2 * v2 + 2.0 * rho * v1 * v2)).sqrt();
            return bachelier_black_formula(option, strike, spread, std_dev, 1.0);
        }

        let leg = |i: usize, weight: Real| -> Result<LognormalLeg> {
            let forward = context.forwards[i] + shifts[i];
            let adjusted = context.adjusted[i] + shifts[i];
            ql_require!(
                forward > 0.0 && adjusted > 0.0,
                "shifted swap rates ({forward}, {adjusted}) must be positive"
            );
            Ok(LognormalLeg {
                mean: weight * adjusted,
                std_dev: vols[i] * time.sqrt(),
            })
        };
        let shifted_strike = strike + g1 * shifts[0] + g2 * shifts[1];
        if shifted_strike >= 0.0 {
            Ok(self.spread_option(option, &leg(0, g1)?, &leg(1, -g2)?, shifted_strike, rho))
        } else {
            // max(x, 0) = x + max(-x, 0), where -x is a spread with the rates
            // exchanged and a positive strike
            Ok(option.sign() * (spread - strike)
                + self.spread_option(option, &leg(1, -g2)?, &leg(0, g1)?, -shifted_strike, rho))
        }
    }

    /// Expectation of `max(phi * (X - Y - strike), 0)` for lognormal `X`, `Y`
    /// and a non-negative strike (Brigo and Mercurio, 13.16.2).
    fn spread_option(
        &self,
        option: OptionType,
        long: &LognormalLeg,
        short: &LognormalLeg,
        strike: Real,
        rho: Real,
    ) -> Real {
        let phi = option.sign();
        let cnd = CumulativeNormalDistribution::default();
        let residual = long.std_dev * (1.0 - rho * rho).sqrt();
        let integral = self.integration.integrate(|x| {
            let z = SQRT_2 * x;
            let effective_strike = strike
                + short.mean * (short.std_dev * z - 0.5 * short.std_dev * short.std_dev).exp();
            let loading = rho * long.std_dev;
            let forward = long.mean * (loading * z - 0.5 * loading * loading).exp();
            let payoff = if residual > 0.0 {
                let d1 = (forward / effective_strike).ln() / residual + 0.5 * residual;
                forward * cnd.value(phi * d1) - effective_strike * cnd.value(phi * (d1 - residual))
            } else {
                // no randomness is left once the short leg is known
                phi * (phi * (forward - effective_strike)).max(0.0)
            };
            (-x * x).exp() * phi * payoff
        });
        integral / PI.sqrt()
    }
}

/// What the pricer knows about a coupon.
struct Context<'a> {
    coupon: &'a CmsSpreadCoupon,
    fixing_date: Date,
    /// Forward (or fixed) swap rates.
    forwards: [Rate; 2],
    /// Swap rates with their convexity adjustments.
    adjusted: [Rate; 2],
    is_fixed: bool,
}

/// One geared and shifted swap rate at the fixing date.
struct LognormalLeg {
    mean: Real,
    std_dev: Time,
}

impl FloatingRateCouponPricer for LognormalCmsSpreadPricer {
    fn swaplet_price(&self, coupon: &dyn FloatingRateCoupon, eval_date: Date) -> Result<Real> {
        Ok(self.swaplet_rate(coupon, eval_date)? * self.discount_accrual(coupon)?)
    }

    fn swaplet_rate(&self, coupon: &dyn FloatingRateCoupon, eval_date: Date) -> Result<Rate> {
        let context = self.context(coupon, eval_date)?;
        let [rate1, rate2] = context.adjusted;
        let fixing = context.coupon.swap_spread_index().combine(rate1, rate2);
        Ok(coupon.gearing() * fixing + coupon.spread())
    }

    fn caplet_price(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Real> {
        Ok(self.caplet_rate(coupon, effective_cap, eval_date)? * self.discount_accrual(coupon)?)
    }

    fn caplet_rate(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Rate> {
        let context = self.context(coupon, eval_date)?;
        Ok(coupon.gearing() * self.option_rate(OptionType::Call, effective_cap, &context)?)
    }

    fn floorlet_price(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Real> {
        Ok(self.floorlet_rate(coupon, effective_floor, eval_date)?
            * self.discount_accrual(coupon)?)
    }

    fn floorlet_rate(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Rate> {
        let context = self.context(coupon, eval_date)?;
        Ok(coupon.gearing() * self.option_rate(OptionType::Put, effective_floor, &context)?)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl CmsSpreadCouponPricer for LognormalCmsSpreadPricer {
    fn correlation(&self) -> Result<Real> {
        self.correlation.value()
    }
}
