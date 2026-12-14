//! Sticky and ratchet coupon payoffs
//! (`ql/instruments/stickyratchet.{hpp,cpp}`).

use rustingale_core::{Payoff, Real, Time};

/// A rate with a gearing and a spread: `gearing · rate + spread`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GearedRate {
    gearing: Real,
    spread: Real,
}

impl GearedRate {
    /// Rate with `gearing` and `spread`.
    pub const fn new(gearing: Real, spread: Real) -> Self {
        Self { gearing, spread }
    }

    /// The geared rate for `rate`.
    pub fn of(&self, rate: Real) -> Real {
        self.gearing * rate + self.spread
    }
}

/// How a [`StickyRatchetPayoff`] bounds its coupon.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StickyRatchetBounds {
    /// `max(coupon, b)` (`QuantLib::RatchetPayoff`).
    Ratchet(Real),
    /// `min(coupon, b)` (`QuantLib::StickyPayoff`).
    Sticky(Real),
    /// `max(coupon, b₁, b₂)` (`QuantLib::RatchetMaxPayoff`).
    RatchetMax(Real, Real),
    /// `max(min(coupon, b₂), b₁)` (`QuantLib::RatchetMinPayoff`).
    RatchetMin(Real, Real),
    /// `min(max(coupon, b₂), b₁)` (`QuantLib::StickyMaxPayoff`).
    StickyMax(Real, Real),
    /// `min(coupon, b₁, b₂)` (`QuantLib::StickyMinPayoff`).
    StickyMin(Real, Real),
}

/// Coupon on a forward rate, bounded by values fixed earlier
/// (`QuantLib::DoubleStickyRatchetPayoff`).
///
/// A ratchet coupon does not fall below its bound, a sticky one does not
/// rise above it. The bounds are usually earlier rates or coupons (per unit
/// of accrual) with a gearing and a spread of their own, which
/// [`GearedRate::of`] applies. C++ writes the bounds as signed options; they
/// come to the maxima and minima of [`StickyRatchetBounds`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StickyRatchetPayoff {
    coupon: GearedRate,
    bounds: StickyRatchetBounds,
    accrual_factor: Time,
}

impl StickyRatchetPayoff {
    /// Payoff `accrual_factor` times `coupon` of the forward, within
    /// `bounds`.
    pub const fn new(
        coupon: GearedRate,
        bounds: StickyRatchetBounds,
        accrual_factor: Time,
    ) -> Self {
        Self {
            coupon,
            bounds,
            accrual_factor,
        }
    }
}

impl Payoff for StickyRatchetPayoff {
    fn name(&self) -> &str {
        match self.bounds {
            StickyRatchetBounds::Ratchet(_) => "Ratchet",
            StickyRatchetBounds::Sticky(_) => "Sticky",
            StickyRatchetBounds::RatchetMax(..) => "RatchetMax",
            StickyRatchetBounds::RatchetMin(..) => "RatchetMin",
            StickyRatchetBounds::StickyMax(..) => "StickyMax",
            StickyRatchetBounds::StickyMin(..) => "StickyMin",
        }
    }

    /// The amount paid for the forward rate `forward`.
    fn value(&self, forward: Real) -> Real {
        let coupon = self.coupon.of(forward);
        let bounded = match self.bounds {
            StickyRatchetBounds::Ratchet(b) => coupon.max(b),
            StickyRatchetBounds::Sticky(b) => coupon.min(b),
            StickyRatchetBounds::RatchetMax(b1, b2) => coupon.max(b1).max(b2),
            StickyRatchetBounds::RatchetMin(b1, b2) => coupon.min(b2).max(b1),
            StickyRatchetBounds::StickyMax(b1, b2) => coupon.max(b2).min(b1),
            StickyRatchetBounds::StickyMin(b1, b2) => coupon.min(b1).min(b2),
        };
        self.accrual_factor * bounded
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values printed by a reference program built on QuantLib 1.44, at the
    /// forwards 2%, 3.5% and 6%.
    #[test]
    fn payoffs_match_cpp() {
        let low = GearedRate::new(0.9, 0.002).of(0.04);
        let high = GearedRate::new(1.1, -0.003).of(0.05);
        let coupon = GearedRate::new(1.2, 0.001);
        let cases = [
            (
                StickyRatchetBounds::Ratchet(low),
                "Ratchet",
                [0.019, 0.0215, 0.0365],
            ),
            (
                StickyRatchetBounds::Sticky(low),
                "Sticky",
                [0.0125, 0.019, 0.019],
            ),
            (
                StickyRatchetBounds::RatchetMax(low, high),
                "RatchetMax",
                [0.026, 0.026, 0.0365],
            ),
            (
                StickyRatchetBounds::RatchetMin(low, high),
                "RatchetMin",
                [0.019, 0.0215, 0.026],
            ),
            (
                StickyRatchetBounds::RatchetMin(high, low),
                "RatchetMin",
                [0.026; 3],
            ),
            (
                StickyRatchetBounds::StickyMax(low, high),
                "StickyMax",
                [0.019; 3],
            ),
            (
                StickyRatchetBounds::StickyMax(high, low),
                "StickyMax",
                [0.019, 0.0215, 0.026],
            ),
            (
                StickyRatchetBounds::StickyMin(low, high),
                "StickyMin",
                [0.0125, 0.019, 0.019],
            ),
        ];
        for (bounds, name, expected) in cases {
            let payoff = StickyRatchetPayoff::new(coupon, bounds, 0.5);
            assert_eq!(payoff.name(), name);
            for (forward, value) in [0.02, 0.035, 0.06].into_iter().zip(expected) {
                let calculated = payoff.value(forward);
                assert!(
                    (calculated - value).abs() < 1e-15,
                    "{name} at {forward}: {calculated} instead of {value}"
                );
            }
        }
    }
}
