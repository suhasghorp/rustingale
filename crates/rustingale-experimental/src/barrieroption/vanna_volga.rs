//! The vanna-volga smile and adjustment
//! (`ql/experimental/barrieroption/vannavolgainterpolation.hpp` and the
//! common part of `vannavolgabarrierengine.cpp` and
//! `vannavolgadoublebarrierengine.hpp`).

use std::sync::Arc;

use rustingale_core::{
    Compounding, DiscountFactor, OptionType, Quote, Real, Result, SimpleQuote, Time, Volatility,
    ql_require,
};
use rustingale_math::distributions::NormalDistribution;
use rustingale_math::{Array, Matrix};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::{
    AtmType, BlackConstantVol, BlackDeltaCalculator, DeltaType,
};
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_termstructures::{black_formula, black_formula_implied_std_dev};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Calendar, Frequency};

/// The foreign-exchange market a vanna-volga engine prices from: the spot
/// and the curves, and the volatilities of the 25-delta put, the
/// at-the-money option and the 25-delta call.
///
/// C++ takes the three volatilities as `DeltaVolQuote`s, and checks that
/// their deltas are -0.25 and 0.25 and their maturities the same; here they
/// share one maturity and one delta convention.
#[derive(Clone)]
pub struct VannaVolgaMarket {
    /// The spot exchange rate, in domestic currency for a foreign unit.
    pub spot: Arc<dyn Quote>,
    /// The domestic discount curve.
    pub domestic_curve: Arc<dyn YieldTermStructure>,
    /// The foreign discount curve.
    pub foreign_curve: Arc<dyn YieldTermStructure>,
    /// Time to expiry of the three volatilities: the option's.
    pub maturity: Time,
    /// Volatility of the 25-delta put.
    pub put_25_volatility: Arc<dyn Quote>,
    /// Volatility at the money.
    pub atm_volatility: Arc<dyn Quote>,
    /// Volatility of the 25-delta call.
    pub call_25_volatility: Arc<dyn Quote>,
    /// How the deltas are quoted.
    pub delta_type: DeltaType,
    /// What at the money means.
    pub atm_type: AtmType,
}

impl std::fmt::Debug for VannaVolgaMarket {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VannaVolgaMarket")
            .field("spot", &self.spot.value().ok())
            .field("maturity", &self.maturity)
            .field("put_25_volatility", &self.put_25_volatility.value().ok())
            .field("atm_volatility", &self.atm_volatility.value().ok())
            .field("call_25_volatility", &self.call_25_volatility.value().ok())
            .field("delta_type", &self.delta_type)
            .field("atm_type", &self.atm_type)
            .finish_non_exhaustive()
    }
}

/// Volatility smile through three strikes by the vanna-volga method
/// (`QuantLib::VannaVolgaInterpolation`; A. Castagna and F. Mercurio, "The
/// vanna-volga method for implied volatilities", *Risk*, January 2007).
///
/// A call at any strike costs its Black price at the middle volatility plus
/// what the three options hedging its vega, vanna and volga cost above
/// theirs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VannaVolgaInterpolation {
    strikes: [Real; 3],
    vols: [Volatility; 3],
    spot: Real,
    forward: Real,
    domestic_discount: DiscountFactor,
    foreign_discount: DiscountFactor,
    maturity: Time,
}

impl VannaVolgaInterpolation {
    /// Smile with `vols` at `strikes`, the middle ones at the money, for
    /// options expiring in `maturity` with the two discount factors until
    /// then.
    ///
    /// # Errors
    /// Returns an error unless the strikes are positive and increasing and
    /// the spot, the discounts, the maturity and the volatilities positive.
    pub fn new(
        strikes: [Real; 3],
        vols: [Volatility; 3],
        spot: Real,
        domestic_discount: DiscountFactor,
        foreign_discount: DiscountFactor,
        maturity: Time,
    ) -> Result<Self> {
        ql_require!(
            0.0 < strikes[0] && strikes[0] < strikes[1] && strikes[1] < strikes[2],
            "strikes must be positive and increasing, {strikes:?} not allowed"
        );
        for (name, value) in [
            ("spot", spot),
            ("domestic discount", domestic_discount),
            ("foreign discount", foreign_discount),
            ("maturity", maturity),
            ("volatility", vols[0]),
            ("volatility", vols[1]),
            ("volatility", vols[2]),
        ] {
            ql_require!(value > 0.0, "{name} must be positive, {value} not allowed");
        }
        Ok(Self {
            strikes,
            vols,
            spot,
            forward: spot * foreign_discount / domestic_discount,
            domestic_discount,
            foreign_discount,
            maturity,
        })
    }

    /// The smile of `market`.
    pub(super) fn from_market(market: &VannaVolgaMarket) -> Result<Self> {
        let spot = market.spot.value()?;
        let t = market.maturity;
        let domestic = market.domestic_curve.discount_time(t, false)?;
        let foreign = market.foreign_curve.discount_time(t, false)?;
        let vols = [
            market.put_25_volatility.value()?,
            market.atm_volatility.value()?,
            market.call_25_volatility.value()?,
        ];
        let deltas = |option_type, vol: Volatility| {
            let std_dev = vol * t.sqrt();
            BlackDeltaCalculator::new(
                option_type,
                market.delta_type,
                spot,
                domestic,
                foreign,
                std_dev,
            )
        };
        let strikes = [
            deltas(OptionType::Put, vols[0])?.strike_from_delta(-0.25)?,
            deltas(OptionType::Call, vols[1])?.atm_strike(market.atm_type)?,
            deltas(OptionType::Call, vols[2])?.strike_from_delta(0.25)?,
        ];
        Self::new(strikes, vols, spot, domestic, foreign, t)
    }

    /// The volatility at `strike`, inside the three or not.
    ///
    /// # Errors
    /// Returns an error if the strike isn't positive, or if no volatility
    /// gives the price found, as may happen far from the three strikes.
    pub fn value(&self, strike: Real) -> Result<Volatility> {
        ql_require!(
            strike > 0.0,
            "strike must be positive, {strike} not allowed"
        );
        let [k1, k2, k3] = self.strikes;
        let between = |a: Real, b: Real| (b / a).ln();
        let weights = [
            between(strike, k2) * between(strike, k3) / (between(k1, k2) * between(k1, k3)),
            between(k1, strike) * between(strike, k3) / (between(k1, k2) * between(k2, k3)),
            between(k1, strike) * between(k2, strike) / (between(k1, k3) * between(k2, k3)),
        ];
        let vega = self.vanilla(strike).vega;
        let mut price = self.black(OptionType::Call, strike, self.vols[1])?;
        for i in 0..3 {
            let k = self.strikes[i];
            price += vega / self.vanilla(k).vega * weights[i] * self.cost(OptionType::Call, i)?;
        }
        let std_dev = black_formula_implied_std_dev(
            OptionType::Call,
            strike,
            self.forward,
            price,
            self.domestic_discount,
            0.0,
            None,
            1.0e-6,
            100,
        )?;
        Ok(std_dev / self.maturity.sqrt())
    }

    /// The forward exchange rate.
    pub(super) const fn forward(&self) -> Real {
        self.forward
    }

    /// The spot exchange rate.
    pub(super) const fn spot(&self) -> Real {
        self.spot
    }

    /// The volatility at the money.
    pub(super) const fn atm_volatility(&self) -> Volatility {
        self.vols[1]
    }

    /// The Black price of an option at `volatility`.
    pub(super) fn black(
        &self,
        option_type: OptionType,
        strike: Real,
        volatility: Volatility,
    ) -> Result<Real> {
        black_formula(
            option_type,
            strike,
            self.forward,
            volatility * self.maturity.sqrt(),
            self.domestic_discount,
            0.0,
        )
    }

    /// What the `i`-th option costs above its price at the at-the-money
    /// volatility.
    fn cost(&self, option_type: OptionType, i: usize) -> Result<Real> {
        let strike = self.strikes[i];
        Ok(self.black(option_type, strike, self.vols[i])?
            - self.black(option_type, strike, self.vols[1])?)
    }

    /// The sensitivities of a plain option at the at-the-money volatility.
    fn vanilla(&self, strike: Real) -> Sensitivities {
        let vol = self.vols[1];
        let std_dev = vol * self.maturity.sqrt();
        let d1 = (self.forward / strike).ln() / std_dev + 0.5 * std_dev;
        let vega = self.spot
            * NormalDistribution::standard().value(d1)
            * self.maturity.sqrt()
            * self.foreign_discount;
        Sensitivities {
            vega,
            vanna: vega / self.spot * (1.0 - d1 / std_dev),
            volga: vega * d1 * (d1 - std_dev) / vol,
        }
    }

    /// What hedging `exotic`'s sensitivities with the three options costs
    /// above its price at the at-the-money volatility.
    pub(super) fn adjustment(&self, exotic: Sensitivities) -> Result<Real> {
        let hedges = self.strikes.map(|k| self.vanilla(k));
        let matrix = Matrix::from_fn(3, 3, |i, j| hedges[j].as_array()[i]);
        let weights = &matrix.inverse()? * &Array::from(exotic.as_array());
        // the at-the-money option costs no more than its price
        Ok(weights[0] * self.cost(OptionType::Put, 0)?
            + weights[2] * self.cost(OptionType::Call, 2)?)
    }

    /// The continuous rates to the maturity, domestic less foreign, less half
    /// the variance rate: the drift of the spot's logarithm.
    pub(super) fn drift(&self, market: &VannaVolgaMarket) -> Result<Real> {
        let rate = |curve: &dyn YieldTermStructure| {
            curve
                .zero_rate_time(
                    self.maturity,
                    Compounding::Continuous,
                    Frequency::NoFrequency,
                    false,
                )
                .map(|r| r.rate())
        };
        let vol = self.atm_volatility();
        Ok(rate(market.domestic_curve.as_ref())?
            - rate(market.foreign_curve.as_ref())?
            - vol * vol / 2.0)
    }
}

/// Sensitivities to the volatility, to it and the spot, and to it twice.
#[derive(Debug, Clone, Copy)]
pub(super) struct Sensitivities {
    vega: Real,
    vanna: Real,
    volga: Real,
}

/// How far to move the market for an exotic option's sensitivities, the spot
/// as a fraction of itself.
#[derive(Debug, Clone, Copy)]
pub(super) struct Shifts {
    pub(super) vega: Volatility,
    pub(super) volga: Volatility,
    pub(super) vanna: Volatility,
    pub(super) spot: Real,
}

impl Sensitivities {
    const fn as_array(self) -> [Real; 3] {
        [self.vega, self.vanna, self.volga]
    }

    /// The sensitivities of `price`, a function of the spot and the
    /// volatility, by differences.
    pub(super) fn of(
        price: impl Fn(Real, Volatility) -> Result<Real>,
        spot: Real,
        vol: Volatility,
        shifts: Shifts,
    ) -> Result<Self> {
        let vega = |vol| Ok((price(spot, vol + shifts.vega)? - price(spot, vol)?) / shifts.vega);
        let dx = shifts.spot * spot;
        let delta = |vol| Ok((price(spot + dx, vol)? - price(spot - dx, vol)?) / (2.0 * dx));
        let base: Real = vega(vol)?;
        let base_delta: Real = delta(vol)?;
        Ok(Self {
            vega: base,
            vanna: (delta(vol + shifts.vanna)? - base_delta) / shifts.vanna,
            volga: (vega(vol + shifts.volga)? - base) / shifts.volga,
        })
    }
}

impl VannaVolgaMarket {
    /// The Black-Scholes process at `spot` with the flat volatility `vol`.
    pub(super) fn process(
        &self,
        spot: Real,
        vol: Volatility,
    ) -> Result<Arc<GeneralizedBlackScholesProcess>> {
        Ok(Arc::new(GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(spot).into_arc(),
            Arc::clone(&self.foreign_curve),
            Arc::clone(&self.domestic_curve),
            Arc::new(BlackConstantVol::new(
                self.domestic_curve.reference_date(),
                Calendar::new(NullCalendar::new()),
                vol,
                Actual365Fixed::new().into(),
            )),
        )?))
    }
}
