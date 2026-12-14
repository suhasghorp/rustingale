//! Arbitrage-free smile section utilities and Kahale C^1 interpolation/extrapolation
//! matching `ql/termstructures/volatility/smilesectionutils.{hpp,cpp}` and
//! `ql/termstructures/volatility/kahalesmilesection.{hpp,cpp}`.

use crate::black_formula::black_formula_implied_std_dev;
use crate::volatility::smile_section::SmileSection;
use crate::volatility::vol_term_structure::VolatilityType;
use rustingale_core::{
    OptionType, QL_EPSILON, QL_MAX_REAL, QlError, Rate, Real, Result, Size, Time, Volatility,
    close, ql_require,
};
use rustingale_math::distributions::{CumulativeNormalDistribution, InverseCumulativeNormal};
use rustingale_math::solvers1d::Brent;
use rustingale_time::{Date, DayCounter};
use std::sync::Arc;

const KAHALE_SMAX: Real = 5.0;
const KAHALE_ACC: Real = 1.0e-12;
const KAHALE_EPS: Real = QL_EPSILON;

const DEFAULT_MONEY_LOGNORMAL: [Real; 21] = [
    0.0, 0.01, 0.05, 0.10, 0.25, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0, 1.25, 1.5, 1.75, 2.0,
    5.0, 7.5, 10.0, 15.0, 20.0,
];

const DEFAULT_MONEY_NORMAL: [Real; 27] = [
    -0.20, -0.15, -0.10, -0.075, -0.05, -0.04, -0.03, -0.02, -0.015, -0.01, -0.0075, -0.0050,
    -0.0025, 0.0, 0.0025, 0.0050, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10, 0.15,
    0.20,
];

/// Utilities for analyzing arbitrage-free regions of a [`SmileSection`]
/// (`QuantLib::SmileSectionUtils`).
#[derive(Debug, Clone)]
pub struct SmileSectionUtils {
    m: Vec<Real>,
    c: Vec<Real>,
    k: Vec<Real>,
    left_index: Size,
    right_index: Size,
    f: Real,
}

impl SmileSectionUtils {
    /// Analyzes `section` on `moneyness_grid` (or a default grid if empty) around `atm`
    /// (falling back to `section.atm_level()`).
    pub fn new(
        section: &dyn SmileSection,
        moneyness_grid: &[Real],
        atm: Option<Real>,
        delete_arbitrage_points: bool,
    ) -> Result<Self> {
        Self::validate_moneyness_grid(section, moneyness_grid)?;
        let f = match atm {
            Some(v) => v,
            None => section.atm_level().ok_or_else(|| {
                QlError::MissingData(
                    "atm level must be provided by source section or given in the constructor"
                        .into(),
                )
            })?,
        };
        let (mut m, mut k, mut c) = Self::build_grid_and_prices(section, moneyness_grid, f)?;
        let (left_index, right_index) = Self::find_af_region(
            &mut m,
            &mut k,
            &mut c,
            section.volatility_type(),
            delete_arbitrage_points,
        )?;

        Ok(Self {
            m,
            c,
            k,
            left_index,
            right_index,
            f,
        })
    }

    fn validate_moneyness_grid(section: &dyn SmileSection, moneyness_grid: &[Real]) -> Result<()> {
        if !moneyness_grid.is_empty() {
            ql_require!(
                section.volatility_type() == VolatilityType::Normal || moneyness_grid[0] >= 0.0,
                "moneyness grid should only contain non negative values ({})",
                moneyness_grid[0]
            );
            for (i, w) in moneyness_grid.windows(2).enumerate() {
                ql_require!(
                    w[0] < w[1],
                    "moneyness grid should contain strictly increasing values ({}, {} at indices {}, {})",
                    w[0],
                    w[1],
                    i,
                    i + 1
                );
            }
        }
        Ok(())
    }

    fn build_grid_and_prices(
        section: &dyn SmileSection,
        moneyness_grid: &[Real],
        f: Real,
    ) -> Result<(Vec<Real>, Vec<Real>, Vec<Real>)> {
        let tmp: Vec<Real> = if moneyness_grid.is_empty() {
            if section.volatility_type() == VolatilityType::Normal {
                DEFAULT_MONEY_NORMAL.to_vec()
            } else {
                DEFAULT_MONEY_LOGNORMAL.to_vec()
            }
        } else {
            moneyness_grid.to_vec()
        };

        let shift = section.shift();
        let mut m = Vec::with_capacity(tmp.len() + 1);
        let mut k = Vec::with_capacity(tmp.len() + 1);

        if section.volatility_type() == VolatilityType::ShiftedLognormal && tmp[0] > QL_EPSILON {
            m.push(0.0);
            k.push(-shift);
        }

        let mut min_strike_added = false;
        let mut max_strike_added = false;
        for &val in &tmp {
            let strike = if section.volatility_type() == VolatilityType::Normal {
                f + val
            } else {
                val * (f + shift) - shift
            };
            if (section.volatility_type() == VolatilityType::ShiftedLognormal && val <= QL_EPSILON)
                || (strike >= section.min_strike() && strike <= section.max_strike())
            {
                if !min_strike_added || !close(strike, section.min_strike()) {
                    m.push(val);
                    k.push(strike);
                }
                if close(strike, section.max_strike()) {
                    max_strike_added = true;
                }
            } else {
                if strike < section.min_strike() && !min_strike_added {
                    m.push(if section.volatility_type() == VolatilityType::Normal {
                        section.min_strike() - f
                    } else {
                        (section.min_strike() + shift) / f
                    });
                    k.push(section.min_strike());
                    min_strike_added = true;
                }
                if strike > section.max_strike() && !max_strike_added {
                    m.push(if section.volatility_type() == VolatilityType::Normal {
                        section.max_strike() - f
                    } else {
                        (section.max_strike() + shift) / f
                    });
                    k.push(section.max_strike());
                    max_strike_added = true;
                }
            }
        }

        let mut c = Vec::with_capacity(k.len());
        let start_idx = if section.volatility_type() == VolatilityType::ShiftedLognormal {
            c.push(f + shift);
            1
        } else {
            0
        };
        for &strike in &k[start_idx..] {
            c.push(section.option_price(strike, OptionType::Call, 1.0)?);
        }
        Ok((m, k, c))
    }

    fn find_af_region(
        m: &mut Vec<Real>,
        k: &mut Vec<Real>,
        c: &mut Vec<Real>,
        vol_type: VolatilityType,
        delete_arbitrage_points: bool,
    ) -> Result<(Size, Size)> {
        let target = if vol_type == VolatilityType::Normal {
            0.0
        } else {
            1.0
        } - QL_EPSILON;
        let mut central_index = m.partition_point(|&val| val <= target);
        ql_require!(
            central_index < k.len().saturating_sub(1) && central_index > 1,
            "Atm point in moneyness grid ({central_index}) too close to boundary."
        );

        while central_index < k.len() - 1
            && !is_af(c, k, central_index, central_index, central_index + 1)
        {
            central_index += 1;
        }
        ql_require!(
            central_index < k.len(),
            "central index is at right boundary"
        );

        let mut left_index = central_index;
        let mut right_index = central_index;
        let mut done = false;

        while !done {
            let mut af_flag = true;
            done = true;

            while af_flag && right_index < k.len() - 1 {
                right_index += 1;
                af_flag = is_af(c, k, left_index, right_index, right_index)
                    && is_af(c, k, left_index, right_index - 1, right_index);
            }
            if !af_flag {
                right_index -= 1;
            }

            af_flag = true;
            while af_flag && left_index > 1 {
                left_index -= 1;
                af_flag = is_af(c, k, left_index, left_index, right_index)
                    && is_af(c, k, left_index, left_index + 1, right_index);
            }
            if !af_flag {
                left_index += 1;
            }

            if right_index < left_index {
                right_index = left_index;
            }

            if delete_arbitrage_points && left_index > 1 {
                m.remove(left_index - 1);
                k.remove(left_index - 1);
                c.remove(left_index - 1);
                left_index -= 1;
                right_index = right_index.saturating_sub(1);
                done = false;
            }
            if delete_arbitrage_points && right_index < k.len() - 1 {
                m.remove(right_index + 1);
                k.remove(right_index + 1);
                c.remove(right_index + 1);
                right_index = right_index.saturating_sub(1);
                done = false;
            }
        }

        ql_require!(
            right_index > left_index,
            "arbitrage free region must at least contain two points (only index is {left_index})"
        );
        Ok((left_index, right_index))
    }

    /// Returns `(min_strike, max_strike)` of the detected arbitrage-free core region.
    pub fn arbitrage_free_region(&self) -> (Real, Real) {
        (self.k[self.left_index], self.k[self.right_index])
    }

    /// Returns `(left_index, right_index)` into the strike grid of the core region.
    pub const fn arbitrage_free_indices(&self) -> (Size, Size) {
        (self.left_index, self.right_index)
    }

    /// Returns the moneyness grid.
    pub fn money_grid(&self) -> &[Real] {
        &self.m
    }

    /// Returns the strike grid.
    pub fn strike_grid(&self) -> &[Real] {
        &self.k
    }

    /// Returns the undiscounted call prices across `strike_grid()`.
    pub fn call_prices(&self) -> &[Real] {
        &self.c
    }

    /// Returns the ATM forward level used.
    pub const fn atm_level(&self) -> Real {
        self.f
    }
}

fn is_af(c: &[Real], k: &[Real], i0: Size, i: Size, i1: Size) -> bool {
    if i == 0 {
        return true;
    }
    let im = if i > i0 { i - 1 } else { 0 };
    let q1 = (c[i] - c[im]) / (k[i] - k[im]);
    if !(-1.0..=0.0).contains(&q1) {
        return false;
    }
    if i >= i1 {
        return true;
    }
    let q2 = (c[i + 1] - c[i]) / (k[i + 1] - k[i]);
    q1 <= q2 && q2 <= 0.0
}

#[derive(Debug, Clone)]
enum CallBranch {
    BlackShifted { f: Real, s: Real, a: Real, b: Real },
    Exponential { a: Real, b: Real },
}

impl CallBranch {
    fn eval(&self, k: Real) -> Real {
        match *self {
            Self::BlackShifted { f, s, a, b } => {
                if s < QL_EPSILON {
                    return (f - k).max(0.0) + a * k + b;
                }
                let normal = CumulativeNormalDistribution::standard();
                let d1 = (f / k).ln() / s + 0.5 * s;
                let d2 = d1 - s;
                f * normal.value(d1) - k * normal.value(d2) + a * k + b
            }
            Self::Exponential { a, b } => (-a * k + b).exp(),
        }
    }
}

/// Arbitrage-free $C^1$ smile inter- and extrapolation (`QuantLib::KahaleSmileSection`).
#[derive(Clone)]
pub struct KahaleSmileSection {
    source: Arc<dyn SmileSection>,
    k: Vec<Real>,
    c: Vec<Real>,
    f: Real,
    gap: Real,
    left_index: Size,
    right_index: Size,
    c_functions: Vec<Option<CallBranch>>,
    interpolate: bool,
    exponential_extrapolation: bool,
    forced_left_index: Option<Size>,
    forced_right_index: Option<Size>,
    utils: SmileSectionUtils,
}

impl std::fmt::Debug for KahaleSmileSection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KahaleSmileSection")
            .field("f", &self.f)
            .field("left_index", &self.left_index)
            .field("right_index", &self.right_index)
            .field("interpolate", &self.interpolate)
            .field("exponential_extrapolation", &self.exponential_extrapolation)
            .finish_non_exhaustive()
    }
}

impl KahaleSmileSection {
    /// Creates a `KahaleSmileSection` wrapping `source`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn new(
        source: Arc<dyn SmileSection>,
        atm: Option<Real>,
        interpolate: bool,
        exponential_extrapolation: bool,
        delete_arbitrage_points: bool,
        moneyness_grid: &[Real],
        gap: Real,
        forced_left_index: Option<Size>,
        forced_right_index: Option<Size>,
    ) -> Result<Self> {
        ql_require!(
            source.volatility_type() == VolatilityType::ShiftedLognormal,
            "KahaleSmileSection only supports shifted lognormal source sections"
        );

        let utils = SmileSectionUtils::new(
            source.as_ref(),
            moneyness_grid,
            atm,
            delete_arbitrage_points,
        )?;

        let shift = source.shift();
        let mut k = utils.strike_grid().to_vec();
        for strike in &mut k {
            *strike += shift;
        }
        let c = utils.call_prices().to_vec();
        let f = utils.atm_level() + shift;
        let (left_index, right_index) = utils.arbitrage_free_indices();

        let mut section = Self {
            source,
            k,
            c,
            f,
            gap,
            left_index,
            right_index,
            c_functions: Vec::new(),
            interpolate,
            exponential_extrapolation,
            forced_left_index,
            forced_right_index,
            utils,
        };
        section.compute()?;
        Ok(section)
    }

    /// Returns the left core strike (unshifted).
    pub fn left_core_strike(&self) -> Real {
        self.k[self.left_index] - self.source.shift()
    }

    /// Returns the right core strike (unshifted).
    pub fn right_core_strike(&self) -> Real {
        self.k[self.right_index] - self.source.shift()
    }

    /// Returns `(left_index, right_index)` of the core arbitrage-free region.
    pub const fn core_indices(&self) -> (Size, Size) {
        (self.left_index, self.right_index)
    }

    /// Returns a reference to the underlying [`SmileSectionUtils`].
    pub const fn utils(&self) -> &SmileSectionUtils {
        &self.utils
    }

    fn strike_index(&self, strike: Rate) -> Size {
        let upper = self.k.partition_point(|&ki| ki <= strike);
        let i = (upper as isize) - (self.left_index as isize);
        let max_i = (self.right_index - self.left_index + 1) as isize;
        i.clamp(0, max_i) as Size
    }

    fn eval_s_helper1(
        k1: Real,
        c0: Real,
        c1: Real,
        c1p: Real,
        s: Real,
    ) -> Result<(Real, Real, Real)> {
        let s = s.max(0.0);
        let inv = InverseCumulativeNormal::default();
        let d21 = inv.try_value(-c1p)?;
        let f = k1 * (s * d21 + 0.5 * s * s).exp();
        ql_require!(f.is_finite() && f < QL_MAX_REAL, "kahale forward overflow");
        let b = c0 - f;
        let cf = CallBranch::BlackShifted { f, s, a: 0.0, b };
        Ok((cf.eval(k1) - c1, f, b))
    }

    fn eval_s_helper(k0: Real, c0: Real, c0p: Real, s: Real) -> Result<(Real, Real)> {
        let s = s.max(0.0);
        let inv = InverseCumulativeNormal::default();
        let d20 = inv.try_value(-c0p)?;
        let f = k0 * (s * d20 + 0.5 * s * s).exp();
        ql_require!(f.is_finite() && f < QL_MAX_REAL, "kahale forward overflow");
        let cf = CallBranch::BlackShifted {
            f,
            s,
            a: 0.0,
            b: 0.0,
        };
        Ok((cf.eval(k0) - c0, f))
    }

    fn eval_a_helper(
        k0: Real,
        k1: Real,
        c0: Real,
        c1: Real,
        c0p: Real,
        c1p: Real,
        a: Real,
    ) -> Result<(Real, Real, Real, Real)> {
        let inv = InverseCumulativeNormal::default();
        let d20 = inv.try_value(-c0p + a)?;
        let d21 = inv.try_value(-c1p + a)?;
        let alpha = (d20 - d21) / (k0.ln() - k1.ln());
        let beta = d20 - alpha * k0.ln();
        let s = -1.0 / alpha;
        let f = (s * (beta + 0.5 * s)).exp();
        ql_require!(f.is_finite() && f < QL_MAX_REAL, "kahale forward overflow");
        let c_tmp = CallBranch::BlackShifted { f, s, a, b: 0.0 };
        let b = c0 - c_tmp.eval(k0);
        let cf = CallBranch::BlackShifted { f, s, a, b };
        Ok((cf.eval(k1) - c1, f, s, b))
    }

    fn compute(&mut self) -> Result<()> {
        self.c_functions = vec![None; self.right_index - self.left_index + 2];
        let brent = Brent::new();
        let secl = self.fit_left_wing(&brent)?;
        if self.interpolate {
            self.fit_interior(&brent, secl);
        }
        self.fit_right_wing(&brent)
    }

    fn fit_left_wing(&mut self, brent: &Brent) -> Result<Real> {
        let shift = self.source.shift();
        let mut secl = 0.0;
        while self.left_index < self.right_index {
            let k1 = self.k[self.left_index];
            let c1 = self.c[self.left_index];
            let c0 = self.c[0];
            secl = (self.c[self.left_index] - self.c[0]) / (self.k[self.left_index] - self.k[0]);
            let sec = (self.c[self.left_index + 1] - self.c[self.left_index])
                / (self.k[self.left_index + 1] - self.k[self.left_index]);

            let c1p_res: Result<Real> = if self.interpolate {
                Ok(f64::midpoint(secl, sec))
            } else {
                let d = self.source.digital_option_price(
                    k1 - shift + 0.5 * self.gap,
                    OptionType::Call,
                    1.0,
                    self.gap,
                )?;
                let val = -d;
                if secl < val && val <= 0.0 {
                    Ok(val)
                } else {
                    Err(QlError::InvalidOperation("invalid left slope".into()))
                }
            };

            let step_ok = (|| -> Result<bool> {
                let c1p = c1p_res?;
                let s = brent.solve_with_bracket(
                    |sv| {
                        Self::eval_s_helper1(k1, c0, c1, c1p, sv)
                            .map_or(Real::NAN, |(err, _, _)| err)
                    },
                    KAHALE_ACC,
                    0.20,
                    0.0,
                    KAHALE_SMAX,
                )?;
                let (_, f_val, b_val) = Self::eval_s_helper1(k1, c0, c1, c1p, s)?;
                self.c_functions[0] = Some(CallBranch::BlackShifted {
                    f: f_val,
                    s,
                    a: 0.0,
                    b: b_val,
                });
                let dig =
                    self.digital_option_price(0.5 * (k1 - shift), OptionType::Call, 1.0, self.gap)?;
                if dig >= -c1p && dig <= 1.0 {
                    if let Some(forced) = self.forced_left_index
                        && self.left_index < forced
                    {
                        return Ok(false);
                    }
                    Ok(true)
                } else {
                    Ok(false)
                }
            })()
            .unwrap_or(false);

            if step_ok {
                break;
            }
            self.left_index += 1;
        }

        ql_require!(
            self.left_index < self.right_index,
            "can not extrapolate to left, right index of af region reached ({})",
            self.right_index
        );
        Ok(secl)
    }

    fn fit_interior(&mut self, brent: &Brent, secl: Real) {
        let mut cp0 = 0.0;
        let mut i = self.left_index;
        while i < self.right_index {
            let k0 = self.k[i];
            let k1 = self.k[i + 1];
            let c0 = self.c[i];
            let c1 = self.c[i + 1];
            let sec = (c1 - c0) / (k1 - k0);
            if i == self.left_index {
                cp0 = if self.left_index > 0 {
                    f64::midpoint(secl, sec)
                } else {
                    sec
                };
            }
            let secr = if i == self.right_index - 1 {
                0.0
            } else {
                (self.c[i + 2] - self.c[i + 1]) / (self.k[i + 2] - self.k[i + 1])
            };
            let cp1 = f64::midpoint(sec, secr);

            let solve_res = brent.solve_with_bracket(
                |av| {
                    Self::eval_a_helper(k0, k1, c0, c1, cp0, cp1, av)
                        .map_or(Real::NAN, |(err, _, _, _)| err)
                },
                KAHALE_ACC,
                0.5 * (cp1 + (1.0 + cp0)),
                cp1 + KAHALE_EPS,
                1.0 + cp0 - KAHALE_EPS,
            );

            if let Ok(a) = solve_res
                && let Ok((_, f_val, s_val, b_val)) =
                    Self::eval_a_helper(k0, k1, c0, c1, cp0, cp1, a)
            {
                let slot = if self.left_index > 0 {
                    i - self.left_index + 1
                } else {
                    0
                };
                self.c_functions[slot] = Some(CallBranch::BlackShifted {
                    f: f_val,
                    s: s_val,
                    a,
                    b: b_val,
                });
                cp0 = cp1;
                i += 1;
            } else {
                self.k.remove(i + 1);
                self.c.remove(i + 1);
                if i + 1 < self.c_functions.len() {
                    self.c_functions.remove(i + 1);
                } else {
                    self.c_functions.pop();
                }
                self.right_index -= 1;
            }
        }
    }

    fn fit_right_wing(&mut self, brent: &Brent) -> Result<()> {
        let shift = self.source.shift();
        while self.right_index > self.left_index {
            let k0 = self.k[self.right_index];
            let c0 = self.c[self.right_index];

            let step_ok = (|| -> Result<bool> {
                let cp0 = if self.interpolate {
                    0.5 * (self.c[self.right_index] - self.c[self.right_index - 1])
                        / (self.k[self.right_index] - self.k[self.right_index - 1])
                } else {
                    -self.source.digital_option_price(
                        k0 - shift - 0.5 * self.gap,
                        OptionType::Call,
                        1.0,
                        self.gap,
                    )?
                };

                let branch = if self.exponential_extrapolation {
                    ql_require!(-cp0 / c0 > 0.0, "non-positive exponential decay");
                    CallBranch::Exponential {
                        a: -cp0 / c0,
                        b: c0.ln() - (cp0 / c0) * k0,
                    }
                } else {
                    let s = brent.solve_with_bracket(
                        |sv| Self::eval_s_helper(k0, c0, cp0, sv).map_or(Real::NAN, |(err, _)| err),
                        KAHALE_ACC,
                        0.20,
                        0.0,
                        KAHALE_SMAX,
                    )?;
                    let (_, f_val) = Self::eval_s_helper(k0, c0, cp0, s)?;
                    CallBranch::BlackShifted {
                        f: f_val,
                        s,
                        a: 0.0,
                        b: 0.0,
                    }
                };
                self.c_functions[self.right_index - self.left_index + 1] = Some(branch);
                if let Some(forced) = self.forced_right_index
                    && self.right_index > forced
                {
                    return Ok(false);
                }
                Ok(true)
            })()
            .unwrap_or(false);

            if step_ok {
                break;
            }
            self.right_index -= 1;
        }

        ql_require!(
            self.left_index < self.right_index,
            "can not extrapolate to right, left index of af region reached ({})",
            self.left_index
        );

        Ok(())
    }
}

impl SmileSection for KahaleSmileSection {
    fn min_strike(&self) -> Rate {
        -self.shift()
    }

    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }

    fn atm_level(&self) -> Option<Real> {
        Some(self.f - self.shift())
    }

    fn exercise_date(&self) -> Option<Date> {
        self.source.exercise_date()
    }

    fn reference_date(&self) -> Option<Date> {
        self.source.reference_date()
    }

    fn exercise_time(&self) -> Time {
        self.source.exercise_time()
    }

    fn day_counter(&self) -> &DayCounter {
        self.source.day_counter()
    }

    fn volatility_type(&self) -> VolatilityType {
        self.source.volatility_type()
    }

    fn shift(&self) -> Rate {
        self.source.shift()
    }

    fn option_price(&self, strike: Rate, option_type: OptionType, discount: Real) -> Result<Real> {
        let shifted_strike = (strike + self.shift()).max(KAHALE_EPS);
        let i = self.strike_index(shifted_strike);
        if self.interpolate || i == 0 || i == self.right_index - self.left_index + 1 {
            let cf = self.c_functions[i].as_ref().ok_or_else(|| {
                QlError::InvalidOperation("missing Kahale call function branch".into())
            })?;
            let call_val = cf.eval(shifted_strike);
            let val = match option_type {
                OptionType::Call => call_val,
                OptionType::Put => call_val + shifted_strike - self.f,
            };
            Ok(discount * val)
        } else {
            self.source.option_price(strike, option_type, discount)
        }
    }

    fn volatility_impl(&self, strike: Rate) -> Result<Volatility> {
        let shifted_strike = (strike + self.shift()).max(KAHALE_EPS);
        let i = self.strike_index(shifted_strike);
        if !(self.interpolate || i == 0 || i == self.right_index - self.left_index + 1) {
            return self.source.volatility(strike);
        }
        let cf = self.c_functions[i].as_ref().ok_or_else(|| {
            QlError::InvalidOperation("missing Kahale call function branch".into())
        })?;
        let c = cf.eval(shifted_strike);
        let option_type = if shifted_strike >= self.f {
            OptionType::Call
        } else {
            OptionType::Put
        };
        let price = if option_type == OptionType::Put {
            strike - self.f + c
        } else {
            c
        };
        let implied = black_formula_implied_std_dev(
            option_type,
            shifted_strike,
            self.f,
            price,
            1.0,
            0.0,
            None,
            1.0e-6,
            100,
        );
        match implied {
            Ok(std_dev) => Ok(std_dev / self.exercise_time().sqrt()),
            Err(_) => Ok(0.0),
        }
    }
}
