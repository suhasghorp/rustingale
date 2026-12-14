//! Base one-factor Gaussian interest-rate model interface (`QuantLib::Gaussian1dModel`)
//! and Gauss-Hermite / cubic-spline polynomial integral helpers matching
//! `ql/models/shortrate/onefactormodels/gaussian1dmodel.{hpp,cpp}`.

use crate::calibration::model::TermStructureConsistentModel;
use rustingale_cashflows::{FloatingRateCoupon, OvernightIndexedCoupon};
use rustingale_core::constants::{M_SQRT1_2, M_SQRT2, M_SQRTPI};
use rustingale_core::{OptionType, QL_EPSILON, Rate, Real, Result, Size, Time, ql_require};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex, SwapIndex};
use rustingale_math::Array;
use rustingale_math::error_function::erf;
use rustingale_math::interpolations::{BoundaryCondition, CubicInterpolation, DerivativeApprox};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::{Calendar, Date, Schedule};
use std::sync::Arc;

/// Computes the Gaussian expectation integral
/// $$\frac{1}{\sqrt{2\pi}} \int_{y_0}^{y_1} (a x^4 + b x^3 + c x^2 + d x + e) e^{-x^2 / 2}\,dx.$$
#[must_use]
pub fn gaussian_polynomial_integral(
    a: Real,
    b: Real,
    c: Real,
    d: Real,
    e: Real,
    y0: Real,
    y1: Real,
) -> Real {
    let aa = 4.0 * a;
    let ba = 2.0 * M_SQRT2 * b;
    let ca = 2.0 * c;
    let da = M_SQRT2 * d;
    let x0 = y0 * M_SQRT1_2;
    let x1 = y1 * M_SQRT1_2;

    let antideriv = |x: Real| -> Real {
        0.125 * (3.0 * aa + 2.0 * ca + 4.0 * e) * erf(x)
            - 1.0 / (4.0 * M_SQRTPI)
                * (-x * x).exp()
                * (2.0 * aa * x * x * x
                    + 3.0 * aa * x
                    + 2.0 * ba * (x * x + 1.0)
                    + 2.0 * ca * x
                    + 2.0 * da)
    };
    antideriv(x1) - antideriv(x0)
}

/// Computes the shifted Gaussian polynomial integral
/// $$\frac{1}{\sqrt{2\pi}} \int_{x_0}^{x_1} p(x - h) e^{-x^2 / 2}\,dx,$$
/// where $p(u) = a u^4 + b u^3 + c u^2 + d u + e$.
#[allow(
    clippy::too_many_arguments,
    reason = "matches QuantLib polynomial integration parameters"
)]
#[must_use]
pub fn gaussian_shifted_polynomial_integral(
    a: Real,
    b: Real,
    c: Real,
    d: Real,
    e: Real,
    h: Real,
    x0: Real,
    x1: Real,
) -> Real {
    gaussian_polynomial_integral(
        a,
        -4.0 * a * h + b,
        6.0 * a * h * h - 3.0 * b * h + c,
        -4.0 * a * h * h * h + 3.0 * b * h * h - 2.0 * c * h + d,
        a * h * h * h * h - b * h * h * h + c * h * h - d * h + e,
        x0,
        x1,
    )
}

/// Integrates a payoff sampled on a standardized $z$-grid using monotonic Lagrange
/// cubic spline interpolation and exact Gaussian polynomial integrals.
///
/// Mirrors the inner spline integration loop shared across `Gaussian1dModel::zerobondOption`,
/// `Gaussian1dSwaptionEngine`, `Gaussian1dCapFloorEngine`, and `MarkovFunctional`.
pub fn integrate_gaussian_cubic_payoff(
    z: &[Real],
    p: &[Real],
    extrapolate_payoff: bool,
    flat_payoff_extrapolation: bool,
    option_type: OptionType,
) -> Result<Real> {
    ql_require!(
        z.len() >= 2 && z.len() == p.len(),
        "z ({}) and p ({}) grids must have equal length >= 2",
        z.len(),
        p.len()
    );
    let payoff = CubicInterpolation::new(
        z.to_vec(),
        p.to_vec(),
        DerivativeApprox::Spline,
        true,
        BoundaryCondition::Lagrange,
        0.0,
        BoundaryCondition::Lagrange,
        0.0,
    )?;
    let ca = payoff.a_coefficients();
    let cb = payoff.b_coefficients();
    let cc = payoff.c_coefficients();
    let n = z.len();

    let mut price = 0.0;
    for i in 0..(n - 1) {
        price += gaussian_shifted_polynomial_integral(
            0.0,
            cc[i],
            cb[i],
            ca[i],
            p[i],
            z[i],
            z[i],
            z[i + 1],
        );
    }

    if extrapolate_payoff {
        if flat_payoff_extrapolation {
            price += gaussian_shifted_polynomial_integral(
                0.0,
                0.0,
                0.0,
                0.0,
                p[n - 2],
                z[n - 2],
                z[n - 1],
                100.0,
            );
            price +=
                gaussian_shifted_polynomial_integral(0.0, 0.0, 0.0, 0.0, p[0], z[0], -100.0, z[0]);
        } else {
            match option_type {
                OptionType::Call => {
                    price += gaussian_shifted_polynomial_integral(
                        0.0,
                        cc[n - 2],
                        cb[n - 2],
                        ca[n - 2],
                        p[n - 2],
                        z[n - 2],
                        z[n - 1],
                        100.0,
                    );
                }
                OptionType::Put => {
                    price += gaussian_shifted_polynomial_integral(
                        0.0, cc[0], cb[0], ca[0], p[0], z[0], -100.0, z[0],
                    );
                }
            }
        }
    }
    Ok(price)
}

/// One-factor Gaussian interest-rate model interface (`QuantLib::Gaussian1dModel`).
///
/// Implementing types provide [`state_process`](Self::state_process),
/// [`numeraire_impl`](Self::numeraire_impl), and [`zerobond_impl`](Self::zerobond_impl)
/// in terms of the standardized zero-mean unit-variance state variable $y$.
pub trait Gaussian1dModel: TermStructureConsistentModel + Send + Sync {
    /// Returns the underlying one-dimensional Markovian state process $x(t)$.
    fn state_process(&self) -> Arc<dyn StochasticProcess1D>;

    /// Evaluates the numeraire $N(t, y)$ at time $t \ge 0$ and standardized state $y$.
    fn numeraire_impl(
        &self,
        t: Time,
        y: Real,
        yts: Option<&Arc<dyn YieldTermStructure>>,
    ) -> Result<Real>;

    /// Evaluates the zero-coupon bond $P(t, T, y)$ at time $t \le T$ and standardized state $y$.
    fn zerobond_impl(
        &self,
        t_mat: Time,
        t: Time,
        y: Real,
        yts: Option<&Arc<dyn YieldTermStructure>>,
    ) -> Result<Real>;

    /// Evaluates the numeraire $N(t, y)$ at time $t$.
    fn numeraire(
        &self,
        t: Time,
        y: Real,
        yts: Option<&Arc<dyn YieldTermStructure>>,
    ) -> Result<Real> {
        self.numeraire_impl(t, y, yts)
    }

    /// Evaluates the numeraire $N(d, y)$ on `reference_date`.
    fn numeraire_date(
        &self,
        reference_date: Date,
        y: Real,
        yts: Option<&Arc<dyn YieldTermStructure>>,
    ) -> Result<Real> {
        let t = self.term_structure().time_from_reference(reference_date);
        self.numeraire(t, y, yts)
    }

    /// Evaluates the zero-coupon bond $P(t, T, y)$.
    fn zerobond(
        &self,
        t_mat: Time,
        t: Time,
        y: Real,
        yts: Option<&Arc<dyn YieldTermStructure>>,
    ) -> Result<Real> {
        self.zerobond_impl(t_mat, t, y, yts)
    }

    /// Evaluates the zero-coupon bond $P(\text{referenceDate}, \text{maturity}, y)$.
    fn zerobond_date(
        &self,
        maturity: Date,
        reference_date: Option<Date>,
        y: Real,
        yts: Option<&Arc<dyn YieldTermStructure>>,
    ) -> Result<Real> {
        let ts = self.term_structure();
        let t_mat = ts.time_from_reference(maturity);
        let t = reference_date.map_or(0.0, |d| ts.time_from_reference(d));
        self.zerobond(t_mat, t, y, yts)
    }

    /// Generates the standardized $y$-grid at `t_mat` conditional on $y(t) = y$,
    /// spanning $\pm \text{y\_std\_devs}$ across `2 * grid_points + 1` nodes.
    fn y_grid(
        &self,
        y_std_devs: Real,
        grid_points: Size,
        t_mat: Time,
        t: Time,
        y: Real,
    ) -> Result<Array> {
        ql_require!(grid_points > 0, "grid_points must be positive");
        let process = self.state_process();
        let std_dev_0_big = process.std_deviation(0.0, 0.0, t_mat);
        let e_0_big = process.expectation(0.0, 0.0, t_mat);
        ql_require!(
            std_dev_0_big.is_finite() && std_dev_0_big > 0.0,
            "invalid terminal state std_deviation ({std_dev_0_big}) at T={t_mat}"
        );

        let (e_t_big, std_dev_t_big) = if t < QL_EPSILON {
            (e_0_big, std_dev_0_big)
        } else {
            let std_dev_0_t = process.std_deviation(0.0, 0.0, t);
            let std_dev_t_t = process.std_deviation(t, 0.0, t_mat - t);
            let e_0_t = process.expectation(0.0, 0.0, t);
            let x_t = y * std_dev_0_t + e_0_t;
            (process.expectation(t, x_t, t_mat - t), std_dev_t_t)
        };

        let n = 2 * grid_points + 1;
        let h = y_std_devs / (grid_points as Real);
        let center = grid_points as Real;
        let mut result = Array::new(n);
        for k in 0..n {
            let j = (k as Real) - center;
            result[k] = (e_t_big + std_dev_t_big * j * h - e_0_big) / std_dev_0_big;
        }
        Ok(result)
    }

    /// Convenience wrapper returning the standard $y$-grid at $T = 1, t = 0, y = 0$.
    fn y_grid_standard(&self, y_std_devs: Real, grid_points: Size) -> Result<Array> {
        self.y_grid(y_std_devs, grid_points, 1.0, 0.0, 0.0)
    }

    /// Evaluates an option on a zero-coupon bond by spline integration over `y_grid`.
    #[allow(
        clippy::too_many_arguments,
        reason = "matches QuantLib Gaussian1dModel::zerobondOption helper signature"
    )]
    fn zerobond_option(
        &self,
        option_type: OptionType,
        expiry: Date,
        value_date: Date,
        maturity: Date,
        strike: Rate,
        reference_date: Option<Date>,
        y: Real,
        yts: Option<&Arc<dyn YieldTermStructure>>,
        y_std_devs: Real,
        y_grid_points: Size,
        extrapolate_payoff: bool,
        flat_payoff_extrapolation: bool,
    ) -> Result<Real> {
        let ts = self.term_structure();
        let fixing_time = ts.time_from_reference(expiry);
        let reference_time = reference_date.map_or(0.0, |d| ts.time_from_reference(d));
        let yg = self.y_grid(y_std_devs, y_grid_points, fixing_time, reference_time, y)?;
        let z = self.y_grid_standard(y_std_devs, y_grid_points)?;

        let sign = match option_type {
            OptionType::Call => 1.0,
            OptionType::Put => -1.0,
        };
        let mut p = Vec::with_capacity(yg.len());
        for &yi in yg.as_slice() {
            let exp_val_dsc = self.zerobond_date(value_date, Some(expiry), yi, yts)?;
            let discount = self.zerobond_date(maturity, Some(expiry), yi, yts)? / exp_val_dsc;
            let num = self.numeraire(fixing_time, yi, yts)?;
            p.push((sign * (discount - strike)).max(0.0) / num * exp_val_dsc);
        }

        let price = integrate_gaussian_cubic_payoff(
            z.as_slice(),
            &p,
            extrapolate_payoff,
            flat_payoff_extrapolation,
            option_type,
        )?;
        Ok(self.numeraire(reference_time, y, yts)? * price)
    }

    /// Projects a conditional IBOR forward rate given $y$ at `reference_date`.
    fn forward_rate(
        &self,
        fixing: Date,
        reference_date: Option<Date>,
        y: Real,
        ibor_idx: &IborIndex,
    ) -> Result<Rate> {
        let eval_date = self.term_structure().reference_date();
        if fixing < eval_date {
            return ibor_idx.fixing(fixing, eval_date, false);
        }
        let yts = ibor_idx.forwarding_term_structure();
        let value_date = ibor_idx.value_date(fixing)?;
        let end_date = ibor_idx.fixing_calendar().advance_period(
            value_date,
            ibor_idx.tenor(),
            ibor_idx.business_day_convention(),
            ibor_idx.end_of_month(),
        )?;
        let dcf = ibor_idx.day_counter().year_fraction(value_date, end_date);
        let df_start = self.zerobond_date(value_date, reference_date, y, yts)?;
        let df_end = self.zerobond_date(end_date, reference_date, y, yts)?;
        Ok((df_start - df_end) / (dcf * df_end))
    }

    /// Projects a conditional compounded overnight rate matching `QuantLib::Gaussian1dModel::compoundedRate`.
    fn compounded_rate(
        &self,
        coupon: &OvernightIndexedCoupon,
        reference_date: Date,
        y: Real,
        yts: Option<&Arc<dyn YieldTermStructure>>,
    ) -> Result<Rate> {
        let observation_shift = coupon.apply_observation_shift() && coupon.fixing_days() > 0;
        let rate_dates = if observation_shift {
            coupon.value_dates()
        } else {
            coupon.interest_dates()
        };
        ql_require!(
            rate_dates.len() >= 2,
            "OvernightIndexedCoupon requires at least 2 rate dates"
        );
        let rate_start = rate_dates[0];
        let rate_end = rate_dates[rate_dates.len() - 1];
        let rate_accrual_time = coupon
            .overnight_index()
            .day_counter()
            .year_fraction(rate_start, rate_end);
        let projection_curve = yts.unwrap_or_else(|| self.term_structure());
        let compounding = if rate_start < reference_date {
            projection_curve.discount(rate_start, true)?
                / projection_curve.discount(reference_date, true)?
        } else {
            self.zerobond_date(rate_start, Some(reference_date), y, yts)?
        };
        let df_end = self.zerobond_date(rate_end, Some(reference_date), y, yts)?;
        Ok((compounding / df_end - 1.0) / rate_accrual_time)
    }

    /// Computes the swap fixed-leg annuity conditional on `(reference_date, y)`.
    fn swap_annuity(
        &self,
        fixing: Date,
        reference_date: Option<Date>,
        y: Real,
        swap_idx: &SwapIndex,
    ) -> Result<Real> {
        let ytsd = swap_idx.discounting_term_structure();
        let (fixed_sched, _) = swap_idx.fixed_and_floating_schedules(fixing)?;
        let cal = fixed_sched.calendar();
        let pay_conv = swap_idx.ibor_index().business_day_convention();
        let dc = swap_idx.day_counter();
        let dates = fixed_sched.dates();
        let mut annuity = 0.0;
        for w in dates.windows(2) {
            let pay_date = cal.adjust(w[1], pay_conv);
            let df = self.zerobond_date(pay_date, reference_date, y, ytsd)?;
            annuity += df * dc.year_fraction(w[0], w[1]);
        }
        Ok(annuity)
    }

    /// Computes the forward par swap rate conditional on `(reference_date, y)`.
    fn swap_rate(
        &self,
        fixing: Date,
        reference_date: Option<Date>,
        y: Real,
        swap_idx: &SwapIndex,
        is_ois: bool,
    ) -> Result<Rate> {
        let eval_date = self.term_structure().reference_date();
        if fixing < eval_date {
            return swap_idx.fixing(fixing, eval_date, false);
        }
        let ytsf = swap_idx.forwarding_term_structure();
        let ytsd = swap_idx.discounting_term_structure();
        let (fixed_sched, orig_float_sched) = swap_idx.fixed_and_floating_schedules(fixing)?;
        let float_sched: &Schedule = if is_ois {
            &fixed_sched
        } else {
            &orig_float_sched
        };
        let pay_conv = swap_idx.ibor_index().business_day_convention();
        let annuity = self.swap_annuity(fixing, reference_date, y, swap_idx)?;
        let float_leg = if ytsf.is_none() && ytsd.is_none() {
            let first = fixed_sched.dates()[0];
            let last = fixed_sched
                .calendar()
                .adjust(fixed_sched.dates()[fixed_sched.dates().len() - 1], pay_conv);
            self.zerobond_date(first, reference_date, y, None)?
                - self.zerobond_date(last, reference_date, y, None)?
        } else {
            let f_dates = float_sched.dates();
            let f_cal: &Calendar = float_sched.calendar();
            let mut sum = 0.0;
            for w in f_dates.windows(2) {
                let d_prev = self.zerobond_date(w[0], reference_date, y, ytsf)?;
                let d_curr = self.zerobond_date(w[1], reference_date, y, ytsf)?;
                let pay_d = f_cal.adjust(w[1], pay_conv);
                let d_disc = self.zerobond_date(pay_d, reference_date, y, ytsd)?;
                sum += (d_prev / d_curr - 1.0) * d_disc;
            }
            sum
        };
        Ok(float_leg / annuity)
    }
}
