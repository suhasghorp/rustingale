//! Limited-memory BFGS for bound-constrained optimization (L-BFGS-B)
//! matching `ql/math/optimization/lbfgsb.{hpp,cpp}`.

use crate::array::{Array, dot_product, norm2};
use crate::matrix::{Matrix, inverse};
use crate::optimization::end_criteria::{EndCriteria, EndCriteriaType};
use crate::optimization::method::OptimizationMethod;
use crate::optimization::problem::Problem;
use rustingale_core::{QL_EPSILON, QL_MAX_REAL, Real, Result, Size, ql_require};
use std::collections::VecDeque;

const INF: Real = QL_MAX_REAL;

#[inline]
fn no_upper(u: Real) -> bool {
    u >= 0.5 * INF
}

#[inline]
fn no_lower(l: Real) -> bool {
    l <= -0.5 * INF
}

struct CompactRep {
    w: Matrix,
    m: Matrix,
    theta: Real,
    col: Size,
}

impl CompactRep {
    fn empty(theta: Real) -> Self {
        Self {
            w: Matrix::default(),
            m: Matrix::default(),
            theta,
            col: 0,
        }
    }
}

fn build_compact_rep(s: &VecDeque<Array>, y: &VecDeque<Array>, theta: Real) -> Result<CompactRep> {
    let col = s.len();
    if col == 0 {
        return Ok(CompactRep::empty(theta));
    }
    let n = s[0].len();
    let mut w = Matrix::zeros(n, 2 * col);
    for j in 0..col {
        for i in 0..n {
            w[(i, j)] = y[j][i];
            w[(i, col + j)] = theta * s[j][i];
        }
    }

    let mut sts = Matrix::zeros(col, col);
    let mut sty = Matrix::zeros(col, col);
    for i in 0..col {
        for j in 0..col {
            sts[(i, j)] = dot_product(&s[i], &s[j]);
            sty[(i, j)] = dot_product(&s[i], &y[j]);
        }
    }

    let mut mid = Matrix::zeros(2 * col, 2 * col);
    for i in 0..col {
        mid[(i, i)] = -sty[(i, i)];
        for j in 0..col {
            if i > j {
                mid[(col + i, j)] = sty[(i, j)];
            }
            if j > i {
                mid[(i, col + j)] = sty[(j, i)];
            }
            mid[(col + i, col + j)] = theta * sts[(i, j)];
        }
    }

    let m = inverse(&mid)?;
    Ok(CompactRep { w, m, theta, col })
}

#[expect(
    clippy::too_many_lines,
    reason = "direct port of QuantLib C++ algorithm"
)]
fn generalized_cauchy_point(
    x: &Array,
    g: &Array,
    lo: &Array,
    hi: &Array,
    rep: &CompactRep,
) -> (Array, Array, Vec<bool>) {
    let n = x.len();
    let m2 = 2 * rep.col;

    let mut xcp = x.clone();
    let mut is_free = vec![true; n];

    let mut t = Array::new(n);
    let mut d = Array::new(n);
    let mut brk = Vec::new();

    for i in 0..n {
        let ti = if g[i] < 0.0 {
            if no_upper(hi[i]) {
                INF
            } else {
                (x[i] - hi[i]) / g[i]
            }
        } else if g[i] > 0.0 {
            if no_lower(lo[i]) {
                INF
            } else {
                (x[i] - lo[i]) / g[i]
            }
        } else {
            INF
        };

        t[i] = ti;
        if ti <= 0.0 {
            d[i] = 0.0;
            is_free[i] = false;
        } else {
            d[i] = -g[i];
            brk.push(i);
        }
    }

    let mut c = Array::new(m2);
    if brk.is_empty() {
        return (xcp, c, is_free);
    }

    brk.sort_by(|&a, &b| t[a].total_cmp(&t[b]));

    let mut p = if rep.col > 0 {
        &d * &rep.w
    } else {
        Array::default()
    };

    let mut fp = -dot_product(&d, &d);
    let mut fpp = -rep.theta * fp;

    if rep.col > 0 {
        fpp -= dot_product(&p, &(&rep.m * &p));
    }
    let fpp_floor = QL_EPSILON * if fpp > 0.0 { fpp } else { 1.0 };

    let mut dt_min = if fpp > 0.0 { -fp / fpp } else { 0.0 };

    let mut t_old = 0.0;
    let mut ptr = 0;
    let mut b = brk[ptr];
    let mut tb = t[b];
    let mut dt = tb;
    let mut exhausted = false;

    while dt_min >= dt && tb < INF {
        let xcpb = if d[b] > 0.0 {
            hi[b]
        } else if d[b] < 0.0 {
            lo[b]
        } else {
            x[b]
        };
        xcp[b] = xcpb;
        is_free[b] = false;
        let zb = xcpb - x[b];
        let gb = g[b];

        if rep.col > 0 {
            c += &(&p * dt);

            let wb = rep.w.row(b);
            let mc = &rep.m * &c;
            let mp = &rep.m * &p;
            let mwb = &rep.m * &wb;

            fp += dt * fpp + gb * gb + rep.theta * gb * zb - gb * dot_product(&wb, &mc);
            fpp += -rep.theta * gb * gb
                - 2.0 * gb * dot_product(&wb, &mp)
                - gb * gb * dot_product(&wb, &mwb);
            p += &(&wb * gb);
        } else {
            fp += dt * fpp + gb * gb + rep.theta * gb * zb;
            fpp += -rep.theta * gb * gb;
        }

        if fpp < fpp_floor {
            fpp = fpp_floor;
        }

        d[b] = 0.0;
        dt_min = if fpp > 0.0 { -fp / fpp } else { 0.0 };
        t_old = tb;

        ptr += 1;
        if ptr >= brk.len() {
            exhausted = true;
            break;
        }

        b = brk[ptr];
        tb = t[b];
        dt = tb - t_old;
    }

    if exhausted {
        dt_min = 0.0;
    }

    dt_min = dt_min.max(0.0);
    t_old += dt_min;

    for i in 0..n {
        if is_free[i] {
            xcp[i] = x[i] + t_old * d[i];
        }
    }

    if rep.col > 0 {
        c += &(&p * dt_min);
    }

    (xcp, c, is_free)
}

#[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
fn subspace_minimization(
    x: &Array,
    g: &Array,
    xcp: &Array,
    c: &Array,
    lo: &Array,
    hi: &Array,
    rep: &CompactRep,
    is_free: &[bool],
) -> Result<Array> {
    let n = x.len();
    let free_idx: Vec<Size> = (0..n).filter(|&i| is_free[i]).collect();
    let nf = free_idx.len();

    let mut xbar = xcp.clone();
    if nf == 0 {
        return Ok(xbar);
    }

    let theta = rep.theta;
    let m2 = 2 * rep.col;

    let wmc = if rep.col > 0 {
        &rep.w * &(&rep.m * c)
    } else {
        Array::new(n)
    };

    let mut r = Array::new(nf);
    for (k, &i) in free_idx.iter().enumerate() {
        r[k] = g[i] + theta * (xcp[i] - x[i]) - wmc[i];
    }

    let mut dhat = Array::new(nf);
    if rep.col == 0 {
        for k in 0..nf {
            dhat[k] = -r[k] / theta;
        }
    } else {
        let mut wtr = Array::new(m2);
        for (k, &i) in free_idx.iter().enumerate() {
            for j in 0..m2 {
                wtr[j] += rep.w[(i, j)] * r[k];
            }
        }

        let mut v = &rep.m * &wtr;

        let mut wft_wf = Matrix::zeros(m2, m2);
        for &i in &free_idx {
            for a in 0..m2 {
                for bb in 0..m2 {
                    wft_wf[(a, bb)] += rep.w[(i, a)] * rep.w[(i, bb)];
                }
            }
        }

        let mut n_mat = &rep.m * &wft_wf;
        n_mat *= -1.0 / theta;
        for a in 0..m2 {
            n_mat[(a, a)] += 1.0;
        }
        v = &inverse(&n_mat)? * &v;

        for (k, &i) in free_idx.iter().enumerate() {
            let mut wfv = 0.0;
            for j in 0..m2 {
                wfv += rep.w[(i, j)] * v[j];
            }
            dhat[k] = -r[k] / theta - wfv / (theta * theta);
        }
    }

    let mut alpha_star: Real = 1.0;
    for (k, &i) in free_idx.iter().enumerate() {
        if dhat[k] > 0.0 && !no_upper(hi[i]) {
            alpha_star = alpha_star.min((hi[i] - xcp[i]) / dhat[k]);
        } else if dhat[k] < 0.0 && !no_lower(lo[i]) {
            alpha_star = alpha_star.min((lo[i] - xcp[i]) / dhat[k]);
        }
    }
    alpha_star = alpha_star.max(0.0);

    for (k, &i) in free_idx.iter().enumerate() {
        xbar[i] = xcp[i] + alpha_star * dhat[k];
    }

    Ok(xbar)
}

fn max_feasible_step(x: &Array, d: &Array, lo: &Array, hi: &Array) -> Real {
    let mut stp = INF;
    for i in 0..x.len() {
        if d[i] > 0.0 && !no_upper(hi[i]) {
            stp = stp.min((hi[i] - x[i]) / d[i]);
        } else if d[i] < 0.0 && !no_lower(lo[i]) {
            stp = stp.min((lo[i] - x[i]) / d[i]);
        }
    }
    stp
}

fn line_search_wolfe(
    problem: &mut Problem<'_>,
    x: &Array,
    d: &Array,
    f0: Real,
    g0: &Array,
    stp_max: Real,
) -> Result<Option<(Real, Array, Real, Array)>> {
    let c1 = 1e-4;
    let c2 = 0.9;
    let max_iter: Size = 30;

    let dphi0 = dot_product(g0, d);
    if dphi0 >= 0.0 {
        return Ok(None);
    }

    let mut have_best = false;
    let mut best_alpha = 0.0;
    let mut best_f = f0;
    let mut best_x = Array::default();
    let mut best_g = Array::default();

    let n = x.len();
    let mut xt = Array::new(n);
    let mut gt = Array::new(n);
    let mut ft: Real = 0.0;

    let mut eval =
        |a: Real, xt_out: &mut Array, ft_out: &mut Real, gt_out: &mut Array| -> Result<Real> {
            *xt_out = x + &(d * a);
            *ft_out = problem.value_and_gradient(gt_out, xt_out)?;
            if *ft_out < best_f {
                have_best = true;
                best_f = *ft_out;
                best_alpha = a;
                best_x = xt_out.clone();
                best_g = gt_out.clone();
            }
            Ok(dot_product(gt_out, d))
        };

    let mut a_lo = 0.0;
    let mut a_hi = 0.0;
    let mut f_lo = f0;
    let mut bracketed = false;

    let mut a_prev = 0.0;
    let mut f_prev = f0;
    let mut a = 1.0_f64.min(stp_max);

    for i in 0..max_iter {
        let dphi = eval(a, &mut xt, &mut ft, &mut gt)?;

        if ft > f0 + c1 * a * dphi0 || (i > 0 && ft >= f_prev) {
            a_lo = a_prev;
            f_lo = f_prev;
            a_hi = a;
            bracketed = true;
            break;
        }

        if dphi.abs() <= -c2 * dphi0 {
            return Ok(Some((a, xt, ft, gt)));
        }

        if dphi >= 0.0 {
            a_lo = a;
            f_lo = ft;
            a_hi = a_prev;
            bracketed = true;
            break;
        }

        a_prev = a;
        f_prev = ft;

        if a >= stp_max {
            break;
        }
        a = (2.0 * a).min(stp_max);
    }

    if bracketed {
        for _ in 0..max_iter {
            a = f64::midpoint(a_lo, a_hi);
            let dphi = eval(a, &mut xt, &mut ft, &mut gt)?;

            if ft > f0 + c1 * a * dphi0 || ft >= f_lo {
                a_hi = a;
            } else {
                if dphi.abs() <= -c2 * dphi0 {
                    return Ok(Some((a, xt, ft, gt)));
                }
                if dphi * (a_hi - a_lo) >= 0.0 {
                    a_hi = a_lo;
                }
                a_lo = a;
                f_lo = ft;
            }

            if (a_hi - a_lo).abs() < QL_EPSILON * a.abs().max(1.0) {
                break;
            }
        }
    }

    if have_best {
        Ok(Some((best_alpha, best_x, best_f, best_g)))
    } else {
        Ok(None)
    }
}

/// Limited-memory BFGS for bound-constrained optimization (`QuantLib::LBFGSB`).
#[derive(Debug, Clone)]
pub struct Lbfgsb {
    m: Size,
    pg_tol: Real,
    factr: Real,
    lower_bound: Array,
    upper_bound: Array,
}

/// Alias matching QuantLib's `LBFGSB` class name.
pub type LBFGSB = Lbfgsb;

impl Default for Lbfgsb {
    fn default() -> Self {
        Self::new(10, 1e-8, 1e7 * QL_EPSILON).expect("default L-BFGS-B parameters are valid")
    }
}

impl Lbfgsb {
    /// Creates an `Lbfgsb` optimizer using bounds from the problem's [`Constraint`](super::Constraint).
    pub fn new(memory: Size, pg_tol: Real, f_tol: Real) -> Result<Self> {
        ql_require!(memory > 0, "memory must be positive");
        Ok(Self {
            m: memory,
            pg_tol,
            factr: f_tol / QL_EPSILON,
            lower_bound: Array::default(),
            upper_bound: Array::default(),
        })
    }

    /// Creates an `Lbfgsb` optimizer with explicit box bounds overriding the problem's constraint.
    pub fn with_bounds(
        lower_bound: Array,
        upper_bound: Array,
        memory: Size,
        pg_tol: Real,
        f_tol: Real,
    ) -> Result<Self> {
        ql_require!(memory > 0, "memory must be positive");
        ql_require!(
            lower_bound.len() == upper_bound.len(),
            "lower and upper bound sizes are inconsistent"
        );
        Ok(Self {
            m: memory,
            pg_tol,
            factr: f_tol / QL_EPSILON,
            lower_bound,
            upper_bound,
        })
    }
}

impl OptimizationMethod for Lbfgsb {
    #[expect(
        clippy::too_many_lines,
        reason = "direct port of QuantLib C++ algorithm"
    )]
    fn minimize(
        &mut self,
        problem: &mut Problem<'_>,
        end_criteria: &EndCriteria,
    ) -> Result<EndCriteriaType> {
        let mut ec_type = EndCriteriaType::None;
        problem.reset();

        let mut x = problem.current_value().clone();
        let n = x.len();

        let lo = if self.lower_bound.is_empty() {
            problem.constraint().lower_bound(&x)
        } else {
            self.lower_bound.clone()
        };
        let hi = if self.upper_bound.is_empty() {
            problem.constraint().upper_bound(&x)
        } else {
            self.upper_bound.clone()
        };

        ql_require!(
            lo.len() == n && hi.len() == n,
            "bounds size does not match the number of variables"
        );

        for i in 0..n {
            x[i] = x[i].max(lo[i]).min(hi[i]);
        }

        let mut g = Array::new(n);
        let mut f = problem.value_and_gradient(&mut g, &x)?;
        problem.set_current_value(x.clone());
        problem.set_function_value(f);

        let mut s_hist: VecDeque<Array> = VecDeque::new();
        let mut y_hist: VecDeque<Array> = VecDeque::new();
        let mut theta = 1.0;
        let mut iter: Size = 0;
        let mut pg_inf: Real;

        loop {
            pg_inf = 0.0;
            for i in 0..n {
                let proj = (x[i] - g[i]).max(lo[i]).min(hi[i]) - x[i];
                pg_inf = pg_inf.max(proj.abs());
            }

            problem.set_gradient_norm_value(pg_inf * pg_inf);

            if pg_inf < self.pg_tol {
                ec_type = EndCriteriaType::ZeroGradientNorm;
                break;
            }

            if end_criteria.check_zero_gradient_norm(pg_inf, &mut ec_type) {
                break;
            }

            if end_criteria.check_max_iterations(iter, &mut ec_type) {
                break;
            }

            let rep = loop {
                if let Ok(r) = build_compact_rep(&s_hist, &y_hist, theta) {
                    break r;
                }
                if s_hist.is_empty() {
                    break CompactRep::empty(theta);
                }
                s_hist.pop_front();
                y_hist.pop_front();
            };

            let (xcp, c, is_free) = generalized_cauchy_point(&x, &g, &lo, &hi, &rep);

            let xbar = subspace_minimization(&x, &g, &xcp, &c, &lo, &hi, &rep, &is_free)
                .unwrap_or_else(|_| xcp.clone());

            let mut d = &xbar - &x;
            let mut dphi0 = dot_product(&g, &d);

            if norm2(&d) < QL_EPSILON || dphi0 >= 0.0 {
                d = &xcp - &x;
                dphi0 = dot_product(&g, &d);
            }

            if norm2(&d) < QL_EPSILON {
                ec_type = EndCriteriaType::StationaryPoint;
                break;
            }

            if dphi0 >= 0.0 {
                for i in 0..n {
                    d[i] = (x[i] - g[i]).max(lo[i]).min(hi[i]) - x[i];
                }
                dphi0 = dot_product(&g, &d);
                if dphi0 >= 0.0 || norm2(&d) < QL_EPSILON {
                    ec_type = EndCriteriaType::StationaryPoint;
                    break;
                }
            }

            let stp_max = max_feasible_step(&x, &d, &lo, &hi);
            if stp_max < QL_EPSILON {
                ec_type = EndCriteriaType::StationaryPoint;
                break;
            }

            let Some((_alpha, xt, ft, gt)) = line_search_wolfe(problem, &x, &d, f, &g, stp_max)?
            else {
                ec_type = EndCriteriaType::StationaryFunctionValue;
                break;
            };

            let s = &xt - &x;
            let y = &gt - &g;
            let sy = dot_product(&s, &y);
            let yy = dot_product(&y, &y);

            if yy > 0.0 && sy > QL_EPSILON * yy {
                s_hist.push_back(s);
                y_hist.push_back(y);
                if s_hist.len() > self.m {
                    s_hist.pop_front();
                    y_hist.pop_front();
                }
                theta = yy / sy;
            }

            let f_old = f;
            x = xt;
            f = ft;
            g = gt;
            iter += 1;

            problem.set_current_value(x.clone());
            problem.set_function_value(f);

            let denom = f_old.abs().max(f.abs()).max(1.0);
            if (f_old - f) <= self.factr * QL_EPSILON * denom {
                ec_type = EndCriteriaType::StationaryFunctionValue;
                break;
            }
        }

        problem.set_current_value(x);
        problem.set_function_value(f);
        problem.set_gradient_norm_value(pg_inf * pg_inf);
        Ok(ec_type)
    }
}
