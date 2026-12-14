//! Deng, Li and Zhou's approximation for multi-asset spread options
//! (`ql/pricingengines/basket/denglizhoubasketengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{OptionType, Real, Result, Size, StrikedTypePayoff, ql_require};
use rustingale_instruments::{BasketOption, OptionResults, PricingEngine};
use rustingale_math::distributions::{CumulativeNormalDistribution, NormalDistribution};
use rustingale_math::matrix_utilities::{
    SalvagingAlgorithm, cholesky_decomposition, cholesky_solve_for, pseudo_sqrt,
};
use rustingale_math::{Array, Matrix, dot_product};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::ExerciseType;

use super::choi::average_weights;
use super::extractor;
use super::single_factor::plain_vanilla;
use crate::vanilla::expired_results;

/// Prices European options on a weighted basket with positive and negative
/// weights by Deng, Li and Zhou's approximation ("Multi-asset spread option
/// pricing and hedging", 2008; `QuantLib::DengLiZhouBasketEngine`), with
/// the typo in their formula (37) for `J^2` corrected.
///
/// The formula takes one long asset. Several long assets are first mapped
/// onto one lognormal asset (Lo 2013); a negative strike becomes a short
/// riskless asset. Spread payoffs are taken as averages with weights 1 and
/// -1.
#[derive(Clone, Debug)]
pub struct DengLiZhouBasketEngine {
    processes: Vec<Arc<GeneralizedBlackScholesProcess>>,
    rho: Matrix,
}

impl DengLiZhouBasketEngine {
    /// The engine on `processes` correlated by `rho`.
    ///
    /// # Errors
    /// Returns an error if no process is given or `rho` does not match.
    pub fn new(processes: Vec<Arc<GeneralizedBlackScholesProcess>>, rho: Matrix) -> Result<Self> {
        let n = processes.len();
        ql_require!(n > 0, "No Black-Scholes process is given.");
        ql_require!(
            n == rho.rows() && rho.rows() == rho.columns(),
            "process and correlation matrix must have the same size."
        );
        Ok(Self { processes, rho })
    }
}

/// An asset of the basket: weight, index, spot, dividend discount and
/// variance.
type Asset = (Real, Size, Real, Real, Real);

impl PricingEngine<BasketOption> for DengLiZhouBasketEngine {
    type Results = OptionResults;

    #[expect(
        clippy::too_many_lines,
        clippy::many_single_char_names,
        reason = "C++'s calculate, step by step"
    )]
    fn calculate(&self, option: &BasketOption) -> Result<OptionResults> {
        let n = self.processes.len();
        let exercise = option.exercise();
        ql_require!(
            exercise.exercise_type() == ExerciseType::European,
            "not an European exercise"
        );
        let maturity = exercise.last_date()?;
        let weights = average_weights(option)?;
        ql_require!(
            n == weights.len() && n > 1,
            "wrong number of weights arguments in payoff"
        );
        let today = self.processes[0].risk_free_rate().reference_date();
        if maturity < today {
            return Ok(expired_results());
        }
        if maturity == today {
            return extractor::expiry_day_results(&self.processes, option);
        }

        let s = extractor::spots(&self.processes);
        let dq = extractor::dividend_discounts(&self.processes, maturity)?;
        let v = extractor::black_variances(&self.processes, maturity)?;
        let dr0 = extractor::interest_rate_discount(&self.processes, maturity)?;

        let mut p: Vec<Asset> = (0..n).map(|i| (weights[i], i, s[i], dq[i], v[i])).collect();
        let payoff = plain_vanilla(option.payoff().base_payoff())?;

        // a negative strike is a short riskless asset
        let rho = if payoff.strike() < 0.0 {
            p.push((1.0, n, -payoff.strike(), dr0, 0.0));
            let mut rho = Matrix::zeros(n + 1, n + 1);
            for i in 0..n {
                for j in 0..n {
                    rho[(i, j)] = self.rho[(i, j)];
                }
            }
            rho[(n, n)] = 1.0;
            rho
        } else {
            self.rho.clone()
        };
        let strike = payoff.strike().max(0.0);

        // positive weights first
        p.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let m = p.iter().take_while(|a| a.0 > 0.0).count();
        ql_require!(m > 0, "at least one positive asset weight must be given");
        ql_require!(
            m < p.len(),
            "at least one negative asset weight must be given"
        );
        let big_n = p.len() - m;

        let mut n_rho = Matrix::zeros(big_n + 1, big_n + 1);
        let mut s_ = Array::new(big_n + 1);
        let mut dq_ = Array::new(big_n + 1);
        let mut v_ = Array::new(big_n + 1);

        if m > 1 {
            // the long assets as one lognormal asset (Lo 2013)
            let vol: Vec<Real> = p[..m].iter().map(|a| a.4.sqrt()).collect();
            let f: Vec<Real> = p[..m].iter().map(|a| a.0 * a.2 * a.3 / dr0).collect();
            let s0 = p[..m].iter().fold(0.0, |acc, a| acc + a.0 * a.2);
            let f0: Real = f.iter().sum();
            let dq_s0 = f0 / s0 * dr0;

            let mut v_s = 0.0;
            for i in 0..m {
                for j in 0..m {
                    v_s += vol[i] * vol[j] * f[i] * f[j] * rho[(p[i].1, p[j].1)];
                }
            }
            v_s /= f0 * f0;
            s_[0] = s0;
            dq_[0] = dq_s0;
            v_[0] = v_s;
            n_rho[(0, 0)] = 1.0;

            for i in 0..big_n {
                let mut rho_hat = 0.0;
                for j in 0..m {
                    rho_hat += rho[(p[m + i].1, p[j].1)] * vol[j] * f[j];
                }
                let r = (rho_hat / (v_s.sqrt() * f0)).clamp(-1.0, 1.0);
                n_rho[(i + 1, 0)] = r;
                n_rho[(0, i + 1)] = r;
            }
        } else {
            s_[0] = (p[0].0 * p[0].2).abs();
            dq_[0] = p[0].3;
            v_[0] = p[0].4;
            for i in 0..=big_n {
                let r = rho[(p[i].1, p[0].1)];
                n_rho[(0, i)] = r;
                n_rho[(i, 0)] = r;
            }
        }

        for i in 0..big_n {
            s_[i + 1] = (p[m + i].0 * p[m + i].2).abs();
            dq_[i + 1] = p[m + i].3;
            v_[i + 1] = p[m + i].4;
            let idx = p[m + i].1;
            for j in 0..big_n {
                n_rho[(i + 1, j + 1)] = rho[(idx, p[m + j].1)];
            }
        }

        let log_s = Array::from_vec(s_.iter().map(|x| x.ln()).collect());
        let call_value = vanilla_call(&log_s, dr0, &dq_, &v_, &n_rho, strike)?;
        let value = match payoff.option_type() {
            OptionType::Call => call_value.max(0.0),
            OptionType::Put => {
                let short: Real = (1..=big_n).map(|i| s_[i] * dq_[i]).sum();
                let fwd = s_[0] * dq_[0] - dr0 * strike - short;
                (call_value - fwd).max(0.0)
            }
        };
        Ok(OptionResults::from_value(value))
    }
}

/// C++ `DengLiZhouBasketEngine::I`.
fn i_term(u: Real, tr_f2: Real, d: &Matrix, df: &Matrix, i: Size) -> Real {
    let cols = d.columns();
    let row_dot = |a: &Matrix, b: &Matrix| (0..cols).map(|j| a[(i, j)] * b[(i, j)]).sum::<Real>();
    let psi = 1.0 / (1.0 + row_dot(d, d));
    let sqrt_psi = psi.sqrt();

    let n_u_sqrt_psi = NormalDistribution::standard().value(u * sqrt_psi);
    let j0 = CumulativeNormalDistribution::standard().value(u * sqrt_psi);

    let v_f_v = row_dot(df, d);
    let j1 = psi * sqrt_psi * (psi * u * u - 1.0) * v_f_v * n_u_sqrt_psi;

    let v_ff_v = row_dot(df, df);
    let psi_u2 = (psi * u) * (psi * u);
    let j2 = u
        * psi
        * sqrt_psi
        * n_u_sqrt_psi
        * (2.0 * tr_f2
            + v_f_v
                * v_f_v
                * (psi_u2 * psi_u2 - 10.0 * psi * psi * psi * u * u + 15.0 * psi * psi)
            + v_ff_v * (4.0 * psi * psi * u * u - 12.0 * psi));

    j0 + j1 - 0.5 * j2
}

/// The call on the first asset less the others and `k` (C++
/// `DengLiZhouBasketEngine::calculate_vanilla_call`).
#[expect(clippy::many_single_char_names, reason = "the paper's notation")]
fn vanilla_call(x: &Array, dr: Real, dq: &Array, v: &Array, rho: &Matrix, k: Real) -> Result<Real> {
    let len = x.len();
    let mu: Vec<Real> = (0..len)
        .map(|i| x[i] + (dq[i] / dr).ln() - 0.5 * v[i])
        .collect();
    let nu: Vec<Real> = v.iter().map(|v| v.sqrt()).collect();
    let r = mu[1..].iter().fold(0.0, |acc, &m| acc + m.exp());
    let n = len - 1;

    let mut sig11 = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            sig11[(i, j)] = rho[(i + 1, j + 1)];
        }
    }
    let sig10 = Array::from_vec((1..len).map(|j| rho[(0, j)]).collect());

    let sq_sig11 = pseudo_sqrt(&sig11, SalvagingAlgorithm::Principal)?;
    let sig11_inv10 = cholesky_solve_for(&cholesky_decomposition(&sig11, false)?, &sig10)?;

    let sig_xy = 1.0 - dot_product(&sig10, &sig11_inv10);
    ql_require!(sig_xy > 0.0, "approximation loses validity");
    let sq_sig_xy = sig_xy.sqrt();

    let a = -0.5 / sq_sig_xy;
    let mut e = Matrix::zeros(n, n);
    for i in 1..=n {
        for j in i..=n {
            let diagonal = if i == j {
                nu[j] * nu[j] * mu[j].exp() / (nu[0] * (r + k))
            } else {
                0.0
            };
            let x = a
                * (diagonal
                    - nu[i] * nu[j] * (mu[i] + mu[j]).exp() / (nu[0] * ((r + k) * (r + k))));
            e[(i - 1, j - 1)] = x;
            e[(j - 1, i - 1)] = x;
        }
    }

    let f = &(&sq_sig11 * &e) * &sq_sig11;

    let (mut tr_f, mut tr_f2) = (0.0, 0.0);
    for i in 0..n {
        tr_f += f[(i, i)];
        tr_f2 += f[(i, i)] * f[(i, i)]
            + 2.0 * (i + 1..n).fold(0.0, |acc, j| acc + f[(i, j)] * f[(i, j)]);
    }

    let c = -((r + k).ln() - mu[0]) / (nu[0] * sq_sig_xy);

    let d = Array::from_vec(
        (0..n)
            .map(|i| (sig11_inv10[i] - mu[i + 1].exp() * nu[i + 1] / (nu[0] * (r + k))) / sq_sig_xy)
            .collect(),
    );

    let e_sig10 = &e * &sig10;
    let e_sig11 = &e * &sig11;
    let sig11_d = &sig11 * &d;

    let mut big_c = vec![0.0; n + 2];
    big_c[0] = c
        + tr_f
        + nu[0] * sq_sig_xy
        + nu[0] * dot_product(&sig10, &d)
        + nu[0] * nu[0] * dot_product(&sig10, &e_sig10);
    big_c[n + 1] = c + tr_f;
    for kk in 1..=n {
        let inner: Real = (0..n)
            .map(|j| sig11[(kk - 1, j)] * e_sig11[(j, kk - 1)])
            .sum();
        big_c[kk] = c + tr_f + nu[kk] * sig11_d[kk - 1] + nu[kk] * nu[kk] * inner;
    }

    let mut dm = Matrix::zeros(n + 2, n);
    let mut set_row = |row: Size, values: &Array| {
        for j in 0..n {
            dm[(row, j)] = values[j];
        }
    };
    set_row(0, &(&sq_sig11 * &(&d + &(&e_sig10 * (2.0 * nu[0])))));
    set_row(n + 1, &(&sq_sig11 * &d));
    for (kk, nu_k) in nu.iter().enumerate().take(n + 1).skip(1) {
        let column = e_sig11.column(kk - 1);
        set_row(kk, &(&sq_sig11 * &(&d + &(&column * (2.0 * nu_k)))));
    }

    let df = &dm * &f;

    let mut npv = dr * (mu[0] + 0.5 * nu[0] * nu[0]).exp() * i_term(big_c[0], tr_f2, &dm, &df, 0)
        - k * dr * i_term(big_c[n + 1], tr_f2, &dm, &df, n + 1);
    for kk in 1..=n {
        npv -= dr * (mu[kk] + 0.5 * nu[kk] * nu[kk]).exp() * i_term(big_c[kk], tr_f2, &dm, &df, kk);
    }
    Ok(npv)
}
