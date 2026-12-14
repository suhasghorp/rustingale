//! Jacobians between swap rates and forward rates
//! (`ql/models/marketmodels/swapforwardmappings.{hpp,cpp}`).

use rustingale_core::{Real, Result, Size, Spread, Volatility, ql_require};
use rustingale_math::Matrix;

use super::curve_state::{CurveState, LmmCurveState};
use super::market_model::MarketModel;

/// Annuity `Σ_{i=start}^{end-1} τ_i P(t_{i+1}) / P(t_numeraire)`
/// (`SwapForwardMappings::annuity`).
pub fn annuity(cs: &dyn CurveState, start_index: Size, end_index: Size, numeraire: Size) -> Real {
    let taus = cs.rate_taus();
    (start_index..end_index)
        .map(|i| taus[i] * cs.discount_ratio(i + 1, numeraire))
        .sum()
}

/// `∂ S_{start,end} / ∂ f_forward` (`SwapForwardMappings::swapDerivative`).
pub fn swap_derivative(
    cs: &dyn CurveState,
    start_index: Size,
    end_index: Size,
    forward_index: Size,
) -> Real {
    if forward_index < start_index || forward_index >= end_index {
        return 0.0;
    }
    let tau = cs.rate_taus()[forward_index];
    let numerator = cs.discount_ratio(start_index, end_index) - 1.0;
    let swap_annuity = annuity(cs, start_index, end_index, end_index);
    let ratio = tau / (1.0 + tau * cs.forward_rate(forward_index));
    let part1 = ratio * (numerator + 1.0) / swap_annuity;
    let part2 = if forward_index >= 1 {
        numerator / (swap_annuity * swap_annuity)
            * ratio
            * annuity(cs, start_index, forward_index, end_index)
    } else {
        0.0
    };
    part1 - part2
}

/// `∂ SR_i / ∂ f_j` for coterminal swap rates
/// (`SwapForwardMappings::coterminalSwapForwardJacobian`).
pub fn coterminal_swap_forward_jacobian(cs: &dyn CurveState) -> Matrix {
    let n = cs.number_of_rates();
    let f = cs.forward_rates();
    let tau = cs.rate_taus();
    let a: Vec<Real> = (0..n).map(|k| cs.discount_ratio(k, n) - 1.0).collect();
    let b: Vec<Real> = (0..n).map(|k| cs.coterminal_swap_annuity(n, k)).collect();
    let mut jacobian = Matrix::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            jacobian[(i, j)] = tau[j] / cs.coterminal_swap_annuity(j + 1, i)
                + tau[j] / (1.0 + f[j] * tau[j]) * (-a[j] * b[i] + a[i] * b[j]) / (b[i] * b[i]);
        }
    }
    jacobian
}

/// Coterminal Jacobian scaled to displaced-lognormal "zed" form
/// (`SwapForwardMappings::coterminalSwapZedMatrix`).
pub fn coterminal_swap_zed_matrix(cs: &dyn CurveState, displacement: Spread) -> Matrix {
    let sr = cs.coterminal_swap_rates();
    scale_to_zed(
        cs,
        coterminal_swap_forward_jacobian(cs),
        |i| sr[i],
        displacement,
    )
}

/// `∂ S_{0,i+1} / ∂ f_j` for co-initial swap rates
/// (`SwapForwardMappings::coinitialSwapForwardJacobian`).
pub fn coinitial_swap_forward_jacobian(cs: &dyn CurveState) -> Matrix {
    let n = cs.number_of_rates();
    Matrix::from_fn(n, n, |i, j| swap_derivative(cs, 0, i + 1, j))
}

/// Co-initial Jacobian in "zed" form (`SwapForwardMappings::coinitialSwapZedMatrix`).
pub fn coinitial_swap_zed_matrix(cs: &dyn CurveState, displacement: Spread) -> Matrix {
    scale_to_zed(
        cs,
        coinitial_swap_forward_jacobian(cs),
        |i| cs.cm_swap_rate(0, i + 1),
        displacement,
    )
}

/// `∂ S_{i,i+span} / ∂ f_j` for constant-maturity swap rates
/// (`SwapForwardMappings::cmSwapForwardJacobian`).
pub fn cm_swap_forward_jacobian(cs: &dyn CurveState, spanning_forwards: Size) -> Matrix {
    let n = cs.number_of_rates();
    Matrix::from_fn(n, n, |i, j| {
        swap_derivative(cs, i, n.min(i + spanning_forwards), j)
    })
}

/// Constant-maturity Jacobian in "zed" form (`SwapForwardMappings::cmSwapZedMatrix`).
pub fn cm_swap_zed_matrix(
    cs: &dyn CurveState,
    spanning_forwards: Size,
    displacement: Spread,
) -> Matrix {
    scale_to_zed(
        cs,
        cm_swap_forward_jacobian(cs, spanning_forwards),
        |i| cs.cm_swap_rate(i, spanning_forwards),
        displacement,
    )
}

/// Hull-White-style approximation of the implied volatility of the swaption into the
/// swap over `[t_start, t_end]` under `model` (`SwapForwardMappings::swaptionImpliedVolatility`).
///
/// # Errors
/// Returns an error if `start_index >= end_index` or the model's rates cannot set a
/// curve state.
pub fn swaption_implied_volatility(
    model: &dyn MarketModel,
    start_index: Size,
    end_index: Size,
) -> Result<Volatility> {
    ql_require!(
        start_index < end_index,
        "start index must be before end index in swaptionImpliedVolatility"
    );
    let evolution = model.evolution();
    let mut cs = LmmCurveState::new(evolution.rate_times().to_vec())?;
    cs.set_on_forward_rates(model.initial_rates())?;
    let displacement = model.displacements()[0];
    let zed = cm_swap_zed_matrix(&cs, end_index - start_index, displacement);
    let factors = model.number_of_factors();
    let mut variance = 0.0;
    for step in 0..evolution.number_of_steps() {
        if start_index < evolution.first_alive_rate()[step] {
            break;
        }
        let pseudo = model.pseudo_root(step);
        variance += (0..factors)
            .map(|f| {
                let sum: Real = (start_index..end_index)
                    .map(|j| zed[(start_index, j)] * pseudo[(j, f)])
                    .sum();
                sum * sum
            })
            .sum::<Real>();
    }
    let expiry = evolution.rate_times()[start_index];
    Ok((variance / expiry).sqrt())
}

/// Multiplies the upper triangle by `(f_j + d) / (S_i + d)`.
fn scale_to_zed(
    cs: &dyn CurveState,
    mut z: Matrix,
    swap_rate: impl Fn(Size) -> Real,
    displacement: Spread,
) -> Matrix {
    let n = cs.number_of_rates();
    let f = cs.forward_rates();
    for i in 0..n {
        let denominator = swap_rate(i) + displacement;
        for j in i..n {
            z[(i, j)] *= (f[j] + displacement) / denominator;
        }
    }
    z
}
