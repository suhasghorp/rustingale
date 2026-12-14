//! Black-76 and Bachelier option pricing formulas, Greeks, probabilities,
//! and implied volatility / standard-deviation solvers matching
//! `ql/pricingengines/blackformula.hpp` and `ql/pricingengines/blackformula.cpp`.

use rustingale_core::constants::{M_2_PI, M_PI, M_PI_2, M_SQRT2, M_SQRTPI};
use rustingale_core::{
    Natural, OptionType, QL_EPSILON, QlError, Real, Result, Size, close, close_enough, ql_require,
};
use rustingale_math::distributions::{
    CumulativeNormalDistribution, MaddockInverseCumulativeNormal, NormalDistribution,
};
use rustingale_math::solvers1d::{DerivFunction1D, NewtonSafe};

#[inline]
fn check_parameters(strike: Real, forward: Real, displacement: Real) -> Result<()> {
    ql_require!(
        displacement >= 0.0,
        "displacement ({displacement}) must be non-negative"
    );
    ql_require!(
        strike + displacement >= 0.0,
        "strike + displacement ({strike} + {displacement}) must be non-negative"
    );
    ql_require!(
        forward + displacement > 0.0,
        "forward + displacement ({forward} + {displacement}) must be positive"
    );
    Ok(())
}

/// Black (1976) formula (`QuantLib::blackFormula`).
///
/// Uses total standard deviation `std_dev = volatility * sqrt(time_to_maturity)`.
pub fn black_formula(
    option_type: OptionType,
    strike: Real,
    forward: Real,
    std_dev: Real,
    discount: Real,
    displacement: Real,
) -> Result<Real> {
    check_parameters(strike, forward, displacement)?;
    ql_require!(std_dev >= 0.0, "stdDev ({std_dev}) must be non-negative");
    ql_require!(discount > 0.0, "discount ({discount}) must be positive");

    let sign = option_type.sign();

    if std_dev == 0.0 {
        return Ok(((forward - strike) * sign).max(0.0) * discount);
    }

    let forward = forward + displacement;
    let strike = strike + displacement;

    if strike == 0.0 {
        return Ok(if option_type == OptionType::Call {
            forward * discount
        } else {
            0.0
        });
    }

    let d1 = (forward / strike).ln() / std_dev + 0.5 * std_dev;
    let d2 = d1 - std_dev;
    let phi = CumulativeNormalDistribution::standard();
    let nd1 = phi.value(sign * d1);
    let nd2 = phi.value(sign * d2);
    let result = discount * sign * (forward * nd1 - strike * nd2);
    ql_require!(
        result >= 0.0,
        "negative value ({result}) for {std_dev} stdDev, {option_type} option, {strike} strike, {forward} forward"
    );
    Ok(result)
}

/// Black (1976) model forward derivative (`QuantLib::blackFormulaForwardDerivative`).
pub fn black_formula_forward_derivative(
    option_type: OptionType,
    strike: Real,
    forward: Real,
    std_dev: Real,
    discount: Real,
    displacement: Real,
) -> Result<Real> {
    check_parameters(strike, forward, displacement)?;
    ql_require!(std_dev >= 0.0, "stdDev ({std_dev}) must be non-negative");
    ql_require!(discount > 0.0, "discount ({discount}) must be positive");

    let sign = option_type.sign();

    if std_dev == 0.0 {
        let diff = (forward - strike) * sign;
        let step: Real = if diff > 0.0 {
            1.0
        } else if diff < 0.0 {
            -1.0
        } else {
            0.0
        };
        return Ok(sign * step.max(0.0) * discount);
    }

    let forward = forward + displacement;
    let strike = strike + displacement;

    if strike == 0.0 {
        return Ok(if option_type == OptionType::Call {
            discount
        } else {
            0.0
        });
    }

    let d1 = (forward / strike).ln() / std_dev + 0.5 * std_dev;
    let phi = CumulativeNormalDistribution::standard();
    Ok(sign * phi.value(sign * d1) * discount)
}

/// Approximated Black (1976) implied standard deviation using Brenner-Subrahmanyan /
/// Feinstein / Corrado-Miller (`QuantLib::blackFormulaImpliedStdDevApproximation`).
pub fn black_formula_implied_std_dev_approximation(
    option_type: OptionType,
    strike: Real,
    forward: Real,
    black_price: Real,
    discount: Real,
    displacement: Real,
) -> Result<Real> {
    check_parameters(strike, forward, displacement)?;
    ql_require!(
        black_price >= 0.0,
        "blackPrice ({black_price}) must be non-negative"
    );
    ql_require!(discount > 0.0, "discount ({discount}) must be positive");

    let forward = forward + displacement;
    let strike = strike + displacement;
    #[expect(clippy::float_cmp, reason = "exact ATM check matching QuantLib C++")]
    let std_dev = if strike == forward {
        black_price / discount * (2.0 * M_PI).sqrt() / forward
    } else {
        let moneyness_delta = option_type.sign() * (forward - strike);
        let moneyness_delta_2 = 0.5 * moneyness_delta;
        let mut temp = black_price / discount - moneyness_delta_2;
        let moneyness_delta_pi = moneyness_delta * moneyness_delta / M_PI;
        let temp2 = (temp * temp - moneyness_delta_pi).max(0.0).sqrt();
        temp += temp2;
        temp *= (2.0 * M_PI).sqrt();
        temp / (forward + strike)
    };
    ql_require!(std_dev >= 0.0, "stdDev ({std_dev}) must be non-negative");
    Ok(std_dev)
}

/// Approximated Black (1976) implied standard deviation following Chambers and Nawalkha (2001)
/// (`QuantLib::blackFormulaImpliedStdDevChambers`).
pub fn black_formula_implied_std_dev_chambers(
    option_type: OptionType,
    strike: Real,
    forward: Real,
    black_price: Real,
    black_atm_price: Real,
    discount: Real,
    displacement: Real,
) -> Result<Real> {
    check_parameters(strike, forward, displacement)?;
    ql_require!(
        black_price >= 0.0,
        "blackPrice ({black_price}) must be non-negative"
    );
    ql_require!(
        black_atm_price >= 0.0,
        "blackAtmPrice ({black_atm_price}) must be non-negative"
    );
    ql_require!(discount > 0.0, "discount ({discount}) must be positive");

    let forward = forward + displacement;
    let strike = strike + displacement;
    let black_price = black_price / discount;
    let black_atm_price = black_atm_price / discount;

    let s0 = M_SQRT2 * M_SQRTPI * black_atm_price / forward;
    let price_atm_vol = black_formula(option_type, strike, forward, s0, 1.0, 0.0)?;
    let dc = black_price - price_atm_vol;

    let std_dev = if close(dc, 0.0) {
        s0
    } else {
        let d1 = black_formula_std_dev_derivative(strike, forward, s0, 1.0, 0.0)?;
        let d2 = black_formula_std_dev_second_derivative(strike, forward, s0, 1.0, 0.0)?;
        let mut ds = 0.0;
        let tmp = d1 * d1 + 2.0 * d2 * dc;
        if d2.abs() > 1e-10 && tmp >= 0.0 {
            ds = (-d1 + tmp.sqrt()) / d2;
        } else if d1.abs() > 1e-10 {
            ds = dc / d1;
        }
        s0 + ds
    };

    ql_require!(std_dev >= 0.0, "stdDev ({std_dev}) must be non-negative");
    Ok(std_dev)
}

#[inline]
fn af_rs(x: Real) -> Real {
    let sign = if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    };
    f64::midpoint(1.0, sign * (1.0 - (-M_2_PI * x * x).exp()).sqrt())
}

/// Approximated Black (1976) implied standard deviation using Radoicic-Stefanica
/// (`QuantLib::blackFormulaImpliedStdDevApproximationRS`).
pub fn black_formula_implied_std_dev_approximation_rs(
    option_type: OptionType,
    strike: Real,
    forward: Real,
    market_value: Real,
    discount: Real,
    displacement: Real,
) -> Result<Real> {
    check_parameters(strike, forward, displacement)?;
    ql_require!(
        market_value >= 0.0,
        "blackPrice ({market_value}) must be non-negative"
    );
    ql_require!(discount > 0.0, "discount ({discount}) must be positive");

    let f = forward + displacement;
    let k = strike + displacement;

    let ey = f / k;
    let ey2 = ey * ey;
    let y = ey.ln();
    let alpha = market_value / (k * discount);
    let r = 2.0 * alpha
        + if option_type == OptionType::Call {
            -ey + 1.0
        } else {
            ey - 1.0
        };
    let r2 = r * r;

    let a = ((1.0 - M_2_PI) * y).exp();
    let cap_a = (a - 1.0 / a) * (a - 1.0 / a);
    let b = (M_2_PI * y).exp();
    let cap_b = 4.0 * (b + 1.0 / b) - 2.0 * k / f * (a + 1.0 / a) * (ey2 + 1.0 - r2);
    let cap_c = ((r2 - (ey - 1.0) * (ey - 1.0)) * ((ey + 1.0) * (ey + 1.0) - r2) / ey2).max(0.0);

    let beta = 2.0 * cap_c / (cap_b + (cap_b * cap_b + 4.0 * cap_a * cap_c).sqrt());
    let gamma = -M_PI_2 * beta.ln();

    let sqrt_diff = |g: Real, yy: Real| -> Real {
        if g.is_finite() {
            (g + yy).sqrt() - (g - yy).sqrt()
        } else {
            0.0
        }
    };

    if y >= 0.0 {
        let m0 = k
            * discount
            * if option_type == OptionType::Call {
                ey * af_rs((2.0 * y).sqrt()) - 0.5
            } else {
                0.5 - ey * af_rs(-(2.0 * y).sqrt())
            };
        if market_value <= m0 {
            Ok(sqrt_diff(gamma, y))
        } else {
            Ok((gamma + y).sqrt() + (gamma - y).sqrt())
        }
    } else {
        let m0 = k
            * discount
            * if option_type == OptionType::Call {
                0.5 * ey - af_rs(-(-2.0 * y).sqrt())
            } else {
                af_rs((-2.0 * y).sqrt()) - 0.5 * ey
            };
        if market_value <= m0 {
            Ok(sqrt_diff(gamma, -y))
        } else {
            Ok((gamma + y).sqrt() + (gamma - y).sqrt())
        }
    }
}

struct BlackImpliedStdDevHelper {
    half_option_type: Real,
    signed_strike: Real,
    signed_forward: Real,
    undiscounted_black_price: Real,
    signed_moneyness: Real,
    n: CumulativeNormalDistribution,
}

impl BlackImpliedStdDevHelper {
    fn new(
        option_type: OptionType,
        strike: Real,
        forward: Real,
        undiscounted_black_price: Real,
        displacement: Real,
    ) -> Result<Self> {
        check_parameters(strike, forward, displacement)?;
        ql_require!(
            undiscounted_black_price >= 0.0,
            "undiscounted Black price ({undiscounted_black_price}) must be non-negative"
        );
        let sign = option_type.sign();
        let signed_moneyness = sign * ((forward + displacement) / (strike + displacement)).ln();
        Ok(Self {
            half_option_type: 0.5 * sign,
            signed_strike: sign * (strike + displacement),
            signed_forward: sign * (forward + displacement),
            undiscounted_black_price,
            signed_moneyness,
            n: CumulativeNormalDistribution::standard(),
        })
    }
}

impl DerivFunction1D for BlackImpliedStdDevHelper {
    fn value(&mut self, std_dev: Real) -> Real {
        if std_dev == 0.0 {
            return (self.signed_forward - self.signed_strike).max(0.0)
                - self.undiscounted_black_price;
        }
        let temp = self.half_option_type * std_dev;
        let d = self.signed_moneyness / std_dev;
        let signed_d1 = d + temp;
        let signed_d2 = d - temp;
        let result = self.signed_forward * self.n.value(signed_d1)
            - self.signed_strike * self.n.value(signed_d2);
        result.max(0.0) - self.undiscounted_black_price
    }

    fn derivative(&mut self, std_dev: Real) -> Real {
        let signed_d1 = self.signed_moneyness / std_dev + self.half_option_type * std_dev;
        self.signed_forward * self.n.derivative(signed_d1)
    }
}

/// Black (1976) implied standard deviation (`QuantLib::blackFormulaImpliedStdDev`).
#[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
pub fn black_formula_implied_std_dev(
    mut option_type: OptionType,
    strike: Real,
    forward: Real,
    mut black_price: Real,
    discount: Real,
    displacement: Real,
    guess: Option<Real>,
    accuracy: Real,
    max_iterations: Natural,
) -> Result<Real> {
    check_parameters(strike, forward, displacement)?;
    ql_require!(discount > 0.0, "discount ({discount}) must be positive");
    ql_require!(
        black_price >= 0.0,
        "option price ({black_price}) must be non-negative"
    );

    let other_option_price = black_price - option_type.sign() * (forward - strike) * discount;
    ql_require!(
        other_option_price >= 0.0,
        "negative opposite option price ({other_option_price}) implied by put-call parity"
    );

    if option_type == OptionType::Put && strike > forward {
        option_type = OptionType::Call;
        black_price = other_option_price;
    } else if option_type == OptionType::Call && strike < forward {
        option_type = OptionType::Put;
        black_price = other_option_price;
    }

    let strike = strike + displacement;
    let forward = forward + displacement;

    let guess = match guess {
        Some(g) => {
            ql_require!(g >= 0.0, "stdDev guess ({g}) must be non-negative");
            g
        }
        None => black_formula_implied_std_dev_approximation(
            option_type,
            strike,
            forward,
            black_price,
            discount,
            0.0,
        )?,
    };

    let helper =
        BlackImpliedStdDevHelper::new(option_type, strike, forward, black_price / discount, 0.0)?;
    let mut solver = NewtonSafe::default();
    solver.set_max_evaluations(max_iterations as Size);
    let min_std_dev = 0.0;
    let max_std_dev = 24.0;
    let std_dev = solver.solve_with_bracket(helper, accuracy, guess, min_std_dev, max_std_dev)?;
    ql_require!(std_dev >= 0.0, "stdDev ({std_dev}) must be non-negative");
    Ok(std_dev)
}

/// Black (1976) implied standard deviation using Li's SOR method with Radoicic-Stefanica seed
/// (`QuantLib::blackFormulaImpliedStdDevLiRS`).
#[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
pub fn black_formula_implied_std_dev_li_rs(
    option_type: OptionType,
    strike: Real,
    forward: Real,
    black_price: Real,
    discount: Real,
    displacement: Real,
    guess: Option<Real>,
    omega: Real,
    accuracy: Real,
    max_iterations: Natural,
) -> Result<Real> {
    ql_require!(discount > 0.0, "discount ({discount}) must be positive");
    ql_require!(
        black_price >= 0.0,
        "option price ({black_price}) must be non-negative"
    );

    let strike = strike + displacement;
    let forward = forward + displacement;

    let guess = match guess {
        Some(g) => {
            ql_require!(g >= 0.0, "stdDev guess ({g}) must be non-negative");
            g
        }
        None => black_formula_implied_std_dev_approximation_rs(
            option_type,
            strike,
            forward,
            black_price,
            discount,
            0.0,
        )?,
    };

    let mut x = (forward / strike).ln();
    let mut cs = if option_type == OptionType::Call {
        black_price / (forward * discount)
    } else {
        black_price / (forward * discount) + 1.0 - strike / forward
    };
    ql_require!(
        cs >= 0.0,
        "normalized call price ({cs}) must be non-negative"
    );

    if x > 0.0 {
        cs = forward / strike * cs + 1.0 - forward / strike;
        ql_require!(cs >= 0.0, "negative option price from in-out duality");
        x = -x;
    }

    if cs == 0.0 {
        return Ok(0.0);
    }

    let cnd = CumulativeNormalDistribution::standard();
    let inv = MaddockInverseCumulativeNormal::default();

    let mut n_iter: Natural = 0;
    let mut dv: Real;
    let mut vk;
    let mut vkp1 = guess;

    loop {
        vk = vkp1;
        let ax = 2.0 * x.abs();
        let v2 = vk * vk;
        let phi_xv = (v2 - ax) / (v2 + ax);
        let alpha_k = (1.0 + omega) / (1.0 + phi_xv);
        let np = cnd.value(x / vk + 0.5 * vk);
        let nm = (-x).exp() * cnd.value(x / vk - 0.5 * vk);
        let q = (cs + nm + omega * np) / (1.0 + omega);
        let k = inv.value(q);
        let g = k + (k * k + 2.0 * x.abs()).sqrt();
        vkp1 = alpha_k * g + (1.0 - alpha_k) * vk;
        dv = (vkp1 - vk).abs();
        n_iter += 1;
        if dv <= accuracy || n_iter >= max_iterations {
            break;
        }
    }

    if dv > accuracy {
        return Err(QlError::NotConverged(
            "black_formula_implied_std_dev_li_rs: max iterations exceeded".into(),
        ));
    }
    ql_require!(vk >= 0.0, "stdDev ({vk}) must be non-negative");
    Ok(vk)
}

/// Black (1976) probability of being in the money in the bond martingale measure, i.e. $N(d_2)$
/// (`QuantLib::blackFormulaCashItmProbability`).
pub fn black_formula_cash_itm_probability(
    option_type: OptionType,
    strike: Real,
    forward: Real,
    std_dev: Real,
    displacement: Real,
) -> Result<Real> {
    check_parameters(strike, forward, displacement)?;

    let sign = option_type.sign();

    if std_dev == 0.0 {
        return Ok(if forward * sign > strike * sign {
            1.0
        } else {
            0.0
        });
    }

    let forward = forward + displacement;
    let strike = strike + displacement;
    if strike == 0.0 {
        return Ok(if option_type == OptionType::Call {
            1.0
        } else {
            0.0
        });
    }
    let d2 = (forward / strike).ln() / std_dev - 0.5 * std_dev;
    Ok(CumulativeNormalDistribution::standard().value(sign * d2))
}

/// Black (1976) probability of being in the money in the asset martingale measure, i.e. $N(d_1)$
/// (`QuantLib::blackFormulaAssetItmProbability`).
pub fn black_formula_asset_itm_probability(
    option_type: OptionType,
    strike: Real,
    forward: Real,
    std_dev: Real,
    displacement: Real,
) -> Result<Real> {
    check_parameters(strike, forward, displacement)?;

    let sign = option_type.sign();

    if std_dev == 0.0 {
        return Ok(if forward * sign > strike * sign {
            1.0
        } else {
            0.0
        });
    }

    let forward = forward + displacement;
    let strike = strike + displacement;
    if strike == 0.0 {
        return Ok(if option_type == OptionType::Call {
            1.0
        } else {
            0.0
        });
    }
    let d1 = (forward / strike).ln() / std_dev + 0.5 * std_dev;
    Ok(CumulativeNormalDistribution::standard().value(sign * d1))
}

/// Black (1976) derivative with respect to implied volatility
/// (`QuantLib::blackFormulaVolDerivative`).
pub fn black_formula_vol_derivative(
    strike: Real,
    forward: Real,
    std_dev: Real,
    expiry: Real,
    discount: Real,
    displacement: Real,
) -> Result<Real> {
    Ok(
        black_formula_std_dev_derivative(strike, forward, std_dev, discount, displacement)?
            * expiry.sqrt(),
    )
}

/// Black (1976) derivative with respect to standard deviation
/// (`QuantLib::blackFormulaStdDevDerivative`).
pub fn black_formula_std_dev_derivative(
    strike: Real,
    forward: Real,
    std_dev: Real,
    discount: Real,
    displacement: Real,
) -> Result<Real> {
    check_parameters(strike, forward, displacement)?;
    ql_require!(std_dev >= 0.0, "stdDev ({std_dev}) must be non-negative");
    ql_require!(discount > 0.0, "discount ({discount}) must be positive");

    let forward = forward + displacement;
    let strike = strike + displacement;

    if std_dev == 0.0 || strike == 0.0 {
        return Ok(0.0);
    }

    let d1 = (forward / strike).ln() / std_dev + 0.5 * std_dev;
    Ok(discount * forward * CumulativeNormalDistribution::standard().derivative(d1))
}

/// Black (1976) second derivative with respect to standard deviation
/// (`QuantLib::blackFormulaStdDevSecondDerivative`).
pub fn black_formula_std_dev_second_derivative(
    strike: Real,
    forward: Real,
    std_dev: Real,
    discount: Real,
    displacement: Real,
) -> Result<Real> {
    check_parameters(strike, forward, displacement)?;
    ql_require!(std_dev >= 0.0, "stdDev ({std_dev}) must be non-negative");
    ql_require!(discount > 0.0, "discount ({discount}) must be positive");

    let forward = forward + displacement;
    let strike = strike + displacement;

    if std_dev == 0.0 || strike == 0.0 {
        return Ok(0.0);
    }

    let log_fk = (forward / strike).ln();
    let d1 = log_fk / std_dev + 0.5 * std_dev;
    let d1p = -log_fk / (std_dev * std_dev) + 0.5;
    Ok(discount * forward * NormalDistribution::standard().derivative(d1) * d1p)
}

/// Bachelier (normal) Black formula (`QuantLib::bachelierBlackFormula`).
///
/// Uses absolute standard deviation `std_dev = normal_volatility * sqrt(time_to_maturity)`.
pub fn bachelier_black_formula(
    option_type: OptionType,
    strike: Real,
    forward: Real,
    std_dev: Real,
    discount: Real,
) -> Result<Real> {
    ql_require!(std_dev >= 0.0, "stdDev ({std_dev}) must be non-negative");
    ql_require!(discount > 0.0, "discount ({discount}) must be positive");
    let d = (forward - strike) * option_type.sign();
    if std_dev == 0.0 {
        return Ok(discount * d.max(0.0));
    }
    let h = d / std_dev;
    let phi = CumulativeNormalDistribution::standard();
    let result = discount * (std_dev * phi.derivative(h) + d * phi.value(h));
    ql_require!(
        result >= 0.0,
        "negative value ({result}) for {std_dev} stdDev, {option_type} option, {strike} strike, {forward} forward"
    );
    Ok(result)
}

/// Bachelier (normal) Black formula forward derivative
/// (`QuantLib::bachelierBlackFormulaForwardDerivative`).
pub fn bachelier_black_formula_forward_derivative(
    option_type: OptionType,
    strike: Real,
    forward: Real,
    std_dev: Real,
    discount: Real,
) -> Result<Real> {
    ql_require!(std_dev >= 0.0, "stdDev ({std_dev}) must be non-negative");
    ql_require!(discount > 0.0, "discount ({discount}) must be positive");
    let sign = option_type.sign();
    if std_dev == 0.0 {
        let diff = (forward - strike) * sign;
        let step: Real = if diff > 0.0 {
            1.0
        } else if diff < 0.0 {
            -1.0
        } else {
            0.0
        };
        return Ok(sign * step.max(0.0) * discount);
    }
    let h = (forward - strike) * sign / std_dev;
    Ok(sign * CumulativeNormalDistribution::standard().value(h) * discount)
}

fn choi_h(eta: Real) -> Result<Real> {
    const A0: Real = 3.994961687345134e-1;
    const A1: Real = 2.100960795068497e+1;
    const A2: Real = 4.980340217855084e+1;
    const A3: Real = 5.988761102690991e+2;
    const A4: Real = 1.848489695437094e+3;
    const A5: Real = 6.106322407867059e+3;
    const A6: Real = 2.493415285349361e+4;
    const A7: Real = 1.266458051348246e+4;

    const B0: Real = 1.000000000000000e+0;
    const B1: Real = 4.990534153589422e+1;
    const B2: Real = 3.093573936743112e+1;
    const B3: Real = 1.495105008310999e+3;
    const B4: Real = 1.323614537899738e+3;
    const B5: Real = 1.598919697679745e+4;
    const B6: Real = 2.392008891720782e+4;
    const B7: Real = 3.608817108375034e+3;
    const B8: Real = -2.067719486400926e+2;
    const B9: Real = 1.174240599306013e+1;

    ql_require!(eta >= 0.0, "eta ({eta}) must be non-negative");

    let num =
        A0 + eta * (A1 + eta * (A2 + eta * (A3 + eta * (A4 + eta * (A5 + eta * (A6 + eta * A7))))));
    let den = B0
        + eta
            * (B1
                + eta
                    * (B2
                        + eta
                            * (B3
                                + eta
                                    * (B4
                                        + eta
                                            * (B5
                                                + eta
                                                    * (B6
                                                        + eta * (B7 + eta * (B8 + eta * B9))))))));
    Ok(eta.sqrt() * (num / den))
}

/// Approximated Bachelier implied normal volatility following Choi, Kim, and Kwak (2009)
/// (`QuantLib::bachelierBlackFormulaImpliedVolChoi`).
pub fn bachelier_black_formula_implied_vol_choi(
    option_type: OptionType,
    strike: Real,
    forward: Real,
    tte: Real,
    bachelier_price: Real,
    discount: Real,
) -> Result<Real> {
    let sqrt_ql_epsilon = QL_EPSILON.sqrt();

    ql_require!(tte > 0.0, "tte ({tte}) must be positive");
    ql_require!(discount > 0.0, "discount ({discount}) must be positive");

    let forward_premium = bachelier_price / discount;
    let straddle_premium = if option_type == OptionType::Call {
        2.0 * forward_premium - (forward - strike)
    } else {
        2.0 * forward_premium + (forward - strike)
    };

    let mut nu = (forward - strike) / straddle_premium;
    ql_require!(
        nu < 1.0 || close_enough(nu, 1.0),
        "nu ({nu}) must be <= 1.0"
    );
    ql_require!(
        nu > -1.0 || close_enough(nu, -1.0),
        "nu ({nu}) must be >= -1.0"
    );

    nu = nu.clamp(-1.0 + QL_EPSILON, 1.0 - QL_EPSILON);

    let eta = if nu.abs() < sqrt_ql_epsilon {
        1.0
    } else {
        nu / nu.atanh()
    };

    let heta = choi_h(eta)?;
    Ok((M_PI / (2.0 * tte)).sqrt() * straddle_premium * heta)
}

fn inverse_phi_tilde(phi_tilde_star: Real) -> Result<Real> {
    ql_require!(
        phi_tilde_star < 0.0,
        "inversePhiTilde({phi_tilde_star}): negative argument required"
    );
    let cnd = CumulativeNormalDistribution::standard();
    let phi_tilde = |x: Real| -> Real { cnd.value(x) + cnd.derivative(x) / x };

    let xbar = if phi_tilde_star < -0.001882039271 {
        let g = 1.0 / (phi_tilde_star - 0.5);
        let g2 = g * g;
        let xibar = (0.032114372355
            - g2 * (0.016969777977 - g2 * (2.6207332461e-3 - 9.6066952861e-5 * g2)))
            / (1.0 - g2 * (0.6635646938 - g2 * (0.14528712196 - 0.010472855461 * g2)));
        g * (0.3989422804014326 + xibar * g2)
    } else {
        let h = (-(-phi_tilde_star).ln()).sqrt();
        (9.4883409779 - h * (9.6320903635 - h * (0.58556997323 + 2.1464093351 * h)))
            / (1.0 - h * (0.65174820867 + h * (1.5120247828 + 6.6437847132e-5 * h)))
    };

    let q = (phi_tilde(xbar) - phi_tilde_star) / cnd.derivative(xbar);
    let xbar2 = xbar * xbar;
    let xstar = xbar
        + 3.0 * q * xbar2 * (2.0 - q * xbar * (2.0 + xbar2))
            / (6.0
                + q * xbar * (-12.0 + xbar * (6.0 * q + xbar * (-6.0 + q * xbar * (3.0 + xbar2)))));
    Ok(xstar)
}

/// Exact Bachelier implied normal volatility following Jaeckel (2017)
/// (`QuantLib::bachelierBlackFormulaImpliedVol`).
pub fn bachelier_black_formula_implied_vol(
    option_type: OptionType,
    strike: Real,
    forward: Real,
    tte: Real,
    bachelier_price: Real,
    discount: Real,
) -> Result<Real> {
    ql_require!(tte > 0.0, "tte ({tte}) must be positive");
    ql_require!(discount > 0.0, "discount ({discount}) must be positive");

    let theta = option_type.sign();
    let bachelier_price = bachelier_price / discount;
    let cnd = CumulativeNormalDistribution::standard();

    if close_enough(strike, forward) {
        return Ok(bachelier_price / (tte.sqrt() * cnd.derivative(0.0)));
    }

    let intrinsic_value = (theta * (forward - strike)).max(0.0);
    let time_value = bachelier_price - intrinsic_value;

    if close_enough(bachelier_price, intrinsic_value) {
        return Ok(0.0);
    }

    ql_require!(
        time_value > 0.0,
        "bachelierBlackFormulaImpliedVol(theta={theta}, strike={strike}, forward={forward}, tte={tte}, price={bachelier_price}): option price implies negative time value ({time_value})"
    );

    let phi_tilde_star = -(time_value / (strike - forward)).abs();
    let xstar = inverse_phi_tilde(phi_tilde_star)?;
    Ok(((strike - forward) / (xstar * tte.sqrt())).abs())
}

/// Bachelier formula derivative with respect to standard deviation
/// (`QuantLib::bachelierBlackFormulaStdDevDerivative`).
pub fn bachelier_black_formula_std_dev_derivative(
    strike: Real,
    forward: Real,
    std_dev: Real,
    discount: Real,
) -> Result<Real> {
    ql_require!(std_dev >= 0.0, "stdDev ({std_dev}) must be non-negative");
    ql_require!(discount > 0.0, "discount ({discount}) must be positive");

    if std_dev == 0.0 {
        return Ok(0.0);
    }

    let d1 = (forward - strike) / std_dev;
    Ok(discount * CumulativeNormalDistribution::standard().derivative(d1))
}

/// Bachelier formula probability of being in the money in the asset martingale measure
/// (`QuantLib::bachelierBlackFormulaAssetItmProbability`).
pub fn bachelier_black_formula_asset_itm_probability(
    option_type: OptionType,
    strike: Real,
    forward: Real,
    std_dev: Real,
) -> Result<Real> {
    ql_require!(std_dev >= 0.0, "stdDev ({std_dev}) must be non-negative");
    let d = (forward - strike) * option_type.sign();
    if std_dev == 0.0 {
        return Ok(if d > 0.0 { 1.0 } else { 0.0 });
    }
    Ok(CumulativeNormalDistribution::standard().value(d / std_dev))
}
