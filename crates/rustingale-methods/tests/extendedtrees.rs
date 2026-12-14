//! Port of `reference/QuantLib/test-suite/extendedtrees.cpp`
//! testing extended time-dependent binomial trees against the exact Black-Scholes formula.

use rustingale_core::{OptionType, Rate, Real, Size, Time, Volatility};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_methods::{
    BlackScholesLattice, ExtendedAdditiveEQPBinomialTree, ExtendedCoxRossRubinstein,
    ExtendedJarrowRudd, ExtendedJoshi4, ExtendedLeisenReimer, ExtendedTian, ExtendedTrigeorgis,
    StochasticProcess1D, Tree,
};
use std::sync::Arc;

struct ConstBsmProcess {
    s0: Real,
    r: Rate,
    q: Rate,
    sigma: Volatility,
}

impl StochasticProcess1D for ConstBsmProcess {
    fn x0(&self) -> Real {
        self.s0
    }
    fn drift(&self, _t: Time, _x: Real) -> Real {
        self.r - self.q - 0.5 * self.sigma * self.sigma
    }
    fn diffusion(&self, _t: Time, _x: Real) -> Real {
        self.sigma
    }
    fn expectation(&self, _t0: Time, x0: Real, dt: Time) -> Real {
        x0 * ((self.r - self.q) * dt).exp()
    }
    fn std_deviation(&self, _t0: Time, _x0: Real, dt: Time) -> Real {
        self.sigma * dt.sqrt()
    }
    fn variance(&self, _t0: Time, _x0: Real, dt: Time) -> Real {
        self.sigma * self.sigma * dt
    }
}

fn bs_analytic(
    opt_type: OptionType,
    s: Real,
    k: Real,
    r: Rate,
    q: Rate,
    v: Volatility,
    t: Time,
) -> Real {
    let cdf = CumulativeNormalDistribution::default();
    let sqrt_t = t.sqrt();
    let d1 = ((s / k).ln() + (r - q + 0.5 * v * v) * t) / (v * sqrt_t);
    let d2 = d1 - v * sqrt_t;
    match opt_type {
        OptionType::Call => s * (-q * t).exp() * cdf.value(d1) - k * (-r * t).exp() * cdf.value(d2),
        OptionType::Put => {
            k * (-r * t).exp() * cdf.value(-d2) - s * (-q * t).exp() * cdf.value(-d1)
        }
    }
}

fn check_extended_tree<F, T>(builder: F, steps: Size, rel_tol: Real, name: &str)
where
    F: Fn(Arc<dyn StochasticProcess1D>, Time, Size, Real) -> T,
    T: Tree,
{
    let types = [OptionType::Call, OptionType::Put];
    let strikes = [75.0, 100.0, 125.0];
    let q_rates = [0.00, 0.05];
    let r_rates = [0.01, 0.05, 0.15];
    let vols = [0.11, 0.50, 1.20];
    let s = 100.0;
    let t = 1.0;

    for &opt_type in &types {
        for &strike in &strikes {
            for &q in &q_rates {
                for &r in &r_rates {
                    for &v in &vols {
                        let proc = Arc::new(ConstBsmProcess {
                            s0: s,
                            r,
                            q,
                            sigma: v,
                        });
                        let tree = builder(proc, t, steps, strike);
                        let lattice = BlackScholesLattice::new(tree, r, t, steps).unwrap();
                        let calculated = lattice
                            .price_option(
                                |spot| match opt_type {
                                    OptionType::Call => (spot - strike).max(0.0),
                                    OptionType::Put => (strike - spot).max(0.0),
                                },
                                false,
                            )
                            .unwrap();
                        let expected = bs_analytic(opt_type, s, strike, r, q, v, t);
                        let rel_err = (calculated - expected).abs() / s;
                        assert!(
                            rel_err <= rel_tol,
                            "{name}: {opt_type:?} K={strike} r={r} q={q} v={v}: calc={calculated}, exp={expected}, err={rel_err} > {rel_tol}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn extended_jr_binomial_tree() {
    check_extended_tree(
        |p, t, n, k| ExtendedJarrowRudd::new(p, t, n, k).unwrap(),
        251,
        0.002,
        "ExtendedJR",
    );
}

#[test]
fn extended_crr_binomial_tree() {
    check_extended_tree(
        |p, t, n, k| ExtendedCoxRossRubinstein::new(p, t, n, k).unwrap(),
        501,
        0.02,
        "ExtendedCRR",
    );
}

#[test]
fn extended_eqp_binomial_tree() {
    check_extended_tree(
        |p, t, n, k| ExtendedAdditiveEQPBinomialTree::new(p, t, n, k).unwrap(),
        501,
        0.02,
        "ExtendedEQP",
    );
}

#[test]
fn extended_trigeorgis_binomial_tree() {
    check_extended_tree(
        |p, t, n, k| ExtendedTrigeorgis::new(p, t, n, k).unwrap(),
        251,
        0.002,
        "ExtendedTrigeorgis",
    );
}

#[test]
fn extended_tian_binomial_tree() {
    check_extended_tree(
        |p, t, n, k| ExtendedTian::new(p, t, n, k).unwrap(),
        251,
        0.002,
        "ExtendedTian",
    );
}

#[test]
fn extended_lr_binomial_tree() {
    check_extended_tree(
        |p, t, n, k| ExtendedLeisenReimer::new(p, t, n, k).unwrap(),
        251,
        1.0e-6,
        "ExtendedLR",
    );
}

#[test]
fn extended_joshi4_binomial_tree() {
    check_extended_tree(
        |p, t, n, k| ExtendedJoshi4::new(p, t, n, k).unwrap(),
        251,
        1.0e-7,
        "ExtendedJoshi4",
    );
}
