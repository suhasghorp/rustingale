//! Port of `reference/QuantLib/test-suite/trinomialtree.cpp`.

use rustingale_core::{Real, Time, Volatility};
use rustingale_methods::{StochasticProcess1D, Tree, TrinomialTree};
use rustingale_time::TimeGrid;

/// Exact Hull-White Ornstein-Uhlenbeck state process (`dx = -a x dt + sigma dW`)
/// matching `HullWhite::dynamics()->process()` in `trinomialtree.cpp`.
struct HullWhiteOuProcess {
    a: Real,
    sigma: Volatility,
}

impl StochasticProcess1D for HullWhiteOuProcess {
    fn x0(&self) -> Real {
        0.0
    }
    fn drift(&self, _t: Time, x: Real) -> Real {
        -self.a * x
    }
    fn diffusion(&self, _t: Time, _x: Real) -> Real {
        self.sigma
    }
    fn expectation(&self, _t0: Time, x0: Real, dt: Time) -> Real {
        x0 * (-self.a * dt).exp()
    }
    fn std_deviation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.variance(t0, x0, dt).sqrt()
    }
    fn variance(&self, _t0: Time, _x0: Real, dt: Time) -> Real {
        if self.a.abs() < 1e-12 {
            self.sigma * self.sigma * dt
        } else {
            self.sigma * self.sigma / (2.0 * self.a) * (1.0 - (-2.0 * self.a * dt).exp())
        }
    }
}

#[test]
fn small_mandatory_gap_does_not_explode() {
    let process = HullWhiteOuProcess {
        a: 0.1,
        sigma: 0.01,
    };
    let mandatory = [1.0, 1.0 + 1.0e-3, 2.0, 3.0];
    let grid = TimeGrid::from_mandatory_times(mandatory).unwrap();
    let tree = TrinomialTree::new(&process, grid.clone(), false).unwrap();

    let mut max_nodes = 0;
    for i in 0..grid.len() {
        max_nodes = max_nodes.max(tree.size(i));
    }

    let n_steps = grid.len() - 1;
    let expected_bound = 2 * n_steps + 1;
    assert!(
        max_nodes <= expected_bound,
        "trinomial tree exceeded bound: max_nodes {max_nodes} > {expected_bound}"
    );
}

#[test]
fn floor_threshold_boundary() {
    let process = HullWhiteOuProcess {
        a: 0.1,
        sigma: 0.01,
    };

    let run_probe = |gap_ratio: Real| {
        let dt_max = 1.0;
        let times = [1.0, 1.0 + gap_ratio * dt_max, 2.0, 3.0];
        let grid = TimeGrid::from_mandatory_times(times).unwrap();
        let tree = TrinomialTree::new(&process, grid.clone(), false).unwrap();

        let mut short_idx = 0;
        for i in 1..(grid.len() - 1) {
            if grid.dt(i) < grid.dt(short_idx) {
                short_idx = i;
            }
        }
        let short_dt = grid.dt(short_idx);
        let short_v2 = process.variance(grid[short_idx], 0.0, short_dt);
        let short_natural = short_v2.sqrt() * 3.0_f64.sqrt();

        let mut max_nodes = 0;
        for i in 0..grid.len() {
            max_nodes = max_nodes.max(tree.size(i));
        }
        (
            max_nodes,
            grid.len() - 1,
            tree.dx(short_idx + 1),
            short_natural,
        )
    };

    let k_below = 0.0099;
    let k_above = 0.0101;

    let (below_nodes, below_steps, below_dx, below_natural) = run_probe(k_below);
    let below_bound = 2 * below_steps + 1;
    assert!(
        below_nodes <= below_bound,
        "below-threshold node count {below_nodes} exceeded {below_bound}"
    );
    assert!(
        below_dx > below_natural,
        "below-threshold floor did not activate: dx={below_dx} natural={below_natural}"
    );

    let (_above_nodes, _above_steps, above_dx, above_natural) = run_probe(k_above);
    assert!(
        (above_dx - above_natural).abs() <= 1e-16,
        "above-threshold floor activated unexpectedly: dx={above_dx} vs natural={above_natural}"
    );
}
