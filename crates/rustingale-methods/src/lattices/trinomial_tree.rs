//! Recombining trinomial tree (`QuantLib::TrinomialTree`).

use crate::lattices::binomial_tree::Tree;
use crate::stochastic_process::StochasticProcess1D;
use rustingale_core::{Integer, Real, Result, Size, Time, ql_require};
use rustingale_time::TimeGrid;

/// Clewlow–Strickland floor activation threshold: `dt_i / dt_max < 0.01`.
const FLOOR_THRESHOLD: f64 = 0.01;

/// Branching state at one step of a [`TrinomialTree`].
#[derive(Debug, Clone)]
pub struct Branching {
    k: Vec<Integer>,
    probs: [Vec<Real>; 3],
    k_min: Integer,
    j_min: Integer,
    k_max: Integer,
    j_max: Integer,
}

impl Branching {
    fn new() -> Self {
        Self {
            k: Vec::new(),
            probs: [Vec::new(), Vec::new(), Vec::new()],
            k_min: Integer::MAX,
            j_min: Integer::MAX,
            k_max: Integer::MIN,
            j_max: Integer::MIN,
        }
    }

    fn add(&mut self, k: Integer, p1: Real, p2: Real, p3: Real) {
        self.k.push(k);
        self.probs[0].push(p1);
        self.probs[1].push(p2);
        self.probs[2].push(p3);
        self.k_min = self.k_min.min(k);
        self.j_min = self.k_min - 1;
        self.k_max = self.k_max.max(k);
        self.j_max = self.k_max + 1;
    }

    /// Number of descendant nodes produced by this branching step.
    pub fn size(&self) -> Size {
        if self.j_max < self.j_min {
            0
        } else {
            (self.j_max - self.j_min + 1) as Size
        }
    }

    /// Minimum descendant index `j`.
    pub const fn j_min(&self) -> Integer {
        self.j_min
    }

    /// Maximum descendant index `j`.
    pub const fn j_max(&self) -> Integer {
        self.j_max
    }

    /// Descendant array index for `(index, branch)`.
    pub fn descendant(&self, index: Size, branch: Size) -> Size {
        (self.k[index] - self.j_min - 1 + branch as Integer) as Size
    }

    /// Transition probability for `(index, branch)`.
    pub fn probability(&self, index: Size, branch: Size) -> Real {
        self.probs[branch][index]
    }
}

/// Recombining trinomial tree approximating a 1-D stochastic process with
/// state-independent diffusion (`QuantLib::TrinomialTree`).
#[derive(Debug, Clone)]
pub struct TrinomialTree {
    branchings: Vec<Branching>,
    x0: Real,
    dx: Vec<Real>,
    time_grid: TimeGrid,
}

impl TrinomialTree {
    /// Constructs a recombining trinomial tree on `time_grid`.
    ///
    /// When `is_positive` is `true`, middle-node indices `k` are bumped upward
    /// so underlying values remain strictly positive.
    pub fn new(
        process: &dyn StochasticProcess1D,
        time_grid: TimeGrid,
        is_positive: bool,
    ) -> Result<Self> {
        let n_steps = time_grid.len().saturating_sub(1);
        ql_require!(n_steps > 0, "null time steps for trinomial tree");

        let x0 = process.x0();
        let mut dx = Vec::with_capacity(n_steps + 1);
        dx.push(0.0);

        let mut dt_max: Time = 0.0;
        let mut v2_cache = Vec::with_capacity(n_steps);
        let mut dx_floor_var: Real = 0.0;

        for i in 0..n_steps {
            let dt_i = time_grid.dt(i);
            if dt_i > dt_max {
                dt_max = dt_i;
            }
            let v2_i = process.variance(time_grid[i], 0.0, dt_i);
            ql_require!(
                v2_i.is_finite() && v2_i > 0.0,
                "trinomial tree requires finite strictly positive variance at step {i} (got {v2_i})"
            );
            v2_cache.push(v2_i);
            if v2_i > dx_floor_var {
                dx_floor_var = v2_i;
            }
        }
        let dx_floor = (3.0 * dx_floor_var).sqrt();

        let mut branchings = Vec::with_capacity(n_steps);
        let mut j_min: Integer = 0;
        let mut j_max: Integer = 0;

        for (i, &v2) in v2_cache.iter().enumerate() {
            let t = time_grid[i];
            let dt = time_grid.dt(i);
            let v = v2.sqrt();
            let dx_natural = v * 3.0_f64.sqrt();
            let dx_next = if dt < FLOOR_THRESHOLD * dt_max {
                dx_natural.max(dx_floor)
            } else {
                dx_natural
            };
            ql_require!(
                dx_next.is_finite() && dx_next > 0.0,
                "trinomial tree requires strictly positive step spacing at step {i} (got {dx_next})"
            );
            dx.push(dx_next);

            let dx_is_floored = dx_next > dx_natural;
            let dx2 = dx_next * dx_next;
            let mut branching = Branching::new();

            for j in j_min..=j_max {
                let x = x0 + Real::from(j) * dx[i];
                let m = process.expectation(t, x, dt);
                ql_require!(
                    m.is_finite(),
                    "non-finite expectation ({m}) in trinomial tree at step {i}, node {j}"
                );
                let mut temp = ((m - x0) / dx_next + 0.5).floor() as Integer;
                let mut temp_bumped = false;
                if is_positive {
                    while x0 + Real::from(temp - 1) * dx_next <= 0.0 {
                        temp += 1;
                        temp_bumped = true;
                    }
                }
                let e = m - (x0 + Real::from(temp) * dx_next);
                let e2 = e * e;

                let (p1, p2, p3) = if dx_is_floored {
                    (
                        (v2 + e2 - e * dx_next) / (2.0 * dx2),
                        1.0 - (v2 + e2) / dx2,
                        (v2 + e2 + e * dx_next) / (2.0 * dx2),
                    )
                } else {
                    let e3 = e * 3.0_f64.sqrt();
                    (
                        (1.0 + e2 / v2 - e3 / v) / 6.0,
                        (2.0 - e2 / v2) / 3.0,
                        (1.0 + e2 / v2 + e3 / v) / 6.0,
                    )
                };

                if !dx_is_floored && !temp_bumped {
                    ql_require!(
                        p1 >= 0.0 && p2 >= 0.0 && p3 >= 0.0,
                        "negative probability in trinomial tree (unfloored regime) at step {i}, node {j}: \
                         p1={p1}, p2={p2}, p3={p3} (v={v}, dx={dx_next}, e={e})"
                    );
                }
                branching.add(temp, p1, p2, p3);
            }

            j_min = branching.j_min();
            j_max = branching.j_max();
            branchings.push(branching);
        }

        Ok(Self {
            branchings,
            x0,
            dx,
            time_grid,
        })
    }

    /// Spatial step `dx` at column `i`.
    pub fn dx(&self, i: Size) -> Real {
        self.dx[i]
    }

    /// Underlying time grid.
    pub const fn time_grid(&self) -> &TimeGrid {
        &self.time_grid
    }

    /// Branchings per time step.
    pub fn branchings(&self) -> &[Branching] {
        &self.branchings
    }
}

impl Tree for TrinomialTree {
    fn columns(&self) -> Size {
        self.time_grid.len()
    }

    fn branches(&self) -> Size {
        3
    }

    fn size(&self, i: Size) -> Size {
        if i == 0 {
            1
        } else {
            self.branchings[i - 1].size()
        }
    }

    fn underlying(&self, i: Size, index: Size) -> Real {
        if i == 0 {
            self.x0
        } else {
            self.x0 + Real::from(self.branchings[i - 1].j_min() + index as Integer) * self.dx[i]
        }
    }

    fn descendant(&self, i: Size, index: Size, branch: Size) -> Size {
        self.branchings[i].descendant(index, branch)
    }

    fn probability(&self, i: Size, index: Size, branch: Size) -> Real {
        self.branchings[i].probability(index, branch)
    }
}
