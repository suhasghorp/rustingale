//! 1-D and multi-dimensional finite-difference meshers and grid layouts.
//!
//! Mirrors `fdm1dmesher.hpp`, `uniform1dmesher.hpp`, `predefined1dmesher.hpp`,
//! `concentrating1dmesher.{hpp,cpp}`, `exponentialjump1dmesher.{hpp,cpp}`,
//! `fdmmesher.hpp`, `fdmmeshercomposite.{hpp,cpp}`,
//! `fdmlinearoplayout.{hpp,cpp}`, and `fdmlinearopiterator.hpp`.

use crate::stochastic_process::StochasticProcess1D;
use rustingale_core::{
    Integer, QL_EPSILON, QlError, Real, Result, Size, Time, close, close_enough_n, ql_require,
};
use rustingale_math::Array;
use rustingale_math::distributions::{GammaFunction, InverseCumulativeNormal};
use rustingale_math::functions::incomplete_gamma_function;
use rustingale_math::integrals::{GaussLobattoIntegral, Integrator};
use rustingale_math::interpolations::LinearInterpolation;
use rustingale_math::ode::AdaptiveRungeKutta;
use rustingale_math::solvers1d::Brent;
use std::sync::Arc;

/// Interface for 1-D finite-difference coordinate grids (`QuantLib::Fdm1dMesher`).
pub trait Fdm1dMesher: Send + Sync {
    /// Number of grid points.
    fn size(&self) -> Size;

    /// Forward grid spacing $x_{i+1} - x_i$ (None/NaN at last point).
    fn dplus(&self, index: Size) -> Option<Real>;

    /// Backward grid spacing $x_i - x_{i-1}$ (None/NaN at first point).
    fn dminus(&self, index: Size) -> Option<Real>;

    /// Coordinate value at `index`.
    fn location(&self, index: Size) -> Real;

    /// All grid coordinate locations.
    fn locations(&self) -> &[Real];
}

/// Shared 1-D mesher storage.
#[derive(Debug, Clone, PartialEq)]
pub struct MesherData {
    locations: Vec<Real>,
    dplus: Vec<Option<Real>>,
    dminus: Vec<Option<Real>>,
}

impl MesherData {
    fn from_locations(locations: Vec<Real>) -> Result<Self> {
        let size = locations.len();
        ql_require!(size >= 2, "mesher requires at least 2 points (got {size})");
        let mut dplus = vec![None; size];
        let mut dminus = vec![None; size];
        for i in 0..(size - 1) {
            let dx = locations[i + 1] - locations[i];
            dplus[i] = Some(dx);
            dminus[i + 1] = Some(dx);
        }
        Ok(Self {
            locations,
            dplus,
            dminus,
        })
    }
}

/// Uniformly spaced 1-D finite-difference grid (`QuantLib::Uniform1dMesher`).
#[derive(Debug, Clone, PartialEq)]
pub struct Uniform1dMesher {
    data: MesherData,
}

impl Uniform1dMesher {
    /// Creates a uniform grid of `size` points in `[start, end]`.
    pub fn new(start: Real, end: Real, size: Size) -> Result<Self> {
        ql_require!(end > start, "end ({end}) must be > start ({start})");
        ql_require!(size >= 2, "Uniform1dMesher requires size >= 2");
        let dx = (end - start) / (size - 1) as Real;
        let locations: Vec<Real> = (0..size)
            .map(|i| {
                if i == size - 1 {
                    end
                } else {
                    start + i as Real * dx
                }
            })
            .collect();
        Ok(Self {
            data: MesherData::from_locations(locations)?,
        })
    }
}

impl Fdm1dMesher for Uniform1dMesher {
    fn size(&self) -> Size {
        self.data.locations.len()
    }
    fn dplus(&self, index: Size) -> Option<Real> {
        self.data.dplus[index]
    }
    fn dminus(&self, index: Size) -> Option<Real> {
        self.data.dminus[index]
    }
    fn location(&self, index: Size) -> Real {
        self.data.locations[index]
    }
    fn locations(&self) -> &[Real] {
        &self.data.locations
    }
}

/// 1-D mesher initialized from an explicit slice of sorted coordinates (`QuantLib::Predefined1dMesher`).
#[derive(Debug, Clone, PartialEq)]
pub struct Predefined1dMesher {
    data: MesherData,
}

impl Predefined1dMesher {
    /// Constructs a predefined 1-D mesher from `x`.
    ///
    /// # Errors
    /// Returns an error if `x` has fewer than 2 points, contains non-finite values,
    /// or is not in non-decreasing order.
    pub fn new(x: &[Real]) -> Result<Self> {
        for &v in x {
            ql_require!(
                v.is_finite(),
                "Predefined1dMesher requires finite grid locations (got {v})"
            );
        }
        for w in x.windows(2) {
            ql_require!(
                w[1] >= w[0],
                "Predefined1dMesher requires non-decreasing locations ({} < {})",
                w[1],
                w[0]
            );
        }
        Ok(Self {
            data: MesherData::from_locations(x.to_vec())?,
        })
    }
}

impl Fdm1dMesher for Predefined1dMesher {
    fn size(&self) -> Size {
        self.data.locations.len()
    }
    fn dplus(&self, index: Size) -> Option<Real> {
        self.data.dplus[index]
    }
    fn dminus(&self, index: Size) -> Option<Real> {
        self.data.dminus[index]
    }
    fn location(&self, index: Size) -> Real {
        self.data.locations[index]
    }
    fn locations(&self) -> &[Real] {
        &self.data.locations
    }
}

/// Two 1-D meshers joined end to end (`QuantLib::Glued1dMesher`), so that
/// each side can have its own spacing.
#[derive(Debug, Clone, PartialEq)]
pub struct Glued1dMesher {
    data: MesherData,
}

impl Glued1dMesher {
    /// Joins `left` and `right`. If `left` ends where `right` starts, that
    /// point appears once.
    ///
    /// # Errors
    /// Returns an error if `left` ends after `right` starts, or one of them
    /// has no points.
    pub fn new(left: &dyn Fdm1dMesher, right: &dyn Fdm1dMesher) -> Result<Self> {
        let (left, right) = (left.locations(), right.locations());
        let (Some(&end), Some(&start)) = (left.last(), right.first()) else {
            return Err(QlError::InvalidArgument(
                "the meshers to glue must have points".to_owned(),
            ));
        };
        ql_require!(
            end <= start,
            "the left mesher's last point ({end}) may not be greater than the right mesher's \
             first point ({start})"
        );
        let skipped = usize::from(close(end, start));
        let locations = left.iter().chain(&right[skipped..]).copied().collect();
        Ok(Self {
            data: MesherData::from_locations(locations)?,
        })
    }
}

impl Fdm1dMesher for Glued1dMesher {
    fn size(&self) -> Size {
        self.data.locations.len()
    }
    fn dplus(&self, index: Size) -> Option<Real> {
        self.data.dplus[index]
    }
    fn dminus(&self, index: Size) -> Option<Real> {
        self.data.dminus[index]
    }
    fn location(&self, index: Size) -> Real {
        self.data.locations[index]
    }
    fn locations(&self) -> &[Real] {
        &self.data.locations
    }
}

/// 1-D mesher placed on the quantiles of a 1-D process, averaged over time
/// (`QuantLib::FdmSimpleProcess1dMesher`).
///
/// For each of `t_avg_steps` times `t` up to `maturity` the points are the
/// process's values at `t` for evenly spaced probabilities in
/// `[eps, 1 - eps]`, the end points widened to include `x0` and
/// `mandatory_point` (default `x0`); the mesher is their average.
///
/// # Errors
/// Returns an error if `size < 2` or `t_avg_steps` is 0.
pub fn fdm_simple_process_1d_mesher(
    size: Size,
    process: &dyn StochasticProcess1D,
    maturity: Time,
    t_avg_steps: Size,
    eps: Real,
    mandatory_point: Option<Real>,
) -> Result<Predefined1dMesher> {
    ql_require!(size >= 2, "mesher requires at least 2 points (got {size})");
    ql_require!(t_avg_steps > 0, "at least one averaging step required");
    let inv = InverseCumulativeNormal::default();
    let x0 = process.x0();
    let mp = mandatory_point.unwrap_or(x0);
    let dp = (1.0 - 2.0 * eps) / (size - 1) as Real;
    let mut locations = vec![0.0; size];
    for l in 1..=t_avg_steps {
        let t = (maturity * l as Real) / t_avg_steps as Real;
        let at = |p: Real| process.evolve(0.0, x0, t, inv.value(p));
        locations[0] += mp.min(x0).min(at(eps));
        let mut p = eps;
        for location in &mut locations[1..size - 1] {
            p += dp;
            *location += at(p);
        }
        locations[size - 1] += mp.max(x0).max(at(1.0 - eps));
    }
    for location in &mut locations {
        *location /= t_avg_steps as Real;
    }
    Predefined1dMesher::new(&locations)
}

/// Non-uniform 1-D grid concentrating points around one or more critical points
/// (`QuantLib::Concentrating1dMesher`).
#[derive(Debug, Clone, PartialEq)]
pub struct Concentrating1dMesher {
    data: MesherData,
}

impl Concentrating1dMesher {
    /// Creates a 1-D grid concentrating around an optional `(c_point, density)` pair.
    pub fn single_point(
        start: Real,
        end: Real,
        size: Size,
        c_point: Option<(Real, Real)>,
        require_c_point: bool,
    ) -> Result<Self> {
        ql_require!(end > start, "end must be larger than start");
        ql_require!(size >= 2, "Concentrating1dMesher requires size >= 2");
        if require_c_point {
            ql_require!(
                c_point.is_some(),
                "cPoint is required in grid but not given"
            );
        }

        let dx = 1.0 / (size - 1) as Real;
        let mut locations = vec![0.0_f64; size];
        locations[0] = start;
        locations[size - 1] = end;

        if let Some((cp, raw_density)) = c_point {
            ql_require!(
                cp >= start && cp <= end,
                "cPoint ({cp}) must be between start ({start}) and end ({end})"
            );
            let density = raw_density * (end - start);
            ql_require!(density > 0.0, "density > 0 required");

            let c1 = ((start - cp) / density).asinh();
            let c2 = ((end - cp) / density).asinh();

            let transform = if require_c_point {
                let mut u = vec![0.0];
                let mut z = vec![0.0];
                if !rustingale_core::close(cp, start) && !rustingale_core::close(cp, end) {
                    let z0 = -c1 / (c2 - c1);
                    let rounded = (z0 * (size - 1) as Real).round() as Integer;
                    let u0 = Real::from(rounded.clamp(1, size as Integer - 2)) / (size - 1) as Real;
                    u.push(u0);
                    z.push(z0);
                }
                u.push(1.0);
                z.push(1.0);
                Some(LinearInterpolation::new(u, z)?)
            } else {
                None
            };

            for (i, loc) in locations.iter_mut().enumerate().take(size - 1).skip(1) {
                let li = match &transform {
                    Some(interp) => interp.value(i as Real * dx)?,
                    None => i as Real * dx,
                };
                *loc = cp + density * (c1 * (1.0 - li) + c2 * li).sinh();
            }
        } else {
            for (i, loc) in locations.iter_mut().enumerate().take(size - 1).skip(1) {
                *loc = start + i as Real * dx * (end - start);
            }
        }

        Ok(Self {
            data: MesherData::from_locations(locations)?,
        })
    }

    /// Creates a 1-D grid concentrating around multiple `(point, density, required)` triples.
    pub fn multi_point(
        start: Real,
        end: Real,
        size: Size,
        c_points: &[(Real, Real, bool)],
        tol: Real,
    ) -> Result<Self> {
        ql_require!(end > start, "end must be larger than start");
        ql_require!(size >= 2, "Concentrating1dMesher requires size >= 2");
        if c_points.is_empty() {
            return Self::single_point(start, end, size, None, false);
        }

        let mut points = Vec::with_capacity(c_points.len());
        let mut betas = Vec::with_capacity(c_points.len());
        for &(pt, dens, _) in c_points {
            points.push(pt);
            let b = dens * (end - start);
            betas.push(b * b);
        }

        let mut a_init = 0.0;
        for (&pt, &beta) in points.iter().zip(betas.iter()) {
            let c1 = ((start - pt) / beta).asinh();
            let c2 = ((end - pt) / beta).asinh();
            a_init += (c2 - c1) / points.len() as Real;
        }

        let rk = AdaptiveRungeKutta::new(tol, 1e-6, 1e-6);
        let solve_ode = |a: Real, y0: Real, x0: Real, x1: Real| -> Result<Real> {
            rk.integrate_1d(
                |_x, y| {
                    let s: Real = points
                        .iter()
                        .zip(betas.iter())
                        .map(|(&pt, &beta)| {
                            let d = y - pt;
                            1.0 / (beta + d * d)
                        })
                        .sum();
                    a / s.sqrt()
                },
                y0,
                x0,
                x1,
            )
        };

        let mut brent = Brent::default();
        brent.set_max_evaluations(10_000);
        let a = brent.solve_with_step(
            |x| solve_ode(x, start, 0.0, 1.0).unwrap_or(f64::NAN) - end,
            tol,
            a_init,
            0.1 * a_init.abs().max(1e-4),
        )?;

        let mut x_grid = Vec::with_capacity(size);
        let mut y_grid = Vec::with_capacity(size);
        let dx = 1.0 / (size - 1) as Real;
        x_grid.push(0.0);
        y_grid.push(start);
        for i in 1..size {
            let xi = i as Real * dx;
            let yi = solve_ode(a, y_grid[i - 1], x_grid[i - 1], xi)?;
            x_grid.push(xi);
            y_grid.push(yi);
        }
        let dy = y_grid[size - 1] - end;
        for (i, y_val) in y_grid.iter_mut().enumerate().take(size).skip(1) {
            *y_val -= i as Real * dx * dy;
        }

        let ode_sol = LinearInterpolation::new(x_grid.clone(), y_grid.clone())?;
        let mut w: Vec<(Real, Real)> = vec![(0.0, 0.0)];

        for &(pt, _, required) in c_points {
            if required && pt > start && pt < end {
                let j = y_grid.partition_point(|&v| v < pt).min(size - 1);
                let mut e_brent = Brent::default();
                e_brent.set_max_evaluations(10_000);
                let e = e_brent.solve_with_step(
                    |xv| {
                        ode_sol
                            .value_with_extrapolation(xv, true)
                            .unwrap_or(f64::NAN)
                            - pt
                    },
                    QL_EPSILON,
                    x_grid[j],
                    0.5 / size as Real,
                )?;
                w.push((x_grid[size - 2].min(x_grid[j]), e));
            }
        }
        w.push((1.0, 1.0));
        w.sort_by(|lhs, rhs| lhs.0.total_cmp(&rhs.0));
        w.dedup_by(|lhs, rhs| close_enough_n(lhs.0, rhs.0, 1000));

        let u_vec: Vec<Real> = w.iter().map(|p| p.0).collect();
        let z_vec: Vec<Real> = w.iter().map(|p| p.1).collect();
        let transform = LinearInterpolation::new(u_vec, z_vec)?;

        let mut locations = Vec::with_capacity(size);
        for i in 0..size {
            let t_val = transform.value(i as Real * dx)?;
            locations.push(ode_sol.value_with_extrapolation(t_val, true)?);
        }

        Ok(Self {
            data: MesherData::from_locations(locations)?,
        })
    }
}

impl Fdm1dMesher for Concentrating1dMesher {
    fn size(&self) -> Size {
        self.data.locations.len()
    }
    fn dplus(&self, index: Size) -> Option<Real> {
        self.data.dplus[index]
    }
    fn dminus(&self, index: Size) -> Option<Real> {
        self.data.dminus[index]
    }
    fn location(&self, index: Size) -> Real {
        self.data.locations[index]
    }
    fn locations(&self) -> &[Real] {
        &self.data.locations
    }
}

/// 1-D grid for exponential-jump processes (`QuantLib::ExponentialJump1dMesher`).
#[derive(Debug, Clone, PartialEq)]
pub struct ExponentialJump1dMesher {
    data: MesherData,
    beta: Real,
    jump_intensity: Real,
    eta: Real,
}

impl ExponentialJump1dMesher {
    /// Creates an exponential-jump 1-D mesher.
    pub fn new(
        steps: Size,
        beta: Real,
        jump_intensity: Real,
        eta: Real,
        eps: Real,
    ) -> Result<Self> {
        ql_require!(eps > 0.0 && eps < 1.0, "eps must be in (0, 1)");
        ql_require!(steps > 1, "minimum number of steps is two");
        let start = 0.0;
        let end = 1.0 - eps;
        let dx = (end - start) / (steps - 1) as Real;
        let scale = 1.0 / (1.0 - (-beta / jump_intensity).exp());
        let locations: Vec<Real> = (0..steps)
            .map(|i| {
                let p = start + i as Real * dx;
                scale * (-1.0 / eta * (1.0 - p).ln())
            })
            .collect();
        Ok(Self {
            data: MesherData::from_locations(locations)?,
            beta,
            jump_intensity,
            eta,
        })
    }

    /// Time-dependent jump size density $f(x, t)$.
    pub fn jump_size_density_at(&self, x: Real, t: Time) -> Result<Real> {
        let a = 1.0 - self.jump_intensity / self.beta;
        let norm = 1.0 - (-self.jump_intensity * t).exp();
        let gamma_val = GammaFunction.log_value(a)?.exp();
        let ig1 =
            incomplete_gamma_function(a, x * (self.beta * t).exp() * self.eta, 1e-13, 10_000)?;
        let ig2 = incomplete_gamma_function(a, x * self.eta, 1e-13, 10_000)?;
        Ok(self.jump_intensity * gamma_val / norm
            * (ig1 - ig2)
            * self.eta.powf(self.jump_intensity / self.beta)
            / (self.beta * x.powf(a)))
    }

    /// Stationary jump size density $f(x)$.
    pub fn jump_size_density(&self, x: Real) -> Result<Real> {
        let a = 1.0 - self.jump_intensity / self.beta;
        let gamma_val = GammaFunction
            .log_value(self.jump_intensity / self.beta)?
            .exp();
        Ok((-x * self.eta).exp() * x.powf(-a) * self.eta.powf(1.0 - a) / gamma_val)
    }

    /// Time-dependent jump size CDF $F(x, t)$.
    pub fn jump_size_distribution_at(&self, x: Real, t: Time) -> Result<Real> {
        let xmin = x.min(1.0e-100);
        let quad = GaussLobattoIntegral::with_defaults(1_000_000, 1e-12)?;
        quad.integrate(
            &|xv| self.jump_size_density_at(xv, t).unwrap_or(0.0),
            xmin,
            x.max(xmin),
        )
    }

    /// Stationary jump size CDF $F(x)$.
    pub fn jump_size_distribution(&self, x: Real) -> Result<Real> {
        let a = self.jump_intensity / self.beta;
        let xmin = x.min(QL_EPSILON);
        let gamma_val = GammaFunction.log_value(a)?.exp();
        let lower_eps = (xmin.powf(a) / a - xmin.powf(a + 1.0) / (a + 1.0)) / gamma_val;
        let quad = GaussLobattoIntegral::with_defaults(10_000, 1e-12)?;
        let integ = quad.integrate(
            &|xv| self.jump_size_density(xv).unwrap_or(0.0),
            xmin / self.eta,
            x.max(xmin / self.eta),
        )?;
        Ok(lower_eps + integ)
    }
}

impl Fdm1dMesher for ExponentialJump1dMesher {
    fn size(&self) -> Size {
        self.data.locations.len()
    }
    fn dplus(&self, index: Size) -> Option<Real> {
        self.data.dplus[index]
    }
    fn dminus(&self, index: Size) -> Option<Real> {
        self.data.dminus[index]
    }
    fn location(&self, index: Size) -> Real {
        self.data.locations[index]
    }
    fn locations(&self) -> &[Real] {
        &self.data.locations
    }
}

const INLINE_DIMS: usize = 4;

#[derive(Clone)]
enum SmallCoords {
    Inline {
        buf: [Size; INLINE_DIMS],
        len: usize,
    },
    Heap(Vec<Size>),
}

impl SmallCoords {
    #[inline]
    fn from_slice(slice: &[Size]) -> Self {
        if slice.len() <= INLINE_DIMS {
            let mut buf = [0; INLINE_DIMS];
            buf[..slice.len()].copy_from_slice(slice);
            Self::Inline {
                buf,
                len: slice.len(),
            }
        } else {
            Self::Heap(slice.to_vec())
        }
    }

    #[inline]
    fn from_vec(v: Vec<Size>) -> Self {
        if v.len() <= INLINE_DIMS {
            Self::from_slice(&v)
        } else {
            Self::Heap(v)
        }
    }

    #[inline]
    fn zeros(len: usize) -> Self {
        if len <= INLINE_DIMS {
            Self::Inline {
                buf: [0; INLINE_DIMS],
                len,
            }
        } else {
            Self::Heap(vec![0; len])
        }
    }

    #[inline]
    fn as_slice(&self) -> &[Size] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [Size] {
        match self {
            Self::Inline { buf, len } => &mut buf[..*len],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }
}

impl std::fmt::Debug for SmallCoords {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(f)
    }
}

impl PartialEq for SmallCoords {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for SmallCoords {}

/// Multi-dimensional finite-difference grid iterator (`QuantLib::FdmLinearOpIterator`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FdmLinearOpIterator {
    index: Size,
    total: Size,
    dim: SmallCoords,
    coordinates: SmallCoords,
}

impl FdmLinearOpIterator {
    /// Creates an iterator starting at linear index `0` over dimensions `dim`.
    pub fn new(dim: Vec<Size>) -> Self {
        let total = if dim.is_empty() {
            0
        } else {
            dim.iter().product()
        };
        let coordinates = SmallCoords::zeros(dim.len());
        Self {
            index: 0,
            total,
            dim: SmallCoords::from_vec(dim),
            coordinates,
        }
    }

    /// Creates an iterator starting at linear index `0` without taking ownership of a `Vec`.
    pub(crate) fn from_dim_slice(dim: &[Size]) -> Self {
        let total = if dim.is_empty() {
            0
        } else {
            dim.iter().product()
        };
        Self {
            index: 0,
            total,
            dim: SmallCoords::from_slice(dim),
            coordinates: SmallCoords::zeros(dim.len()),
        }
    }

    /// Creates an iterator positioned at explicit `(dim, coordinates, index)`.
    pub fn with_coordinates(dim: Vec<Size>, coordinates: Vec<Size>, index: Size) -> Self {
        let total = if dim.is_empty() {
            0
        } else {
            dim.iter().product()
        };
        Self {
            index,
            total,
            dim: SmallCoords::from_vec(dim),
            coordinates: SmallCoords::from_vec(coordinates),
        }
    }

    fn with_small_coords(dim: SmallCoords, coordinates: SmallCoords, index: Size) -> Self {
        let total = if dim.is_empty() {
            0
        } else {
            dim.as_slice().iter().product()
        };
        Self {
            index,
            total,
            dim,
            coordinates,
        }
    }

    /// Linear array index.
    pub const fn index(&self) -> Size {
        self.index
    }

    /// Grid coordinates across all dimensions.
    pub fn coordinates(&self) -> &[Size] {
        self.coordinates.as_slice()
    }

    /// Advances the cursor in place to the next grid point, returning `false` when finished.
    ///
    /// Unlike calling [`Iterator::next`], this performs zero heap allocations.
    pub fn advance(&mut self) -> bool {
        self.index += 1;
        if self.index >= self.total || self.dim.is_empty() {
            return false;
        }
        for (coord, &d) in self
            .coordinates
            .as_mut_slice()
            .iter_mut()
            .zip(self.dim.as_slice().iter())
        {
            *coord += 1;
            if *coord == d {
                *coord = 0;
            } else {
                break;
            }
        }
        true
    }
}

impl Iterator for FdmLinearOpIterator {
    type Item = Self;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.total || self.dim.is_empty() {
            return None;
        }
        let current = self.clone();
        let _ = self.advance();
        Some(current)
    }
}

/// Memory layout of an $N$-dimensional finite-difference operator (`QuantLib::FdmLinearOpLayout`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FdmLinearOpLayout {
    size: Size,
    dim: Vec<Size>,
    spacing: Vec<Size>,
}

impl FdmLinearOpLayout {
    /// Constructs a column-major (first dimension stride 1) layout for `dim`.
    pub fn new(dim: Vec<Size>) -> Result<Self> {
        ql_require!(!dim.is_empty(), "FdmLinearOpLayout requires dim.len() >= 1");
        let mut spacing = vec![1_usize; dim.len()];
        for i in 1..dim.len() {
            spacing[i] = spacing[i - 1] * dim[i - 1];
        }
        let size = spacing[dim.len() - 1] * dim[dim.len() - 1];
        Ok(Self { size, dim, spacing })
    }

    /// Dimension sizes along each axis.
    pub fn dim(&self) -> &[Size] {
        &self.dim
    }

    /// Linear index strides along each axis.
    pub fn spacing(&self) -> &[Size] {
        &self.spacing
    }

    /// Total number of grid points.
    pub const fn size(&self) -> Size {
        self.size
    }

    /// Converts grid `coordinates` to linear index.
    pub fn index(&self, coordinates: &[Size]) -> Size {
        coordinates
            .iter()
            .zip(self.spacing.iter())
            .map(|(&c, &s)| c * s)
            .sum()
    }

    /// Iterates over all points in the layout.
    pub fn iter(&self) -> FdmLinearOpIterator {
        FdmLinearOpIterator::from_dim_slice(&self.dim)
    }

    /// Visits every grid point in-place without cloning per-point coordinate vectors.
    pub fn for_each_point(&self, mut f: impl FnMut(&FdmLinearOpIterator)) {
        if self.size == 0 || self.dim.is_empty() {
            return;
        }
        let mut iter = self.iter();
        loop {
            f(&iter);
            if !iter.advance() {
                break;
            }
        }
    }

    /// Fallibly visits every grid point in-place without cloning per-point coordinate vectors.
    ///
    /// # Errors
    /// Propagates the first error returned by `f`.
    pub fn try_for_each_point(
        &self,
        mut f: impl FnMut(&FdmLinearOpIterator) -> Result<()>,
    ) -> Result<()> {
        if self.size == 0 || self.dim.is_empty() {
            return Ok(());
        }
        let mut iter = self.iter();
        loop {
            f(&iter)?;
            if !iter.advance() {
                break;
            }
        }
        Ok(())
    }

    /// Neighbour index along direction `i` with signed step `offset` (reflected at boundaries).
    pub fn neighbourhood(&self, iterator: &FdmLinearOpIterator, i: Size, offset: Integer) -> Size {
        let cur = iterator.coordinates.as_slice()[i];
        let my_index = iterator.index - cur * self.spacing[i];
        let mut coor_offset = cur as Integer + offset;
        if coor_offset < 0 {
            coor_offset = -coor_offset;
        } else if coor_offset as Size >= self.dim[i] {
            coor_offset = 2 * (self.dim[i] as Integer - 1) - coor_offset;
        }
        my_index + coor_offset as Size * self.spacing[i]
    }

    /// Neighbour index simultaneously displaced along `(i1, offset1)` and `(i2, offset2)`.
    pub fn neighbourhood_2d(
        &self,
        iterator: &FdmLinearOpIterator,
        i1: Size,
        offset1: Integer,
        i2: Size,
        offset2: Integer,
    ) -> Size {
        let coords = iterator.coordinates.as_slice();
        let c1 = coords[i1];
        let c2 = coords[i2];
        let my_index = iterator.index - c1 * self.spacing[i1] - c2 * self.spacing[i2];

        let mut o1 = c1 as Integer + offset1;
        if o1 < 0 {
            o1 = -o1;
        } else if o1 as Size >= self.dim[i1] {
            o1 = 2 * (self.dim[i1] as Integer - 1) - o1;
        }

        let mut o2 = c2 as Integer + offset2;
        if o2 < 0 {
            o2 = -o2;
        } else if o2 as Size >= self.dim[i2] {
            o2 = 2 * (self.dim[i2] as Integer - 1) - o2;
        }

        my_index + o1 as Size * self.spacing[i1] + o2 as Size * self.spacing[i2]
    }

    /// Iterator positioned at the reflected neighbour along direction `i`.
    pub fn iter_neighbourhood(
        &self,
        iterator: &FdmLinearOpIterator,
        i: Size,
        offset: Integer,
    ) -> FdmLinearOpIterator {
        let mut coordinates = iterator.coordinates.clone();
        let coords_mut = coordinates.as_mut_slice();
        let mut coor_offset = coords_mut[i] as Integer + offset;
        if coor_offset < 0 {
            coor_offset = -coor_offset;
        } else if coor_offset as Size >= self.dim[i] {
            coor_offset = 2 * (self.dim[i] as Integer - 1) - coor_offset;
        }
        coords_mut[i] = coor_offset as Size;
        let idx = self.index(coords_mut);
        FdmLinearOpIterator::with_small_coords(SmallCoords::from_slice(&self.dim), coordinates, idx)
    }
}

impl IntoIterator for &FdmLinearOpLayout {
    type Item = FdmLinearOpIterator;
    type IntoIter = FdmLinearOpIterator;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Multi-dimensional finite-difference mesher interface (`QuantLib::FdmMesher`).
pub trait FdmMesher: Send + Sync {
    /// Grid layout.
    fn layout(&self) -> &FdmLinearOpLayout;

    /// Forward spacing along `direction` at `iter` (or `None` on upper boundary).
    fn dplus(&self, iter: &FdmLinearOpIterator, direction: Size) -> Option<Real>;

    /// Backward spacing along `direction` at `iter` (or `None` on lower boundary).
    fn dminus(&self, iter: &FdmLinearOpIterator, direction: Size) -> Option<Real>;

    /// Coordinate value along `direction` at `iter`.
    fn location(&self, iter: &FdmLinearOpIterator, direction: Size) -> Real;

    /// Coordinate array along `direction` ordered by `layout().index()`.
    fn locations(&self, direction: Size) -> Array;
}

/// Composite tensor-product mesher combining 1-D meshers (`QuantLib::FdmMesherComposite`).
#[derive(Clone)]
pub struct FdmMesherComposite {
    layout: FdmLinearOpLayout,
    meshers: Vec<Arc<dyn Fdm1dMesher>>,
}

impl std::fmt::Debug for FdmMesherComposite {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmMesherComposite")
            .field("layout", &self.layout)
            .field("dimensions", &self.meshers.len())
            .finish_non_exhaustive()
    }
}

impl FdmMesherComposite {
    /// Builds a composite mesher from a slice of 1-D meshers.
    pub fn new(meshers: Vec<Arc<dyn Fdm1dMesher>>) -> Result<Self> {
        let dim: Vec<Size> = meshers.iter().map(|m| m.size()).collect();
        let layout = FdmLinearOpLayout::new(dim)?;
        Ok(Self { layout, meshers })
    }

    /// Convenience constructor for a 1-D composite mesher.
    pub fn from_1d(m1: Arc<dyn Fdm1dMesher>) -> Result<Self> {
        Self::new(vec![m1])
    }

    /// Convenience constructor for a 2-D composite mesher.
    pub fn from_2d(m1: Arc<dyn Fdm1dMesher>, m2: Arc<dyn Fdm1dMesher>) -> Result<Self> {
        Self::new(vec![m1, m2])
    }

    /// Convenience constructor for a 3-D composite mesher.
    pub fn from_3d(
        m1: Arc<dyn Fdm1dMesher>,
        m2: Arc<dyn Fdm1dMesher>,
        m3: Arc<dyn Fdm1dMesher>,
    ) -> Result<Self> {
        Self::new(vec![m1, m2, m3])
    }

    /// Builds a composite mesher with explicit `layout`.
    pub fn with_layout(
        layout: FdmLinearOpLayout,
        meshers: Vec<Arc<dyn Fdm1dMesher>>,
    ) -> Result<Self> {
        if meshers.len() != layout.dim().len() {
            return Err(QlError::InvalidArgument(
                "number of 1d meshers does not match layout dimension".to_string(),
            ));
        }
        for (i, (m, &d)) in meshers.iter().zip(layout.dim().iter()).enumerate() {
            ql_require!(
                m.size() == d,
                "size of 1d mesher {i} ({}) does not fit layout ({d})",
                m.size()
            );
        }
        Ok(Self { layout, meshers })
    }

    /// Underlying 1-D meshers.
    pub fn meshers(&self) -> &[Arc<dyn Fdm1dMesher>] {
        &self.meshers
    }
}

impl FdmMesher for FdmMesherComposite {
    fn layout(&self) -> &FdmLinearOpLayout {
        &self.layout
    }
    fn dplus(&self, iter: &FdmLinearOpIterator, direction: Size) -> Option<Real> {
        self.meshers[direction].dplus(iter.coordinates()[direction])
    }
    fn dminus(&self, iter: &FdmLinearOpIterator, direction: Size) -> Option<Real> {
        self.meshers[direction].dminus(iter.coordinates()[direction])
    }
    fn location(&self, iter: &FdmLinearOpIterator, direction: Size) -> Real {
        self.meshers[direction].location(iter.coordinates()[direction])
    }
    fn locations(&self, direction: Size) -> Array {
        let mut ret = Array::new(self.layout.size());
        let locs = self.meshers[direction].locations();
        self.layout.for_each_point(|iter| {
            ret[iter.index()] = locs[iter.coordinates()[direction]];
        });
        ret
    }
}

/// Convenience composite mesher built from `(start, end)` bounds per dimension
/// (`QuantLib::UniformGridMesher`).
///
/// As in C++, `dplus` and `dminus` give the grid spacing at every point, boundaries
/// included.
#[derive(Debug, Clone)]
pub struct UniformGridMesher {
    inner: FdmMesherComposite,
    dx: Vec<Real>,
}

impl UniformGridMesher {
    /// Creates a uniform tensor-product mesher matching `layout` and `boundaries`.
    pub fn new(layout: FdmLinearOpLayout, boundaries: &[(Real, Real)]) -> Result<Self> {
        ql_require!(
            layout.dim().len() == boundaries.len(),
            "inconsistent boundaries length ({}) vs layout dim ({})",
            boundaries.len(),
            layout.dim().len()
        );
        let mut meshers: Vec<Arc<dyn Fdm1dMesher>> = Vec::with_capacity(boundaries.len());
        let mut dx = Vec::with_capacity(boundaries.len());
        for (&dim, &(start, end)) in layout.dim().iter().zip(boundaries.iter()) {
            meshers.push(Arc::new(Uniform1dMesher::new(start, end, dim)?));
            dx.push((end - start) / (dim - 1) as Real);
        }
        Ok(Self {
            inner: FdmMesherComposite::with_layout(layout, meshers)?,
            dx,
        })
    }
}

impl FdmMesher for UniformGridMesher {
    fn layout(&self) -> &FdmLinearOpLayout {
        self.inner.layout()
    }
    fn dplus(&self, _iter: &FdmLinearOpIterator, direction: Size) -> Option<Real> {
        Some(self.dx[direction])
    }
    fn dminus(&self, _iter: &FdmLinearOpIterator, direction: Size) -> Option<Real> {
        Some(self.dx[direction])
    }
    fn location(&self, iter: &FdmLinearOpIterator, direction: Size) -> Real {
        self.inner.location(iter, direction)
    }
    fn locations(&self, direction: Size) -> Array {
        self.inner.locations(direction)
    }
}

/// Computes the discrete trapezoidal integral over a 1-D slice along `direction`
/// of an `FdmMesher` (`QuantLib::FdmMesherIntegral`).
///
/// # Errors
/// Returns an error if `direction` is out of bounds or `f.len()` does not match `layout.dim()[direction]`.
pub fn fdm_mesher_integral(mesher: &dyn FdmMesher, direction: Size, f: &Array) -> Result<Real> {
    let layout = mesher.layout();
    ql_require!(
        direction < layout.dim().len(),
        "direction {direction} out of range for dimension {}",
        layout.dim().len()
    );
    let dim_len = layout.dim()[direction];
    ql_require!(
        f.len() == dim_len,
        "FdmMesherIntegral requires matching vector length ({} != {dim_len})",
        f.len()
    );
    if f.len() < 2 {
        return Ok(0.0);
    }
    let locs = mesher.locations(direction);
    let stride = layout.spacing()[direction];
    let mut sum = 0.0;
    for i in 1..f.len() {
        sum += f64::midpoint(f[i], f[i - 1]) * (locs[i * stride] - locs[(i - 1) * stride]);
    }
    Ok(sum)
}
