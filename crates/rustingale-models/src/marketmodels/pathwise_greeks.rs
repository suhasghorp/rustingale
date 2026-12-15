//! Building blocks of pathwise vegas
//! (`ql/models/marketmodels/pathwisegreeks/ratepseudorootjacobian.{hpp,cpp}` and
//! `swaptionpseudojacobian.{hpp,cpp}`).

use rustingale_core::{OptionType, Rate, Real, Result, Size, Spread, Time, ql_require};
use rustingale_math::Matrix;
use rustingale_math::solvers1d::Brent;
use rustingale_termstructures::black_formula::{black_formula, black_formula_vol_derivative};

use super::curve_state::{CurveState, LmmCurveState};
use super::drift_computation::LmmDriftCalculator;
use super::market_model::MarketModel;
use super::swap_forward_mappings::coterminal_swap_zed_matrix;

fn check_jacobian_inputs(
    pseudo_root: &Matrix,
    taus: &[Time],
    displacements: &[Spread],
    pseudo_bumps: &[Matrix],
) -> Result<()> {
    let n = taus.len();
    ql_require!(pseudo_root.rows() == n, "pseudoRoot_.rows()<> taus.size()");
    ql_require!(
        displacements.len() == n,
        "displacements_.size()<> taus.size()"
    );
    for (i, bump) in pseudo_bumps.iter().enumerate() {
        ql_require!(
            bump.rows() == n,
            "pseudoBumps[i].rows()<> taus.size() with i ={i}"
        );
        ql_require!(
            bump.columns() == pseudo_root.columns(),
            "pseudoBumps[i].columns()<> factors with i = {i}"
        );
    }
    Ok(())
}

fn check_bump_matrix(b: &Matrix, bumps: Size, rates: Size) -> Result<()> {
    ql_require!(
        b.rows() == bumps && b.columns() == rates,
        "B must be {bumps} x {rates}, not {} x {}",
        b.rows(),
        b.columns()
    );
    Ok(())
}

/// Change in each rate over one Euler step when the pseudo-root is moved by each bump,
/// by full revaluation (`QuantLib::RatePseudoRootJacobianNumerical`); a test oracle for
/// [`RatePseudoRootJacobian`].
#[derive(Debug)]
pub struct RatePseudoRootJacobianNumerical {
    alive_index: Size,
    displacements: Vec<Spread>,
    pseudo_bumped: Vec<Matrix>,
    drift_computers: Vec<LmmDriftCalculator>,
    drifts: Vec<Real>,
}

impl RatePseudoRootJacobianNumerical {
    /// Creates the Jacobian for one step.
    ///
    /// # Errors
    /// Returns an error on inconsistent dimensions.
    pub fn new(
        pseudo_root: &Matrix,
        alive_index: Size,
        numeraire: Size,
        taus: &[Time],
        pseudo_bumps: &[Matrix],
        displacements: &[Spread],
    ) -> Result<Self> {
        check_jacobian_inputs(pseudo_root, taus, displacements, pseudo_bumps)?;
        let pseudo_bumped: Vec<Matrix> = pseudo_bumps
            .iter()
            .map(|b| {
                Matrix::from_fn(pseudo_root.rows(), pseudo_root.columns(), |r, c| {
                    pseudo_root[(r, c)] + b[(r, c)]
                })
            })
            .collect();
        let drift_computers = pseudo_bumped
            .iter()
            .map(|p| LmmDriftCalculator::new(p, displacements, taus, numeraire, alive_index))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            alive_index,
            displacements: displacements.to_vec(),
            pseudo_bumped,
            drift_computers,
            drifts: vec![0.0; taus.len()],
        })
    }

    /// Fills `b[(bump, rate)]` with the bumped minus the actual new rate.
    ///
    /// # Errors
    /// Returns an error if `b` is not bumps × rates.
    pub fn get_bumps(
        &mut self,
        old_rates: &[Rate],
        _discount_ratios: &[Real],
        new_rates: &[Rate],
        gaussians: &[Real],
        b: &mut Matrix,
    ) -> Result<()> {
        let n = self.displacements.len();
        check_bump_matrix(b, self.pseudo_bumped.len(), n)?;
        for (i, (pseudo, drifts)) in self
            .pseudo_bumped
            .iter()
            .zip(&mut self.drift_computers)
            .enumerate()
        {
            drifts.compute_from_forwards(old_rates, &mut self.drifts);
            for j in 0..self.alive_index {
                b[(i, j)] = 0.0;
            }
            for j in self.alive_index..n {
                let d = self.displacements[j];
                let mut log_rate = (old_rates[j] + d).ln() + self.drifts[j];
                for (k, &z) in gaussians.iter().enumerate().take(pseudo.columns()) {
                    let a = pseudo[(j, k)];
                    log_rate += -0.5 * a * a + a * z;
                }
                b[(i, j)] = log_rate.exp() - d - new_rates[j];
            }
        }
        Ok(())
    }
}

/// Shared state of the analytic rate/pseudo-root Jacobians: the `e` matrix and the
/// discounted displaced rates of one step.
#[derive(Debug, Clone)]
struct JacobianCore {
    pseudo_root: Matrix,
    alive_index: Size,
    taus: Vec<Time>,
    displacements: Vec<Spread>,
    e: Matrix,
    ratios: Vec<Real>,
    ratio_taus: Vec<Real>,
}

impl JacobianCore {
    fn new(
        pseudo_root: &Matrix,
        alive_index: Size,
        numeraire: Size,
        taus: &[Time],
        displacements: &[Spread],
        pseudo_bumps: &[Matrix],
    ) -> Result<Self> {
        ql_require!(
            alive_index == numeraire,
            "we can do only do discretely compounding MM acount so aliveIndex must equal numeraire"
        );
        check_jacobian_inputs(pseudo_root, taus, displacements, pseudo_bumps)?;
        Ok(Self {
            pseudo_root: pseudo_root.clone(),
            alive_index,
            taus: taus.to_vec(),
            displacements: displacements.to_vec(),
            e: Matrix::zeros(pseudo_root.rows(), pseudo_root.columns()),
            ratios: vec![0.0; taus.len()],
            ratio_taus: vec![0.0; taus.len()],
        })
    }

    /// Writes into `derivative(j, k, f)` the derivative of new rate `j` in pseudo-root
    /// element `(k, f)` for the alive rates; the rest is left untouched.
    fn derivatives(
        &mut self,
        old_rates: &[Rate],
        discount_ratios: &[Real],
        new_rates: &[Rate],
        gaussians: &[Real],
        derivative: impl FnMut(Size, Size, Size, Real),
    ) {
        self.derivatives_inner::<true>(
            old_rates,
            discount_ratios,
            new_rates,
            gaussians,
            derivative,
        );
    }

    fn derivatives_inner<const WRITE_ZEROS: bool>(
        &mut self,
        old_rates: &[Rate],
        discount_ratios: &[Real],
        new_rates: &[Rate],
        gaussians: &[Real],
        mut derivative: impl FnMut(Size, Size, Size, Real),
    ) {
        let n = self.taus.len();
        let alive = self.alive_index;
        let a = &self.pseudo_root;
        for j in alive..n {
            let ratio = (old_rates[j] + self.displacements[j]) * discount_ratios[j + 1];
            self.ratios[j] = ratio;
            self.ratio_taus[j] = ratio * self.taus[j];
        }
        for f in 0..a.columns() {
            self.e[(alive, f)] = 0.0;
            for j in alive + 1..n {
                self.e[(j, f)] = self.e[(j - 1, f)] + self.ratios[j - 1] * a[(j - 1, f)];
            }
        }
        for f in 0..a.columns() {
            for j in alive..n {
                let a_jf = a[(j, f)];
                let scale_jf = new_rates[j] * a_jf;
                // As in QuantLib, the off-diagonal terms use the undisplaced new rate.
                for (offset, &rt) in self.ratio_taus[alive..j].iter().enumerate() {
                    derivative(j, alive + offset, f, scale_jf * rt);
                }
                let diagonal = (2.0 * self.ratio_taus[j] * a_jf - a_jf
                    + self.e[(j, f)] * self.taus[j]
                    + gaussians[f])
                    * (new_rates[j] + self.displacements[j]);
                derivative(j, j, f, diagonal);
                if WRITE_ZEROS {
                    for k in j + 1..n {
                        derivative(j, k, f, 0.0);
                    }
                }
            }
        }
    }
}

/// Analytic derivative of each rate after one Euler step along each pseudo-root bump
/// (`QuantLib::RatePseudoRootJacobian`); requires the discretely compounding money-market
/// numeraire.
#[derive(Debug, Clone)]
pub struct RatePseudoRootJacobian {
    core: JacobianCore,
    pseudo_bumps: Vec<Matrix>,
    all_derivatives: Vec<Matrix>,
}

impl RatePseudoRootJacobian {
    /// Creates the Jacobian for one step.
    ///
    /// # Errors
    /// Returns an error on inconsistent dimensions or `alive_index != numeraire`.
    pub fn new(
        pseudo_root: &Matrix,
        alive_index: Size,
        numeraire: Size,
        taus: &[Time],
        pseudo_bumps: &[Matrix],
        displacements: &[Spread],
    ) -> Result<Self> {
        let core = JacobianCore::new(
            pseudo_root,
            alive_index,
            numeraire,
            taus,
            displacements,
            pseudo_bumps,
        )?;
        let n = taus.len();
        Ok(Self {
            core,
            pseudo_bumps: pseudo_bumps.to_vec(),
            all_derivatives: vec![Matrix::zeros(n, pseudo_root.columns()); n],
        })
    }

    /// Fills `b[(bump, rate)]` with the directional derivative of each new rate along
    /// each bump; `discount_ratios[i + 1]` is the one-period discount factor of rate `i`.
    ///
    /// # Errors
    /// Returns an error if `b` is not bumps × rates.
    pub fn get_bumps(
        &mut self,
        old_rates: &[Rate],
        discount_ratios: &[Real],
        new_rates: &[Rate],
        gaussians: &[Real],
        b: &mut Matrix,
    ) -> Result<()> {
        let n = self.core.taus.len();
        check_bump_matrix(b, self.pseudo_bumps.len(), n)?;
        let all = &mut self.all_derivatives;
        self.core.derivatives(
            old_rates,
            discount_ratios,
            new_rates,
            gaussians,
            |j, k, f, x| {
                all[j][(k, f)] = x;
            },
        );
        let alive = self.core.alive_index;
        let factors = self.core.pseudo_root.columns();
        for (i, bump) in self.pseudo_bumps.iter().enumerate() {
            for j in 0..alive {
                b[(i, j)] = 0.0;
            }
            for j in alive..n {
                let mut sum = 0.0;
                for k in alive..n {
                    for f in 0..factors {
                        sum += bump[(k, f)] * all[j][(k, f)];
                    }
                }
                b[(i, j)] = sum;
            }
        }
        Ok(())
    }
}

/// Analytic derivative of each rate after one Euler step in every pseudo-root element
/// (`QuantLib::RatePseudoRootJacobianAllElements`).
#[derive(Debug, Clone)]
pub struct RatePseudoRootJacobianAllElements {
    core: JacobianCore,
}

impl RatePseudoRootJacobianAllElements {
    /// Creates the Jacobian for one step.
    ///
    /// # Errors
    /// Returns an error on inconsistent dimensions or `alive_index != numeraire`.
    pub fn new(
        pseudo_root: &Matrix,
        alive_index: Size,
        numeraire: Size,
        taus: &[Time],
        displacements: &[Spread],
    ) -> Result<Self> {
        JacobianCore::new(
            pseudo_root,
            alive_index,
            numeraire,
            taus,
            displacements,
            &[],
        )
        .map(|core| Self { core })
    }

    /// Fills `b[j][(k, f)]` with the derivative of new rate `j` in pseudo-root element
    /// `(k, f)`.
    ///
    /// # Errors
    /// Returns an error if `b` is not rates matrices of rates × factors.
    pub fn get_bumps(
        &mut self,
        old_rates: &[Rate],
        discount_ratios: &[Real],
        new_rates: &[Rate],
        gaussians: &[Real],
        b: &mut [Matrix],
    ) -> Result<()> {
        let n = self.core.taus.len();
        let factors = self.core.pseudo_root.columns();
        ql_require!(
            b.len() == n,
            "we need B.size() which is {} to equal numberRates which is {n}",
            b.len()
        );
        for m in b.iter() {
            ql_require!(
                m.columns() == factors && m.rows() == n,
                "we need each B[j] to be {n} x {factors}"
            );
        }
        let alive = self.core.alive_index;
        for m in &mut b[..alive] {
            m.as_dmatrix_mut().fill(0.0);
        }
        for m in &mut b[alive..] {
            for k in 0..alive {
                for f in 0..factors {
                    m[(k, f)] = 0.0;
                }
            }
        }
        self.core.derivatives(
            old_rates,
            discount_ratios,
            new_rates,
            gaussians,
            |j, k, f, x| {
                b[j][(k, f)] = x;
            },
        );
        Ok(())
    }

    /// Fills `out[(j * n + k) * factors + f]` with the derivative of new rate `j` in
    /// pseudo-root element `(k, f)` for `alive_index <= k <= j < n`.
    ///
    /// Assumes entries outside `alive_index <= k <= j < n` are already zeroed.
    pub(super) fn get_bumps_flat(
        &mut self,
        old_rates: &[Rate],
        discount_ratios: &[Real],
        new_rates: &[Rate],
        gaussians: &[Real],
        out: &mut [Real],
    ) -> Result<()> {
        let n = self.core.taus.len();
        let factors = self.core.pseudo_root.columns();
        let expected = n * n * factors;
        ql_require!(
            out.len() == expected,
            "flat Jacobian buffer length must be {expected}, got {}",
            out.len()
        );
        self.core.derivatives_inner::<false>(
            old_rates,
            discount_ratios,
            new_rates,
            gaussians,
            |j, k, f, x| {
                out[(j * n + k) * factors + f] = x;
            },
        );
        Ok(())
    }
}

/// Derivatives of a coterminal-style swaption's model variance and implied volatility in
/// every pseudo-root element (`QuantLib::SwaptionPseudoDerivative`).
#[derive(Debug, Clone)]
pub struct SwaptionPseudoDerivative {
    variance_derivatives: Vec<Matrix>,
    volatility_derivatives: Vec<Matrix>,
    implied_volatility: Real,
    expiry: Time,
    variance: Real,
}

impl SwaptionPseudoDerivative {
    /// Computes the derivatives for the swaption on rates `start_index..end_index`,
    /// expiring at the start of `start_index`.
    ///
    /// # Errors
    /// Returns an error if the indices are out of range.
    pub fn new(model: &dyn MarketModel, start_index: Size, end_index: Size) -> Result<Self> {
        ql_require!(
            start_index < end_index && end_index <= model.number_of_rates(),
            "invalid swaption indices {start_index}..{end_index}"
        );
        let evolution = model.evolution();
        let sub_rate_times = evolution.rate_times()[start_index..=end_index].to_vec();
        let mut cs = LmmCurveState::new(sub_rate_times.clone())?;
        cs.set_on_forward_rates(&model.initial_rates()[start_index..end_index])?;
        let zed = coterminal_swap_zed_matrix(&cs, model.displacements()[0]);
        let factors = model.number_of_factors();
        let range = start_index..end_index;
        let z = |j: Size| zed[(0, j - start_index)];

        let steps = evolution.number_of_steps();
        let stop_index = (0..steps)
            .find(|&i| evolution.first_alive_rate()[i] > start_index)
            .unwrap_or(steps);
        let mut variance = 0.0;
        for index in 0..stop_index {
            let a = model.pseudo_root(index);
            for f in 0..factors {
                let s: Real = range.clone().map(|j| z(j) * a[(j, f)]).sum();
                variance += s * s;
            }
        }
        let expiry = sub_rate_times[0];
        let implied_volatility = (variance / expiry).sqrt();
        let scale = 0.5 * (1.0 / expiry) / implied_volatility;
        let n = model.number_of_rates();
        let mut variance_derivatives = Vec::with_capacity(steps);
        let mut volatility_derivatives = Vec::with_capacity(steps);
        for index in 0..stop_index {
            let a = model.pseudo_root(index);
            let mut d = Matrix::zeros(n, factors);
            for f in 0..factors {
                let s: Real = range.clone().map(|j| z(j) * a[(j, f)]).sum();
                for rate in range.clone() {
                    d[(rate, f)] = 2.0 * z(rate) * s;
                }
            }
            volatility_derivatives.push(Matrix::from_fn(n, factors, |r, c| d[(r, c)] * scale));
            variance_derivatives.push(d);
        }
        variance_derivatives.resize(steps, Matrix::zeros(n, factors));
        volatility_derivatives.resize(steps, Matrix::zeros(n, factors));
        Ok(Self {
            variance_derivatives,
            volatility_derivatives,
            implied_volatility,
            expiry,
            variance,
        })
    }

    /// Derivative of the variance in the pseudo-root of step `i`.
    pub fn variance_derivative(&self, i: Size) -> &Matrix {
        &self.variance_derivatives[i]
    }
    /// Derivative of the implied volatility in the pseudo-root of step `i`.
    pub fn volatility_derivative(&self, i: Size) -> &Matrix {
        &self.volatility_derivatives[i]
    }
    /// Model implied volatility.
    pub const fn implied_volatility(&self) -> Real {
        self.implied_volatility
    }
    /// Model variance to expiry.
    pub const fn variance(&self) -> Real {
        self.variance
    }
    /// Expiry time.
    pub const fn expiry(&self) -> Time {
        self.expiry
    }
}

/// Black price of a cap at one flat volatility (the C++ anonymous `QuickCap`).
struct QuickCap<'a> {
    strike: Real,
    annuities: &'a [Real],
    rates: &'a [Real],
    expiries: &'a [Time],
}

impl QuickCap<'_> {
    fn price(&self, volatility: Real) -> Result<Real> {
        let mut price = 0.0;
        for ((&annuity, &rate), &expiry) in self.annuities.iter().zip(self.rates).zip(self.expiries)
        {
            price += black_formula(
                OptionType::Call,
                self.strike,
                rate,
                volatility * expiry.sqrt(),
                annuity,
                0.0,
            )?;
        }
        Ok(price)
    }

    /// Flat volatility reproducing `target`, by Brent in `[min, max]`.
    fn implied_volatility(&self, target: Real, guess: Real, min: Real, max: Real) -> Result<Real> {
        let mut solver = Brent::new();
        solver.set_max_evaluations(1000);
        let mut failure = None;
        let vol = solver.solve_with_bracket(
            |v| {
                self.price(v).unwrap_or_else(|e| {
                    failure.get_or_insert(e);
                    Real::NAN
                }) - target
            },
            1e-6,
            guess,
            min,
            max,
        )?;
        failure.map_or(Ok(vol), Err)
    }

    fn vega(&self, volatility: Real) -> Result<Real> {
        let mut vega = 0.0;
        for ((&annuity, &rate), &expiry) in self.annuities.iter().zip(self.rates).zip(self.expiries)
        {
            vega += black_formula_vol_derivative(
                self.strike,
                rate,
                volatility * expiry.sqrt(),
                expiry,
                annuity,
                0.0,
            )?;
        }
        Ok(vega)
    }
}

/// Derivatives of a cap's model price and flat implied volatility in every pseudo-root
/// element (`QuantLib::CapPseudoDerivative`).
#[derive(Debug, Clone)]
pub struct CapPseudoDerivative {
    volatility_derivatives: Vec<Matrix>,
    price_derivatives: Vec<Matrix>,
    implied_volatility: Real,
    vega: Real,
}

impl CapPseudoDerivative {
    /// Computes the derivatives for the cap on rates `start_index..end_index` struck at
    /// `strike`, discounting with `first_df` times the model curve.
    ///
    /// # Errors
    /// Returns an error if the indices are invalid or the implied volatility cannot be
    /// solved for.
    pub fn new(
        model: &dyn MarketModel,
        strike: Real,
        start_index: Size,
        end_index: Size,
        first_df: Real,
    ) -> Result<Self> {
        ql_require!(
            start_index < end_index,
            "for a cap pseudo derivative the start of the cap must be before the end"
        );
        ql_require!(
            end_index <= model.number_of_rates(),
            "for a cap pseudo derivative the end of the cap must before the end of the rates"
        );
        let evolution = model.evolution();
        let n = model.number_of_rates();
        let factors = model.number_of_factors();
        let steps = evolution.number_of_steps();
        let mut curve = LmmCurveState::new(evolution.rate_times().to_vec())?;
        curve.set_on_forward_rates(model.initial_rates())?;
        let total_covariance = model.total_covariance(steps - 1);
        let caplets = end_index - start_index;
        let mut displaced_vols = Vec::with_capacity(caplets);
        let mut annuities = Vec::with_capacity(caplets);
        let mut rates = Vec::with_capacity(caplets);
        let mut expiries = Vec::with_capacity(caplets);
        let (mut cap_price, mut guess): (Real, Real) = (0.0, 0.0);
        let (mut min_vol, mut max_vol): (Real, Real) = (1e10, 0.0);
        for j in start_index..end_index {
            let reset_time = evolution.rate_times()[j];
            let variance = total_covariance[(j, j)];
            let vol = (variance / reset_time).sqrt();
            let forward = model.initial_rates()[j];
            let displacement = model.displacements()[j];
            let annuity = curve.discount_ratio(j + 1, 0) * evolution.rate_taus()[j] * first_df;
            guess += vol * (forward + displacement) / forward;
            min_vol = min_vol.min(vol);
            max_vol = max_vol.max(vol * (forward + displacement) / forward);
            cap_price += black_formula(
                OptionType::Call,
                strike,
                forward,
                variance.sqrt(),
                annuity,
                displacement,
            )?;
            expiries.push(reset_time);
            displaced_vols.push(vol);
            rates.push(forward);
            annuities.push(annuity);
        }
        guess /= caplets as Real;

        let mut price_derivatives = Vec::with_capacity(steps);
        for step in 0..steps {
            let mut d = Matrix::zeros(n, factors);
            let a = model.pseudo_root(step);
            for rate in evolution.first_alive_rate()[step].max(start_index)..end_index {
                let expiry = evolution.rate_times()[rate];
                let vol = displaced_vols[rate - start_index];
                let caplet_vega = black_formula_vol_derivative(
                    strike,
                    model.initial_rates()[rate],
                    vol * expiry.sqrt(),
                    expiry,
                    annuities[rate - start_index],
                    model.displacements()[rate],
                )?;
                for f in 0..factors {
                    d[(rate, f)] = a[(rate, f)] / (vol * expiry) * caplet_vega;
                }
            }
            price_derivatives.push(d);
        }

        let cap = QuickCap {
            strike,
            annuities: &annuities,
            rates: &rates,
            expiries: &expiries,
        };
        let implied_volatility =
            cap.implied_volatility(cap_price, guess, min_vol * 0.99, max_vol * 1.01)?;
        let vega = cap.vega(implied_volatility)?;
        let volatility_derivatives = price_derivatives
            .iter()
            .map(|d| Matrix::from_fn(n, factors, |r, c| d[(r, c)] / vega))
            .collect();
        Ok(Self {
            volatility_derivatives,
            price_derivatives,
            implied_volatility,
            vega,
        })
    }

    /// Derivative of the flat implied volatility in the pseudo-root of step `i`.
    pub fn volatility_derivative(&self, i: Size) -> &Matrix {
        &self.volatility_derivatives[i]
    }
    /// Derivative of the model price in the pseudo-root of step `i`.
    pub fn price_derivative(&self, i: Size) -> &Matrix {
        &self.price_derivatives[i]
    }
    /// Flat implied volatility.
    pub const fn implied_volatility(&self) -> Real {
        self.implied_volatility
    }
    /// Cap vega at the flat implied volatility.
    pub const fn vega(&self) -> Real {
        self.vega
    }
}
