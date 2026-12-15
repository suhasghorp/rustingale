//! Predictor/corrector drift computation for LMM, swap-market and CMS-market models
//! (`ql/models/marketmodels/driftcomputation/`).
//!
//! The C++ calculators keep scratch buffers in `mutable` members of a `const` object.
//! Here each calculator owns its workspace and `compute` takes `&mut self`, so an evolver
//! simply owns one calculator per step and no interior mutability is needed.

use rustingale_core::{Rate, Real, Result, Size, Spread, Time, ql_require};
use rustingale_math::Matrix;

use super::curve_state::CurveState;

/// Validation shared by every drift calculator constructor.
fn check_inputs(
    pseudo: &Matrix,
    displacements: Option<&[Spread]>,
    n: Size,
    numeraire: Size,
    alive: Size,
) -> Result<()> {
    ql_require!(n > 0, "Dim out of range");
    if let Some(d) = displacements {
        ql_require!(d.len() == n, "Displacements out of range");
    }
    ql_require!(pseudo.rows() == n, "pseudo.rows() not consistent with dim");
    ql_require!(
        pseudo.columns() > 0 && pseudo.columns() <= n,
        "pseudo.rows() not consistent with pseudo.columns()"
    );
    ql_require!(alive < n, "Alive out of bounds");
    ql_require!(numeraire <= n, "Numeraire larger than dim");
    ql_require!(numeraire >= alive, "Numeraire smaller than alive");
    Ok(())
}

/// Forward-measure drift core shared by the lognormal and normal LMM calculators.
#[derive(Debug, Clone)]
struct LmmDriftCore {
    numeraire: Size,
    alive: Size,
    factors: Size,
    one_over_taus: Vec<Real>,
    /// Row-major `n x factors` pseudo-root for contiguous per-rate factor scans.
    pseudo_row_major: Vec<Real>,
    covariance: Matrix,
    downs: Vec<Size>,
    ups: Vec<Size>,
    tmp: Vec<Real>,
    /// Factor-`r` running partial sums of length `factors`.
    e_buf: Vec<Real>,
}

impl LmmDriftCore {
    fn new(pseudo: &Matrix, taus: &[Time], numeraire: Size, alive: Size) -> Self {
        let n = taus.len();
        let factors = pseudo.columns();
        let mut downs = vec![0; n];
        let mut ups = vec![0; n];
        for i in alive..n {
            downs[i] = (i + 1).min(numeraire);
            ups[i] = (i + 1).max(numeraire);
        }
        let mut pseudo_row_major = Vec::with_capacity(n * factors);
        for i in 0..n {
            for r in 0..factors {
                pseudo_row_major.push(pseudo[(i, r)]);
            }
        }
        Self {
            numeraire,
            alive,
            factors,
            one_over_taus: taus.iter().map(|t| 1.0 / t).collect(),
            pseudo_row_major,
            covariance: pseudo * &pseudo.transpose(),
            downs,
            ups,
            tmp: vec![0.0; n],
            e_buf: vec![0.0; factors],
        }
    }

    fn n(&self) -> Size {
        self.one_over_taus.len()
    }

    fn is_full_factor(&self) -> bool {
        self.factors == self.n()
    }

    /// Drifts given `tmp[i]` already filled for `i >= alive`.
    fn compute_from_tmp(&mut self, drifts: &mut [Real], full: bool) {
        if full {
            self.compute_plain(drifts);
        } else {
            self.compute_reduced(drifts);
        }
    }

    fn compute_plain(&self, drifts: &mut [Real]) {
        for i in self.alive..self.n() {
            let mut sum = 0.0;
            for k in self.downs[i]..self.ups[i] {
                sum += self.tmp[k] * self.covariance[(i, k)];
            }
            drifts[i] = if self.numeraire > i + 1 { -sum } else { sum };
        }
    }

    fn compute_reduced(&mut self, drifts: &mut [Real]) {
        let n = self.n();
        let factors = self.factors;
        let numeraire = self.numeraire;
        if numeraire > 0 {
            drifts[numeraire - 1] = 0.0;
        }
        // Backward pass: i from numeraire - 2 down to alive
        if numeraire >= 2 && self.alive <= numeraire - 2 {
            self.e_buf.fill(0.0);
            for i in (self.alive..=numeraire - 2).rev() {
                let tmp_next = self.tmp[i + 1];
                let row_next = &self.pseudo_row_major[(i + 1) * factors..(i + 2) * factors];
                let row_i = &self.pseudo_row_major[i * factors..(i + 1) * factors];
                let mut d = 0.0;
                for ((e_r, &p_next), &p_i) in self.e_buf.iter_mut().zip(row_next).zip(row_i) {
                    *e_r += tmp_next * p_next;
                    d -= *e_r * p_i;
                }
                drifts[i] = d;
            }
        }
        // Forward pass: i from numeraire up to n - 1
        if numeraire < n {
            self.e_buf.fill(0.0);
            for i in numeraire..n {
                let tmp_i = self.tmp[i];
                let row_i = &self.pseudo_row_major[i * factors..(i + 1) * factors];
                let mut d = 0.0;
                for (e_r, &p_i) in self.e_buf.iter_mut().zip(row_i) {
                    *e_r += tmp_i * p_i;
                    d += *e_r * p_i;
                }
                drifts[i] = d;
            }
        }
    }
}

/// Drift of displaced-lognormal forward rates under bond numeraire `numeraire`
/// (`QuantLib::LMMDriftCalculator`).
#[derive(Debug, Clone)]
pub struct LmmDriftCalculator {
    core: LmmDriftCore,
    displacements: Vec<Spread>,
}

impl LmmDriftCalculator {
    /// Creates a calculator for `pseudo` (an `n × factors` pseudo-root of the step
    /// covariance), displacements, accruals, numeraire bond index and first alive rate.
    ///
    /// # Errors
    /// Returns an error on inconsistent dimensions or `alive > numeraire`.
    pub fn new(
        pseudo: &Matrix,
        displacements: &[Spread],
        taus: &[Time],
        numeraire: Size,
        alive: Size,
    ) -> Result<Self> {
        check_inputs(pseudo, Some(displacements), taus.len(), numeraire, alive)?;
        Ok(Self {
            core: LmmDriftCore::new(pseudo, taus, numeraire, alive),
            displacements: displacements.to_vec(),
        })
    }

    /// Computes drifts from the forwards of `cs`.
    pub fn compute(&mut self, cs: &dyn CurveState, drifts: &mut [Real]) {
        self.compute_from_forwards(cs.forward_rates(), drifts);
    }

    /// Computes drifts from `forwards`, choosing the full- or reduced-factor algorithm.
    pub fn compute_from_forwards(&mut self, forwards: &[Rate], drifts: &mut [Real]) {
        let full = self.core.is_full_factor();
        self.fill_tmp(forwards);
        self.core.compute_from_tmp(drifts, full);
    }

    /// Full-factor algorithm (`computePlain`), usable for any factor count.
    pub fn compute_plain(&mut self, forwards: &[Rate], drifts: &mut [Real]) {
        self.fill_tmp(forwards);
        self.core.compute_plain(drifts);
    }

    /// Reduced-factor algorithm (`computeReduced`), usable for any factor count.
    pub fn compute_reduced(&mut self, forwards: &[Rate], drifts: &mut [Real]) {
        self.fill_tmp(forwards);
        self.core.compute_reduced(drifts);
    }

    fn fill_tmp(&mut self, forwards: &[Rate]) {
        let c = &mut self.core;
        for i in c.alive..c.n() {
            c.tmp[i] = (forwards[i] + self.displacements[i]) / (c.one_over_taus[i] + forwards[i]);
        }
    }
}

/// Drift of normal (Bachelier) forward rates under bond numeraire `numeraire`
/// (`QuantLib::LMMNormalDriftCalculator`).
#[derive(Debug, Clone)]
pub struct LmmNormalDriftCalculator {
    core: LmmDriftCore,
}

impl LmmNormalDriftCalculator {
    /// Creates a calculator for `pseudo`, accruals, numeraire bond index and first alive rate.
    ///
    /// # Errors
    /// Returns an error on inconsistent dimensions or `alive > numeraire`.
    pub fn new(pseudo: &Matrix, taus: &[Time], numeraire: Size, alive: Size) -> Result<Self> {
        check_inputs(pseudo, None, taus.len(), numeraire, alive)?;
        Ok(Self {
            core: LmmDriftCore::new(pseudo, taus, numeraire, alive),
        })
    }

    /// Computes drifts from the forwards of `cs`.
    pub fn compute(&mut self, cs: &dyn CurveState, drifts: &mut [Real]) {
        self.compute_from_forwards(cs.forward_rates(), drifts);
    }

    /// Computes drifts from `forwards`, choosing the full- or reduced-factor algorithm.
    pub fn compute_from_forwards(&mut self, forwards: &[Rate], drifts: &mut [Real]) {
        let full = self.core.is_full_factor();
        self.fill_tmp(forwards);
        self.core.compute_from_tmp(drifts, full);
    }

    /// Full-factor algorithm (`computePlain`).
    pub fn compute_plain(&mut self, forwards: &[Rate], drifts: &mut [Real]) {
        self.fill_tmp(forwards);
        self.core.compute_plain(drifts);
    }

    /// Reduced-factor algorithm (`computeReduced`).
    pub fn compute_reduced(&mut self, forwards: &[Rate], drifts: &mut [Real]) {
        self.fill_tmp(forwards);
        self.core.compute_reduced(drifts);
    }

    fn fill_tmp(&mut self, forwards: &[Rate]) {
        let c = &mut self.core;
        for i in c.alive..c.n() {
            c.tmp[i] = 1.0 / (c.one_over_taus[i] + forwards[i]);
        }
    }
}

/// Drift of displaced-lognormal coterminal swap rates (`QuantLib::SMMDriftCalculator`).
#[derive(Debug, Clone)]
pub struct SmmDriftCalculator {
    numeraire: Size,
    alive: Size,
    displacements: Vec<Spread>,
    pseudo: Matrix,
    /// `< W(k) | A(j)/P(n) >`
    wkaj: Matrix,
    /// `< W(k) | P(j)/P(n) >`
    wkpj: Matrix,
    wkaj_shifted: Matrix,
    annuities: Vec<Real>,
}

impl SmmDriftCalculator {
    /// Creates a calculator; see [`LmmDriftCalculator::new`] for the arguments.
    ///
    /// # Errors
    /// Returns an error on inconsistent dimensions or `alive > numeraire`.
    pub fn new(
        pseudo: &Matrix,
        displacements: &[Spread],
        taus: &[Time],
        numeraire: Size,
        alive: Size,
    ) -> Result<Self> {
        let n = taus.len();
        check_inputs(pseudo, Some(displacements), n, numeraire, alive)?;
        let f = pseudo.columns();
        Ok(Self {
            numeraire,
            alive,
            displacements: displacements.to_vec(),
            pseudo: pseudo.clone(),
            wkaj: Matrix::zeros(f, n),
            wkpj: Matrix::zeros(f, n + 1),
            wkaj_shifted: Matrix::zeros(f, n),
            annuities: vec![0.0; n],
        })
    }

    /// Computes coterminal-swap-rate drifts for the state `cs`.
    pub fn compute(&mut self, cs: &dyn CurveState, drifts: &mut [Real]) {
        let n = self.annuities.len();
        let factors = self.pseudo.columns();
        let sr = cs.coterminal_swap_rates();
        let taus = cs.rate_taus();
        for j in self.alive..n {
            self.annuities[j] = cs.coterminal_swap_annuity(n, j);
        }
        for k in 0..factors {
            // C++ runs j from n-2 down to alive-1; jp1 = j+1 runs from n-1 down to alive.
            for jp1 in (self.alive..n).rev() {
                let annuity = self.annuities[jp1];
                self.wkpj[(k, jp1)] = sr[jp1]
                    * (self.pseudo[(jp1, k)] * annuity + self.wkaj[(k, jp1)])
                    + self.pseudo[(jp1, k)] * self.displacements[jp1] * annuity;
                if jp1 > self.alive {
                    let j = jp1 - 1;
                    self.wkaj[(k, j)] = self.wkpj[(k, jp1)] * taus[j] + self.wkaj[(k, jp1)];
                }
            }
        }
        let numeraire_ratio = cs.discount_ratio(n, self.numeraire);
        for k in 0..factors {
            for j in self.alive..n {
                self.wkaj_shifted[(k, j)] = -self.wkaj[(k, j)] / self.annuities[j]
                    + self.wkpj[(k, self.numeraire)] * numeraire_ratio;
            }
        }
        for j in self.alive..n {
            drifts[j] = (0..factors)
                .map(|k| self.wkaj_shifted[(k, j)] * self.pseudo[(j, k)])
                .sum();
        }
    }
}

/// Drift of displaced-lognormal constant-maturity swap rates
/// (`QuantLib::CMSMMDriftCalculator`).
#[derive(Debug, Clone)]
pub struct CmsmmDriftCalculator {
    numeraire: Size,
    alive: Size,
    spanning_forwards: Size,
    displacements: Vec<Spread>,
    pseudo: Matrix,
    /// `< W(k), P(j)/P(n) >`
    pj_pn_wk: Matrix,
    /// `< W(k), A(j)/P(n) >`
    wkaj: Matrix,
    /// `< W(k), A(j)/P(N) >`
    wkaj_n: Matrix,
}

impl CmsmmDriftCalculator {
    /// Creates a calculator for CMS rates spanning `spanning_forwards` periods; see
    /// [`LmmDriftCalculator::new`] for the other arguments.
    ///
    /// # Errors
    /// Returns an error on inconsistent dimensions or `alive > numeraire`.
    pub fn new(
        pseudo: &Matrix,
        displacements: &[Spread],
        taus: &[Time],
        numeraire: Size,
        alive: Size,
        spanning_forwards: Size,
    ) -> Result<Self> {
        let n = taus.len();
        check_inputs(pseudo, Some(displacements), n, numeraire, alive)?;
        let f = pseudo.columns();
        Ok(Self {
            numeraire,
            alive,
            spanning_forwards,
            displacements: displacements.to_vec(),
            pseudo: pseudo.clone(),
            pj_pn_wk: Matrix::zeros(f, n + 1),
            wkaj: Matrix::zeros(f, n),
            wkaj_n: Matrix::zeros(f, n),
        })
    }

    /// Computes CMS-rate drifts for the state `cs`.
    pub fn compute(&mut self, cs: &dyn CurveState, drifts: &mut [Real]) {
        let n = self.wkaj.columns();
        let factors = self.pseudo.columns();
        let span = self.spanning_forwards;
        let taus = cs.rate_taus();
        for k in 0..factors {
            self.pj_pn_wk[(k, n)] = 0.0;
            self.wkaj[(k, n - 1)] = 0.0;
            // j runs from n-2 down to alive-1, i.e. jp1 = j+1 from n-1 down to alive.
            for jp1 in (self.alive..n).rev() {
                let sr = cs.cm_swap_rate(jp1, span);
                let end_index = (jp1 + span).min(n);
                let first = sr * self.wkaj[(k, jp1)];
                let second = cs.cm_swap_annuity(n, jp1, span)
                    * (sr + self.displacements[jp1])
                    * self.pseudo[(jp1, k)];
                let third = self.pj_pn_wk[(k, end_index)];
                self.pj_pn_wk[(k, jp1)] = first + second + third;
                if jp1 > self.alive {
                    let j = jp1 - 1;
                    self.wkaj[(k, j)] = self.wkaj[(k, jp1)] + self.pj_pn_wk[(k, jp1)] * taus[j];
                    if j + span < n {
                        self.wkaj[(k, j)] -= self.pj_pn_wk[(k, end_index)] * taus[end_index - 1];
                    }
                }
            }
        }
        let pn_over_pnum = cs.discount_ratio(n, self.numeraire);
        for j in self.alive..n {
            let annuity = cs.cm_swap_annuity(self.numeraire, j, span);
            for k in 0..factors {
                self.wkaj_n[(k, j)] = self.wkaj[(k, j)] * pn_over_pnum
                    - self.pj_pn_wk[(k, self.numeraire)] * pn_over_pnum * annuity;
            }
        }
        for j in self.alive..n {
            let sum: Real = (0..factors)
                .map(|k| self.pseudo[(j, k)] * self.wkaj_n[(k, j)])
                .sum();
            drifts[j] = -sum / cs.cm_swap_annuity(self.numeraire, j, span);
        }
    }
}
