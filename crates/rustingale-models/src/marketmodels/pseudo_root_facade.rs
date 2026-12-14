//! Market models given directly by their pseudo-roots, and adapters deriving one model
//! from another (`ql/models/marketmodels/models/pseudorootfacade.{hpp,cpp}`,
//! `fwdperiodadapter.{hpp,cpp}`, `fwdtocotswapadapter.{hpp,cpp}` and
//! `cotswaptofwdadapter.{hpp,cpp}`).

use rustingale_core::{Rate, Result, Size, Spread, Time, ql_require};
use rustingale_math::Matrix;

use super::curve_state::{CoterminalSwapCurveState, CurveState, LmmCurveState};
use super::evolution_description::EvolutionDescription;
use super::forward_forward_mappings::{restrict_curve_state, y_matrix};
use super::market_model::{MarketModel, PseudoRoots};
use super::swap_forward_mappings::coterminal_swap_zed_matrix;
use super::utilities::check_increasing_times;

/// The data every pseudo-root-backed model stores.
#[derive(Debug, Clone)]
struct StoredModel {
    initial_rates: Vec<Rate>,
    displacements: Vec<Spread>,
    evolution: EvolutionDescription,
    number_of_factors: Size,
    pseudo_roots: PseudoRoots,
}

macro_rules! delegate_market_model {
    ($ty:ty) => {
        impl MarketModel for $ty {
            fn initial_rates(&self) -> &[Rate] {
                &self.0.initial_rates
            }
            fn displacements(&self) -> &[Spread] {
                &self.0.displacements
            }
            fn evolution(&self) -> &EvolutionDescription {
                &self.0.evolution
            }
            fn number_of_factors(&self) -> Size {
                self.0.number_of_factors
            }
            fn pseudo_roots(&self) -> &PseudoRoots {
                &self.0.pseudo_roots
            }
        }
    };
}

/// Maps each step's pseudo-root through `jacobian`, zeroing the rows of rates already
/// fixed at that step.
fn mapped_pseudo_roots(
    jacobian: &Matrix,
    model: &dyn MarketModel,
    evolution: &EvolutionDescription,
) -> Result<PseudoRoots> {
    let alive = evolution.first_alive_rate();
    let roots = (0..evolution.number_of_steps())
        .map(|k| {
            let mut root = jacobian * model.pseudo_root(k);
            for i in 0..alive[k] {
                for j in 0..root.columns() {
                    root[(i, j)] = 0.0;
                }
            }
            root
        })
        .collect();
    PseudoRoots::new(roots)
}

/// Requires every displacement to equal the first, as the zed-matrix adapters assume.
fn check_common_displacement(displacements: &[Spread]) -> Result<()> {
    for (i, d) in displacements.iter().enumerate().skip(1) {
        ql_require!(
            d.total_cmp(&displacements[0]).is_eq(),
            "{} displacement ({d}) not equal to the previous ones ({})",
            i + 1,
            displacements[0]
        );
    }
    Ok(())
}

/// Requires every rate time up to the last evolution time to be an evolution time.
fn check_steps_through_rate_times(evolution: &EvolutionDescription) -> Result<()> {
    let evolution_times = evolution.evolution_times();
    let last = *evolution_times
        .last()
        .expect("an evolution has at least one step");
    for (i, t) in evolution.rate_times().iter().enumerate() {
        if *t > last {
            break;
        }
        ql_require!(
            evolution_times.iter().any(|e| e.total_cmp(t).is_eq()),
            "skipping {} rate time",
            i + 1
        );
    }
    Ok(())
}

/// Market model with given pseudo-roots, one step per rate
/// (`QuantLib::PseudoRootFacade`).
#[derive(Debug, Clone)]
pub struct PseudoRootFacade(StoredModel);

impl PseudoRootFacade {
    /// Wraps `pseudo_roots`, evolving at every rate time but the last.
    ///
    /// # Errors
    /// Returns an error if the times are invalid or the shapes of the roots, rates and
    /// displacements disagree.
    pub fn new(
        pseudo_roots: Vec<Matrix>,
        rate_times: Vec<Time>,
        initial_rates: Vec<Rate>,
        displacements: Vec<Spread>,
    ) -> Result<Self> {
        check_increasing_times(&rate_times)?;
        ql_require!(
            rate_times.len() > 1,
            "Rate times must contain at least two values"
        );
        ql_require!(
            !pseudo_roots.is_empty(),
            "at least one pseudo-root is required"
        );
        let rates = pseudo_roots[0].rows();
        let factors = pseudo_roots[0].columns();
        let steps = pseudo_roots.len();
        ql_require!(
            rates == rate_times.len() - 1,
            "mismatch between number of rates ({rates}) and rate times"
        );
        ql_require!(
            rates == displacements.len(),
            "mismatch between number of rates ({rates}) and displacements ({})",
            displacements.len()
        );
        ql_require!(
            rates <= factors * steps,
            "number of rates ({rates}) greater than number of factors ({factors}) times number of steps ({steps})"
        );
        ql_require!(
            rates == steps,
            "number of rates ({rates}) must be equal to covariancePseudoRoots.size() ({steps})"
        );
        Ok(Self(StoredModel {
            initial_rates,
            displacements,
            evolution: EvolutionDescription::new(rate_times)?,
            number_of_factors: factors,
            pseudo_roots: PseudoRoots::new(pseudo_roots)?,
        }))
    }
}

delegate_market_model!(PseudoRootFacade);

/// Restates a forward-rate model in terms of longer forwards, each spanning `period` of
/// the original rates starting at `offset` (`QuantLib::FwdPeriodAdapter`).
#[derive(Debug, Clone)]
pub struct FwdPeriodAdapter(StoredModel);

impl FwdPeriodAdapter {
    /// Adapts `large_model`. `new_displacements` may be empty (each long rate takes the
    /// average displacement of the short rates it spans), a single value for all long
    /// rates, or one value per long rate.
    ///
    /// The C++ version accumulates the averages without resetting the running sum between
    /// long rates; this one averages each long rate's own short rates. The two agree when
    /// all displacements are zero.
    ///
    /// # Errors
    /// Returns an error unless `0 <= offset < period`, if `new_displacements` has another
    /// length, or if a new rate time is not an evolution time.
    pub fn new(
        large_model: &dyn MarketModel,
        period: Size,
        offset: Size,
        new_displacements: Vec<Spread>,
    ) -> Result<Self> {
        ql_require!(
            period > 0,
            "period must  be greater than zero in fwdperiodadapter"
        );
        ql_require!(
            period > offset,
            "period must be greater than offset in fwdperiodadapter"
        );
        let number_of_rates = (large_model.number_of_rates() - offset) / period;
        let large_displacements = large_model.displacements();
        let displacements = match new_displacements.len() {
            0 => large_displacements[offset..]
                .chunks_exact(period)
                .take(number_of_rates)
                .map(|c| c.iter().sum::<Spread>() / period as Spread)
                .collect(),
            1 => vec![new_displacements[0]; number_of_rates],
            _ => new_displacements,
        };
        ql_require!(
            displacements.len() == number_of_rates,
            "newDisplacements should be empty,1, or number of new rates in fwdperiodadapter"
        );

        let mut large_cs = LmmCurveState::new(large_model.evolution().rate_times().to_vec())?;
        large_cs.set_on_forward_rates(large_model.initial_rates())?;
        let small_cs = restrict_curve_state(&large_cs, period, offset)?;
        let rate_times = small_cs.rate_times().to_vec();
        let final_reset = rate_times[small_cs.number_of_rates() - 1];
        let evolution_times: Vec<Time> = large_model
            .evolution()
            .evolution_times()
            .iter()
            .copied()
            .take_while(|&t| t <= final_reset)
            .collect();
        for t in &rate_times[..rate_times.len() - 1] {
            ql_require!(
                evolution_times.iter().any(|e| e.total_cmp(t).is_eq()),
                "every new rate time except last must be an evolution time in fwdperiod adapter"
            );
        }
        let evolution = EvolutionDescription::with_evolution_times(rate_times, evolution_times)?;
        let y = y_matrix(
            &large_cs,
            large_displacements,
            &displacements,
            period,
            offset,
        )?;
        let pseudo_roots = mapped_pseudo_roots(&y, large_model, &evolution)?;
        Ok(Self(StoredModel {
            initial_rates: small_cs.forward_rates().to_vec(),
            displacements,
            evolution,
            number_of_factors: large_model.number_of_factors(),
            pseudo_roots,
        }))
    }
}

delegate_market_model!(FwdPeriodAdapter);

/// Restates a forward-rate model as a coterminal-swap-rate model
/// (`QuantLib::FwdToCotSwapAdapter`).
#[derive(Debug, Clone)]
pub struct FwdToCotSwapAdapter(StoredModel);

impl FwdToCotSwapAdapter {
    /// Adapts `fwd_model`.
    ///
    /// # Errors
    /// Returns an error if the displacements differ or a rate time before the last
    /// evolution time is not an evolution time.
    pub fn new(fwd_model: &dyn MarketModel) -> Result<Self> {
        let displacements = fwd_model.displacements();
        check_common_displacement(displacements)?;
        let evolution = fwd_model.evolution();
        check_steps_through_rate_times(evolution)?;
        let mut cs = LmmCurveState::new(evolution.rate_times().to_vec())?;
        cs.set_on_forward_rates(fwd_model.initial_rates())?;
        let zed = coterminal_swap_zed_matrix(&cs, displacements[0]);
        let pseudo_roots = mapped_pseudo_roots(&zed, fwd_model, evolution)?;
        Ok(Self(StoredModel {
            initial_rates: cs.coterminal_swap_rates().to_vec(),
            displacements: displacements.to_vec(),
            evolution: evolution.clone(),
            number_of_factors: fwd_model.number_of_factors(),
            pseudo_roots,
        }))
    }
}

delegate_market_model!(FwdToCotSwapAdapter);

/// Restates a coterminal-swap-rate model as a forward-rate model
/// (`QuantLib::CotSwapToFwdAdapter`): the inverse of [`FwdToCotSwapAdapter`].
#[derive(Debug, Clone)]
pub struct CotSwapToFwdAdapter(StoredModel);

impl CotSwapToFwdAdapter {
    /// Adapts `coterminal_model`.
    ///
    /// # Errors
    /// Returns an error if the displacements differ, a rate time before the last
    /// evolution time is not an evolution time, or the zed matrix is singular.
    pub fn new(coterminal_model: &dyn MarketModel) -> Result<Self> {
        let displacements = coterminal_model.displacements();
        check_common_displacement(displacements)?;
        let evolution = coterminal_model.evolution();
        check_steps_through_rate_times(evolution)?;
        let mut cs = CoterminalSwapCurveState::new(evolution.rate_times().to_vec())?;
        cs.set_on_coterminal_swap_rates(coterminal_model.initial_rates())?;
        let inverse_zed = coterminal_swap_zed_matrix(&cs, displacements[0]).inverse()?;
        let pseudo_roots = mapped_pseudo_roots(&inverse_zed, coterminal_model, evolution)?;
        Ok(Self(StoredModel {
            initial_rates: cs.forward_rates().to_vec(),
            displacements: displacements.to_vec(),
            evolution: evolution.clone(),
            number_of_factors: coterminal_model.number_of_factors(),
            pseudo_roots,
        }))
    }
}

delegate_market_model!(CotSwapToFwdAdapter);
