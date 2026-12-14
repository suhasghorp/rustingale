//! Finite-difference engines (`ql/experimental/finitedifferences/`).

mod dyn_prog_vpp_intrinsic_value_engine;
mod ext_ou_jump_op;
mod extended_ornstein_uhlenbeck_op;
mod fd_ext_ou_jump_vanilla_engine;
mod fd_kluge_ext_ou_spread_engine;
mod fd_ornstein_uhlenbeck_vanilla_engine;
mod fd_simple_ext_ou_jump_swing_engine;
mod fd_simple_ext_ou_storage_engine;
mod fd_simple_kluge_ext_ou_vpp_engine;
mod inner_values;
mod kluge_ext_ou_op;
mod vanilla_vpp_option;
mod vpp_step_condition;

pub use dyn_prog_vpp_intrinsic_value_engine::DynProgVppIntrinsicValueEngine;
pub use ext_ou_jump_op::FdmExtOuJumpOp;
pub use extended_ornstein_uhlenbeck_op::FdmExtendedOrnsteinUhlenbeckOp;
pub use fd_ext_ou_jump_vanilla_engine::FdExtOuJumpVanillaEngine;
pub use fd_kluge_ext_ou_spread_engine::FdKlugeExtOuSpreadEngine;
pub use fd_ornstein_uhlenbeck_vanilla_engine::FdOrnsteinUhlenbeckVanillaEngine;
pub use fd_simple_ext_ou_jump_swing_engine::FdSimpleExtOuJumpSwingEngine;
pub use fd_simple_ext_ou_storage_engine::FdSimpleExtOuStorageEngine;
pub use fd_simple_kluge_ext_ou_vpp_engine::FdSimpleKlugeExtOuVppEngine;
pub use inner_values::LogPriceShape;
pub use kluge_ext_ou_op::FdmKlugeExtOuOp;
pub use vanilla_vpp_option::{VanillaVppOption, VppTerms};
pub use vpp_step_condition::{FdmVppStepCondition, VppPrices};

use std::sync::Arc;

use rustingale_core::{Compounding, Real, Result, Size, Time};
use rustingale_methods::StochasticProcess1D;
use rustingale_methods::finitedifferences::{
    ExponentialJump1dMesher, Fdm1dMesher, FdmBoundaryConditionSet, FdmInnerValueCalculator,
    FdmMesher, FdmSolverDesc, FdmStepConditionComposite, fdm_simple_process_1d_mesher,
};
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::Frequency;

use crate::processes::ExtOuWithJumpsProcess;

/// Continuously compounded forward rate of `curve` between `t1` and `t2`.
fn forward_rate(curve: &dyn YieldTermStructure, t1: Time, t2: Time) -> Result<Real> {
    Ok(curve
        .forward_rate_time(
            t1,
            t2,
            Compounding::Continuous,
            Frequency::NoFrequency,
            false,
        )?
        .rate())
}

/// Mesher of a mean-reverting process with C++'s default settings.
fn process_mesher(
    size: Size,
    process: &dyn StochasticProcess1D,
    maturity: Time,
) -> Result<Arc<dyn Fdm1dMesher>> {
    Ok(Arc::new(fdm_simple_process_1d_mesher(
        size, process, maturity, 10, 1.0e-4, None,
    )?))
}

/// Mesher of the jump part of `process`.
fn jump_mesher(size: Size, process: &ExtOuWithJumpsProcess) -> Result<Arc<dyn Fdm1dMesher>> {
    Ok(Arc::new(ExponentialJump1dMesher::new(
        size,
        process.beta(),
        process.jump_intensity(),
        process.eta(),
        1.0e-3,
    )?))
}

/// Description of a solver without boundary conditions and damping.
fn solver_desc(
    mesher: Arc<dyn FdmMesher>,
    conditions: FdmStepConditionComposite,
    calculator: Arc<dyn FdmInnerValueCalculator>,
    maturity: Time,
    time_steps: Size,
) -> FdmSolverDesc {
    FdmSolverDesc {
        mesher,
        bc_set: FdmBoundaryConditionSet::default(),
        condition: Arc::new(conditions),
        calculator,
        maturity,
        time_steps,
        damping_steps: 0,
    }
}
