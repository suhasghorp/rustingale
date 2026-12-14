//! Finite-difference operators, meshers and solvers that need processes
//! (`ql/methods/finitedifferences/`): the parts that cannot live in
//! `rustingale-methods`, which does not depend on the processes.

pub mod bates;
pub mod black_scholes;
pub mod black_scholes_2d;
pub mod black_scholes_fwd_op;
pub mod black_scholes_solver;
pub mod cev;
pub mod cir;
pub mod dividend_handler;
pub mod escrowed_dividend;
pub mod g2_op;
pub mod heston_hull_white_op;
pub mod heston_op;
pub mod heston_solver;
pub mod heston_variance_mesher;
pub mod hull_white_op;
pub mod ornstein_uhlenbeck;
pub mod quanto_helper;
pub mod sabr;
pub mod wiener_op;

pub use bates::{FdmBatesOp, FdmBatesSolver};
pub use black_scholes::{
    FdmBlackScholesMesherParams, FdmBlackScholesOp, fdm_black_scholes_mesher,
    fdm_black_scholes_multi_strike_mesher,
};
pub use black_scholes_2d::Fdm2dBlackScholesOp;
pub use black_scholes_fwd_op::FdmBlackScholesFwdOp;
pub use black_scholes_solver::{
    FdmBlackScholesSolver, FdmBlackScholesVolatility, vanilla_step_conditions,
};
pub use cev::{FdmCev1dMesher, FdmCevOp, fdm_discount_dirichlet_boundary};
pub use cir::{FdmCirOp, FdmCirSolver};
pub use dividend_handler::FdmDividendHandler;
pub use escrowed_dividend::{
    EscrowedDividendAdjustment, FdmEscrowedLogInnerValue, FdmShoutLogInnerValue,
};
pub use g2_op::FdmG2Op;
pub use heston_hull_white_op::FdmHestonHullWhiteOp;
pub use heston_op::FdmHestonOp;
pub use heston_solver::FdmHestonSolver;
pub use heston_variance_mesher::{FdmHestonVarianceMesher, FdmHestonVarianceMesherParams};
pub use hull_white_op::FdmHullWhiteOp;
pub use ornstein_uhlenbeck::FdmOrnsteinUhlenbeckOp;
pub use quanto_helper::FdmQuantoHelper;
pub use sabr::FdmSabrOp;
pub use wiener_op::FdmWienerOp;

use rustingale_core::{Compounding, Real, Result, Time};
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::Frequency;

/// Continuously compounded forward rate of `ts` between `t1` and `t2`.
fn forward_rate(ts: &dyn YieldTermStructure, t1: Time, t2: Time) -> Result<Real> {
    Ok(ts
        .forward_rate_time(
            t1,
            t2,
            Compounding::Continuous,
            Frequency::NoFrequency,
            true,
        )?
        .rate())
}
