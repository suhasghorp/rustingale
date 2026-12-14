//! Stochastic processes and discretizations (`ql/processes/`).
//!
//! Includes Black-Scholes / GBM / Merton-76 equity processes, short-rate and
//! forward-measure processes (OU, CIR, Hull-White, G2++, GSR, Markov Functional),
//! stochastic volatility processes (Heston, Bates, GJR-GARCH, Heston SLV,
//! Hybrid Heston-Hull-White), and composite multi-dimensional processes.

pub mod black_scholes;
pub mod composite;
pub mod gsr_mf;
pub mod heston;
pub mod short_rate;

pub use black_scholes::{
    BlackProcess, BlackScholesMertonProcess, BlackScholesProcess, GarmanKohlagenProcess,
    GeneralizedBlackScholesProcess, GeometricBrownianMotionProcess, Merton76Process,
};
pub use composite::{JointStochasticModel, JointStochasticProcess, StochasticProcessArray};
pub use gsr_mf::{GsrProcess, GsrProcessCore, MfStateProcess};
pub use heston::{
    BatesProcess, GjrGarchDiscretization, GjrGarchProcess, HestonDiscretization, HestonProcess,
    HestonSLVProcess, HybridHestonHullWhiteDiscretization, HybridHestonHullWhiteProcess,
};
pub use rustingale_methods::stochastic_process::{
    Discretization, Discretization1D, EndEulerDiscretization, EulerDiscretization,
    Process1DAdapter, StochasticProcess, StochasticProcess1D,
};
pub use short_rate::{
    CoxIngersollRossProcess, ForwardMeasureProcess, ForwardMeasureProcess1D, G2ForwardProcess,
    G2Process, HullWhiteForwardProcess, HullWhiteProcess, OrnsteinUhlenbeckProcess,
    SquareRootProcess,
};
