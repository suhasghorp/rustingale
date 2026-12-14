//! The variance-gamma model and option pricing with the fast Fourier
//! transform (`ql/experimental/variancegamma/`).
//!
//! C++'s `VarianceGammaModel` is not ported: it only copies the parameters of
//! a process, and its calibration is not implemented.

mod analytic_variance_gamma_engine;
mod fft_engine;
mod variance_gamma_process;

pub use analytic_variance_gamma_engine::VarianceGammaEngine;
pub use fft_engine::{FftVanillaEngine, FftVarianceGammaEngine};
pub use variance_gamma_process::VarianceGammaProcess;
