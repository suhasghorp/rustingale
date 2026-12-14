//! Integrates a function of three variables by Gauss-Hermite quadrature and on a grid
//! (QuantLib's `MultidimIntegral` example).

use std::f64::consts::PI;

use rustingale::Result;
use rustingale::math::integrals::{
    DefaultPolicy, GaussianQuadMultidimIntegrator, Integrator, MultidimIntegral, TrapezoidIntegral,
};

const DIMENSION: usize = 3;

fn integrand(x: &[f64]) -> f64 {
    x.iter().map(|x| (-x * x).exp() * x.cos()).product()
}

fn main() -> Result<()> {
    let exact = ((-0.25_f64).exp() * PI.sqrt()).powi(3);

    // Good only for functions that decrease fast enough. Beyond three dimensions, fewer points
    // are needed for a sensible computing time.
    let quadrature = GaussianQuadMultidimIntegrator::new(DIMENSION, 15, 0.0)?;
    let by_quadrature = quadrature.integrate(integrand);

    let mut integrators: Vec<Box<dyn Integrator>> = Vec::new();
    for _ in 0..DIMENSION {
        integrators.push(Box::new(TrapezoidIntegral::<DefaultPolicy>::new(1e-4, 20)?));
    }
    let on_grid = MultidimIntegral::new(integrators)?.integrate(
        &integrand,
        &[-4.0; DIMENSION],
        &[4.0; DIMENSION],
    )?;

    println!("--------------");
    println!("Exact: {exact:.4}");
    println!("Quad: {by_quadrature:.4}");
    println!("Grid: {on_grid:.4}");
    Ok(())
}
