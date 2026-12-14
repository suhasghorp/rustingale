//! Joint defaults of three names with Gaussian and Student-t factors,
//! integrated and simulated (QuantLib's `LatentModel` example).

use std::sync::Arc;

use rustingale::experimental::{
    Basket, ConstantLossModel, Copula, CreditName, DefaultCountModel, FactorIntegration,
    GaussianCopulaPolicy, LatentModel, SimulatedDefaultModel, StudentCopulaOrders,
    StudentCopulaPolicy,
};
use rustingale::time::calendars::Target;
use rustingale::time::daycounters::Actual365Fixed;
use rustingale::{
    BusinessDayConvention, Calendar, Date, DayCounter, FlatHazardRate, Month, Real, Result,
    TimeUnit,
};
use rustingale_examples::General;

const NAMES: usize = 3;
const CORRELATION: Real = 0.1;
const SCENARIOS: usize = 100_000;

/// Three names that default in a year with a probability of 1%.
fn basket(today: Date) -> Result<Basket> {
    let day_counter = DayCounter::new(Actual365Fixed::new());
    let names = (0..NAMES)
        .map(|i| {
            let hazard_rate = -(1.0_f64 - 0.01).ln();
            let curve = FlatHazardRate::new(today, hazard_rate, day_counter.clone());
            CreditName::new(format!("Acme{i}"), 100.0, Arc::new(curve))
        })
        .collect::<Result<_>>()?;
    Basket::new(today, names)
}

/// The recoveries are irrelevant in this example.
fn model<C: Copula>(
    parameters: &C::Parameters,
    integration: FactorIntegration,
) -> Result<ConstantLossModel<C>> {
    let latent =
        LatentModel::one_factor(CORRELATION, NAMES, parameters)?.with_integration(integration);
    ConstantLossModel::new(latent, vec![0.5; NAMES])
}

/// Prints the correlations of the defaults of each two names.
fn print_correlations(correlation: impl Fn(usize, usize) -> Result<Real>) -> Result<()> {
    for i in 0..NAMES {
        for j in 0..NAMES {
            print!("{} , ", General(correlation(i, j)?));
        }
        println!();
    }
    Ok(())
}

fn main() -> Result<()> {
    let calendar = Calendar::new(Target::new());
    let today = Date::new(19, Month::March, 2014)?;
    let in_months = |n| {
        calendar.advance(
            today,
            n,
            TimeUnit::Months,
            BusinessDayConvention::Following,
            false,
        )
    };
    let basket = basket(today)?;

    let gaussian = model::<GaussianCopulaPolicy>(&(), FactorIntegration::GaussHermite)?;
    // as far as we can be from the Gaussian: t factors of order 3
    let orders = StudentCopulaOrders::one_factor(3, 3);
    let student = model::<StudentCopulaPolicy>(&orders, FactorIntegration::TRAPEZOID)?;
    let simulated_gaussian = SimulatedDefaultModel::new(&gaussian, SCENARIOS)?;
    let simulated_student = SimulatedDefaultModel::new(&student, SCENARIOS)?;

    println!();
    println!(" Gaussian versus T prob of extreme event (random and integrable)-");
    let date = in_months(120)?;
    let models: [&dyn DefaultCountModel; 4] =
        [&gaussian, &student, &simulated_gaussian, &simulated_student];
    for n in 0..=NAMES {
        let probabilities = models
            .iter()
            .map(|model| Ok(General(model.probability_of_at_least(&basket, n, date)?).to_string()))
            .collect::<Result<Vec<_>>>()?;
        println!("-Prob of {n} events... {}", probabilities.join(" ** "));
    }

    println!();
    println!("-- Default correlations G,T,GRand,TRand--");
    println!("-----------------------------------------");
    let date = in_months(12)?;
    print_correlations(|i, j| gaussian.default_correlation(&basket, date, i, j))?;
    println!();
    print_correlations(|i, j| student.default_correlation(&basket, date, i, j))?;
    println!();
    print_correlations(|i, j| simulated_gaussian.default_correlation(&basket, date, i, j))?;
    println!();
    print_correlations(|i, j| simulated_student.default_correlation(&basket, date, i, j))
}
