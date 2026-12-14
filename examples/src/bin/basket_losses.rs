//! The expected losses of a tranche of a small basket under several loss
//! models (QuantLib's `BasketLosses` example).

use std::sync::Arc;

use rustingale::experimental::{
    BaseCorrelationLossModel, BaseCorrelationSurface, Basket, BinomialLossModel,
    BoxMullerFactorSampler, ConditionalLossModel, ConstantLossModel, Copula, CreditName,
    FactorIntegration, GaussianCopulaPolicy, GaussianLhpLossModel, LatentModel,
    PolarStudentFactorSampler, PoolLossModel, SimulatedDefaultModel, SpotRecoveryModel,
    StudentCopulaOrders, StudentCopulaPolicy, TrancheLossModel,
};
use rustingale::math::interpolations::Bilinear;
use rustingale::math::randomnumbers::MersenneTwisterUniformRng;
use rustingale::time::calendars::Target;
use rustingale::time::daycounters::Actual365Fixed;
use rustingale::{
    BusinessDayConvention, Calendar, Date, DayCounter, FlatHazardRate, Month, Period, Real, Result,
    TimeUnit,
};
use rustingale_examples::General;

const HAZARD_RATES: [Real; 10] = [0.001, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09];
const NAMES: usize = HAZARD_RATES.len();
/// The correlation of the latent variables of any two names.
const CORRELATION: Real = 0.05;
const RECOVERY: Real = 0.4;
const SCENARIOS: usize = 100_000;
const SEED: u64 = 2_863_311_530;

fn actual_365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

/// The tranche from 3% to 6% of ten names with a notional of 100 each.
fn basket(today: Date) -> Result<Basket> {
    let names = HAZARD_RATES
        .iter()
        .enumerate()
        .map(|(i, &hazard_rate)| {
            let curve = FlatHazardRate::new(today, hazard_rate, actual_365());
            CreditName::new(format!("Acme{i}"), 100.0, Arc::new(curve))
        })
        .collect::<Result<_>>()?;
    Basket::new(today, names)?.with_tranche(0.03, 0.06)
}

/// Defaults with one systemic factor and constant recoveries.
fn constant_loss_model<C: Copula>(
    parameters: &C::Parameters,
    integration: FactorIntegration,
) -> Result<Arc<ConstantLossModel<C>>> {
    let latent =
        LatentModel::one_factor(CORRELATION, NAMES, parameters)?.with_integration(integration);
    Ok(Arc::new(ConstantLossModel::new(
        latent,
        vec![RECOVERY; NAMES],
    )?))
}

/// Defaults and recoveries with the same systemic factor.
fn spot_recovery_model<C: Copula>(parameters: &C::Parameters) -> Result<SpotRecoveryModel<C>> {
    let latent = LatentModel::one_factor(CORRELATION, 2 * NAMES, parameters)?;
    SpotRecoveryModel::new(latent, vec![RECOVERY; NAMES], 2.2)
}

/// The large homogeneous pool, with a correlation for each maturity and loss
/// level that happens to be always the same.
fn base_correlation_model(today: Date) -> Result<BaseCorrelationLossModel> {
    let surface = BaseCorrelationSurface::new(
        today,
        [1, 5]
            .map(|n| today + Period::new(n, TimeUnit::Years))
            .to_vec(),
        vec![0.03, 0.12],
        &[vec![CORRELATION; 2], vec![CORRELATION; 2]],
        actual_365(),
        &Bilinear,
    )?;
    Ok(BaseCorrelationLossModel::new(
        Arc::new(surface),
        |correlation| {
            let model = GaussianLhpLossModel::new(correlation, vec![RECOVERY; NAMES])?;
            Ok(Arc::new(model))
        },
    ))
}

fn main() -> Result<()> {
    let calendar = Calendar::new(Target::new());
    let today = Date::new(19, Month::March, 2014)?;
    let date = calendar.advance(
        today,
        60,
        TimeUnit::Months,
        BusinessDayConvention::Following,
        false,
    )?;
    let basket = basket(today)?;
    let print = |name: &str, model: &dyn TrancheLossModel| -> Result<()> {
        println!("{name} Expected 5-Yr Losses: ");
        println!("{}", General(model.expected_tranche_loss(&basket, date)?));
        Ok(())
    };
    println!();

    let large_pool = GaussianLhpLossModel::new(CORRELATION, vec![RECOVERY; NAMES])?;
    print("GLHP", &large_pool)?;

    let gaussian =
        constant_loss_model::<GaussianCopulaPolicy>(&(), FactorIntegration::GaussHermite)?;
    print(
        "Gaussian Binomial",
        &BinomialLossModel::new(Arc::clone(&gaussian)),
    )?;

    let orders = StudentCopulaOrders::one_factor(3, 3);
    let student =
        constant_loss_model::<StudentCopulaPolicy>(&orders, FactorIntegration::TRAPEZOID)?;
    print("T Binomial", &BinomialLossModel::new(Arc::clone(&student)))?;

    print(
        "G Inhomogeneous",
        &PoolLossModel::inhomogeneous(Arc::clone(&gaussian), 100)?,
    )?;

    let sampler = BoxMullerFactorSampler::new(MersenneTwisterUniformRng::new(SEED));
    print(
        "Random G",
        &SimulatedDefaultModel::with_sampler(&gaussian, SCENARIOS, sampler)?,
    )?;
    let sampler =
        PolarStudentFactorSampler::<MersenneTwisterUniformRng>::new(student.latent_model(), SEED)?;
    print(
        "Random T",
        &SimulatedDefaultModel::with_sampler(&student, SCENARIOS, sampler)?,
    )?;

    print(
        "Random Loss G",
        &SimulatedDefaultModel::with_random_recoveries(
            &spot_recovery_model::<GaussianCopulaPolicy>(&())?,
            SCENARIOS,
        )?,
    )?;
    print(
        "Random Loss T",
        &SimulatedDefaultModel::with_random_recoveries(
            &spot_recovery_model::<StudentCopulaPolicy>(&orders)?,
            SCENARIOS,
        )?,
    )?;

    print("Base Correlation GLHP", &base_correlation_model(today)?)
}
