//! The loss models of credit baskets, against the exact distribution of the
//! losses of small portfolios and values from QuantLib 1.44, which only tests
//! those in `cdo.rs` and `nthtodefault.rs`.

use std::sync::Arc;

use rustingale_core::{Real, Result};
use rustingale_experimental::{
    BaseCorrelationLossModel, BaseCorrelationSurface, Basket, BinomialLossModel,
    BoxMullerFactorSampler, ConditionalLossModel, ConstantLossModel, Copula, CreditName,
    DefaultCountModel, FactorDistribution, FactorIntegration, GaussianCopulaPolicy,
    GaussianLhpLossModel, IntegralCdoEngine, InverseFactorSampler, LatentModel, LossDistribution,
    LossDistributionModel, OneFactorCopulaPolicy, OneFactorDistributions,
    PolarStudentFactorSampler, PoolLossModel, RecursiveLossModel, SaddlePointLossModel,
    SimulatedDefaultModel, SpotRecoveryModel, StudentCopulaOrders, StudentCopulaPolicy,
    SyntheticCdo, SyntheticCdoTerms, TrancheLossModel, TrancheRiskModel,
};
use rustingale_instruments::{PricingEngine, ProtectionSide};
use rustingale_math::interpolations::{Bicubic, Bilinear};
use rustingale_math::randomnumbers::{MersenneTwisterUniformRng, RandomSequenceGenerator};
use rustingale_termstructures::credit::FlatHazardRate;
use rustingale_termstructures::yields::FlatForward;
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, MakeSchedule, Month, Period, TimeUnit,
};

const HAZARD_RATES: [Real; 10] = [0.001, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09];
const TRANCHES: [(Real, Real); 4] = [(0.03, 0.06), (0.0, 0.1), (0.1, 0.4), (0.0, 1.0)];

fn today() -> Date {
    Date::new(19, Month::March, 2014).unwrap()
}

fn in_five_years() -> Date {
    Date::new(19, Month::March, 2019).unwrap()
}

fn actual_365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

#[track_caller]
fn assert_close(calculated: Real, expected: Real, tolerance: Real) {
    assert!(
        (calculated - expected).abs() <= tolerance,
        "{calculated} instead of {expected}"
    );
}

fn basket(names: impl IntoIterator<Item = (Real, Real)>) -> Basket {
    let names = names
        .into_iter()
        .enumerate()
        .map(|(i, (notional, hazard_rate))| {
            let curve = FlatHazardRate::new(today(), hazard_rate, actual_365());
            CreditName::new(format!("Acme{i}"), notional, Arc::new(curve)).unwrap()
        })
        .collect();
    Basket::new(today(), names).unwrap()
}

/// A basket with the recovery of each name.
struct Portfolio {
    basket: Basket,
    recoveries: Vec<Real>,
}

impl Portfolio {
    /// The ten names of C++'s `BasketLosses` example.
    fn equal() -> Self {
        Self {
            basket: basket(HAZARD_RATES.map(|h| (100.0, h))),
            recoveries: vec![0.4; 10],
        }
    }

    fn unequal() -> Self {
        let notionals = [
            100.0, 50.0, 200.0, 80.0, 120.0, 150.0, 60.0, 90.0, 110.0, 40.0,
        ];
        Self {
            basket: basket(notionals.into_iter().zip(HAZARD_RATES)),
            recoveries: vec![0.4, 0.3, 0.5, 0.4, 0.2, 0.6, 0.4, 0.35, 0.45, 0.1],
        }
    }

    /// Names enough for their losses to look continuous.
    fn large() -> Self {
        Self {
            basket: basket((0..100).map(|i| {
                (
                    50.0 + Real::from(i * 37 % 100),
                    0.005 + 0.0005 * Real::from(i),
                )
            })),
            recoveries: (0..100).map(|i| 0.2 + 0.004 * Real::from(i)).collect(),
        }
    }

    fn tranche(&self, (attachment, detachment): (Real, Real)) -> Basket {
        self.basket
            .clone()
            .with_tranche(attachment, detachment)
            .unwrap()
    }

    fn model<C: Copula>(&self, latent: LatentModel<C>) -> Arc<ConstantLossModel<C>> {
        Arc::new(ConstantLossModel::new(latent, self.recoveries.clone()).unwrap())
    }

    /// Gaussian factors with a correlation of 0.05.
    fn gaussian(&self) -> Arc<ConstantLossModel<GaussianCopulaPolicy>> {
        self.model(LatentModel::one_factor(0.05, self.recoveries.len(), &()).unwrap())
    }

    fn student(&self) -> Arc<ConstantLossModel<StudentCopulaPolicy>> {
        let orders = StudentCopulaOrders::one_factor(3, 3);
        let latent = LatentModel::one_factor(0.05, self.recoveries.len(), &orders).unwrap();
        self.model(latent.with_integration(FactorIntegration::TRAPEZOID))
    }

    /// The probability of each combination of defaults.
    fn exact(&self, model: &ConstantLossModel<GaussianCopulaPolicy>) -> LossDistribution {
        let size = self.recoveries.len();
        let thresholds = model
            .default_thresholds(&self.basket, in_five_years())
            .unwrap();
        let defaults = |combination: usize, name: usize| combination >> name & 1 == 1;
        let probabilities = model
            .latent_model()
            .expected_values(1 << size, |factors, out| {
                let p: Vec<_> = (0..size)
                    .map(|i| model.conditional_default_probability(i, thresholds[i], factors))
                    .collect();
                for (combination, out) in out.iter_mut().enumerate() {
                    *out = (0..size)
                        .map(|i| {
                            if defaults(combination, i) {
                                p[i]
                            } else {
                                1.0 - p[i]
                            }
                        })
                        .product();
                }
            })
            .unwrap();
        let points = probabilities
            .into_iter()
            .enumerate()
            .map(|(combination, p)| {
                let loss = (0..size)
                    .filter(|&i| defaults(combination, i))
                    .map(|i| self.basket.names()[i].notional() * (1.0 - self.recoveries[i]))
                    .sum();
                (loss, p)
            })
            .collect();
        LossDistribution::new(points).unwrap()
    }

    fn expected_loss(&self) -> Real {
        self.basket
            .names()
            .iter()
            .zip(&self.recoveries)
            .map(|(name, recovery)| {
                let p = name.default_probability(in_five_years()).unwrap();
                name.notional() * (1.0 - recovery) * p
            })
            .sum()
    }
}

/// A known distribution as a loss model.
#[derive(Debug)]
struct Known(LossDistribution);

impl LossDistributionModel for Known {
    fn loss_distribution(&self, _: &Basket, _: Date) -> Result<LossDistribution> {
        Ok(self.0.clone())
    }
}

/// Checks the risk statistics of `model` against those of `exact`:
/// probabilities up to the first tolerance and amounts up to the second.
#[track_caller]
fn check_risk(
    model: &dyn TrancheRiskModel,
    exact: &dyn TrancheRiskModel,
    portfolio: &Portfolio,
    (probability, amount): (Real, Real),
) {
    let date = in_five_years();
    for tranche in TRANCHES {
        let basket = portfolio.tranche(tranche);
        for fraction in [0.0, 0.5, 0.9, 1.0] {
            assert_close(
                model
                    .probability_over_loss(&basket, date, fraction)
                    .unwrap(),
                exact
                    .probability_over_loss(&basket, date, fraction)
                    .unwrap(),
                probability,
            );
        }
        for p in [0.0, 0.3, 0.5, 0.9, 0.99] {
            assert_close(
                model.percentile(&basket, date, p).unwrap(),
                exact.percentile(&basket, date, p).unwrap(),
                amount,
            );
            assert_close(
                model.expected_shortfall(&basket, date, p).unwrap(),
                exact.expected_shortfall(&basket, date, p).unwrap(),
                amount,
            );
        }
    }
}

#[track_caller]
fn check_expected_losses(
    model: &dyn TrancheLossModel,
    exact: &LossDistribution,
    portfolio: &Portfolio,
    tolerance: Real,
) {
    for tranche in TRANCHES {
        let basket = portfolio.tranche(tranche);
        assert_close(
            model
                .expected_tranche_loss(&basket, in_five_years())
                .unwrap(),
            exact.tranche_expected_value(basket.attachment_amount(), basket.detachment_amount()),
            tolerance,
        );
    }
}

#[test]
fn recursive_model_is_exact_for_equal_losses() {
    let portfolio = Portfolio::equal();
    let model = RecursiveLossModel::new(portfolio.gaussian(), 1).unwrap();
    let exact = portfolio.exact(&portfolio.gaussian());
    check_expected_losses(&model, &exact, &portfolio, 1e-9);
    check_risk(&model, &Known(exact), &portfolio, (1e-12, 1e-7));

    // C++ is right in these cases
    let date = in_five_years();
    for (tranche, expected) in TRANCHES.into_iter().zip([
        26.110_967_661_6,
        75.993_439_471_6,
        40.265_197_916_5,
        116.287_990_119,
    ]) {
        let loss = model.expected_tranche_loss(&portfolio.tranche(tranche), date);
        assert_close(loss.unwrap(), expected, 1e-9);
    }
    for (p, percentile, shortfall) in [
        (0.5, 79.789_926_944_4, 150.608_908_796),
        (0.9, 194.630_025_209, 241.262_243_001),
        (0.99, 294.782_519_206, 329.567_673_887),
    ] {
        let value = model.percentile(&portfolio.basket, date, p).unwrap();
        assert_close(value, percentile, 1e-6);
        let value = model.expected_shortfall(&portfolio.basket, date, p);
        assert_close(value.unwrap(), shortfall, 2e-5);
    }
}

#[test]
fn recursive_model_rounds_unequal_losses_to_its_unit() {
    let portfolio = Portfolio::unequal();
    let exact = portfolio.exact(&portfolio.gaussian());
    let date = in_five_years();
    // C++'s values, with the same unit
    let model = RecursiveLossModel::new(portfolio.gaussian(), 100).unwrap();
    for (tranche, expected) in TRANCHES.into_iter().zip([
        23.405_571_757_8,
        73.155_958_215_1,
        35.326_134_099,
        108.514_174_104,
    ]) {
        let loss = model.expected_tranche_loss(&portfolio.tranche(tranche), date);
        assert_close(loss.unwrap(), expected, 1e-8);
    }
    check_expected_losses(&model, &exact, &portfolio, 0.02);
    // C++'s percentile for the portfolio here is 5.24 instead of 96
    let percentile = model.percentile(&portfolio.basket, date, 0.5).unwrap();
    assert_close(percentile, exact.percentile(0.5).unwrap(), 0.1);
    // and smaller units come closer
    let model = RecursiveLossModel::new(portfolio.gaussian(), 2_000).unwrap();
    check_expected_losses(&model, &exact, &portfolio, 1e-3);
}

#[test]
fn recursive_model_takes_names_that_lose_nothing() {
    let mut portfolio = Portfolio::equal();
    portfolio.recoveries = vec![1.0; 10];
    let model = RecursiveLossModel::new(portfolio.gaussian(), 10).unwrap();
    let date = in_five_years();
    let loss = model.expected_tranche_loss(&portfolio.basket, date);
    assert_close(loss.unwrap(), 0.0, 0.0);
    assert_close(
        model.percentile(&portfolio.basket, date, 0.9).unwrap(),
        0.0,
        0.0,
    );
}

#[test]
fn binomial_model_keeps_the_mean_and_the_variance() {
    for portfolio in [Portfolio::equal(), Portfolio::unequal()] {
        let exact = portfolio.exact(&portfolio.gaussian());
        let model = BinomialLossModel::new(portfolio.gaussian());
        let distribution = model
            .loss_distribution(&portfolio.basket, in_five_years())
            .unwrap();
        let mean = portfolio.expected_loss();
        assert_close(exact.expected_value(), mean, 1e-6);
        assert_close(distribution.expected_value(), mean, 1e-6);
        let variance = |distribution: &LossDistribution| -> Real {
            let points = distribution.points().iter();
            points.map(|(loss, p)| p * (loss - mean).powi(2)).sum()
        };
        // up to the variance of the average loss given the factor
        let ratio = variance(&distribution) / variance(&exact);
        assert_close(ratio, 1.0, 0.05);
    }
    // C++ with its variance adjustment corrected has 26.1500709479; as it is,
    // 25.8297339111. The exact value is 26.111
    let portfolio = Portfolio::equal();
    let loss = |model: &dyn TrancheLossModel| {
        let basket = portfolio.tranche((0.03, 0.06));
        model
            .expected_tranche_loss(&basket, in_five_years())
            .unwrap()
    };
    let model = BinomialLossModel::new(portfolio.gaussian());
    assert_close(loss(&model), 26.150_070_947_9, 1e-9);
    // close to C++'s with the step of the losses corrected too
    let model = BinomialLossModel::new(portfolio.student());
    assert_close(loss(&model), 25.945_8, 5e-4);
}

#[test]
fn binomial_model_is_exact_for_equal_names() {
    let portfolio = Portfolio {
        basket: basket([(100.0, 0.05); 10]),
        recoveries: vec![0.4; 10],
    };
    let model = BinomialLossModel::new(portfolio.gaussian());
    let exact = portfolio.exact(&portfolio.gaussian());
    check_expected_losses(&model, &exact, &portfolio, 1e-8);
    check_risk(&model, &Known(exact), &portfolio, (1e-10, 1e-5));
}

#[test]
fn binomial_model_takes_many_names_that_almost_surely_default() {
    // the probability of no defaults underflows
    let portfolio = Portfolio {
        basket: basket([(1.0, 1.0); 400]),
        recoveries: vec![0.0; 400],
    };
    let model = BinomialLossModel::new(portfolio.gaussian());
    let distribution = model
        .loss_distribution(&portfolio.basket, in_five_years())
        .unwrap();
    assert_close(
        distribution.expected_value(),
        portfolio.expected_loss(),
        1e-4,
    );
}

#[test]
fn pool_model_distribution_matches_the_exact_one() {
    let portfolio = Portfolio::equal();
    let exact = Known(portfolio.exact(&portfolio.gaussian()));
    for model in [
        PoolLossModel::homogeneous(portfolio.gaussian(), 100).unwrap(),
        PoolLossModel::inhomogeneous(portfolio.gaussian(), 100).unwrap(),
    ] {
        // the factor is cut off at 5
        check_risk(&model, &exact, &portfolio, (1e-5, 0.02));
    }
    let portfolio = Portfolio::unequal();
    let exact = portfolio.exact(&portfolio.gaussian());
    let model = PoolLossModel::inhomogeneous(portfolio.gaussian(), 2_000).unwrap();
    let distribution = model
        .loss_distribution(&portfolio.basket, in_five_years())
        .unwrap();
    for loss in [0.0, 50.0, 101.0, 203.0] {
        let p = distribution.probability_over(loss);
        assert_close(p, exact.probability_over(loss), 5e-3);
    }
    for p in [0.5, 0.9, 0.99] {
        let percentile = distribution.percentile(p).unwrap();
        assert_close(percentile, exact.percentile(p).unwrap(), 0.5);
    }
}

#[test]
fn large_pool_has_quantlib_risk() {
    let portfolio = Portfolio::unequal();
    let model = GaussianLhpLossModel::new(0.05, portfolio.recoveries.clone()).unwrap();
    let date = in_five_years();
    for (tranche, over, risk) in [
        (
            (0.1, 0.4),
            [0.555_052_209_799, 0.000_782_037_925_229],
            [
                (0.5, 4.832_840_361_02, 36.736_134_846_3),
                (0.9, 56.309_686_631_8, 78.630_146_940_8),
                (0.99, 106.269_708_779, 123.843_980_509),
            ],
        ),
        (
            (0.0, 1.0),
            [1.0, 0.0],
            [
                (0.5, 104.832_840_361, 136.736_134_905),
                (0.9, 156.309_686_632, 178.630_147_522),
                (0.99, 206.269_708_779, 223.843_981_336),
            ],
        ),
    ] {
        let basket = portfolio.tranche(tranche);
        for (fraction, expected) in [0.0, 0.5].into_iter().zip(over) {
            let p = model.probability_over_loss(&basket, date, fraction);
            assert_close(p.unwrap(), expected, 1e-9);
        }
        for (p, percentile, shortfall) in risk {
            let value = model.percentile(&basket, date, p).unwrap();
            assert_close(value, percentile, 1e-6);
            let value = model.expected_shortfall(&basket, date, p).unwrap();
            assert_close(value, shortfall, 1e-4);
        }
    }
}

#[test]
fn saddle_point_model_is_accurate_for_large_portfolios() {
    let portfolio = Portfolio::large();
    let model = SaddlePointLossModel::new(portfolio.gaussian());
    let reference = RecursiveLossModel::new(portfolio.gaussian(), 2_000).unwrap();
    let date = in_five_years();
    let distribution = reference
        .loss_distribution(&portfolio.basket, date)
        .unwrap();
    let notional = portfolio.basket.notional();
    for tranche in [
        (0.0, 0.03),
        (0.03, 0.06),
        (0.06, 0.1),
        (0.1, 0.2),
        (0.0, 1.0),
    ] {
        let basket = portfolio.tranche(tranche);
        let expected = distribution
            .tranche_expected_value(basket.attachment_amount(), basket.detachment_amount());
        let loss = model.expected_tranche_loss(&basket, date).unwrap();
        assert_close(loss, expected, 2e-5 * notional);
    }
    let whole = &portfolio.basket;
    assert_close(
        model.expected_tranche_loss(whole, date).unwrap(),
        portfolio.expected_loss(),
        1e-5 * notional,
    );
    for fraction in [0.01, 0.05, 0.1, 0.15, 0.2] {
        let loss = fraction * notional;
        let p = model
            .probability_over_portfolio_loss(whole, date, loss)
            .unwrap();
        assert_close(p, distribution.probability_over(loss), 2e-3);
        // the density is the slope of the probability
        let h = 1e-4 * notional;
        let p = |loss| {
            model
                .probability_over_portfolio_loss(whole, date, loss)
                .unwrap()
        };
        let slope = (p(loss - h) - p(loss + h)) / (2.0 * h);
        let density = model.loss_density(whole, date, loss).unwrap();
        assert_close(density / slope, 1.0, 0.02);
    }
    for p in [0.5, 0.9, 0.99, 0.999] {
        let percentile = model.percentile(whole, date, p).unwrap();
        let expected = distribution.percentile(p).unwrap();
        assert_close(percentile, expected, 1e-3 * notional);
        let shortfall = model.expected_shortfall(whole, date, p).unwrap();
        let expected = distribution.expected_shortfall(p).unwrap();
        assert_close(shortfall, expected, 1e-3 * notional);
    }
}

#[test]
fn saddle_point_split_is_the_sensitivity_of_the_percentile() {
    let portfolio = Portfolio::large();
    let model = SaddlePointLossModel::new(portfolio.gaussian());
    let date = in_five_years();
    let p = 0.99;
    let percentile = model.percentile(&portfolio.basket, date, p).unwrap();
    let split = model
        .split_loss(&portfolio.basket, date, percentile)
        .unwrap();
    assert_close(split.iter().sum(), percentile, 1e-6);
    for name in [10, 60, 99] {
        // homogeneous of degree one: each contributes its notional times the
        // derivative with respect to it
        let bumped = |factor: Real| {
            let names = (0..100).map(|i| {
                let notional = 50.0 + Real::from(i * 37 % 100);
                let factor = if i == name { factor } else { 1.0 };
                (notional * factor, 0.005 + 0.0005 * Real::from(i))
            });
            model.percentile(&basket(names), date, p).unwrap()
        };
        let derivative = (bumped(1.02) - bumped(0.98)) / 0.04;
        let contribution = split[usize::try_from(name).unwrap()];
        assert_close(contribution / derivative, 1.0, 0.03);
    }
}

#[test]
fn saddle_point_model_handles_extreme_losses() {
    // a name that cannot default, and more than can be lost
    let portfolio = Portfolio {
        basket: basket([(100.0, 0.0), (100.0, 0.02), (50.0, 0.03)]),
        recoveries: vec![0.4; 3],
    };
    let model = SaddlePointLossModel::new(portfolio.gaussian());
    let date = in_five_years();
    let over = |loss| {
        model
            .probability_over_portfolio_loss(&portfolio.basket, date, loss)
            .unwrap()
    };
    let some = 1.0 - over(0.0);
    let exact = portfolio.exact(&portfolio.gaussian());
    assert_close(some, 1.0 - exact.probability_over(0.0), 1e-10);
    assert_close(over(90.0), 0.0, 0.0);
    assert_close(over(1_000.0), 0.0, 0.0);
    assert!(model.split_loss(&portfolio.basket, date, 91.0).is_err());
    let density = model.loss_density(&portfolio.basket, date, 91.0).unwrap();
    assert_close(density, 0.0, 0.0);
}

#[test]
fn simulated_risk_agrees_with_the_exact_one() {
    let portfolio = Portfolio::unequal();
    let exact = portfolio.exact(&portfolio.gaussian());
    let model = SimulatedDefaultModel::new(&portfolio.gaussian(), 100_000).unwrap();
    let date = in_five_years();
    check_expected_losses(&model, &exact, &portfolio, 0.05);
    for tranche in TRANCHES {
        let basket = portfolio.tranche(tranche);
        let (a, d) = (basket.attachment_amount(), basket.detachment_amount());
        for fraction in [0.0, 0.5, 0.9] {
            let p = model
                .probability_over_loss(&basket, date, fraction)
                .unwrap();
            let loss = a + fraction * (d - a) + 1e-9;
            assert_close(p, exact.probability_over(loss), 1e-3);
        }
        let interval = model
            .expected_tranche_loss_interval(&basket, date, 0.95)
            .unwrap();
        let loss = exact.tranche_expected_value(a, d);
        assert!(
            interval.lower < loss && loss < interval.upper,
            "{interval:?}"
        );
        let value = model.expected_tranche_loss(&basket, date).unwrap();
        assert_close(interval.value, value, 1e-9);
    }
    // the exact percentile is the first loss with as much probability below
    for p in [0.2, 0.5, 0.9, 0.99] {
        let mut cumulative = 0.0;
        let expected = exact
            .points()
            .iter()
            .find(|(_, q)| {
                cumulative += q;
                cumulative >= p
            })
            .unwrap()
            .0;
        let value = model.percentile(&portfolio.basket, date, p).unwrap();
        assert_close(value, expected, 1.5);
        let interval = model
            .percentile_interval(&portfolio.basket, date, p, 0.95)
            .unwrap();
        assert_close(interval.value, value, 0.0);
        assert!(interval.lower <= value && value <= interval.upper);
        assert!(interval.upper - interval.lower < 10.0);
        let shortfall: Real = exact
            .points()
            .iter()
            .map(|(loss, q)| (loss - expected).max(0.0) * q)
            .sum();
        let value = model
            .expected_shortfall(&portfolio.basket, date, p)
            .unwrap();
        assert_close(value, expected + shortfall / (1.0 - p), 0.5);
    }
    let limits = [0.0, 1.0].map(|p| model.percentile(&portfolio.basket, date, p).unwrap());
    assert_close(limits[0], 0.0, 0.0);
    let distribution = model.loss_distribution(&portfolio.basket, date).unwrap();
    assert_close(limits[1], distribution.points().last().unwrap().0, 1e-9);
    assert_close(
        distribution.expected_value(),
        portfolio.expected_loss(),
        0.1,
    );
}

#[test]
fn simulated_order_of_defaults() {
    let portfolio = Portfolio::equal();
    let constant = portfolio.gaussian();
    let model = SimulatedDefaultModel::new(&constant, 20_000).unwrap();
    let date = in_five_years();
    let basket = &portfolio.basket;
    let mut marginal = [0.0; 10];
    for n in 1..=10 {
        let each = model.probabilities_of_being_nth(basket, n, date).unwrap();
        let expected = model.probability_of_at_least(basket, n, date).unwrap();
        assert_close(each.iter().sum(), expected, 1e-12);
        for (total, p) in marginal.iter_mut().zip(each) {
            *total += p;
        }
    }
    for (name, p) in basket.names().iter().zip(marginal) {
        assert_close(p, name.default_probability(date).unwrap(), 2e-3);
    }
    // for independent names with constant hazard rates the first to default
    // is each of them in proportion to its rate
    let independent =
        portfolio.model(LatentModel::<GaussianCopulaPolicy>::one_factor(0.0, 10, &()).unwrap());
    let model = SimulatedDefaultModel::new(&independent, 50_000).unwrap();
    let first = model.probabilities_of_being_nth(basket, 1, date).unwrap();
    let total: Real = HAZARD_RATES.iter().sum();
    let any = 1.0 - (-total * 1826.0 / 365.0).exp();
    for (p, hazard_rate) in first.iter().zip(HAZARD_RATES) {
        assert_close(*p, any * hazard_rate / total, 3e-3);
    }
    assert!(model.probabilities_of_being_nth(basket, 0, date).is_err());
    assert!(model.probabilities_of_being_nth(basket, 11, date).is_err());

    let simulated = SimulatedDefaultModel::new(&constant, 100_000).unwrap();
    let expected = constant.default_correlation(basket, date, 8, 9).unwrap();
    let value = simulated.default_correlation(basket, date, 8, 9).unwrap();
    assert_close(value, expected, 3e-3);
    let own = simulated.default_correlation(basket, date, 8, 8).unwrap();
    assert_close(own, 1.0, 1e-12);
}

#[test]
fn simulated_split_agrees_with_the_saddle_point() {
    let portfolio = Portfolio::large();
    let simulated = SimulatedDefaultModel::new(&portfolio.gaussian(), 20_000).unwrap();
    let date = in_five_years();
    let basket = &portfolio.basket;
    let loss = simulated.percentile(basket, date, 0.95).unwrap();
    let split = simulated.split_loss(basket, date, loss, 0.99).unwrap();
    let total: Real = split.iter().map(|share| share.value).sum();
    assert_close(total, 1.0, 1e-12);
    // losses from the percentile on are close to their average
    let average = simulated.expected_shortfall(basket, date, 0.95).unwrap();
    let model = SaddlePointLossModel::new(portfolio.gaussian());
    let expected = model.split_loss(basket, date, average).unwrap();
    let inside = split
        .iter()
        .zip(&expected)
        .filter(|(share, loss)| {
            let expected = *loss / average;
            share.lower < expected && expected < share.upper
        })
        .count();
    assert!(inside >= 90, "{inside} shares of 100");

    // in a mezzanine tranche the last to default take the losses
    let basket = portfolio.tranche((0.1, 0.2));
    let split = simulated.split_loss(&basket, date, 1.0, 0.99).unwrap();
    let total: Real = split.iter().map(|share| share.value).sum();
    assert_close(total, 1.0, 1e-12);
    assert!(simulated.split_loss(&basket, date, 0.0, 0.99).is_err());
    let all = basket.tranche_notional() * 1.1;
    assert!(simulated.split_loss(&basket, date, all, 0.99).is_err());
}

#[test]
fn samplers_agree_on_the_losses() {
    let portfolio = Portfolio::equal();
    let basket = portfolio.tranche((0.03, 0.06));
    let twister = || MersenneTwisterUniformRng::new(2_863_311_530);
    let loss = |model: SimulatedDefaultModel| {
        model
            .expected_tranche_loss(&basket, in_five_years())
            .unwrap()
    };
    // the values of C++ with its faults corrected
    let model = portfolio.gaussian();
    let sampler = BoxMullerFactorSampler::new(twister());
    let model = SimulatedDefaultModel::with_sampler(&model, 100_000, sampler).unwrap();
    assert_close(loss(model), 26.116_2, 1e-9);
    let model = portfolio.student();
    let sampler = PolarStudentFactorSampler::<MersenneTwisterUniformRng>::new(
        model.latent_model(),
        2_863_311_530,
    )
    .unwrap();
    let simulated = SimulatedDefaultModel::with_sampler(&model, 100_000, sampler).unwrap();
    assert_close(loss(simulated), 25.945_2, 1e-9);
    // C++ has 28.2459; the integral is 25.93
    let integrated = RecursiveLossModel::new(model, 1).unwrap();
    let integrated = integrated.expected_tranche_loss(&basket, in_five_years());
    assert_close(integrated.unwrap(), 25.945_2, 0.1);

    // a sampler for other factors
    let model = portfolio.gaussian();
    let sequence = RandomSequenceGenerator::new(5, twister()).unwrap();
    let sampler = InverseFactorSampler::new(sequence);
    assert!(SimulatedDefaultModel::with_sampler(&model, 10, sampler).is_err());
    assert!(SimulatedDefaultModel::new(&model, 0).is_err());
}

#[test]
fn default_times_match_quantlib() {
    let portfolio = Portfolio::unequal();
    let model =
        portfolio.model(LatentModel::<GaussianCopulaPolicy>::one_factor(0.3, 10, &()).unwrap());
    let sequence = RandomSequenceGenerator::new(11, MersenneTwisterUniformRng::new(42)).unwrap();
    let sampler = InverseFactorSampler::new(sequence);
    let model = SimulatedDefaultModel::with_sampler(&model, 4, sampler).unwrap();
    // in twenty years; C++ gives 21 to names that do not default
    let times = model
        .default_times(&portfolio.basket, today() + 7_300)
        .unwrap();
    let expected = [
        [
            21.0,
            21.0,
            9.688_097_587_37,
            21.0,
            21.0,
            14.410_780_313_9,
            11.955_651_327_2,
            2.382_722_270_6,
            6.101_825_019_23,
            1.852_966_261_87,
        ],
        [
            21.0,
            21.0,
            21.0,
            5.191_646_720_26,
            9.382_076_892_99,
            1.138_541_299_39,
            8.617_503_158_69,
            6.216_935_177_82,
            0.100_013_389_476,
            0.238_623_524_896,
        ],
        [
            21.0,
            21.0,
            21.0,
            21.0,
            1.358_228_819_53,
            18.637_283_822_2,
            21.0,
            13.382_123_962_1,
            21.0,
            14.386_090_036_8,
        ],
        [
            21.0,
            2.929_211_998_44,
            21.0,
            2.244_563_329_09,
            11.963_765_003_6,
            17.451_622_152,
            17.634_416_048_8,
            9.267_991_153_76,
            3.210_412_941_09,
            1.243_749_081_41,
        ],
    ];
    for (times, expected) in times.iter().zip(expected) {
        for (time, expected) in times.iter().zip(expected) {
            assert_close(time.unwrap_or(21.0), expected, 2e-8);
        }
    }
}

/// A model of correlated recoveries of ten equal names with two factors.
fn spot_recovery(recovery: Real) -> SpotRecoveryModel<GaussianCopulaPolicy> {
    let mut weights = vec![vec![0.3, 0.4]; 10];
    weights.extend(vec![vec![0.5, -0.2]; 10]);
    let latent = LatentModel::new(weights, &()).unwrap();
    SpotRecoveryModel::new(latent, vec![recovery; 10], 2.2).unwrap()
}

#[test]
fn random_recoveries_keep_the_expected_loss() {
    let portfolio = Portfolio::equal();
    for recovery in [0.1, 0.4, 0.8] {
        let model = spot_recovery(recovery);
        let thresholds = model
            .default_thresholds(&portfolio.basket, in_five_years())
            .unwrap();
        for name in [0, 4, 9] {
            let loss = model.latent_model().expected_value(|factors| {
                let p = model.conditional_default_probability(name, thresholds[name], factors);
                p * (1.0 - model.conditional_recovery(name, thresholds[name], factors))
            });
            let p = portfolio.basket.names()[name].default_probability(in_five_years());
            assert_close(loss.unwrap() / (p.unwrap() * (1.0 - recovery)), 1.0, 1e-4);
        }
    }
    // the certain ones stay so
    for recovery in [0.0, 1.0] {
        let model = spot_recovery(recovery);
        let expected = model.conditional_recovery(0, Some(-1.0), &[0.5, 0.5]);
        assert_close(expected, recovery, 1e-12);
    }
}

#[test]
fn random_recoveries_are_low_when_defaults_are_many() {
    let portfolio = Portfolio::equal();
    let correlated = spot_recovery(0.4);
    let mut weights = vec![vec![0.3, 0.4]; 10];
    weights.extend(vec![vec![0.0, 0.0]; 10]);
    let latent = LatentModel::<GaussianCopulaPolicy>::new(weights, &()).unwrap();
    let independent = SpotRecoveryModel::new(latent, vec![0.4; 10], 2.2).unwrap();
    let mut positive = vec![vec![0.3, 0.4]; 10];
    positive.extend(vec![vec![0.6, 0.6]; 10]);
    let latent = LatentModel::<GaussianCopulaPolicy>::new(positive, &()).unwrap();
    let dependent = SpotRecoveryModel::new(latent, vec![0.4; 10], 2.2).unwrap();
    let date = in_five_years();
    let senior = portfolio.tranche((0.3, 0.6));
    let simulate = |model: &SpotRecoveryModel<GaussianCopulaPolicy>| {
        SimulatedDefaultModel::with_random_recoveries(model, 50_000).unwrap()
    };
    for model in [&correlated, &independent, &dependent] {
        let loss = simulate(model).expected_tranche_loss(&portfolio.basket, date);
        assert_close(loss.unwrap() / portfolio.expected_loss(), 1.0, 0.01);
        // the integrated models agree with the simulation
        let simulated = simulate(model)
            .expected_tranche_loss(&senior, date)
            .unwrap();
        let shared = Arc::new(model.clone());
        let saddle = SaddlePointLossModel::new(Arc::clone(&shared));
        let saddle = saddle.expected_tranche_loss(&senior, date).unwrap();
        assert_close(saddle / simulated, 1.0, 0.25);
        let binomial = BinomialLossModel::new(shared);
        let total = binomial.expected_tranche_loss(&portfolio.basket, date);
        assert_close(total.unwrap() / portfolio.expected_loss(), 1.0, 1e-4);
    }
    let losses = [&independent, &dependent].map(|model| {
        simulate(model)
            .expected_tranche_loss(&senior, date)
            .unwrap()
    });
    assert!(losses[1] > 1.2 * losses[0], "{losses:?}");
}

#[test]
fn random_losses_match_corrected_quantlib() {
    let portfolio = Portfolio::equal();
    let basket = portfolio.tranche((0.03, 0.06));
    let loss = |model: SimulatedDefaultModel| {
        model
            .expected_tranche_loss(&basket, in_five_years())
            .unwrap()
    };
    let latent = LatentModel::<GaussianCopulaPolicy>::one_factor(0.05, 20, &()).unwrap();
    let model = SpotRecoveryModel::new(latent, vec![0.4; 10], 2.2).unwrap();
    let model = SimulatedDefaultModel::with_random_recoveries(&model, 100_000).unwrap();
    assert_close(loss(model), 24.059_469_516_6, 1e-8);
    let orders = StudentCopulaOrders::one_factor(3, 3);
    let latent = LatentModel::<StudentCopulaPolicy>::one_factor(0.05, 20, &orders).unwrap();
    let model = SpotRecoveryModel::new(latent, vec![0.4; 10], 2.2).unwrap();
    let model = SimulatedDefaultModel::with_random_recoveries(&model, 100_000).unwrap();
    assert_close(loss(model), 23.644_332_187_5, 1e-4);
}

fn base_correlations(correlations: &[Vec<Real>], bicubic: bool) -> Result<BaseCorrelationSurface> {
    let maturities = [1, 5, 10]
        .map(|n| today() + Period::new(n, TimeUnit::Years))
        .to_vec();
    let interpolator: &dyn rustingale_math::interpolations::Interpolator2D =
        if bicubic { &Bicubic } else { &Bilinear };
    BaseCorrelationSurface::new(
        today(),
        maturities,
        vec![0.03, 0.06, 0.12],
        correlations,
        actual_365(),
        interpolator,
    )
}

#[test]
fn base_correlations_price_each_end_of_a_tranche() {
    let portfolio = Portfolio::unequal();
    let recoveries = portfolio.recoveries.clone();
    let date = in_five_years();
    let model = |correlations: &[Vec<Real>], bicubic| {
        let recoveries = recoveries.clone();
        let surface = base_correlations(correlations, bicubic).unwrap();
        BaseCorrelationLossModel::new(Arc::new(surface), move |correlation| {
            Ok(Arc::new(GaussianLhpLossModel::new(
                correlation,
                recoveries.clone(),
            )?))
        })
    };
    let equity = |correlation, detachment| {
        GaussianLhpLossModel::new(correlation, recoveries.clone())
            .unwrap()
            .expected_tranche_loss(&portfolio.tranche((0.0, detachment)), date)
            .unwrap()
    };
    // the same correlation everywhere: that of the model
    for bicubic in [false, true] {
        let flat = model(&[vec![0.2; 3], vec![0.2; 3], vec![0.2; 3]], bicubic);
        for tranche in TRANCHES {
            let basket = portfolio.tranche(tranche);
            let expected = GaussianLhpLossModel::new(0.2, recoveries.clone())
                .unwrap()
                .expected_tranche_loss(&basket, date)
                .unwrap();
            let loss = flat.expected_tranche_loss(&basket, date).unwrap();
            assert_close(loss, expected, 1e-9);
        }
    }
    // a row for each loss level
    let skew = [
        vec![0.1, 0.2, 0.3],
        vec![0.2, 0.3, 0.4],
        vec![0.4, 0.5, 0.6],
    ];
    let loss = model(&skew, false).expected_tranche_loss(&portfolio.tranche((0.03, 0.06)), date);
    assert_close(loss.unwrap(), equity(0.3, 0.06) - equity(0.2, 0.03), 1e-10);
    let surface = base_correlations(&skew, false).unwrap();
    let end = today() + Period::new(1, TimeUnit::Years);
    assert_close(surface.correlation(end, 0.12).unwrap(), 0.4, 1e-12);
    assert_close(surface.correlation(end, 0.09).unwrap(), 0.3, 1e-12);

    assert!(base_correlations(&skew[..2], false).is_err());
    let short = [vec![0.1, 0.2], vec![0.2, 0.3], vec![0.4, 0.5]];
    assert!(base_correlations(&short, false).is_err());
    let bad = [
        vec![0.1, 0.2, 1.3],
        vec![0.2, 0.3, 0.4],
        vec![0.4, 0.5, 0.6],
    ];
    assert!(base_correlations(&bad, false).is_err());
    let surface = |maturities, levels| {
        BaseCorrelationSurface::new(
            today(),
            maturities,
            levels,
            &[vec![0.1; 2], vec![0.1; 2]],
            actual_365(),
            &Bilinear,
        )
    };
    let dates = vec![today() + 100, today() + 200];
    assert!(surface(dates.clone(), vec![0.1, 0.2]).is_ok());
    assert!(surface(vec![today(), today() + 200], vec![0.1, 0.2]).is_err());
    assert!(surface(dates.clone(), vec![0.2, 0.1]).is_err());
    assert!(surface(dates, vec![0.2, 1.1]).is_err());
}

const fn distributions(
    systemic: FactorDistribution,
    idiosyncratic: FactorDistribution,
) -> OneFactorDistributions {
    OneFactorDistributions {
        systemic,
        idiosyncratic,
    }
}

#[test]
fn one_factor_copulas_agree_with_the_others() {
    use FactorDistribution::{Gaussian, Student};
    let check = |copula: &OneFactorCopulaPolicy, other: &dyn Fn(Real) -> Real| {
        for y in [-12.0, -4.0, -1.5, -0.2, 0.0, 1.0, 5.0] {
            let expected = other(y);
            let tolerance = 1e-11 * (1.0 + 1e2 * expected);
            assert_close(copula.cumulative_latent(y, 0), expected, tolerance);
        }
        for p in [1e-9, 0.01, 0.2, 0.5, 0.7, 0.999] {
            let y = copula.inverse_cumulative_latent(p, 0).unwrap();
            assert_close(copula.cumulative_latent(y, 0), p, 1e-13);
        }
        assert!(copula.inverse_cumulative_latent(0.0, 0).is_err());
    };
    for weight in [0.0, 0.1, 0.5, 0.8, 0.99] {
        let weights = [vec![weight]];
        let copula =
            OneFactorCopulaPolicy::new(&weights, &distributions(Gaussian, Gaussian)).unwrap();
        check(&copula, &|y| GaussianCopulaPolicy.cumulative_latent(y, 0));
        let copula =
            OneFactorCopulaPolicy::new(&weights, &distributions(Student(5), Student(3))).unwrap();
        let orders = StudentCopulaOrders::one_factor(5, 3);
        let student = StudentCopulaPolicy::new(&weights, &orders).unwrap();
        check(&copula, &|y| student.cumulative_latent(y, 0));
    }
    let new = |weights: &[Vec<Real>], systemic| {
        OneFactorCopulaPolicy::new(weights, &distributions(systemic, Gaussian))
    };
    assert!(new(&[vec![0.1, 0.2]], Gaussian).is_err());
    assert!(new(&[vec![0.1]], Student(2)).is_err());
}

#[test]
fn one_factor_copulas_match_quantlib() {
    use FactorDistribution::{Gaussian, Student};
    // C++ tabulates the distributions with an accuracy of some 1e-3: the
    // correlation, the values at -1.5 and 1, the quantile of 0.2 and the
    // probability given that and a factor of -1
    for (systemic, idiosyncratic, correlation, expected) in [
        (
            Student(4),
            Student(5),
            0.3,
            [0.057_192_6, 0.866_713_8, -0.741_863_5, 0.388_280_7],
        ),
        (
            Gaussian,
            Student(5),
            0.3,
            [0.059_168_0, 0.858_958_0, -0.775_147_6, 0.369_973_5],
        ),
        (
            Student(4),
            Gaussian,
            0.3,
            [0.063_405_9, 0.847_752_0, -0.818_313_5, 0.373_189_3],
        ),
        (
            Student(4),
            Student(5),
            0.6,
            [0.055_907_3, 0.869_041_1, -0.732_854_7, 0.532_297_7],
        ),
        (
            Gaussian,
            Student(5),
            0.6,
            [0.063_516_1, 0.848_244_5, -0.816_066_7, 0.467_912_1],
        ),
        (
            Student(4),
            Gaussian,
            0.6,
            [0.057_463_2, 0.860_540_9, -0.770_581_1, 0.502_532_9],
        ),
    ] {
        let parameters = distributions(systemic, idiosyncratic);
        let model = LatentModel::<OneFactorCopulaPolicy>::one_factor(correlation, 1, &parameters);
        let model = model.unwrap();
        let copula = model.copula();
        let quantile = copula.inverse_cumulative_latent(0.2, 0).unwrap();
        let values = [
            copula.cumulative_latent(-1.5, 0),
            copula.cumulative_latent(1.0, 0),
            quantile,
            model.conditional_cumulative(0, quantile, &[-1.0]),
        ];
        for (value, expected) in values.into_iter().zip(expected) {
            assert_close(value, expected, 6e-3);
        }
    }
}

#[test]
fn one_factor_copulas_price_the_older_cdo() {
    use FactorDistribution::{Gaussian, Student};
    let portfolio = Portfolio {
        recoveries: vec![0.4; 10],
        ..Portfolio::unequal()
    };
    let schedule = MakeSchedule::new()
        .from(today())
        .to(today() + Period::new(5, TimeUnit::Years))
        .with_tenor(Period::new(3, TimeUnit::Months))
        .with_calendar(Calendar::new(Target::new()))
        .forwards()
        .build()
        .unwrap();
    // the premium and the protection of C++'s CDO class; it gives the losses
    // of a bucket their middle value, with an error of some 1%
    for (parameters, tranche, premium, protection) in [
        (
            distributions(Gaussian, Gaussian),
            (0.0, 0.1),
            14.207_373_410_4,
            57.176_630_722,
        ),
        (
            distributions(Gaussian, Gaussian),
            (0.1, 0.25),
            30.446_499_267_2,
            33.299_977_843_8,
        ),
        (
            distributions(Student(4), Student(5)),
            (0.0, 0.1),
            14.166_325_299_9,
            57.776_591_786_7,
        ),
        (
            distributions(Student(4), Student(5)),
            (0.1, 0.25),
            30.689_329_896_4,
            31.842_569_241_4,
        ),
    ] {
        let latent = LatentModel::<OneFactorCopulaPolicy>::one_factor(0.3, 10, &parameters);
        let model = PoolLossModel::inhomogeneous(portfolio.model(latent.unwrap()), 1_000)
            .unwrap()
            .with_integration(-10.0, 10.0, 400)
            .unwrap();
        let cdo = SyntheticCdo::new(
            Arc::new(portfolio.tranche(tranche)),
            schedule.clone(),
            SyntheticCdoTerms {
                side: ProtectionSide::Seller,
                upfront_rate: 0.0,
                running_rate: 0.05,
                day_counter: DayCounter::new(Actual360::new()),
                payment_convention: BusinessDayConvention::Unadjusted,
                notional: None,
            },
        )
        .unwrap();
        let discount = FlatForward::continuous(today(), 0.04, actual_365()).unwrap();
        let engine = IntegralCdoEngine::new(Arc::new(model), Arc::new(discount), today());
        let results = engine.calculate(&cdo).unwrap();
        assert_close(results.premium_leg_npv / premium, 1.0, 0.01);
        assert_close(-results.protection_leg_npv / protection, 1.0, 0.015);
    }
}

#[test]
fn bad_inputs_are_refused() {
    let portfolio = Portfolio::equal();
    let date = in_five_years();
    let basket = &portfolio.basket;
    let models: [Box<dyn TrancheRiskModel>; 5] = [
        Box::new(GaussianLhpLossModel::new(0.1, vec![0.4; 10]).unwrap()),
        Box::new(BinomialLossModel::new(portfolio.gaussian())),
        Box::new(RecursiveLossModel::new(portfolio.gaussian(), 1).unwrap()),
        Box::new(SaddlePointLossModel::new(portfolio.gaussian())),
        Box::new(SimulatedDefaultModel::new(&portfolio.gaussian(), 100).unwrap()),
    ];
    for model in models {
        for p in [-0.1, 1.1] {
            assert!(model.probability_over_loss(basket, date, p).is_err());
            assert!(model.percentile(basket, date, p).is_err());
            assert!(model.expected_shortfall(basket, date, p).is_err());
        }
        // the greatest loss
        let percentile = model.percentile(basket, date, 1.0).unwrap();
        let shortfall = model.expected_shortfall(basket, date, 1.0).unwrap();
        assert_close(shortfall, percentile, 1e-9);
        // another number of names
        let other = Portfolio::large().basket;
        assert!(model.percentile(&other, date, 0.5).is_err());
    }
    let simulated = SimulatedDefaultModel::new(&portfolio.gaussian(), 100).unwrap();
    for confidence in [0.0, 1.0] {
        assert!(
            simulated
                .expected_tranche_loss_interval(basket, date, confidence)
                .is_err()
        );
        assert!(
            simulated
                .percentile_interval(basket, date, 0.5, confidence)
                .is_err()
        );
    }
    let spot = |variables, recoveries, a| {
        let latent = LatentModel::<GaussianCopulaPolicy>::one_factor(0.1, variables, &());
        SpotRecoveryModel::new(latent.unwrap(), recoveries, a)
    };
    assert!(spot(4, vec![0.4; 2], 1.0).is_ok());
    assert!(spot(3, vec![0.4; 2], 1.0).is_err());
    assert!(spot(4, vec![0.4, 1.4], 1.0).is_err());
    assert!(spot(4, vec![0.4; 2], 0.0).is_err());
    assert!(RecursiveLossModel::new(portfolio.gaussian(), 0).is_err());
}
