//! Fits discount curves to fifteen par bonds with several methods and
//! compares their par rates with a bootstrapped curve's (QuantLib's
//! `FittedBondCurve` example).
//!
//! The argument is the day to start on, such as `2026-12-14` (default:
//! today).

use std::sync::Arc;

use rustingale::cashflows::DurationType;
use rustingale::engines::fixed_rate_bond_helper;
use rustingale::instruments::{
    Bond, BondFunctions, BondPrice, BondPriceType, FixedRateBond, FixedRateBondTerms,
    YieldSolverOptions,
};
use rustingale::math::array::Array;
use rustingale::termstructures::yields::{
    BondFittingConfig, BondFittingMethod, BondHelper, CubicBSplinesFitting, FittedBondConfig,
    FittedBondHelper, NaturalCubicFitting, SpreadFittingMethod, YieldBootstrapTrait,
};
use rustingale::time::calendars::Target;
use rustingale::time::daycounters::SimpleDayCounter;
use rustingale::{
    BootstrapHelper, BusinessDayConvention, Calendar, Compounding, Date, DateGenerationRule,
    DayCounter, ExponentialSplinesFitting, FittedBondDiscountCurve, FlatForward, Frequency,
    InterestRate, LogLinear, NelsonSiegelFitting, Period, PiecewiseYieldCurve, QL_MAX_REAL, Rate,
    Real, Result, Schedule, SimplePolynomialFitting, SimpleQuote, SvenssonFitting, TermStructure,
    TimeUnit, YieldTermStructure,
};

use BusinessDayConvention::ModifiedFollowing;

const FREQUENCY: Frequency = Frequency::Annual;

/// Changing this to 3 increases the calculation time of the exponential
/// splines fitting method.
const BOND_SETTLEMENT_DAYS: u32 = 0;

/// The methods, by the names printed in the first, second and third run.
const METHODS: [[&str; 3]; 8] = [
    ["exponential splines"; 3],
    ["simple polynomial"; 3],
    ["Nelson-Siegel"; 3],
    ["cubic B-splines"; 3],
    ["Svensson"; 3],
    ["Nelson-Siegel spread"; 3],
    [
        "exponential splines, fixed kappa",
        "exponential spline, fixed kappa",
        "exponential, fixed kappa",
    ],
    ["natural cubic splines"; 3],
];

fn calendar() -> Calendar {
    Calendar::new(Target::new())
}

fn day_counter() -> DayCounter {
    DayCounter::new(SimpleDayCounter::new())
}

/// A bond paying `coupon`, and its clean price.
struct QuotedBond {
    coupon: Rate,
    terms: FixedRateBondTerms,
    bond: FixedRateBond,
    clean_price: Real,
}

impl QuotedBond {
    /// A bond quoted at par, issued on `issue_date` for `years` years.
    fn at_par(issue_date: Date, years: i32, coupon: Rate) -> Result<Self> {
        let maturity = calendar().advance(
            issue_date,
            years,
            TimeUnit::Years,
            BusinessDayConvention::Following,
            false,
        )?;
        let schedule = Schedule::new(
            issue_date,
            maturity,
            Period::from_frequency(FREQUENCY)?,
            calendar(),
            ModifiedFollowing,
            ModifiedFollowing,
            DateGenerationRule::Backward,
            false,
            None,
            None,
        )?;
        let terms = FixedRateBondTerms {
            payment_convention: ModifiedFollowing,
            ..FixedRateBondTerms::new(
                BOND_SETTLEMENT_DAYS,
                100.0,
                schedule,
                vec![coupon],
                day_counter(),
            )
        };
        Ok(Self {
            coupon,
            bond: FixedRateBond::new(terms.clone())?,
            terms,
            clean_price: 100.0,
        })
    }

    fn bond(&self) -> &Bond {
        self.bond.bond()
    }

    fn helper(&self, today: Date) -> Result<BondHelper> {
        fixed_rate_bond_helper(
            Arc::new(SimpleQuote::new(self.clean_price)),
            self.terms.clone(),
            BondPriceType::Clean,
            today,
        )
    }

    /// Lowers the price by what a rise of the yield by `shift` takes off,
    /// to first order: `dP = -dur * P * dY`.
    fn shift_yield(&mut self, shift: Rate, today: Date) -> Result<()> {
        let ytm = BondFunctions::yield_rate(
            self.bond(),
            BondPrice::clean(self.clean_price),
            &day_counter(),
            Compounding::Compounded,
            FREQUENCY,
            Some(today),
            today,
            YieldSolverOptions::default(),
        )?;
        let duration = BondFunctions::duration(
            self.bond(),
            &InterestRate::new(ytm, day_counter(), Compounding::Compounded, FREQUENCY)?,
            DurationType::Modified,
            Some(today),
            today,
        )?;
        self.clean_price -= duration * self.clean_price * shift;
        Ok(())
    }
}

/// The fitting methods (a) to (h) on `today`.
fn fitting_methods(today: Date) -> Result<Vec<Box<dyn BondFittingMethod>>> {
    let constrained = || BondFittingConfig::new().with_constrain_at_zero(true);
    // a cubic bspline curve with 11 knot points, implies n=6 (constrained
    // problem) basis functions
    let knots = [
        -30.0, -20.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0,
    ];
    let discount_curve = FlatForward::continuous(today, 0.01, day_counter())?;
    Ok(vec![
        Box::new(ExponentialSplinesFitting::new()),
        Box::new(SimplePolynomialFitting::new(3, constrained())),
        Box::new(NelsonSiegelFitting::new()),
        Box::new(CubicBSplinesFitting::new(&knots, constrained())?),
        Box::new(SvenssonFitting::new()),
        Box::new(SpreadFittingMethod::new(
            Box::new(NelsonSiegelFitting::new()),
            Arc::new(discount_curve),
            0.0,
            QL_MAX_REAL,
        )),
        // Fixed kappa, and 7 coefficients
        Box::new(ExponentialSplinesFitting::with_params(
            constrained(),
            7,
            Some(0.02),
        )?),
        Box::new(NaturalCubicFitting::new(
            &[5.0, 10.0, 15.0, 20.0, 25.0],
            BondFittingConfig::new(),
        )?),
    ])
}

/// The curves on the same bonds.
struct Curves {
    bootstrapped: PiecewiseYieldCurve,
    fitted: Vec<FittedBondDiscountCurve>,
}

impl Curves {
    /// Bootstraps and fits the curves on `today`. The fits start from the
    /// solutions of `previous`, as C++'s do when they are recalculated.
    fn new(bonds: &[QuotedBond], today: Date, previous: Option<&Self>) -> Result<Self> {
        let helpers = bonds
            .iter()
            .map(|bond| Ok(Arc::new(bond.helper(today)?)))
            .collect::<Result<Vec<_>>>()?;
        let rate_helpers = helpers
            .iter()
            .map(|h| Arc::clone(h) as Arc<dyn BootstrapHelper<dyn YieldTermStructure>>);
        let bond_helpers = helpers
            .iter()
            .map(|h| Arc::clone(h) as Arc<dyn FittedBondHelper>);

        let bootstrapped = PiecewiseYieldCurve::new(
            today,
            rate_helpers.collect(),
            day_counter(),
            LogLinear,
            YieldBootstrapTrait::Discount,
        )?;
        let guess = |i: usize| -> Option<Array> {
            previous.map(|curves| curves.fitted[i].fit_results().solution.clone())
        };
        let fitted = fitting_methods(today)?
            .into_iter()
            .enumerate()
            .map(|(i, method)| {
                FittedBondDiscountCurve::from_reference_date(
                    today,
                    bond_helpers.clone().collect(),
                    day_counter(),
                    method,
                    FittedBondConfig {
                        accuracy: 1.0e-10,
                        max_evaluations: 5000,
                        guess: guess(i),
                        ..FittedBondConfig::default()
                    },
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            bootstrapped,
            fitted,
        })
    }

    /// Prints how many iterations each fit took in the given run.
    fn print_fits(&self, run: usize) {
        for ((letter, names), curve) in ('a'..).zip(METHODS).zip(&self.fitted) {
            println!("({letter}) {}", names[run]);
            println!("reference date : {}", curve.reference_date());
            println!(
                "number of iterations : {}\n",
                curve.fit_results().number_of_iterations
            );
        }
    }

    /// Prints each curve's par rates for the bonds.
    fn print_par_rates(&self, bonds: &[QuotedBond], today: Date) -> Result<()> {
        print!("{:>6} | {:>6} | {:>6}", "tenor", "coupon", "bstrap");
        for letter in ('a'..).take(self.fitted.len()) {
            print!(" | {:>6}", format!("({letter})"));
        }
        println!();
        for quoted in bonds {
            let cashflows = quoted.bond().cashflows();
            let Some((redemption, coupons)) = cashflows.split_last() else {
                continue;
            };
            let dates: Vec<Date> = std::iter::once(today)
                .chain(coupons.iter().map(|cf| cf.date()).filter(|&d| d > today))
                .collect();
            let tenor = day_counter().year_fraction(today, redemption.date());
            print!("{tenor:>6.3} | {:>6.3}", 100.0 * quoted.coupon);
            print!(" | {:>6.3}", 100.0 * par_rate(&self.bootstrapped, &dates)?);
            for curve in &self.fitted {
                print!(" | {:>6.3}", 100.0 * par_rate(curve, &dates)?);
            }
            println!();
        }
        Ok(())
    }
}

/// The par rate, approximately, for payments on `dates` after the first.
fn par_rate(curve: &dyn YieldTermStructure, dates: &[Date]) -> Result<Rate> {
    let day_counter = day_counter();
    let mut annuity = 0.0;
    for period in dates.windows(2) {
        annuity +=
            curve.discount(period[1], false)? * day_counter.year_fraction(period[0], period[1]);
    }
    let (first, last) = (dates[0], dates[dates.len() - 1]);
    Ok((curve.discount(first, false)? - curve.discount(last, false)?) / annuity)
}

fn main() -> Result<()> {
    let calendar = calendar();
    let today = match std::env::args().nth(1) {
        Some(date) => Date::parse_iso(&date)?,
        None => Date::todays_date(),
    };
    let start = calendar.adjust(today, BusinessDayConvention::Following);
    let months_later =
        |months| calendar.advance(start, months, TimeUnit::Months, ModifiedFollowing, false);

    println!("\nToday's date: {start}");
    println!("Bonds' settlement date: {start}");
    println!("Calculating fit for 15 bonds.....\n");

    let mut bonds = (2..=30)
        .step_by(2)
        .zip([
            0.0200, 0.0225, 0.0250, 0.0275, 0.0300, 0.0325, 0.0350, 0.0375, 0.0400, 0.0425, 0.0450,
            0.0475, 0.0500, 0.0525, 0.0550,
        ])
        .map(|(years, coupon)| QuotedBond::at_par(start, years, coupon))
        .collect::<Result<Vec<_>>>()?;

    let curves = Curves::new(&bonds, start, None)?;
    curves.print_fits(0);
    println!("Output par rates for each curve. In this case, ");
    println!("par rates should equal coupons for these par bonds.\n");
    curves.print_par_rates(&bonds, start)?;

    println!("\n\n\nNow add 23 months to today. Par rates should be ");
    println!("automatically recalculated because today's date ");
    println!("changes.  Par rates will NOT equal coupons (YTM ");
    println!("will, with the correct compounding), but the ");
    println!("piecewise yield curve par rates can be used as ");
    println!("a benchmark for correct par rates.\n");
    let today = months_later(23)?;
    let curves = Curves::new(&bonds, today, Some(&curves))?;
    curves.print_fits(1);
    println!("\n");
    curves.print_par_rates(&bonds, today)?;

    println!("\n\n\nNow add one more month, for a total of two years ");
    println!("from the original date. The first instrument is ");
    println!("now expired and par rates should again equal ");
    println!("coupon values, since clean prices did not change.\n");
    bonds.remove(0);
    let today = months_later(24)?;
    let curves = Curves::new(&bonds, today, None)?;
    curves.print_fits(2);
    curves.print_par_rates(&bonds, today)?;

    println!("\n\n\nNow decrease prices by a small amount, corresponding");
    println!("to a theoretical five basis point parallel + shift of");
    println!("the yield curve. Because bond quotes change, the new ");
    println!("par rates should be recalculated automatically.\n");
    for bond in &mut bonds {
        bond.shift_yield(5.0e-4, today)?;
    }
    let curves = Curves::new(&bonds, today, Some(&curves))?;
    curves.print_par_rates(&bonds, today)
}
