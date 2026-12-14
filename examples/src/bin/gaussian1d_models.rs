//! Prices exotic Bermudan swaptions, and a bond's call right, in the
//! Gaussian short-rate and Markov functional models calibrated to them
//! (QuantLib's `Gaussian1dModels` example).

use std::sync::{Arc, PoisonError, RwLock};

use rustingale::cashflows::{
    BlackIborCouponPricer, LinearTsrPricer, LinearTsrSettings, set_coupon_pricer,
};
use rustingale::engines::{
    BasketGeneratingEngine, CalibrationBasketType, DiscountingSwapEngine, Gaussian1dExoticSettings,
    Gaussian1dFloatFloatSwaptionEngine, Gaussian1dNonstandardSwaptionEngine,
};
use rustingale::indexes::EuriborSwapIsdaFixA;
use rustingale::instruments::{
    FloatFloatLegTerms, FloatFloatSwap, FloatFloatSwaption, FloatingLegIndex, NonstandardSwap,
    NonstandardSwapTerms, NonstandardSwaption, PricingEngine, SwapType, SwaptionExercise,
};
use rustingale::math::optimization::EndCriteria;
use rustingale::models::{
    CalibrationHelper, Gaussian1dIntegration, Gaussian1dSwaptionPricer, Gsr, MarkovFunctional,
    MarkovFunctionalSettings, SwaptionHelper, SwaptionPricer, calibrate_model,
};
use rustingale::termstructures::{
    ConstantSwaptionVolatility, SwaptionVolatilityStructure, VolatilityType,
};
use rustingale::time::RebatedExercise;
use rustingale::time::calendars::Target;
use rustingale::time::daycounters::{Actual360, Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Euribor6M, Exercise,
    FlatForward, LevenbergMarquardt, Month, Period, Quote, Rate, Result, Schedule, SimpleQuote,
    TimeUnit, YieldTermStructure,
};

use BusinessDayConvention::{Following, ModifiedFollowing};
use CalibrationBasketType::{MaturityStrikeByDeltaGamma, Naive};

/// The nominals and rates are shown with the digits that do not depend on
/// the rounding errors of the second derivative they are found with.
fn print_basket(basket: &[SwaptionHelper]) -> Result<()> {
    println!("Expiry | Maturity | Nominal | Rate | Pay/Rec | Market ivol");
    for helper in basket {
        let swaption = helper.arguments();
        let end = helper.fixed_schedule().dates().last();
        println!(
            "{} | {} | {:.3} | {:.4} | {:?} | {:.6}",
            swaption.exercise_date,
            end.map_or_else(String::new, ToString::to_string),
            swaption.nominal,
            helper.exercise_rate(),
            swaption.swap_type,
            helper.volatility().value()?
        );
    }
    println!();
    Ok(())
}

fn print_calibration(basket: &[SwaptionHelper], volatility: &[f64]) -> Result<()> {
    println!("Expiry | Model sigma | Model price | Market price | Model ivol | Market ivol");
    for (helper, sigma) in basket.iter().zip(volatility) {
        let price = helper.model_value()?;
        println!(
            "{} | {sigma:.6} | {price:.6} | {:.6} | {:.5} | {:.5}",
            helper.arguments().exercise_date,
            helper.market_value(),
            helper.implied_volatility(price, 1e-6, 1000, 0.0, 2.0)?,
            helper.volatility().value()?
        );
    }
    // the Markov functional model has a volatility after the last expiry
    for sigma in volatility.iter().skip(basket.len()) {
        println!("{sigma:.6}");
    }
    println!();
    Ok(())
}

/// Calibrates one volatility after the other, each to one swaption.
fn calibrate(
    gsr: &Arc<RwLock<Gsr>>,
    basket: &mut [SwaptionHelper],
    pricer: &Arc<dyn SwaptionPricer>,
    end_criteria: &EndCriteria,
) -> Result<Vec<f64>> {
    for helper in &mut *basket {
        helper.set_pricer(Arc::clone(pricer));
    }
    Gsr::calibrate_volatilities_iterative(
        &mut Arc::clone(gsr),
        basket,
        &mut LevenbergMarquardt::default(),
        end_criteria,
        None,
        &[],
    )?;
    let model = gsr.read().unwrap_or_else(PoisonError::into_inner);
    Ok(model.volatility().iter().copied().collect())
}

#[expect(clippy::too_many_lines, reason = "one walk through the models")]
fn main() -> Result<()> {
    let today = Date::new(30, Month::April, 2014)?;
    let calendar = Calendar::new(Target::new());
    let flat = |rate| -> Result<Arc<dyn YieldTermStructure>> {
        let day_counter = DayCounter::new(Actual365Fixed::new());
        Ok(Arc::new(FlatForward::continuous(today, rate, day_counter)?))
    };
    let advance = |date, n, unit| calendar.advance(date, n, unit, Following, false);

    // a multicurve setup: Eonia discounting, Euribor 6M forwarding
    let curve = flat(0.025)?;
    let ois = flat(0.02)?;
    let euribor = Arc::new(Euribor6M::with_forwarding(Some(Arc::clone(&curve))).into_ibor());
    let volatility: Arc<dyn SwaptionVolatilityStructure> =
        Arc::new(ConstantSwaptionVolatility::new(
            today,
            calendar.clone(),
            ModifiedFollowing,
            0.20,
            DayCounter::new(Actual365Fixed::new()),
            VolatilityType::ShiftedLognormal,
            0.0,
        ));

    // a 10y Bermudan payer swaption with yearly exercises
    let strike: Rate = 0.04;
    let effective = advance(today, 2, TimeUnit::Days)?;
    let maturity = advance(effective, 10, TimeUnit::Years)?;
    let schedule = |months| {
        Schedule::new(
            effective,
            maturity,
            Period::new(months, TimeUnit::Months),
            calendar.clone(),
            ModifiedFollowing,
            ModifiedFollowing,
            DateGenerationRule::Forward,
            false,
            None,
            None,
        )
    };
    let (fixed_schedule, floating_schedule) = (schedule(12)?, schedule(6)?);
    let periods = fixed_schedule.len() - 1;
    let thirty360 = DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis));
    let act360 = DayCounter::new(Actual360::new());

    let exercise_dates = fixed_schedule.dates()[1..periods]
        .iter()
        .map(|&date| advance(date, -2, TimeUnit::Days))
        .collect::<Result<Vec<_>>>()?;
    let exercise = Exercise::bermudan(exercise_dates.clone(), false)?;

    let swap = |swap_type, fixed_nominals: Vec<f64>, floating_nominals: Vec<f64>| {
        NonstandardSwapTerms::new(
            swap_type,
            fixed_nominals,
            floating_nominals,
            fixed_schedule.clone(),
            vec![strike; periods],
            thirty360.clone(),
            floating_schedule.clone(),
            FloatingLegIndex::Ibor(Arc::clone(&euribor)),
            act360.clone(),
        )
    };
    let swaption = |terms, exercise: SwaptionExercise| {
        NonstandardSwap::new(terms).map(|swap| NonstandardSwaption::physical(swap, exercise))
    };
    let bermudan = swaption(
        swap(SwapType::Payer, vec![1.0; periods], vec![1.0; 2 * periods]),
        exercise.clone().into(),
    )?;

    // a Gaussian short-rate model, its volatility a step at each exercise
    let reversion = 0.01;
    let gsr = Arc::new(RwLock::new(Gsr::new(
        Arc::clone(&curve),
        exercise_dates[..exercise_dates.len() - 1].to_vec(),
        &vec![0.01; exercise_dates.len()],
        reversion,
        60.0,
    )?));
    let european: Arc<dyn SwaptionPricer> = Arc::new(Gaussian1dSwaptionPricer::with_params(
        Arc::clone(&gsr),
        64,
        7.0,
        true,
        false,
        Some(Arc::clone(&ois)),
    ));
    let on_ois = Gaussian1dExoticSettings {
        discount_curve: Some(Arc::clone(&ois)),
        ..Gaussian1dExoticSettings::default()
    };
    let engine = Gaussian1dNonstandardSwaptionEngine::new(Arc::clone(&gsr), on_ois.clone(), today);
    let swap_base = Arc::new(
        EuriborSwapIsdaFixA::with_curves(
            Period::new(10, TimeUnit::Years),
            Some(Arc::clone(&curve)),
            Some(Arc::clone(&ois)),
        )?
        .into_swap_index(),
    );
    let end_criteria = EndCriteria::new(1000, Some(10), 1e-8, 1e-8, Some(1e-8))?;

    // at-the-money swaptions with the exercise dates and the maturity of ours
    println!("Bermudan swaption, naive basket");
    let mut basket = engine.calibration_basket(&bermudan, &swap_base, &*volatility, Naive)?;
    print_basket(&basket)?;
    let sigmas = calibrate(&gsr, &mut basket, &european, &end_criteria)?;
    print_calibration(&basket, &sigmas)?;
    println!(
        "Bermudan swaption NPV (ATM calibrated GSR) = {:.6}\n",
        engine.calculate(&bermudan)?.value
    );

    // swaptions with the value, and its first two derivatives in the model's
    // state, of what is exercised into: they get the strike of ours
    println!("Bermudan swaption, matching basket");
    let matching = |engine: &Gaussian1dNonstandardSwaptionEngine<Gsr>, swaption: &_| {
        engine.calibration_basket(
            swaption,
            &swap_base,
            &*volatility,
            MaturityStrikeByDeltaGamma,
        )
    };
    let mut basket = matching(&engine, &bermudan)?;
    print_basket(&basket)?;
    let sigmas = calibrate(&gsr, &mut basket, &european, &end_criteria)?;
    print_calibration(&basket, &sigmas)?;
    println!(
        "Bermudan swaption NPV (deal strike calibrated GSR) = {:.6}\n",
        engine.calculate(&bermudan)?.value
    );

    // a linearly amortizing nominal shortens the swaptions
    println!("Amortizing Bermudan swaption");
    let nominals: Vec<f64> = (1..=10)
        .rev()
        .map(|tenths| f64::from(tenths) / 10.0)
        .collect();
    let floating_nominals = nominals.iter().flat_map(|&n| [n, n]).collect();
    let amortizing = swaption(
        swap(SwapType::Payer, nominals, floating_nominals),
        exercise.clone().into(),
    )?;
    print_basket(&matching(&engine, &amortizing)?)?;

    // The call right of a fixed-rate bond is a swaption on a swap with
    // nothing on the floating leg and the notional paid back at the end;
    // exercising costs the notional. The bond is discounted on the 6M curve,
    // the swaptions still on the other.
    let call_right = swaption(
        swap(
            SwapType::Receiver,
            vec![1.0; periods],
            vec![0.0; 2 * periods],
        )
        .with_final_capital_exchange(true),
        RebatedExercise::uniform(exercise.clone(), -1.0, 2, calendar.clone(), Following).into(),
    )?;
    for spread in [0.0, 0.01] {
        println!("Callable bond, spread {spread:.2}");
        let oas: Arc<dyn Quote> = Arc::new(SimpleQuote::new(spread));
        let settings = Gaussian1dExoticSettings {
            oas: Some(oas),
            ..Gaussian1dExoticSettings::default()
        };
        let bond_engine =
            Gaussian1dNonstandardSwaptionEngine::new(Arc::clone(&gsr), settings, today);
        let mut basket = matching(&bond_engine, &call_right)?;
        print_basket(&basket)?;
        calibrate(&gsr, &mut basket, &european, &end_criteria)?;
        println!(
            "Bond's Bermudan call right NPV = {:.6}\n",
            bond_engine.calculate(&call_right)?.value
        );
    }

    // a swaption on the 10y swap rate against Euribor 6M
    println!("CMS swaption");
    let cms_swap = FloatFloatSwap::new(
        SwapType::Payer,
        FloatFloatLegTerms::new(1.0, fixed_schedule, Arc::clone(&swap_base), thirty360),
        FloatFloatLegTerms::new(1.0, floating_schedule, Arc::clone(&euribor), act360)
            .with_spread(0.0010),
        false,
        false,
    )?;
    let cms_pricer = LinearTsrPricer::new(
        Arc::clone(&volatility),
        Arc::new(SimpleQuote::new(reversion)),
        None,
        LinearTsrSettings::default(),
        None,
    )?;
    set_coupon_pricer(cms_swap.leg1(), Arc::new(cms_pricer))?;
    set_coupon_pricer(cms_swap.leg2(), Arc::new(BlackIborCouponPricer::new(None)))?;
    let discounted = DiscountingSwapEngine::new(Arc::clone(&ois), today).calculate(&cms_swap)?;
    println!("Underlying CMS swap NPV = {:.6}", discounted.value);
    println!("CMS leg NPV = {:.6}", discounted.leg_npv[0]);
    println!("Euribor leg NPV = {:.6}\n", discounted.leg_npv[1]);

    let cms_swaption = FloatFloatSwaption::physical(cms_swap, exercise);
    let float_engine =
        Gaussian1dFloatFloatSwaptionEngine::new(Arc::clone(&gsr), on_ois.clone(), today)
            .with_todays_exercise(true);
    let mut basket =
        float_engine.calibration_basket(&cms_swaption, &swap_base, &*volatility, Naive)?;
    let sigmas = calibrate(&gsr, &mut basket, &european, &end_criteria)?;
    print_basket(&basket)?;
    print_calibration(&basket, &sigmas)?;
    let results = float_engine.calculate(&cms_swaption)?;
    println!("Float swaption NPV (GSR) = {:.6}", results.value);
    println!("Float swap NPV (GSR) = {:.6}\n", results.underlying_value);

    // The Markov functional model fits the smile of the swap rate, so it
    // prices the underlying closer to the pricer of the CMS coupons.
    let expiries = exercise_dates.clone();
    let markov = Arc::new(RwLock::new(MarkovFunctional::from_swaption_vol(
        curve,
        reversion,
        exercise_dates,
        vec![0.01; expiries.len() + 1],
        Arc::clone(&volatility),
        &expiries,
        &vec![Period::new(10, TimeUnit::Years); expiries.len()],
        swap_base.as_ref().clone(),
        MarkovFunctionalSettings::default().with_y_grid_points(16),
    )?));
    let markov_engine = Gaussian1dFloatFloatSwaptionEngine::new(
        Arc::clone(&markov),
        Gaussian1dExoticSettings {
            integration: Gaussian1dIntegration {
                points: 16,
                ..Gaussian1dIntegration::default()
            },
            ..on_ois
        },
        today,
    )
    .with_todays_exercise(true);
    let results = markov_engine.calculate(&cms_swaption)?;
    println!("Float swaption NPV (Markov) = {:.6}", results.value);
    println!(
        "Float swap NPV (Markov) = {:.6}\n",
        results.underlying_value
    );

    // its volatility is still free to fit the at-the-money swaptions too
    let pricer: Arc<dyn SwaptionPricer> = Arc::new(Gaussian1dSwaptionPricer::with_params(
        Arc::clone(&markov),
        8,
        5.0,
        true,
        false,
        Some(ois),
    ));
    for helper in &mut basket {
        helper.set_pricer(Arc::clone(&pricer));
    }
    // ten volatilities for nine swaptions, so the first one is kept
    let fixed = markov
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .fixed_first_volatility();
    calibrate_model(
        &mut Arc::clone(&markov),
        &mut basket,
        &mut LevenbergMarquardt::default(),
        &end_criteria,
        None,
        &[],
        &fixed,
    )?;
    let sigmas: Vec<f64> = markov
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .volatility()
        .iter()
        .copied()
        .collect();
    print_calibration(&basket, &sigmas)?;
    println!(
        "Float swap NPV (Markov) = {:.6}",
        markov_engine.calculate(&cms_swaption)?.underlying_value
    );
    Ok(())
}
