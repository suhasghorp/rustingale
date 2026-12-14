//! Cap/floor engines on a model's optionlet pricer
//! (`ql/pricingengines/capfloor/{analytic,gaussian1d}capfloorengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::IborCoupon;
use rustingale_core::{OptionType, Rate, Real, Result};
use rustingale_indexes::IborIndex;
use rustingale_instruments::{
    CapFloor, CapFloorResults, CapFloorType, Instrument, Optionlet, PricingEngine,
};
use rustingale_models::{
    AnalyticCapFloorPricer, CapArguments, CapPricer, Gaussian1dCapFloorPricer,
};
use rustingale_time::Date;

/// Prices caps, floors and collars with a model's optionlet pricer `P`. The
/// value and each optionlet's are provided.
///
/// The aliases below are QuantLib's engines; each is built from its pricer:
/// `AnalyticCapFloorEngine::new(AnalyticCapFloorPricer::new(model), today)`.
#[derive(Debug, Clone)]
pub struct CapFloorPricerEngine<P> {
    pricer: P,
    evaluation_date: Date,
}

impl<P: CapPricer> CapFloorPricerEngine<P> {
    /// Engine on `pricer`, with the fixings known as of `evaluation_date`.
    pub const fn new(pricer: P, evaluation_date: Date) -> Self {
        Self {
            pricer,
            evaluation_date,
        }
    }

    /// The pricer.
    pub const fn pricer(&self) -> &P {
        &self.pricer
    }

    /// The optionlet's value: the caplet's, the floorlet's, or their
    /// difference for a collar.
    fn optionlet_value(
        &self,
        kind: CapFloorType,
        optionlet: &Optionlet,
        index: Option<&Arc<IborIndex>>,
    ) -> Result<Real> {
        let Some(forward) = optionlet.forward else {
            return Ok(0.0);
        };
        let value = |option_type: OptionType, strike: Rate| {
            let args = CapArguments {
                start_dates: vec![optionlet.start_date],
                fixing_dates: vec![optionlet.fixing_date],
                end_dates: vec![optionlet.end_date],
                accrual_times: vec![optionlet.accrual_time],
                nominals: vec![optionlet.nominal * optionlet.gearing],
                cap_rates: vec![strike],
                forwards: vec![forward],
                indexes: vec![index.cloned()],
            };
            self.pricer.price(option_type, &args)
        };
        let mut total = 0.0;
        if let Some(strike) = optionlet.cap_rate {
            total += value(OptionType::Call, strike)?;
        }
        if let Some(strike) = optionlet.floor_rate {
            let floorlet = value(OptionType::Put, strike)?;
            total += match kind {
                CapFloorType::Collar => -floorlet,
                CapFloorType::Cap | CapFloorType::Floor => floorlet,
            };
        }
        Ok(total)
    }
}

impl<P: CapPricer> PricingEngine<CapFloor> for CapFloorPricerEngine<P> {
    type Results = CapFloorResults;

    fn calculate(&self, cap_floor: &CapFloor) -> Result<CapFloorResults> {
        if cap_floor.is_expired(self.evaluation_date)? {
            return Ok(CapFloorResults::default());
        }
        let optionlets = cap_floor.optionlets(self.evaluation_date)?;
        let mut prices = Vec::with_capacity(optionlets.len());
        for (optionlet, cf) in optionlets.iter().zip(cap_floor.floating_leg()) {
            let index = cf
                .as_any()
                .downcast_ref::<IborCoupon>()
                .map(IborCoupon::ibor_index);
            prices.push(self.optionlet_value(cap_floor.cap_floor_type(), optionlet, index)?);
        }
        Ok(CapFloorResults {
            value: prices.iter().sum(),
            optionlets_price: prices,
            optionlets_atm_forward: optionlets.iter().map(|o| o.forward).collect(),
            ..CapFloorResults::default()
        })
    }
}

/// Affine short-rate models: an optionlet is an option on a zero-coupon
/// bond (`QuantLib::AnalyticCapFloorEngine`).
pub type AnalyticCapFloorEngine<M> = CapFloorPricerEngine<AnalyticCapFloorPricer<M>>;

/// Gaussian one-factor models, by integration over the state on each fixing
/// date (`QuantLib::Gaussian1dCapFloorEngine`). C++ takes no spreads; here
/// they are in the strikes, as for the other engines.
pub type Gaussian1dCapFloorEngine<M> = CapFloorPricerEngine<Gaussian1dCapFloorPricer<M>>;
