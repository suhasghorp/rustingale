//! Rate helpers for bootstrapping yield curves on instruments
//! (`ql/termstructures/yield/ratehelpers`, `oisratehelper`,
//! `overnightindexfutureratehelper`, `multipleresetsswaphelper`,
//! `bondhelpers`), inflation curves
//! (`ql/termstructures/inflation/inflationhelpers`) and default curves
//! (`ql/termstructures/credit/defaultprobabilityhelpers`).
//!
//! They live here rather than in `rustingale-termstructures` because they
//! price instruments, which sit above the term structures. Helpers that
//! forecast through an index reprice on [`YieldTermStructure::snapshot`]
//! of the curve being bootstrapped.
//!
//! [`YieldTermStructure::snapshot`]: rustingale_termstructures::yields::YieldTermStructure::snapshot

pub mod bma_swap;
pub mod bond;
pub mod cds;
pub mod deposit;
pub mod fra;
pub mod future;
pub mod futures;
pub mod fx_swap;
pub mod inflation;
pub mod multiple_resets;
pub mod ois;
pub mod swap;

pub use bma_swap::BMASwapRateHelper;
pub use bond::{bond_helper, bond_schedule, cpi_bond_helper, fixed_rate_bond_helper};
pub use cds::{CdsHelperTerms, SpreadCdsHelper, UpfrontCdsHelper};
pub use deposit::DepositRateHelper;
pub use fra::{FraHelperOptions, FraRateHelper, FraStart};
pub use future::OvernightIndexFutureRateHelper;
pub use futures::FuturesRateHelper;
pub use fx_swap::{FxSwapRateHelper, FxSwapTenor};
pub use inflation::{YearOnYearInflationSwapHelper, ZeroCouponInflationSwapHelper};
pub use multiple_resets::MultipleResetsSwapRateHelper;
pub use ois::{OisRateHelper, OisRateHelperTerms, OisSchedule};
pub(crate) use swap::fair_rate_with_spread;
pub use swap::{SwapDates, SwapRateHelper, SwapRateHelperTerms};

use std::sync::Arc;

use rustingale_core::{Natural, QlError, Result, ql_require};
use rustingale_currencies::Currency;
use rustingale_indexes::IborIndex;
use rustingale_termstructures::bootstrap::PillarChoice;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Period};

/// An index with the given conventions whose past fixings are never
/// used (C++'s "no-fix" index).
fn no_fix_index(
    tenor: Period,
    fixing_days: Natural,
    calendar: Calendar,
    convention: BusinessDayConvention,
    end_of_month: bool,
    day_counter: DayCounter,
) -> IborIndex {
    IborIndex::new(
        "no-fix",
        tenor,
        fixing_days,
        Currency::default(),
        calendar,
        convention,
        end_of_month,
        day_counter,
    )
}

/// The pillar date `choice` gives an instrument with the given dates.
///
/// # Errors
/// Returns an error if a custom date is missing or outside the instrument's
/// dates.
fn pillar_date(
    choice: PillarChoice,
    custom: Option<Date>,
    earliest: Date,
    maturity: Date,
    latest_relevant: Date,
) -> Result<Date> {
    match choice {
        PillarChoice::MaturityDate => Ok(maturity),
        PillarChoice::LastRelevantDate => Ok(latest_relevant),
        PillarChoice::CustomDate => {
            let pillar = custom
                .ok_or_else(|| QlError::InvalidArgument("custom pillar date not given".into()))?;
            ql_require!(
                pillar >= earliest,
                "pillar date ({pillar}) must be later than or equal to the instrument's \
                 earliest date ({earliest})"
            );
            ql_require!(
                pillar <= latest_relevant,
                "pillar date ({pillar}) must be before or equal to the instrument's latest \
                 relevant date ({latest_relevant})"
            );
            Ok(pillar)
        }
        other => Err(QlError::InvalidArgument(format!(
            "unknown pillar choice ({other})"
        ))),
    }
}

/// `ts` as an owned curve, for a helper to forecast or discount on.
///
/// # Errors
/// Returns an error if the curve cannot be copied.
pub fn curve_snapshot(ts: &dyn YieldTermStructure) -> Result<Arc<dyn YieldTermStructure>> {
    ts.snapshot().ok_or_else(|| {
        QlError::InvalidOperation("rate helper needs a curve that can be snapshotted".into())
    })
}
