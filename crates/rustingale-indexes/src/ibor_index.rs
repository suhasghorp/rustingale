//! IBOR, Overnight, LIBOR, EUR-LIBOR, Custom IBOR, and Brazilian CDI index
//! implementations matching `ql/indexes/iborindex.{hpp,cpp}` and
//! `ql/indexes/ibor/{libor,eurlibor,custom,cdi}.{hpp,cpp}`.

use crate::fixing_history::FixingHistory;
use crate::index::Index;
use crate::interest_rate_index::{
    InterestRateIndex, InterestRateIndexHeader, resolve_interest_rate_fixing,
};
use rustingale_core::{Integer, Natural, QlError, Quote, Rate, Real, Result, Time};
use rustingale_currencies::{Currency, EURCurrency};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::calendars::{
    Brazil, BrazilMarket, JointCalendar, JointCalendarRule, Target, UnitedKingdom,
    UnitedKingdomMarket,
};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Period, TimeUnit};
use std::ops::Deref;
use std::sync::Arc;

/// Internal behavioral dispatch for concrete `IborIndex` variants.
#[derive(Clone)]
pub(crate) enum IborKind {
    Standard,
    Libor {
        joint_calendar: Calendar,
    },
    EurLibor {
        target: Calendar,
    },
    Custom {
        value_calendar: Calendar,
        maturity_calendar: Calendar,
    },
    Cdi,
    Proxy {
        index: Arc<IborIndex>,
        gearing: Arc<dyn Quote>,
        spread: Arc<dyn Quote>,
    },
}

impl std::fmt::Debug for IborKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Standard => "Standard",
            Self::Libor { .. } => "Libor",
            Self::EurLibor { .. } => "EurLibor",
            Self::Custom { .. } => "Custom",
            Self::Cdi => "Cdi",
            Self::Proxy { .. } => "Proxy",
        })
    }
}

/// Base Inter-Bank Offered Rate index (`QuantLib::IborIndex`).
#[derive(Clone)]
pub struct IborIndex {
    header: InterestRateIndexHeader,
    convention: BusinessDayConvention,
    end_of_month: bool,
    term_structure: Option<Arc<dyn YieldTermStructure>>,
    fixing_history: FixingHistory,
    kind: IborKind,
}

impl std::fmt::Debug for IborIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IborIndex")
            .field("name", &self.header.name)
            .field("tenor", &self.header.tenor)
            .field("fixing_days", &self.header.fixing_days)
            .field("currency", &self.header.currency)
            .field("convention", &self.convention)
            .field("end_of_month", &self.end_of_month)
            .field("has_forwarding_ts", &self.term_structure.is_some())
            .finish_non_exhaustive()
    }
}

impl IborIndex {
    /// Creates a standard `IborIndex` without a forwarding curve.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn new(
        family_name: impl Into<String>,
        tenor: Period,
        settlement_days: Natural,
        currency: Currency,
        fixing_calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
        day_counter: DayCounter,
    ) -> Self {
        Self::with_forwarding(
            family_name,
            tenor,
            settlement_days,
            currency,
            fixing_calendar,
            convention,
            end_of_month,
            day_counter,
            None,
        )
    }

    /// Creates an `IborIndex` with an optional forwarding [`YieldTermStructure`].
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn with_forwarding(
        family_name: impl Into<String>,
        tenor: Period,
        settlement_days: Natural,
        currency: Currency,
        fixing_calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
        day_counter: DayCounter,
        forwarding: Option<Arc<dyn YieldTermStructure>>,
    ) -> Self {
        Self {
            header: InterestRateIndexHeader::new(
                family_name,
                tenor,
                settlement_days,
                currency,
                fixing_calendar,
                day_counter,
            ),
            convention,
            end_of_month,
            term_structure: forwarding,
            fixing_history: FixingHistory::new(),
            kind: IborKind::Standard,
        }
    }

    /// Forecasts this index as `gearing` times the fixing of another `index`,
    /// plus `spread` (`QuantLib::ProxyIbor`, which multiplies by the spread).
    ///
    /// Its past fixings are its own, and its forwarding curve is not used.
    #[must_use]
    pub fn with_proxy(
        mut self,
        index: Arc<Self>,
        gearing: Arc<dyn Quote>,
        spread: Arc<dyn Quote>,
    ) -> Self {
        self.kind = IborKind::Proxy {
            index,
            gearing,
            spread,
        };
        self
    }

    /// Attaches a shared [`FixingHistory`] to this index.
    pub fn with_fixing_history(mut self, fixing_history: FixingHistory) -> Self {
        self.fixing_history = fixing_history;
        self
    }

    /// Attaches or replaces the forwarding [`YieldTermStructure`].
    pub fn with_term_structure(mut self, forwarding: Option<Arc<dyn YieldTermStructure>>) -> Self {
        self.term_structure = forwarding;
        self
    }

    /// Returns the business-day convention used for maturity date adjustment.
    #[inline]
    pub const fn business_day_convention(&self) -> BusinessDayConvention {
        self.convention
    }

    /// Returns `true` if end-of-month adjustment is active.
    #[inline]
    pub const fn end_of_month(&self) -> bool {
        self.end_of_month
    }

    /// Returns the forwarding yield term structure, if set.
    #[inline]
    pub fn forwarding_term_structure(&self) -> Option<&Arc<dyn YieldTermStructure>> {
        self.term_structure.as_ref()
    }

    /// Returns a clone of this index linked to a different forwarding curve,
    /// preserving its [`FixingHistory`] and specialized calendar/forecasting behavior.
    /// That of a proxy is the curve of the index it follows.
    pub fn clone_with_forwarding(&self, forwarding: Option<Arc<dyn YieldTermStructure>>) -> Self {
        Self {
            header: self.header.clone(),
            convention: self.convention,
            end_of_month: self.end_of_month,
            term_structure: forwarding.clone(),
            fixing_history: self.fixing_history.clone(),
            kind: match &self.kind {
                IborKind::Proxy {
                    index,
                    gearing,
                    spread,
                } => IborKind::Proxy {
                    index: Arc::new(index.clone_with_forwarding(forwarding)),
                    gearing: Arc::clone(gearing),
                    spread: Arc::clone(spread),
                },
                kind => kind.clone(),
            },
        }
    }

    /// Forecasts the forward rate between `value_date` and `end_date` over `spanning_time`
    /// (`IborIndex::forecastFixing(d1, d2, t)` used by `IborCoupon`).
    pub fn forecast_fixing_for_dates(
        &self,
        value_date: Date,
        end_date: Date,
        spanning_time: Time,
    ) -> Result<Rate> {
        if let IborKind::Proxy {
            index,
            gearing,
            spread,
        } = &self.kind
        {
            let fixing = index.forecast_fixing_for_dates(value_date, end_date, spanning_time)?;
            return Ok(gearing.value()? * fixing + spread.value()?);
        }
        let ts = self.term_structure.as_ref().ok_or_else(|| {
            QlError::MissingData(format!(
                "null term structure set to this instance of {}",
                self.header.name
            ))
        })?;
        rustingale_core::ql_require!(
            spanning_time.is_finite() && spanning_time > 0.0,
            "non-positive or non-finite spanning time ({spanning_time}) in {} forecast",
            self.header.name
        );
        let disc1 = ts.discount(value_date, false)?;
        let disc2 = ts.discount(end_date, false)?;
        rustingale_core::ql_require!(
            disc2.is_finite() && disc2 > 0.0,
            "non-positive or non-finite end discount factor ({disc2}) in {} forecast",
            self.header.name
        );
        Ok((disc1 / disc2 - 1.0) / spanning_time)
    }

    /// Resolves the fixing at `fixing_date` with optional enforcement of today's historic fixings.
    pub fn fixing_with_enforce_todays_historic(
        &self,
        fixing_date: Date,
        eval_date: Date,
        forecast_todays_fixing: bool,
        enforces_todays_historic_fixings: bool,
    ) -> Result<Rate> {
        resolve_interest_rate_fixing(
            self,
            fixing_date,
            eval_date,
            forecast_todays_fixing,
            enforces_todays_historic_fixings,
        )
    }

    /// Wraps this index in an `Arc<IborIndex>`.
    pub fn into_arc(self) -> Arc<Self> {
        Arc::new(self)
    }
}

impl Index for IborIndex {
    fn name(&self) -> String {
        self.header.name.clone()
    }

    fn fixing_calendar(&self) -> Calendar {
        self.header.fixing_calendar.clone()
    }

    fn is_valid_fixing_date(&self, fixing_date: Date) -> bool {
        self.header.fixing_calendar.is_business_day(fixing_date)
    }

    fn fixing_history(&self) -> &FixingHistory {
        &self.fixing_history
    }

    fn fixing(
        &self,
        fixing_date: Date,
        eval_date: Date,
        forecast_todays_fixing: bool,
    ) -> Result<Real> {
        resolve_interest_rate_fixing(self, fixing_date, eval_date, forecast_todays_fixing, false)
    }
}

impl InterestRateIndex for IborIndex {
    fn family_name(&self) -> &str {
        &self.header.family_name
    }

    fn tenor(&self) -> Period {
        self.header.tenor
    }

    fn fixing_days(&self) -> Natural {
        self.header.fixing_days
    }

    fn currency(&self) -> &Currency {
        &self.header.currency
    }

    fn day_counter(&self) -> &DayCounter {
        &self.header.day_counter
    }

    fn fixing_date(&self, value_date: Date) -> Result<Date> {
        match &self.kind {
            IborKind::EurLibor { target } => {
                let d = target.advance(
                    value_date,
                    -(self.header.fixing_days as Integer),
                    TimeUnit::Days,
                    BusinessDayConvention::Following,
                    false,
                )?;
                Ok(self
                    .header
                    .fixing_calendar
                    .adjust(d, BusinessDayConvention::Preceding))
            }
            IborKind::Custom { value_calendar, .. } => {
                let d = value_calendar.advance(
                    value_date,
                    -(self.header.fixing_days as Integer),
                    TimeUnit::Days,
                    BusinessDayConvention::Following,
                    false,
                )?;
                Ok(self
                    .header
                    .fixing_calendar
                    .adjust(d, BusinessDayConvention::Preceding))
            }
            IborKind::Standard
            | IborKind::Libor { .. }
            | IborKind::Cdi
            | IborKind::Proxy { .. } => self.header.fixing_calendar.advance(
                value_date,
                -(self.header.fixing_days as Integer),
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            ),
        }
    }

    fn value_date(&self, fixing_date: Date) -> Result<Date> {
        if !self.is_valid_fixing_date(fixing_date) {
            return Err(QlError::InvalidArgument(format!(
                "Fixing date {fixing_date} is not valid"
            )));
        }
        match &self.kind {
            IborKind::Standard | IborKind::Cdi | IborKind::Proxy { .. } => {
                self.header.fixing_calendar.advance(
                    fixing_date,
                    self.header.fixing_days as Integer,
                    TimeUnit::Days,
                    BusinessDayConvention::Following,
                    false,
                )
            }
            IborKind::Libor { joint_calendar, .. } => {
                let d = self.header.fixing_calendar.advance(
                    fixing_date,
                    self.header.fixing_days as Integer,
                    TimeUnit::Days,
                    BusinessDayConvention::Following,
                    false,
                )?;
                Ok(joint_calendar.adjust(d, BusinessDayConvention::Following))
            }
            IborKind::EurLibor { target } => target.advance(
                fixing_date,
                self.header.fixing_days as Integer,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            ),
            IborKind::Custom {
                value_calendar,
                maturity_calendar,
            } => {
                let d = value_calendar.advance(
                    fixing_date,
                    self.header.fixing_days as Integer,
                    TimeUnit::Days,
                    BusinessDayConvention::Following,
                    false,
                )?;
                Ok(maturity_calendar.adjust(d, BusinessDayConvention::Following))
            }
        }
    }

    fn maturity_date(&self, value_date: Date) -> Result<Date> {
        let cal = match &self.kind {
            IborKind::Standard | IborKind::Cdi | IborKind::Proxy { .. } => {
                &self.header.fixing_calendar
            }
            IborKind::Libor { joint_calendar, .. } => joint_calendar,
            IborKind::EurLibor { target } => target,
            IborKind::Custom {
                maturity_calendar, ..
            } => maturity_calendar,
        };
        cal.advance_period(
            value_date,
            self.header.tenor,
            self.convention,
            self.end_of_month,
        )
    }

    fn forecast_fixing(&self, fixing_date: Date) -> Result<Rate> {
        if let IborKind::Proxy {
            index,
            gearing,
            spread,
        } = &self.kind
        {
            let fixing = match index.past_fixing(fixing_date)? {
                Some(fixing) => fixing,
                None => index.forecast_fixing(fixing_date)?,
            };
            return Ok(gearing.value()? * fixing + spread.value()?);
        }
        let d1 = self.value_date(fixing_date)?;
        let d2 = self.maturity_date(d1)?;
        let t = self.header.day_counter.year_fraction(d1, d2);
        if t <= 0.0 {
            return Err(QlError::InvalidOperation(format!(
                "\n cannot calculate forward rate between {d1} and {d2}:\n non positive time ({t}) using {} daycounter",
                self.header.day_counter.name()
            )));
        }
        match &self.kind {
            IborKind::Cdi => {
                let ts = self.term_structure.as_ref().ok_or_else(|| {
                    QlError::MissingData(format!(
                        "null term structure set to this instance of {}",
                        self.header.name
                    ))
                })?;
                let discount_start = ts.discount(d1, false)?;
                let discount_end = ts.discount(d2, false)?;
                Ok((discount_start / discount_end).powf(1.0 / t) - 1.0)
            }
            _ => self.forecast_fixing_for_dates(d1, d2, t),
        }
    }
}

/// Base class for overnight interest-rate indexes (`QuantLib::OvernightIndex`).
#[derive(Debug, Clone)]
pub struct OvernightIndex(IborIndex);

impl OvernightIndex {
    /// Creates an `OvernightIndex` without a forwarding curve.
    pub fn new(
        family_name: impl Into<String>,
        settlement_days: Natural,
        currency: Currency,
        fixing_calendar: Calendar,
        day_counter: DayCounter,
    ) -> Self {
        Self::with_forwarding(
            family_name,
            settlement_days,
            currency,
            fixing_calendar,
            day_counter,
            None,
        )
    }

    /// Creates an `OvernightIndex` with an optional forwarding [`YieldTermStructure`].
    pub fn with_forwarding(
        family_name: impl Into<String>,
        settlement_days: Natural,
        currency: Currency,
        fixing_calendar: Calendar,
        day_counter: DayCounter,
        forwarding: Option<Arc<dyn YieldTermStructure>>,
    ) -> Self {
        Self(IborIndex::with_forwarding(
            family_name,
            Period::new(1, TimeUnit::Days),
            settlement_days,
            currency,
            fixing_calendar,
            BusinessDayConvention::Following,
            false,
            day_counter,
            forwarding,
        ))
    }

    /// Attaches a shared [`FixingHistory`] to this index.
    pub fn with_fixing_history(mut self, fixing_history: FixingHistory) -> Self {
        self.0 = self.0.with_fixing_history(fixing_history);
        self
    }

    /// Returns a clone of this index linked to a different forwarding curve.
    pub fn clone_with_forwarding(&self, forwarding: Option<Arc<dyn YieldTermStructure>>) -> Self {
        Self(self.0.clone_with_forwarding(forwarding))
    }

    /// Borrows the underlying [`IborIndex`].
    #[inline]
    pub const fn as_ibor(&self) -> &IborIndex {
        &self.0
    }

    /// Converts into the underlying [`IborIndex`].
    #[inline]
    pub fn into_ibor(self) -> IborIndex {
        self.0
    }
}

impl Deref for OvernightIndex {
    type Target = IborIndex;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl From<OvernightIndex> for IborIndex {
    fn from(idx: OvernightIndex) -> Self {
        idx.0
    }
}

impl Index for OvernightIndex {
    fn name(&self) -> String {
        self.0.name()
    }

    fn fixing_calendar(&self) -> Calendar {
        self.0.fixing_calendar()
    }

    fn is_valid_fixing_date(&self, fixing_date: Date) -> bool {
        self.0.is_valid_fixing_date(fixing_date)
    }

    fn fixing_history(&self) -> &FixingHistory {
        self.0.fixing_history()
    }

    fn fixing(
        &self,
        fixing_date: Date,
        eval_date: Date,
        forecast_todays_fixing: bool,
    ) -> Result<Real> {
        self.0
            .fixing(fixing_date, eval_date, forecast_todays_fixing)
    }
}

impl InterestRateIndex for OvernightIndex {
    fn family_name(&self) -> &str {
        self.0.family_name()
    }

    fn tenor(&self) -> Period {
        self.0.tenor()
    }

    fn fixing_days(&self) -> Natural {
        self.0.fixing_days()
    }

    fn currency(&self) -> &Currency {
        self.0.currency()
    }

    fn day_counter(&self) -> &DayCounter {
        self.0.day_counter()
    }

    fn fixing_date(&self, value_date: Date) -> Result<Date> {
        self.0.fixing_date(value_date)
    }

    fn value_date(&self, fixing_date: Date) -> Result<Date> {
        self.0.value_date(fixing_date)
    }

    fn maturity_date(&self, value_date: Date) -> Result<Date> {
        self.0.maturity_date(value_date)
    }

    fn forecast_fixing(&self, fixing_date: Date) -> Result<Rate> {
        self.0.forecast_fixing(fixing_date)
    }
}

pub(crate) fn libor_convention(p: Period) -> Result<BusinessDayConvention> {
    match p.units() {
        TimeUnit::Days | TimeUnit::Weeks => Ok(BusinessDayConvention::Following),
        TimeUnit::Months | TimeUnit::Years => Ok(BusinessDayConvention::ModifiedFollowing),
        other => Err(QlError::InvalidArgument(format!(
            "invalid time units ({other})"
        ))),
    }
}

pub(crate) fn libor_eom(p: Period) -> Result<bool> {
    match p.units() {
        TimeUnit::Days | TimeUnit::Weeks => Ok(false),
        TimeUnit::Months | TimeUnit::Years => Ok(true),
        other => Err(QlError::InvalidArgument(format!(
            "invalid time units ({other})"
        ))),
    }
}

/// Base class for all ICE LIBOR indexes except EUR, O/N, and S/N (`QuantLib::Libor`).
#[derive(Debug, Clone)]
pub struct Libor(IborIndex);

impl Libor {
    /// Creates a `Libor` index, validating that `tenor` is not daily and `currency` is not `EUR`.
    pub fn new(
        family_name: impl Into<String>,
        tenor: Period,
        settlement_days: Natural,
        currency: Currency,
        financial_center_calendar: Calendar,
        day_counter: DayCounter,
        forwarding: Option<Arc<dyn YieldTermStructure>>,
    ) -> Result<Self> {
        if currency == EURCurrency::new() {
            return Err(QlError::InvalidArgument(
                "for EUR Libor dedicated EurLibor constructor must be used".into(),
            ));
        }
        let conv = libor_convention(tenor)?;
        let eom = libor_eom(tenor)?;
        let uk_cal: Calendar = UnitedKingdom::new(UnitedKingdomMarket::Exchange).into();
        let joint_cal: Calendar = JointCalendar::new(
            vec![uk_cal.clone(), financial_center_calendar],
            JointCalendarRule::JoinHolidays,
        )
        .into();

        let header = InterestRateIndexHeader::new(
            family_name,
            tenor,
            settlement_days,
            currency,
            uk_cal,
            day_counter,
        );
        if header.tenor.units() == TimeUnit::Days {
            return Err(QlError::InvalidArgument(format!(
                "for daily tenors ({}) dedicated DailyTenor constructor must be used",
                header.tenor
            )));
        }

        Ok(Self(IborIndex {
            header,
            convention: conv,
            end_of_month: eom,
            term_structure: forwarding,
            fixing_history: FixingHistory::new(),
            kind: IborKind::Libor {
                joint_calendar: joint_cal,
            },
        }))
    }

    /// Attaches a shared [`FixingHistory`] to this index.
    pub fn with_fixing_history(mut self, fixing_history: FixingHistory) -> Self {
        self.0 = self.0.with_fixing_history(fixing_history);
        self
    }

    /// Returns the joint London + financial center calendar.
    pub fn joint_calendar(&self) -> &Calendar {
        match &self.0.kind {
            IborKind::Libor { joint_calendar, .. } => joint_calendar,
            _ => &self.0.header.fixing_calendar,
        }
    }

    /// Returns a clone linked to a different forwarding curve.
    pub fn clone_with_forwarding(&self, forwarding: Option<Arc<dyn YieldTermStructure>>) -> Self {
        Self(self.0.clone_with_forwarding(forwarding))
    }

    /// Converts into the underlying [`IborIndex`].
    #[inline]
    pub fn into_ibor(self) -> IborIndex {
        self.0
    }
}

impl Deref for Libor {
    type Target = IborIndex;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl From<Libor> for IborIndex {
    fn from(idx: Libor) -> Self {
        idx.0
    }
}

impl Index for Libor {
    fn name(&self) -> String {
        self.0.name()
    }

    fn fixing_calendar(&self) -> Calendar {
        self.0.fixing_calendar()
    }

    fn is_valid_fixing_date(&self, fixing_date: Date) -> bool {
        self.0.is_valid_fixing_date(fixing_date)
    }

    fn fixing_history(&self) -> &FixingHistory {
        self.0.fixing_history()
    }

    fn fixing(
        &self,
        fixing_date: Date,
        eval_date: Date,
        forecast_todays_fixing: bool,
    ) -> Result<Real> {
        self.0
            .fixing(fixing_date, eval_date, forecast_todays_fixing)
    }
}

impl InterestRateIndex for Libor {
    fn family_name(&self) -> &str {
        self.0.family_name()
    }

    fn tenor(&self) -> Period {
        self.0.tenor()
    }

    fn fixing_days(&self) -> Natural {
        self.0.fixing_days()
    }

    fn currency(&self) -> &Currency {
        self.0.currency()
    }

    fn day_counter(&self) -> &DayCounter {
        self.0.day_counter()
    }

    fn fixing_date(&self, value_date: Date) -> Result<Date> {
        self.0.fixing_date(value_date)
    }

    fn value_date(&self, fixing_date: Date) -> Result<Date> {
        self.0.value_date(fixing_date)
    }

    fn maturity_date(&self, value_date: Date) -> Result<Date> {
        self.0.maturity_date(value_date)
    }

    fn forecast_fixing(&self, fixing_date: Date) -> Result<Rate> {
        self.0.forecast_fixing(fixing_date)
    }
}

/// Base class for O/N and S/N ICE LIBOR indexes except EUR (`QuantLib::DailyTenorLibor`).
#[derive(Debug, Clone)]
pub struct DailyTenorLibor(IborIndex);

impl DailyTenorLibor {
    /// Creates a `DailyTenorLibor` index, validating that `currency` is not `EUR`.
    pub fn new(
        family_name: impl Into<String>,
        settlement_days: Natural,
        currency: Currency,
        financial_center_calendar: Calendar,
        day_counter: DayCounter,
        forwarding: Option<Arc<dyn YieldTermStructure>>,
    ) -> Result<Self> {
        if currency == EURCurrency::new() {
            return Err(QlError::InvalidArgument(
                "for EUR Libor dedicated EurLibor constructor must be used".into(),
            ));
        }
        let uk_cal: Calendar = UnitedKingdom::new(UnitedKingdomMarket::Exchange).into();
        let joint_cal: Calendar = JointCalendar::new(
            vec![uk_cal, financial_center_calendar],
            JointCalendarRule::JoinHolidays,
        )
        .into();
        Ok(Self(IborIndex::with_forwarding(
            family_name,
            Period::new(1, TimeUnit::Days),
            settlement_days,
            currency,
            joint_cal,
            BusinessDayConvention::Following,
            false,
            day_counter,
            forwarding,
        )))
    }

    /// Attaches a shared [`FixingHistory`] to this index.
    pub fn with_fixing_history(mut self, fixing_history: FixingHistory) -> Self {
        self.0 = self.0.with_fixing_history(fixing_history);
        self
    }

    /// Returns a clone linked to a different forwarding curve.
    pub fn clone_with_forwarding(&self, forwarding: Option<Arc<dyn YieldTermStructure>>) -> Self {
        Self(self.0.clone_with_forwarding(forwarding))
    }

    /// Converts into the underlying [`IborIndex`].
    #[inline]
    pub fn into_ibor(self) -> IborIndex {
        self.0
    }
}

impl Deref for DailyTenorLibor {
    type Target = IborIndex;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl From<DailyTenorLibor> for IborIndex {
    fn from(idx: DailyTenorLibor) -> Self {
        idx.0
    }
}

impl Index for DailyTenorLibor {
    fn name(&self) -> String {
        self.0.name()
    }

    fn fixing_calendar(&self) -> Calendar {
        self.0.fixing_calendar()
    }

    fn is_valid_fixing_date(&self, fixing_date: Date) -> bool {
        self.0.is_valid_fixing_date(fixing_date)
    }

    fn fixing_history(&self) -> &FixingHistory {
        self.0.fixing_history()
    }

    fn fixing(
        &self,
        fixing_date: Date,
        eval_date: Date,
        forecast_todays_fixing: bool,
    ) -> Result<Real> {
        self.0
            .fixing(fixing_date, eval_date, forecast_todays_fixing)
    }
}

impl InterestRateIndex for DailyTenorLibor {
    fn family_name(&self) -> &str {
        self.0.family_name()
    }

    fn tenor(&self) -> Period {
        self.0.tenor()
    }

    fn fixing_days(&self) -> Natural {
        self.0.fixing_days()
    }

    fn currency(&self) -> &Currency {
        self.0.currency()
    }

    fn day_counter(&self) -> &DayCounter {
        self.0.day_counter()
    }

    fn fixing_date(&self, value_date: Date) -> Result<Date> {
        self.0.fixing_date(value_date)
    }

    fn value_date(&self, fixing_date: Date) -> Result<Date> {
        self.0.value_date(fixing_date)
    }

    fn maturity_date(&self, value_date: Date) -> Result<Date> {
        self.0.maturity_date(value_date)
    }

    fn forecast_fixing(&self, fixing_date: Date) -> Result<Rate> {
        self.0.forecast_fixing(fixing_date)
    }
}

/// LIBOR-like index with custom calendars for fixing, value, and maturity dates
/// (`QuantLib::CustomIborIndex`).
#[derive(Debug, Clone)]
pub struct CustomIborIndex(IborIndex);

impl CustomIborIndex {
    /// Creates a `CustomIborIndex` without a forwarding curve.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn new(
        family_name: impl Into<String>,
        tenor: Period,
        settlement_days: Natural,
        currency: Currency,
        fixing_calendar: Calendar,
        value_calendar: Calendar,
        maturity_calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
        day_counter: DayCounter,
    ) -> Self {
        Self::with_forwarding(
            family_name,
            tenor,
            settlement_days,
            currency,
            fixing_calendar,
            value_calendar,
            maturity_calendar,
            convention,
            end_of_month,
            day_counter,
            None,
        )
    }

    /// Creates a `CustomIborIndex` with an optional forwarding [`YieldTermStructure`].
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn with_forwarding(
        family_name: impl Into<String>,
        tenor: Period,
        settlement_days: Natural,
        currency: Currency,
        fixing_calendar: Calendar,
        value_calendar: Calendar,
        maturity_calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
        day_counter: DayCounter,
        forwarding: Option<Arc<dyn YieldTermStructure>>,
    ) -> Self {
        Self(IborIndex {
            header: InterestRateIndexHeader::new(
                family_name,
                tenor,
                settlement_days,
                currency,
                fixing_calendar,
                day_counter,
            ),
            convention,
            end_of_month,
            term_structure: forwarding,
            fixing_history: FixingHistory::new(),
            kind: IborKind::Custom {
                value_calendar,
                maturity_calendar,
            },
        })
    }

    /// Attaches a shared [`FixingHistory`] to this index.
    pub fn with_fixing_history(mut self, fixing_history: FixingHistory) -> Self {
        self.0 = self.0.with_fixing_history(fixing_history);
        self
    }

    /// Returns the calendar used for value-date advancement.
    pub fn value_calendar(&self) -> &Calendar {
        match &self.0.kind {
            IborKind::Custom { value_calendar, .. } => value_calendar,
            _ => &self.0.header.fixing_calendar,
        }
    }

    /// Returns the calendar used for maturity-date advancement and adjustment.
    pub fn maturity_calendar(&self) -> &Calendar {
        match &self.0.kind {
            IborKind::Custom {
                maturity_calendar, ..
            } => maturity_calendar,
            _ => &self.0.header.fixing_calendar,
        }
    }

    /// Returns a clone linked to a different forwarding curve.
    pub fn clone_with_forwarding(&self, forwarding: Option<Arc<dyn YieldTermStructure>>) -> Self {
        Self(self.0.clone_with_forwarding(forwarding))
    }

    /// Converts into the underlying [`IborIndex`].
    #[inline]
    pub fn into_ibor(self) -> IborIndex {
        self.0
    }
}

impl Deref for CustomIborIndex {
    type Target = IborIndex;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl From<CustomIborIndex> for IborIndex {
    fn from(idx: CustomIborIndex) -> Self {
        idx.0
    }
}

impl Index for CustomIborIndex {
    fn name(&self) -> String {
        self.0.name()
    }

    fn fixing_calendar(&self) -> Calendar {
        self.0.fixing_calendar()
    }

    fn is_valid_fixing_date(&self, fixing_date: Date) -> bool {
        self.0.is_valid_fixing_date(fixing_date)
    }

    fn fixing_history(&self) -> &FixingHistory {
        self.0.fixing_history()
    }

    fn fixing(
        &self,
        fixing_date: Date,
        eval_date: Date,
        forecast_todays_fixing: bool,
    ) -> Result<Real> {
        self.0
            .fixing(fixing_date, eval_date, forecast_todays_fixing)
    }
}

impl InterestRateIndex for CustomIborIndex {
    fn family_name(&self) -> &str {
        self.0.family_name()
    }

    fn tenor(&self) -> Period {
        self.0.tenor()
    }

    fn fixing_days(&self) -> Natural {
        self.0.fixing_days()
    }

    fn currency(&self) -> &Currency {
        self.0.currency()
    }

    fn day_counter(&self) -> &DayCounter {
        self.0.day_counter()
    }

    fn fixing_date(&self, value_date: Date) -> Result<Date> {
        self.0.fixing_date(value_date)
    }

    fn value_date(&self, fixing_date: Date) -> Result<Date> {
        self.0.value_date(fixing_date)
    }

    fn maturity_date(&self, value_date: Date) -> Result<Date> {
        self.0.maturity_date(value_date)
    }

    fn forecast_fixing(&self, fixing_date: Date) -> Result<Rate> {
        self.0.forecast_fixing(fixing_date)
    }
}

/// BRL-CDI overnight index (`QuantLib::Cdi`).
#[derive(Debug, Clone)]
pub struct Cdi(OvernightIndex);

impl Default for Cdi {
    fn default() -> Self {
        Self::new(None)
    }
}

impl Cdi {
    /// Creates a `Cdi` index with an optional forwarding [`YieldTermStructure`].
    pub fn new(forwarding: Option<Arc<dyn YieldTermStructure>>) -> Self {
        let brl_cal: Calendar = Brazil::new(BrazilMarket::Settlement).into();
        let dc: DayCounter = rustingale_time::daycounters::Business252::new(brl_cal.clone()).into();
        let mut ibor = IborIndex::with_forwarding(
            "CDI",
            Period::new(1, TimeUnit::Days),
            0,
            rustingale_currencies::BRLCurrency::new(),
            brl_cal,
            BusinessDayConvention::Following,
            false,
            dc,
            forwarding,
        );
        ibor.kind = IborKind::Cdi;
        Self(OvernightIndex(ibor))
    }

    /// Attaches a shared [`FixingHistory`] to this index.
    pub fn with_fixing_history(mut self, fixing_history: FixingHistory) -> Self {
        self.0 = self.0.with_fixing_history(fixing_history);
        self
    }

    /// Returns a clone linked to a different forwarding curve.
    pub fn clone_with_forwarding(&self, forwarding: Option<Arc<dyn YieldTermStructure>>) -> Self {
        Self(self.0.clone_with_forwarding(forwarding))
    }

    /// Converts into [`OvernightIndex`].
    #[inline]
    pub fn into_overnight(self) -> OvernightIndex {
        self.0
    }

    /// Converts into [`IborIndex`].
    #[inline]
    pub fn into_ibor(self) -> IborIndex {
        self.0.into_ibor()
    }
}

impl Deref for Cdi {
    type Target = OvernightIndex;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl From<Cdi> for OvernightIndex {
    fn from(idx: Cdi) -> Self {
        idx.0
    }
}

impl From<Cdi> for IborIndex {
    fn from(idx: Cdi) -> Self {
        idx.0.into_ibor()
    }
}

impl Index for Cdi {
    fn name(&self) -> String {
        self.0.name()
    }

    fn fixing_calendar(&self) -> Calendar {
        self.0.fixing_calendar()
    }

    fn is_valid_fixing_date(&self, fixing_date: Date) -> bool {
        self.0.is_valid_fixing_date(fixing_date)
    }

    fn fixing_history(&self) -> &FixingHistory {
        self.0.fixing_history()
    }

    fn fixing(
        &self,
        fixing_date: Date,
        eval_date: Date,
        forecast_todays_fixing: bool,
    ) -> Result<Real> {
        self.0
            .fixing(fixing_date, eval_date, forecast_todays_fixing)
    }
}

impl InterestRateIndex for Cdi {
    fn family_name(&self) -> &str {
        self.0.family_name()
    }

    fn tenor(&self) -> Period {
        self.0.tenor()
    }

    fn fixing_days(&self) -> Natural {
        self.0.fixing_days()
    }

    fn currency(&self) -> &Currency {
        self.0.currency()
    }

    fn day_counter(&self) -> &DayCounter {
        self.0.day_counter()
    }

    fn fixing_date(&self, value_date: Date) -> Result<Date> {
        self.0.fixing_date(value_date)
    }

    fn value_date(&self, fixing_date: Date) -> Result<Date> {
        self.0.value_date(fixing_date)
    }

    fn maturity_date(&self, value_date: Date) -> Result<Date> {
        self.0.maturity_date(value_date)
    }

    fn forecast_fixing(&self, fixing_date: Date) -> Result<Rate> {
        self.0.forecast_fixing(fixing_date)
    }
}

/// Helper constructor for `EURLibor` (creates an `IborIndex` with `IborKind::EurLibor`).
pub(crate) fn build_eurlibor(
    tenor: Period,
    forwarding: Option<Arc<dyn YieldTermStructure>>,
) -> Result<IborIndex> {
    let conv = libor_convention(tenor)?;
    let eom = libor_eom(tenor)?;
    let uk_cal: Calendar = UnitedKingdom::new(UnitedKingdomMarket::Exchange).into();
    let target_cal: Calendar = Target::new().into();
    let fixing_cal: Calendar = JointCalendar::new(
        vec![uk_cal, target_cal.clone()],
        JointCalendarRule::JoinHolidays,
    )
    .into();
    let header = InterestRateIndexHeader::new(
        "EURLibor",
        tenor,
        2,
        EURCurrency::new(),
        fixing_cal,
        rustingale_time::daycounters::Actual360::new().into(),
    );
    if header.tenor.units() == TimeUnit::Days {
        return Err(QlError::InvalidArgument(format!(
            "for daily tenors ({}) dedicated DailyTenor constructor must be used",
            header.tenor
        )));
    }
    Ok(IborIndex {
        header,
        convention: conv,
        end_of_month: eom,
        term_structure: forwarding,
        fixing_history: FixingHistory::new(),
        kind: IborKind::EurLibor { target: target_cal },
    })
}
