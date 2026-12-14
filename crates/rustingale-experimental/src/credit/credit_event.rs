//! Credit events and the contracts they trigger
//! (`ql/experimental/credit/{defaulttype,defaultevent,defaultprobabilitykey,issuer,recoveryratequote}.{hpp,cpp}`).

use std::collections::BTreeMap;
use std::sync::Arc;

use rustingale_core::{QlError, Real, Result, ql_require};
use rustingale_currencies::Currency;
use rustingale_termstructures::credit::DefaultProbabilityTermStructure;
use rustingale_time::{Date, Period};

use super::basket::CreditName;

/// The rank of an obligation (`QuantLib::Seniority`; `NoSeniority` is
/// `None`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Seniority {
    /// Secured or domestic debt (`SecDom`).
    SecuredDomestic,
    /// Senior unsecured or foreign debt (`SnrFor`).
    SeniorForeign,
    /// Subordinated or lower tier 2 debt (`SubLT2`).
    LowerTier2,
    /// Junior subordinated or upper tier 2 debt (`JrSubT2`).
    UpperTier2,
    /// Preference shares or tier 1 capital (`PrefT1`).
    PreferenceTier1,
}

impl Seniority {
    /// All the ranks, from the highest.
    pub const ALL: [Self; 5] = [
        Self::SecuredDomestic,
        Self::SeniorForeign,
        Self::LowerTier2,
        Self::UpperTier2,
        Self::PreferenceTier1,
    ];

    /// The recovery rate that ISDA's conventions assume
    /// (`RecoveryRateQuote::conventionalRecovery`).
    pub const fn conventional_recovery(self) -> Real {
        match self {
            Self::SecuredDomestic => 0.65,
            Self::SeniorForeign => 0.4,
            Self::LowerTier2 | Self::UpperTier2 => 0.2,
            Self::PreferenceTier1 => 0.15,
        }
    }
}

/// The kinds of restructuring (`QuantLib::Restructuring`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Restructuring {
    /// Modified restructuring (`MR`).
    Modified,
    /// Modified-modified restructuring (`MM`).
    ModifiedModified,
    /// Full restructuring (`CR`).
    Full,
}

/// What has happened to an issuer (`QuantLib::DefaultType` of an event, with
/// the amount of `FailureToPayEvent`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CreditEventType {
    /// Bankruptcy, which triggers any contract.
    Bankruptcy,
    /// A payment of the given amount has been missed.
    FailureToPay(Real),
    /// Repudiation or moratorium.
    RepudiationMoratorium,
    /// Acceleration of an obligation.
    Acceleration,
    /// Default on an obligation.
    Default,
    /// Downgrade, not an ISDA event.
    Downgrade,
    /// Merger, not an ISDA event.
    Merger,
    /// Restructuring of the debt.
    Restructuring(Restructuring),
}

/// What a contract protects against (`QuantLib::DefaultType` of a contract,
/// with `FailureToPay`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CoveredEvent {
    /// Bankruptcy.
    Bankruptcy,
    /// Failure to pay at least `amount_required`, once the `grace_period` is
    /// over.
    FailureToPay {
        /// The time that the issuer is given to make up for it.
        grace_period: Period,
        /// The smallest amount that counts.
        amount_required: Real,
    },
    /// Repudiation or moratorium.
    RepudiationMoratorium,
    /// Acceleration of an obligation.
    Acceleration,
    /// Default on an obligation.
    Default,
    /// Downgrade, not an ISDA event.
    Downgrade,
    /// Merger, not an ISDA event.
    Merger,
    /// Restructuring of the given kind, or of any.
    Restructuring(Option<Restructuring>),
}

impl CoveredEvent {
    /// Whether `event`, of the given `date`, counts as of `as_of`
    /// (`matchesEventType`).
    fn is_triggered_by(&self, event: CreditEventType, date: Date, as_of: Date) -> bool {
        use CreditEventType as Event;

        match (self, event) {
            (
                Self::FailureToPay {
                    grace_period,
                    amount_required,
                },
                Event::FailureToPay(amount),
            ) => amount >= *amount_required && date + *grace_period <= as_of,
            (Self::Restructuring(covered), Event::Restructuring(kind)) => {
                covered.is_none_or(|covered| covered == kind)
            }
            (_, Event::Bankruptcy)
            | (Self::RepudiationMoratorium, Event::RepudiationMoratorium)
            | (Self::Acceleration, Event::Acceleration)
            | (Self::Default, Event::Default)
            | (Self::Downgrade, Event::Downgrade)
            | (Self::Merger, Event::Merger) => true,
            _ => false,
        }
    }
}

/// What a contract covers: which events on which debt
/// (`QuantLib::DefaultProbKey`).
#[derive(Debug, Clone, PartialEq)]
pub struct DefaultKey {
    covered: Vec<CoveredEvent>,
    currency: Currency,
    seniority: Option<Seniority>,
}

impl DefaultKey {
    /// Contract on the `covered` events of debt in `currency` with the given
    /// `seniority`, or with any.
    ///
    /// # Errors
    /// Returns an error if a kind of event is covered more than once.
    pub fn new(
        covered: Vec<CoveredEvent>,
        currency: Currency,
        seniority: Option<Seniority>,
    ) -> Result<Self> {
        let duplicated = covered.iter().enumerate().any(|(i, event)| {
            covered[..i]
                .iter()
                .any(|other| std::mem::discriminant(other) == std::mem::discriminant(event))
        });
        ql_require!(!duplicated, "duplicated event type in contract definition");
        Ok(Self {
            covered,
            currency,
            seniority,
        })
    }

    /// The contract usual for North American corporates: failure to pay,
    /// bankruptcy and the given restructuring, if any
    /// (`QuantLib::NorthAmericaCorpDefaultKey`, whose defaults are 30 days of
    /// grace, an amount of a million and full restructuring).
    pub fn north_american_corporate(
        currency: Currency,
        seniority: Option<Seniority>,
        grace_period: Period,
        amount_required: Real,
        restructuring: Option<Restructuring>,
    ) -> Self {
        let mut covered = vec![
            CoveredEvent::FailureToPay {
                grace_period,
                amount_required,
            },
            CoveredEvent::Bankruptcy,
        ];
        covered.extend(restructuring.map(|kind| CoveredEvent::Restructuring(Some(kind))));
        Self {
            covered,
            currency,
            seniority,
        }
    }

    /// The events covered.
    pub fn covered_events(&self) -> &[CoveredEvent] {
        &self.covered
    }

    /// The currency of the debt.
    pub const fn currency(&self) -> &Currency {
        &self.currency
    }

    /// The seniority of the debt, if it matters.
    pub const fn seniority(&self) -> Option<Seniority> {
        self.seniority
    }

    /// Whether the default probabilities of both contracts are the same, the
    /// amounts and grace periods of failures to pay apart.
    fn has_same_curve(&self, other: &Self) -> bool {
        let same_event = |a: &CoveredEvent, b: &CoveredEvent| match (a, b) {
            (CoveredEvent::Restructuring(a), CoveredEvent::Restructuring(b)) => a == b,
            _ => std::mem::discriminant(a) == std::mem::discriminant(b),
        };
        self.currency == other.currency
            && self.seniority == other.seniority
            && self.covered.len() == other.covered.len()
            && self
                .covered
                .iter()
                .all(|a| other.covered.iter().any(|b| same_event(a, b)))
    }
}

/// What holders of defaulted debt got
/// (`QuantLib::DefaultEvent::DefaultSettlement`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DefaultSettlement {
    date: Date,
    recoveries: BTreeMap<Seniority, Real>,
}

impl DefaultSettlement {
    /// Settlement on `date` with a recovery rate for each seniority
    /// affected.
    ///
    /// # Errors
    /// Returns an error if a rate is not in `[0, 1]`.
    pub fn new(date: Date, recoveries: BTreeMap<Seniority, Real>) -> Result<Self> {
        ql_require!(
            recoveries.values().all(|r| (0.0..=1.0).contains(r)),
            "recovery rates must be in [0, 1]"
        );
        Ok(Self { date, recoveries })
    }

    /// Settlement on `date` with the same `recovery` for all seniorities.
    ///
    /// # Errors
    /// Returns an error if the rate is not in `[0, 1]`.
    pub fn uniform(date: Date, recovery: Real) -> Result<Self> {
        Self::new(
            date,
            Seniority::ALL.into_iter().map(|s| (s, recovery)).collect(),
        )
    }

    /// The date.
    pub const fn date(&self) -> Date {
        self.date
    }

    /// The recovery rate of `seniority`, if it was affected.
    pub fn recovery_rate(&self, seniority: Seniority) -> Option<Real> {
        self.recoveries.get(&seniority).copied()
    }
}

/// A credit event that has happened to the debt of an issuer in a currency
/// and of a seniority, with its settlement if known
/// (`QuantLib::DefaultEvent`, `FailureToPayEvent` and `BankruptcyEvent`).
#[derive(Debug, Clone, PartialEq)]
pub struct DefaultEvent {
    date: Date,
    event_type: CreditEventType,
    currency: Currency,
    seniority: Option<Seniority>,
    settlement: Option<DefaultSettlement>,
}

impl DefaultEvent {
    /// Event on `date` that hit the debt in `currency` of the given
    /// `seniority`, or of all.
    pub const fn new(
        date: Date,
        event_type: CreditEventType,
        currency: Currency,
        seniority: Option<Seniority>,
    ) -> Self {
        Self {
            date,
            event_type,
            currency,
            seniority,
            settlement: None,
        }
    }

    /// The event once settled.
    ///
    /// # Errors
    /// Returns an error if the settlement is before the event or leaves out a
    /// seniority that the event hit.
    pub fn with_settlement(mut self, settlement: DefaultSettlement) -> Result<Self> {
        ql_require!(
            settlement.date >= self.date,
            "settlement date should be after default date"
        );
        let settles = |seniority| settlement.recoveries.contains_key(&seniority);
        ql_require!(
            match self.seniority {
                Some(seniority) if self.event_type != CreditEventType::Bankruptcy =>
                    settles(seniority),
                _ => Seniority::ALL.into_iter().all(settles),
            },
            "settled events must have a recovery for each seniority hit"
        );
        self.settlement = Some(settlement);
        Ok(self)
    }

    /// The date of the event.
    pub const fn date(&self) -> Date {
        self.date
    }

    /// What happened.
    pub const fn event_type(&self) -> CreditEventType {
        self.event_type
    }

    /// The currency of the debt hit.
    pub const fn currency(&self) -> &Currency {
        &self.currency
    }

    /// The seniority of the debt hit; `None` is all.
    pub const fn seniority(&self) -> Option<Seniority> {
        self.seniority
    }

    /// The settlement, if known.
    pub const fn settlement(&self) -> Option<&DefaultSettlement> {
        self.settlement.as_ref()
    }

    /// Whether the event triggers `contract`, as known on `as_of`
    /// (`matchesDefaultKey`).
    ///
    /// The date matters for the grace period of failures to pay. An event
    /// that hit all the debt triggers contracts on any seniority; in C++ it
    /// triggers none that asks for one.
    pub fn triggers(&self, contract: &DefaultKey, as_of: Date) -> bool {
        let same_seniority = match (self.seniority, contract.seniority) {
            (Some(hit), Some(covered)) => hit == covered,
            _ => true,
        };
        same_seniority
            && self.currency == contract.currency
            && contract
                .covered
                .iter()
                .any(|covered| covered.is_triggered_by(self.event_type, self.date, as_of))
    }
}

/// A default curve for each kind of contract on a name, and what has happened
/// to it (`QuantLib::Issuer`).
#[derive(Clone)]
pub struct Issuer {
    curves: Vec<(DefaultKey, Arc<dyn DefaultProbabilityTermStructure>)>,
    events: Vec<DefaultEvent>,
}

impl std::fmt::Debug for Issuer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Issuer")
            .field("curves", &self.curves.len())
            .field("events", &self.events)
            .finish()
    }
}

impl Issuer {
    /// Issuer with the given `curves` by contract and past `events`, in any
    /// order.
    pub fn new(
        curves: Vec<(DefaultKey, Arc<dyn DefaultProbabilityTermStructure>)>,
        mut events: Vec<DefaultEvent>,
    ) -> Self {
        events.sort_by_key(DefaultEvent::date);
        Self { curves, events }
    }

    /// The curve for `contract`.
    ///
    /// # Errors
    /// Returns an error if there is none.
    pub fn default_probability(
        &self,
        contract: &DefaultKey,
    ) -> Result<&Arc<dyn DefaultProbabilityTermStructure>> {
        self.curves
            .iter()
            .find(|(key, _)| key.has_same_curve(contract))
            .map(|(_, curve)| curve)
            .ok_or_else(|| QlError::MissingData("probability curve not available".into()))
    }

    /// The events after `start` and up to `end` that trigger `contract`, as
    /// known on `end` (`defaultsBetween`; the first one is C++'s
    /// `defaultedBetween`).
    pub fn defaults_between<'a>(
        &'a self,
        start: Date,
        end: Date,
        contract: &'a DefaultKey,
    ) -> impl Iterator<Item = &'a DefaultEvent> + 'a {
        triggering_events(&self.events, contract, start, end)
    }

    /// The exposure of a basket to `contract` on this issuer, called `name`,
    /// with its curve and its past events (what `QuantLib::Pool` holds).
    ///
    /// # Errors
    /// Returns an error if there is no curve for the contract or the notional
    /// is not positive.
    pub fn exposure(
        &self,
        name: impl Into<String>,
        notional: Real,
        contract: DefaultKey,
    ) -> Result<CreditName> {
        let curve = Arc::clone(self.default_probability(&contract)?);
        Ok(CreditName::new(name, notional, curve)?.with_events(contract, self.events.clone()))
    }
}

/// The `events` after `start` and up to `end` that trigger `contract`.
pub(super) fn triggering_events<'a>(
    events: &'a [DefaultEvent],
    contract: &'a DefaultKey,
    start: Date,
    end: Date,
) -> impl Iterator<Item = &'a DefaultEvent> + 'a {
    events
        .iter()
        .filter(move |event| start < event.date && event.date <= end)
        .filter(move |event| event.triggers(contract, end))
}
