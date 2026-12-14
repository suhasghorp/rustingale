//! United States calendars matching `ql/time/calendars/unitedstates.hpp` and
//! `ql/time/calendars/unitedstates.cpp`.

use crate::calendar::{
    Calendar, CalendarImpl, CalendarRepr, is_western_weekend, western_easter_monday,
};
use crate::date::{Date, Day, Month, Year};
use crate::weekday::Weekday;
use std::borrow::Cow;

/// Markets for the [`UnitedStates`] calendar (`QuantLib::UnitedStates::Market`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum UnitedStatesMarket {
    /// Generic settlement calendar (`US settlement`).
    #[default]
    Settlement,
    /// New York stock exchange calendar (`New York stock exchange`).
    NYSE,
    /// Government-bond calendar (`US government bond market`).
    GovernmentBond,
    /// Off-peak days for NERC (`North American Energy Reliability Council`).
    NERC,
    /// Libor impact calendar (`US with Libor impact`).
    LiborImpact,
    /// Federal Reserve Bankwire System (`Federal Reserve Bankwire System`).
    FederalReserve,
    /// SOFR fixing calendar (`SOFR fixing calendar`).
    SOFR,
}

/// United States calendar (`QuantLib::UnitedStates`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct UnitedStates {
    market: UnitedStatesMarket,
}

impl UnitedStates {
    /// Creates a new `UnitedStates` calendar for the given market.
    pub const fn new(market: UnitedStatesMarket) -> Self {
        Self { market }
    }

    /// Returns the market for this calendar.
    pub const fn market(self) -> UnitedStatesMarket {
        self.market
    }
}

fn is_washington_birthday(d: Day, m: Month, y: Year, w: Weekday) -> bool {
    if y >= 1971 {
        // Third Monday in February
        (15..=21).contains(&d) && matches!(w, Weekday::Monday) && matches!(m, Month::February)
    } else {
        // February 22nd, possibly adjusted
        (d == 22
            || (d == 23 && matches!(w, Weekday::Monday))
            || (d == 21 && matches!(w, Weekday::Friday)))
            && matches!(m, Month::February)
    }
}

fn is_memorial_day(d: Day, m: Month, y: Year, w: Weekday) -> bool {
    if y >= 1971 {
        // Last Monday in May
        d >= 25 && matches!(w, Weekday::Monday) && matches!(m, Month::May)
    } else {
        // May 30th, possibly adjusted
        (d == 30
            || (d == 31 && matches!(w, Weekday::Monday))
            || (d == 29 && matches!(w, Weekday::Friday)))
            && matches!(m, Month::May)
    }
}

fn is_labor_day(d: Day, m: Month, w: Weekday) -> bool {
    // First Monday in September
    d <= 7 && matches!(w, Weekday::Monday) && matches!(m, Month::September)
}

fn is_columbus_day(d: Day, m: Month, y: Year, w: Weekday) -> bool {
    // Second Monday in October
    (8..=14).contains(&d)
        && matches!(w, Weekday::Monday)
        && matches!(m, Month::October)
        && y >= 1971
}

fn is_veterans_day(d: Day, m: Month, y: Year, w: Weekday) -> bool {
    if y <= 1970 || y >= 1978 {
        // November 11th, adjusted
        (d == 11
            || (d == 12 && matches!(w, Weekday::Monday))
            || (d == 10 && matches!(w, Weekday::Friday)))
            && matches!(m, Month::November)
    } else {
        // Fourth Monday in October
        (22..=28).contains(&d) && matches!(w, Weekday::Monday) && matches!(m, Month::October)
    }
}

fn is_veterans_day_no_saturday(d: Day, m: Month, y: Year, w: Weekday) -> bool {
    if y <= 1970 || y >= 1978 {
        // November 11th, adjusted, but no Saturday to Friday
        (d == 11 || (d == 12 && matches!(w, Weekday::Monday))) && matches!(m, Month::November)
    } else {
        // Fourth Monday in October
        (22..=28).contains(&d) && matches!(w, Weekday::Monday) && matches!(m, Month::October)
    }
}

fn is_juneteenth(d: Day, m: Month, y: Year, w: Weekday, move_to_friday: bool) -> bool {
    // Declared in 2021, but only observed by exchanges since 2022
    (d == 19
        || (d == 20 && matches!(w, Weekday::Monday))
        || (d == 18 && matches!(w, Weekday::Friday) && move_to_friday))
        && matches!(m, Month::June)
        && y >= 2022
}

fn is_settlement_business_day(date: Date) -> bool {
    let w = date.weekday();
    let (y, m, d) = date.ymd();

    if is_western_weekend(w)
        // New Year's Day (possibly moved to Monday if on Sunday)
        || ((d == 1 || (d == 2 && w == Weekday::Monday)) && m == Month::January)
        // (or to Friday if on Saturday)
        || (d == 31 && w == Weekday::Friday && m == Month::December)
        // Martin Luther King's birthday (third Monday in January)
        || ((15..=21).contains(&d) && w == Weekday::Monday && m == Month::January && y >= 1983)
        // Washington's birthday (third Monday in February)
        || is_washington_birthday(d, m, y, w)
        // Memorial Day (last Monday in May)
        || is_memorial_day(d, m, y, w)
        // Juneteenth (Monday if Sunday or Friday if Saturday)
        || is_juneteenth(d, m, y, w, true)
        // Independence Day (Monday if Sunday or Friday if Saturday)
        || ((d == 4 || (d == 5 && w == Weekday::Monday) || (d == 3 && w == Weekday::Friday))
            && m == Month::July)
        // Labor Day (first Monday in September)
        || is_labor_day(d, m, w)
        // Columbus Day (second Monday in October)
        || is_columbus_day(d, m, y, w)
        // Veterans' Day (Monday if Sunday or Friday if Saturday)
        || is_veterans_day(d, m, y, w)
        // Thanksgiving Day (fourth Thursday in November)
        || ((22..=28).contains(&d) && w == Weekday::Thursday && m == Month::November)
        // Christmas (Monday if Sunday or Friday if Saturday)
        || ((d == 25 || (d == 26 && w == Weekday::Monday) || (d == 24 && w == Weekday::Friday))
            && m == Month::December)
    {
        return false;
    }
    true
}

fn is_libor_impact_business_day(date: Date) -> bool {
    // Since 2015 Independence Day only impacts Libor if it falls on a weekday
    let w = date.weekday();
    let (y, m, d) = date.ymd();
    if ((d == 5 && w == Weekday::Monday) || (d == 3 && w == Weekday::Friday))
        && m == Month::July
        && y >= 2015
    {
        return true;
    }
    is_settlement_business_day(date)
}

fn is_nyse_special_closing(d: Day, dd: Day, m: Month, y: Year, w: Weekday) -> bool {
    // President Carter's Funeral
    (y == 2025 && m == Month::January && d == 9)
        // President Bush's Funeral
        || (y == 2018 && m == Month::December && d == 5)
        // Hurricane Sandy
        || (y == 2012 && m == Month::October && (d == 29 || d == 30))
        // President Ford's funeral
        || (y == 2007 && m == Month::January && d == 2)
        // President Reagan's funeral
        || (y == 2004 && m == Month::June && d == 11)
        // September 11-14, 2001
        || (y == 2001 && m == Month::September && (11..=14).contains(&d))
        // President Nixon's funeral
        || (y == 1994 && m == Month::April && d == 27)
        // Hurricane Gloria
        || (y == 1985 && m == Month::September && d == 27)
        // 1977 Blackout
        || (y == 1977 && m == Month::July && d == 14)
        // Funeral of former President Lyndon B. Johnson
        || (y == 1973 && m == Month::January && d == 25)
        // Funeral of former President Harry S. Truman
        || (y == 1972 && m == Month::December && d == 28)
        // National Day of Participation for the lunar exploration
        || (y == 1969 && m == Month::July && d == 21)
        // Funeral of former President Eisenhower
        || (y == 1969 && m == Month::March && d == 31)
        // Closed all day - heavy snow
        || (y == 1969 && m == Month::February && d == 10)
        // Day after Independence Day
        || (y == 1968 && m == Month::July && d == 5)
        // June 12-Dec. 31, 1968: four day week (closed on Wednesdays) - Paperwork Crisis
        || (y == 1968 && dd >= 163 && w == Weekday::Wednesday)
        // Day of mourning for Martin Luther King Jr.
        || (y == 1968 && m == Month::April && d == 9)
        // Funeral of President Kennedy
        || (y == 1963 && m == Month::November && d == 25)
        // Day before Decoration Day
        || (y == 1961 && m == Month::May && d == 29)
        // Day after Christmas
        || (y == 1958 && m == Month::December && d == 26)
        // Christmas Eve
        || (matches!(y, 1954 | 1956 | 1965) && m == Month::December && d == 24)
}

fn is_nyse_business_day(date: Date) -> bool {
    let w = date.weekday();
    let (y, m, d, dd) = date.ymd_doy();
    let em = western_easter_monday(y).unwrap_or(-100);

    if is_western_weekend(w)
        // New Year's Day (possibly moved to Monday if on Sunday)
        || ((d == 1 || (d == 2 && w == Weekday::Monday)) && m == Month::January)
        // Washington's birthday (third Monday in February)
        || is_washington_birthday(d, m, y, w)
        // Good Friday
        || dd == em - 3
        // Memorial Day (last Monday in May)
        || is_memorial_day(d, m, y, w)
        // Juneteenth (Monday if Sunday or Friday if Saturday)
        || is_juneteenth(d, m, y, w, true)
        // Independence Day (Monday if Sunday or Friday if Saturday)
        || ((d == 4 || (d == 5 && w == Weekday::Monday) || (d == 3 && w == Weekday::Friday))
            && m == Month::July)
        // Labor Day (first Monday in September)
        || is_labor_day(d, m, w)
        // Thanksgiving Day (fourth Thursday in November)
        || ((22..=28).contains(&d) && w == Weekday::Thursday && m == Month::November)
        // Christmas (Monday if Sunday or Friday if Saturday)
        || ((d == 25 || (d == 26 && w == Weekday::Monday) || (d == 24 && w == Weekday::Friday))
            && m == Month::December)
    {
        return false;
    }

    // Martin Luther King's birthday (third Monday in January, since 1998)
    if y >= 1998 && (15..=21).contains(&d) && w == Weekday::Monday && m == Month::January {
        return false;
    }

    // Presidential election days
    if (y <= 1968 || (y <= 1980 && y % 4 == 0))
        && m == Month::November
        && d <= 7
        && w == Weekday::Tuesday
    {
        return false;
    }

    !is_nyse_special_closing(d, dd, m, y, w)
}

fn is_government_bond_business_day(date: Date) -> bool {
    let w = date.weekday();
    let (y, m, d, dd) = date.ymd_doy();
    let em = western_easter_monday(y).unwrap_or(-100);

    if is_western_weekend(w)
        // New Year's Day (possibly moved to Monday if on Sunday)
        || ((d == 1 || (d == 2 && w == Weekday::Monday)) && m == Month::January)
        // Martin Luther King's birthday (third Monday in January)
        || ((15..=21).contains(&d) && w == Weekday::Monday && m == Month::January && y >= 1983)
        // Washington's birthday (third Monday in February)
        || is_washington_birthday(d, m, y, w)
        // Good Friday (since 1996, early close rather than full close when on first Friday of month)
        || (dd == em - 3 && (y < 1996 || d > 7))
        // Memorial Day (last Monday in May)
        || is_memorial_day(d, m, y, w)
        // Juneteenth (Monday if Sunday or Friday if Saturday)
        || is_juneteenth(d, m, y, w, true)
        // Independence Day (Monday if Sunday or Friday if Saturday)
        || ((d == 4 || (d == 5 && w == Weekday::Monday) || (d == 3 && w == Weekday::Friday))
            && m == Month::July)
        // Labor Day (first Monday in September)
        || is_labor_day(d, m, w)
        // Columbus Day (second Monday in October)
        || is_columbus_day(d, m, y, w)
        // Veterans' Day (Monday if Sunday)
        || is_veterans_day_no_saturday(d, m, y, w)
        // Thanksgiving Day (fourth Thursday in November)
        || ((22..=28).contains(&d) && w == Weekday::Thursday && m == Month::November)
        // Christmas (Monday if Sunday or Friday if Saturday)
        || ((d == 25 || (d == 26 && w == Weekday::Monday) || (d == 24 && w == Weekday::Friday))
            && m == Month::December)
    {
        return false;
    }

    // Special closings
    if (y == 2018 && m == Month::December && d == 5) // President Bush's Funeral
        || (y == 2012 && m == Month::October && d == 30) // Hurricane Sandy
        || (y == 2004 && m == Month::June && d == 11)
    // President Reagan's funeral
    {
        return false;
    }

    true
}

fn is_sofr_business_day(date: Date) -> bool {
    let dd = date.day_of_year();
    let y = date.year();

    // Good Friday
    if dd == western_easter_monday(y).unwrap_or(-100) - 3 {
        return false;
    }

    is_government_bond_business_day(date)
}

fn is_nerc_business_day(date: Date) -> bool {
    let w = date.weekday();
    let (y, m, d) = date.ymd();

    if is_western_weekend(w)
        // New Year's Day (possibly moved to Monday if on Sunday)
        || ((d == 1 || (d == 2 && w == Weekday::Monday)) && m == Month::January)
        // Memorial Day (last Monday in May)
        || is_memorial_day(d, m, y, w)
        // Independence Day (Monday if Sunday)
        || ((d == 4 || (d == 5 && w == Weekday::Monday)) && m == Month::July)
        // Labor Day (first Monday in September)
        || is_labor_day(d, m, w)
        // Thanksgiving Day (fourth Thursday in November)
        || ((22..=28).contains(&d) && w == Weekday::Thursday && m == Month::November)
        // Christmas (Monday if Sunday)
        || ((d == 25 || (d == 26 && w == Weekday::Monday)) && m == Month::December)
    {
        return false;
    }
    true
}

fn is_federal_reserve_business_day(date: Date) -> bool {
    let w = date.weekday();
    let (y, m, d) = date.ymd();

    if is_western_weekend(w)
        // New Year's Day (possibly moved to Monday if on Sunday)
        || ((d == 1 || (d == 2 && w == Weekday::Monday)) && m == Month::January)
        // Martin Luther King's birthday (third Monday in January)
        || ((15..=21).contains(&d) && w == Weekday::Monday && m == Month::January && y >= 1983)
        // Washington's birthday (third Monday in February)
        || is_washington_birthday(d, m, y, w)
        // Memorial Day (last Monday in May)
        || is_memorial_day(d, m, y, w)
        // Juneteenth (Monday if Sunday)
        || is_juneteenth(d, m, y, w, false)
        // Independence Day (Monday if Sunday)
        || ((d == 4 || (d == 5 && w == Weekday::Monday)) && m == Month::July)
        // Labor Day (first Monday in September)
        || is_labor_day(d, m, w)
        // Columbus Day (second Monday in October)
        || is_columbus_day(d, m, y, w)
        // Veterans' Day (Monday if Sunday)
        || is_veterans_day_no_saturday(d, m, y, w)
        // Thanksgiving Day (fourth Thursday in November)
        || ((22..=28).contains(&d) && w == Weekday::Thursday && m == Month::November)
        // Christmas (Monday if Sunday)
        || ((d == 25 || (d == 26 && w == Weekday::Monday)) && m == Month::December)
    {
        return false;
    }
    true
}

impl CalendarImpl for UnitedStates {
    fn name(&self) -> Cow<'static, str> {
        Cow::Borrowed(match self.market {
            UnitedStatesMarket::Settlement => "US settlement",
            UnitedStatesMarket::LiborImpact => "US with Libor impact",
            UnitedStatesMarket::NYSE => "New York stock exchange",
            UnitedStatesMarket::GovernmentBond => "US government bond market",
            UnitedStatesMarket::SOFR => "SOFR fixing calendar",
            UnitedStatesMarket::NERC => "North American Energy Reliability Council",
            UnitedStatesMarket::FederalReserve => "Federal Reserve Bankwire System",
        })
    }

    fn is_business_day(&self, date: Date) -> bool {
        match self.market {
            UnitedStatesMarket::Settlement => is_settlement_business_day(date),
            UnitedStatesMarket::LiborImpact => is_libor_impact_business_day(date),
            UnitedStatesMarket::NYSE => is_nyse_business_day(date),
            UnitedStatesMarket::GovernmentBond => is_government_bond_business_day(date),
            UnitedStatesMarket::SOFR => is_sofr_business_day(date),
            UnitedStatesMarket::NERC => is_nerc_business_day(date),
            UnitedStatesMarket::FederalReserve => is_federal_reserve_business_day(date),
        }
    }

    fn is_weekend(&self, weekday: Weekday) -> bool {
        is_western_weekend(weekday)
    }
}

impl From<UnitedStates> for Calendar {
    fn from(c: UnitedStates) -> Self {
        Self::from_repr(CalendarRepr::UnitedStates(c))
    }
}
