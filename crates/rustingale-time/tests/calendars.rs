//! Port of `test-suite/calendars.cpp` (QuantLib v1.44).
//!
//! Covers all 81 `BOOST_AUTO_TEST_CASE` tests from QuantLib's calendar test suite.

use rustingale_time::calendars::{
    Argentina, Australia, AustraliaMarket, Austria, AustriaMarket, BespokeCalendar, Botswana,
    Brazil, BrazilMarket, Canada, CanadaMarket, Chile, China, ChinaMarket, Croatia, CzechRepublic,
    CzechRepublicMarket, Denmark, Finland, France, FranceMarket, Germany, GermanyMarket, HongKong,
    HongKongMarket, Hungary, Iceland, IcelandMarket, India, Indonesia, IndonesiaMarket, Israel,
    IsraelMarket, Italy, ItalyMarket, Japan, JointCalendar, JointCalendarRule, Malaysia, Malta,
    Mexico, Montenegro, NewZealand, NewZealandMarket, NorthMacedonia, Norway, Philippines, Poland,
    PolandMarket, Romania, RomaniaMarket, Russia, RussiaMarket, SaudiArabia, Serbia, Singapore,
    Slovakia, SlovakiaMarket, Slovenia, SouthAfrica, SouthKorea, SouthKoreaMarket, Sweden,
    Switzerland, Taiwan, TaiwanMarket, Target, Thailand, Turkey, Ukraine, UkraineMarket,
    UnitedKingdom, UnitedKingdomMarket, UnitedStates, UnitedStatesMarket, Uzbekistan,
};
use rustingale_time::{
    BusinessDayConvention, Calendar, CalendarImpl, Date, Month, Period, TimeUnit, Weekday,
};
use std::collections::BTreeSet;

fn d(day: i32, month: Month, year: i32) -> Date {
    Date::new(day, month, year).unwrap()
}

fn check_holidays(calculated: &[Date], expected: &[Date]) {
    let calc: BTreeSet<Date> = calculated.iter().copied().collect();
    let exp: BTreeSet<Date> = expected.iter().copied().collect();

    let mut errors = Vec::new();
    for &dt in calculated {
        if !exp.contains(&dt) {
            errors.push(format!("{dt} calculated but not expected"));
        }
    }
    for &dt in expected {
        if !calc.contains(&dt) {
            errors.push(format!("{dt} expected but not calculated"));
        }
    }
    assert!(
        errors.is_empty(),
        "holiday mismatch:\n{}",
        errors.join("\n")
    );
}

#[test]
fn test_modified_calendars() {
    let mut c1: Calendar = Target::new().into();
    let c2: Calendar = UnitedStates::new(UnitedStatesMarket::NYSE).into();
    let d1 = d(1, Month::May, 2004); // holiday for both calendars
    let d2 = d(26, Month::April, 2004); // business day

    assert!(c1.is_holiday(d1), "wrong assumption---correct the test");
    assert!(
        c1.is_business_day(d2),
        "wrong assumption---correct the test"
    );
    assert!(c2.is_holiday(d1), "wrong assumption---correct the test");
    assert!(
        c2.is_business_day(d2),
        "wrong assumption---correct the test"
    );

    let c1_clone = c1.clone();

    // modify the TARGET calendar instance
    c1.remove_holiday(d1);
    c1.add_holiday(d2);

    assert!(
        !c1.added_holidays().contains(&d1),
        "did not expect to find date in added_holidays"
    );
    assert!(
        c1.added_holidays().contains(&d2),
        "expected to find date in added_holidays"
    );
    assert!(
        c1.removed_holidays().contains(&d1),
        "expected to find date in removed_holidays"
    );
    assert!(
        !c1.removed_holidays().contains(&d2),
        "did not expect to find date in removed_holidays"
    );

    assert!(
        !c1.is_holiday(d1),
        "{d1} still a holiday for modified TARGET instance"
    );
    assert!(
        !c1.is_business_day(d2),
        "{d2} still a business day for modified TARGET instance"
    );

    // In rustingale-time, Calendar is value-semantic: clones and fresh TARGET instances remain isolated
    let c3: Calendar = Target::new().into();
    assert!(c1_clone.is_holiday(d1));
    assert!(c1_clone.is_business_day(d2));
    assert!(c3.is_holiday(d1));
    assert!(c3.is_business_day(d2));

    // ...and other calendars are unaffected
    assert!(!c2.is_business_day(d1), "{d1} business day for New York");
    assert!(!c2.is_holiday(d2), "{d2} holiday for New York");

    // restore original holiday set---test the other way around
    c1.add_holiday(d1);
    c1.remove_holiday(d2);

    assert!(!c1.is_business_day(d1), "{d1} still a business day");
    assert!(!c1.is_holiday(d2), "{d2} still a holiday");
    assert!(c1.added_holidays().is_empty());
    assert!(c1.removed_holidays().is_empty());

    // verify reset_added_and_removed_holidays
    c1.remove_holiday(d1);
    c1.add_holiday(d2);
    c1.reset_added_and_removed_holidays();
    assert!(c1.added_holidays().is_empty());
    assert!(c1.removed_holidays().is_empty());
    assert!(c1.is_holiday(d1));
    assert!(c1.is_business_day(d2));
}

#[test]
fn test_joint_calendars() {
    let c1: Calendar = Target::new().into();
    let c2: Calendar = UnitedKingdom::default().into();
    let c3: Calendar = UnitedStates::new(UnitedStatesMarket::NYSE).into();
    let c4: Calendar = Japan::new().into();
    let c5: Calendar = Germany::default().into();

    let calendar_vect = vec![c1.clone(), c2.clone(), c3.clone(), c4.clone(), c5.clone()];

    let c12h: Calendar =
        JointCalendar::pair(c1.clone(), c2.clone(), JointCalendarRule::JoinHolidays).into();
    let c12b: Calendar =
        JointCalendar::pair(c1.clone(), c2.clone(), JointCalendarRule::JoinBusinessDays).into();
    let c123h: Calendar = JointCalendar::triple(
        c1.clone(),
        c2.clone(),
        c3.clone(),
        JointCalendarRule::JoinHolidays,
    )
    .into();
    let c123b: Calendar = JointCalendar::triple(
        c1.clone(),
        c2.clone(),
        c3.clone(),
        JointCalendarRule::JoinBusinessDays,
    )
    .into();
    let c1234h: Calendar = JointCalendar::quad(
        c1.clone(),
        c2.clone(),
        c3.clone(),
        c4.clone(),
        JointCalendarRule::JoinHolidays,
    )
    .into();
    let c1234b: Calendar = JointCalendar::quad(
        c1.clone(),
        c2.clone(),
        c3.clone(),
        c4.clone(),
        JointCalendarRule::JoinBusinessDays,
    )
    .into();
    let cvh: Calendar = JointCalendar::new(calendar_vect, JointCalendarRule::JoinHolidays).into();

    let first_date = Date::todays_date();
    let end_date = first_date + Period::new(1, TimeUnit::Years);

    let mut dt = first_date;
    while dt < end_date {
        let b1 = c1.is_business_day(dt);
        let b2 = c2.is_business_day(dt);
        let b3 = c3.is_business_day(dt);
        let b4 = c4.is_business_day(dt);
        let b5 = c5.is_business_day(dt);

        assert_eq!(
            b1 && b2,
            c12h.is_business_day(dt),
            "At date {dt}: inconsistency in {}",
            c12h.name()
        );
        assert_eq!(
            b1 || b2,
            c12b.is_business_day(dt),
            "At date {dt}: inconsistency in {}",
            c12b.name()
        );
        assert_eq!(
            b1 && b2 && b3,
            c123h.is_business_day(dt),
            "At date {dt}: inconsistency in {}",
            c123h.name()
        );
        assert_eq!(
            b1 || b2 || b3,
            c123b.is_business_day(dt),
            "At date {dt}: inconsistency in {}",
            c123b.name()
        );
        assert_eq!(
            b1 && b2 && b3 && b4,
            c1234h.is_business_day(dt),
            "At date {dt}: inconsistency in {}",
            c1234h.name()
        );
        assert_eq!(
            b1 || b2 || b3 || b4,
            c1234b.is_business_day(dt),
            "At date {dt}: inconsistency in {}",
            c1234b.name()
        );
        assert_eq!(
            b1 && b2 && b3 && b4 && b5,
            cvh.is_business_day(dt),
            "At date {dt}: inconsistency in {}",
            cvh.name()
        );

        dt += 1;
    }
}

#[test]
fn test_us_settlement() {
    let c: Calendar = UnitedStates::new(UnitedStatesMarket::Settlement).into();
    assert_eq!(c.name(), "US settlement");

    let expected_hol = vec![
        d(1, Month::January, 2004),
        d(19, Month::January, 2004),
        d(16, Month::February, 2004),
        d(31, Month::May, 2004),
        d(5, Month::July, 2004),
        d(6, Month::September, 2004),
        d(11, Month::October, 2004),
        d(11, Month::November, 2004),
        d(25, Month::November, 2004),
        d(24, Month::December, 2004),
        d(31, Month::December, 2004),
        d(17, Month::January, 2005),
        d(21, Month::February, 2005),
        d(30, Month::May, 2005),
        d(4, Month::July, 2005),
        d(5, Month::September, 2005),
        d(10, Month::October, 2005),
        d(11, Month::November, 2005),
        d(24, Month::November, 2005),
        d(26, Month::December, 2005),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2004),
            d(31, Month::December, 2005),
            false,
        ),
        &expected_hol,
    );

    // before Uniform Monday Holiday Act
    let expected_hol_1961 = vec![
        d(2, Month::January, 1961),
        d(22, Month::February, 1961),
        d(30, Month::May, 1961),
        d(4, Month::July, 1961),
        d(4, Month::September, 1961),
        d(10, Month::November, 1961),
        d(23, Month::November, 1961),
        d(25, Month::December, 1961),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 1961),
            d(31, Month::December, 1961),
            false,
        ),
        &expected_hol_1961,
    );
}

#[test]
fn test_us_government_bond_market() {
    let c: Calendar = UnitedStates::new(UnitedStatesMarket::GovernmentBond).into();
    assert_eq!(c.name(), "US government bond market");
    let expected = vec![
        d(1, Month::January, 2004),
        d(19, Month::January, 2004),
        d(16, Month::February, 2004),
        d(9, Month::April, 2004),
        d(31, Month::May, 2004),
        d(11, Month::June, 2004),
        d(5, Month::July, 2004),
        d(6, Month::September, 2004),
        d(11, Month::October, 2004),
        d(11, Month::November, 2004),
        d(25, Month::November, 2004),
        d(24, Month::December, 2004),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2004),
            d(31, Month::December, 2004),
            false,
        ),
        &expected,
    );
}

#[test]
fn test_us_new_york_stock_exchange() {
    let c: Calendar = UnitedStates::new(UnitedStatesMarket::NYSE).into();
    assert_eq!(c.name(), "New York stock exchange");

    let expected_hol = vec![
        d(1, Month::January, 2004),
        d(19, Month::January, 2004),
        d(16, Month::February, 2004),
        d(9, Month::April, 2004),
        d(31, Month::May, 2004),
        d(11, Month::June, 2004),
        d(5, Month::July, 2004),
        d(6, Month::September, 2004),
        d(25, Month::November, 2004),
        d(24, Month::December, 2004),
        d(17, Month::January, 2005),
        d(21, Month::February, 2005),
        d(25, Month::March, 2005),
        d(30, Month::May, 2005),
        d(4, Month::July, 2005),
        d(5, Month::September, 2005),
        d(24, Month::November, 2005),
        d(26, Month::December, 2005),
        d(2, Month::January, 2006),
        d(16, Month::January, 2006),
        d(20, Month::February, 2006),
        d(14, Month::April, 2006),
        d(29, Month::May, 2006),
        d(4, Month::July, 2006),
        d(4, Month::September, 2006),
        d(23, Month::November, 2006),
        d(25, Month::December, 2006),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2004),
            d(31, Month::December, 2006),
            false,
        ),
        &expected_hol,
    );

    let hist_close = [
        d(30, Month::October, 2012),
        d(29, Month::October, 2012),
        d(11, Month::June, 2004),
        d(14, Month::September, 2001),
        d(13, Month::September, 2001),
        d(12, Month::September, 2001),
        d(11, Month::September, 2001),
        d(27, Month::April, 1994),
        d(27, Month::September, 1985),
        d(14, Month::July, 1977),
        d(25, Month::January, 1973),
        d(28, Month::December, 1972),
        d(21, Month::July, 1969),
        d(31, Month::March, 1969),
        d(10, Month::February, 1969),
        d(5, Month::July, 1968),
        d(9, Month::April, 1968),
        d(24, Month::December, 1965),
        d(25, Month::November, 1963),
        d(29, Month::May, 1961),
        d(26, Month::December, 1958),
        d(24, Month::December, 1956),
        d(24, Month::December, 1954),
        d(12, Month::June, 1968),
        d(19, Month::June, 1968),
        d(26, Month::June, 1968),
        d(3, Month::July, 1968),
        d(10, Month::July, 1968),
        d(17, Month::July, 1968),
        d(20, Month::November, 1968),
        d(27, Month::November, 1968),
        d(4, Month::December, 1968),
        d(11, Month::December, 1968),
        d(18, Month::December, 1968),
        d(4, Month::November, 1980),
        d(2, Month::November, 1976),
        d(7, Month::November, 1972),
        d(5, Month::November, 1968),
        d(3, Month::November, 1964),
    ];
    for dt in hist_close {
        assert!(
            c.is_holiday(dt),
            "{dt} should be holiday (historical close)"
        );
    }
}

#[test]
fn test_sofr() {
    let c: Calendar = UnitedStates::new(UnitedStatesMarket::SOFR).into();
    assert_eq!(c.name(), "SOFR fixing calendar");

    let good_fridays = [
        d(14, Month::April, 2017),
        d(30, Month::March, 2018),
        d(19, Month::April, 2019),
        d(10, Month::April, 2020),
        d(2, Month::April, 2021),
        d(15, Month::April, 2022),
        d(7, Month::April, 2023),
        d(29, Month::March, 2024),
        d(18, Month::April, 2025),
        d(3, Month::April, 2026),
        d(26, Month::March, 2027),
        d(14, Month::April, 2028),
        d(30, Month::March, 2029),
        d(19, Month::April, 2030),
        d(11, Month::April, 2031),
    ];
    for dt in good_fridays {
        assert!(
            c.is_holiday(dt),
            "{dt} should be a Good Friday holiday for SOFR"
        );
    }
}

#[test]
fn test_us_federal_reserve_juneteenth() {
    let fed_calendar: Calendar = UnitedStates::new(UnitedStatesMarket::FederalReserve).into();
    assert_eq!(fed_calendar.name(), "Federal Reserve Bankwire System");

    let expected_hol = [
        d(20, Month::June, 2022),
        d(19, Month::June, 2023),
        d(19, Month::June, 2024),
        d(19, Month::June, 2025),
        d(19, Month::June, 2027),
        d(19, Month::June, 2028),
        d(19, Month::June, 2029),
        d(19, Month::June, 2030),
        d(19, Month::June, 2031),
        d(20, Month::June, 2033),
    ];
    for holiday in expected_hol {
        assert!(
            fed_calendar.is_holiday(holiday),
            "{holiday} should be a holiday for {}",
            fed_calendar.name()
        );
    }

    let not_moved_to_friday = d(18, Month::June, 2027);
    assert!(
        !fed_calendar.is_holiday(not_moved_to_friday),
        "{not_moved_to_friday} should not be a holiday for {}",
        fed_calendar.name()
    );
}

#[test]
fn test_us_libor_impact_calendar() {
    let settlement: Calendar = UnitedStates::new(UnitedStatesMarket::Settlement).into();
    let libor_impact: Calendar = UnitedStates::new(UnitedStatesMarket::LiborImpact).into();
    assert_eq!(libor_impact.name(), "US with Libor impact");
    let observed_independence_day = d(3, Month::July, 2020);
    assert!(settlement.is_holiday(observed_independence_day));
    assert!(libor_impact.is_business_day(observed_independence_day));
}

#[test]
fn test_us_nerc_calendar() {
    let settlement: Calendar = UnitedStates::new(UnitedStatesMarket::Settlement).into();
    let nerc: Calendar = UnitedStates::new(UnitedStatesMarket::NERC).into();
    assert_eq!(nerc.name(), "North American Energy Reliability Council");
    let juneteenth = d(19, Month::June, 2024);
    assert!(settlement.is_holiday(juneteenth));
    assert!(nerc.is_business_day(juneteenth));
}

#[test]
fn test_target() {
    let c: Calendar = Target::new().into();
    let expected = vec![
        d(1, Month::January, 1999),
        d(31, Month::December, 1999),
        d(21, Month::April, 2000),
        d(24, Month::April, 2000),
        d(1, Month::May, 2000),
        d(25, Month::December, 2000),
        d(26, Month::December, 2000),
        d(1, Month::January, 2001),
        d(13, Month::April, 2001),
        d(16, Month::April, 2001),
        d(1, Month::May, 2001),
        d(25, Month::December, 2001),
        d(26, Month::December, 2001),
        d(31, Month::December, 2001),
        d(1, Month::January, 2002),
        d(29, Month::March, 2002),
        d(1, Month::April, 2002),
        d(1, Month::May, 2002),
        d(25, Month::December, 2002),
        d(26, Month::December, 2002),
        d(1, Month::January, 2003),
        d(18, Month::April, 2003),
        d(21, Month::April, 2003),
        d(1, Month::May, 2003),
        d(25, Month::December, 2003),
        d(26, Month::December, 2003),
        d(1, Month::January, 2004),
        d(9, Month::April, 2004),
        d(12, Month::April, 2004),
        d(25, Month::March, 2005),
        d(28, Month::March, 2005),
        d(26, Month::December, 2005),
        d(14, Month::April, 2006),
        d(17, Month::April, 2006),
        d(1, Month::May, 2006),
        d(25, Month::December, 2006),
        d(26, Month::December, 2006),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 1999),
            d(31, Month::December, 2006),
            false,
        ),
        &expected,
    );
}

#[test]
fn test_germany_frankfurt() {
    let c: Calendar = Germany::new(GermanyMarket::FrankfurtStockExchange).into();
    assert_eq!(c.name(), "Frankfurt stock exchange");
    let expected = vec![
        d(1, Month::January, 2003),
        d(18, Month::April, 2003),
        d(21, Month::April, 2003),
        d(1, Month::May, 2003),
        d(24, Month::December, 2003),
        d(25, Month::December, 2003),
        d(26, Month::December, 2003),
        d(1, Month::January, 2004),
        d(9, Month::April, 2004),
        d(12, Month::April, 2004),
        d(24, Month::December, 2004),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2003),
            d(31, Month::December, 2004),
            false,
        ),
        &expected,
    );
}

#[test]
fn test_germany_eurex() {
    let c: Calendar = Germany::new(GermanyMarket::Eurex).into();
    assert_eq!(c.name(), "Eurex");
    let expected = vec![
        d(1, Month::January, 2003),
        d(18, Month::April, 2003),
        d(21, Month::April, 2003),
        d(1, Month::May, 2003),
        d(24, Month::December, 2003),
        d(25, Month::December, 2003),
        d(26, Month::December, 2003),
        d(31, Month::December, 2003),
        d(1, Month::January, 2004),
        d(9, Month::April, 2004),
        d(12, Month::April, 2004),
        d(24, Month::December, 2004),
        d(31, Month::December, 2004),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2003),
            d(31, Month::December, 2004),
            false,
        ),
        &expected,
    );
}

#[test]
fn test_germany_xetra() {
    let c: Calendar = Germany::new(GermanyMarket::Xetra).into();
    assert_eq!(c.name(), "Xetra");
    let expected = vec![
        d(1, Month::January, 2003),
        d(18, Month::April, 2003),
        d(21, Month::April, 2003),
        d(1, Month::May, 2003),
        d(24, Month::December, 2003),
        d(25, Month::December, 2003),
        d(26, Month::December, 2003),
        d(1, Month::January, 2004),
        d(9, Month::April, 2004),
        d(12, Month::April, 2004),
        d(24, Month::December, 2004),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2003),
            d(31, Month::December, 2004),
            false,
        ),
        &expected,
    );
}

#[test]
fn test_germany_settlement_calendar() {
    let settlement: Calendar = Germany::new(GermanyMarket::Settlement).into();
    let frankfurt: Calendar = Germany::new(GermanyMarket::FrankfurtStockExchange).into();
    assert_eq!(settlement.name(), "German settlement");
    let corpus_christi = d(30, Month::May, 2024);
    assert!(settlement.is_holiday(corpus_christi));
    assert!(frankfurt.is_business_day(corpus_christi));
}

#[test]
fn test_germany_euwax_calendar() {
    let euwax: Calendar = Germany::new(GermanyMarket::Euwax).into();
    let xetra: Calendar = Germany::new(GermanyMarket::Xetra).into();
    assert_eq!(euwax.name(), "Euwax");
    let whit_monday = d(20, Month::May, 2024);
    assert!(euwax.is_holiday(whit_monday));
    assert!(xetra.is_business_day(whit_monday));
}

#[test]
fn test_uk_settlement() {
    let c: Calendar = UnitedKingdom::new(UnitedKingdomMarket::Settlement).into();
    let expected = vec![
        d(1, Month::January, 2004),
        d(9, Month::April, 2004),
        d(12, Month::April, 2004),
        d(3, Month::May, 2004),
        d(31, Month::May, 2004),
        d(30, Month::August, 2004),
        d(27, Month::December, 2004),
        d(28, Month::December, 2004),
        d(3, Month::January, 2005),
        d(25, Month::March, 2005),
        d(28, Month::March, 2005),
        d(2, Month::May, 2005),
        d(30, Month::May, 2005),
        d(29, Month::August, 2005),
        d(26, Month::December, 2005),
        d(27, Month::December, 2005),
        d(2, Month::January, 2006),
        d(14, Month::April, 2006),
        d(17, Month::April, 2006),
        d(1, Month::May, 2006),
        d(29, Month::May, 2006),
        d(28, Month::August, 2006),
        d(25, Month::December, 2006),
        d(26, Month::December, 2006),
        d(1, Month::January, 2007),
        d(6, Month::April, 2007),
        d(9, Month::April, 2007),
        d(7, Month::May, 2007),
        d(28, Month::May, 2007),
        d(27, Month::August, 2007),
        d(25, Month::December, 2007),
        d(26, Month::December, 2007),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2004),
            d(31, Month::December, 2007),
            false,
        ),
        &expected,
    );
}

#[test]
fn test_uk_exchange() {
    let c: Calendar = UnitedKingdom::new(UnitedKingdomMarket::Exchange).into();
    let expected = vec![
        d(1, Month::January, 2004),
        d(9, Month::April, 2004),
        d(12, Month::April, 2004),
        d(3, Month::May, 2004),
        d(31, Month::May, 2004),
        d(30, Month::August, 2004),
        d(27, Month::December, 2004),
        d(28, Month::December, 2004),
        d(3, Month::January, 2005),
        d(25, Month::March, 2005),
        d(28, Month::March, 2005),
        d(2, Month::May, 2005),
        d(30, Month::May, 2005),
        d(29, Month::August, 2005),
        d(26, Month::December, 2005),
        d(27, Month::December, 2005),
        d(2, Month::January, 2006),
        d(14, Month::April, 2006),
        d(17, Month::April, 2006),
        d(1, Month::May, 2006),
        d(29, Month::May, 2006),
        d(28, Month::August, 2006),
        d(25, Month::December, 2006),
        d(26, Month::December, 2006),
        d(1, Month::January, 2007),
        d(6, Month::April, 2007),
        d(9, Month::April, 2007),
        d(7, Month::May, 2007),
        d(28, Month::May, 2007),
        d(27, Month::August, 2007),
        d(25, Month::December, 2007),
        d(26, Month::December, 2007),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2004),
            d(31, Month::December, 2007),
            false,
        ),
        &expected,
    );
}

#[test]
fn test_uk_metals() {
    let c: Calendar = UnitedKingdom::new(UnitedKingdomMarket::Metals).into();
    let expected = vec![
        d(1, Month::January, 2004),
        d(9, Month::April, 2004),
        d(12, Month::April, 2004),
        d(3, Month::May, 2004),
        d(31, Month::May, 2004),
        d(30, Month::August, 2004),
        d(27, Month::December, 2004),
        d(28, Month::December, 2004),
        d(3, Month::January, 2005),
        d(25, Month::March, 2005),
        d(28, Month::March, 2005),
        d(2, Month::May, 2005),
        d(30, Month::May, 2005),
        d(29, Month::August, 2005),
        d(26, Month::December, 2005),
        d(27, Month::December, 2005),
        d(2, Month::January, 2006),
        d(14, Month::April, 2006),
        d(17, Month::April, 2006),
        d(1, Month::May, 2006),
        d(29, Month::May, 2006),
        d(28, Month::August, 2006),
        d(25, Month::December, 2006),
        d(26, Month::December, 2006),
        d(1, Month::January, 2007),
        d(6, Month::April, 2007),
        d(9, Month::April, 2007),
        d(7, Month::May, 2007),
        d(28, Month::May, 2007),
        d(27, Month::August, 2007),
        d(25, Month::December, 2007),
        d(26, Month::December, 2007),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2004),
            d(31, Month::December, 2007),
            false,
        ),
        &expected,
    );
}

#[test]
fn test_italy() {
    let c: Calendar = Italy::new(ItalyMarket::Settlement).into();

    let expected_2002_2004 = vec![
        d(1, Month::January, 2002),
        d(1, Month::April, 2002),
        d(25, Month::April, 2002),
        d(1, Month::May, 2002),
        d(15, Month::August, 2002),
        d(1, Month::November, 2002),
        d(25, Month::December, 2002),
        d(26, Month::December, 2002),
        d(1, Month::January, 2003),
        d(6, Month::January, 2003),
        d(21, Month::April, 2003),
        d(25, Month::April, 2003),
        d(1, Month::May, 2003),
        d(2, Month::June, 2003),
        d(15, Month::August, 2003),
        d(8, Month::December, 2003),
        d(25, Month::December, 2003),
        d(26, Month::December, 2003),
        d(1, Month::January, 2004),
        d(6, Month::January, 2004),
        d(12, Month::April, 2004),
        d(2, Month::June, 2004),
        d(1, Month::November, 2004),
        d(8, Month::December, 2004),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2002),
            d(31, Month::December, 2004),
            false,
        ),
        &expected_2002_2004,
    );

    let expected_1999 = vec![
        d(1, Month::January, 1999),
        d(6, Month::January, 1999),
        d(5, Month::April, 1999),
        d(1, Month::November, 1999),
        d(8, Month::December, 1999),
        d(31, Month::December, 1999),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 1999),
            d(31, Month::December, 1999),
            false,
        ),
        &expected_1999,
    );

    let expected_2028 = vec![
        d(6, Month::January, 2028),
        d(17, Month::April, 2028),
        d(25, Month::April, 2028),
        d(1, Month::May, 2028),
        d(2, Month::June, 2028),
        d(15, Month::August, 2028),
        d(4, Month::October, 2028),
        d(1, Month::November, 2028),
        d(8, Month::December, 2028),
        d(25, Month::December, 2028),
        d(26, Month::December, 2028),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2028),
            d(31, Month::December, 2028),
            false,
        ),
        &expected_2028,
    );

    let exchange: Calendar = Italy::new(ItalyMarket::Exchange).into();
    let republic_day = d(2, Month::June, 2025);
    assert!(c.is_holiday(republic_day));
    assert!(exchange.is_business_day(republic_day));
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "QuantLib test port preserves upstream test suite"
)]
fn test_russia() {
    let expected_hol = vec![
        d(1, Month::January, 2012),
        d(2, Month::January, 2012),
        d(7, Month::January, 2012),
        d(8, Month::January, 2012),
        d(14, Month::January, 2012),
        d(15, Month::January, 2012),
        d(21, Month::January, 2012),
        d(22, Month::January, 2012),
        d(28, Month::January, 2012),
        d(29, Month::January, 2012),
        d(4, Month::February, 2012),
        d(5, Month::February, 2012),
        d(11, Month::February, 2012),
        d(12, Month::February, 2012),
        d(18, Month::February, 2012),
        d(19, Month::February, 2012),
        d(23, Month::February, 2012),
        d(25, Month::February, 2012),
        d(26, Month::February, 2012),
        d(3, Month::March, 2012),
        d(4, Month::March, 2012),
        d(8, Month::March, 2012),
        d(9, Month::March, 2012),
        d(10, Month::March, 2012),
        d(17, Month::March, 2012),
        d(18, Month::March, 2012),
        d(24, Month::March, 2012),
        d(25, Month::March, 2012),
        d(31, Month::March, 2012),
        d(1, Month::April, 2012),
        d(7, Month::April, 2012),
        d(8, Month::April, 2012),
        d(14, Month::April, 2012),
        d(15, Month::April, 2012),
        d(21, Month::April, 2012),
        d(22, Month::April, 2012),
        d(29, Month::April, 2012),
        d(30, Month::April, 2012),
        d(1, Month::May, 2012),
        d(6, Month::May, 2012),
        d(9, Month::May, 2012),
        d(13, Month::May, 2012),
        d(19, Month::May, 2012),
        d(20, Month::May, 2012),
        d(26, Month::May, 2012),
        d(27, Month::May, 2012),
        d(2, Month::June, 2012),
        d(3, Month::June, 2012),
        d(10, Month::June, 2012),
        d(11, Month::June, 2012),
        d(12, Month::June, 2012),
        d(16, Month::June, 2012),
        d(17, Month::June, 2012),
        d(23, Month::June, 2012),
        d(24, Month::June, 2012),
        d(30, Month::June, 2012),
        d(1, Month::July, 2012),
        d(7, Month::July, 2012),
        d(8, Month::July, 2012),
        d(14, Month::July, 2012),
        d(15, Month::July, 2012),
        d(21, Month::July, 2012),
        d(22, Month::July, 2012),
        d(28, Month::July, 2012),
        d(29, Month::July, 2012),
        d(4, Month::August, 2012),
        d(5, Month::August, 2012),
        d(11, Month::August, 2012),
        d(12, Month::August, 2012),
        d(18, Month::August, 2012),
        d(19, Month::August, 2012),
        d(25, Month::August, 2012),
        d(26, Month::August, 2012),
        d(1, Month::September, 2012),
        d(2, Month::September, 2012),
        d(8, Month::September, 2012),
        d(9, Month::September, 2012),
        d(15, Month::September, 2012),
        d(16, Month::September, 2012),
        d(22, Month::September, 2012),
        d(23, Month::September, 2012),
        d(29, Month::September, 2012),
        d(30, Month::September, 2012),
        d(6, Month::October, 2012),
        d(7, Month::October, 2012),
        d(13, Month::October, 2012),
        d(14, Month::October, 2012),
        d(20, Month::October, 2012),
        d(21, Month::October, 2012),
        d(27, Month::October, 2012),
        d(28, Month::October, 2012),
        d(3, Month::November, 2012),
        d(4, Month::November, 2012),
        d(5, Month::November, 2012),
        d(10, Month::November, 2012),
        d(11, Month::November, 2012),
        d(17, Month::November, 2012),
        d(18, Month::November, 2012),
        d(24, Month::November, 2012),
        d(25, Month::November, 2012),
        d(1, Month::December, 2012),
        d(2, Month::December, 2012),
        d(8, Month::December, 2012),
        d(9, Month::December, 2012),
        d(15, Month::December, 2012),
        d(16, Month::December, 2012),
        d(22, Month::December, 2012),
        d(23, Month::December, 2012),
        d(29, Month::December, 2012),
        d(30, Month::December, 2012),
        d(31, Month::December, 2012),
        d(1, Month::January, 2013),
        d(2, Month::January, 2013),
        d(3, Month::January, 2013),
        d(4, Month::January, 2013),
        d(5, Month::January, 2013),
        d(6, Month::January, 2013),
        d(7, Month::January, 2013),
        d(12, Month::January, 2013),
        d(13, Month::January, 2013),
        d(19, Month::January, 2013),
        d(20, Month::January, 2013),
        d(26, Month::January, 2013),
        d(27, Month::January, 2013),
        d(2, Month::February, 2013),
        d(3, Month::February, 2013),
        d(9, Month::February, 2013),
        d(10, Month::February, 2013),
        d(16, Month::February, 2013),
        d(17, Month::February, 2013),
        d(23, Month::February, 2013),
        d(24, Month::February, 2013),
        d(2, Month::March, 2013),
        d(3, Month::March, 2013),
        d(8, Month::March, 2013),
        d(9, Month::March, 2013),
        d(10, Month::March, 2013),
        d(16, Month::March, 2013),
        d(17, Month::March, 2013),
        d(23, Month::March, 2013),
        d(24, Month::March, 2013),
        d(30, Month::March, 2013),
        d(31, Month::March, 2013),
        d(6, Month::April, 2013),
        d(7, Month::April, 2013),
        d(13, Month::April, 2013),
        d(14, Month::April, 2013),
        d(20, Month::April, 2013),
        d(21, Month::April, 2013),
        d(27, Month::April, 2013),
        d(28, Month::April, 2013),
        d(1, Month::May, 2013),
        d(4, Month::May, 2013),
        d(5, Month::May, 2013),
        d(9, Month::May, 2013),
        d(11, Month::May, 2013),
        d(12, Month::May, 2013),
        d(18, Month::May, 2013),
        d(19, Month::May, 2013),
        d(25, Month::May, 2013),
        d(26, Month::May, 2013),
        d(1, Month::June, 2013),
        d(2, Month::June, 2013),
        d(8, Month::June, 2013),
        d(9, Month::June, 2013),
        d(12, Month::June, 2013),
        d(15, Month::June, 2013),
        d(16, Month::June, 2013),
        d(22, Month::June, 2013),
        d(23, Month::June, 2013),
        d(29, Month::June, 2013),
        d(30, Month::June, 2013),
        d(6, Month::July, 2013),
        d(7, Month::July, 2013),
        d(13, Month::July, 2013),
        d(14, Month::July, 2013),
        d(20, Month::July, 2013),
        d(21, Month::July, 2013),
        d(27, Month::July, 2013),
        d(28, Month::July, 2013),
        d(3, Month::August, 2013),
        d(4, Month::August, 2013),
        d(10, Month::August, 2013),
        d(11, Month::August, 2013),
        d(17, Month::August, 2013),
        d(18, Month::August, 2013),
        d(24, Month::August, 2013),
        d(25, Month::August, 2013),
        d(31, Month::August, 2013),
        d(1, Month::September, 2013),
        d(7, Month::September, 2013),
        d(8, Month::September, 2013),
        d(14, Month::September, 2013),
        d(15, Month::September, 2013),
        d(21, Month::September, 2013),
        d(22, Month::September, 2013),
        d(28, Month::September, 2013),
        d(29, Month::September, 2013),
        d(5, Month::October, 2013),
        d(6, Month::October, 2013),
        d(12, Month::October, 2013),
        d(13, Month::October, 2013),
        d(19, Month::October, 2013),
        d(20, Month::October, 2013),
        d(26, Month::October, 2013),
        d(27, Month::October, 2013),
        d(2, Month::November, 2013),
        d(3, Month::November, 2013),
        d(4, Month::November, 2013),
        d(9, Month::November, 2013),
        d(10, Month::November, 2013),
        d(16, Month::November, 2013),
        d(17, Month::November, 2013),
        d(23, Month::November, 2013),
        d(24, Month::November, 2013),
        d(30, Month::November, 2013),
        d(1, Month::December, 2013),
        d(7, Month::December, 2013),
        d(8, Month::December, 2013),
        d(14, Month::December, 2013),
        d(15, Month::December, 2013),
        d(21, Month::December, 2013),
        d(22, Month::December, 2013),
        d(28, Month::December, 2013),
        d(29, Month::December, 2013),
        d(31, Month::December, 2013),
        d(1, Month::January, 2014),
        d(2, Month::January, 2014),
        d(3, Month::January, 2014),
        d(4, Month::January, 2014),
        d(5, Month::January, 2014),
        d(7, Month::January, 2014),
        d(11, Month::January, 2014),
        d(12, Month::January, 2014),
        d(18, Month::January, 2014),
        d(19, Month::January, 2014),
        d(25, Month::January, 2014),
        d(26, Month::January, 2014),
        d(1, Month::February, 2014),
        d(2, Month::February, 2014),
        d(8, Month::February, 2014),
        d(9, Month::February, 2014),
        d(15, Month::February, 2014),
        d(16, Month::February, 2014),
        d(22, Month::February, 2014),
        d(23, Month::February, 2014),
        d(1, Month::March, 2014),
        d(2, Month::March, 2014),
        d(8, Month::March, 2014),
        d(9, Month::March, 2014),
        d(10, Month::March, 2014),
        d(15, Month::March, 2014),
        d(16, Month::March, 2014),
        d(22, Month::March, 2014),
        d(23, Month::March, 2014),
        d(29, Month::March, 2014),
        d(30, Month::March, 2014),
        d(5, Month::April, 2014),
        d(6, Month::April, 2014),
        d(12, Month::April, 2014),
        d(13, Month::April, 2014),
        d(19, Month::April, 2014),
        d(20, Month::April, 2014),
        d(26, Month::April, 2014),
        d(27, Month::April, 2014),
        d(1, Month::May, 2014),
        d(3, Month::May, 2014),
        d(4, Month::May, 2014),
        d(9, Month::May, 2014),
        d(10, Month::May, 2014),
        d(11, Month::May, 2014),
        d(17, Month::May, 2014),
        d(18, Month::May, 2014),
        d(24, Month::May, 2014),
        d(25, Month::May, 2014),
        d(31, Month::May, 2014),
        d(1, Month::June, 2014),
        d(7, Month::June, 2014),
        d(8, Month::June, 2014),
        d(12, Month::June, 2014),
        d(14, Month::June, 2014),
        d(15, Month::June, 2014),
        d(21, Month::June, 2014),
        d(22, Month::June, 2014),
        d(28, Month::June, 2014),
        d(29, Month::June, 2014),
        d(5, Month::July, 2014),
        d(6, Month::July, 2014),
        d(12, Month::July, 2014),
        d(13, Month::July, 2014),
        d(19, Month::July, 2014),
        d(20, Month::July, 2014),
        d(26, Month::July, 2014),
        d(27, Month::July, 2014),
        d(2, Month::August, 2014),
        d(3, Month::August, 2014),
        d(9, Month::August, 2014),
        d(10, Month::August, 2014),
        d(16, Month::August, 2014),
        d(17, Month::August, 2014),
        d(23, Month::August, 2014),
        d(24, Month::August, 2014),
        d(30, Month::August, 2014),
        d(31, Month::August, 2014),
        d(6, Month::September, 2014),
        d(7, Month::September, 2014),
        d(13, Month::September, 2014),
        d(14, Month::September, 2014),
        d(20, Month::September, 2014),
        d(21, Month::September, 2014),
        d(27, Month::September, 2014),
        d(28, Month::September, 2014),
        d(4, Month::October, 2014),
        d(5, Month::October, 2014),
        d(11, Month::October, 2014),
        d(12, Month::October, 2014),
        d(18, Month::October, 2014),
        d(19, Month::October, 2014),
        d(25, Month::October, 2014),
        d(26, Month::October, 2014),
        d(1, Month::November, 2014),
        d(2, Month::November, 2014),
        d(4, Month::November, 2014),
        d(8, Month::November, 2014),
        d(9, Month::November, 2014),
        d(15, Month::November, 2014),
        d(16, Month::November, 2014),
        d(22, Month::November, 2014),
        d(23, Month::November, 2014),
        d(29, Month::November, 2014),
        d(30, Month::November, 2014),
        d(6, Month::December, 2014),
        d(7, Month::December, 2014),
        d(13, Month::December, 2014),
        d(14, Month::December, 2014),
        d(20, Month::December, 2014),
        d(21, Month::December, 2014),
        d(27, Month::December, 2014),
        d(28, Month::December, 2014),
        d(31, Month::December, 2014),
        d(1, Month::January, 2015),
        d(2, Month::January, 2015),
        d(3, Month::January, 2015),
        d(4, Month::January, 2015),
        d(7, Month::January, 2015),
        d(10, Month::January, 2015),
        d(11, Month::January, 2015),
        d(17, Month::January, 2015),
        d(18, Month::January, 2015),
        d(24, Month::January, 2015),
        d(25, Month::January, 2015),
        d(31, Month::January, 2015),
        d(1, Month::February, 2015),
        d(7, Month::February, 2015),
        d(8, Month::February, 2015),
        d(14, Month::February, 2015),
        d(15, Month::February, 2015),
        d(21, Month::February, 2015),
        d(22, Month::February, 2015),
        d(23, Month::February, 2015),
        d(28, Month::February, 2015),
        d(1, Month::March, 2015),
        d(7, Month::March, 2015),
        d(8, Month::March, 2015),
        d(9, Month::March, 2015),
        d(14, Month::March, 2015),
        d(15, Month::March, 2015),
        d(21, Month::March, 2015),
        d(22, Month::March, 2015),
        d(28, Month::March, 2015),
        d(29, Month::March, 2015),
        d(4, Month::April, 2015),
        d(5, Month::April, 2015),
        d(11, Month::April, 2015),
        d(12, Month::April, 2015),
        d(18, Month::April, 2015),
        d(19, Month::April, 2015),
        d(25, Month::April, 2015),
        d(26, Month::April, 2015),
        d(1, Month::May, 2015),
        d(2, Month::May, 2015),
        d(3, Month::May, 2015),
        d(9, Month::May, 2015),
        d(10, Month::May, 2015),
        d(11, Month::May, 2015),
        d(16, Month::May, 2015),
        d(17, Month::May, 2015),
        d(23, Month::May, 2015),
        d(24, Month::May, 2015),
        d(30, Month::May, 2015),
        d(31, Month::May, 2015),
        d(6, Month::June, 2015),
        d(7, Month::June, 2015),
        d(12, Month::June, 2015),
        d(13, Month::June, 2015),
        d(14, Month::June, 2015),
        d(20, Month::June, 2015),
        d(21, Month::June, 2015),
        d(27, Month::June, 2015),
        d(28, Month::June, 2015),
        d(4, Month::July, 2015),
        d(5, Month::July, 2015),
        d(11, Month::July, 2015),
        d(12, Month::July, 2015),
        d(18, Month::July, 2015),
        d(19, Month::July, 2015),
        d(25, Month::July, 2015),
        d(26, Month::July, 2015),
        d(1, Month::August, 2015),
        d(2, Month::August, 2015),
        d(8, Month::August, 2015),
        d(9, Month::August, 2015),
        d(15, Month::August, 2015),
        d(16, Month::August, 2015),
        d(22, Month::August, 2015),
        d(23, Month::August, 2015),
        d(29, Month::August, 2015),
        d(30, Month::August, 2015),
        d(5, Month::September, 2015),
        d(6, Month::September, 2015),
        d(12, Month::September, 2015),
        d(13, Month::September, 2015),
        d(19, Month::September, 2015),
        d(20, Month::September, 2015),
        d(26, Month::September, 2015),
        d(27, Month::September, 2015),
        d(3, Month::October, 2015),
        d(4, Month::October, 2015),
        d(10, Month::October, 2015),
        d(11, Month::October, 2015),
        d(17, Month::October, 2015),
        d(18, Month::October, 2015),
        d(24, Month::October, 2015),
        d(25, Month::October, 2015),
        d(31, Month::October, 2015),
        d(1, Month::November, 2015),
        d(4, Month::November, 2015),
        d(7, Month::November, 2015),
        d(8, Month::November, 2015),
        d(14, Month::November, 2015),
        d(15, Month::November, 2015),
        d(21, Month::November, 2015),
        d(22, Month::November, 2015),
        d(28, Month::November, 2015),
        d(29, Month::November, 2015),
        d(5, Month::December, 2015),
        d(6, Month::December, 2015),
        d(12, Month::December, 2015),
        d(13, Month::December, 2015),
        d(19, Month::December, 2015),
        d(20, Month::December, 2015),
        d(26, Month::December, 2015),
        d(27, Month::December, 2015),
        d(31, Month::December, 2015),
        d(1, Month::January, 2016),
        d(2, Month::January, 2016),
        d(3, Month::January, 2016),
        d(7, Month::January, 2016),
        d(8, Month::January, 2016),
        d(9, Month::January, 2016),
        d(10, Month::January, 2016),
        d(16, Month::January, 2016),
        d(17, Month::January, 2016),
        d(23, Month::January, 2016),
        d(24, Month::January, 2016),
        d(30, Month::January, 2016),
        d(31, Month::January, 2016),
        d(6, Month::February, 2016),
        d(7, Month::February, 2016),
        d(13, Month::February, 2016),
        d(14, Month::February, 2016),
        d(21, Month::February, 2016),
        d(23, Month::February, 2016),
        d(27, Month::February, 2016),
        d(28, Month::February, 2016),
        d(5, Month::March, 2016),
        d(6, Month::March, 2016),
        d(8, Month::March, 2016),
        d(12, Month::March, 2016),
        d(13, Month::March, 2016),
        d(19, Month::March, 2016),
        d(20, Month::March, 2016),
        d(26, Month::March, 2016),
        d(27, Month::March, 2016),
        d(2, Month::April, 2016),
        d(3, Month::April, 2016),
        d(9, Month::April, 2016),
        d(10, Month::April, 2016),
        d(16, Month::April, 2016),
        d(17, Month::April, 2016),
        d(23, Month::April, 2016),
        d(24, Month::April, 2016),
        d(30, Month::April, 2016),
        d(1, Month::May, 2016),
        d(2, Month::May, 2016),
        d(3, Month::May, 2016),
        d(7, Month::May, 2016),
        d(8, Month::May, 2016),
        d(9, Month::May, 2016),
        d(14, Month::May, 2016),
        d(15, Month::May, 2016),
        d(21, Month::May, 2016),
        d(22, Month::May, 2016),
        d(28, Month::May, 2016),
        d(29, Month::May, 2016),
        d(4, Month::June, 2016),
        d(5, Month::June, 2016),
        d(11, Month::June, 2016),
        d(12, Month::June, 2016),
        d(13, Month::June, 2016),
        d(18, Month::June, 2016),
        d(19, Month::June, 2016),
        d(25, Month::June, 2016),
        d(26, Month::June, 2016),
        d(2, Month::July, 2016),
        d(3, Month::July, 2016),
        d(9, Month::July, 2016),
        d(10, Month::July, 2016),
        d(16, Month::July, 2016),
        d(17, Month::July, 2016),
        d(23, Month::July, 2016),
        d(24, Month::July, 2016),
        d(30, Month::July, 2016),
        d(31, Month::July, 2016),
        d(6, Month::August, 2016),
        d(7, Month::August, 2016),
        d(13, Month::August, 2016),
        d(14, Month::August, 2016),
        d(20, Month::August, 2016),
        d(21, Month::August, 2016),
        d(27, Month::August, 2016),
        d(28, Month::August, 2016),
        d(3, Month::September, 2016),
        d(4, Month::September, 2016),
        d(10, Month::September, 2016),
        d(11, Month::September, 2016),
        d(17, Month::September, 2016),
        d(18, Month::September, 2016),
        d(24, Month::September, 2016),
        d(25, Month::September, 2016),
        d(1, Month::October, 2016),
        d(2, Month::October, 2016),
        d(8, Month::October, 2016),
        d(9, Month::October, 2016),
        d(15, Month::October, 2016),
        d(16, Month::October, 2016),
        d(22, Month::October, 2016),
        d(23, Month::October, 2016),
        d(29, Month::October, 2016),
        d(30, Month::October, 2016),
        d(4, Month::November, 2016),
        d(5, Month::November, 2016),
        d(6, Month::November, 2016),
        d(12, Month::November, 2016),
        d(13, Month::November, 2016),
        d(19, Month::November, 2016),
        d(20, Month::November, 2016),
        d(26, Month::November, 2016),
        d(27, Month::November, 2016),
        d(3, Month::December, 2016),
        d(4, Month::December, 2016),
        d(10, Month::December, 2016),
        d(11, Month::December, 2016),
        d(17, Month::December, 2016),
        d(18, Month::December, 2016),
        d(24, Month::December, 2016),
        d(25, Month::December, 2016),
        d(30, Month::December, 2016),
        d(31, Month::December, 2016),
    ];

    let moex: Calendar = Russia::new(RussiaMarket::MOEX).into();
    check_holidays(
        &moex.holiday_list(
            d(1, Month::January, 2012),
            d(31, Month::December, 2016),
            true,
        ),
        &expected_hol,
    );

    let settlement: Calendar = Russia::new(RussiaMarket::Settlement).into();
    let holiday = d(6, Month::January, 2012);
    assert!(settlement.is_holiday(holiday));
    assert!(moex.is_business_day(holiday));
}

#[test]
fn test_brazil() {
    let expected_hol = vec![
        d(7, Month::February, 2005),
        d(8, Month::February, 2005),
        d(25, Month::March, 2005),
        d(21, Month::April, 2005),
        d(26, Month::May, 2005),
        d(7, Month::September, 2005),
        d(12, Month::October, 2005),
        d(2, Month::November, 2005),
        d(15, Month::November, 2005),
        d(27, Month::February, 2006),
        d(28, Month::February, 2006),
        d(14, Month::April, 2006),
        d(21, Month::April, 2006),
        d(1, Month::May, 2006),
        d(15, Month::June, 2006),
        d(7, Month::September, 2006),
        d(12, Month::October, 2006),
        d(2, Month::November, 2006),
        d(15, Month::November, 2006),
        d(25, Month::December, 2006),
    ];

    let settlement: Calendar = Brazil::new(BrazilMarket::Settlement).into();
    check_holidays(
        &settlement.holiday_list(
            d(1, Month::January, 2005),
            d(31, Month::December, 2006),
            false,
        ),
        &expected_hol,
    );

    let exchange: Calendar = Brazil::new(BrazilMarket::Exchange).into();
    let christmas_eve = d(24, Month::December, 2024);
    assert!(settlement.is_business_day(christmas_eve));
    assert!(exchange.is_holiday(christmas_eve));
}

#[test]
fn test_denmark() {
    let c: Calendar = Denmark::new().into();
    let expected = vec![
        d(1, Month::January, 2020),
        d(9, Month::April, 2020),
        d(10, Month::April, 2020),
        d(13, Month::April, 2020),
        d(8, Month::May, 2020),
        d(21, Month::May, 2020),
        d(22, Month::May, 2020),
        d(1, Month::June, 2020),
        d(5, Month::June, 2020),
        d(24, Month::December, 2020),
        d(25, Month::December, 2020),
        d(31, Month::December, 2020),
        d(1, Month::January, 2021),
        d(1, Month::April, 2021),
        d(2, Month::April, 2021),
        d(5, Month::April, 2021),
        d(30, Month::April, 2021),
        d(13, Month::May, 2021),
        d(14, Month::May, 2021),
        d(24, Month::May, 2021),
        d(24, Month::December, 2021),
        d(31, Month::December, 2021),
        d(14, Month::April, 2022),
        d(15, Month::April, 2022),
        d(18, Month::April, 2022),
        d(13, Month::May, 2022),
        d(26, Month::May, 2022),
        d(27, Month::May, 2022),
        d(6, Month::June, 2022),
        d(26, Month::December, 2022),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2020),
            d(31, Month::December, 2022),
            false,
        ),
        &expected,
    );
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "QuantLib test port preserves upstream test suite"
)]
fn test_south_korean_settlement() {
    let c: Calendar = SouthKorea::new(SouthKoreaMarket::Settlement).into();
    let expected = vec![
        d(1, Month::January, 2004),
        d(21, Month::January, 2004),
        d(22, Month::January, 2004),
        d(23, Month::January, 2004),
        d(1, Month::March, 2004),
        d(5, Month::April, 2004),
        d(15, Month::April, 2004),
        d(5, Month::May, 2004),
        d(26, Month::May, 2004),
        d(27, Month::September, 2004),
        d(28, Month::September, 2004),
        d(29, Month::September, 2004),
        d(8, Month::February, 2005),
        d(9, Month::February, 2005),
        d(10, Month::February, 2005),
        d(1, Month::March, 2005),
        d(5, Month::April, 2005),
        d(5, Month::May, 2005),
        d(6, Month::June, 2005),
        d(15, Month::August, 2005),
        d(19, Month::September, 2005),
        d(3, Month::October, 2005),
        d(30, Month::January, 2006),
        d(1, Month::March, 2006),
        d(1, Month::May, 2006),
        d(5, Month::May, 2006),
        d(31, Month::May, 2006),
        d(6, Month::June, 2006),
        d(17, Month::July, 2006),
        d(15, Month::August, 2006),
        d(3, Month::October, 2006),
        d(5, Month::October, 2006),
        d(6, Month::October, 2006),
        d(25, Month::December, 2006),
        d(1, Month::January, 2007),
        d(19, Month::February, 2007),
        d(1, Month::March, 2007),
        d(1, Month::May, 2007),
        d(24, Month::May, 2007),
        d(6, Month::June, 2007),
        d(17, Month::July, 2007),
        d(15, Month::August, 2007),
        d(24, Month::September, 2007),
        d(25, Month::September, 2007),
        d(26, Month::September, 2007),
        d(3, Month::October, 2007),
        d(19, Month::December, 2007),
        d(25, Month::December, 2007),
        d(1, Month::January, 2008),
        d(6, Month::February, 2008),
        d(7, Month::February, 2008),
        d(8, Month::February, 2008),
        d(9, Month::April, 2008),
        d(1, Month::May, 2008),
        d(5, Month::May, 2008),
        d(12, Month::May, 2008),
        d(6, Month::June, 2008),
        d(15, Month::August, 2008),
        d(15, Month::September, 2008),
        d(3, Month::October, 2008),
        d(25, Month::December, 2008),
        d(1, Month::January, 2009),
        d(26, Month::January, 2009),
        d(27, Month::January, 2009),
        d(1, Month::May, 2009),
        d(5, Month::May, 2009),
        d(2, Month::October, 2009),
        d(25, Month::December, 2009),
        d(1, Month::January, 2010),
        d(15, Month::February, 2010),
        d(1, Month::March, 2010),
        d(5, Month::May, 2010),
        d(21, Month::May, 2010),
        d(2, Month::June, 2010),
        d(21, Month::September, 2010),
        d(22, Month::September, 2010),
        d(23, Month::September, 2010),
        d(2, Month::February, 2011),
        d(3, Month::February, 2011),
        d(4, Month::February, 2011),
        d(1, Month::March, 2011),
        d(5, Month::May, 2011),
        d(10, Month::May, 2011),
        d(6, Month::June, 2011),
        d(15, Month::August, 2011),
        d(12, Month::September, 2011),
        d(13, Month::September, 2011),
        d(3, Month::October, 2011),
        d(23, Month::January, 2012),
        d(24, Month::January, 2012),
        d(1, Month::March, 2012),
        d(11, Month::April, 2012),
        d(1, Month::May, 2012),
        d(28, Month::May, 2012),
        d(6, Month::June, 2012),
        d(15, Month::August, 2012),
        d(1, Month::October, 2012),
        d(3, Month::October, 2012),
        d(19, Month::December, 2012),
        d(25, Month::December, 2012),
        d(1, Month::January, 2013),
        d(11, Month::February, 2013),
        d(1, Month::March, 2013),
        d(1, Month::May, 2013),
        d(17, Month::May, 2013),
        d(6, Month::June, 2013),
        d(15, Month::August, 2013),
        d(18, Month::September, 2013),
        d(19, Month::September, 2013),
        d(20, Month::September, 2013),
        d(3, Month::October, 2013),
        d(9, Month::October, 2013),
        d(25, Month::December, 2013),
        d(1, Month::January, 2014),
        d(30, Month::January, 2014),
        d(31, Month::January, 2014),
        d(1, Month::May, 2014),
        d(5, Month::May, 2014),
        d(6, Month::May, 2014),
        d(4, Month::June, 2014),
        d(6, Month::June, 2014),
        d(15, Month::August, 2014),
        d(8, Month::September, 2014),
        d(9, Month::September, 2014),
        d(10, Month::September, 2014),
        d(3, Month::October, 2014),
        d(9, Month::October, 2014),
        d(25, Month::December, 2014),
        d(1, Month::January, 2015),
        d(18, Month::February, 2015),
        d(19, Month::February, 2015),
        d(20, Month::February, 2015),
        d(1, Month::May, 2015),
        d(5, Month::May, 2015),
        d(25, Month::May, 2015),
        d(14, Month::August, 2015),
        d(28, Month::September, 2015),
        d(29, Month::September, 2015),
        d(9, Month::October, 2015),
        d(25, Month::December, 2015),
        d(1, Month::January, 2016),
        d(8, Month::February, 2016),
        d(9, Month::February, 2016),
        d(10, Month::February, 2016),
        d(1, Month::March, 2016),
        d(13, Month::April, 2016),
        d(5, Month::May, 2016),
        d(6, Month::June, 2016),
        d(15, Month::August, 2016),
        d(14, Month::September, 2016),
        d(15, Month::September, 2016),
        d(16, Month::September, 2016),
        d(3, Month::October, 2016),
        d(27, Month::January, 2017),
        d(30, Month::January, 2017),
        d(1, Month::March, 2017),
        d(1, Month::May, 2017),
        d(3, Month::May, 2017),
        d(5, Month::May, 2017),
        d(9, Month::May, 2017),
        d(6, Month::June, 2017),
        d(15, Month::August, 2017),
        d(3, Month::October, 2017),
        d(4, Month::October, 2017),
        d(5, Month::October, 2017),
        d(6, Month::October, 2017),
        d(9, Month::October, 2017),
        d(25, Month::December, 2017),
        d(1, Month::January, 2018),
        d(15, Month::February, 2018),
        d(16, Month::February, 2018),
        d(1, Month::March, 2018),
        d(1, Month::May, 2018),
        d(7, Month::May, 2018),
        d(22, Month::May, 2018),
        d(6, Month::June, 2018),
        d(13, Month::June, 2018),
        d(15, Month::August, 2018),
        d(24, Month::September, 2018),
        d(25, Month::September, 2018),
        d(26, Month::September, 2018),
        d(3, Month::October, 2018),
        d(9, Month::October, 2018),
        d(25, Month::December, 2018),
        d(1, Month::January, 2019),
        d(4, Month::February, 2019),
        d(5, Month::February, 2019),
        d(6, Month::February, 2019),
        d(1, Month::March, 2019),
        d(1, Month::May, 2019),
        d(6, Month::May, 2019),
        d(6, Month::June, 2019),
        d(15, Month::August, 2019),
        d(12, Month::September, 2019),
        d(13, Month::September, 2019),
        d(3, Month::October, 2019),
        d(9, Month::October, 2019),
        d(25, Month::December, 2019),
        d(1, Month::January, 2020),
        d(24, Month::January, 2020),
        d(27, Month::January, 2020),
        d(15, Month::April, 2020),
        d(30, Month::April, 2020),
        d(1, Month::May, 2020),
        d(5, Month::May, 2020),
        d(17, Month::August, 2020),
        d(30, Month::September, 2020),
        d(1, Month::October, 2020),
        d(2, Month::October, 2020),
        d(9, Month::October, 2020),
        d(25, Month::December, 2020),
        d(1, Month::January, 2021),
        d(11, Month::February, 2021),
        d(12, Month::February, 2021),
        d(1, Month::March, 2021),
        d(5, Month::May, 2021),
        d(19, Month::May, 2021),
        d(16, Month::August, 2021),
        d(20, Month::September, 2021),
        d(21, Month::September, 2021),
        d(22, Month::September, 2021),
        d(4, Month::October, 2021),
        d(11, Month::October, 2021),
        d(31, Month::January, 2022),
        d(1, Month::February, 2022),
        d(2, Month::February, 2022),
        d(1, Month::March, 2022),
        d(9, Month::March, 2022),
        d(5, Month::May, 2022),
        d(1, Month::June, 2022),
        d(6, Month::June, 2022),
        d(15, Month::August, 2022),
        d(9, Month::September, 2022),
        d(12, Month::September, 2022),
        d(3, Month::October, 2022),
        d(10, Month::October, 2022),
        d(23, Month::January, 2023),
        d(24, Month::January, 2023),
        d(1, Month::March, 2023),
        d(1, Month::May, 2023),
        d(5, Month::May, 2023),
        d(29, Month::May, 2023),
        d(6, Month::June, 2023),
        d(15, Month::August, 2023),
        d(28, Month::September, 2023),
        d(29, Month::September, 2023),
        d(2, Month::October, 2023),
        d(3, Month::October, 2023),
        d(9, Month::October, 2023),
        d(25, Month::December, 2023),
        d(1, Month::January, 2024),
        d(9, Month::February, 2024),
        d(12, Month::February, 2024),
        d(1, Month::March, 2024),
        d(10, Month::April, 2024),
        d(1, Month::May, 2024),
        d(6, Month::May, 2024),
        d(15, Month::May, 2024),
        d(6, Month::June, 2024),
        d(15, Month::August, 2024),
        d(16, Month::September, 2024),
        d(17, Month::September, 2024),
        d(18, Month::September, 2024),
        d(1, Month::October, 2024),
        d(3, Month::October, 2024),
        d(9, Month::October, 2024),
        d(25, Month::December, 2024),
        d(1, Month::January, 2025),
        d(27, Month::January, 2025),
        d(28, Month::January, 2025),
        d(29, Month::January, 2025),
        d(30, Month::January, 2025),
        d(3, Month::March, 2025),
        d(1, Month::May, 2025),
        d(5, Month::May, 2025),
        d(6, Month::May, 2025),
        d(6, Month::June, 2025),
        d(15, Month::August, 2025),
        d(3, Month::October, 2025),
        d(6, Month::October, 2025),
        d(7, Month::October, 2025),
        d(8, Month::October, 2025),
        d(9, Month::October, 2025),
        d(25, Month::December, 2025),
        d(1, Month::January, 2026),
        d(16, Month::February, 2026),
        d(17, Month::February, 2026),
        d(18, Month::February, 2026),
        d(2, Month::March, 2026),
        d(1, Month::May, 2026),
        d(5, Month::May, 2026),
        d(25, Month::May, 2026),
        d(17, Month::August, 2026),
        d(24, Month::September, 2026),
        d(25, Month::September, 2026),
        d(5, Month::October, 2026),
        d(9, Month::October, 2026),
        d(25, Month::December, 2026),
        d(1, Month::January, 2027),
        d(8, Month::February, 2027),
        d(9, Month::February, 2027),
        d(1, Month::March, 2027),
        d(5, Month::May, 2027),
        d(13, Month::May, 2027),
        d(16, Month::August, 2027),
        d(14, Month::September, 2027),
        d(15, Month::September, 2027),
        d(16, Month::September, 2027),
        d(4, Month::October, 2027),
        d(11, Month::October, 2027),
        d(27, Month::December, 2027),
        d(26, Month::January, 2028),
        d(27, Month::January, 2028),
        d(28, Month::January, 2028),
        d(1, Month::March, 2028),
        d(1, Month::May, 2028),
        d(2, Month::May, 2028),
        d(5, Month::May, 2028),
        d(6, Month::June, 2028),
        d(15, Month::August, 2028),
        d(2, Month::October, 2028),
        d(3, Month::October, 2028),
        d(4, Month::October, 2028),
        d(5, Month::October, 2028),
        d(9, Month::October, 2028),
        d(25, Month::December, 2028),
        d(1, Month::January, 2029),
        d(12, Month::February, 2029),
        d(13, Month::February, 2029),
        d(14, Month::February, 2029),
        d(1, Month::March, 2029),
        d(1, Month::May, 2029),
        d(7, Month::May, 2029),
        d(21, Month::May, 2029),
        d(6, Month::June, 2029),
        d(15, Month::August, 2029),
        d(21, Month::September, 2029),
        d(24, Month::September, 2029),
        d(3, Month::October, 2029),
        d(9, Month::October, 2029),
        d(25, Month::December, 2029),
        d(1, Month::January, 2030),
        d(4, Month::February, 2030),
        d(5, Month::February, 2030),
        d(1, Month::March, 2030),
        d(1, Month::May, 2030),
        d(6, Month::May, 2030),
        d(9, Month::May, 2030),
        d(6, Month::June, 2030),
        d(15, Month::August, 2030),
        d(11, Month::September, 2030),
        d(12, Month::September, 2030),
        d(13, Month::September, 2030),
        d(3, Month::October, 2030),
        d(9, Month::October, 2030),
        d(25, Month::December, 2030),
        d(1, Month::January, 2031),
        d(22, Month::January, 2031),
        d(23, Month::January, 2031),
        d(24, Month::January, 2031),
        d(3, Month::March, 2031),
        d(1, Month::May, 2031),
        d(5, Month::May, 2031),
        d(28, Month::May, 2031),
        d(6, Month::June, 2031),
        d(15, Month::August, 2031),
        d(30, Month::September, 2031),
        d(1, Month::October, 2031),
        d(2, Month::October, 2031),
        d(3, Month::October, 2031),
        d(9, Month::October, 2031),
        d(25, Month::December, 2031),
        d(1, Month::January, 2032),
        d(10, Month::February, 2032),
        d(11, Month::February, 2032),
        d(12, Month::February, 2032),
        d(1, Month::March, 2032),
        d(5, Month::May, 2032),
        d(17, Month::May, 2032),
        d(16, Month::August, 2032),
        d(20, Month::September, 2032),
        d(21, Month::September, 2032),
        d(4, Month::October, 2032),
        d(11, Month::October, 2032),
        d(27, Month::December, 2032),
        d(31, Month::January, 2033),
        d(1, Month::February, 2033),
        d(2, Month::February, 2033),
        d(1, Month::March, 2033),
        d(5, Month::May, 2033),
        d(6, Month::May, 2033),
        d(6, Month::June, 2033),
        d(15, Month::August, 2033),
        d(7, Month::September, 2033),
        d(8, Month::September, 2033),
        d(9, Month::September, 2033),
        d(3, Month::October, 2033),
        d(10, Month::October, 2033),
        d(26, Month::December, 2033),
        d(20, Month::February, 2034),
        d(21, Month::February, 2034),
        d(1, Month::March, 2034),
        d(1, Month::May, 2034),
        d(5, Month::May, 2034),
        d(25, Month::May, 2034),
        d(6, Month::June, 2034),
        d(15, Month::August, 2034),
        d(26, Month::September, 2034),
        d(27, Month::September, 2034),
        d(28, Month::September, 2034),
        d(3, Month::October, 2034),
        d(9, Month::October, 2034),
        d(25, Month::December, 2034),
        d(1, Month::January, 2035),
        d(7, Month::February, 2035),
        d(8, Month::February, 2035),
        d(9, Month::February, 2035),
        d(1, Month::March, 2035),
        d(1, Month::May, 2035),
        d(7, Month::May, 2035),
        d(15, Month::May, 2035),
        d(6, Month::June, 2035),
        d(15, Month::August, 2035),
        d(17, Month::September, 2035),
        d(18, Month::September, 2035),
        d(3, Month::October, 2035),
        d(9, Month::October, 2035),
        d(25, Month::December, 2035),
        d(1, Month::January, 2036),
        d(28, Month::January, 2036),
        d(29, Month::January, 2036),
        d(30, Month::January, 2036),
        d(3, Month::March, 2036),
        d(1, Month::May, 2036),
        d(5, Month::May, 2036),
        d(6, Month::May, 2036),
        d(6, Month::June, 2036),
        d(15, Month::August, 2036),
        d(3, Month::October, 2036),
        d(6, Month::October, 2036),
        d(7, Month::October, 2036),
        d(9, Month::October, 2036),
        d(25, Month::December, 2036),
        d(1, Month::January, 2037),
        d(16, Month::February, 2037),
        d(17, Month::February, 2037),
        d(2, Month::March, 2037),
        d(1, Month::May, 2037),
        d(5, Month::May, 2037),
        d(22, Month::May, 2037),
        d(17, Month::August, 2037),
        d(23, Month::September, 2037),
        d(24, Month::September, 2037),
        d(25, Month::September, 2037),
        d(5, Month::October, 2037),
        d(9, Month::October, 2037),
        d(25, Month::December, 2037),
        d(1, Month::January, 2038),
        d(3, Month::February, 2038),
        d(4, Month::February, 2038),
        d(5, Month::February, 2038),
        d(1, Month::March, 2038),
        d(5, Month::May, 2038),
        d(11, Month::May, 2038),
        d(16, Month::August, 2038),
        d(13, Month::September, 2038),
        d(14, Month::September, 2038),
        d(15, Month::September, 2038),
        d(4, Month::October, 2038),
        d(11, Month::October, 2038),
        d(27, Month::December, 2038),
        d(24, Month::January, 2039),
        d(25, Month::January, 2039),
        d(26, Month::January, 2039),
        d(1, Month::March, 2039),
        d(2, Month::May, 2039),
        d(5, Month::May, 2039),
        d(6, Month::June, 2039),
        d(15, Month::August, 2039),
        d(3, Month::October, 2039),
        d(4, Month::October, 2039),
        d(5, Month::October, 2039),
        d(10, Month::October, 2039),
        d(26, Month::December, 2039),
        d(13, Month::February, 2040),
        d(14, Month::February, 2040),
        d(1, Month::March, 2040),
        d(1, Month::May, 2040),
        d(7, Month::May, 2040),
        d(18, Month::May, 2040),
        d(6, Month::June, 2040),
        d(15, Month::August, 2040),
        d(20, Month::September, 2040),
        d(21, Month::September, 2040),
        d(3, Month::October, 2040),
        d(9, Month::October, 2040),
        d(25, Month::December, 2040),
        d(1, Month::January, 2041),
        d(31, Month::January, 2041),
        d(1, Month::February, 2041),
        d(1, Month::March, 2041),
        d(1, Month::May, 2041),
        d(6, Month::May, 2041),
        d(7, Month::May, 2041),
        d(6, Month::June, 2041),
        d(15, Month::August, 2041),
        d(9, Month::September, 2041),
        d(10, Month::September, 2041),
        d(11, Month::September, 2041),
        d(3, Month::October, 2041),
        d(9, Month::October, 2041),
        d(25, Month::December, 2041),
        d(1, Month::January, 2042),
        d(21, Month::January, 2042),
        d(22, Month::January, 2042),
        d(23, Month::January, 2042),
        d(3, Month::March, 2042),
        d(1, Month::May, 2042),
        d(5, Month::May, 2042),
        d(26, Month::May, 2042),
        d(6, Month::June, 2042),
        d(15, Month::August, 2042),
        d(29, Month::September, 2042),
        d(30, Month::September, 2042),
        d(3, Month::October, 2042),
        d(9, Month::October, 2042),
        d(25, Month::December, 2042),
        d(1, Month::January, 2043),
        d(9, Month::February, 2043),
        d(10, Month::February, 2043),
        d(11, Month::February, 2043),
        d(2, Month::March, 2043),
        d(1, Month::May, 2043),
        d(5, Month::May, 2043),
        d(18, Month::May, 2043),
        d(17, Month::August, 2043),
        d(16, Month::September, 2043),
        d(17, Month::September, 2043),
        d(18, Month::September, 2043),
        d(5, Month::October, 2043),
        d(9, Month::October, 2043),
        d(25, Month::December, 2043),
        d(1, Month::January, 2044),
        d(29, Month::January, 2044),
        d(1, Month::February, 2044),
        d(1, Month::March, 2044),
        d(5, Month::May, 2044),
        d(6, Month::May, 2044),
        d(6, Month::June, 2044),
        d(15, Month::August, 2044),
        d(3, Month::October, 2044),
        d(4, Month::October, 2044),
        d(5, Month::October, 2044),
        d(6, Month::October, 2044),
        d(10, Month::October, 2044),
        d(26, Month::December, 2044),
        d(16, Month::February, 2045),
        d(17, Month::February, 2045),
        d(1, Month::March, 2045),
        d(1, Month::May, 2045),
        d(5, Month::May, 2045),
        d(24, Month::May, 2045),
        d(6, Month::June, 2045),
        d(15, Month::August, 2045),
        d(25, Month::September, 2045),
        d(26, Month::September, 2045),
        d(27, Month::September, 2045),
        d(3, Month::October, 2045),
        d(9, Month::October, 2045),
        d(25, Month::December, 2045),
        d(1, Month::January, 2046),
        d(5, Month::February, 2046),
        d(6, Month::February, 2046),
        d(7, Month::February, 2046),
        d(1, Month::March, 2046),
        d(1, Month::May, 2046),
        d(7, Month::May, 2046),
        d(14, Month::May, 2046),
        d(6, Month::June, 2046),
        d(15, Month::August, 2046),
        d(14, Month::September, 2046),
        d(17, Month::September, 2046),
        d(3, Month::October, 2046),
        d(9, Month::October, 2046),
        d(25, Month::December, 2046),
        d(1, Month::January, 2047),
        d(25, Month::January, 2047),
        d(28, Month::January, 2047),
        d(1, Month::March, 2047),
        d(1, Month::May, 2047),
        d(2, Month::May, 2047),
        d(6, Month::May, 2047),
        d(6, Month::June, 2047),
        d(15, Month::August, 2047),
        d(3, Month::October, 2047),
        d(4, Month::October, 2047),
        d(7, Month::October, 2047),
        d(9, Month::October, 2047),
        d(25, Month::December, 2047),
        d(1, Month::January, 2048),
        d(13, Month::February, 2048),
        d(14, Month::February, 2048),
        d(2, Month::March, 2048),
        d(1, Month::May, 2048),
        d(5, Month::May, 2048),
        d(20, Month::May, 2048),
        d(17, Month::August, 2048),
        d(21, Month::September, 2048),
        d(22, Month::September, 2048),
        d(23, Month::September, 2048),
        d(5, Month::October, 2048),
        d(9, Month::October, 2048),
        d(25, Month::December, 2048),
        d(1, Month::January, 2049),
        d(1, Month::February, 2049),
        d(2, Month::February, 2049),
        d(3, Month::February, 2049),
        d(1, Month::March, 2049),
        d(5, Month::May, 2049),
        d(10, Month::May, 2049),
        d(16, Month::August, 2049),
        d(10, Month::September, 2049),
        d(13, Month::September, 2049),
        d(4, Month::October, 2049),
        d(11, Month::October, 2049),
        d(27, Month::December, 2049),
        d(24, Month::January, 2050),
        d(25, Month::January, 2050),
        d(1, Month::March, 2050),
        d(5, Month::May, 2050),
        d(30, Month::May, 2050),
        d(6, Month::June, 2050),
        d(15, Month::August, 2050),
        d(29, Month::September, 2050),
        d(30, Month::September, 2050),
        d(3, Month::October, 2050),
        d(10, Month::October, 2050),
        d(26, Month::December, 2050),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2004),
            d(31, Month::December, 2050),
            false,
        ),
        &expected,
    );
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "QuantLib test port preserves upstream test suite"
)]
fn test_korea_stock_exchange() {
    let c: Calendar = SouthKorea::new(SouthKoreaMarket::KRX).into();
    let expected = vec![
        d(1, Month::January, 2004),
        d(21, Month::January, 2004),
        d(22, Month::January, 2004),
        d(23, Month::January, 2004),
        d(1, Month::March, 2004),
        d(5, Month::April, 2004),
        d(15, Month::April, 2004),
        d(5, Month::May, 2004),
        d(26, Month::May, 2004),
        d(27, Month::September, 2004),
        d(28, Month::September, 2004),
        d(29, Month::September, 2004),
        d(31, Month::December, 2004),
        d(8, Month::February, 2005),
        d(9, Month::February, 2005),
        d(10, Month::February, 2005),
        d(1, Month::March, 2005),
        d(5, Month::April, 2005),
        d(5, Month::May, 2005),
        d(6, Month::June, 2005),
        d(15, Month::August, 2005),
        d(19, Month::September, 2005),
        d(3, Month::October, 2005),
        d(30, Month::December, 2005),
        d(30, Month::January, 2006),
        d(1, Month::March, 2006),
        d(1, Month::May, 2006),
        d(5, Month::May, 2006),
        d(31, Month::May, 2006),
        d(6, Month::June, 2006),
        d(17, Month::July, 2006),
        d(15, Month::August, 2006),
        d(3, Month::October, 2006),
        d(5, Month::October, 2006),
        d(6, Month::October, 2006),
        d(25, Month::December, 2006),
        d(29, Month::December, 2006),
        d(1, Month::January, 2007),
        d(19, Month::February, 2007),
        d(1, Month::March, 2007),
        d(1, Month::May, 2007),
        d(24, Month::May, 2007),
        d(6, Month::June, 2007),
        d(17, Month::July, 2007),
        d(15, Month::August, 2007),
        d(24, Month::September, 2007),
        d(25, Month::September, 2007),
        d(26, Month::September, 2007),
        d(3, Month::October, 2007),
        d(19, Month::December, 2007),
        d(25, Month::December, 2007),
        d(31, Month::December, 2007),
        d(1, Month::January, 2008),
        d(6, Month::February, 2008),
        d(7, Month::February, 2008),
        d(8, Month::February, 2008),
        d(9, Month::April, 2008),
        d(1, Month::May, 2008),
        d(5, Month::May, 2008),
        d(12, Month::May, 2008),
        d(6, Month::June, 2008),
        d(15, Month::August, 2008),
        d(15, Month::September, 2008),
        d(3, Month::October, 2008),
        d(25, Month::December, 2008),
        d(31, Month::December, 2008),
        d(1, Month::January, 2009),
        d(26, Month::January, 2009),
        d(27, Month::January, 2009),
        d(1, Month::May, 2009),
        d(5, Month::May, 2009),
        d(2, Month::October, 2009),
        d(25, Month::December, 2009),
        d(31, Month::December, 2009),
        d(1, Month::January, 2010),
        d(15, Month::February, 2010),
        d(1, Month::March, 2010),
        d(5, Month::May, 2010),
        d(21, Month::May, 2010),
        d(2, Month::June, 2010),
        d(21, Month::September, 2010),
        d(22, Month::September, 2010),
        d(23, Month::September, 2010),
        d(31, Month::December, 2010),
        d(2, Month::February, 2011),
        d(3, Month::February, 2011),
        d(4, Month::February, 2011),
        d(1, Month::March, 2011),
        d(5, Month::May, 2011),
        d(10, Month::May, 2011),
        d(6, Month::June, 2011),
        d(15, Month::August, 2011),
        d(12, Month::September, 2011),
        d(13, Month::September, 2011),
        d(3, Month::October, 2011),
        d(30, Month::December, 2011),
        d(23, Month::January, 2012),
        d(24, Month::January, 2012),
        d(1, Month::March, 2012),
        d(11, Month::April, 2012),
        d(1, Month::May, 2012),
        d(28, Month::May, 2012),
        d(6, Month::June, 2012),
        d(15, Month::August, 2012),
        d(1, Month::October, 2012),
        d(3, Month::October, 2012),
        d(19, Month::December, 2012),
        d(25, Month::December, 2012),
        d(31, Month::December, 2012),
        d(1, Month::January, 2013),
        d(11, Month::February, 2013),
        d(1, Month::March, 2013),
        d(1, Month::May, 2013),
        d(17, Month::May, 2013),
        d(6, Month::June, 2013),
        d(15, Month::August, 2013),
        d(18, Month::September, 2013),
        d(19, Month::September, 2013),
        d(20, Month::September, 2013),
        d(3, Month::October, 2013),
        d(9, Month::October, 2013),
        d(25, Month::December, 2013),
        d(31, Month::December, 2013),
        d(1, Month::January, 2014),
        d(30, Month::January, 2014),
        d(31, Month::January, 2014),
        d(1, Month::May, 2014),
        d(5, Month::May, 2014),
        d(6, Month::May, 2014),
        d(4, Month::June, 2014),
        d(6, Month::June, 2014),
        d(15, Month::August, 2014),
        d(8, Month::September, 2014),
        d(9, Month::September, 2014),
        d(10, Month::September, 2014),
        d(3, Month::October, 2014),
        d(9, Month::October, 2014),
        d(25, Month::December, 2014),
        d(31, Month::December, 2014),
        d(1, Month::January, 2015),
        d(18, Month::February, 2015),
        d(19, Month::February, 2015),
        d(20, Month::February, 2015),
        d(1, Month::May, 2015),
        d(5, Month::May, 2015),
        d(25, Month::May, 2015),
        d(14, Month::August, 2015),
        d(28, Month::September, 2015),
        d(29, Month::September, 2015),
        d(9, Month::October, 2015),
        d(25, Month::December, 2015),
        d(31, Month::December, 2015),
        d(1, Month::January, 2016),
        d(8, Month::February, 2016),
        d(9, Month::February, 2016),
        d(10, Month::February, 2016),
        d(1, Month::March, 2016),
        d(13, Month::April, 2016),
        d(5, Month::May, 2016),
        d(6, Month::May, 2016),
        d(6, Month::June, 2016),
        d(15, Month::August, 2016),
        d(14, Month::September, 2016),
        d(15, Month::September, 2016),
        d(16, Month::September, 2016),
        d(3, Month::October, 2016),
        d(30, Month::December, 2016),
        d(27, Month::January, 2017),
        d(30, Month::January, 2017),
        d(1, Month::March, 2017),
        d(1, Month::May, 2017),
        d(3, Month::May, 2017),
        d(5, Month::May, 2017),
        d(9, Month::May, 2017),
        d(6, Month::June, 2017),
        d(15, Month::August, 2017),
        d(2, Month::October, 2017),
        d(3, Month::October, 2017),
        d(4, Month::October, 2017),
        d(5, Month::October, 2017),
        d(6, Month::October, 2017),
        d(9, Month::October, 2017),
        d(25, Month::December, 2017),
        d(29, Month::December, 2017),
        d(1, Month::January, 2018),
        d(15, Month::February, 2018),
        d(16, Month::February, 2018),
        d(1, Month::March, 2018),
        d(1, Month::May, 2018),
        d(7, Month::May, 2018),
        d(22, Month::May, 2018),
        d(6, Month::June, 2018),
        d(13, Month::June, 2018),
        d(15, Month::August, 2018),
        d(24, Month::September, 2018),
        d(25, Month::September, 2018),
        d(26, Month::September, 2018),
        d(3, Month::October, 2018),
        d(9, Month::October, 2018),
        d(25, Month::December, 2018),
        d(31, Month::December, 2018),
        d(1, Month::January, 2019),
        d(4, Month::February, 2019),
        d(5, Month::February, 2019),
        d(6, Month::February, 2019),
        d(1, Month::March, 2019),
        d(1, Month::May, 2019),
        d(6, Month::May, 2019),
        d(6, Month::June, 2019),
        d(15, Month::August, 2019),
        d(12, Month::September, 2019),
        d(13, Month::September, 2019),
        d(3, Month::October, 2019),
        d(9, Month::October, 2019),
        d(25, Month::December, 2019),
        d(31, Month::December, 2019),
        d(1, Month::January, 2020),
        d(24, Month::January, 2020),
        d(27, Month::January, 2020),
        d(15, Month::April, 2020),
        d(30, Month::April, 2020),
        d(1, Month::May, 2020),
        d(5, Month::May, 2020),
        d(17, Month::August, 2020),
        d(30, Month::September, 2020),
        d(1, Month::October, 2020),
        d(2, Month::October, 2020),
        d(9, Month::October, 2020),
        d(25, Month::December, 2020),
        d(31, Month::December, 2020),
        d(1, Month::January, 2021),
        d(11, Month::February, 2021),
        d(12, Month::February, 2021),
        d(1, Month::March, 2021),
        d(5, Month::May, 2021),
        d(19, Month::May, 2021),
        d(16, Month::August, 2021),
        d(20, Month::September, 2021),
        d(21, Month::September, 2021),
        d(22, Month::September, 2021),
        d(4, Month::October, 2021),
        d(11, Month::October, 2021),
        d(31, Month::December, 2021),
        d(31, Month::January, 2022),
        d(1, Month::February, 2022),
        d(2, Month::February, 2022),
        d(1, Month::March, 2022),
        d(9, Month::March, 2022),
        d(5, Month::May, 2022),
        d(1, Month::June, 2022),
        d(6, Month::June, 2022),
        d(15, Month::August, 2022),
        d(9, Month::September, 2022),
        d(12, Month::September, 2022),
        d(3, Month::October, 2022),
        d(10, Month::October, 2022),
        d(30, Month::December, 2022),
        d(23, Month::January, 2023),
        d(24, Month::January, 2023),
        d(1, Month::March, 2023),
        d(1, Month::May, 2023),
        d(5, Month::May, 2023),
        d(29, Month::May, 2023),
        d(6, Month::June, 2023),
        d(15, Month::August, 2023),
        d(28, Month::September, 2023),
        d(29, Month::September, 2023),
        d(2, Month::October, 2023),
        d(3, Month::October, 2023),
        d(9, Month::October, 2023),
        d(25, Month::December, 2023),
        d(29, Month::December, 2023),
        d(1, Month::January, 2024),
        d(9, Month::February, 2024),
        d(12, Month::February, 2024),
        d(1, Month::March, 2024),
        d(10, Month::April, 2024),
        d(1, Month::May, 2024),
        d(6, Month::May, 2024),
        d(15, Month::May, 2024),
        d(6, Month::June, 2024),
        d(15, Month::August, 2024),
        d(16, Month::September, 2024),
        d(17, Month::September, 2024),
        d(18, Month::September, 2024),
        d(1, Month::October, 2024),
        d(3, Month::October, 2024),
        d(9, Month::October, 2024),
        d(25, Month::December, 2024),
        d(31, Month::December, 2024),
        d(1, Month::January, 2025),
        d(27, Month::January, 2025),
        d(28, Month::January, 2025),
        d(29, Month::January, 2025),
        d(30, Month::January, 2025),
        d(3, Month::March, 2025),
        d(1, Month::May, 2025),
        d(5, Month::May, 2025),
        d(6, Month::May, 2025),
        d(6, Month::June, 2025),
        d(15, Month::August, 2025),
        d(3, Month::October, 2025),
        d(6, Month::October, 2025),
        d(7, Month::October, 2025),
        d(8, Month::October, 2025),
        d(9, Month::October, 2025),
        d(25, Month::December, 2025),
        d(31, Month::December, 2025),
        d(1, Month::January, 2026),
        d(16, Month::February, 2026),
        d(17, Month::February, 2026),
        d(18, Month::February, 2026),
        d(2, Month::March, 2026),
        d(1, Month::May, 2026),
        d(5, Month::May, 2026),
        d(25, Month::May, 2026),
        d(17, Month::August, 2026),
        d(24, Month::September, 2026),
        d(25, Month::September, 2026),
        d(5, Month::October, 2026),
        d(9, Month::October, 2026),
        d(25, Month::December, 2026),
        d(31, Month::December, 2026),
        d(1, Month::January, 2027),
        d(8, Month::February, 2027),
        d(9, Month::February, 2027),
        d(1, Month::March, 2027),
        d(5, Month::May, 2027),
        d(13, Month::May, 2027),
        d(16, Month::August, 2027),
        d(14, Month::September, 2027),
        d(15, Month::September, 2027),
        d(16, Month::September, 2027),
        d(4, Month::October, 2027),
        d(11, Month::October, 2027),
        d(27, Month::December, 2027),
        d(31, Month::December, 2027),
        d(26, Month::January, 2028),
        d(27, Month::January, 2028),
        d(28, Month::January, 2028),
        d(1, Month::March, 2028),
        d(1, Month::May, 2028),
        d(2, Month::May, 2028),
        d(5, Month::May, 2028),
        d(6, Month::June, 2028),
        d(15, Month::August, 2028),
        d(2, Month::October, 2028),
        d(3, Month::October, 2028),
        d(4, Month::October, 2028),
        d(5, Month::October, 2028),
        d(9, Month::October, 2028),
        d(25, Month::December, 2028),
        d(29, Month::December, 2028),
        d(1, Month::January, 2029),
        d(12, Month::February, 2029),
        d(13, Month::February, 2029),
        d(14, Month::February, 2029),
        d(1, Month::March, 2029),
        d(1, Month::May, 2029),
        d(7, Month::May, 2029),
        d(21, Month::May, 2029),
        d(6, Month::June, 2029),
        d(15, Month::August, 2029),
        d(21, Month::September, 2029),
        d(24, Month::September, 2029),
        d(3, Month::October, 2029),
        d(9, Month::October, 2029),
        d(25, Month::December, 2029),
        d(31, Month::December, 2029),
        d(1, Month::January, 2030),
        d(4, Month::February, 2030),
        d(5, Month::February, 2030),
        d(1, Month::March, 2030),
        d(1, Month::May, 2030),
        d(6, Month::May, 2030),
        d(9, Month::May, 2030),
        d(6, Month::June, 2030),
        d(15, Month::August, 2030),
        d(11, Month::September, 2030),
        d(12, Month::September, 2030),
        d(13, Month::September, 2030),
        d(3, Month::October, 2030),
        d(9, Month::October, 2030),
        d(25, Month::December, 2030),
        d(31, Month::December, 2030),
        d(1, Month::January, 2031),
        d(22, Month::January, 2031),
        d(23, Month::January, 2031),
        d(24, Month::January, 2031),
        d(3, Month::March, 2031),
        d(1, Month::May, 2031),
        d(5, Month::May, 2031),
        d(28, Month::May, 2031),
        d(6, Month::June, 2031),
        d(15, Month::August, 2031),
        d(30, Month::September, 2031),
        d(1, Month::October, 2031),
        d(2, Month::October, 2031),
        d(3, Month::October, 2031),
        d(9, Month::October, 2031),
        d(25, Month::December, 2031),
        d(31, Month::December, 2031),
        d(1, Month::January, 2032),
        d(10, Month::February, 2032),
        d(11, Month::February, 2032),
        d(12, Month::February, 2032),
        d(1, Month::March, 2032),
        d(5, Month::May, 2032),
        d(17, Month::May, 2032),
        d(16, Month::August, 2032),
        d(20, Month::September, 2032),
        d(21, Month::September, 2032),
        d(4, Month::October, 2032),
        d(11, Month::October, 2032),
        d(27, Month::December, 2032),
        d(31, Month::December, 2032),
        d(31, Month::January, 2033),
        d(1, Month::February, 2033),
        d(2, Month::February, 2033),
        d(1, Month::March, 2033),
        d(5, Month::May, 2033),
        d(6, Month::May, 2033),
        d(6, Month::June, 2033),
        d(15, Month::August, 2033),
        d(7, Month::September, 2033),
        d(8, Month::September, 2033),
        d(9, Month::September, 2033),
        d(3, Month::October, 2033),
        d(10, Month::October, 2033),
        d(26, Month::December, 2033),
        d(30, Month::December, 2033),
        d(20, Month::February, 2034),
        d(21, Month::February, 2034),
        d(1, Month::March, 2034),
        d(1, Month::May, 2034),
        d(5, Month::May, 2034),
        d(25, Month::May, 2034),
        d(6, Month::June, 2034),
        d(15, Month::August, 2034),
        d(26, Month::September, 2034),
        d(27, Month::September, 2034),
        d(28, Month::September, 2034),
        d(3, Month::October, 2034),
        d(9, Month::October, 2034),
        d(25, Month::December, 2034),
        d(29, Month::December, 2034),
        d(1, Month::January, 2035),
        d(7, Month::February, 2035),
        d(8, Month::February, 2035),
        d(9, Month::February, 2035),
        d(1, Month::March, 2035),
        d(1, Month::May, 2035),
        d(7, Month::May, 2035),
        d(15, Month::May, 2035),
        d(6, Month::June, 2035),
        d(15, Month::August, 2035),
        d(17, Month::September, 2035),
        d(18, Month::September, 2035),
        d(3, Month::October, 2035),
        d(9, Month::October, 2035),
        d(25, Month::December, 2035),
        d(31, Month::December, 2035),
        d(1, Month::January, 2036),
        d(28, Month::January, 2036),
        d(29, Month::January, 2036),
        d(30, Month::January, 2036),
        d(3, Month::March, 2036),
        d(1, Month::May, 2036),
        d(5, Month::May, 2036),
        d(6, Month::May, 2036),
        d(6, Month::June, 2036),
        d(15, Month::August, 2036),
        d(3, Month::October, 2036),
        d(6, Month::October, 2036),
        d(7, Month::October, 2036),
        d(9, Month::October, 2036),
        d(25, Month::December, 2036),
        d(31, Month::December, 2036),
        d(1, Month::January, 2037),
        d(16, Month::February, 2037),
        d(17, Month::February, 2037),
        d(2, Month::March, 2037),
        d(1, Month::May, 2037),
        d(5, Month::May, 2037),
        d(22, Month::May, 2037),
        d(17, Month::August, 2037),
        d(23, Month::September, 2037),
        d(24, Month::September, 2037),
        d(25, Month::September, 2037),
        d(5, Month::October, 2037),
        d(9, Month::October, 2037),
        d(25, Month::December, 2037),
        d(31, Month::December, 2037),
        d(1, Month::January, 2038),
        d(3, Month::February, 2038),
        d(4, Month::February, 2038),
        d(5, Month::February, 2038),
        d(1, Month::March, 2038),
        d(5, Month::May, 2038),
        d(11, Month::May, 2038),
        d(16, Month::August, 2038),
        d(13, Month::September, 2038),
        d(14, Month::September, 2038),
        d(15, Month::September, 2038),
        d(4, Month::October, 2038),
        d(11, Month::October, 2038),
        d(27, Month::December, 2038),
        d(31, Month::December, 2038),
        d(24, Month::January, 2039),
        d(25, Month::January, 2039),
        d(26, Month::January, 2039),
        d(1, Month::March, 2039),
        d(2, Month::May, 2039),
        d(5, Month::May, 2039),
        d(6, Month::June, 2039),
        d(15, Month::August, 2039),
        d(3, Month::October, 2039),
        d(4, Month::October, 2039),
        d(5, Month::October, 2039),
        d(10, Month::October, 2039),
        d(26, Month::December, 2039),
        d(30, Month::December, 2039),
        d(13, Month::February, 2040),
        d(14, Month::February, 2040),
        d(1, Month::March, 2040),
        d(1, Month::May, 2040),
        d(7, Month::May, 2040),
        d(18, Month::May, 2040),
        d(6, Month::June, 2040),
        d(15, Month::August, 2040),
        d(20, Month::September, 2040),
        d(21, Month::September, 2040),
        d(3, Month::October, 2040),
        d(9, Month::October, 2040),
        d(25, Month::December, 2040),
        d(31, Month::December, 2040),
        d(1, Month::January, 2041),
        d(31, Month::January, 2041),
        d(1, Month::February, 2041),
        d(1, Month::March, 2041),
        d(1, Month::May, 2041),
        d(6, Month::May, 2041),
        d(7, Month::May, 2041),
        d(6, Month::June, 2041),
        d(15, Month::August, 2041),
        d(9, Month::September, 2041),
        d(10, Month::September, 2041),
        d(11, Month::September, 2041),
        d(3, Month::October, 2041),
        d(9, Month::October, 2041),
        d(25, Month::December, 2041),
        d(31, Month::December, 2041),
        d(1, Month::January, 2042),
        d(21, Month::January, 2042),
        d(22, Month::January, 2042),
        d(23, Month::January, 2042),
        d(3, Month::March, 2042),
        d(1, Month::May, 2042),
        d(5, Month::May, 2042),
        d(26, Month::May, 2042),
        d(6, Month::June, 2042),
        d(15, Month::August, 2042),
        d(29, Month::September, 2042),
        d(30, Month::September, 2042),
        d(3, Month::October, 2042),
        d(9, Month::October, 2042),
        d(25, Month::December, 2042),
        d(31, Month::December, 2042),
        d(1, Month::January, 2043),
        d(9, Month::February, 2043),
        d(10, Month::February, 2043),
        d(11, Month::February, 2043),
        d(2, Month::March, 2043),
        d(1, Month::May, 2043),
        d(5, Month::May, 2043),
        d(18, Month::May, 2043),
        d(17, Month::August, 2043),
        d(16, Month::September, 2043),
        d(17, Month::September, 2043),
        d(18, Month::September, 2043),
        d(5, Month::October, 2043),
        d(9, Month::October, 2043),
        d(25, Month::December, 2043),
        d(31, Month::December, 2043),
        d(1, Month::January, 2044),
        d(29, Month::January, 2044),
        d(1, Month::February, 2044),
        d(1, Month::March, 2044),
        d(5, Month::May, 2044),
        d(6, Month::May, 2044),
        d(6, Month::June, 2044),
        d(15, Month::August, 2044),
        d(3, Month::October, 2044),
        d(4, Month::October, 2044),
        d(5, Month::October, 2044),
        d(6, Month::October, 2044),
        d(10, Month::October, 2044),
        d(26, Month::December, 2044),
        d(30, Month::December, 2044),
        d(16, Month::February, 2045),
        d(17, Month::February, 2045),
        d(1, Month::March, 2045),
        d(1, Month::May, 2045),
        d(5, Month::May, 2045),
        d(24, Month::May, 2045),
        d(6, Month::June, 2045),
        d(15, Month::August, 2045),
        d(25, Month::September, 2045),
        d(26, Month::September, 2045),
        d(27, Month::September, 2045),
        d(3, Month::October, 2045),
        d(9, Month::October, 2045),
        d(25, Month::December, 2045),
        d(29, Month::December, 2045),
        d(1, Month::January, 2046),
        d(5, Month::February, 2046),
        d(6, Month::February, 2046),
        d(7, Month::February, 2046),
        d(1, Month::March, 2046),
        d(1, Month::May, 2046),
        d(7, Month::May, 2046),
        d(14, Month::May, 2046),
        d(6, Month::June, 2046),
        d(15, Month::August, 2046),
        d(14, Month::September, 2046),
        d(17, Month::September, 2046),
        d(3, Month::October, 2046),
        d(9, Month::October, 2046),
        d(25, Month::December, 2046),
        d(31, Month::December, 2046),
        d(1, Month::January, 2047),
        d(25, Month::January, 2047),
        d(28, Month::January, 2047),
        d(1, Month::March, 2047),
        d(1, Month::May, 2047),
        d(2, Month::May, 2047),
        d(6, Month::May, 2047),
        d(6, Month::June, 2047),
        d(15, Month::August, 2047),
        d(3, Month::October, 2047),
        d(4, Month::October, 2047),
        d(7, Month::October, 2047),
        d(9, Month::October, 2047),
        d(25, Month::December, 2047),
        d(31, Month::December, 2047),
        d(1, Month::January, 2048),
        d(13, Month::February, 2048),
        d(14, Month::February, 2048),
        d(2, Month::March, 2048),
        d(1, Month::May, 2048),
        d(5, Month::May, 2048),
        d(20, Month::May, 2048),
        d(17, Month::August, 2048),
        d(21, Month::September, 2048),
        d(22, Month::September, 2048),
        d(23, Month::September, 2048),
        d(5, Month::October, 2048),
        d(9, Month::October, 2048),
        d(25, Month::December, 2048),
        d(31, Month::December, 2048),
        d(1, Month::January, 2049),
        d(1, Month::February, 2049),
        d(2, Month::February, 2049),
        d(3, Month::February, 2049),
        d(1, Month::March, 2049),
        d(5, Month::May, 2049),
        d(10, Month::May, 2049),
        d(16, Month::August, 2049),
        d(10, Month::September, 2049),
        d(13, Month::September, 2049),
        d(4, Month::October, 2049),
        d(11, Month::October, 2049),
        d(27, Month::December, 2049),
        d(31, Month::December, 2049),
        d(24, Month::January, 2050),
        d(25, Month::January, 2050),
        d(1, Month::March, 2050),
        d(5, Month::May, 2050),
        d(30, Month::May, 2050),
        d(6, Month::June, 2050),
        d(15, Month::August, 2050),
        d(29, Month::September, 2050),
        d(30, Month::September, 2050),
        d(3, Month::October, 2050),
        d(10, Month::October, 2050),
        d(26, Month::December, 2050),
        d(30, Month::December, 2050),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2004),
            d(31, Month::December, 2050),
            false,
        ),
        &expected,
    );
}

#[test]
fn test_hong_kong() {
    let calendar: Calendar = HongKong::new(HongKongMarket::HKEx).into();
    assert_eq!(calendar.name(), "Hong Kong stock exchange");
    assert!(calendar.is_holiday(d(6, Month::January, 2024))); // Saturday
    assert!(calendar.is_holiday(d(7, Month::January, 2024))); // Sunday
    assert!(calendar.is_holiday(d(1, Month::January, 2024)));
    assert!(calendar.is_holiday(d(29, Month::March, 2024))); // Good Friday
    assert!(calendar.is_holiday(d(1, Month::April, 2024))); // Easter Monday
    assert!(calendar.is_holiday(d(1, Month::May, 2024)));
    assert!(calendar.is_holiday(d(1, Month::July, 2024)));
    assert!(calendar.is_holiday(d(1, Month::October, 2024)));
    assert!(calendar.is_holiday(d(25, Month::December, 2024)));
    assert!(calendar.is_holiday(d(26, Month::December, 2024)));
    assert!(calendar.is_business_day(d(2, Month::January, 2024)));

    // Historical exceptions and observed fixed holidays.
    assert!(calendar.is_holiday(d(22, Month::January, 2004)));
    assert!(calendar.is_holiday(d(5, Month::April, 2004)));
    assert!(calendar.is_holiday(d(2, Month::January, 2006))); // observed New Year

    let expected = vec![
        d(1, Month::January, 2026),
        d(17, Month::February, 2026),
        d(18, Month::February, 2026),
        d(19, Month::February, 2026),
        d(3, Month::April, 2026),
        d(6, Month::April, 2026),
        d(7, Month::April, 2026),
        d(1, Month::May, 2026),
        d(25, Month::May, 2026),
        d(19, Month::June, 2026),
        d(1, Month::July, 2026),
        d(1, Month::October, 2026),
        d(19, Month::October, 2026),
        d(25, Month::December, 2026),
    ];
    check_holidays(
        &calendar.holiday_list(
            d(1, Month::January, 2026),
            d(31, Month::December, 2026),
            false,
        ),
        &expected,
    );

    let historical = [
        d(23, Month::January, 2004),
        d(26, Month::May, 2004),
        d(9, Month::February, 2005),
        d(5, Month::May, 2006),
        d(17, Month::February, 2007),
        d(12, Month::May, 2008),
        d(4, Month::April, 2009),
        d(21, Month::May, 2010),
        d(3, Month::February, 2011),
        d(10, Month::May, 2012),
        d(17, Month::May, 2013),
        d(31, Month::January, 2014),
        d(19, Month::February, 2015),
        d(8, Month::February, 2016),
        d(3, Month::May, 2017),
        d(16, Month::February, 2018),
        d(5, Month::February, 2019),
        d(30, Month::April, 2020),
        d(12, Month::February, 2021),
        d(1, Month::February, 2022),
        d(5, Month::April, 2023),
        d(15, Month::May, 2024),
        d(5, Month::May, 2025),
    ];
    for date in historical {
        assert!(
            calendar.is_holiday(date),
            "{date} should be a Hong Kong holiday"
        );
    }
}

#[test]
fn test_argentina_calendar() {
    let calendar: Calendar = Argentina::default().into();
    assert!(calendar.is_holiday(d(1, Month::January, 2024)));
    assert!(calendar.is_holiday(d(28, Month::March, 2024))); // Holy Thursday
    assert!(calendar.is_holiday(d(29, Month::March, 2024))); // Good Friday
    assert!(calendar.is_holiday(d(17, Month::June, 2024))); // Belgrano
    assert!(calendar.is_holiday(d(19, Month::August, 2024))); // San Martin
    assert!(calendar.is_holiday(d(24, Month::December, 2024)));
    assert!(calendar.is_business_day(d(2, Month::January, 2024)));
}

#[test]
fn test_indonesia_calendar() {
    let calendar: Calendar = Indonesia::new(IndonesiaMarket::IDX).into();
    assert!(calendar.is_holiday(d(1, Month::January, 2024)));
    assert!(calendar.is_holiday(d(29, Month::March, 2024))); // Good Friday
    assert!(calendar.is_holiday(d(1, Month::May, 2024))); // Labour Day
    assert!(calendar.is_holiday(d(1, Month::June, 2024))); // Pancasila Day
    assert!(calendar.is_holiday(d(17, Month::August, 2024)));
    assert!(calendar.is_holiday(d(25, Month::December, 2024)));
    assert!(calendar.is_holiday(d(21, Month::January, 2005))); // Idul Adha
    assert!(calendar.is_business_day(d(2, Month::January, 2024)));
    let historical = [
        d(9, Month::February, 2005),
        d(11, Month::March, 2005),
        d(24, Month::May, 2005),
        d(10, Month::January, 2006),
        d(30, Month::March, 2006),
        d(24, Month::October, 2006),
        d(19, Month::March, 2007),
        d(20, Month::December, 2007),
        d(7, Month::February, 2008),
        d(30, Month::September, 2008),
        d(26, Month::January, 2009),
        d(18, Month::September, 2009),
        d(3, Month::February, 2011),
        d(23, Month::January, 2012),
        d(24, Month::January, 2013),
        d(14, Month::January, 2014),
        d(19, Month::February, 2015),
        d(8, Month::February, 2016),
        d(2, Month::January, 2017),
        d(16, Month::February, 2018),
        d(5, Month::February, 2019),
        d(25, Month::March, 2020),
        d(12, Month::February, 2021),
        d(1, Month::February, 2022),
        d(23, Month::January, 2023),
        d(8, Month::February, 2024),
        d(27, Month::January, 2025),
        d(16, Month::January, 2026),
    ];
    for date in historical {
        assert!(
            calendar.is_holiday(date),
            "{date} should be an Indonesia holiday"
        );
    }
}

#[test]
fn test_taiwan_calendar() {
    let calendar: Calendar = Taiwan::new(TaiwanMarket::TSEC).into();
    assert!(calendar.is_holiday(d(1, Month::January, 2024)));
    assert!(calendar.is_holiday(d(28, Month::February, 2024)));
    assert!(calendar.is_holiday(d(1, Month::May, 2024)));
    assert!(calendar.is_holiday(d(10, Month::October, 2024)));
    assert!(calendar.is_holiday(d(9, Month::February, 2024))); // Lunar New Year
    assert!(calendar.is_holiday(d(9, Month::February, 2002)));
    assert!(calendar.is_business_day(d(2, Month::January, 2024)));
    let historical = [
        d(4, Month::June, 2003),
        d(21, Month::January, 2004),
        d(9, Month::February, 2005),
        d(5, Month::April, 2006),
        d(19, Month::February, 2007),
        d(7, Month::February, 2008),
        d(26, Month::January, 2009),
        d(13, Month::January, 2010),
        d(2, Month::February, 2011),
        d(23, Month::January, 2012),
        d(11, Month::February, 2013),
        d(31, Month::January, 2014),
        d(18, Month::February, 2015),
        d(8, Month::February, 2016),
        d(27, Month::January, 2017),
        d(16, Month::February, 2018),
        d(5, Month::February, 2019),
        d(27, Month::January, 2020),
        d(12, Month::February, 2021),
        d(1, Month::February, 2022),
        d(23, Month::January, 2023),
        d(27, Month::January, 2025),
        d(16, Month::February, 2026),
    ];
    for date in historical {
        assert!(
            calendar.is_holiday(date),
            "{date} should be a Taiwan holiday"
        );
    }
}

#[test]
fn test_thailand_calendar() {
    let calendar: Calendar = Thailand::new().into();
    assert!(calendar.is_holiday(d(1, Month::January, 2024)));
    assert!(calendar.is_holiday(d(15, Month::April, 2019))); // Songkran
    assert!(calendar.is_business_day(d(15, Month::April, 2020))); // cancelled
    assert!(calendar.is_holiday(d(4, Month::May, 2020)));
    assert!(calendar.is_holiday(d(3, Month::June, 2024)));
    assert!(calendar.is_holiday(d(29, Month::July, 2024))); // substitution
    assert!(calendar.is_holiday(d(14, Month::October, 2024))); // substitution
    assert!(calendar.is_business_day(d(2, Month::January, 2024)));
    let historical = [
        d(5, Month::May, 2001),
        d(23, Month::February, 2005),
        d(23, Month::May, 2005),
        d(22, Month::July, 2005),
        d(13, Month::February, 2006),
        d(12, Month::June, 2006),
        d(11, Month::July, 2006),
        d(5, Month::March, 2007),
        d(31, Month::May, 2007),
        d(24, Month::December, 2007),
        d(21, Month::February, 2008),
        d(19, Month::May, 2008),
        d(17, Month::July, 2008),
        d(9, Month::February, 2009),
        d(1, Month::March, 2010),
        d(18, Month::February, 2011),
        d(2, Month::January, 2012),
        d(7, Month::May, 2012),
        d(4, Month::June, 2012),
        d(6, Month::May, 2013),
        d(23, Month::October, 2013),
        d(14, Month::February, 2014),
        d(4, Month::March, 2015),
        d(22, Month::February, 2016),
        d(13, Month::February, 2017),
        d(1, Month::March, 2018),
        d(4, Month::May, 2019),
        d(3, Month::June, 2019),
        d(12, Month::February, 2021),
        d(16, Month::February, 2022),
        d(6, Month::March, 2023),
    ];
    for date in historical {
        assert!(
            calendar.is_holiday(date),
            "{date} should be a Thailand holiday"
        );
    }
}

#[test]
fn test_turkey_calendar() {
    let calendar: Calendar = Turkey::new().into();
    assert_eq!(calendar.name(), "Turkey");
    assert!(calendar.is_holiday(d(1, Month::January, 2024)));
    assert!(calendar.is_holiday(d(23, Month::April, 2024)));
    assert!(calendar.is_holiday(d(1, Month::May, 2024)));
    assert!(calendar.is_holiday(d(19, Month::May, 2024)));
    assert!(calendar.is_holiday(d(15, Month::July, 2024)));
    assert!(calendar.is_holiday(d(30, Month::August, 2024)));
    assert!(calendar.is_holiday(d(29, Month::October, 2024)));
    assert!(calendar.is_business_day(d(2, Month::January, 2024)));
    let historical = [
        d(1, Month::February, 2004),
        d(19, Month::January, 2005),
        d(10, Month::January, 2006),
        d(2, Month::January, 2007),
        d(30, Month::September, 2008),
        d(20, Month::September, 2009),
        d(9, Month::September, 2010),
        d(9, Month::November, 2011),
        d(18, Month::August, 2012),
        d(7, Month::August, 2013),
        d(27, Month::July, 2014),
        d(17, Month::July, 2015),
        d(5, Month::July, 2016),
        d(25, Month::June, 2017),
        d(15, Month::June, 2018),
        d(4, Month::June, 2019),
        d(24, Month::May, 2020),
        d(13, Month::May, 2021),
        d(2, Month::May, 2022),
        d(21, Month::April, 2023),
        d(10, Month::April, 2024),
        d(31, Month::March, 2025),
        d(20, Month::March, 2026),
    ];
    for date in historical {
        assert!(
            calendar.is_holiday(date),
            "{date} should be a Turkey holiday"
        );
    }
}

#[test]
fn test_botswana_calendar() {
    let calendar: Calendar = Botswana::new().into();
    assert!(calendar.is_holiday(d(1, Month::May, 2024)));
    assert!(calendar.is_business_day(d(2, Month::May, 2024)));
}

#[test]
fn test_czech_republic_calendar() {
    let calendar: Calendar = CzechRepublic::new(CzechRepublicMarket::PSE).into();
    assert!(calendar.is_holiday(d(28, Month::October, 2024)));
    assert!(calendar.is_business_day(d(29, Month::October, 2024)));
}

#[test]
fn test_finland_calendar() {
    let calendar: Calendar = Finland::new().into();
    assert!(calendar.is_holiday(d(6, Month::December, 2024)));
    assert!(calendar.is_business_day(d(5, Month::December, 2024)));
}

#[test]
fn test_hungary_calendar() {
    let calendar: Calendar = Hungary::new().into();
    assert!(calendar.is_holiday(d(15, Month::March, 2024)));
    assert!(calendar.is_business_day(d(14, Month::March, 2024)));
}

#[test]
fn test_iceland_calendar() {
    let calendar: Calendar = Iceland::new(IcelandMarket::ICEX).into();
    assert!(calendar.is_holiday(d(17, Month::June, 2024)));
    assert!(calendar.is_business_day(d(18, Month::June, 2024)));
}

#[test]
fn test_norway_calendar() {
    let calendar: Calendar = Norway::new().into();
    assert!(calendar.is_holiday(d(17, Month::May, 2024)));
    assert!(calendar.is_business_day(d(16, Month::May, 2024)));
}

#[test]
fn test_poland_calendars() {
    let settlement: Calendar = Poland::new(PolandMarket::Settlement).into();
    let exchange: Calendar = Poland::new(PolandMarket::WSE).into();
    let holiday = d(6, Month::January, 2025);
    assert!(settlement.is_holiday(holiday));
    assert!(exchange.is_holiday(holiday));
    assert!(settlement.is_business_day(d(7, Month::January, 2025)));
    assert!(exchange.is_business_day(d(7, Month::January, 2025)));
}

#[test]
fn test_slovakia_calendar() {
    let calendar: Calendar = Slovakia::new(SlovakiaMarket::BSSE).into();
    assert!(calendar.is_holiday(d(1, Month::September, 2025)));
    assert!(calendar.is_business_day(d(2, Month::September, 2025)));
}

#[test]
fn test_south_africa_calendar() {
    let calendar: Calendar = SouthAfrica::new().into();
    assert!(calendar.is_holiday(d(16, Month::December, 2024)));
    assert!(calendar.is_business_day(d(17, Month::December, 2024)));
}

#[test]
fn test_sweden_calendar() {
    let calendar: Calendar = Sweden::new().into();
    assert!(calendar.is_holiday(d(6, Month::June, 2024)));
    assert!(calendar.is_business_day(d(7, Month::June, 2024)));
}

#[test]
fn test_ukraine_calendar() {
    let calendar: Calendar = Ukraine::new(UkraineMarket::USE).into();
    assert!(calendar.is_holiday(d(14, Month::October, 2024)));
    assert!(calendar.is_business_day(d(15, Month::October, 2024)));
}

#[test]
fn test_singapore_calendar() {
    let calendar: Calendar = Singapore::default().into();
    assert!(calendar.is_holiday(d(1, Month::January, 2024)));
    assert!(calendar.is_holiday(d(29, Month::March, 2024))); // Good Friday
    assert!(calendar.is_holiday(d(1, Month::May, 2024)));
    assert!(calendar.is_holiday(d(9, Month::August, 2024)));
    assert!(calendar.is_holiday(d(25, Month::December, 2024)));
    assert!(calendar.is_business_day(d(2, Month::January, 2024)));
}

#[test]
fn test_austria_calendars() {
    let settlement: Calendar = Austria::new(AustriaMarket::Settlement).into();
    let exchange: Calendar = Austria::new(AustriaMarket::Exchange).into();
    assert!(settlement.is_holiday(d(1, Month::January, 2024)));
    assert!(settlement.is_holiday(d(1, Month::May, 2024)));
    assert!(settlement.is_holiday(d(26, Month::October, 2024)));
    assert!(exchange.is_holiday(d(29, Month::March, 2024))); // Good Friday
    assert!(exchange.is_holiday(d(24, Month::December, 2024)));
    assert!(exchange.is_business_day(d(2, Month::January, 2024)));
}

#[test]
fn test_france_calendars() {
    let settlement: Calendar = France::new(FranceMarket::Settlement).into();
    let exchange: Calendar = France::new(FranceMarket::Exchange).into();
    assert!(settlement.is_holiday(d(1, Month::January, 2024)));
    assert!(settlement.is_holiday(d(1, Month::May, 2024)));
    assert!(settlement.is_holiday(d(14, Month::July, 2024)));
    assert!(exchange.is_holiday(d(29, Month::March, 2024))); // Good Friday
    assert!(exchange.is_holiday(d(24, Month::December, 2024)));
    assert!(exchange.is_business_day(d(2, Month::January, 2024)));
}

#[test]
fn test_romania_calendars() {
    let public_calendar: Calendar = Romania::new(RomaniaMarket::Public).into();
    let exchange: Calendar = Romania::new(RomaniaMarket::BVB).into();
    assert!(public_calendar.is_holiday(d(1, Month::January, 2024)));
    assert!(public_calendar.is_holiday(d(24, Month::January, 2024)));
    assert!(public_calendar.is_holiday(d(1, Month::May, 2024)));
    assert!(public_calendar.is_holiday(d(1, Month::June, 2024)));
    assert!(exchange.is_holiday(d(1, Month::January, 2014)));
    assert!(exchange.is_business_day(d(3, Month::January, 2024)));
}

#[test]
fn test_australia_calendars() {
    let settlement: Calendar = Australia::new(AustraliaMarket::Settlement).into();
    let exchange: Calendar = Australia::new(AustraliaMarket::ASX).into();
    assert!(settlement.is_holiday(d(1, Month::January, 2024)));
    assert!(settlement.is_holiday(d(26, Month::January, 2024)));
    assert!(settlement.is_holiday(d(25, Month::April, 2024)));
    assert!(exchange.is_holiday(d(29, Month::March, 2024))); // Good Friday
    assert!(exchange.is_holiday(d(10, Month::June, 2024))); // King's Birthday
    assert!(exchange.is_business_day(d(2, Month::January, 2024)));
}

#[test]
fn test_canada_calendars() {
    let settlement: Calendar = Canada::new(CanadaMarket::Settlement).into();
    let exchange: Calendar = Canada::new(CanadaMarket::TSX).into();
    assert!(settlement.is_holiday(d(1, Month::January, 2024)));
    assert!(settlement.is_holiday(d(19, Month::February, 2024))); // Family Day
    assert!(settlement.is_holiday(d(1, Month::July, 2024)));
    assert!(exchange.is_holiday(d(29, Month::March, 2024))); // Good Friday
    assert!(!exchange.is_holiday(d(11, Month::November, 2024)));
    assert!(exchange.is_business_day(d(2, Month::January, 2024)));
}

#[test]
fn test_chile_calendar() {
    let calendar: Calendar = Chile::default().into();
    assert!(calendar.is_holiday(d(1, Month::January, 2024)));
    assert!(calendar.is_holiday(d(29, Month::March, 2024))); // Good Friday
    assert!(calendar.is_holiday(d(21, Month::May, 2024)));
    assert!(calendar.is_holiday(d(18, Month::September, 2024)));
    assert!(calendar.is_holiday(d(19, Month::September, 2024)));
    assert!(calendar.is_business_day(d(2, Month::January, 2024)));
}

#[test]
fn test_switzerland_calendar() {
    let calendar: Calendar = Switzerland::new().into();
    assert!(calendar.is_holiday(d(1, Month::January, 2024)));
    assert!(calendar.is_holiday(d(2, Month::January, 2024)));
    assert!(calendar.is_holiday(d(29, Month::March, 2024))); // Good Friday
    assert!(calendar.is_holiday(d(1, Month::May, 2024)));
    assert!(calendar.is_holiday(d(1, Month::August, 2024)));
    assert!(calendar.is_business_day(d(3, Month::January, 2024)));
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "QuantLib test port preserves upstream test suite"
)]
fn test_china_sse() {
    let c: Calendar = China::new(ChinaMarket::SSE).into();
    let expected = vec![
        d(1, Month::January, 2014),
        d(31, Month::January, 2014),
        d(3, Month::February, 2014),
        d(4, Month::February, 2014),
        d(5, Month::February, 2014),
        d(6, Month::February, 2014),
        d(7, Month::April, 2014),
        d(1, Month::May, 2014),
        d(2, Month::May, 2014),
        d(2, Month::June, 2014),
        d(8, Month::September, 2014),
        d(1, Month::October, 2014),
        d(2, Month::October, 2014),
        d(3, Month::October, 2014),
        d(6, Month::October, 2014),
        d(7, Month::October, 2014),
        d(1, Month::January, 2015),
        d(2, Month::January, 2015),
        d(18, Month::February, 2015),
        d(19, Month::February, 2015),
        d(20, Month::February, 2015),
        d(23, Month::February, 2015),
        d(24, Month::February, 2015),
        d(6, Month::April, 2015),
        d(1, Month::May, 2015),
        d(22, Month::June, 2015),
        d(3, Month::September, 2015),
        d(4, Month::September, 2015),
        d(1, Month::October, 2015),
        d(2, Month::October, 2015),
        d(5, Month::October, 2015),
        d(6, Month::October, 2015),
        d(7, Month::October, 2015),
        d(1, Month::January, 2016),
        d(8, Month::February, 2016),
        d(9, Month::February, 2016),
        d(10, Month::February, 2016),
        d(11, Month::February, 2016),
        d(12, Month::February, 2016),
        d(4, Month::April, 2016),
        d(2, Month::May, 2016),
        d(9, Month::June, 2016),
        d(10, Month::June, 2016),
        d(15, Month::September, 2016),
        d(16, Month::September, 2016),
        d(3, Month::October, 2016),
        d(4, Month::October, 2016),
        d(5, Month::October, 2016),
        d(6, Month::October, 2016),
        d(7, Month::October, 2016),
        d(2, Month::January, 2017),
        d(27, Month::January, 2017),
        d(30, Month::January, 2017),
        d(31, Month::January, 2017),
        d(1, Month::February, 2017),
        d(2, Month::February, 2017),
        d(3, Month::April, 2017),
        d(4, Month::April, 2017),
        d(1, Month::May, 2017),
        d(29, Month::May, 2017),
        d(30, Month::May, 2017),
        d(2, Month::October, 2017),
        d(3, Month::October, 2017),
        d(4, Month::October, 2017),
        d(5, Month::October, 2017),
        d(6, Month::October, 2017),
        d(1, Month::January, 2018),
        d(15, Month::February, 2018),
        d(16, Month::February, 2018),
        d(19, Month::February, 2018),
        d(20, Month::February, 2018),
        d(21, Month::February, 2018),
        d(5, Month::April, 2018),
        d(6, Month::April, 2018),
        d(30, Month::April, 2018),
        d(1, Month::May, 2018),
        d(18, Month::June, 2018),
        d(24, Month::September, 2018),
        d(1, Month::October, 2018),
        d(2, Month::October, 2018),
        d(3, Month::October, 2018),
        d(4, Month::October, 2018),
        d(5, Month::October, 2018),
        d(31, Month::December, 2018),
        d(1, Month::January, 2019),
        d(4, Month::February, 2019),
        d(5, Month::February, 2019),
        d(6, Month::February, 2019),
        d(7, Month::February, 2019),
        d(8, Month::February, 2019),
        d(5, Month::April, 2019),
        d(1, Month::May, 2019),
        d(2, Month::May, 2019),
        d(3, Month::May, 2019),
        d(7, Month::June, 2019),
        d(13, Month::September, 2019),
        d(1, Month::October, 2019),
        d(2, Month::October, 2019),
        d(3, Month::October, 2019),
        d(4, Month::October, 2019),
        d(7, Month::October, 2019),
        d(1, Month::January, 2020),
        d(24, Month::January, 2020),
        d(27, Month::January, 2020),
        d(28, Month::January, 2020),
        d(29, Month::January, 2020),
        d(30, Month::January, 2020),
        d(31, Month::January, 2020),
        d(6, Month::April, 2020),
        d(1, Month::May, 2020),
        d(4, Month::May, 2020),
        d(5, Month::May, 2020),
        d(25, Month::June, 2020),
        d(26, Month::June, 2020),
        d(1, Month::October, 2020),
        d(2, Month::October, 2020),
        d(5, Month::October, 2020),
        d(6, Month::October, 2020),
        d(7, Month::October, 2020),
        d(8, Month::October, 2020),
        d(1, Month::January, 2021),
        d(11, Month::February, 2021),
        d(12, Month::February, 2021),
        d(15, Month::February, 2021),
        d(16, Month::February, 2021),
        d(17, Month::February, 2021),
        d(5, Month::April, 2021),
        d(3, Month::May, 2021),
        d(4, Month::May, 2021),
        d(5, Month::May, 2021),
        d(14, Month::June, 2021),
        d(20, Month::September, 2021),
        d(21, Month::September, 2021),
        d(1, Month::October, 2021),
        d(4, Month::October, 2021),
        d(5, Month::October, 2021),
        d(6, Month::October, 2021),
        d(7, Month::October, 2021),
        d(3, Month::January, 2022),
        d(31, Month::January, 2022),
        d(1, Month::February, 2022),
        d(2, Month::February, 2022),
        d(3, Month::February, 2022),
        d(4, Month::February, 2022),
        d(4, Month::April, 2022),
        d(5, Month::April, 2022),
        d(2, Month::May, 2022),
        d(3, Month::May, 2022),
        d(4, Month::May, 2022),
        d(3, Month::June, 2022),
        d(12, Month::September, 2022),
        d(3, Month::October, 2022),
        d(4, Month::October, 2022),
        d(5, Month::October, 2022),
        d(6, Month::October, 2022),
        d(7, Month::October, 2022),
        d(2, Month::January, 2023),
        d(23, Month::January, 2023),
        d(24, Month::January, 2023),
        d(25, Month::January, 2023),
        d(26, Month::January, 2023),
        d(27, Month::January, 2023),
        d(5, Month::April, 2023),
        d(1, Month::May, 2023),
        d(2, Month::May, 2023),
        d(3, Month::May, 2023),
        d(22, Month::June, 2023),
        d(23, Month::June, 2023),
        d(29, Month::September, 2023),
        d(2, Month::October, 2023),
        d(3, Month::October, 2023),
        d(4, Month::October, 2023),
        d(5, Month::October, 2023),
        d(6, Month::October, 2023),
        d(1, Month::January, 2024),
        d(9, Month::February, 2024),
        d(12, Month::February, 2024),
        d(13, Month::February, 2024),
        d(14, Month::February, 2024),
        d(15, Month::February, 2024),
        d(16, Month::February, 2024),
        d(4, Month::April, 2024),
        d(5, Month::April, 2024),
        d(1, Month::May, 2024),
        d(2, Month::May, 2024),
        d(3, Month::May, 2024),
        d(10, Month::June, 2024),
        d(16, Month::September, 2024),
        d(17, Month::September, 2024),
        d(1, Month::October, 2024),
        d(2, Month::October, 2024),
        d(3, Month::October, 2024),
        d(4, Month::October, 2024),
        d(7, Month::October, 2024),
        d(1, Month::January, 2025),
        d(28, Month::January, 2025),
        d(29, Month::January, 2025),
        d(30, Month::January, 2025),
        d(31, Month::January, 2025),
        d(3, Month::February, 2025),
        d(4, Month::February, 2025),
        d(4, Month::April, 2025),
        d(1, Month::May, 2025),
        d(2, Month::May, 2025),
        d(5, Month::May, 2025),
        d(2, Month::June, 2025),
        d(1, Month::October, 2025),
        d(2, Month::October, 2025),
        d(3, Month::October, 2025),
        d(6, Month::October, 2025),
        d(7, Month::October, 2025),
        d(8, Month::October, 2025),
        d(1, Month::January, 2026),
        d(2, Month::January, 2026),
        d(16, Month::February, 2026),
        d(17, Month::February, 2026),
        d(18, Month::February, 2026),
        d(19, Month::February, 2026),
        d(20, Month::February, 2026),
        d(23, Month::February, 2026),
        d(6, Month::April, 2026),
        d(1, Month::May, 2026),
        d(4, Month::May, 2026),
        d(5, Month::May, 2026),
        d(19, Month::June, 2026),
        d(25, Month::September, 2026),
        d(1, Month::October, 2026),
        d(2, Month::October, 2026),
        d(5, Month::October, 2026),
        d(6, Month::October, 2026),
        d(7, Month::October, 2026),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2014),
            d(31, Month::December, 2026),
            false,
        ),
        &expected,
    );
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "QuantLib test port preserves upstream test suite"
)]
fn test_china_ib() {
    let expected_working_weekends = [
        d(26, Month::January, 2014),
        d(8, Month::February, 2014),
        d(4, Month::May, 2014),
        d(28, Month::September, 2014),
        d(11, Month::October, 2014),
        d(4, Month::January, 2015),
        d(15, Month::February, 2015),
        d(28, Month::February, 2015),
        d(6, Month::September, 2015),
        d(10, Month::October, 2015),
        d(6, Month::February, 2016),
        d(14, Month::February, 2016),
        d(12, Month::June, 2016),
        d(18, Month::September, 2016),
        d(8, Month::October, 2016),
        d(9, Month::October, 2016),
        d(22, Month::January, 2017),
        d(4, Month::February, 2017),
        d(1, Month::April, 2017),
        d(27, Month::May, 2017),
        d(30, Month::September, 2017),
        d(11, Month::February, 2018),
        d(24, Month::February, 2018),
        d(8, Month::April, 2018),
        d(28, Month::April, 2018),
        d(29, Month::September, 2018),
        d(30, Month::September, 2018),
        d(29, Month::December, 2018),
        d(2, Month::February, 2019),
        d(3, Month::February, 2019),
        d(28, Month::April, 2019),
        d(5, Month::May, 2019),
        d(29, Month::September, 2019),
        d(12, Month::October, 2019),
        d(19, Month::January, 2020),
        d(26, Month::April, 2020),
        d(9, Month::May, 2020),
        d(28, Month::June, 2020),
        d(27, Month::September, 2020),
        d(10, Month::October, 2020),
        d(7, Month::February, 2021),
        d(20, Month::February, 2021),
        d(25, Month::April, 2021),
        d(8, Month::May, 2021),
        d(18, Month::September, 2021),
        d(26, Month::September, 2021),
        d(9, Month::October, 2021),
        d(29, Month::January, 2022),
        d(30, Month::January, 2022),
        d(2, Month::April, 2022),
        d(24, Month::April, 2022),
        d(7, Month::May, 2022),
        d(8, Month::October, 2022),
        d(9, Month::October, 2022),
        d(28, Month::January, 2023),
        d(29, Month::January, 2023),
        d(23, Month::April, 2023),
        d(6, Month::May, 2023),
        d(25, Month::June, 2023),
        d(7, Month::October, 2023),
        d(8, Month::October, 2023),
        d(4, Month::February, 2024),
        d(18, Month::February, 2024),
        d(7, Month::April, 2024),
        d(28, Month::April, 2024),
        d(11, Month::May, 2024),
        d(14, Month::September, 2024),
        d(29, Month::September, 2024),
        d(12, Month::October, 2024),
        d(26, Month::January, 2025),
        d(8, Month::February, 2025),
        d(27, Month::April, 2025),
        d(28, Month::September, 2025),
        d(11, Month::October, 2025),
        d(4, Month::January, 2026),
        d(14, Month::February, 2026),
        d(28, Month::February, 2026),
        d(9, Month::May, 2026),
        d(20, Month::September, 2026),
        d(10, Month::October, 2026),
    ];

    let c: Calendar = China::new(ChinaMarket::IB).into();
    let mut start = d(1, Month::January, 2014);
    let end = d(31, Month::December, 2026);

    let mut k = 0_usize;
    while start <= end {
        if c.is_business_day(start) && c.is_weekend(start.weekday()) {
            assert!(
                k < expected_working_weekends.len(),
                "unexpected extra calculated working weekend {start}"
            );
            assert_eq!(
                expected_working_weekends[k], start,
                "expected working weekend was {} while calculated working weekend is {start}",
                expected_working_weekends[k]
            );
            k += 1;
        }
        start += 1;
    }

    assert_eq!(
        k,
        expected_working_weekends.len(),
        "there were {} expected working weekends, while there are {k} calculated working weekends",
        expected_working_weekends.len()
    );
}

#[test]
fn test_mexico_inauguration_day() {
    let expected_hol = [
        d(1, Month::October, 2024),
        d(1, Month::October, 2030),
        d(1, Month::October, 2036),
        d(1, Month::October, 2042),
        d(1, Month::October, 2048),
    ];
    let expected_working_days = [
        d(1, Month::October, 2018),
        d(1, Month::October, 2025),
        d(1, Month::October, 2026),
        d(1, Month::October, 2027),
        d(1, Month::October, 2029),
        d(1, Month::October, 2031),
        d(1, Month::October, 2032),
        d(1, Month::October, 2035),
    ];

    let mexico: Calendar = Mexico::default().into();
    for holiday in expected_hol {
        assert!(
            mexico.is_holiday(holiday),
            "Expected to have an Inauguration Day holiday in the Mexican calendar for date {holiday}"
        );
    }
    for working_day in expected_working_days {
        assert!(
            mexico.is_business_day(working_day),
            "Did not expect to have a holiday in the Mexican calendar for date {working_day}"
        );
    }
}

#[test]
fn test_new_zealand() {
    let auckland: Calendar = NewZealand::new(NewZealandMarket::Auckland).into();
    let wellington: Calendar = NewZealand::new(NewZealandMarket::Wellington).into();

    for calendar in [&auckland, &wellington] {
        // mid-week New Year's day
        assert!(calendar.is_holiday(d(1, Month::January, 2025)));
        assert!(calendar.is_holiday(d(2, Month::January, 2025)));
        assert!(calendar.is_business_day(d(3, Month::January, 2025)));
        // New Year's day on Sunday
        assert!(calendar.is_holiday(d(1, Month::January, 2023)));
        assert!(calendar.is_holiday(d(2, Month::January, 2023)));
        assert!(calendar.is_holiday(d(3, Month::January, 2023)));
        assert!(calendar.is_business_day(d(4, Month::January, 2023)));
        // New Year's day on Saturday
        assert!(calendar.is_holiday(d(1, Month::January, 2022)));
        assert!(calendar.is_holiday(d(2, Month::January, 2022)));
        assert!(calendar.is_holiday(d(3, Month::January, 2022)));
        assert!(calendar.is_holiday(d(4, Month::January, 2022)));
        assert!(calendar.is_business_day(d(5, Month::January, 2022)));
        // New Year's day on Friday
        assert!(calendar.is_holiday(d(1, Month::January, 2027)));
        assert!(calendar.is_holiday(d(2, Month::January, 2027)));
        assert!(calendar.is_holiday(d(3, Month::January, 2027)));
        assert!(calendar.is_holiday(d(4, Month::January, 2027)));
        assert!(calendar.is_business_day(d(5, Month::January, 2027)));

        // mid-week Christmas day
        assert!(calendar.is_holiday(d(25, Month::December, 2024)));
        assert!(calendar.is_holiday(d(26, Month::December, 2024)));
        assert!(calendar.is_business_day(d(27, Month::December, 2024)));
        // Christmas day on Sunday
        assert!(calendar.is_holiday(d(25, Month::December, 2022)));
        assert!(calendar.is_holiday(d(26, Month::December, 2022)));
        assert!(calendar.is_holiday(d(27, Month::December, 2022)));
        assert!(calendar.is_business_day(d(28, Month::December, 2022)));
        // Christmas day on Saturday
        assert!(calendar.is_holiday(d(25, Month::December, 2021)));
        assert!(calendar.is_holiday(d(26, Month::December, 2021)));
        assert!(calendar.is_holiday(d(27, Month::December, 2021)));
        assert!(calendar.is_holiday(d(28, Month::December, 2021)));
        assert!(calendar.is_business_day(d(29, Month::December, 2021)));
        // Christmas day on Friday
        assert!(calendar.is_holiday(d(25, Month::December, 2026)));
        assert!(calendar.is_holiday(d(26, Month::December, 2026)));
        assert!(calendar.is_holiday(d(27, Month::December, 2026)));
        assert!(calendar.is_holiday(d(28, Month::December, 2026)));
        assert!(calendar.is_business_day(d(29, Month::December, 2026)));

        // Waitangi Day is moved to Monday but only since 2013
        assert!(calendar.is_holiday(d(8, Month::February, 2021)));
        assert!(calendar.is_holiday(d(7, Month::February, 2022)));
        assert!(calendar.is_business_day(d(8, Month::February, 2010)));
        assert!(calendar.is_business_day(d(7, Month::February, 2011)));

        // The same goes for ANZAC Day
        assert!(calendar.is_holiday(d(27, Month::April, 2020)));
        assert!(calendar.is_holiday(d(26, Month::April, 2021)));
        assert!(calendar.is_business_day(d(27, Month::April, 2009)));
        assert!(calendar.is_business_day(d(26, Month::April, 2010)));
    }

    // different Anniversary Day for the two calendars
    assert!(auckland.is_business_day(d(22, Month::January, 2024)));
    assert!(wellington.is_holiday(d(22, Month::January, 2024)));
    assert!(auckland.is_holiday(d(29, Month::January, 2024)));
    assert!(wellington.is_business_day(d(29, Month::January, 2024)));
    assert!(auckland.is_business_day(d(19, Month::January, 2026)));
    assert!(wellington.is_holiday(d(19, Month::January, 2026)));
    assert!(auckland.is_holiday(d(26, Month::January, 2026)));
    assert!(wellington.is_business_day(d(26, Month::January, 2026)));
    assert!(auckland.is_business_day(d(25, Month::January, 2027)));
    assert!(wellington.is_holiday(d(25, Month::January, 2027)));
    assert!(auckland.is_holiday(d(1, Month::February, 2027)));
    assert!(wellington.is_business_day(d(1, Month::February, 2027)));
}

#[test]
fn test_tase_calendar() {
    let c: Calendar = Israel::new(IsraelMarket::TASE).into();

    let is_weekend = |dt: Date| {
        if dt >= d(5, Month::January, 2026) {
            matches!(dt.weekday(), Weekday::Saturday | Weekday::Sunday)
        } else {
            matches!(dt.weekday(), Weekday::Friday | Weekday::Saturday)
        }
    };

    let expected_2013 = vec![
        d(24, Month::February, 2013),
        d(25, Month::March, 2013),
        d(26, Month::March, 2013),
        d(31, Month::March, 2013),
        d(1, Month::April, 2013),
        d(15, Month::April, 2013),
        d(16, Month::April, 2013),
        d(14, Month::May, 2013),
        d(15, Month::May, 2013),
        d(16, Month::July, 2013),
        d(4, Month::September, 2013),
        d(5, Month::September, 2013),
        d(18, Month::September, 2013),
        d(19, Month::September, 2013),
        d(25, Month::September, 2013),
        d(26, Month::September, 2013),
    ];
    let mut holidays = c.holiday_list(
        d(1, Month::January, 2013),
        d(31, Month::December, 2013),
        true,
    );
    holidays.retain(|&dt| !is_weekend(dt));
    check_holidays(&holidays, &expected_2013);

    let expected_2025 = vec![
        d(13, Month::April, 2025),
        d(30, Month::April, 2025),
        d(1, Month::May, 2025),
        d(2, Month::June, 2025),
        d(3, Month::August, 2025),
        d(23, Month::September, 2025),
        d(24, Month::September, 2025),
        d(1, Month::October, 2025),
        d(2, Month::October, 2025),
        d(6, Month::October, 2025),
        d(7, Month::October, 2025),
        d(13, Month::October, 2025),
        d(14, Month::October, 2025),
    ];
    let mut holidays = c.holiday_list(
        d(1, Month::January, 2025),
        d(31, Month::December, 2025),
        true,
    );
    holidays.retain(|&dt| !is_weekend(dt));
    check_holidays(&holidays, &expected_2025);
}

#[test]
fn test_shir_calendar() {
    let c: Calendar = Israel::new(IsraelMarket::SHIR).into();
    let expected = vec![
        d(5, Month::May, 2022),
        d(3, Month::June, 2022),
        d(26, Month::September, 2022),
        d(27, Month::September, 2022),
        d(4, Month::October, 2022),
        d(5, Month::October, 2022),
        d(10, Month::October, 2022),
        d(17, Month::October, 2022),
        d(1, Month::November, 2022),
        d(26, Month::December, 2022),
        d(2, Month::January, 2023),
        d(7, Month::March, 2023),
        d(8, Month::March, 2023),
        d(5, Month::April, 2023),
        d(6, Month::April, 2023),
        d(7, Month::April, 2023),
        d(10, Month::April, 2023),
        d(12, Month::April, 2023),
        d(26, Month::April, 2023),
        d(26, Month::May, 2023),
        d(29, Month::May, 2023),
        d(27, Month::July, 2023),
        d(15, Month::September, 2023),
        d(25, Month::September, 2023),
        d(25, Month::December, 2023),
        d(26, Month::December, 2023),
        d(1, Month::January, 2024),
        d(27, Month::February, 2024),
        d(25, Month::March, 2024),
        d(29, Month::March, 2024),
        d(22, Month::April, 2024),
        d(23, Month::April, 2024),
        d(29, Month::April, 2024),
        d(14, Month::May, 2024),
        d(27, Month::May, 2024),
        d(12, Month::June, 2024),
        d(13, Month::August, 2024),
        d(2, Month::October, 2024),
        d(3, Month::October, 2024),
        d(4, Month::October, 2024),
        d(11, Month::October, 2024),
        d(17, Month::October, 2024),
        d(24, Month::October, 2024),
        d(25, Month::December, 2024),
        d(26, Month::December, 2024),
        d(1, Month::January, 2025),
        d(14, Month::March, 2025),
        d(18, Month::April, 2025),
        d(1, Month::May, 2025),
        d(26, Month::May, 2025),
        d(2, Month::June, 2025),
        d(22, Month::September, 2025),
        d(23, Month::September, 2025),
        d(24, Month::September, 2025),
        d(1, Month::October, 2025),
        d(2, Month::October, 2025),
        d(7, Month::October, 2025),
        d(14, Month::October, 2025),
        d(25, Month::December, 2025),
        d(26, Month::December, 2025),
    ];
    check_holidays(
        &c.holiday_list(d(5, Month::May, 2022), d(31, Month::December, 2025), false),
        &expected,
    );
}

#[test]
fn test_telbor_calendar() {
    let c: Calendar = Israel::new(IsraelMarket::Telbor).into();
    let expected = vec![
        d(5, Month::May, 2022),
        d(30, Month::May, 2022),
        d(26, Month::September, 2022),
        d(27, Month::September, 2022),
        d(5, Month::October, 2022),
        d(10, Month::October, 2022),
        d(17, Month::October, 2022),
        d(26, Month::December, 2022),
        d(7, Month::March, 2023),
        d(8, Month::March, 2023),
        d(5, Month::April, 2023),
        d(6, Month::April, 2023),
        d(12, Month::April, 2023),
        d(26, Month::April, 2023),
        d(26, Month::May, 2023),
        d(29, Month::May, 2023),
        d(27, Month::July, 2023),
        d(25, Month::September, 2023),
        d(25, Month::December, 2023),
        d(26, Month::December, 2023),
        d(1, Month::January, 2024),
        d(25, Month::March, 2024),
        d(22, Month::April, 2024),
        d(23, Month::April, 2024),
        d(29, Month::April, 2024),
        d(14, Month::May, 2024),
        d(27, Month::May, 2024),
        d(12, Month::June, 2024),
        d(13, Month::August, 2024),
        d(3, Month::October, 2024),
        d(4, Month::October, 2024),
        d(17, Month::October, 2024),
        d(24, Month::October, 2024),
        d(25, Month::December, 2024),
        d(26, Month::December, 2024),
        d(1, Month::January, 2025),
        d(14, Month::March, 2025),
        d(1, Month::May, 2025),
        d(26, Month::May, 2025),
        d(2, Month::June, 2025),
        d(23, Month::September, 2025),
        d(24, Month::September, 2025),
        d(2, Month::October, 2025),
        d(7, Month::October, 2025),
        d(14, Month::October, 2025),
        d(25, Month::December, 2025),
        d(26, Month::December, 2025),
    ];
    check_holidays(
        &c.holiday_list(d(5, Month::May, 2022), d(31, Month::December, 2025), false),
        &expected,
    );
}

#[test]
fn test_start_of_month() {
    let c: Calendar = Target::new().into();

    let mut counter = Date::min_date() + Period::new(2, TimeUnit::Months);
    let last = Date::max_date();

    while counter < last {
        let som = c.start_of_month(counter);
        assert!(
            c.is_start_of_month(som),
            "{} {som} is not the first business day in {} {} according to {}",
            som.weekday(),
            som.month(),
            som.year(),
            c.name()
        );
        assert_eq!(
            som.month(),
            counter.month(),
            "{som} is not in the same month as {counter}"
        );
        let prev = c
            .advance(
                som,
                -1,
                TimeUnit::Days,
                BusinessDayConvention::Unadjusted,
                false,
            )
            .unwrap();
        assert_ne!(
            prev.month(),
            som.month(),
            "{prev} is in the same month as {som}"
        );
        counter += 1;
    }
}

#[test]
fn test_end_of_month() {
    let c: Calendar = Target::new().into();

    let mut counter = Date::min_date();
    let last = Date::max_date() - Period::new(2, TimeUnit::Months);

    while counter <= last {
        let eom = c.end_of_month(counter);
        assert!(
            c.is_end_of_month(eom),
            "{} {eom} is not the last business day in {} {} according to {}",
            eom.weekday(),
            eom.month(),
            eom.year(),
            c.name()
        );
        assert_eq!(
            eom.month(),
            counter.month(),
            "{eom} is not in the same month as {counter}"
        );
        let next = c
            .advance(
                eom,
                1,
                TimeUnit::Days,
                BusinessDayConvention::Unadjusted,
                false,
            )
            .unwrap();
        assert_ne!(
            next.month(),
            eom.month(),
            "{next} is in the same month as {eom}"
        );
        counter += 1;
    }
}

#[test]
fn test_business_days_between() {
    let test_dates = [
        d(1, Month::February, 2002),
        d(4, Month::February, 2002),
        d(16, Month::May, 2003),
        d(17, Month::December, 2003),
        d(17, Month::December, 2004),
        d(19, Month::December, 2005),
        d(2, Month::January, 2006),
        d(13, Month::March, 2006),
        d(15, Month::May, 2006),
        d(17, Month::March, 2006),
        d(15, Month::May, 2006),
        d(26, Month::July, 2006),
        d(26, Month::July, 2006),
        d(27, Month::July, 2006),
        d(29, Month::July, 2006),
        d(29, Month::July, 2006),
    ];

    // default params: from date included, to excluded
    let expected = [1, 321, 152, 251, 252, 10, 48, 42, -38, 38, 51, 0, 1, 2, 0];
    // exclude from, include to
    let expected_include_to = [1, 321, 152, 251, 252, 10, 48, 42, -38, 38, 51, 0, 1, 1, 0];
    // include both from and to
    let expected_include_all = [2, 322, 153, 252, 253, 11, 49, 43, -39, 39, 52, 1, 2, 2, 0];
    // exclude both from and to
    let expected_exclude_all = [0, 320, 151, 250, 251, 9, 47, 41, -37, 37, 50, 0, 0, 1, 0];

    let calendar: Calendar = Brazil::default().into();

    for i in 1..test_dates.len() {
        let from = test_dates[i - 1];
        let to = test_dates[i];

        assert_eq!(
            calendar.business_days_between(from, to, true, false),
            expected[i - 1],
            "from {from} included to {to} excluded"
        );
        assert_eq!(
            calendar.business_days_between(from, to, false, true),
            expected_include_to[i - 1],
            "from {from} excluded to {to} included"
        );
        assert_eq!(
            calendar.business_days_between(from, to, true, true),
            expected_include_all[i - 1],
            "from {from} included to {to} included"
        );
        assert_eq!(
            calendar.business_days_between(from, to, false, false),
            expected_exclude_all[i - 1],
            "from {from} excluded to {to} excluded"
        );
    }
}

#[test]
fn test_bespoke_calendars() {
    let mut a1_impl = BespokeCalendar::new("A");
    let b1_impl = BespokeCalendar::new("B");

    let test_date_1 = d(4, Month::October, 2008); // Saturday
    let test_date_2 = d(5, Month::October, 2008); // Sunday
    let test_date_3 = d(6, Month::October, 2008); // Monday
    let test_date_4 = d(7, Month::October, 2008); // Tuesday

    for dt in [test_date_1, test_date_2, test_date_3, test_date_4] {
        assert!(
            a1_impl.is_business_day(dt),
            "{dt} erroneously detected as holiday"
        );
        assert!(
            b1_impl.is_business_day(dt),
            "{dt} erroneously detected as holiday"
        );
    }

    a1_impl.add_weekend(Weekday::Sunday);

    assert!(a1_impl.is_business_day(test_date_1));
    assert!(!a1_impl.is_business_day(test_date_2));
    assert!(a1_impl.is_business_day(test_date_3));
    assert!(a1_impl.is_business_day(test_date_4));

    for dt in [test_date_1, test_date_2, test_date_3, test_date_4] {
        assert!(
            b1_impl.is_business_day(dt),
            "{dt} erroneously detected as holiday in b1"
        );
    }

    let mut a1: Calendar = a1_impl.clone().into();
    let b1: Calendar = b1_impl.into();
    a1.add_holiday(test_date_3);

    assert!(a1.is_business_day(test_date_1));
    assert!(!a1.is_business_day(test_date_2));
    assert!(!a1.is_business_day(test_date_3));
    assert!(a1.is_business_day(test_date_4));

    for dt in [test_date_1, test_date_2, test_date_3, test_date_4] {
        assert!(
            b1.is_business_day(dt),
            "{dt} erroneously detected as holiday in b1"
        );
    }

    // In rustingale-time, BespokeCalendar and Calendar are value-semantic (clones are independent).
    let mut a2_impl = a1_impl;
    a2_impl.add_weekend(Weekday::Saturday);
    let mut a2: Calendar = a2_impl.into();
    a2.add_holiday(test_date_3);

    // a1 remains independent of a2's Saturday weekend
    assert!(a1.is_business_day(test_date_1));
    assert!(!a1.is_business_day(test_date_2));
    assert!(!a1.is_business_day(test_date_3));
    assert!(a1.is_business_day(test_date_4));

    assert!(!a2.is_business_day(test_date_1));
    assert!(!a2.is_business_day(test_date_2));
    assert!(!a2.is_business_day(test_date_3));
    assert!(a2.is_business_day(test_date_4));

    a2.add_holiday(test_date_4);

    assert!(a1.is_business_day(test_date_4));
    assert!(!a2.is_business_day(test_date_1));
    assert!(!a2.is_business_day(test_date_2));
    assert!(!a2.is_business_day(test_date_3));
    assert!(!a2.is_business_day(test_date_4));
}

#[test]
fn test_intraday_add_holidays() {
    // Note: rustingale-time's `Date` is purely day-resolution (no intraday sub-day time component),
    // so identical calendar dates always match in `added_holidays`/`removed_holidays`.
    let mut c1: Calendar = Target::new().into();
    let c2: Calendar = UnitedStates::new(UnitedStatesMarket::NYSE).into();
    let d1 = d(1, Month::May, 2004);
    let d2 = d(26, Month::April, 2004);
    let d1_mock = d(1, Month::May, 2004);
    let d2_mock = d(26, Month::April, 2004);

    assert!(c1.is_holiday(d1));
    assert!(c1.is_business_day(d2));
    assert!(c2.is_holiday(d1));
    assert!(c2.is_business_day(d2));
    assert!(c1.is_holiday(d1_mock));
    assert!(c1.is_business_day(d2_mock));
    assert!(c2.is_holiday(d1_mock));
    assert!(c2.is_business_day(d2_mock));

    c1.remove_holiday(d1);
    c1.add_holiday(d2);

    assert!(!c1.is_holiday(d1));
    assert!(!c1.is_business_day(d2));
    assert!(!c1.is_holiday(d1_mock));
    assert!(!c1.is_business_day(d2_mock));

    // Other calendars remain unaffected
    assert!(!c2.is_business_day(d1));
    assert!(!c2.is_holiday(d2));
    assert!(!c2.is_business_day(d1_mock));
    assert!(!c2.is_holiday(d2_mock));

    // Restore via mock dates
    c1.add_holiday(d1_mock);
    c1.remove_holiday(d2_mock);

    assert!(!c1.is_business_day(d1));
    assert!(!c1.is_holiday(d2));
    assert!(!c1.is_business_day(d1_mock));
    assert!(!c1.is_holiday(d2_mock));
}

#[test]
fn test_day_lists() {
    let germany: Calendar = Germany::default().into();
    let first_date = Date::todays_date();
    let end_date = first_date + Period::new(1, TimeUnit::Years);

    // Crossed range returns an empty vector
    assert_eq!(germany.holiday_list(end_date, first_date, true).len(), 0);
    assert_eq!(germany.business_day_list(end_date, first_date).len(), 0);
    // Range is inclusive on both sides
    assert_eq!(
        germany.holiday_list(first_date, first_date, true).len(),
        usize::from(germany.is_holiday(first_date))
    );
    assert_eq!(
        germany.business_day_list(first_date, first_date).len(),
        usize::from(germany.is_business_day(first_date))
    );

    let holidays = germany.holiday_list(first_date, end_date, true);
    let business_days = germany.business_day_list(first_date, end_date);

    let mut i_hol = 0;
    let mut i_biz = 0;
    let mut dt = first_date;
    while dt <= end_date {
        let in_hol = i_hol < holidays.len() && holidays[i_hol] == dt;
        let in_biz = i_biz < business_days.len() && business_days[i_biz] == dt;
        assert!(
            !(in_hol && in_biz),
            "Date {dt} is both holiday and business day."
        );
        assert!(
            in_hol || in_biz,
            "Date {dt} is neither holiday nor business day."
        );
        if in_hol {
            i_hol += 1;
        } else {
            i_biz += 1;
        }
        dt += 1;
    }
    assert_eq!(i_hol, holidays.len());
    assert_eq!(i_biz, business_days.len());
}

#[test]
fn test_malta() {
    let c: Calendar = Malta::default().into();
    let expected = vec![
        d(1, Month::January, 2026),
        d(10, Month::February, 2026),
        d(19, Month::March, 2026),
        d(31, Month::March, 2026),
        d(6, Month::April, 2026),
        d(29, Month::June, 2026),
        d(8, Month::September, 2026),
        d(21, Month::September, 2026),
        d(8, Month::December, 2026),
        d(13, Month::December, 2026),
        d(24, Month::December, 2026),
        d(31, Month::December, 2026),
        d(10, Month::February, 2027),
        d(29, Month::March, 2027),
        d(31, Month::March, 2027),
        d(29, Month::June, 2027),
        d(15, Month::August, 2027),
        d(8, Month::September, 2027),
        d(21, Month::September, 2027),
        d(8, Month::December, 2027),
        d(13, Month::December, 2027),
        d(26, Month::December, 2027),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2026),
            d(31, Month::December, 2027),
            false,
        ),
        &expected,
    );
}

#[test]
fn test_montenegro() {
    let c: Calendar = Montenegro::default().into();
    let expected = vec![
        d(1, Month::January, 2026),
        d(2, Month::January, 2026),
        d(1, Month::May, 2026),
        d(21, Month::May, 2026),
        d(22, Month::May, 2026),
        d(13, Month::July, 2026),
        d(14, Month::July, 2026),
        d(13, Month::November, 2026),
        d(1, Month::January, 2027),
        d(21, Month::May, 2027),
        d(13, Month::July, 2027),
        d(14, Month::July, 2027),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2026),
            d(31, Month::December, 2027),
            false,
        ),
        &expected,
    );
}

#[test]
fn test_north_macedonia() {
    let c: Calendar = NorthMacedonia::default().into();
    let expected = vec![
        d(1, Month::January, 2026),
        d(7, Month::January, 2026),
        d(20, Month::March, 2026),
        d(13, Month::April, 2026),
        d(1, Month::May, 2026),
        d(27, Month::May, 2026),
        d(8, Month::September, 2026),
        d(23, Month::October, 2026),
        d(8, Month::December, 2026),
        d(1, Month::January, 2027),
        d(7, Month::January, 2027),
        d(10, Month::March, 2027),
        d(3, Month::May, 2027),
        d(17, Month::May, 2027),
        d(24, Month::May, 2027),
        d(2, Month::August, 2027),
        d(8, Month::September, 2027),
        d(11, Month::October, 2027),
        d(8, Month::December, 2027),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2026),
            d(31, Month::December, 2027),
            false,
        ),
        &expected,
    );
}

#[test]
fn test_north_macedonia_ramazan_bajram() {
    let c: Calendar = NorthMacedonia::default().into();
    let dates = [
        d(20, Month::March, 2026),
        d(10, Month::March, 2027),
        d(27, Month::February, 2028),
        d(15, Month::February, 2029),
        d(5, Month::February, 2030),
        d(25, Month::January, 2031),
        d(14, Month::January, 2032),
        d(2, Month::January, 2033),
        d(23, Month::December, 2033),
        d(12, Month::December, 2034),
        d(1, Month::December, 2035),
        d(19, Month::November, 2036),
    ];
    for dt in dates {
        assert!(c.is_holiday(dt), "{dt} should be a North Macedonia holiday");
    }
}

#[test]
fn test_north_macedonia_kurban_bajram() {
    let c: Calendar = NorthMacedonia::default().into();
    let dates = [
        d(27, Month::May, 2026),
        d(17, Month::May, 2027),
        d(5, Month::May, 2028),
        d(24, Month::April, 2029),
        d(13, Month::April, 2030),
        d(3, Month::April, 2031),
        d(22, Month::March, 2032),
        d(11, Month::March, 2033),
        d(28, Month::February, 2034),
        d(18, Month::February, 2035),
        d(7, Month::February, 2036),
        d(27, Month::January, 2037),
        d(16, Month::January, 2038),
        d(5, Month::January, 2039),
        d(26, Month::December, 2039),
        d(15, Month::December, 2040),
    ];
    for dt in dates {
        assert!(c.is_holiday(dt), "{dt} should be a North Macedonia holiday");
    }
}

#[test]
fn test_serbia() {
    let c: Calendar = Serbia::default().into();
    let expected = vec![
        d(1, Month::January, 2026),
        d(2, Month::January, 2026),
        d(7, Month::January, 2026),
        d(16, Month::February, 2026),
        d(3, Month::April, 2026),
        d(6, Month::April, 2026),
        d(1, Month::May, 2026),
        d(11, Month::November, 2026),
        d(31, Month::December, 2026),
        d(1, Month::January, 2027),
        d(7, Month::January, 2027),
        d(15, Month::February, 2027),
        d(16, Month::February, 2027),
        d(26, Month::March, 2027),
        d(29, Month::March, 2027),
        d(11, Month::November, 2027),
        d(31, Month::December, 2027),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2026),
            d(31, Month::December, 2027),
            false,
        ),
        &expected,
    );
}

#[test]
fn test_saudi_arabia_founding_day_and_eid_holidays() {
    let saudi: Calendar = SaudiArabia::default().into();

    // Founding Day observed on Sunday 23 Feb 2025 (22 Feb is Saturday)
    assert!(saudi.is_holiday(d(23, Month::February, 2025)));

    // Founding Day on Sunday 22 Feb 2026
    assert!(saudi.is_holiday(d(22, Month::February, 2026)));
    assert!(saudi.is_business_day(d(19, Month::February, 2026)));

    // Eid Al-Fitr 2015 (exchange: 18-21 Jul)
    assert!(saudi.is_holiday(d(21, Month::July, 2015)));
    assert!(saudi.is_business_day(d(16, Month::July, 2015)));
    assert!(saudi.is_business_day(d(22, Month::July, 2015)));

    // Eid Al-Adha 2015 (exchange: 22-27 Sep)
    assert!(saudi.is_holiday(d(22, Month::September, 2015)));
    assert!(saudi.is_business_day(d(21, Month::September, 2015)));
    assert!(saudi.is_business_day(d(28, Month::September, 2015)));

    // Eid Al-Adha 2025 (Saudi Exchange: 5-10 Jun, resume 11 Jun)
    assert!(saudi.is_holiday(d(5, Month::June, 2025)));
    assert!(saudi.is_holiday(d(10, Month::June, 2025)));
    assert!(saudi.is_business_day(d(4, Month::June, 2025)));
    assert!(saudi.is_business_day(d(11, Month::June, 2025)));

    // Eid Al-Fitr 2026 (Saudi Exchange: 17-23 Mar, resume 24 Mar)
    assert!(saudi.is_holiday(d(20, Month::March, 2026)));
    assert!(saudi.is_business_day(d(16, Month::March, 2026)));
    assert!(saudi.is_business_day(d(24, Month::March, 2026)));

    // Eid Al-Adha 2026 (Saudi Exchange: 22-30 May, resume 31 May)
    assert!(saudi.is_holiday(d(25, Month::May, 2026)));
    assert!(saudi.is_business_day(d(21, Month::May, 2026)));
    assert!(saudi.is_business_day(d(31, Month::May, 2026)));
}

#[test]
fn test_slovenia() {
    let c: Calendar = Slovenia::default().into();
    let expected = vec![
        d(1, Month::January, 2026),
        d(2, Month::January, 2026),
        d(3, Month::April, 2026),
        d(6, Month::April, 2026),
        d(1, Month::May, 2026),
        d(25, Month::June, 2026),
        d(24, Month::December, 2026),
        d(25, Month::December, 2026),
        d(31, Month::December, 2026),
        d(1, Month::January, 2027),
        d(26, Month::March, 2027),
        d(29, Month::March, 2027),
        d(25, Month::June, 2027),
        d(24, Month::December, 2027),
        d(31, Month::December, 2027),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2026),
            d(31, Month::December, 2027),
            false,
        ),
        &expected,
    );
}

#[test]
fn test_croatia() {
    let c: Calendar = Croatia::default().into();
    let expected = vec![
        d(1, Month::January, 2026),
        d(6, Month::January, 2026),
        d(3, Month::April, 2026),
        d(6, Month::April, 2026),
        d(1, Month::May, 2026),
        d(4, Month::June, 2026),
        d(22, Month::June, 2026),
        d(5, Month::August, 2026),
        d(18, Month::November, 2026),
        d(24, Month::December, 2026),
        d(25, Month::December, 2026),
        d(31, Month::December, 2026),
        d(1, Month::January, 2027),
        d(6, Month::January, 2027),
        d(26, Month::March, 2027),
        d(29, Month::March, 2027),
        d(27, Month::May, 2027),
        d(22, Month::June, 2027),
        d(5, Month::August, 2027),
        d(18, Month::November, 2027),
        d(24, Month::December, 2027),
        d(31, Month::December, 2027),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2026),
            d(31, Month::December, 2027),
            false,
        ),
        &expected,
    );
}

#[test]
fn test_malaysia() {
    let c: Calendar = Malaysia::default().into();
    let expected = vec![
        d(1, Month::January, 2024),
        d(25, Month::January, 2024),
        d(1, Month::February, 2024),
        d(12, Month::February, 2024),
        d(28, Month::March, 2024),
        d(10, Month::April, 2024),
        d(11, Month::April, 2024),
        d(1, Month::May, 2024),
        d(22, Month::May, 2024),
        d(3, Month::June, 2024),
        d(17, Month::June, 2024),
        d(8, Month::July, 2024),
        d(16, Month::September, 2024),
        d(31, Month::October, 2024),
        d(25, Month::December, 2024),
        d(1, Month::January, 2025),
        d(29, Month::January, 2025),
        d(30, Month::January, 2025),
        d(11, Month::February, 2025),
        d(18, Month::March, 2025),
        d(31, Month::March, 2025),
        d(1, Month::April, 2025),
        d(1, Month::May, 2025),
        d(12, Month::May, 2025),
        d(2, Month::June, 2025),
        d(27, Month::June, 2025),
        d(1, Month::September, 2025),
        d(5, Month::September, 2025),
        d(15, Month::September, 2025),
        d(16, Month::September, 2025),
        d(20, Month::October, 2025),
        d(25, Month::December, 2025),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2024),
            d(31, Month::December, 2025),
            false,
        ),
        &expected,
    );
}

#[test]
fn test_malaysia_variable_holidays() {
    let c: Calendar = Malaysia::default().into();
    let dates = [
        d(3, Month::February, 2015),
        d(24, Month::January, 2016),
        d(9, Month::February, 2017),
        d(31, Month::January, 2018),
        d(21, Month::January, 2019),
        d(9, Month::February, 2020),
        d(28, Month::January, 2021),
        d(18, Month::January, 2022),
        d(5, Month::February, 2023),
        d(25, Month::January, 2024),
        d(11, Month::February, 2025),
        d(22, Month::January, 2027),
        d(19, Month::February, 2015),
        d(8, Month::February, 2016),
        d(28, Month::January, 2017),
        d(16, Month::February, 2018),
        d(5, Month::February, 2019),
        d(25, Month::January, 2020),
        d(12, Month::February, 2021),
        d(1, Month::February, 2022),
        d(22, Month::January, 2023),
        d(10, Month::February, 2024),
        d(29, Month::January, 2025),
        d(17, Month::February, 2026),
        d(6, Month::February, 2027),
    ];
    for dt in dates {
        assert!(
            c.is_holiday(dt),
            "{dt} should be a Malaysia variable holiday"
        );
    }
}

#[test]
fn test_malaysia_fixed_holidays_outside_tabulated_range() {
    let c: Calendar = Malaysia::default().into();

    assert!(c.is_holiday(d(1, Month::January, 2035))); // New Year's Day
    assert!(c.is_holiday(d(1, Month::February, 2035))); // Federal Territory Day
    assert!(c.is_holiday(d(1, Month::May, 2035))); // Labour Day
    assert!(c.is_holiday(d(31, Month::August, 2035))); // National Day
    assert!(c.is_holiday(d(25, Month::December, 2035))); // Christmas Day

    // Malaysia Day only became a federal holiday in 2010.
    assert!(c.is_holiday(d(16, Month::September, 2035)));
    assert!(c.is_business_day(d(16, Month::September, 2009)));
}

#[test]
fn test_philippines() {
    let c: Calendar = Philippines::default().into();
    let expected = vec![
        d(1, Month::January, 2024),
        d(9, Month::February, 2024),
        d(28, Month::March, 2024),
        d(29, Month::March, 2024),
        d(9, Month::April, 2024),
        d(10, Month::April, 2024),
        d(1, Month::May, 2024),
        d(12, Month::June, 2024),
        d(17, Month::June, 2024),
        d(24, Month::July, 2024),
        d(23, Month::August, 2024),
        d(26, Month::August, 2024),
        d(1, Month::November, 2024),
        d(24, Month::December, 2024),
        d(25, Month::December, 2024),
        d(30, Month::December, 2024),
        d(31, Month::December, 2024),
        d(1, Month::January, 2025),
        d(29, Month::January, 2025),
        d(1, Month::April, 2025),
        d(9, Month::April, 2025),
        d(17, Month::April, 2025),
        d(18, Month::April, 2025),
        d(1, Month::May, 2025),
        d(12, Month::May, 2025),
        d(6, Month::June, 2025),
        d(12, Month::June, 2025),
        d(21, Month::August, 2025),
        d(25, Month::August, 2025),
        d(31, Month::October, 2025),
        d(8, Month::December, 2025),
        d(24, Month::December, 2025),
        d(25, Month::December, 2025),
        d(30, Month::December, 2025),
        d(31, Month::December, 2025),
        d(1, Month::January, 2026),
        d(17, Month::February, 2026),
        d(20, Month::March, 2026),
        d(2, Month::April, 2026),
        d(3, Month::April, 2026),
        d(9, Month::April, 2026),
        d(1, Month::May, 2026),
        d(27, Month::May, 2026),
        d(12, Month::June, 2026),
        d(21, Month::August, 2026),
        d(31, Month::August, 2026),
        d(2, Month::November, 2026),
        d(30, Month::November, 2026),
        d(8, Month::December, 2026),
        d(24, Month::December, 2026),
        d(25, Month::December, 2026),
        d(30, Month::December, 2026),
        d(31, Month::December, 2026),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2024),
            d(31, Month::December, 2026),
            false,
        ),
        &expected,
    );
}

#[test]
fn test_philippines_transferred_holidays() {
    let c: Calendar = Philippines::default().into();

    // Araw ng Kagitingan was moved from April 9th (a Sunday) to April 10th
    // in 2023, and Bonifacio Day from November 30th to November 27th.
    assert!(c.is_holiday(d(10, Month::April, 2023)));
    assert!(c.is_business_day(d(30, Month::November, 2023)));
    assert!(c.is_holiday(d(27, Month::November, 2023)));

    // Ninoy Aquino Day was moved from August 21st to August 23rd in 2024.
    assert!(c.is_business_day(d(21, Month::August, 2024)));
    assert!(c.is_holiday(d(23, Month::August, 2024)));

    // The Last Day of the Year was declared a special working day in 2021.
    assert!(c.is_business_day(d(31, Month::December, 2021)));
    assert!(c.is_holiday(d(31, Month::December, 2020)));

    // The EDSA anniversary was a special non-working day up to 2023 and a
    // special working day from 2025.
    assert!(c.is_holiday(d(25, Month::February, 2022)));
    assert!(c.is_holiday(d(24, Month::February, 2023)));
    assert!(c.is_business_day(d(25, Month::February, 2025)));

    // The exchange was closed by the COVID-19 trading suspension.
    assert!(c.is_holiday(d(17, Month::March, 2020)));
    assert!(c.is_holiday(d(18, Month::March, 2020)));
    assert!(c.is_business_day(d(19, Month::March, 2020)));
}

#[test]
fn test_philippines_fixed_holidays_outside_tabulated_range() {
    let c: Calendar = Philippines::default().into();

    assert!(c.is_holiday(d(1, Month::January, 2035))); // New Year's Day
    assert!(c.is_holiday(d(9, Month::April, 2035))); // Araw ng Kagitingan
    assert!(c.is_holiday(d(1, Month::May, 2035))); // Labor Day
    assert!(c.is_holiday(d(12, Month::June, 2035))); // Independence Day
    assert!(c.is_holiday(d(21, Month::August, 2035))); // Ninoy Aquino Day
    assert!(c.is_holiday(d(27, Month::August, 2035))); // National Heroes Day
    assert!(c.is_holiday(d(1, Month::November, 2035))); // All Saints' Day
    assert!(c.is_holiday(d(30, Month::November, 2035))); // Bonifacio Day
    assert!(c.is_holiday(d(25, Month::December, 2035))); // Christmas Day
    assert!(c.is_holiday(d(31, Month::December, 2035))); // Last Day of the Year

    // National Heroes Day is the last Monday of August, not a fixed date.
    assert!(c.is_business_day(d(20, Month::August, 2035)));

    // Ninoy Aquino Day became a holiday under RA 9256 in 2004, and the Feast
    // of the Immaculate Conception under RA 10966 in 2018.
    assert!(c.is_business_day(d(21, Month::August, 2003)));
    assert!(c.is_business_day(d(8, Month::December, 2015)));
}

#[test]
fn test_uzbekistan() {
    let c: Calendar = Uzbekistan::default().into();
    let expected = vec![
        d(1, Month::January, 2026),
        d(20, Month::March, 2026),
        d(27, Month::May, 2026),
        d(1, Month::September, 2026),
        d(1, Month::October, 2026),
        d(8, Month::December, 2026),
        d(1, Month::January, 2027),
        d(8, Month::March, 2027),
        d(10, Month::March, 2027),
        d(17, Month::May, 2027),
        d(1, Month::September, 2027),
        d(1, Month::October, 2027),
        d(8, Month::December, 2027),
    ];
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2026),
            d(31, Month::December, 2027),
            false,
        ),
        &expected,
    );
}

#[test]
fn test_uzbekistan_ramazon_hayit() {
    let c: Calendar = Uzbekistan::default().into();
    let dates = [
        d(20, Month::March, 2026),
        d(10, Month::March, 2027),
        d(27, Month::February, 2028),
        d(15, Month::February, 2029),
        d(5, Month::February, 2030),
        d(25, Month::January, 2031),
        d(14, Month::January, 2032),
        d(2, Month::January, 2033),
        d(23, Month::December, 2033),
        d(12, Month::December, 2034),
        d(1, Month::December, 2035),
        d(19, Month::November, 2036),
    ];
    for dt in dates {
        assert!(c.is_holiday(dt), "{dt} should be an Uzbekistan holiday");
    }
}

#[test]
fn test_uzbekistan_qurbon_hayit() {
    let c: Calendar = Uzbekistan::default().into();
    let dates = [
        d(27, Month::May, 2026),
        d(17, Month::May, 2027),
        d(5, Month::May, 2028),
        d(24, Month::April, 2029),
        d(13, Month::April, 2030),
        d(3, Month::April, 2031),
        d(22, Month::March, 2032),
        d(11, Month::March, 2033),
        d(28, Month::February, 2034),
        d(18, Month::February, 2035),
        d(7, Month::February, 2036),
        d(27, Month::January, 2037),
        d(16, Month::January, 2038),
        d(5, Month::January, 2039),
        d(26, Month::December, 2039),
        d(15, Month::December, 2040),
    ];
    for dt in dates {
        assert!(c.is_holiday(dt), "{dt} should be an Uzbekistan holiday");
    }
}

#[test]
fn test_india() {
    let expected_hol = vec![
        d(15, Month::January, 2026),
        d(26, Month::January, 2026),
        d(19, Month::February, 2026),
        d(3, Month::March, 2026),
        d(19, Month::March, 2026),
        d(26, Month::March, 2026),
        d(31, Month::March, 2026),
        d(1, Month::April, 2026),
        d(3, Month::April, 2026),
        d(14, Month::April, 2026),
        d(1, Month::May, 2026),
        d(28, Month::May, 2026),
        d(26, Month::June, 2026),
        d(26, Month::August, 2026),
        d(14, Month::September, 2026),
        d(2, Month::October, 2026),
        d(20, Month::October, 2026),
        d(10, Month::November, 2026),
        d(24, Month::November, 2026),
        d(25, Month::December, 2026),
    ];

    let c: Calendar = India::default().into();
    check_holidays(
        &c.holiday_list(
            d(1, Month::January, 2026),
            d(31, Month::December, 2026),
            false,
        ),
        &expected_hol,
    );

    let historical = [
        d(21, Month::January, 2005),
        d(11, Month::January, 2006),
        d(1, Month::January, 2007),
        d(6, Month::March, 2008),
        d(8, Month::January, 2009),
        d(1, Month::January, 2010),
        d(2, Month::March, 2011),
        d(20, Month::February, 2012),
        d(27, Month::March, 2013),
        d(27, Month::February, 2014),
        d(19, Month::February, 2019),
        d(19, Month::February, 2020),
        d(19, Month::February, 2021),
        d(1, Month::March, 2022),
        d(7, Month::March, 2023),
        d(22, Month::January, 2024),
        d(19, Month::February, 2025),
    ];
    for date in historical {
        assert!(c.is_holiday(date), "{date} should be an India holiday");
    }
}
