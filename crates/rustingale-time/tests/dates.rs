//! Port of `test-suite/dates.cpp` (QuantLib v1.44).

use chrono::Local;
use rustingale_time::{Asx, Date, DateSerialSystem, Ecb, Imm, Month, SerialNumber, Weekday};
use std::collections::HashSet;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

fn hash_of<T: Hash>(value: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

#[test]
fn ecb_is_ecb_code() {
    assert!(Ecb::is_ecb_code("JAN00"));
    assert!(Ecb::is_ecb_code("FEB78"));
    assert!(Ecb::is_ecb_code("mar58"));
    assert!(Ecb::is_ecb_code("aPr99"));

    assert!(!Ecb::is_ecb_code(""));
    assert!(!Ecb::is_ecb_code("JUNE99"));
    assert!(!Ecb::is_ecb_code("JUN1999"));
    assert!(!Ecb::is_ecb_code("JUNE"));
    assert!(!Ecb::is_ecb_code("JUNE1999"));
    assert!(!Ecb::is_ecb_code("1999"));
}

#[test]
fn ecb_dates() {
    let mut ecb = Ecb::default();
    let known_dates: Vec<Date> = ecb.known_dates().iter().copied().collect();
    assert!(!known_dates.is_empty(), "empty ECB date set");

    let n = ecb.next_dates(Date::min_date()).unwrap().len();
    assert_eq!(n, known_dates.len());

    let mut previous_ecb_date = Date::min_date();
    for &current_ecb_date in &known_dates {
        assert!(ecb.is_ecb_date(current_ecb_date));

        let ecb_date_minus_one = current_ecb_date - 1;
        assert!(!ecb.is_ecb_date(ecb_date_minus_one));
        assert_eq!(ecb.next_date(ecb_date_minus_one).unwrap(), current_ecb_date);
        assert_eq!(ecb.next_date(previous_ecb_date).unwrap(), current_ecb_date);

        previous_ecb_date = current_ecb_date;
    }

    let known_date = known_dates[0];
    ecb.remove_date(known_date);
    assert!(!ecb.is_ecb_date(known_date));
    ecb.add_date(known_date);
    assert!(ecb.is_ecb_date(known_date));
}

#[test]
fn ecb_get_date_from_code() {
    let ecb = Ecb::default();
    let ref2000 = Date::new(1, Month::January, 2000).unwrap();
    assert_eq!(
        ecb.date("JAN05", ref2000).unwrap(),
        Date::new(19, Month::January, 2005).unwrap()
    );
    assert_eq!(
        ecb.date("FEB06", ref2000).unwrap(),
        Date::new(8, Month::February, 2006).unwrap()
    );
    assert_eq!(
        ecb.date("MAR07", ref2000).unwrap(),
        Date::new(14, Month::March, 2007).unwrap()
    );
    assert_eq!(
        ecb.date("APR08", ref2000).unwrap(),
        Date::new(16, Month::April, 2008).unwrap()
    );
    assert_eq!(
        ecb.date("JUN09", ref2000).unwrap(),
        Date::new(10, Month::June, 2009).unwrap()
    );
    assert_eq!(
        ecb.date("JUL10", ref2000).unwrap(),
        Date::new(14, Month::July, 2010).unwrap()
    );
    assert_eq!(
        ecb.date("AUG11", ref2000).unwrap(),
        Date::new(10, Month::August, 2011).unwrap()
    );
    assert_eq!(
        ecb.date("SEP12", ref2000).unwrap(),
        Date::new(12, Month::September, 2012).unwrap()
    );
    assert_eq!(
        ecb.date("OCT13", ref2000).unwrap(),
        Date::new(9, Month::October, 2013).unwrap()
    );
    assert_eq!(
        ecb.date("NOV14", ref2000).unwrap(),
        Date::new(12, Month::November, 2014).unwrap()
    );
    assert_eq!(
        ecb.date("DEC15", ref2000).unwrap(),
        Date::new(9, Month::December, 2015).unwrap()
    );
}

#[test]
fn ecb_get_code_from_date() {
    let ecb = Ecb::default();
    assert_eq!(
        "JAN06",
        ecb.code(Date::new(18, Month::January, 2006).unwrap())
            .unwrap()
    );
    assert_eq!(
        "MAR10",
        ecb.code(Date::new(10, Month::March, 2010).unwrap())
            .unwrap()
    );
    assert_eq!(
        "NOV17",
        ecb.code(Date::new(1, Month::November, 2017).unwrap())
            .unwrap()
    );
}

#[test]
fn ecb_next_code() {
    assert_eq!("FEB06", Ecb::next_code("JAN06").unwrap());
    assert_eq!("MAR10", Ecb::next_code("FeB10").unwrap());
    assert_eq!("NOV17", Ecb::next_code("OCT17").unwrap());
    assert_eq!("JAN18", Ecb::next_code("dEC17").unwrap());
    assert_eq!("JAN00", Ecb::next_code("dec99").unwrap());
}

#[test]
fn imm_dates() {
    const IMM_CODES: [&str; 120] = [
        "F0", "G0", "H0", "J0", "K0", "M0", "N0", "Q0", "U0", "V0", "X0", "Z0", "F1", "G1", "H1",
        "J1", "K1", "M1", "N1", "Q1", "U1", "V1", "X1", "Z1", "F2", "G2", "H2", "J2", "K2", "M2",
        "N2", "Q2", "U2", "V2", "X2", "Z2", "F3", "G3", "H3", "J3", "K3", "M3", "N3", "Q3", "U3",
        "V3", "X3", "Z3", "F4", "G4", "H4", "J4", "K4", "M4", "N4", "Q4", "U4", "V4", "X4", "Z4",
        "F5", "G5", "H5", "J5", "K5", "M5", "N5", "Q5", "U5", "V5", "X5", "Z5", "F6", "G6", "H6",
        "J6", "K6", "M6", "N6", "Q6", "U6", "V6", "X6", "Z6", "F7", "G7", "H7", "J7", "K7", "M7",
        "N7", "Q7", "U7", "V7", "X7", "Z7", "F8", "G8", "H8", "J8", "K8", "M8", "N8", "Q8", "U8",
        "V8", "X8", "Z8", "F9", "G9", "H9", "J9", "K9", "M9", "N9", "Q9", "U9", "V9", "X9", "Z9",
    ];

    let mut counter = Date::new(1, Month::January, 2000).unwrap();
    let last = Date::new(1, Month::January, 2040).unwrap();

    while counter <= last {
        let imm = Imm::next_date(counter, false).unwrap();
        assert!(imm > counter);
        assert!(Imm::is_imm_date(imm, false));
        assert!(imm <= Imm::next_date(counter, true).unwrap());
        assert_eq!(Imm::date(&Imm::code(imm).unwrap(), counter).unwrap(), imm);

        for code in &IMM_CODES[..40] {
            assert!(Imm::date(code, counter).unwrap() >= counter);
        }

        counter += 1;
    }
}

#[test]
fn asx_dates() {
    const ASX_CODES: [&str; 120] = [
        "F0", "G0", "H0", "J0", "K0", "M0", "N0", "Q0", "U0", "V0", "X0", "Z0", "F1", "G1", "H1",
        "J1", "K1", "M1", "N1", "Q1", "U1", "V1", "X1", "Z1", "F2", "G2", "H2", "J2", "K2", "M2",
        "N2", "Q2", "U2", "V2", "X2", "Z2", "F3", "G3", "H3", "J3", "K3", "M3", "N3", "Q3", "U3",
        "V3", "X3", "Z3", "F4", "G4", "H4", "J4", "K4", "M4", "N4", "Q4", "U4", "V4", "X4", "Z4",
        "F5", "G5", "H5", "J5", "K5", "M5", "N5", "Q5", "U5", "V5", "X5", "Z5", "F6", "G6", "H6",
        "J6", "K6", "M6", "N6", "Q6", "U6", "V6", "X6", "Z6", "F7", "G7", "H7", "J7", "K7", "M7",
        "N7", "Q7", "U7", "V7", "X7", "Z7", "F8", "G8", "H8", "J8", "K8", "M8", "N8", "Q8", "U8",
        "V8", "X8", "Z8", "F9", "G9", "H9", "J9", "K9", "M9", "N9", "Q9", "U9", "V9", "X9", "Z9",
    ];

    let mut counter = Date::new(1, Month::January, 2000).unwrap();
    let last = Date::new(1, Month::January, 2040).unwrap();

    while counter <= last {
        let asx = Asx::next_date(counter, false).unwrap();
        assert!(asx > counter);
        assert!(Asx::is_asx_date(asx, false));
        assert!(asx <= Asx::next_date(counter, true).unwrap());
        assert_eq!(Asx::date(&Asx::code(asx).unwrap(), counter).unwrap(), asx);

        for code in &ASX_CODES {
            assert!(Asx::date(code, counter).unwrap() >= counter);
        }

        counter += 1;
    }
}

#[test]
fn asx_dates_specific() {
    let date = Date::new(12, Month::January, 2024).unwrap();
    assert_eq!(date.weekday(), Weekday::Friday);
    assert!(Asx::is_asx_date(date, false));
    assert!(!Asx::is_asx_date(date, true));

    assert_eq!(
        Date::new(8, Month::February, 2002).unwrap(),
        Asx::next_date_from_code("F2", false, Date::new(1, Month::January, 2000).unwrap()).unwrap()
    );
    assert_eq!(
        Date::new(9, Month::June, 2023).unwrap(),
        Asx::next_date_from_code("K3", true, Date::new(1, Month::January, 2014).unwrap()).unwrap()
    );

    assert_eq!(
        "F4",
        Asx::next_code(Date::new(1, Month::January, 2024).unwrap(), false).unwrap()
    );
    assert_eq!(
        "G4",
        Asx::next_code(Date::new(15, Month::January, 2024).unwrap(), false).unwrap()
    );
    assert_eq!(
        "H4",
        Asx::next_code(Date::new(15, Month::January, 2024).unwrap(), true).unwrap()
    );

    assert_eq!(
        "G4",
        Asx::next_code_from_code("F4", false, Date::new(1, Month::January, 2020).unwrap()).unwrap()
    );
    assert_eq!(
        "H5",
        Asx::next_code_from_code("Z4", true, Date::new(1, Month::January, 2020).unwrap()).unwrap()
    );
}

#[test]
fn test_consistency() {
    let min_serial = Date::min_date().serial_number() + 1;
    let max_serial = Date::max_date().serial_number();

    let first = Date::from_serial(min_serial - 1).unwrap();
    let mut dyold = first.day_of_year();
    let mut dold = first.day_of_month();
    let mut mold = first.month().number();
    let mut yold = first.year();
    let mut wdold = first.weekday().number();

    for i in min_serial..=max_serial {
        let t = Date::from_serial(i).unwrap();
        assert_eq!(t.serial_number(), i);

        let dy = t.day_of_year();
        let d = t.day_of_month();
        let m = t.month().number();
        let y = t.year();
        let wd = t.weekday().number();

        assert!(
            (dy == dyold + 1)
                || (dy == 1 && dyold == 365 && !Date::is_leap(yold).unwrap())
                || (dy == 1 && dyold == 366 && Date::is_leap(yold).unwrap()),
            "wrong day of year increment at {t}"
        );
        dyold = dy;

        assert!(
            (d == dold + 1 && m == mold && y == yold)
                || (d == 1 && m == mold + 1 && y == yold)
                || (d == 1 && m == 1 && y == yold + 1),
            "wrong d/m/y increment at {t}"
        );
        dold = d;
        mold = m;
        yold = y;

        assert!((1..=12).contains(&m));
        assert!(d >= 1);
        let valid_day = match m {
            1 | 3 | 5 | 7 | 8 | 10 | 12 => d <= 31,
            4 | 6 | 9 | 11 => d <= 30,
            2 => d <= 28 || (d == 29 && Date::is_leap(y).unwrap()),
            _ => false,
        };
        assert!(valid_day, "invalid day {d} for month {m} year {y}");

        assert!(wd == wdold + 1 || (wd == 1 && wdold == 7));
        wdold = wd;

        let s = Date::new(d, Month::from_number(m).unwrap(), y).unwrap();
        assert_eq!(s.serial_number(), i);

        // Also check lossless chrono::NaiveDate round-trip
        let naive: chrono::NaiveDate = t.into();
        let roundtrip = Date::try_from(naive).unwrap();
        assert_eq!(roundtrip, t);
    }
}

#[test]
fn iso_dates() {
    let d = Date::parse_iso("2006-01-15").unwrap();
    assert_eq!(d.day_of_month(), 15);
    assert_eq!(d.month(), Month::January);
    assert_eq!(d.year(), 2006);
    assert_eq!(d.to_iso_string(), "2006-01-15");
}

#[test]
fn parse_dates() {
    assert_eq!(
        Date::parse_formatted("2006-01-15", "%Y-%m-%d").unwrap(),
        Date::new(15, Month::January, 2006).unwrap()
    );
    assert_eq!(
        Date::parse_formatted("12/02/2012", "%m/%d/%Y").unwrap(),
        Date::new(2, Month::December, 2012).unwrap()
    );
    assert_eq!(
        Date::parse_formatted("12/02/2012", "%d/%m/%Y").unwrap(),
        Date::new(12, Month::February, 2012).unwrap()
    );
    assert_eq!(
        Date::parse_formatted("20011002", "%Y%m%d").unwrap(),
        Date::new(2, Month::October, 2001).unwrap()
    );
}

#[test]
fn can_hash() {
    let start_date = Date::new(1, Month::January, 2020).unwrap();
    let nb_tests: SerialNumber = 500;

    for i in 0..nb_tests {
        for j in 0..nb_tests {
            let lhs = start_date + i;
            let rhs = start_date + j;
            if lhs == rhs {
                assert_eq!(hash_of(&lhs), hash_of(&rhs));
            } else {
                assert_ne!(hash_of(&lhs), hash_of(&rhs));
            }
        }
    }

    let mut set = HashSet::new();
    set.insert(start_date);
    assert!(set.contains(&start_date));
}

#[test]
fn optional_null_date_hash() {
    let null_date: Option<Date> = None;
    let _ = hash_of(&null_date);
    assert!(null_date.is_none());
}

#[test]
fn todays_date() {
    let mut today = Date::todays_date();
    let mut expected = Date::try_from(Local::now().date_naive()).unwrap();
    if today != expected {
        today = Date::todays_date();
        expected = Date::try_from(Local::now().date_naive()).unwrap();
    }
    assert_eq!(today, expected);
}

#[test]
fn date_serial_system_switch() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<DateSerialSystem>();

    // Default remains Excel1900.
    assert_eq!(DateSerialSystem::default(), DateSerialSystem::Excel1900);

    // 1900 leap-year behavior differs by system; 1901..=2200 match.
    assert!(Date::is_leap(1900).unwrap());
    assert!(Date::is_leap_in(1900, DateSerialSystem::Excel1900).unwrap());
    assert!(!Date::is_leap_in(1900, DateSerialSystem::Gregorian1900).unwrap());
    for y in [1901, 1904, 2000, 2100, 2200] {
        assert_eq!(
            Date::is_leap_in(y, DateSerialSystem::Excel1900).unwrap(),
            Date::is_leap_in(y, DateSerialSystem::Gregorian1900).unwrap()
        );
    }

    // Min/max and mid-range serial numbers shift by exactly -1 in Gregorian1900.
    let min = Date::min_date();
    let max = Date::max_date();
    assert_eq!(min.serial_number(), 367);
    assert_eq!(min.serial_number_in(DateSerialSystem::Excel1900), 367);
    assert_eq!(min.serial_number_in(DateSerialSystem::Gregorian1900), 366);
    assert_eq!(max.serial_number(), 109_574);
    assert_eq!(
        max.serial_number_in(DateSerialSystem::Gregorian1900),
        109_573
    );

    // Round-trip under both systems and weekday invariance.
    let d = Date::new(15, Month::March, 2024).unwrap();
    let excel_s = d.serial_number_in(DateSerialSystem::Excel1900);
    let greg_s = d.serial_number_in(DateSerialSystem::Gregorian1900);
    assert_eq!(excel_s - 1, greg_s);
    assert_eq!(
        Date::from_serial_in(excel_s, DateSerialSystem::Excel1900).unwrap(),
        d
    );
    assert_eq!(
        Date::from_serial_in(greg_s, DateSerialSystem::Gregorian1900).unwrap(),
        d
    );
    assert_eq!(
        Date::from_serial_in(greg_s, DateSerialSystem::Gregorian1900)
            .unwrap()
            .weekday(),
        d.weekday()
    );

    // Bounds enforced per system.
    assert!(Date::from_serial_in(366, DateSerialSystem::Excel1900).is_err());
    assert!(Date::from_serial_in(365, DateSerialSystem::Gregorian1900).is_err());
    assert!(Date::from_serial_in(109_574, DateSerialSystem::Gregorian1900).is_err());
}
