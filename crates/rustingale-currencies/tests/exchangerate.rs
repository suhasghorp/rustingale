//! Integration tests ported from `reference/QuantLib/test-suite/exchangerate.cpp`.

use rustingale_core::Rounding;
use rustingale_currencies::{
    BTCCurrency, CHFCurrency, CNHCurrency, CNYCurrency, Currency, EURCurrency, ExchangeRate,
    ExchangeRateManager, ExchangeRateType, GBPCurrency, ITLCurrency, JPYCurrency, Money,
    SEKCurrency, USDCurrency, close,
};
use rustingale_time::{Date, Month};

#[test]
fn test_direct() {
    let eur = EURCurrency::currency();
    let usd = USDCurrency::currency();

    let eur_usd = ExchangeRate::new(eur.clone(), usd.clone(), 1.2042).unwrap();

    let m1 = 50000.0 * &eur;
    let m2 = 100000.0 * &usd;

    let calculated = eur_usd.exchange(&m1).unwrap();
    let expected = Money::from_value(m1.value() * eur_usd.rate().unwrap(), usd);
    assert!(
        close(&calculated, &expected).unwrap(),
        "Wrong result:\n    expected:   {expected}\n    calculated: {calculated}"
    );

    let calculated = eur_usd.exchange(&m2).unwrap();
    let expected = Money::from_value(m2.value() / eur_usd.rate().unwrap(), eur);
    assert!(
        close(&calculated, &expected).unwrap(),
        "Wrong result:\n    expected:   {expected}\n    calculated: {calculated}"
    );
}

#[test]
fn test_derived() {
    let eur = EURCurrency::currency();
    let usd = USDCurrency::currency();
    let gbp = GBPCurrency::currency();

    let eur_usd = ExchangeRate::new(eur.clone(), usd.clone(), 1.2042).unwrap();
    let eur_gbp = ExchangeRate::new(eur, gbp.clone(), 0.6612).unwrap();

    let derived = ExchangeRate::chain(&eur_usd, &eur_gbp).unwrap();
    assert_eq!(derived.rate_type(), ExchangeRateType::Derived);

    let m1 = 50000.0 * &gbp;
    let m2 = 100000.0 * &usd;

    let calculated = derived.exchange(&m1).unwrap();
    let expected = Money::from_value(
        m1.value() * eur_usd.rate().unwrap() / eur_gbp.rate().unwrap(),
        usd,
    );
    assert!(
        close(&calculated, &expected).unwrap(),
        "Wrong result:\n    expected:   {expected}\n    calculated: {calculated}"
    );

    let calculated = derived.exchange(&m2).unwrap();
    let expected = Money::from_value(
        m2.value() * eur_gbp.rate().unwrap() / eur_usd.rate().unwrap(),
        gbp,
    );
    assert!(
        close(&calculated, &expected).unwrap(),
        "Wrong result:\n    expected:   {expected}\n    calculated: {calculated}"
    );
}

#[test]
fn test_direct_lookup() {
    let mut rate_manager = ExchangeRateManager::new();

    let eur = EURCurrency::currency();
    let usd = USDCurrency::currency();

    let eur_usd1 = ExchangeRate::new(eur.clone(), usd.clone(), 1.1983).unwrap();
    let eur_usd2 = ExchangeRate::new(usd.clone(), eur.clone(), 1.0 / 1.2042).unwrap();

    let d1 = Date::new(4, Month::August, 2004).unwrap();
    let d2 = Date::new(5, Month::August, 2004).unwrap();

    rate_manager.add_from(eur_usd1.clone(), d1).unwrap();
    rate_manager.add_from(eur_usd2.clone(), d2).unwrap();

    let m1 = 50000.0 * &eur;
    let m2 = 100000.0 * &usd;

    let eur_usd = rate_manager
        .lookup(eur.clone(), usd.clone(), Some(d1), ExchangeRateType::Direct)
        .unwrap();
    let calculated = eur_usd.exchange(&m1).unwrap();
    let expected = Money::from_value(m1.value() * eur_usd1.rate().unwrap(), usd.clone());
    assert!(
        close(&calculated, &expected).unwrap(),
        "Wrong result:\n    expected:   {expected}\n    calculated: {calculated}"
    );

    let eur_usd = rate_manager
        .lookup(eur.clone(), usd.clone(), Some(d2), ExchangeRateType::Direct)
        .unwrap();
    let calculated = eur_usd.exchange(&m1).unwrap();
    let expected = Money::from_value(m1.value() / eur_usd2.rate().unwrap(), usd.clone());
    assert!(
        close(&calculated, &expected).unwrap(),
        "Wrong result:\n    expected:   {expected}\n    calculated: {calculated}"
    );

    let usd_eur = rate_manager
        .lookup(usd.clone(), eur.clone(), Some(d1), ExchangeRateType::Direct)
        .unwrap();
    let calculated = usd_eur.exchange(&m2).unwrap();
    let expected = Money::from_value(m2.value() / eur_usd1.rate().unwrap(), eur.clone());
    assert!(
        close(&calculated, &expected).unwrap(),
        "Wrong result:\n    expected:   {expected}\n    calculated: {calculated}"
    );

    let usd_eur = rate_manager
        .lookup(usd, eur.clone(), Some(d2), ExchangeRateType::Direct)
        .unwrap();
    let calculated = usd_eur.exchange(&m2).unwrap();
    let expected = Money::from_value(m2.value() * eur_usd2.rate().unwrap(), eur);
    assert!(
        close(&calculated, &expected).unwrap(),
        "Wrong result:\n    expected:   {expected}\n    calculated: {calculated}"
    );
}

#[test]
fn test_triangulated_lookup() {
    let mut rate_manager = ExchangeRateManager::new();

    let eur = EURCurrency::currency();
    let usd = USDCurrency::currency();
    let itl = ITLCurrency::currency();

    let eur_usd1 = ExchangeRate::new(eur.clone(), usd.clone(), 1.1983).unwrap();
    let eur_usd2 = ExchangeRate::new(eur, usd.clone(), 1.2042).unwrap();

    let d1 = Date::new(4, Month::August, 2004).unwrap();
    let d2 = Date::new(5, Month::August, 2004).unwrap();

    rate_manager.add_from(eur_usd1.clone(), d1).unwrap();
    rate_manager.add_from(eur_usd2.clone(), d2).unwrap();

    let m1 = 50_000_000.0 * &itl;
    let m2 = 100_000.0 * &usd;

    let itl_usd = rate_manager
        .lookup(
            itl.clone(),
            usd.clone(),
            Some(d1),
            ExchangeRateType::Derived,
        )
        .unwrap();
    let calculated = itl_usd.exchange(&m1).unwrap();
    let expected = Money::from_value(m1.value() * eur_usd1.rate().unwrap() / 1936.27, usd.clone());
    assert!(
        close(&calculated, &expected).unwrap(),
        "Wrong result:\n    expected:   {expected}\n    calculated: {calculated}"
    );

    let itl_usd = rate_manager
        .lookup(
            itl.clone(),
            usd.clone(),
            Some(d2),
            ExchangeRateType::Derived,
        )
        .unwrap();
    let calculated = itl_usd.exchange(&m1).unwrap();
    let expected = Money::from_value(m1.value() * eur_usd2.rate().unwrap() / 1936.27, usd.clone());
    assert!(
        close(&calculated, &expected).unwrap(),
        "Wrong result:\n    expected:   {expected}\n    calculated: {calculated}"
    );

    let usd_itl = rate_manager
        .lookup(
            usd.clone(),
            itl.clone(),
            Some(d1),
            ExchangeRateType::Derived,
        )
        .unwrap();
    let calculated = usd_itl.exchange(&m2).unwrap();
    let expected = Money::from_value(m2.value() * 1936.27 / eur_usd1.rate().unwrap(), itl.clone());
    assert!(
        close(&calculated, &expected).unwrap(),
        "Wrong result:\n    expected:   {expected}\n    calculated: {calculated}"
    );

    let usd_itl = rate_manager
        .lookup(usd, itl.clone(), Some(d2), ExchangeRateType::Derived)
        .unwrap();
    let calculated = usd_itl.exchange(&m2).unwrap();
    let expected = Money::from_value(m2.value() * 1936.27 / eur_usd2.rate().unwrap(), itl);
    assert!(
        close(&calculated, &expected).unwrap(),
        "Wrong result:\n    expected:   {expected}\n    calculated: {calculated}"
    );
}

struct SmartLookupRates {
    eur_usd1: ExchangeRate,
    eur_usd2: ExchangeRate,
    eur_gbp1: ExchangeRate,
    eur_gbp2: ExchangeRate,
    usd_chf1: ExchangeRate,
    usd_chf2: ExchangeRate,
    chf_sek1: ExchangeRate,
    chf_sek2: ExchangeRate,
    jpy_sek1: ExchangeRate,
    jpy_sek2: ExchangeRate,
}

fn setup_smart_lookup_manager(d1: Date, d2: Date) -> (ExchangeRateManager, SmartLookupRates) {
    let eur = EURCurrency::currency();
    let usd = USDCurrency::currency();
    let gbp = GBPCurrency::currency();
    let chf = CHFCurrency::currency();
    let sek = SEKCurrency::currency();
    let jpy = JPYCurrency::currency();

    let mut rate_manager = ExchangeRateManager::new();

    let rates = SmartLookupRates {
        eur_usd1: ExchangeRate::new(eur.clone(), usd.clone(), 1.1983).unwrap(),
        eur_usd2: ExchangeRate::new(usd.clone(), eur.clone(), 1.0 / 1.2042).unwrap(),
        eur_gbp1: ExchangeRate::new(gbp.clone(), eur.clone(), 1.0 / 0.6596).unwrap(),
        eur_gbp2: ExchangeRate::new(eur, gbp, 0.6612).unwrap(),
        usd_chf1: ExchangeRate::new(usd.clone(), chf.clone(), 1.2847).unwrap(),
        usd_chf2: ExchangeRate::new(chf.clone(), usd, 1.0 / 1.2774).unwrap(),
        chf_sek1: ExchangeRate::new(sek.clone(), chf.clone(), 0.1674).unwrap(),
        chf_sek2: ExchangeRate::new(chf, sek.clone(), 1.0 / 0.1677).unwrap(),
        jpy_sek1: ExchangeRate::new(sek.clone(), jpy.clone(), 14.5450).unwrap(),
        jpy_sek2: ExchangeRate::new(jpy, sek, 1.0 / 14.6110).unwrap(),
    };

    for (rate, date) in [
        (&rates.eur_usd1, d1),
        (&rates.eur_usd2, d2),
        (&rates.eur_gbp1, d1),
        (&rates.eur_gbp2, d2),
        (&rates.usd_chf1, d1),
        (&rates.usd_chf2, d2),
        (&rates.chf_sek1, d1),
        (&rates.chf_sek2, d2),
        (&rates.jpy_sek1, d1),
        (&rates.jpy_sek2, d2),
    ] {
        rate_manager.add_from(rate.clone(), date).unwrap();
    }

    (rate_manager, rates)
}

fn assert_smart_rate(
    rate_manager: &ExchangeRateManager,
    from: &rustingale_currencies::Currency,
    to: &rustingale_currencies::Currency,
    date: Date,
    amount: &Money,
    expected_value: f64,
) {
    let rate = rate_manager
        .lookup(
            from.clone(),
            to.clone(),
            Some(date),
            ExchangeRateType::Derived,
        )
        .unwrap();
    let expected = Money::from_value(expected_value, to.clone());
    assert!(close(&rate.exchange(amount).unwrap(), &expected).unwrap());
}

#[test]
fn test_smart_lookup() {
    let eur = EURCurrency::currency();
    let usd = USDCurrency::currency();
    let gbp = GBPCurrency::currency();
    let sek = SEKCurrency::currency();
    let jpy = JPYCurrency::currency();

    let d1 = Date::new(4, Month::August, 2004).unwrap();
    let d2 = Date::new(5, Month::August, 2004).unwrap();
    let (rate_manager, r) = setup_smart_lookup_manager(d1, d2);

    let m1 = 100_000.0 * &usd;
    let m2 = 100_000.0 * &eur;
    let m3 = 100_000.0 * &gbp;
    let m5 = 100_000.0 * &sek;
    let m6 = 100_000.0 * &jpy;

    let eur_usd1 = r.eur_usd1.rate().unwrap();
    let eur_usd2 = r.eur_usd2.rate().unwrap();
    let eur_gbp1 = r.eur_gbp1.rate().unwrap();
    let eur_gbp2 = r.eur_gbp2.rate().unwrap();
    let usd_chf1 = r.usd_chf1.rate().unwrap();
    let usd_chf2 = r.usd_chf2.rate().unwrap();
    let chf_sek1 = r.chf_sek1.rate().unwrap();
    let chf_sek2 = r.chf_sek2.rate().unwrap();
    let jpy_sek1 = r.jpy_sek1.rate().unwrap();
    let jpy_sek2 = r.jpy_sek2.rate().unwrap();

    // two-rate chain
    assert_smart_rate(
        &rate_manager,
        &usd,
        &sek,
        d1,
        &m1,
        m1.value() * usd_chf1 / chf_sek1,
    );
    assert_smart_rate(
        &rate_manager,
        &sek,
        &usd,
        d2,
        &m5,
        m5.value() * usd_chf2 / chf_sek2,
    );

    // three-rate chain
    assert_smart_rate(
        &rate_manager,
        &eur,
        &sek,
        d1,
        &m2,
        m2.value() * eur_usd1 * usd_chf1 / chf_sek1,
    );
    assert_smart_rate(
        &rate_manager,
        &sek,
        &eur,
        d2,
        &m5,
        m5.value() * eur_usd2 * usd_chf2 / chf_sek2,
    );

    // four-rate chain
    assert_smart_rate(
        &rate_manager,
        &eur,
        &jpy,
        d1,
        &m2,
        m2.value() * eur_usd1 * usd_chf1 * jpy_sek1 / chf_sek1,
    );
    assert_smart_rate(
        &rate_manager,
        &jpy,
        &eur,
        d2,
        &m6,
        m6.value() * jpy_sek2 * eur_usd2 * usd_chf2 / chf_sek2,
    );

    // five-rate chain
    assert_smart_rate(
        &rate_manager,
        &gbp,
        &jpy,
        d1,
        &m3,
        m3.value() * eur_gbp1 * eur_usd1 * usd_chf1 * jpy_sek1 / chf_sek1,
    );
    assert_smart_rate(
        &rate_manager,
        &jpy,
        &gbp,
        d2,
        &m6,
        m6.value() * jpy_sek2 * eur_usd2 * usd_chf2 * eur_gbp2 / chf_sek2,
    );
}

#[test]
fn test_error_cases_clear_and_crypto_lookup() {
    let eur = EURCurrency::currency();
    let usd = USDCurrency::currency();
    let gbp = GBPCurrency::currency();
    let jpy = JPYCurrency::currency();
    let btc = BTCCurrency::currency();

    // Non-chainable rates return Err
    let eur_usd = ExchangeRate::new(eur.clone(), usd.clone(), 1.2).unwrap();
    let gbp_jpy = ExchangeRate::new(gbp.clone(), jpy, 190.0).unwrap();
    assert!(ExchangeRate::chain(&eur_usd, &gbp_jpy).is_err());

    // Exchange rate applied to unrelated currency returns Err
    assert!(eur_usd.exchange(&(100.0 * &gbp)).is_err());

    // Empty ExchangeRate returns Err on rate() and exchange()
    let empty_rate = ExchangeRate::default();
    assert!(empty_rate.rate().is_err());
    assert!(empty_rate.exchange(&(100.0 * &eur)).is_err());
    assert_eq!(empty_rate.to_string(), "null exchange rate");
    assert_eq!(eur_usd.to_string(), "1 EUR = 1.2 USD");

    // Missing lookup and clear() restoring known rates
    let mut manager = ExchangeRateManager::new();
    let d_before = Date::new(1, Month::December, 1998).unwrap();
    let d_after = Date::new(1, Month::January, 1999).unwrap();
    assert!(
        manager
            .lookup(
                eur.clone(),
                ITLCurrency,
                Some(d_before),
                ExchangeRateType::Direct
            )
            .is_err()
    );
    let eur_itl = manager
        .lookup(
            eur.clone(),
            ITLCurrency,
            Some(d_after),
            ExchangeRateType::Direct,
        )
        .unwrap();
    assert!((eur_itl.rate().unwrap() - 1936.27).abs() < 1e-12);

    // Crypto currency with numeric code >= 10000 works in ExchangeRateManager
    manager
        .add(ExchangeRate::new(btc.clone(), usd.clone(), 50_000.0).unwrap())
        .unwrap();
    let btc_usd = manager.lookup_default(btc.clone(), usd.clone()).unwrap();
    assert!((btc_usd.rate().unwrap() - 50_000.0).abs() < 1e-12);

    // clear() removes user-added rates but preserves known Euro rates
    manager.clear();
    assert!(manager.lookup_default(btc, usd).is_err());
    assert!(
        manager
            .lookup(eur, ITLCurrency, Some(d_after), ExchangeRateType::Direct)
            .is_ok()
    );
}

#[test]
fn test_cny_cnh_lookup_validation_and_cycles() {
    let mut manager = ExchangeRateManager::empty();
    let d1 = Date::new(10, Month::January, 2025).unwrap();
    let d2 = Date::new(12, Month::January, 2025).unwrap();

    // CNY and CNH share ISO numeric code 156; smart_lookup must distinguish both.
    manager
        .add(ExchangeRate::new(USDCurrency, CNYCurrency, 7.25).unwrap())
        .unwrap();
    manager
        .add(ExchangeRate::new(USDCurrency, CNHCurrency, 7.31).unwrap())
        .unwrap();
    manager
        .add(ExchangeRate::new(EURCurrency, USDCurrency, 1.08).unwrap())
        .unwrap();

    let eur_cny = manager
        .lookup(EURCurrency, CNYCurrency, Some(d1), ExchangeRateType::Derived)
        .unwrap();
    let eur_cnh = manager
        .lookup(EURCurrency, CNHCurrency, Some(d1), ExchangeRateType::Derived)
        .unwrap();
    assert!((eur_cny.rate().unwrap() - 1.08 * 7.25).abs() < 1e-12);
    assert!((eur_cnh.rate().unwrap() - 1.08 * 7.31).abs() < 1e-12);

    // Invalid exchange rates rejected
    for bad in [0.0, -1.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(ExchangeRate::new(EURCurrency, USDCurrency, bad).is_err());
    }
    assert!(ExchangeRate::new(Currency::default(), USDCurrency, 1.0).is_err());

    // Inverted date ranges rejected
    let valid = ExchangeRate::new(EURCurrency, USDCurrency, 1.08).unwrap();
    assert!(manager.add_for_range(valid, d2, d1).is_err());

    // Circular triangulation returns an explicit error instead of recursing forever
    let a = Currency::new("Alpha", "AAA", 900, "A", "", 100, Rounding::none());
    let b = Currency::new("Beta", "BBB", 901, "B", "", 100, Rounding::none())
        .with_triangulation_currency(a.clone());
    let a = a.with_triangulation_currency(b.clone());
    let mut tri_mgr = ExchangeRateManager::empty();
    tri_mgr
        .add(ExchangeRate::new(a.clone(), b.clone(), 2.0).unwrap())
        .unwrap();
    assert!(
        tri_mgr
            .lookup(a, USDCurrency, Some(d1), ExchangeRateType::Derived)
            .is_err()
    );
}
