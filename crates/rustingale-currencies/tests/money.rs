//! Integration tests ported from `reference/QuantLib/test-suite/money.cpp`.

use rustingale_currencies::{
    ConversionType, Currency, EURCurrency, ExchangeRate, ExchangeRateManager, GBPCurrency, Money,
    MoneySettings, USDCurrency, close, close_enough,
};

fn is_same_currency_and_values_are_close(lhs: &Money, rhs: &Money) -> bool {
    lhs.currency() == rhs.currency() && (lhs.value() - rhs.value()).abs() < 0.01
}

fn eur_usd() -> ExchangeRate {
    ExchangeRate::new(EURCurrency, USDCurrency, 1.2042).unwrap()
}

fn eur_gbp() -> ExchangeRate {
    ExchangeRate::new(EURCurrency, GBPCurrency, 0.6612).unwrap()
}

#[test]
fn test_none() {
    let eur = EURCurrency::currency();
    let m1 = 50000.0 * &eur;
    let m2 = 100000.0 * &eur;
    let m3 = 500000.0 * &eur;

    let settings = MoneySettings::no_conversion();
    let rates = ExchangeRateManager::new();

    let t1 = &m1 * 3.0;
    let t2 = 2.5 * &m2;
    let t3 = &m3 / 5.0;
    let ratio = m2.div_with(&m3, &settings, &rates).unwrap();
    let t4 = &m1 * ratio;

    let calculated = t1
        .add_with(&t2, &settings, &rates)
        .unwrap()
        .sub_with(&t3, &settings, &rates)
        .unwrap()
        .add_with(&t4, &settings, &rates)
        .unwrap();

    // Also verify direct same-currency operator overloads
    let op_calc = ((((&m1 * 3.0) + (2.5 * &m2)).unwrap() - (&m3 / 5.0)).unwrap()
        + (&m1 * (&m2 / &m3).unwrap()))
    .unwrap();

    let x = m1.value() * 3.0 + 2.5 * m2.value() - m3.value() / 5.0
        + m1.value() * (m2.value() / m3.value());
    let expected = Money::from_value(x, eur);

    assert!(
        is_same_currency_and_values_are_close(&calculated, &expected),
        "Wrong result:\n    expected:   {expected}\n    calculated: {calculated}"
    );
    assert!(
        is_same_currency_and_values_are_close(&op_calc, &expected),
        "Wrong operator result:\n    expected:   {expected}\n    calculated: {op_calc}"
    );
}

#[test]
fn test_base_currency() {
    let gbp_ccy = GBPCurrency::currency();
    let eur_ccy = EURCurrency::currency();
    let usd_ccy = USDCurrency::currency();

    let gbp = 50000.0 * gbp_ccy;
    let eur = 100000.0 * &eur_ccy;
    let usd = 500000.0 * usd_ccy;

    let mut rates = ExchangeRateManager::new();
    let rate_eur_usd = eur_usd();
    let rate_eur_gbp = eur_gbp();
    rates.add(rate_eur_usd.clone()).unwrap();
    rates.add(rate_eur_gbp.clone()).unwrap();

    let gbp_to_eur = |v: f64| v / rate_eur_gbp.rate().unwrap();
    let usd_to_eur = |v: f64| v / rate_eur_usd.rate().unwrap();

    let settings = MoneySettings::with_base_currency(eur_ccy.clone());

    let ratio = eur.div_with(&usd, &settings, &rates).unwrap();
    let calculated = (&gbp * 3.0)
        .add_with(&(2.5 * &eur), &settings, &rates)
        .unwrap()
        .sub_with(&(&usd / 5.0), &settings, &rates)
        .unwrap()
        .add_with(&(&gbp * ratio), &settings, &rates)
        .unwrap();

    let x = gbp_to_eur(gbp.value()) * 3.0 + 2.5 * eur.value() - usd_to_eur(usd.value()) / 5.0
        + gbp_to_eur(gbp.value()) * eur.value() / usd_to_eur(usd.value());
    let expected = Money::from_value(x, eur_ccy);

    assert!(
        is_same_currency_and_values_are_close(&calculated, &expected),
        "Wrong result:\n    expected:   {expected}\n    calculated: {calculated}"
    );
}

#[test]
fn test_automated() {
    let gbp_ccy = GBPCurrency::currency();
    let eur_ccy = EURCurrency::currency();
    let usd_ccy = USDCurrency::currency();

    let gbp = 50000.0 * &gbp_ccy;
    let eur = 100000.0 * eur_ccy;
    let usd = 500000.0 * usd_ccy;

    let mut rates = ExchangeRateManager::new();
    let rate_eur_usd = eur_usd();
    let rate_eur_gbp = eur_gbp();
    rates.add(rate_eur_usd.clone()).unwrap();
    rates.add(rate_eur_gbp.clone()).unwrap();

    let eur_to_gbp = |v: f64| v * rate_eur_gbp.rate().unwrap();
    let usd_to_eur = |v: f64| v / rate_eur_usd.rate().unwrap();
    let usd_to_gbp = |v: f64| v * rate_eur_gbp.rate().unwrap() / rate_eur_usd.rate().unwrap();

    let settings = MoneySettings::automated();

    let ratio = eur.div_with(&usd, &settings, &rates).unwrap();
    let calculated = (&gbp * 3.0)
        .add_with(&(2.5 * &eur), &settings, &rates)
        .unwrap()
        .sub_with(&(&usd / 5.0), &settings, &rates)
        .unwrap()
        .add_with(&(&gbp * ratio), &settings, &rates)
        .unwrap();

    let x = gbp.value() * 3.0 + 2.5 * eur_to_gbp(eur.value()) - usd_to_gbp(usd.value()) / 5.0
        + gbp.value() * eur.value() / usd_to_eur(usd.value());
    let expected = Money::from_value(x, gbp_ccy);

    assert!(
        is_same_currency_and_values_are_close(&calculated, &expected),
        "Wrong result:\n    expected:   {expected}\n    calculated: {calculated}"
    );
}

fn check_ordering_comparisons(
    conversion_type: ConversionType,
    settings: &MoneySettings,
    rates: &ExchangeRateManager,
    eur: &Currency,
    usd: &Currency,
    rate_eur_usd: f64,
) {
    assert!(
        Money::from_value(123.45, eur.clone())
            .eq_with(&Money::from_value(123.45, eur.clone()), settings, rates)
            .unwrap()
    );
    assert!(
        Money::from_value(1.0, eur.clone())
            .ne_with(&Money::from_value(2.0, eur.clone()), settings, rates)
            .unwrap()
    );
    assert!(
        Money::from_value(1.0, eur.clone())
            .lt_with(&Money::from_value(2.0, eur.clone()), settings, rates)
            .unwrap()
    );
    assert!(
        Money::from_value(1.0, eur.clone())
            .le_with(&Money::from_value(2.0, eur.clone()), settings, rates)
            .unwrap()
    );
    assert!(
        Money::from_value(2.0, eur.clone())
            .le_with(&Money::from_value(2.0, eur.clone()), settings, rates)
            .unwrap()
    );
    assert!(
        Money::from_value(2.0, eur.clone())
            .gt_with(&Money::from_value(1.0, eur.clone()), settings, rates)
            .unwrap()
    );
    assert!(
        Money::from_value(2.0, eur.clone())
            .ge_with(&Money::from_value(1.0, eur.clone()), settings, rates)
            .unwrap()
    );
    assert!(
        Money::from_value(2.0, eur.clone())
            .ge_with(&Money::from_value(2.0, eur.clone()), settings, rates)
            .unwrap()
    );

    if conversion_type != ConversionType::NoConversion {
        assert!(
            Money::from_value(1.0, eur.clone())
                .eq_with(
                    &Money::from_value(rate_eur_usd, usd.clone()),
                    settings,
                    rates
                )
                .unwrap()
        );
        assert!(
            Money::from_value(1.0, eur.clone())
                .ne_with(&Money::from_value(100.0, usd.clone()), settings, rates)
                .unwrap()
        );
        assert!(
            Money::from_value(1.0, eur.clone())
                .lt_with(&Money::from_value(100.0, usd.clone()), settings, rates)
                .unwrap()
        );
        assert!(
            Money::from_value(1.0, eur.clone())
                .le_with(&Money::from_value(100.0, usd.clone()), settings, rates)
                .unwrap()
        );
        assert!(
            Money::from_value(100.0, eur.clone())
                .gt_with(&Money::from_value(1.0, usd.clone()), settings, rates)
                .unwrap()
        );
        assert!(
            Money::from_value(100.0, eur.clone())
                .ge_with(&Money::from_value(1.0, usd.clone()), settings, rates)
                .unwrap()
        );
    }
}

fn check_closeness_comparisons(
    conversion_type: ConversionType,
    settings: &MoneySettings,
    rates: &ExchangeRateManager,
    eur: &Currency,
    usd: &Currency,
    rate_eur_usd: f64,
) {
    assert!(
        Money::from_value(1.0, eur.clone())
            .close_with(&Money::from_value(1.0, eur.clone()), settings, rates)
            .unwrap()
    );
    assert!(
        Money::from_value(1.0 + 1e-15, eur.clone())
            .close_with(&Money::from_value(1.0, eur.clone()), settings, rates)
            .unwrap()
    );
    assert!(
        Money::from_value(1.0, eur.clone())
            .close_enough_with(&Money::from_value(1.0, eur.clone()), settings, rates)
            .unwrap()
    );
    assert!(
        Money::from_value(1.0 + 1e-15, eur.clone())
            .close_enough_with(&Money::from_value(1.0, eur.clone()), settings, rates)
            .unwrap()
    );

    if conversion_type != ConversionType::NoConversion {
        assert!(
            Money::from_value(1.0, eur.clone())
                .close_with(
                    &Money::from_value(rate_eur_usd, usd.clone()),
                    settings,
                    rates
                )
                .unwrap()
        );
        assert!(
            Money::from_value(1.0 + 1e-15, eur.clone())
                .close_with(
                    &Money::from_value(rate_eur_usd, usd.clone()),
                    settings,
                    rates
                )
                .unwrap()
        );
        assert!(
            Money::from_value(1.0, eur.clone())
                .close_enough_with(
                    &Money::from_value(rate_eur_usd, usd.clone()),
                    settings,
                    rates
                )
                .unwrap()
        );
        assert!(
            Money::from_value(1.0 + 1e-15, eur.clone())
                .close_enough_with(
                    &Money::from_value(rate_eur_usd, usd.clone()),
                    settings,
                    rates
                )
                .unwrap()
        );
    }
}

#[test]
fn test_comparisons() {
    let eur = EURCurrency::currency();
    let usd = USDCurrency::currency();
    let rate_eur_usd = eur_usd();
    let rate_eur_gbp = eur_gbp();

    for conversion_type in [
        ConversionType::AutomatedConversion,
        ConversionType::NoConversion,
        ConversionType::BaseCurrencyConversion,
    ] {
        let mut rates = ExchangeRateManager::new();
        rates.add(rate_eur_usd.clone()).unwrap();
        rates.add(rate_eur_gbp.clone()).unwrap();

        let settings = MoneySettings::new(
            conversion_type,
            if conversion_type == ConversionType::BaseCurrencyConversion {
                eur.clone()
            } else {
                Currency::default()
            },
        );

        let r = rate_eur_usd.rate().unwrap();
        check_ordering_comparisons(conversion_type, &settings, &rates, &eur, &usd, r);
        check_closeness_comparisons(conversion_type, &settings, &rates, &eur, &usd, r);
    }
}

#[test]
fn test_money_error_cases_and_formatting() {
    let eur = EURCurrency::currency();
    let usd = USDCurrency::currency();
    let m_eur = Money::new(eur.clone(), 12.345);
    let m_usd = Money::new(usd, 10.0);

    // Rounding uses currency's rounding rule (EUR has ClosestRounding(2))
    let rounded = m_eur.rounded().unwrap();
    assert!((rounded.value() - 12.35).abs() < 1e-12);
    assert_eq!(m_eur.to_string(), "12.35 EUR");

    // Empty currency rounding fails gracefully
    assert!(Money::default().rounded().is_err());

    // NoConversion rejects currency mismatches
    let rates = ExchangeRateManager::new();
    let no_conv = MoneySettings::no_conversion();
    assert!((&m_eur + &m_usd).is_err());
    assert!((&m_eur - &m_usd).is_err());
    assert!((&m_eur / &m_usd).is_err());
    assert!(m_eur.eq_with(&m_usd, &no_conv, &rates).is_err());
    assert!(close(&m_eur, &m_usd).is_err());
    assert!(close_enough(&m_eur, &m_usd).is_err());

    // BaseCurrencyConversion without base currency returns Err
    let missing_base =
        MoneySettings::new(ConversionType::BaseCurrencyConversion, Currency::default());
    assert!(m_eur.add_with(&m_usd, &missing_base, &rates).is_err());
}
