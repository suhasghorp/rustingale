//! Integration tests ported from `reference/QuantLib/test-suite/currency.cpp`
//! plus Rust-specific currency specification and thread-safety checks.

use rustingale_core::Rounding;
use rustingale_currencies::africa::{
    AOACurrency, BWPCurrency, EGPCurrency, ETBCurrency, GHSCurrency, KESCurrency, MADCurrency,
    MURCurrency, NGNCurrency, TNDCurrency, UGXCurrency, XOFCurrency, ZARCurrency, ZMWCurrency,
};
use rustingale_currencies::america::{
    ARSCurrency, BRLCurrency, CADCurrency, CLFCurrency, CLPCurrency, COPCurrency, COUCurrency,
    MXNCurrency, MXVCurrency, PEHCurrency, PEICurrency, PENCurrency, TTDCurrency, USDCurrency,
    UYUCurrency, VEBCurrency,
};
use rustingale_currencies::asia::{
    AEDCurrency, BDTCurrency, BHDCurrency, CNHCurrency, CNYCurrency, HKDCurrency, IDRCurrency,
    ILSCurrency, INRCurrency, IQDCurrency, IRRCurrency, JODCurrency, JPYCurrency, KRWCurrency,
    KWDCurrency, KZTCurrency, LKRCurrency, MYRCurrency, NPRCurrency, OMRCurrency, PHPCurrency,
    PKRCurrency, QARCurrency, SARCurrency, SGDCurrency, THBCurrency, TWDCurrency, UZSCurrency,
    VNDCurrency,
};
use rustingale_currencies::crypto::{
    BCHCurrency, BTCCurrency, DASHCurrency, ETCCurrency, ETHCurrency, LTCCurrency, XRPCurrency,
    ZECCurrency,
};
use rustingale_currencies::europe::{
    ATSCurrency, BEFCurrency, BGLCurrency, BGNCurrency, BYRCurrency, CHFCurrency, CYPCurrency,
    CZKCurrency, DEMCurrency, DKKCurrency, EEKCurrency, ESPCurrency, EURCurrency, FIMCurrency,
    FRFCurrency, GBPCurrency, GELCurrency, GRDCurrency, HRKCurrency, HUFCurrency, IEPCurrency,
    ISKCurrency, ITLCurrency, LTLCurrency, LUFCurrency, LVLCurrency, MKDCurrency, MTLCurrency,
    NLGCurrency, NOKCurrency, PLNCurrency, PTECurrency, ROLCurrency, RONCurrency, RSDCurrency,
    RUBCurrency, SEKCurrency, SITCurrency, SKKCurrency, TRLCurrency, TRYCurrency, UAHCurrency,
};
use rustingale_currencies::oceania::{AUDCurrency, NZDCurrency};
use rustingale_currencies::{
    ConversionType, Currency, ExchangeRate, ExchangeRateManager, ExchangeRateType, Money,
    MoneySettings,
};
use std::collections::HashSet;

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn test_public_types_are_send_sync() {
    assert_send_sync::<Currency>();
    assert_send_sync::<Money>();
    assert_send_sync::<MoneySettings>();
    assert_send_sync::<ConversionType>();
    assert_send_sync::<ExchangeRate>();
    assert_send_sync::<ExchangeRateType>();
    assert_send_sync::<ExchangeRateManager>();
    assert_send_sync::<USDCurrency>();
    assert_send_sync::<EURCurrency>();
}

#[test]
fn test_bespoke_constructor() {
    let name = "Some Currency";
    let code = "CCY";
    let symbol = "#";

    let custom_ccy = Currency::new(name, code, 100, symbol, "", 100, Rounding::none());

    assert!(!custom_ccy.empty(), "Failed to create bespoke currency.");
    assert_eq!(custom_ccy.name().unwrap(), name);
    assert_eq!(custom_ccy.code().unwrap(), code);
    assert_eq!(custom_ccy.numeric_code().unwrap(), 100);
    assert_eq!(custom_ccy.symbol().unwrap(), symbol);
    assert_eq!(custom_ccy.fraction_symbol().unwrap(), "");
    assert_eq!(custom_ccy.fractions_per_unit().unwrap(), 100);
    assert_eq!(custom_ccy.rounding().unwrap(), Rounding::none());
    assert!(custom_ccy.triangulation_currency().unwrap().empty());
    assert!(custom_ccy.minor_unit_codes().unwrap().is_empty());
}

#[test]
fn test_empty_currency_errors_and_display() {
    let empty = Currency::default();
    assert!(empty.empty());
    assert!(empty.is_empty());
    assert_eq!(empty.to_string(), "null currency");
    assert_eq!(empty, Currency::empty_currency());

    assert!(empty.name().is_err());
    assert!(empty.code().is_err());
    assert!(empty.numeric_code().is_err());
    assert!(empty.symbol().is_err());
    assert!(empty.fraction_symbol().is_err());
    assert!(empty.fractions_per_unit().is_err());
    assert!(empty.rounding().is_err());
    assert!(empty.triangulation_currency().is_err());
    assert!(empty.minor_unit_codes().is_err());
}

#[test]
fn test_currency_equality_hash_and_minor_units() {
    let usd1 = USDCurrency::new();
    let usd2 = Currency::from(USDCurrency);
    let custom_usd = Currency::new("Other USD name", "USD", 840, "$", "", 100, Rounding::none());
    let eur = EURCurrency::currency();

    assert_eq!(usd1, usd2);
    assert_eq!(usd1, custom_usd);
    assert_ne!(usd1, eur);
    assert_ne!(usd1, Currency::default());
    assert_eq!(usd1.to_string(), "USD");

    let mut set = HashSet::new();
    set.insert(usd1.clone());
    assert!(set.contains(&custom_usd));
    assert!(!set.contains(&eur));

    let gbp_with_minor = GBPCurrency::currency().with_minor_unit_codes(["GBp", "GBX"]);
    let minor = gbp_with_minor.minor_unit_codes().unwrap();
    assert!(minor.contains("GBp"));
    assert!(minor.contains("GBX"));
}

fn collect_africa_and_america_currencies() -> Vec<(&'static str, Currency)> {
    vec![
        // Africa (14)
        ("AOA", AOACurrency::new()),
        ("BWP", BWPCurrency::new()),
        ("EGP", EGPCurrency::new()),
        ("ETB", ETBCurrency::new()),
        ("GHS", GHSCurrency::new()),
        ("KES", KESCurrency::new()),
        ("MAD", MADCurrency::new()),
        ("MUR", MURCurrency::new()),
        ("NGN", NGNCurrency::new()),
        ("TND", TNDCurrency::new()),
        ("UGX", UGXCurrency::new()),
        ("XOF", XOFCurrency::new()),
        ("ZAR", ZARCurrency::new()),
        ("ZMW", ZMWCurrency::new()),
        // America (16)
        ("ARS", ARSCurrency::new()),
        ("BRL", BRLCurrency::new()),
        ("CAD", CADCurrency::new()),
        ("CLP", CLPCurrency::new()),
        ("COP", COPCurrency::new()),
        ("MXN", MXNCurrency::new()),
        ("PEN", PENCurrency::new()),
        ("PEI", PEICurrency::new()),
        ("PEH", PEHCurrency::new()),
        ("TTD", TTDCurrency::new()),
        ("USD", USDCurrency::new()),
        ("VEB", VEBCurrency::new()),
        ("MXV", MXVCurrency::new()),
        ("COU", COUCurrency::new()),
        ("CLF", CLFCurrency::new()),
        ("UYU", UYUCurrency::new()),
    ]
}

fn collect_asia_crypto_oceania_currencies() -> Vec<(&'static str, Currency)> {
    vec![
        // Asia (29)
        ("BDT", BDTCurrency::new()),
        ("CNY", CNYCurrency::new()),
        ("HKD", HKDCurrency::new()),
        ("IDR", IDRCurrency::new()),
        ("ILS", ILSCurrency::new()),
        ("INR", INRCurrency::new()),
        ("IQD", IQDCurrency::new()),
        ("IRR", IRRCurrency::new()),
        ("JPY", JPYCurrency::new()),
        ("KRW", KRWCurrency::new()),
        ("KWD", KWDCurrency::new()),
        ("KZT", KZTCurrency::new()),
        ("MYR", MYRCurrency::new()),
        ("NPR", NPRCurrency::new()),
        ("PKR", PKRCurrency::new()),
        ("SAR", SARCurrency::new()),
        ("SGD", SGDCurrency::new()),
        ("THB", THBCurrency::new()),
        ("TWD", TWDCurrency::new()),
        ("VND", VNDCurrency::new()),
        ("QAR", QARCurrency::new()),
        ("BHD", BHDCurrency::new()),
        ("OMR", OMRCurrency::new()),
        ("JOD", JODCurrency::new()),
        ("AED", AEDCurrency::new()),
        ("PHP", PHPCurrency::new()),
        ("CNH", CNHCurrency::new()),
        ("LKR", LKRCurrency::new()),
        ("UZS", UZSCurrency::new()),
        // Crypto (8)
        ("BTC", BTCCurrency::new()),
        ("ETH", ETHCurrency::new()),
        ("ETC", ETCCurrency::new()),
        ("BCH", BCHCurrency::new()),
        ("XRP", XRPCurrency::new()),
        ("LTC", LTCCurrency::new()),
        ("DASH", DASHCurrency::new()),
        ("ZEC", ZECCurrency::new()),
        // Oceania (2)
        ("AUD", AUDCurrency::new()),
        ("NZD", NZDCurrency::new()),
    ]
}

fn collect_europe_currencies() -> Vec<(&'static str, Currency)> {
    vec![
        // Europe (42)
        ("BGL", BGLCurrency::new()),
        ("BGN", BGNCurrency::new()),
        ("BYR", BYRCurrency::new()),
        ("CHF", CHFCurrency::new()),
        ("CYP", CYPCurrency::new()),
        ("CZK", CZKCurrency::new()),
        ("DKK", DKKCurrency::new()),
        ("EEK", EEKCurrency::new()),
        ("EUR", EURCurrency::new()),
        ("GBP", GBPCurrency::new()),
        ("GEL", GELCurrency::new()),
        ("HUF", HUFCurrency::new()),
        ("ISK", ISKCurrency::new()),
        ("LTL", LTLCurrency::new()),
        ("LVL", LVLCurrency::new()),
        ("MKD", MKDCurrency::new()),
        ("NOK", NOKCurrency::new()),
        ("PLN", PLNCurrency::new()),
        ("ROL", ROLCurrency::new()),
        ("RON", RONCurrency::new()),
        ("RSD", RSDCurrency::new()),
        ("RUB", RUBCurrency::new()),
        ("SEK", SEKCurrency::new()),
        ("SIT", SITCurrency::new()),
        ("TRL", TRLCurrency::new()),
        ("TRY", TRYCurrency::new()),
        ("UAH", UAHCurrency::new()),
        ("ATS", ATSCurrency::new()),
        ("BEF", BEFCurrency::new()),
        ("DEM", DEMCurrency::new()),
        ("ESP", ESPCurrency::new()),
        ("FIM", FIMCurrency::new()),
        ("FRF", FRFCurrency::new()),
        ("GRD", GRDCurrency::new()),
        ("HRK", HRKCurrency::new()),
        ("IEP", IEPCurrency::new()),
        ("ITL", ITLCurrency::new()),
        ("LUF", LUFCurrency::new()),
        ("MTL", MTLCurrency::new()),
        ("NLG", NLGCurrency::new()),
        ("PTE", PTECurrency::new()),
        ("SKK", SKKCurrency::new()),
    ]
}

#[test]
fn test_all_111_built_in_currencies() {
    let mut all = collect_africa_and_america_currencies();
    all.extend(collect_asia_crypto_oceania_currencies());
    all.extend(collect_europe_currencies());

    assert_eq!(all.len(), 111);
    for (expected_code, ccy) in &all {
        assert!(!ccy.empty());
        assert_eq!(ccy.code().unwrap(), *expected_code);
        assert_ne!(ccy.name().unwrap(), "");
    }

    let eur = EURCurrency::currency();
    assert_eq!(eur.rounding().unwrap(), Rounding::closest(2));
    assert_eq!(USDCurrency::currency().fraction_symbol().unwrap(), "¢");
    assert_eq!(JPYCurrency::currency().symbol().unwrap(), "¥");
    assert_eq!(GBPCurrency::currency().symbol().unwrap(), "£");
    assert_eq!(CYPCurrency::currency().symbol().unwrap(), "£C");

    for legacy in [
        ATSCurrency::currency(),
        BEFCurrency::currency(),
        DEMCurrency::currency(),
        ESPCurrency::currency(),
        FIMCurrency::currency(),
        FRFCurrency::currency(),
        GRDCurrency::currency(),
        IEPCurrency::currency(),
        ITLCurrency::currency(),
        LUFCurrency::currency(),
        NLGCurrency::currency(),
        PTECurrency::currency(),
    ] {
        assert_eq!(*legacy.triangulation_currency().unwrap(), eur);
    }
}

#[cfg(feature = "serde")]
fn assert_serde<T: serde::Serialize + serde::de::DeserializeOwned>() {}

#[cfg(feature = "serde")]
#[test]
fn test_currency_serde_traits() {
    use rustingale_currencies::ExchangeRateEntry;

    assert_serde::<Currency>();
    assert_serde::<Money>();
    assert_serde::<MoneySettings>();
    assert_serde::<ConversionType>();
    assert_serde::<ExchangeRate>();
    assert_serde::<ExchangeRateType>();
    assert_serde::<ExchangeRateEntry>();
    assert_serde::<ExchangeRateManager>();
}
