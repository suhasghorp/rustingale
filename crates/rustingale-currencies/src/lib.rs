//! Currencies, cash amounts ([`Money`]), FX conversion ([`ExchangeRate`]),
//! and historical rate lookup ([`ExchangeRateManager`]) for Rustingale.
//!
//! # Examples
//!
//! ```
//! use rustingale_currencies::{
//!     EURCurrency, ExchangeRate, ExchangeRateManager, ExchangeRateType, Money, USDCurrency,
//! };
//!
//! let mut mgr = ExchangeRateManager::new();
//! let fx = ExchangeRate::new(EURCurrency, USDCurrency, 1.10)?;
//! mgr.add(fx)?;
//!
//! let looked_up = mgr.lookup(EURCurrency, USDCurrency, None, ExchangeRateType::Derived)?;
//! let converted = looked_up.exchange(&Money::new(EURCurrency, 100.0))?;
//! assert!((converted.value() - 110.0).abs() < 1e-12);
//! # Ok::<(), rustingale_core::QlError>(())
//! ```

pub mod africa;
pub mod america;
pub mod asia;
pub mod crypto;
pub mod currency;
pub mod europe;
pub mod exchangerate;
pub mod exchangeratemanager;
pub mod money;
pub mod oceania;

pub use africa::{
    AOACurrency, BWPCurrency, EGPCurrency, ETBCurrency, GHSCurrency, KESCurrency, MADCurrency,
    MURCurrency, NGNCurrency, TNDCurrency, UGXCurrency, XOFCurrency, ZARCurrency, ZMWCurrency,
};
pub use america::{
    ARSCurrency, BRLCurrency, CADCurrency, CLFCurrency, CLPCurrency, COPCurrency, COUCurrency,
    MXNCurrency, MXVCurrency, PEHCurrency, PEICurrency, PENCurrency, TTDCurrency, USDCurrency,
    UYUCurrency, VEBCurrency,
};
pub use asia::{
    AEDCurrency, BDTCurrency, BHDCurrency, CNHCurrency, CNYCurrency, HKDCurrency, IDRCurrency,
    ILSCurrency, INRCurrency, IQDCurrency, IRRCurrency, JODCurrency, JPYCurrency, KRWCurrency,
    KWDCurrency, KZTCurrency, LKRCurrency, MYRCurrency, NPRCurrency, OMRCurrency, PHPCurrency,
    PKRCurrency, QARCurrency, SARCurrency, SGDCurrency, THBCurrency, TWDCurrency, UZSCurrency,
    VNDCurrency,
};
pub use crypto::{
    BCHCurrency, BTCCurrency, DASHCurrency, ETCCurrency, ETHCurrency, LTCCurrency, XRPCurrency,
    ZECCurrency,
};
pub use currency::Currency;
pub use europe::{
    ATSCurrency, BEFCurrency, BGLCurrency, BGNCurrency, BYRCurrency, CHFCurrency, CYPCurrency,
    CZKCurrency, DEMCurrency, DKKCurrency, EEKCurrency, ESPCurrency, EURCurrency, FIMCurrency,
    FRFCurrency, GBPCurrency, GELCurrency, GRDCurrency, HRKCurrency, HUFCurrency, IEPCurrency,
    ISKCurrency, ITLCurrency, LTLCurrency, LUFCurrency, LVLCurrency, MKDCurrency, MTLCurrency,
    NLGCurrency, NOKCurrency, PLNCurrency, PTECurrency, ROLCurrency, RONCurrency, RSDCurrency,
    RUBCurrency, SEKCurrency, SITCurrency, SKKCurrency, TRLCurrency, TRYCurrency, UAHCurrency,
};
pub use exchangerate::{ExchangeRate, ExchangeRateType};
pub use exchangeratemanager::{ExchangeRateEntry, ExchangeRateManager};
pub use money::{
    ConversionType, Money, MoneySettings, close, close_enough, close_enough_n, close_n,
};
pub use oceania::{AUDCurrency, NZDCurrency};
