//! The kinds of interest-rate futures (`ql/instruments/futures.{hpp,cpp}`).

/// The calendar rule a futures contract's dates follow
/// (`Type` of `QuantLib::Futures`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FuturesType {
    /// Chicago Mercantile Exchange: the third Wednesday of the month.
    #[default]
    Imm,
    /// Australian Securities Exchange: the second Friday of the month.
    Asx,
    /// Any other rule.
    Custom,
}

impl std::fmt::Display for FuturesType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Imm => "IMM",
            Self::Asx => "ASX",
            Self::Custom => "Custom",
        })
    }
}
