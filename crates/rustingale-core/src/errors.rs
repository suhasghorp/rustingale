//! Error types and `Result` alias for Rustingale.

use thiserror::Error;

/// Unified error type returned by fallible Rustingale operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum QlError {
    /// An argument failed domain or precondition validation.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// One or more input prices are missing, non-positive, or otherwise invalid.
    #[error("invalid price: {0}")]
    InvalidPrice(String),

    /// A market quote has no valid value.
    #[error("invalid quote: {0}")]
    InvalidQuote(String),

    /// An index, date, or numeric value is outside its valid bounds.
    #[error("out of range: {0}")]
    OutOfRange(String),

    /// A numerical solver, optimizer, or bootstrap failed to converge.
    #[error("did not converge: {0}")]
    NotConverged(String),

    /// Required market data, fixing, or schedule input is missing.
    #[error("missing data: {0}")]
    MissingData(String),

    /// An operation is not valid for the given state or configuration.
    #[error("invalid operation: {0}")]
    InvalidOperation(String),
}

/// Convenience result alias using [`QlError`].
pub type Result<T> = std::result::Result<T, QlError>;

/// Return early with `Err(QlError::InvalidArgument(...))` if `$cond` is false.
#[macro_export]
macro_rules! ql_require {
    ($cond:expr, $($arg:tt)+) => {
        if !($cond) {
            return ::core::result::Result::Err(
                $crate::errors::QlError::InvalidArgument(::std::format!($($arg)+)),
            );
        }
    };
}
