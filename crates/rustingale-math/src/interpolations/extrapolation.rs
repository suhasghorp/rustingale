//! Extrapolation control trait matching `ql/math/interpolations/extrapolation.hpp`.

/// Base trait for classes that can enable or disable extrapolation (`QuantLib::Extrapolator`).
pub trait Extrapolator: Send + Sync {
    /// Enables extrapolation in subsequent evaluation calls.
    fn enable_extrapolation(&mut self);

    /// Disables extrapolation in subsequent evaluation calls.
    fn disable_extrapolation(&mut self);

    /// Sets whether extrapolation is enabled in subsequent evaluation calls.
    fn set_extrapolation(&mut self, allow: bool) {
        if allow {
            self.enable_extrapolation();
        } else {
            self.disable_extrapolation();
        }
    }

    /// Returns `true` if extrapolation is currently enabled.
    fn allows_extrapolation(&self) -> bool;
}
