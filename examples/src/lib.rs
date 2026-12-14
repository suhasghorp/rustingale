//! Output helpers shared by the example programs.

use std::fmt;

use rustingale::{Rate, Real};

/// Shows a rate or volatility as C++'s `io::rate` does: `3.000000 %`, or
/// with the precision asked for. A width applies to the number alone.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Percent(pub Rate);

impl fmt::Display for Percent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let width = f.width().unwrap_or(0);
        let precision = f.precision().unwrap_or(6);
        write!(f, "{:>width$.precision$} %", self.0 * 100.0)
    }
}

/// Shows a number as a C++ stream does by default: six significant digits, or
/// the precision asked for, without trailing zeros, in scientific notation
/// when very small or large.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct General(pub Real);

impl fmt::Display for General {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let precision = f.precision().unwrap_or(6).max(1);
        let digits = i32::try_from(precision).map_err(|_| fmt::Error)?;
        if !self.0.is_finite() || self.0 == 0.0 {
            return write!(f, "{}", self.0);
        }
        let scientific = format!("{:.*e}", precision - 1, self.0);
        let Some((mantissa, exponent)) = scientific.split_once('e') else {
            return f.write_str(&scientific);
        };
        let exponent: i32 = exponent.parse().map_err(|_| fmt::Error)?;
        if (-4..digits).contains(&exponent) {
            let decimals = usize::try_from(digits - 1 - exponent).unwrap_or(0);
            f.write_str(without_trailing_zeros(&format!("{:.decimals$}", self.0)))
        } else {
            let sign = if exponent < 0 { '-' } else { '+' };
            write!(
                f,
                "{}e{sign}{:02}",
                without_trailing_zeros(mantissa),
                exponent.abs()
            )
        }
    }
}

fn without_trailing_zeros(number: &str) -> &str {
    if number.contains('.') {
        number.trim_end_matches('0').trim_end_matches('.')
    } else {
        number
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percent_has_six_decimals_by_default() {
        assert_eq!(Percent(0.03).to_string(), "3.000000 %");
        assert_eq!(format!("{:6.2}", Percent(0.03)), "  3.00 %");
    }

    #[test]
    fn general_takes_a_number_of_digits() {
        assert_eq!(format!("{:.5}", General(14.13249)), "14.132");
        assert_eq!(format!("{:.5}", General(0.0094549)), "0.0094549");
    }

    #[test]
    fn general_matches_cpp_stream_output() {
        // printed by std::cout << x
        for (x, expected) in [
            (0.0, "0"),
            (100.0, "100"),
            (91.5745, "91.5745"),
            (3.311_111_1, "3.31111"),
            (999_999.5, "1e+06"),
            (123_456.0, "123456"),
            (-2.641_57e-5, "-2.64157e-05"),
            (-1.2776e-13, "-1.2776e-13"),
            (0.000_123_456_7, "0.000123457"),
        ] {
            assert_eq!(General(x).to_string(), expected);
        }
    }
}
