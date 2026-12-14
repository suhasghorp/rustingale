//! Runs each program and compares what it prints with the output of the
//! QuantLib 1.44 original in `tests/expected/` (the README says where it isn't).

use std::process::Command;

/// Numbers may differ by one unit in the sixth decimal printed.
const TOLERANCE: f64 = 1.5e-6;

/// Asserts that `program`, run with `arguments`, prints the words of
/// `expected`, ignoring spacing.
fn assert_prints(program: &str, arguments: &[&str], expected: &str) {
    let output = Command::new(program)
        .args(arguments)
        .output()
        .expect("the program starts");
    assert!(
        output.status.success(),
        "{program} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let printed = String::from_utf8(output.stdout).expect("the program prints text");

    let lines = |text: &str| -> Vec<String> {
        text.lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .map(str::to_owned)
            .collect()
    };
    let (printed, expected) = (lines(&printed), lines(expected));
    for (actual, wanted) in printed.iter().zip(&expected) {
        assert!(
            same_words(actual, wanted),
            "printed: {actual}\nexpected: {wanted}"
        );
    }
    assert_eq!(printed.len(), expected.len(), "number of lines");
}

fn same_words(actual: &str, expected: &str) -> bool {
    // `cds` separates columns with semicolons, and `market_models` with commas
    let words = |line: &str| -> Vec<String> {
        line.replace(';', " ; ")
            .replace(',', " , ")
            .split_whitespace()
            .map(str::to_owned)
            .collect()
    };
    let (actual, expected) = (words(actual), words(expected));
    actual.len() == expected.len()
        && actual.iter().zip(&expected).all(|(a, b)| {
            a == b
                || matches!(
                    (a.parse::<f64>(), b.parse::<f64>()),
                    (Ok(a), Ok(b)) if (a - b).abs() <= TOLERANCE
                )
        })
}

#[test]
fn asian_option() {
    assert_prints(
        env!("CARGO_BIN_EXE_asian_option"),
        &[],
        include_str!("expected/asian_option.txt"),
    );
}

#[test]
fn basket_losses() {
    assert_prints(
        env!("CARGO_BIN_EXE_basket_losses"),
        &[],
        include_str!("expected/basket_losses.txt"),
    );
}

#[test]
fn bermudan_swaption() {
    assert_prints(
        env!("CARGO_BIN_EXE_bermudan_swaption"),
        &[],
        include_str!("expected/bermudan_swaption.txt"),
    );
}

#[test]
fn bonds() {
    assert_prints(
        env!("CARGO_BIN_EXE_bonds"),
        &[],
        include_str!("expected/bonds.txt"),
    );
}

#[test]
fn callable_bonds() {
    assert_prints(
        env!("CARGO_BIN_EXE_callable_bonds"),
        &[],
        include_str!("expected/callable_bonds.txt"),
    );
}

#[test]
fn cds() {
    assert_prints(
        env!("CARGO_BIN_EXE_cds"),
        &[],
        include_str!("expected/cds.txt"),
    );
}

#[test]
fn convertible_bonds() {
    // the day the C++ program was run
    assert_prints(
        env!("CARGO_BIN_EXE_convertible_bonds"),
        &["2026-12-12"],
        include_str!("expected/convertible_bonds.txt"),
    );
}

#[test]
fn cvairs() {
    assert_prints(
        env!("CARGO_BIN_EXE_cvairs"),
        &[],
        include_str!("expected/cvairs.txt"),
    );
}

#[test]
fn discrete_hedging() {
    // the C++ program was changed to use the seed 42 instead of a random one
    assert_prints(
        env!("CARGO_BIN_EXE_discrete_hedging"),
        &["42"],
        include_str!("expected/discrete_hedging.txt"),
    );
}

#[test]
fn equity_option() {
    assert_prints(
        env!("CARGO_BIN_EXE_equity_option"),
        &[],
        include_str!("expected/equity_option.txt"),
    );
}

#[test]
fn fitted_bond_curve() {
    // the day the C++ program was run for
    assert_prints(
        env!("CARGO_BIN_EXE_fitted_bond_curve"),
        &["2026-12-14"],
        include_str!("expected/fitted_bond_curve.txt"),
    );
}

#[test]
fn fra() {
    assert_prints(
        env!("CARGO_BIN_EXE_fra"),
        &[],
        include_str!("expected/fra.txt"),
    );
}

#[test]
fn gaussian1d_models() {
    assert_prints(
        env!("CARGO_BIN_EXE_gaussian1d_models"),
        &[],
        include_str!("expected/gaussian1d_models.txt"),
    );
}

#[test]
fn global_optimizer() {
    assert_prints(
        env!("CARGO_BIN_EXE_global_optimizer"),
        &[],
        include_str!("expected/global_optimizer.txt"),
    );
}

#[test]
fn latent_model() {
    assert_prints(
        env!("CARGO_BIN_EXE_latent_model"),
        &[],
        include_str!("expected/latent_model.txt"),
    );
}

#[test]
fn market_models() {
    assert_prints(
        env!("CARGO_BIN_EXE_market_models"),
        &[],
        include_str!("expected/market_models.txt"),
    );
}

#[test]
fn multicurve_bootstrapping() {
    assert_prints(
        env!("CARGO_BIN_EXE_multicurve_bootstrapping"),
        &[],
        include_str!("expected/multicurve_bootstrapping.txt"),
    );
}

#[test]
fn multidim_integral() {
    assert_prints(
        env!("CARGO_BIN_EXE_multidim_integral"),
        &[],
        include_str!("expected/multidim_integral.txt"),
    );
}

#[test]
fn replication() {
    assert_prints(
        env!("CARGO_BIN_EXE_replication"),
        &[],
        include_str!("expected/replication.txt"),
    );
}

#[test]
fn repo() {
    assert_prints(
        env!("CARGO_BIN_EXE_repo"),
        &[],
        include_str!("expected/repo.txt"),
    );
}
