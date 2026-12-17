//! Discounted NPV cube storage (`OREAnalytics::NPVCube`).

use rustingale_core::{QlError, Real, Result, ql_require};
use rustingale_time::Date;

/// In-memory 3D NPV cube storing `t0` base NPVs and discounted pathwise NPVs
/// `NPV(t_j, sample) / N(t_j, sample)` across trades, future simulation dates,
/// and Monte Carlo samples.
#[derive(Debug, Clone)]
pub struct NpvCube {
    asof_date: Date,
    dates: Vec<Date>,
    trade_ids: Vec<String>,
    num_samples: usize,
    t0_npvs: Vec<Real>,
    /// Row-major storage: `(trade_idx * n_dates + date_idx) * num_samples + sample_idx`.
    values: Vec<Real>,
}

impl NpvCube {
    /// Creates an empty NPV cube initialized to `0.0`.
    pub fn new(
        asof_date: Date,
        dates: Vec<Date>,
        trade_ids: Vec<String>,
        num_samples: usize,
    ) -> Result<Self> {
        ql_require!(!dates.is_empty(), "NpvCube requires non-empty simulation dates");
        ql_require!(!trade_ids.is_empty(), "NpvCube requires at least one trade");
        ql_require!(num_samples > 0, "NpvCube requires positive num_samples");

        let n_trades = trade_ids.len();
        let n_dates = dates.len();
        Ok(Self {
            asof_date,
            dates,
            trade_ids,
            num_samples,
            t0_npvs: vec![0.0; n_trades],
            values: vec![0.0; n_trades * n_dates * num_samples],
        })
    }

    /// Returns the cube anchor date (`t0`).
    #[must_use]
    pub const fn asof_date(&self) -> Date {
        self.asof_date
    }

    /// Returns the future simulation dates (`t_1..t_M`).
    #[must_use]
    pub fn dates(&self) -> &[Date] {
        &self.dates
    }

    /// Returns the trade identifiers in cube order.
    #[must_use]
    pub fn trade_ids(&self) -> &[String] {
        &self.trade_ids
    }

    /// Returns the number of Monte Carlo samples per future date.
    #[must_use]
    pub const fn num_samples(&self) -> usize {
        self.num_samples
    }

    /// Returns the number of trades in the cube.
    #[must_use]
    pub fn num_trades(&self) -> usize {
        self.trade_ids.len()
    }

    /// Finds the index of `trade_id`, returning an error if unknown.
    pub fn trade_index(&self, trade_id: &str) -> Result<usize> {
        self.trade_ids
            .iter()
            .position(|id| id == trade_id)
            .ok_or_else(|| QlError::InvalidArgument(format!("unknown trade id '{trade_id}'")))
    }

    /// Sets the `t0` base NPV for `trade_idx`.
    pub fn set_t0(&mut self, trade_idx: usize, value: Real) -> Result<()> {
        ql_require!(
            trade_idx < self.trade_ids.len(),
            "trade_idx ({trade_idx}) out of bounds"
        );
        self.t0_npvs[trade_idx] = value;
        Ok(())
    }

    /// Returns the `t0` base NPV for `trade_idx`.
    pub fn get_t0(&self, trade_idx: usize) -> Result<Real> {
        self.t0_npvs
            .get(trade_idx)
            .copied()
            .ok_or_else(|| QlError::OutOfRange(format!("trade_idx ({trade_idx}) out of bounds")))
    }

    /// Sets the discounted NPV for `(trade_idx, date_idx, sample_idx)`.
    pub fn set(
        &mut self,
        trade_idx: usize,
        date_idx: usize,
        sample_idx: usize,
        value: Real,
    ) -> Result<()> {
        let idx = self.flat_index(trade_idx, date_idx, sample_idx)?;
        self.values[idx] = value;
        Ok(())
    }

    /// Gets the discounted NPV for `(trade_idx, date_idx, sample_idx)`.
    pub fn get(&self, trade_idx: usize, date_idx: usize, sample_idx: usize) -> Result<Real> {
        let idx = self.flat_index(trade_idx, date_idx, sample_idx)?;
        Ok(self.values[idx])
    }

    /// Returns the slice of all `num_samples` NPVs for `(trade_idx, date_idx)`.
    pub fn slice(&self, trade_idx: usize, date_idx: usize) -> Result<&[Real]> {
        let start = self.flat_index(trade_idx, date_idx, 0)?;
        Ok(&self.values[start..start + self.num_samples])
    }

    fn flat_index(&self, trade_idx: usize, date_idx: usize, sample_idx: usize) -> Result<usize> {
        let n_dates = self.dates.len();
        ql_require!(
            trade_idx < self.trade_ids.len(),
            "trade_idx ({trade_idx}) out of bounds"
        );
        ql_require!(date_idx < n_dates, "date_idx ({date_idx}) out of bounds");
        ql_require!(
            sample_idx < self.num_samples,
            "sample_idx ({sample_idx}) out of bounds"
        );
        Ok((trade_idx * n_dates + date_idx) * self.num_samples + sample_idx)
    }
}
