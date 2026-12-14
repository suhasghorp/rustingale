//! At-the-money swaption volatility matrix matching
//! `ql/termstructures/volatility/swaption/swaptionvolmatrix.{hpp,cpp}`.

use crate::termstructure::{TermStructure, TermStructureHeader, impl_term_structure_boilerplate};
use crate::volatility::smile_section::{FlatSmileSection, SmileSection};
use crate::volatility::swaption::structure::{
    DiscreteSwaptionGrid, SwaptionVolatilityDiscrete, SwaptionVolatilityStructure,
};
use crate::volatility::vol_term_structure::{VolatilityTermStructure, VolatilityType};
use rustingale_core::{
    QL_MAX_REAL, QlError, Quote, Rate, Real, Result, SimpleQuote, Size, Time, Volatility,
    ql_require,
};
use rustingale_math::interpolations::{
    Bilinear, FlatExtrapolator2D, Interpolation2D, Interpolator2D,
};
use rustingale_math::matrix::Matrix;
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Period};
use std::sync::{Arc, RwLock};

#[derive(Debug, Clone)]
struct MatrixCache {
    snapshot: Vec<u64>,
    interpolation: Interpolation2D,
}

/// At-the-money swaption volatility matrix (`QuantLib::SwaptionVolatilityMatrix`).
///
/// Interpolates an `(option_tenors x swap_tenors)` matrix of ATM volatilities (and
/// optional shifts) using bilinear 2-D interpolation with optional flat extrapolation.
#[derive(Clone)]
pub struct SwaptionVolatilityMatrix {
    header: TermStructureHeader,
    bdc: BusinessDayConvention,
    discrete: DiscreteSwaptionGrid,
    vol_handles: Vec<Vec<Arc<dyn Quote>>>,
    flat_extrapolation: bool,
    vol_type: VolatilityType,
    interpolation_shifts: Interpolation2D,
    cache: Arc<RwLock<MatrixCache>>,
}

impl std::fmt::Debug for SwaptionVolatilityMatrix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwaptionVolatilityMatrix")
            .field("reference_date", &self.header.reference_date())
            .field("bdc", &self.bdc)
            .field("option_dates", &self.discrete.option_dates)
            .field("swap_tenors", &self.discrete.swap_tenors)
            .field("flat_extrapolation", &self.flat_extrapolation)
            .field("vol_type", &self.vol_type)
            .finish_non_exhaustive()
    }
}

impl SwaptionVolatilityMatrix {
    /// Creates a `SwaptionVolatilityMatrix` with a floating reference date (`settlement_days = 0`
    /// from `eval_date`) and dynamic [`Quote`] handles.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn from_eval_date_with_quotes(
        eval_date: Date,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        option_tenors: &[Period],
        swap_tenors: &[Period],
        vols: Vec<Vec<Arc<dyn Quote>>>,
        day_counter: DayCounter,
        flat_extrapolation: bool,
        vol_type: VolatilityType,
        shifts: Option<&[Vec<Real>]>,
    ) -> Result<Self> {
        let ref_date = calendar.advance(
            eval_date,
            0,
            rustingale_time::TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )?;
        let discrete = DiscreteSwaptionGrid::from_tenors(
            option_tenors,
            swap_tenors,
            ref_date,
            &calendar,
            bdc,
            &day_counter,
        )?;
        let header =
            TermStructureHeader::from_settlement_days(eval_date, 0, calendar, day_counter)?;
        Self::build(
            header,
            bdc,
            discrete,
            vols,
            flat_extrapolation,
            vol_type,
            shifts_from_slices(shifts, option_tenors.len(), swap_tenors.len())?,
        )
    }

    /// Creates a `SwaptionVolatilityMatrix` with a fixed `reference_date` and dynamic [`Quote`] handles.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn with_quotes(
        reference_date: Date,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        option_tenors: &[Period],
        swap_tenors: &[Period],
        vols: Vec<Vec<Arc<dyn Quote>>>,
        day_counter: DayCounter,
        flat_extrapolation: bool,
        vol_type: VolatilityType,
        shifts: Option<&[Vec<Real>]>,
    ) -> Result<Self> {
        let discrete = DiscreteSwaptionGrid::from_tenors(
            option_tenors,
            swap_tenors,
            reference_date,
            &calendar,
            bdc,
            &day_counter,
        )?;
        let header =
            TermStructureHeader::from_reference_date(reference_date, calendar, day_counter);
        Self::build(
            header,
            bdc,
            discrete,
            vols,
            flat_extrapolation,
            vol_type,
            shifts_from_slices(shifts, option_tenors.len(), swap_tenors.len())?,
        )
    }

    /// Creates a `SwaptionVolatilityMatrix` from `eval_date` (`settlement_days = 0`) and a fixed [`Matrix`].
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn from_eval_date(
        eval_date: Date,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        option_tenors: &[Period],
        swap_tenors: &[Period],
        volatilities: &Matrix,
        day_counter: DayCounter,
        flat_extrapolation: bool,
        vol_type: VolatilityType,
        shifts: Option<&Matrix>,
    ) -> Result<Self> {
        let ref_date = calendar.advance(
            eval_date,
            0,
            rustingale_time::TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )?;
        let discrete = DiscreteSwaptionGrid::from_tenors(
            option_tenors,
            swap_tenors,
            ref_date,
            &calendar,
            bdc,
            &day_counter,
        )?;
        let header =
            TermStructureHeader::from_settlement_days(eval_date, 0, calendar, day_counter)?;
        let vol_handles = matrix_to_quotes(volatilities);
        let shift_mat = shifts_from_matrix(shifts, volatilities.rows(), volatilities.columns())?;
        Self::build(
            header,
            bdc,
            discrete,
            vol_handles,
            flat_extrapolation,
            vol_type,
            shift_mat,
        )
    }

    /// Creates a `SwaptionVolatilityMatrix` with a fixed `reference_date` and fixed [`Matrix`].
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn new(
        reference_date: Date,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        option_tenors: &[Period],
        swap_tenors: &[Period],
        volatilities: &Matrix,
        day_counter: DayCounter,
        flat_extrapolation: bool,
        vol_type: VolatilityType,
        shifts: Option<&Matrix>,
    ) -> Result<Self> {
        let discrete = DiscreteSwaptionGrid::from_tenors(
            option_tenors,
            swap_tenors,
            reference_date,
            &calendar,
            bdc,
            &day_counter,
        )?;
        let header =
            TermStructureHeader::from_reference_date(reference_date, calendar, day_counter);
        let vol_handles = matrix_to_quotes(volatilities);
        let shift_mat = shifts_from_matrix(shifts, volatilities.rows(), volatilities.columns())?;
        Self::build(
            header,
            bdc,
            discrete,
            vol_handles,
            flat_extrapolation,
            vol_type,
            shift_mat,
        )
    }

    /// Creates a `SwaptionVolatilityMatrix` from explicit `option_dates`, `swap_tenors`, and a [`Matrix`].
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn from_dates(
        reference_date: Date,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        option_dates: &[Date],
        swap_tenors: &[Period],
        volatilities: &Matrix,
        day_counter: DayCounter,
        flat_extrapolation: bool,
        vol_type: VolatilityType,
        shifts: Option<&Matrix>,
    ) -> Result<Self> {
        let discrete = DiscreteSwaptionGrid::from_dates(
            option_dates,
            swap_tenors,
            reference_date,
            &day_counter,
        )?;
        let header =
            TermStructureHeader::from_reference_date(reference_date, calendar, day_counter);
        let vol_handles = matrix_to_quotes(volatilities);
        let shift_mat = shifts_from_matrix(shifts, volatilities.rows(), volatilities.columns())?;
        Self::build(
            header,
            bdc,
            discrete,
            vol_handles,
            flat_extrapolation,
            vol_type,
            shift_mat,
        )
    }

    fn build(
        header: TermStructureHeader,
        bdc: BusinessDayConvention,
        discrete: DiscreteSwaptionGrid,
        vol_handles: Vec<Vec<Arc<dyn Quote>>>,
        flat_extrapolation: bool,
        vol_type: VolatilityType,
        shift_mat: Matrix,
    ) -> Result<Self> {
        let n_opt = discrete.option_times.len();
        let n_swap = discrete.swap_lengths.len();
        ql_require!(
            vol_handles.len() == n_opt,
            "mismatch between number of option dates ({n_opt}) and number of rows ({}) in the vol matrix",
            vol_handles.len()
        );
        for (i, row) in vol_handles.iter().enumerate() {
            ql_require!(
                row.len() == n_swap,
                "mismatch between number of swap tenors ({n_swap}) and number of columns ({}) in row {i} of the vol matrix",
                row.len()
            );
        }

        let (snapshot, vol_mat) = read_vol_matrix(&vol_handles, n_opt, n_swap)?;
        let interpolation = build_2d_interp(
            &discrete.swap_lengths,
            &discrete.option_times,
            vol_mat,
            flat_extrapolation,
        )?;
        let interpolation_shifts = build_2d_interp(
            &discrete.swap_lengths,
            &discrete.option_times,
            shift_mat,
            flat_extrapolation,
        )?;

        Ok(Self {
            header,
            bdc,
            discrete,
            vol_handles,
            flat_extrapolation,
            vol_type,
            interpolation_shifts,
            cache: Arc::new(RwLock::new(MatrixCache {
                snapshot,
                interpolation,
            })),
        })
    }

    fn current_snapshot(&self) -> Result<Vec<u64>> {
        let mut snap =
            Vec::with_capacity(self.discrete.option_times.len() * self.discrete.swap_lengths.len());
        for row in &self.vol_handles {
            for q in row {
                snap.push(q.value()?.to_bits());
            }
        }
        Ok(snap)
    }

    fn with_interp<T>(&self, f: impl FnOnce(&Interpolation2D) -> Result<T>) -> Result<T> {
        let snap = self.current_snapshot()?;
        {
            let guard = self
                .cache
                .read()
                .map_err(|_| QlError::InvalidOperation("matrix cache rwlock poisoned".into()))?;
            if guard.snapshot == snap {
                return f(&guard.interpolation);
            }
        }
        let n_opt = self.discrete.option_times.len();
        let n_swap = self.discrete.swap_lengths.len();
        let (new_snap, vol_mat) = read_vol_matrix(&self.vol_handles, n_opt, n_swap)?;
        let interpolation = build_2d_interp(
            &self.discrete.swap_lengths,
            &self.discrete.option_times,
            vol_mat,
            self.flat_extrapolation,
        )?;
        let mut guard = self
            .cache
            .write()
            .map_err(|_| QlError::InvalidOperation("matrix cache rwlock poisoned".into()))?;
        *guard = MatrixCache {
            snapshot: new_snap,
            interpolation,
        };
        f(&guard.interpolation)
    }

    /// Returns the maximum exercise date in the matrix.
    #[inline]
    pub fn max_date(&self) -> Date {
        self.discrete.max_date()
    }

    /// Returns the lower corner indices `(option_idx, swap_idx)` surrounding `(option_date, swap_tenor)`.
    pub fn locate(&self, option_date: Date, swap_tenor: Period) -> Result<(Size, Size)> {
        self.locate_time(
            self.time_from_reference(option_date),
            self.swap_length(swap_tenor)?,
        )
    }

    /// Returns the lower corner indices `(option_idx, swap_idx)` surrounding `(option_time, swap_length)`.
    pub fn locate_time(&self, option_time: Time, swap_length: Time) -> Result<(Size, Size)> {
        self.with_interp(|interp| Ok((interp.locate_y(option_time), interp.locate_x(swap_length))))
    }
}

impl_term_structure_boilerplate!(SwaptionVolatilityMatrix);

impl VolatilityTermStructure for SwaptionVolatilityMatrix {
    fn business_day_convention(&self) -> BusinessDayConvention {
        self.bdc
    }

    fn min_strike(&self) -> Rate {
        -QL_MAX_REAL
    }

    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }
}

impl SwaptionVolatilityStructure for SwaptionVolatilityMatrix {
    fn max_swap_tenor(&self) -> Period {
        self.discrete.max_swap_tenor()
    }

    fn as_discrete(&self) -> Option<&dyn SwaptionVolatilityDiscrete> {
        Some(self)
    }

    fn volatility_type(&self) -> VolatilityType {
        self.vol_type
    }

    fn smile_section_impl(
        &self,
        option_time: Time,
        swap_length: Time,
    ) -> Result<Arc<dyn SmileSection>> {
        let atm_vol = self.volatility_impl(option_time, swap_length, 0.05)?;
        let shift = self.shift_impl(option_time, swap_length)?;
        Ok(Arc::new(FlatSmileSection::from_time(
            option_time,
            atm_vol,
            self.day_counter().clone(),
            None,
            self.vol_type,
            shift,
        )?))
    }

    fn volatility_impl(
        &self,
        option_time: Time,
        swap_length: Time,
        _strike: Rate,
    ) -> Result<Volatility> {
        self.with_interp(|interp| interp.value_with_extrapolation(swap_length, option_time, true))
    }

    fn shift_impl(&self, option_time: Time, swap_length: Time) -> Result<Real> {
        self.interpolation_shifts
            .value_with_extrapolation(swap_length, option_time, true)
    }
}

impl SwaptionVolatilityDiscrete for SwaptionVolatilityMatrix {
    fn option_tenors(&self) -> &[Period] {
        &self.discrete.option_tenors
    }

    fn option_dates(&self) -> &[Date] {
        &self.discrete.option_dates
    }

    fn option_times(&self) -> &[Time] {
        &self.discrete.option_times
    }

    fn swap_tenors(&self) -> &[Period] {
        &self.discrete.swap_tenors
    }

    fn swap_lengths(&self) -> &[Time] {
        &self.discrete.swap_lengths
    }

    fn option_date_from_time(&self, option_time: Time) -> Result<Date> {
        self.discrete.option_date_from_time(option_time)
    }
}

fn matrix_to_quotes(m: &Matrix) -> Vec<Vec<Arc<dyn Quote>>> {
    (0..m.rows())
        .map(|i| {
            (0..m.columns())
                .map(|j| Arc::new(SimpleQuote::new(m[(i, j)])) as Arc<dyn Quote>)
                .collect()
        })
        .collect()
}

fn shifts_from_slices(shifts: Option<&[Vec<Real>]>, n_opt: usize, n_swap: usize) -> Result<Matrix> {
    let Some(s) = shifts else {
        return Ok(Matrix::zeros(n_opt, n_swap));
    };
    if s.is_empty() {
        return Ok(Matrix::zeros(n_opt, n_swap));
    }
    ql_require!(
        s.len() == n_opt,
        "mismatch between number of option dates ({n_opt}) and number of rows ({}) in the shift matrix",
        s.len()
    );
    let mut mat = Matrix::zeros(n_opt, n_swap);
    for (i, row) in s.iter().enumerate() {
        ql_require!(
            row.len() == n_swap,
            "mismatch between number of swap tenors ({n_swap}) and number of columns ({}) in row {i} of the shift matrix",
            row.len()
        );
        for (j, &val) in row.iter().enumerate() {
            mat[(i, j)] = val;
        }
    }
    Ok(mat)
}

fn shifts_from_matrix(shifts: Option<&Matrix>, n_opt: usize, n_swap: usize) -> Result<Matrix> {
    let Some(s) = shifts else {
        return Ok(Matrix::zeros(n_opt, n_swap));
    };
    if s.is_empty() {
        return Ok(Matrix::zeros(n_opt, n_swap));
    }
    ql_require!(
        s.rows() == n_opt,
        "mismatch between number of option dates ({n_opt}) and number of rows ({}) in the shift matrix",
        s.rows()
    );
    ql_require!(
        s.columns() == n_swap,
        "mismatch between number of swap tenors ({n_swap}) and number of columns ({}) in the shift matrix",
        s.columns()
    );
    Ok(s.clone())
}

fn read_vol_matrix(
    handles: &[Vec<Arc<dyn Quote>>],
    n_opt: usize,
    n_swap: usize,
) -> Result<(Vec<u64>, Matrix)> {
    let mut snap = Vec::with_capacity(n_opt * n_swap);
    let mut mat = Matrix::zeros(n_opt, n_swap);
    for (i, row) in handles.iter().enumerate() {
        for (j, q) in row.iter().enumerate() {
            let v = q.value()?;
            snap.push(v.to_bits());
            mat[(i, j)] = v;
        }
    }
    Ok((snap, mat))
}

fn build_2d_interp(
    swap_lengths: &[Time],
    option_times: &[Time],
    data: Matrix,
    flat_extrapolation: bool,
) -> Result<Interpolation2D> {
    let base = Bilinear.interpolate(swap_lengths.to_vec(), option_times.to_vec(), data)?;
    if flat_extrapolation {
        Ok(FlatExtrapolator2D::new(base)?.into_interpolation2d())
    } else {
        Ok(base)
    }
}
