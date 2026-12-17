//! Multi-asset `CrossAssetModel` (`QuantExt::CrossAssetModel`).

use crate::models::com_schwartz::{
    CommoditySchwartzDiscretization, CommoditySchwartzModel, CommoditySchwartzParametrization,
};
use crate::models::cr_cirpp::{CrCirpp, CrCirppParametrization};
use crate::models::cr_lgm1f::CrLgm1fParametrization;
use crate::models::cr_state::CrStateParametrization;
use crate::models::cross_asset_analytics::integral;
use crate::models::eq_bs::EqBsParametrization;
use crate::models::fx_bs::FxBsParametrization;
use crate::models::fx_model::{FxBsModel, FxModel};
use crate::models::hw_model::{HwDiscretization, HwModel, IrHwParametrization};
use crate::models::inf_dk::{InfDkParametrization, inflation_growth};
use crate::models::inf_jy::InfJyParametrization;
use crate::models::ir_lgm1f::IrLgm1fParametrization;
use crate::models::ir_model::{IrMeasure, IrModel, LgmDiscretization};
use crate::models::lgm::LinearGaussMarkovModel;
use crate::models::parametrization::Parametrization;
use rustingale_core::{QlError, Real, Result, Size, Time, close_enough, ql_require};
use rustingale_currencies::Currency;
use rustingale_math::integrals::{Integrator, PiecewiseIntegral, SimpsonIntegral};
use rustingale_math::matrix_utilities::SymmetricSchurDecomposition;
use rustingale_math::optimization::{Constraint, EndCriteria, NoConstraint, OptimizationMethod};
use rustingale_math::{Array, Matrix, SalvagingAlgorithm};
use rustingale_models::calibration::{
    CalibratedModel, CalibrationErrorType, CalibrationHelper, CalibrationResult, Parameter,
    calibrate_model,
};
use rustingale_termstructures::YieldTermStructure;
use rustingale_termstructures::credit::DefaultProbabilityTermStructure;
use rustingale_termstructures::inflation::ZeroInflationTermStructure;
use rustingale_time::DayCounter;
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError, RwLock};

/// Asset class discriminator in [`CrossAssetModel`] (`QuantExt::CrossAssetModel::AssetType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(usize)]
pub enum AssetType {
    /// Interest-rate component.
    Ir = 0,
    /// Foreign-exchange component.
    Fx = 1,
    /// Inflation component.
    Inf = 2,
    /// Credit component.
    Cr = 3,
    /// Equity component.
    Eq = 4,
    /// Commodity component.
    Com = 5,
    /// Credit-state component.
    CrState = 6,
}

/// Number of [`AssetType`] variants.
pub const NUMBER_OF_ASSET_TYPES: usize = 7;

/// Underlying marginal model family (`QuantExt::CrossAssetModel::ModelType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ModelType {
    /// 1-factor Linear Gauss-Markov.
    Lgm1f,
    /// n-factor Hull-White.
    Hw,
    /// Black-Scholes.
    Bs,
    /// Local volatility.
    Lv,
    /// Dodgson-Kainth inflation.
    Dk,
    /// Cox-Ingersoll-Ross++ credit.
    Cirpp,
    /// Jarrow-Yildirim inflation.
    Jy,
    /// Generic state variable.
    Generic,
}

/// Time-stepping discretization for [`CrossAssetModel`] (`QuantExt::CrossAssetModel::Discretization`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Discretization {
    /// Euler-Maruyama discretization.
    Euler,
    /// Exact conditional moments (for LGM1F-based models).
    #[default]
    Exact,
    /// Best marginal discretization per asset component.
    BestMarginalDiscretization,
}

/// Tagged parametrization wrapper stored by [`CrossAssetModel`].
#[derive(Debug)]
pub enum CamParametrization {
    /// 1-factor LGM interest-rate parametrization.
    IrLgm1f(Box<dyn IrLgm1fParametrization>),
    /// Multi-factor Hull-White interest-rate parametrization.
    IrHw(Box<dyn IrHwParametrization>),
    /// Black-Scholes FX parametrization.
    FxBs(Box<dyn FxBsParametrization>),
    /// Dodgson-Kainth inflation parametrization.
    InfDk(Box<InfDkParametrization>),
    /// Jarrow-Yildirim inflation parametrization.
    InfJy(Box<InfJyParametrization>),
    /// LGM1F credit parametrization.
    CrLgm1f(Box<CrLgm1fParametrization>),
    /// CIR++ credit parametrization.
    CrCirpp(Box<dyn CrCirppParametrization>),
    /// Black-Scholes equity parametrization.
    EqBs(Box<dyn EqBsParametrization>),
    /// Schwartz 1-factor commodity parametrization.
    ComSchwartz(Box<dyn CommoditySchwartzParametrization>),
    /// Generic credit-state parametrization.
    CrState(Box<CrStateParametrization>),
}

impl Clone for CamParametrization {
    fn clone(&self) -> Self {
        match self {
            Self::IrLgm1f(p) => Self::IrLgm1f(p.clone_box()),
            Self::IrHw(p) => Self::IrHw(p.clone_box()),
            Self::FxBs(p) => Self::FxBs(p.clone_box()),
            Self::InfDk(p) => Self::InfDk(p.clone()),
            Self::InfJy(p) => Self::InfJy(p.clone()),
            Self::CrLgm1f(p) => Self::CrLgm1f(p.clone()),
            Self::CrCirpp(p) => Self::CrCirpp(p.clone_box()),
            Self::EqBs(p) => Self::EqBs(p.clone_box()),
            Self::ComSchwartz(p) => Self::ComSchwartz(p.clone_box()),
            Self::CrState(p) => Self::CrState(p.clone()),
        }
    }
}

impl CamParametrization {
    /// Asset class and marginal model type.
    pub fn component_type(&self) -> (AssetType, ModelType) {
        match self {
            Self::IrLgm1f(_) => (AssetType::Ir, ModelType::Lgm1f),
            Self::IrHw(_) => (AssetType::Ir, ModelType::Hw),
            Self::FxBs(_) => (AssetType::Fx, ModelType::Bs),
            Self::InfDk(_) => (AssetType::Inf, ModelType::Dk),
            Self::InfJy(_) => (AssetType::Inf, ModelType::Jy),
            Self::CrLgm1f(_) => (AssetType::Cr, ModelType::Lgm1f),
            Self::CrCirpp(_) => (AssetType::Cr, ModelType::Cirpp),
            Self::EqBs(_) => (AssetType::Eq, ModelType::Bs),
            Self::ComSchwartz(_) => (AssetType::Com, ModelType::Bs),
            Self::CrState(_) => (AssetType::CrState, ModelType::Generic),
        }
    }

    /// Reference to the base [`Parametrization`] trait object.
    pub fn as_base(&self) -> &dyn Parametrization {
        match self {
            Self::IrLgm1f(p) => p.as_ref(),
            Self::IrHw(p) => p.as_ref(),
            Self::FxBs(p) => p.as_ref(),
            Self::InfDk(p) => p.as_ref(),
            Self::InfJy(p) => p.as_ref(),
            Self::CrLgm1f(p) => p.as_ref(),
            Self::CrCirpp(p) => p.as_ref(),
            Self::EqBs(p) => p.as_ref(),
            Self::ComSchwartz(p) => p.as_ref(),
            Self::CrState(p) => p.as_ref(),
        }
    }

    /// Mutable reference to the base [`Parametrization`] trait object.
    pub fn as_base_mut(&mut self) -> &mut dyn Parametrization {
        match self {
            Self::IrLgm1f(p) => p.as_mut(),
            Self::IrHw(p) => p.as_mut(),
            Self::FxBs(p) => p.as_mut(),
            Self::InfDk(p) => p.as_mut(),
            Self::InfJy(p) => p.as_mut(),
            Self::CrLgm1f(p) => p.as_mut(),
            Self::CrCirpp(p) => p.as_mut(),
            Self::EqBs(p) => p.as_mut(),
            Self::ComSchwartz(p) => p.as_mut(),
            Self::CrState(p) => p.as_mut(),
        }
    }
}

type PairCache = Mutex<HashMap<(Size, Size, u64, u64), (Real, Real)>>;

/// Multi-currency, multi-asset cross-asset model (`QuantExt::CrossAssetModel`).
pub struct CrossAssetModel {
    parametrizations: Vec<CamParametrization>,
    ir_models: Vec<Box<dyn IrModel>>,
    fx_models: Vec<Box<dyn FxModel>>,
    cr_cirpp_models: Vec<Option<CrCirpp>>,
    com_models: Vec<CommoditySchwartzModel>,
    rho: Matrix,
    salvaging: SalvagingAlgorithm,
    measure: IrMeasure,
    discretization: Discretization,
    integrator: Arc<dyn Integrator>,
    underlying_integrator: Arc<dyn Integrator>,
    piecewise_integration_wrapper: bool,

    components: [Size; NUMBER_OF_ASSET_TYPES],
    idx: [Vec<Size>; NUMBER_OF_ASSET_TYPES],
    c_idx: [Vec<Size>; NUMBER_OF_ASSET_TYPES],
    w_idx: [Vec<Size>; NUMBER_OF_ASSET_TYPES],
    p_idx: [Vec<Size>; NUMBER_OF_ASSET_TYPES],
    a_idx: [Vec<Size>; NUMBER_OF_ASSET_TYPES],
    brownians_per_comp: [Vec<Size>; NUMBER_OF_ASSET_TYPES],
    aux_brownians_per_comp: [Vec<Size>; NUMBER_OF_ASSET_TYPES],
    state_vars_per_comp: [Vec<Size>; NUMBER_OF_ASSET_TYPES],
    num_args_per_comp: [Vec<Size>; NUMBER_OF_ASSET_TYPES],
    model_types: [Vec<ModelType>; NUMBER_OF_ASSET_TYPES],

    total_dimension: Size,
    total_brownians: Size,
    total_aux_brownians: Size,
    total_num_parameters: Size,
    last_calibration: Option<CalibrationResult>,

    cache_infdk_i: PairCache,
    cache_crlgm1f_s: PairCache,
}

impl fmt::Debug for CrossAssetModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CrossAssetModel")
            .field("components", &self.components)
            .field("measure", &self.measure)
            .field("discretization", &self.discretization)
            .field("total_dimension", &self.total_dimension)
            .field("total_brownians", &self.total_brownians)
            .field("total_aux_brownians", &self.total_aux_brownians)
            .finish_non_exhaustive()
    }
}

impl Clone for CrossAssetModel {
    fn clone(&self) -> Self {
        Self {
            parametrizations: self.parametrizations.clone(),
            ir_models: self.ir_models.iter().map(|m| m.clone_box()).collect(),
            fx_models: self.fx_models.iter().map(|m| m.clone_box()).collect(),
            cr_cirpp_models: self.cr_cirpp_models.clone(),
            com_models: self.com_models.clone(),
            rho: self.rho.clone(),
            salvaging: self.salvaging,
            measure: self.measure,
            discretization: self.discretization,
            integrator: Arc::clone(&self.integrator),
            underlying_integrator: Arc::clone(&self.underlying_integrator),
            piecewise_integration_wrapper: self.piecewise_integration_wrapper,
            components: self.components,
            idx: self.idx.clone(),
            c_idx: self.c_idx.clone(),
            w_idx: self.w_idx.clone(),
            p_idx: self.p_idx.clone(),
            a_idx: self.a_idx.clone(),
            brownians_per_comp: self.brownians_per_comp.clone(),
            aux_brownians_per_comp: self.aux_brownians_per_comp.clone(),
            state_vars_per_comp: self.state_vars_per_comp.clone(),
            num_args_per_comp: self.num_args_per_comp.clone(),
            model_types: self.model_types.clone(),
            total_dimension: self.total_dimension,
            total_brownians: self.total_brownians,
            total_aux_brownians: self.total_aux_brownians,
            total_num_parameters: self.total_num_parameters,
            last_calibration: self.last_calibration.clone(),
            cache_infdk_i: Mutex::new(
                self.cache_infdk_i
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .clone(),
            ),
            cache_crlgm1f_s: Mutex::new(
                self.cache_crlgm1f_s
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .clone(),
            ),
        }
    }
}

impl CrossAssetModel {
    /// Builds a [`CrossAssetModel`] from ordered parametrizations (`IR` first, then `FX`, etc.).
    pub fn new(
        parametrizations: Vec<CamParametrization>,
        correlation: Option<Matrix>,
        salvaging: SalvagingAlgorithm,
        measure: IrMeasure,
        discretization: Discretization,
        integrator: Option<Arc<dyn Integrator>>,
        piecewise_integration_wrapper: bool,
    ) -> Result<Self> {
        let base_int: Arc<dyn Integrator> = match integrator {
            Some(i) => i,
            None => Arc::new(SimpsonIntegral::new(1.0e-8, 100)?),
        };
        let empty_vecs: [Vec<Size>; NUMBER_OF_ASSET_TYPES] = std::array::from_fn(|_| Vec::new());
        let empty_mt: [Vec<ModelType>; NUMBER_OF_ASSET_TYPES] = std::array::from_fn(|_| Vec::new());
        let mut model = Self {
            parametrizations,
            ir_models: Vec::new(),
            fx_models: Vec::new(),
            cr_cirpp_models: Vec::new(),
            com_models: Vec::new(),
            rho: correlation.unwrap_or_else(|| Matrix::zeros(0, 0)),
            salvaging,
            measure,
            discretization,
            integrator: Arc::clone(&base_int),
            underlying_integrator: base_int,
            piecewise_integration_wrapper,
            components: [0; NUMBER_OF_ASSET_TYPES],
            idx: empty_vecs.clone(),
            c_idx: empty_vecs.clone(),
            w_idx: empty_vecs.clone(),
            p_idx: empty_vecs.clone(),
            a_idx: empty_vecs.clone(),
            brownians_per_comp: empty_vecs.clone(),
            aux_brownians_per_comp: empty_vecs.clone(),
            state_vars_per_comp: empty_vecs.clone(),
            num_args_per_comp: empty_vecs,
            model_types: empty_mt,
            total_dimension: 0,
            total_brownians: 0,
            total_aux_brownians: 0,
            total_num_parameters: 0,
            last_calibration: None,
            cache_infdk_i: Mutex::new(HashMap::new()),
            cache_crlgm1f_s: Mutex::new(HashMap::new()),
        };
        model.initialize()?;
        Ok(model)
    }

    /// Convenience constructor with default `Exact` discretization, `Lgm` measure, and `None` salvaging.
    pub fn with_defaults(
        parametrizations: Vec<CamParametrization>,
        correlation: Option<Matrix>,
    ) -> Result<Self> {
        Self::new(
            parametrizations,
            correlation,
            SalvagingAlgorithm::None,
            IrMeasure::Lgm,
            Discretization::Exact,
            None,
            true,
        )
    }

    fn lgm_discretization(disc: Discretization) -> LgmDiscretization {
        match disc {
            Discretization::Euler => LgmDiscretization::Euler,
            Discretization::BestMarginalDiscretization => LgmDiscretization::Exact,
            Discretization::Exact => LgmDiscretization::ExactGlobal,
        }
    }

    fn hw_discretization(disc: Discretization) -> Result<HwDiscretization> {
        match disc {
            Discretization::Euler | Discretization::BestMarginalDiscretization => {
                Ok(HwDiscretization::Euler)
            }
            Discretization::Exact => Err(QlError::InvalidArgument(
                "CrossAssetModel: Exact discretization is not supported for HW IR models".into(),
            )),
        }
    }

    fn com_discretization(disc: Discretization) -> CommoditySchwartzDiscretization {
        match disc {
            Discretization::Euler => CommoditySchwartzDiscretization::Euler,
            Discretization::BestMarginalDiscretization | Discretization::Exact => {
                CommoditySchwartzDiscretization::Exact
            }
        }
    }

    fn initialize(&mut self) -> Result<()> {
        self.initialize_parametrizations()?;
        self.initialize_correlation()?;
        self.initialize_arguments();
        self.init_integrator()?;
        Ok(())
    }

    #[expect(clippy::too_many_lines, reason = "validates and indexes multi-asset parametrizations in order")]
    fn initialize_parametrizations(&mut self) -> Result<()> {
        let mut i = 0;
        let mut c_idx_tmp = 0;
        let mut w_idx_tmp = 0;
        let mut p_idx_tmp = 0;
        let mut a_idx_tmp = 0;

        // 1. IR
        let mut j = 0;
        while i < self.parametrizations.len()
            && self.parametrizations[i].component_type().0 == AssetType::Ir
        {
            let mt = self.parametrizations[i].component_type().1;
            let first_mt = self.parametrizations[0].component_type().1;
            ql_require!(
                j == 0 || mt == first_mt,
                "all IR models must be of the same type (Lgm1f and Hw cannot be mixed)"
            );
            let ir_m: Box<dyn IrModel> = match &self.parametrizations[i] {
                CamParametrization::IrLgm1f(p) => Box::new(LinearGaussMarkovModel::new(
                    p.clone_box(),
                    self.measure,
                    Self::lgm_discretization(self.discretization),
                    j == 0,
                    None,
                )?),
                CamParametrization::IrHw(p) => Box::new(HwModel::new(
                    p.clone_box(),
                    self.measure,
                    Self::hw_discretization(self.discretization)?,
                    j == 0,
                )),
                _ => unreachable!(),
            };
            let b = ir_m.m();
            let ab = ir_m.m_aux();
            let sv = ir_m.n() + ir_m.n_aux();
            let np = ir_m.parametrization_base().number_of_parameters();
            self.ir_models.push(ir_m);
            self.push_indices(AssetType::Ir, i, mt, b, ab, sv, np, c_idx_tmp, w_idx_tmp, p_idx_tmp, a_idx_tmp);
            c_idx_tmp += b;
            w_idx_tmp += b + ab;
            p_idx_tmp += sv;
            a_idx_tmp += np;
            j += 1;
            i += 1;
        }
        self.components[AssetType::Ir as usize] = j;

        // 2. FX
        j = 0;
        while i < self.parametrizations.len()
            && self.parametrizations[i].component_type().0 == AssetType::Fx
        {
            let mt = self.parametrizations[i].component_type().1;
            let fx_m: Box<dyn FxModel> = match &self.parametrizations[i] {
                CamParametrization::FxBs(p) => Box::new(FxBsModel::new(p.clone_box())),
                _ => unreachable!(),
            };
            let b = fx_m.m();
            let ab = fx_m.m_aux();
            let sv = fx_m.n() + fx_m.n_aux();
            let np = fx_m.parametrization_base().number_of_parameters();
            self.fx_models.push(fx_m);
            self.push_indices(AssetType::Fx, i, mt, b, ab, sv, np, c_idx_tmp, w_idx_tmp, p_idx_tmp, a_idx_tmp);
            c_idx_tmp += b;
            w_idx_tmp += b + ab;
            p_idx_tmp += sv;
            a_idx_tmp += np;
            j += 1;
            i += 1;
        }
        self.components[AssetType::Fx as usize] = j;

        ql_require!(
            self.components[AssetType::Ir as usize] > 0,
            "at least one IR parametrization must be given"
        );
        ql_require!(
            self.components[AssetType::Fx as usize] == self.components[AssetType::Ir as usize] - 1,
            "there must be n-1 FX for n IR parametrizations, found {} IR and {} FX",
            self.components[AssetType::Ir as usize],
            self.components[AssetType::Fx as usize]
        );

        let n_ir = self.components[AssetType::Ir as usize];
        for idx_a in 0..n_ir {
            let ca = self.ir(idx_a)?.currency();
            for idx_b in 0..idx_a {
                let cb = self.ir(idx_b)?.currency();
                ql_require!(
                    ca.code()? != cb.code()?,
                    "duplicate currency {} in IR parametrizations",
                    ca.code()?
                );
            }
        }
        for idx_f in 0..self.components[AssetType::Fx as usize] {
            let fc = self.fx(idx_f)?.currency().code()?;
            let ic = self.ir(idx_f + 1)?.currency().code()?;
            ql_require!(
                fc == ic,
                "FX parametrization #{idx_f} currency ({fc}) must match IR #{} currency ({ic})",
                idx_f + 1
            );
        }

        // 3. INF (DK or JY)
        j = 0;
        while i < self.parametrizations.len()
            && self.parametrizations[i].component_type().0 == AssetType::Inf
        {
            let mt = self.parametrizations[i].component_type().1;
            let (b, ab, sv, np) = match &self.parametrizations[i] {
                CamParametrization::InfDk(p) => (
                    1,
                    usize::from(self.discretization == Discretization::Exact),
                    2,
                    p.number_of_parameters(),
                ),
                CamParametrization::InfJy(p) => (2, 0, 2, p.number_of_parameters()),
                _ => unreachable!(),
            };
            self.push_indices(AssetType::Inf, i, mt, b, ab, sv, np, c_idx_tmp, w_idx_tmp, p_idx_tmp, a_idx_tmp);
            c_idx_tmp += b;
            w_idx_tmp += b + ab;
            p_idx_tmp += sv;
            a_idx_tmp += np;
            j += 1;
            i += 1;
        }
        self.components[AssetType::Inf as usize] = j;

        // 4. CR (LGM1F or CIRPP)
        j = 0;
        while i < self.parametrizations.len()
            && self.parametrizations[i].component_type().0 == AssetType::Cr
        {
            let mt = self.parametrizations[i].component_type().1;
            let (b, ab, sv, np) = match &self.parametrizations[i] {
                CamParametrization::CrLgm1f(p) => {
                    self.cr_cirpp_models.push(None);
                    (
                        1,
                        usize::from(self.discretization == Discretization::Exact),
                        2,
                        p.number_of_parameters(),
                    )
                }
                CamParametrization::CrCirpp(p) => {
                    self.cr_cirpp_models.push(Some(CrCirpp::new(p.clone_box())));
                    (1, 0, 2, p.number_of_parameters())
                }
                _ => unreachable!(),
            };
            self.push_indices(AssetType::Cr, i, mt, b, ab, sv, np, c_idx_tmp, w_idx_tmp, p_idx_tmp, a_idx_tmp);
            c_idx_tmp += b;
            w_idx_tmp += b + ab;
            p_idx_tmp += sv;
            a_idx_tmp += np;
            j += 1;
            i += 1;
        }
        self.components[AssetType::Cr as usize] = j;

        // 5. EQ (BS)
        j = 0;
        while i < self.parametrizations.len()
            && self.parametrizations[i].component_type().0 == AssetType::Eq
        {
            let mt = self.parametrizations[i].component_type().1;
            let np = self.parametrizations[i].as_base().number_of_parameters();
            self.push_indices(AssetType::Eq, i, mt, 1, 0, 1, np, c_idx_tmp, w_idx_tmp, p_idx_tmp, a_idx_tmp);
            c_idx_tmp += 1;
            w_idx_tmp += 1;
            p_idx_tmp += 1;
            a_idx_tmp += np;
            j += 1;
            i += 1;
        }
        self.components[AssetType::Eq as usize] = j;
        for idx_e in 0..j {
            let eq_ccy = self.eq(idx_e)?.currency();
            let _ = self.ccy_index(eq_ccy)?;
        }

        // 6. COM (Schwartz)
        j = 0;
        while i < self.parametrizations.len()
            && self.parametrizations[i].component_type().0 == AssetType::Com
        {
            let mt = self.parametrizations[i].component_type().1;
            let com_m = match &self.parametrizations[i] {
                CamParametrization::ComSchwartz(p) => {
                    CommoditySchwartzModel::new(p.clone_box(), Self::com_discretization(self.discretization))
                }
                _ => unreachable!(),
            };
            let np = com_m.parametrization().number_of_parameters();
            self.com_models.push(com_m);
            self.push_indices(AssetType::Com, i, mt, 1, 0, 1, np, c_idx_tmp, w_idx_tmp, p_idx_tmp, a_idx_tmp);
            c_idx_tmp += 1;
            w_idx_tmp += 1;
            p_idx_tmp += 1;
            a_idx_tmp += np;
            j += 1;
            i += 1;
        }
        self.components[AssetType::Com as usize] = j;
        for idx_c in 0..j {
            let com_ccy = self.com(idx_c)?.currency();
            let _ = self.ccy_index(com_ccy)?;
        }

        // 7. CrState
        j = 0;
        while i < self.parametrizations.len()
            && self.parametrizations[i].component_type().0 == AssetType::CrState
        {
            let mt = self.parametrizations[i].component_type().1;
            let np = self.parametrizations[i].as_base().number_of_parameters();
            self.push_indices(AssetType::CrState, i, mt, 1, 0, 1, np, c_idx_tmp, w_idx_tmp, p_idx_tmp, a_idx_tmp);
            c_idx_tmp += 1;
            w_idx_tmp += 1;
            p_idx_tmp += 1;
            a_idx_tmp += np;
            j += 1;
            i += 1;
        }
        self.components[AssetType::CrState as usize] = j;

        ql_require!(
            i == self.parametrizations.len(),
            "parametrizations must be ordered IR, FX, INF, CR, EQ, COM, CrState"
        );

        self.total_dimension = p_idx_tmp;
        self.total_brownians = c_idx_tmp;
        self.total_aux_brownians = w_idx_tmp - c_idx_tmp;
        Ok(())
    }

    #[expect(clippy::too_many_arguments, reason = "internal index book-keeping helper")]
    fn push_indices(
        &mut self,
        t: AssetType,
        p_global: usize,
        mt: ModelType,
        b: Size,
        ab: Size,
        sv: Size,
        np: Size,
        c_idx: Size,
        w_idx: Size,
        p_idx: Size,
        a_idx: Size,
    ) {
        let k = t as usize;
        self.idx[k].push(p_global);
        self.model_types[k].push(mt);
        self.brownians_per_comp[k].push(b);
        self.aux_brownians_per_comp[k].push(ab);
        self.state_vars_per_comp[k].push(sv);
        self.num_args_per_comp[k].push(np);
        self.c_idx[k].push(c_idx);
        self.w_idx[k].push(w_idx);
        self.p_idx[k].push(p_idx);
        self.a_idx[k].push(a_idx);
    }

    fn initialize_correlation(&mut self) -> Result<()> {
        let n = self.total_brownians;
        if self.rho.rows() == 0 && self.rho.columns() == 0 {
            self.rho = Matrix::identity(n);
            return Ok(());
        }
        ql_require!(
            self.rho.rows() == n && self.rho.columns() == n,
            "correlation matrix is {}x{}, expected {n}x{n}",
            self.rho.rows(),
            self.rho.columns()
        );
        self.check_correlation_matrix()
    }

    /// Validates symmetry, unit diagonal, `[-1, 1]` bounds, and (when `SalvagingAlgorithm::None`) PSD.
    pub fn check_correlation_matrix(&self) -> Result<()> {
        let n = self.rho.rows();
        let m = self.rho.columns();
        ql_require!(n == m, "correlation matrix ({n}x{m}) must be square");
        for i in 0..n {
            for j in 0..m {
                let rij = self.rho[(i, j)];
                let rji = self.rho[(j, i)];
                ql_require!(
                    close_enough(rij, rji),
                    "correlation matrix not symmetric at ({i},{j}): {rij} vs {rji}"
                );
                ql_require!(
                    close_enough(rij.abs(), 1.0) || (rij > -1.0 && rij < 1.0),
                    "correlation matrix out of [-1, 1] at ({i},{j}): {rij}"
                );
            }
            ql_require!(
                close_enough(self.rho[(i, i)], 1.0),
                "correlation matrix diagonal at {i} is {} != 1.0",
                self.rho[(i, i)]
            );
        }
        if self.salvaging == SalvagingAlgorithm::None {
            let ssd = SymmetricSchurDecomposition::new(&self.rho)?;
            for (i, &ev) in ssd.eigenvalues().as_slice().iter().enumerate() {
                ql_require!(
                    ev >= 0.0,
                    "correlation matrix has negative eigenvalue at {i}: {ev}"
                );
            }
        }
        Ok(())
    }

    fn initialize_arguments(&mut self) {
        let mut total = 0;
        for p in &self.parametrizations {
            let base = p.as_base();
            for k in 0..base.number_of_parameters() {
                if let Some(param) = base.parameter(k) {
                    total += param.size();
                }
            }
        }
        self.total_num_parameters = total;
    }

    fn init_integrator(&mut self) -> Result<()> {
        if self.piecewise_integration_wrapper {
            let mut all_times = Vec::new();
            for p in &self.parametrizations {
                let base = p.as_base();
                for j in 0..base.number_of_parameters() {
                    all_times.extend_from_slice(base.parameter_times(j));
                }
            }
            self.integrator = Arc::new(PiecewiseIntegral::new(
                Arc::clone(&self.underlying_integrator),
                all_times,
                true,
            )?);
        }
        Ok(())
    }

    /// Total state vector dimension.
    #[inline]
    pub fn dimension(&self) -> Size {
        self.total_dimension
    }

    /// Total number of primary Brownian motions (excluding auxiliary Brownians).
    #[inline]
    pub fn brownians(&self) -> Size {
        self.total_brownians
    }

    /// Total number of auxiliary Brownian motions.
    #[inline]
    pub fn aux_brownians(&self) -> Size {
        self.total_aux_brownians
    }

    /// Total number of scalar parameters across all components.
    #[inline]
    pub fn total_number_of_parameters(&self) -> Size {
        self.total_num_parameters
    }

    /// Number of components for asset type `t`.
    #[inline]
    pub fn components(&self, t: AssetType) -> Size {
        self.components[t as usize]
    }

    /// Number of primary Brownian drivers for component `(t, i)`.
    pub fn brownians_of(&self, t: AssetType, i: Size) -> Result<Size> {
        self.brownians_per_comp[t as usize]
            .get(i)
            .copied()
            .ok_or_else(|| rustingale_core::QlError::OutOfRange(format!("component {t:?}[{i}] not found")))
    }

    /// Number of auxiliary Brownian drivers for component `(t, i)`.
    pub fn aux_brownians_of(&self, t: AssetType, i: Size) -> Result<Size> {
        self.aux_brownians_per_comp[t as usize]
            .get(i)
            .copied()
            .ok_or_else(|| rustingale_core::QlError::OutOfRange(format!("component {t:?}[{i}] not found")))
    }

    /// Number of state variables for component `(t, i)`.
    pub fn state_variables(&self, t: AssetType, i: Size) -> Result<Size> {
        self.state_vars_per_comp[t as usize]
            .get(i)
            .copied()
            .ok_or_else(|| rustingale_core::QlError::OutOfRange(format!("component {t:?}[{i}] not found")))
    }

    /// Model type for component `(t, i)`.
    pub fn model_type(&self, t: AssetType, i: Size) -> Result<ModelType> {
        self.model_types[t as usize]
            .get(i)
            .copied()
            .ok_or_else(|| rustingale_core::QlError::OutOfRange(format!("component {t:?}[{i}] not found")))
    }

    /// Measure used by the interest-rate models.
    #[inline]
    pub fn measure(&self) -> IrMeasure {
        self.measure
    }

    /// Discretization scheme.
    #[inline]
    pub fn discretization(&self) -> Discretization {
        self.discretization
    }

    /// Matrix salvaging algorithm.
    #[inline]
    pub fn salvaging_algorithm(&self) -> SalvagingAlgorithm {
        self.salvaging
    }

    /// Integrator used for analytical moments.
    #[inline]
    pub fn integrator(&self) -> &Arc<dyn Integrator> {
        &self.integrator
    }

    /// Full instantaneous correlation matrix.
    #[inline]
    pub fn correlation_matrix(&self) -> &Matrix {
        &self.rho
    }

    /// Currency index (`0` = domestic, `1..` = foreign) matching `ccy`.
    pub fn ccy_index(&self, ccy: &Currency) -> Result<Size> {
        let target = ccy.code()?;
        for i in 0..self.components(AssetType::Ir) {
            if self.ir(i)?.currency().code()? == target {
                return Ok(i);
            }
        }
        Err(rustingale_core::QlError::InvalidArgument(format!(
            "currency {target} not present in cross asset model"
        )))
    }

    /// Global parametrization index for `(t, i)`.
    pub fn idx(&self, t: AssetType, i: Size) -> Result<Size> {
        self.idx[t as usize]
            .get(i)
            .copied()
            .ok_or_else(|| rustingale_core::QlError::OutOfRange(format!("idx {t:?}[{i}] out of range")))
    }

    /// Index in the correlation matrix for `(t, i, offset)`.
    pub fn c_idx(&self, t: AssetType, i: Size, offset: Size) -> Result<Size> {
        let b = self.brownians_of(t, i)?;
        ql_require!(offset < b, "c-offset ({offset}) >= brownians ({b})");
        Ok(self.c_idx[t as usize][i] + offset)
    }

    /// Index in the Brownian vector for `(t, i, offset)`.
    pub fn w_idx(&self, t: AssetType, i: Size, offset: Size) -> Result<Size> {
        let b = self.brownians_of(t, i)? + self.aux_brownians_of(t, i)?;
        ql_require!(offset < b, "w-offset ({offset}) >= total brownians ({b})");
        Ok(self.w_idx[t as usize][i] + offset)
    }

    /// Index in the stochastic process state vector for `(t, i, offset)`.
    pub fn p_idx(&self, t: AssetType, i: Size, offset: Size) -> Result<Size> {
        let sv = self.state_variables(t, i)?;
        ql_require!(offset < sv, "p-offset ({offset}) >= stateVariables ({sv})");
        Ok(self.p_idx[t as usize][i] + offset)
    }

    /// Instantaneous correlation between `(s, i, i_offset)` and `(t, j, j_offset)`.
    pub fn correlation(
        &self,
        s: AssetType,
        i: Size,
        t: AssetType,
        j: Size,
        i_offset: Size,
        j_offset: Size,
    ) -> Result<Real> {
        let r = self.c_idx(s, i, i_offset)?;
        let c = self.c_idx(t, j, j_offset)?;
        Ok(self.rho[(r, c)])
    }

    /// Updates correlation entry symmetrically and refreshes caches.
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt CrossAssetModel::setCorrelation signature")]
    pub fn set_correlation(
        &mut self,
        s: AssetType,
        i: Size,
        t: AssetType,
        j: Size,
        value: Real,
        i_offset: Size,
        j_offset: Size,
    ) -> Result<()> {
        let r = self.c_idx(s, i, i_offset)?;
        let c = self.c_idx(t, j, j_offset)?;
        ql_require!(
            r != c || close_enough(value, 1.0),
            "diagonal correlation must be 1.0 at ({r},{c})"
        );
        ql_require!(
            (-1.0..=1.0).contains(&value),
            "correlation must be in [-1, 1], got {value}"
        );
        self.rho[(r, c)] = value;
        self.rho[(c, r)] = value;
        self.update();
        Ok(())
    }

    /// Returns the ordered slice of underlying component parametrizations.
    #[inline]
    pub fn parametrizations(&self) -> &[CamParametrization] {
        &self.parametrizations
    }

    /// Base IR parametrization for currency `ccy`.
    pub fn ir(&self, ccy: Size) -> Result<&dyn Parametrization> {
        let g = self.idx(AssetType::Ir, ccy)?;
        Ok(self.parametrizations[g].as_base())
    }

    /// Base FX parametrization for foreign currency index `ccy` (`0` = first foreign currency).
    pub fn fx(&self, ccy: Size) -> Result<&dyn Parametrization> {
        let g = self.idx(AssetType::Fx, ccy)?;
        Ok(self.parametrizations[g].as_base())
    }

    /// Base INF parametrization for component `i`.
    pub fn inf(&self, i: Size) -> Result<&dyn Parametrization> {
        let g = self.idx(AssetType::Inf, i)?;
        Ok(self.parametrizations[g].as_base())
    }

    /// Base CR parametrization for component `i`.
    pub fn cr(&self, i: Size) -> Result<&dyn Parametrization> {
        let g = self.idx(AssetType::Cr, i)?;
        Ok(self.parametrizations[g].as_base())
    }

    /// Base EQ parametrization for component `i`.
    pub fn eq(&self, i: Size) -> Result<&dyn Parametrization> {
        let g = self.idx(AssetType::Eq, i)?;
        Ok(self.parametrizations[g].as_base())
    }

    /// Base COM parametrization for component `i`.
    pub fn com(&self, i: Size) -> Result<&dyn Parametrization> {
        let g = self.idx(AssetType::Com, i)?;
        Ok(self.parametrizations[g].as_base())
    }

    /// Base CrState parametrization for component `i`.
    pub fn crstate(&self, i: Size) -> Result<&dyn Parametrization> {
        let g = self.idx(AssetType::CrState, i)?;
        Ok(self.parametrizations[g].as_base())
    }

    /// Equity component index by name.
    pub fn eq_index(&self, eq_name: &str) -> Result<Size> {
        for i in 0..self.components(AssetType::Eq) {
            if self.eq(i)?.name() == eq_name {
                return Ok(i);
            }
        }
        Err(QlError::InvalidArgument(format!(
            "equity name '{eq_name}' not present in cross asset model"
        )))
    }

    /// Inflation component index by index name.
    pub fn inf_index(&self, index_name: &str) -> Result<Size> {
        for i in 0..self.components(AssetType::Inf) {
            if self.inf(i)?.name() == index_name {
                return Ok(i);
            }
        }
        Err(QlError::InvalidArgument(format!(
            "inflation index '{index_name}' not present in cross asset model"
        )))
    }

    /// Credit component index by name.
    pub fn cr_name(&self, name: &str) -> Result<Size> {
        for i in 0..self.components(AssetType::Cr) {
            if self.cr(i)?.name() == name {
                return Ok(i);
            }
        }
        Err(QlError::InvalidArgument(format!(
            "credit name '{name}' not present in cross asset model"
        )))
    }

    /// Commodity component index by name.
    pub fn com_index(&self, com_name: &str) -> Result<Size> {
        for i in 0..self.components(AssetType::Com) {
            if self.com(i)?.name() == com_name {
                return Ok(i);
            }
        }
        Err(QlError::InvalidArgument(format!(
            "commodity name '{com_name}' not present in cross asset model"
        )))
    }

    /// IR model for currency `ccy`.
    pub fn ir_model(&self, ccy: Size) -> Result<&dyn IrModel> {
        self.ir_models
            .get(ccy)
            .map(AsRef::as_ref)
            .ok_or_else(|| QlError::OutOfRange(format!("ir_model[{ccy}] out of range")))
    }

    /// FX model for foreign currency index `ccy`.
    pub fn fx_model(&self, ccy: Size) -> Result<&dyn FxModel> {
        self.fx_models
            .get(ccy)
            .map(AsRef::as_ref)
            .ok_or_else(|| QlError::OutOfRange(format!("fx_model[{ccy}] out of range")))
    }

    /// LGM1F parametrization for currency `ccy`.
    pub fn ir_lgm1f(&self, ccy: Size) -> Result<&dyn IrLgm1fParametrization> {
        let g = self.idx(AssetType::Ir, ccy)?;
        match &self.parametrizations[g] {
            CamParametrization::IrLgm1f(p) => Ok(p.as_ref()),
            _ => Err(QlError::InvalidArgument(format!(
                "component IR[{ccy}] is not LGM1F"
            ))),
        }
    }

    /// Mutable LGM1F parametrization for currency `ccy`.
    pub fn ir_lgm1f_mut(&mut self, ccy: Size) -> Result<&mut Box<dyn IrLgm1fParametrization>> {
        let g = self.idx(AssetType::Ir, ccy)?;
        match &mut self.parametrizations[g] {
            CamParametrization::IrLgm1f(p) => Ok(p),
            _ => Err(QlError::InvalidArgument(format!(
                "component IR[{ccy}] is not LGM1F"
            ))),
        }
    }

    /// Hull-White parametrization for currency `ccy`.
    pub fn ir_hw(&self, ccy: Size) -> Result<&dyn IrHwParametrization> {
        let g = self.idx(AssetType::Ir, ccy)?;
        match &self.parametrizations[g] {
            CamParametrization::IrHw(p) => Ok(p.as_ref()),
            _ => Err(QlError::InvalidArgument(format!(
                "component IR[{ccy}] is not HW"
            ))),
        }
    }

    /// Hull-White model wrapper for currency `ccy`.
    pub fn hw(&self, ccy: Size) -> Result<HwModel> {
        let p = self.ir_hw(ccy)?.clone_box();
        Ok(HwModel::new(
            p,
            self.measure,
            Self::hw_discretization(self.discretization)?,
            ccy == 0,
        ))
    }

    /// LGM model wrapper for currency `ccy` (downcast from `ir_models`).
    pub fn lgm(&self, ccy: Size) -> Result<LinearGaussMarkovModel> {
        let p = self.ir_lgm1f(ccy)?.clone_box();
        LinearGaussMarkovModel::new(
            p,
            self.measure,
            Self::lgm_discretization(self.discretization),
            ccy == 0,
            Some(Arc::clone(&self.underlying_integrator)),
        )
    }

    /// FX BS parametrization for foreign currency index `ccy`.
    pub fn fx_bs(&self, ccy: Size) -> Result<&dyn FxBsParametrization> {
        let g = self.idx(AssetType::Fx, ccy)?;
        match &self.parametrizations[g] {
            CamParametrization::FxBs(p) => Ok(p.as_ref()),
            _ => Err(QlError::InvalidArgument(format!(
                "component FX[{ccy}] is not FX BS"
            ))),
        }
    }

    /// Inflation DK parametrization for component `i`.
    pub fn inf_dk(&self, i: Size) -> Result<&InfDkParametrization> {
        let g = self.idx(AssetType::Inf, i)?;
        match &self.parametrizations[g] {
            CamParametrization::InfDk(p) => Ok(p.as_ref()),
            _ => Err(QlError::InvalidArgument(format!(
                "component INF[{i}] is not INF DK"
            ))),
        }
    }

    /// Inflation JY parametrization for component `i`.
    pub fn inf_jy(&self, i: Size) -> Result<&InfJyParametrization> {
        let g = self.idx(AssetType::Inf, i)?;
        match &self.parametrizations[g] {
            CamParametrization::InfJy(p) => Ok(p.as_ref()),
            _ => Err(QlError::InvalidArgument(format!(
                "component INF[{i}] is not INF JY"
            ))),
        }
    }

    /// Underlying zero-inflation term structure for inflation component `i` (DK or JY).
    pub fn inflation_term_structure(&self, i: Size) -> Result<&Arc<dyn ZeroInflationTermStructure>> {
        match self.model_type(AssetType::Inf, i)? {
            ModelType::Dk => Ok(self.inf_dk(i)?.dk_lgm_param().term_structure()),
            ModelType::Jy => Ok(self.inf_jy(i)?.real_rate().term_structure()),
            other => Err(QlError::InvalidArgument(format!(
                "unexpected inflation model type {other:?}"
            ))),
        }
    }

    /// Credit LGM1F parametrization for component `i`.
    pub fn cr_lgm1f(&self, i: Size) -> Result<&CrLgm1fParametrization> {
        let g = self.idx(AssetType::Cr, i)?;
        match &self.parametrizations[g] {
            CamParametrization::CrLgm1f(p) => Ok(p.as_ref()),
            _ => Err(QlError::InvalidArgument(format!(
                "component CR[{i}] is not CR LGM1F"
            ))),
        }
    }

    /// Credit CIR++ parametrization for component `i`.
    pub fn cr_cirpp(&self, i: Size) -> Result<&dyn CrCirppParametrization> {
        let g = self.idx(AssetType::Cr, i)?;
        match &self.parametrizations[g] {
            CamParametrization::CrCirpp(p) => Ok(p.as_ref()),
            _ => Err(QlError::InvalidArgument(format!(
                "component CR[{i}] is not CR CIR++"
            ))),
        }
    }

    /// Credit CIR++ model wrapper for component `i`.
    pub fn cr_cirpp_model(&self, i: Size) -> Result<&CrCirpp> {
        self.cr_cirpp_models
            .get(i)
            .and_then(Option::as_ref)
            .ok_or_else(|| QlError::InvalidArgument(format!("CR[{i}] is not CR CIR++")))
    }

    /// Equity BS parametrization for component `i`.
    pub fn eq_bs(&self, i: Size) -> Result<&dyn EqBsParametrization> {
        let g = self.idx(AssetType::Eq, i)?;
        match &self.parametrizations[g] {
            CamParametrization::EqBs(p) => Ok(p.as_ref()),
            _ => Err(QlError::InvalidArgument(format!(
                "component EQ[{i}] is not EQ BS"
            ))),
        }
    }

    /// Commodity Schwartz parametrization for component `i`.
    pub fn com_bs(&self, i: Size) -> Result<&dyn CommoditySchwartzParametrization> {
        let g = self.idx(AssetType::Com, i)?;
        match &self.parametrizations[g] {
            CamParametrization::ComSchwartz(p) => Ok(p.as_ref()),
            _ => Err(QlError::InvalidArgument(format!(
                "component COM[{i}] is not COM Schwartz"
            ))),
        }
    }

    /// Commodity Schwartz model for component `i`.
    pub fn com_model(&self, i: Size) -> Result<&CommoditySchwartzModel> {
        self.com_models
            .get(i)
            .ok_or_else(|| QlError::OutOfRange(format!("com_model[{i}] out of range")))
    }

    /// Generic credit-state parametrization for component `i`.
    pub fn crstate_param(&self, i: Size) -> Result<&CrStateParametrization> {
        let g = self.idx(AssetType::CrState, i)?;
        match &self.parametrizations[g] {
            CamParametrization::CrState(p) => Ok(p.as_ref()),
            _ => Err(QlError::InvalidArgument(format!(
                "component CrState[{i}] has unexpected type"
            ))),
        }
    }

    fn inf_v(&self, i: Size, ccy: Size, t: Time, maturity: Time) -> Result<Real> {
        let dk = self.inf_dk(i)?.dk_lgm_param();
        let hy_t = dk.h(maturity);
        let lgm0 = self.ir_lgm1f(0)?;
        let hd_t = lgm0.h(maturity);
        let rhody = self.correlation(AssetType::Ir, 0, AssetType::Inf, i, 0, 0)?;

        let self_var = hy_t * hy_t * (dk.zeta(maturity) - dk.zeta(t))
            - 2.0 * hy_t * integral(self, t, maturity, |u| {
                let a = dk.alpha(u);
                dk.h(u) * a * a
            })?
            + integral(self, t, maturity, |u| {
                let a = dk.alpha(u);
                let h = dk.h(u);
                h * h * a * a
            })?;

        if ccy == 0 {
            let cov0 = integral(self, t, maturity, |u| {
                lgm0.alpha(u) * dk.alpha(u) * (hy_t - dk.h(u))
            })?;
            Ok(0.5 * self_var - rhody * hd_t * cov0)
        } else {
            let lgmf = self.ir_lgm1f(ccy)?;
            let fxf = self.fx_bs(ccy - 1)?;
            let hf_t = lgmf.h(maturity);
            let rhofy = self.correlation(AssetType::Ir, ccy, AssetType::Inf, i, 0, 0)?;
            let rhoxy = self.correlation(AssetType::Fx, ccy - 1, AssetType::Inf, i, 0, 0)?;

            let c0 = integral(self, t, maturity, |u| {
                lgm0.h(u) * lgm0.alpha(u) * dk.alpha(u) * (hy_t - dk.h(u))
            })?;
            let cf = integral(self, t, maturity, |u| {
                (hf_t - lgmf.h(u)) * lgmf.alpha(u) * dk.alpha(u) * (hy_t - dk.h(u))
            })?;
            let cx = integral(self, t, maturity, |u| {
                fxf.sigma(u) * dk.alpha(u) * (hy_t - dk.h(u))
            })?;
            Ok(0.5 * self_var - rhody * c0 - rhofy * cf + rhoxy * cx)
        }
    }

    /// Returns `(V(t), V_tilde(t, T))` for DK inflation component `i` (`infdkV`).
    pub fn infdk_v(&self, i: Size, t: Time, maturity: Time) -> Result<(Real, Real)> {
        let ccy = self.ccy_index(self.inf_dk(i)?.currency())?;
        let key = (i, ccy, t.to_bits(), maturity.to_bits());
        if let Some(&cached) = self
            .cache_infdk_i
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
        {
            return Ok(cached);
        }
        let v0 = self.inf_v(i, ccy, 0.0, t)?;
        let v_tilde = self.inf_v(i, ccy, t, maturity)?
            - self.inf_v(i, ccy, 0.0, maturity)?
            + v0;
        self.cache_infdk_i
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key, (v0, v_tilde));
        Ok((v0, v_tilde))
    }

    /// Returns `(I(t), I_tilde(t, T))` normalized by base CPI for DK inflation component `i` (`infdkI`).
    ///
    /// Uses `grid_dc` (or the zero-inflation curve's day counter if `None`) with zero global state.
    pub fn infdk_i(
        &self,
        i: Size,
        t: Time,
        maturity: Time,
        z: Real,
        y: Real,
        grid_dc: Option<&DayCounter>,
    ) -> Result<(Real, Real)> {
        ql_require!(
            t < maturity || close_enough(t, maturity),
            "infdk_i: t ({t}) <= T ({maturity}) required"
        );
        let (v0, v_tilde) = self.infdk_v(i, t, maturity)?;
        let dk = self.inf_dk(i)?.dk_lgm_param();
        let hy_t = dk.h(t);
        let hy_mat = dk.h(maturity);
        let zts = dk.term_structure().as_ref();
        let growth_t = inflation_growth(zts, t, grid_dc)?;
        let growth_mat = inflation_growth(zts, maturity, grid_dc)?;
        let i_t = growth_t * (hy_t * z - y - v0).exp();
        let i_tilde = (growth_mat / growth_t) * ((hy_mat - hy_t) * z + v_tilde).exp();
        Ok((i_t, i_tilde))
    }

    /// Returns the DK year-on-year inflation swaplet value (`infdkYY`, with `C_tilde = 1`).
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt CrossAssetModel::infdkYY")]
    pub fn infdk_yy(
        &self,
        i: Size,
        t: Time,
        start: Time,
        maturity: Time,
        z: Real,
        y: Real,
        ir_z: Real,
        grid_dc: Option<&DayCounter>,
    ) -> Result<Real> {
        let ccy = self.ccy_index(self.inf_dk(i)?.currency())?;
        let (_, i_tilde_s) = self.infdk_i(i, t, start, z, y, grid_dc)?;
        let (_, i_tilde_t) = self.infdk_i(i, t, maturity, z, y, grid_dc)?;
        let pn_t_mat = self.lgm(ccy)?.discount_bond_scalar(t, maturity, ir_z, None)?;
        Ok((i_tilde_t / i_tilde_s) * pn_t_mat - pn_t_mat)
    }

    fn cr_v(&self, i: Size, ccy: Size, t: Time, maturity: Time) -> Result<Real> {
        let cr = self.cr_lgm1f(i)?;
        let hl_t = cr.h(maturity);
        let lgm0 = self.ir_lgm1f(0)?;
        let lgmf = self.ir_lgm1f(ccy)?;
        let fxf = self.fx_bs(ccy - 1)?;
        let hf_t = lgmf.h(maturity);
        let rhodl = self.correlation(AssetType::Ir, 0, AssetType::Cr, i, 0, 0)?;
        let rhofl = self.correlation(AssetType::Ir, ccy, AssetType::Cr, i, 0, 0)?;
        let rhoxl = self.correlation(AssetType::Fx, ccy - 1, AssetType::Cr, i, 0, 0)?;

        let self_var = hl_t * hl_t * (cr.zeta(maturity) - cr.zeta(t))
            - 2.0 * hl_t * integral(self, t, maturity, |u| {
                let a = cr.alpha(u);
                cr.h(u) * a * a
            })?
            + integral(self, t, maturity, |u| {
                let a = cr.alpha(u);
                let h = cr.h(u);
                h * h * a * a
            })?;
        let c0 = integral(self, t, maturity, |u| {
            lgm0.h(u) * lgm0.alpha(u) * cr.alpha(u) * (hl_t - cr.h(u))
        })?;
        let cf = integral(self, t, maturity, |u| {
            (hf_t - lgmf.h(u)) * lgmf.alpha(u) * cr.alpha(u) * (hl_t - cr.h(u))
        })?;
        let cx = integral(self, t, maturity, |u| {
            fxf.sigma(u) * cr.alpha(u) * (hl_t - cr.h(u))
        })?;
        Ok(0.5 * self_var + rhodl * c0 + rhofl * cf - rhoxl * cx)
    }

    /// Returns `(S(t), S_tilde(t, T))` for credit LGM1F component `i` in currency `ccy` (`crlgm1fS`).
    pub fn crlgm1f_s(
        &self,
        i: Size,
        ccy: Size,
        t: Time,
        maturity: Time,
        z: Real,
        y: Real,
    ) -> Result<(Real, Real)> {
        ql_require!(
            ccy < self.components(AssetType::Ir),
            "ccy index ({ccy}) out of range"
        );
        ql_require!(
            t < maturity || close_enough(t, maturity),
            "crlgm1f_s: t ({t}) <= T ({maturity}) required"
        );
        ql_require!(
            self.model_type(AssetType::Cr, i)? == ModelType::Lgm1f,
            "CR[{i}] is not LGM1F"
        );
        let key = (i, ccy, t.to_bits(), maturity.to_bits());
        let cached = self
            .cache_crlgm1f_s
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .copied();

        let cr = self.cr_lgm1f(i)?;
        let hlt = cr.h(t);
        let hl_mat = cr.h(maturity);

        let (v0, v_tilde) = if let Some(pair) = cached {
            pair
        } else {
            let pair = if ccy == 0 {
                let lgm0 = self.ir_lgm1f(0)?;
                let hzt = lgm0.h(t);
                let hz_mat = lgm0.h(maturity);
                let zetal0 = cr.zeta(t);
                let zetal1 = integral(self, 0.0, t, |u| cr.h(u) * cr.alpha(u) * cr.alpha(u))?;
                let zetal2 = integral(self, 0.0, t, |u| {
                    let h = cr.h(u);
                    let a = cr.alpha(u);
                    h * h * a * a
                })?;
                let rzl0 = self.correlation(AssetType::Ir, 0, AssetType::Cr, i, 0, 0)?;
                let zetanl0 = integral(self, 0.0, t, |u| rzl0 * lgm0.alpha(u) * cr.alpha(u))?;
                let zetanl1 =
                    integral(self, 0.0, t, |u| rzl0 * cr.h(u) * lgm0.alpha(u) * cr.alpha(u))?;
                let v0_val = 0.5 * hlt * hlt * zetal0 - hlt * zetal1 + 0.5 * zetal2
                    + hzt * hlt * zetanl0
                    - hzt * zetanl1;
                let v_tilde_val = -0.5 * (hl_mat * hl_mat - hlt * hlt) * zetal0
                    + (hl_mat - hlt) * zetal1
                    - (hz_mat * hl_mat - hzt * hlt) * zetanl0
                    + (hz_mat - hzt) * zetanl1;
                (v0_val, v_tilde_val)
            } else {
                let v0_val = self.cr_v(i, ccy, 0.0, t)?;
                let v_tilde_val = self.cr_v(i, ccy, t, maturity)?
                    - self.cr_v(i, ccy, 0.0, maturity)?
                    + v0_val;
                (v0_val, v_tilde_val)
            };
            self.cache_crlgm1f_s
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(key, pair);
            pair
        };

        let sp_t = cr.term_structure().survival_probability_time(t, true)?;
        let sp_mat = cr
            .term_structure()
            .survival_probability_time(maturity, true)?;
        let st = sp_t * (-hlt * z + y - v0).exp();
        let s_tilde = (sp_mat / sp_t) * (-(hl_mat - hlt) * z + v_tilde).exp();
        Ok((st, s_tilde))
    }

    /// Returns `(S(t), S_tilde(t, T))` for credit CIR++ component `i` (`crcirppS`).
    pub fn crcirpp_s(
        &self,
        i: Size,
        t: Time,
        maturity: Time,
        y: Real,
        s: Real,
    ) -> Result<(Real, Real)> {
        let model = self.cr_cirpp_model(i)?;
        if close_enough(t, maturity) {
            Ok((s, 1.0))
        } else {
            Ok((s, model.survival_probability(t, maturity, y)?))
        }
    }

    /// Model-agnostic survival probability tuple `(S(t), S_tilde(t, T))` (`crS`).
    pub fn cr_s(
        &self,
        i: Size,
        ccy: Size,
        t: Time,
        maturity: Time,
        z: Real,
        y: Real,
    ) -> Result<(Real, Real)> {
        match self.model_type(AssetType::Cr, i)? {
            ModelType::Lgm1f => self.crlgm1f_s(i, ccy, t, maturity, z, y),
            ModelType::Cirpp => self.crcirpp_s(i, t, maturity, z, y),
            other => Err(QlError::InvalidArgument(format!(
                "unsupported CR model type {other:?}"
            ))),
        }
    }

    /// Underlying default-probability term structure for CR component `i` (`crTs`).
    pub fn cr_ts(
        &self,
        i: Size,
        asof_date: Option<rustingale_time::Date>,
    ) -> Result<Option<Arc<dyn DefaultProbabilityTermStructure>>> {
        match self.model_type(AssetType::Cr, i)? {
            ModelType::Lgm1f => Ok(Some(Arc::clone(self.cr_lgm1f(i)?.term_structure()))),
            ModelType::Cirpp => {
                let m = self.cr_cirpp_model(i)?;
                if let Some(ts) = m.parametrization().term_structure() {
                    Ok(Some(Arc::clone(ts)))
                } else if let Some(asof) = asof_date {
                    Ok(Some(m.default_curve(asof, None)?))
                } else {
                    Ok(None)
                }
            }
            other => Err(QlError::InvalidArgument(format!(
                "unsupported CR model type {other:?}"
            ))),
        }
    }

    /// Numeraire $N_{ccy}(t, x)$ for currency `ccy`.
    pub fn numeraire(
        &self,
        ccy: Size,
        t: Time,
        x: &Array,
        discount_curve: Option<&dyn YieldTermStructure>,
    ) -> Result<Real> {
        self.ir_model(ccy)?.numeraire(t, x, discount_curve)
    }

    /// Scalar LGM numeraire $N_{ccy}(t, x)$.
    pub fn numeraire_scalar(
        &self,
        ccy: Size,
        t: Time,
        x: Real,
        discount_curve: Option<&dyn YieldTermStructure>,
    ) -> Result<Real> {
        self.ir_model(ccy)?
            .numeraire(t, &Array::from_vec(vec![x]), discount_curve)
    }

    /// Zero-coupon bond $P_{ccy}(t, T, x)$ for currency `ccy`.
    pub fn discount_bond(
        &self,
        ccy: Size,
        t: Time,
        maturity: Time,
        x: &Array,
        discount_curve: Option<&dyn YieldTermStructure>,
    ) -> Result<Real> {
        self.ir_model(ccy)?
            .discount_bond(t, maturity, x, discount_curve)
    }

    /// Scalar LGM zero-coupon bond $P_{ccy}(t, T, x)$.
    pub fn discount_bond_scalar(
        &self,
        ccy: Size,
        t: Time,
        maturity: Time,
        x: Real,
        discount_curve: Option<&dyn YieldTermStructure>,
    ) -> Result<Real> {
        self.ir_model(ccy)?.discount_bond(
            t,
            maturity,
            &Array::from_vec(vec![x]),
            discount_curve,
        )
    }

    /// Updates all parametrizations and marginal model wrappers after parameter changes.
    pub fn update(&mut self) {
        self.cache_infdk_i
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        self.cache_crlgm1f_s
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        for (i, p) in self.parametrizations.iter_mut().enumerate() {
            p.as_base_mut().update();
            match p {
                CamParametrization::IrLgm1f(lgm_p) => {
                    if let Some((ccy_i, _)) = self.idx[AssetType::Ir as usize]
                        .iter()
                        .enumerate()
                        .find(|&(_, &g)| g == i)
                        && let Ok(m) = LinearGaussMarkovModel::new(
                            lgm_p.clone_box(),
                            self.measure,
                            Self::lgm_discretization(self.discretization),
                            ccy_i == 0,
                            Some(Arc::clone(&self.underlying_integrator)),
                        )
                    {
                        self.ir_models[ccy_i] = Box::new(m);
                    }
                }
                CamParametrization::IrHw(hw_p) => {
                    if let Some((ccy_i, _)) = self.idx[AssetType::Ir as usize]
                        .iter()
                        .enumerate()
                        .find(|&(_, &g)| g == i)
                        && let Ok(hd) = Self::hw_discretization(self.discretization)
                    {
                        self.ir_models[ccy_i] = Box::new(HwModel::new(
                            hw_p.clone_box(),
                            self.measure,
                            hd,
                            ccy_i == 0,
                        ));
                    }
                }
                CamParametrization::FxBs(fx_p) => {
                    if let Some((fx_i, _)) = self.idx[AssetType::Fx as usize]
                        .iter()
                        .enumerate()
                        .find(|&(_, &g)| g == i)
                    {
                        self.fx_models[fx_i] = Box::new(FxBsModel::new(fx_p.clone_box()));
                    }
                }
                CamParametrization::CrCirpp(cr_p) => {
                    if let Some((cr_i, _)) = self.idx[AssetType::Cr as usize]
                        .iter()
                        .enumerate()
                        .find(|&(_, &g)| g == i)
                    {
                        self.cr_cirpp_models[cr_i] = Some(CrCirpp::new(cr_p.clone_box()));
                    }
                }
                CamParametrization::ComSchwartz(com_p) => {
                    if let Some((com_i, _)) = self.idx[AssetType::Com as usize]
                        .iter()
                        .enumerate()
                        .find(|&(_, &g)| g == i)
                    {
                        self.com_models[com_i] = CommoditySchwartzModel::new(
                            com_p.clone_box(),
                            Self::com_discretization(self.discretization),
                        );
                    }
                }
                CamParametrization::InfDk(_)
                | CamParametrization::InfJy(_)
                | CamParametrization::CrLgm1f(_)
                | CamParametrization::EqBs(_)
                | CamParametrization::CrState(_) => {}
            }
        }
    }

    /// Builds a boolean parameter mask where `false` means "optimize" and `true` means "fix".
    ///
    /// Pass `param = None` to move all parameter vectors of `(t, index)`, and `i = None` to move
    /// all scalar entries within the selected parameter vector(s).
    pub fn move_parameter(
        &self,
        t: AssetType,
        param: Option<Size>,
        index: Size,
        i: Option<Size>,
    ) -> Result<Vec<bool>> {
        if let Some(p) = param {
            let n_args = self.num_args_per_comp[t as usize]
                .get(index)
                .copied()
                .ok_or_else(|| rustingale_core::QlError::OutOfRange(format!("component {t:?}[{index}] not found")))?;
            ql_require!(
                p < n_args,
                "parameter {p} for {t:?}[{index}] out of bounds (0..{n_args})"
            );
        }
        let mut res = Vec::with_capacity(self.total_num_parameters);
        for asset in [
            AssetType::Ir,
            AssetType::Fx,
            AssetType::Inf,
            AssetType::Cr,
            AssetType::Eq,
            AssetType::Com,
        ] {
            for j in 0..self.components(asset) {
                let g = self.idx(asset, j)?;
                let base = self.parametrizations[g].as_base();
                for k in 0..base.number_of_parameters() {
                    let sz = base.parameter(k).map_or(0, Parameter::size);
                    for ii in 0..sz {
                        let active = (param.is_none() || param == Some(k))
                            && asset == t
                            && index == j
                            && (i.is_none() || i == Some(ii));
                        res.push(!active);
                    }
                }
            }
        }
        Ok(res)
    }

    /// Calibrates LGM1F volatilities iteratively (`calibrateIrLgm1fVolatilitiesIterative`).
    pub fn calibrate_ir_lgm1f_volatilities_iterative<H: CalibrationHelper>(
        &mut self,
        ccy: Size,
        helpers: &mut [H],
        method: &mut dyn OptimizationMethod,
        end_criteria: &EndCriteria,
        constraint: Option<&Arc<dyn Constraint>>,
        weights: &[Real],
    ) -> Result<()> {
        for i in 0..helpers.len() {
            let fix = self.move_parameter(AssetType::Ir, Some(0), ccy, Some(i))?;
            let w = if weights.is_empty() {
                &[][..]
            } else {
                &weights[i..=i]
            };
            calibrate_model(
                self,
                &mut helpers[i..=i],
                method,
                end_criteria,
                constraint.cloned(),
                w,
                &fix,
            )?;
        }
        self.update();
        Ok(())
    }

    /// Calibrates LGM1F reversions iteratively (`calibrateIrLgm1fReversionsIterative`).
    pub fn calibrate_ir_lgm1f_reversions_iterative<H: CalibrationHelper>(
        &mut self,
        ccy: Size,
        helpers: &mut [H],
        method: &mut dyn OptimizationMethod,
        end_criteria: &EndCriteria,
        constraint: Option<&Arc<dyn Constraint>>,
        weights: &[Real],
    ) -> Result<()> {
        for i in 0..helpers.len() {
            let fix = self.move_parameter(AssetType::Ir, Some(1), ccy, Some(i))?;
            let w = if weights.is_empty() {
                &[][..]
            } else {
                &weights[i..=i]
            };
            calibrate_model(
                self,
                &mut helpers[i..=i],
                method,
                end_criteria,
                constraint.cloned(),
                w,
                &fix,
            )?;
        }
        self.update();
        Ok(())
    }

    /// Calibrates LGM1F parameters globally (`calibrateIrLgm1fGlobal`).
    pub fn calibrate_ir_lgm1f_global<H: CalibrationHelper>(
        &mut self,
        ccy: Size,
        helpers: &mut [H],
        method: &mut dyn OptimizationMethod,
        end_criteria: &EndCriteria,
        constraint: Option<Arc<dyn Constraint>>,
        weights: &[Real],
    ) -> Result<()> {
        let fix = self.move_parameter(AssetType::Ir, None, ccy, None)?;
        calibrate_model(self, helpers, method, end_criteria, constraint, weights, &fix)?;
        self.update();
        Ok(())
    }

    /// Calibrates BS volatilities iteratively for FX or EQ (`calibrateBsVolatilitiesIterative`).
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt CrossAssetModel::calibrateBsVolatilitiesIterative signature")]
    pub fn calibrate_bs_volatilities_iterative<H: CalibrationHelper>(
        &mut self,
        asset_type: AssetType,
        idx: Size,
        helpers: &mut [H],
        method: &mut dyn OptimizationMethod,
        end_criteria: &EndCriteria,
        constraint: Option<&Arc<dyn Constraint>>,
        weights: &[Real],
    ) -> Result<()> {
        ql_require!(
            asset_type == AssetType::Fx || asset_type == AssetType::Eq,
            "unsupported asset type {asset_type:?} for BS calibration"
        );
        for i in 0..helpers.len() {
            let fix = self.move_parameter(asset_type, Some(0), idx, Some(i))?;
            let w = if weights.is_empty() {
                &[][..]
            } else {
                &weights[i..=i]
            };
            calibrate_model(
                self,
                &mut helpers[i..=i],
                method,
                end_criteria,
                constraint.cloned(),
                w,
                &fix,
            )?;
        }
        self.update();
        Ok(())
    }

    /// Calibrates BS volatilities globally for FX or EQ (`calibrateBsVolatilitiesGlobal`).
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt CrossAssetModel::calibrateBsVolatilitiesGlobal signature")]
    pub fn calibrate_bs_volatilities_global<H: CalibrationHelper>(
        &mut self,
        asset_type: AssetType,
        idx: Size,
        helpers: &mut [H],
        method: &mut dyn OptimizationMethod,
        end_criteria: &EndCriteria,
        constraint: Option<Arc<dyn Constraint>>,
        weights: &[Real],
    ) -> Result<()> {
        ql_require!(
            asset_type == AssetType::Fx || asset_type == AssetType::Eq,
            "unsupported asset type {asset_type:?} for BS calibration"
        );
        let fix = self.move_parameter(asset_type, Some(0), idx, None)?;
        calibrate_model(self, helpers, method, end_criteria, constraint, weights, &fix)?;
        self.update();
        Ok(())
    }
}

impl CalibratedModel for CrossAssetModel {
    fn params(&self) -> Array {
        let mut out = Vec::with_capacity(self.total_num_parameters);
        for p in &self.parametrizations {
            let base = p.as_base();
            for k in 0..base.number_of_parameters() {
                if let Some(param) = base.parameter(k) {
                    out.extend_from_slice(param.params().as_slice());
                }
            }
        }
        Array::from_vec(out)
    }

    fn set_params(&mut self, params: &Array) -> Result<()> {
        ql_require!(
            params.len() == self.total_num_parameters,
            "parameter length mismatch: expected {}, got {}",
            self.total_num_parameters,
            params.len()
        );
        let slice = params.as_slice();
        let mut offset = 0;
        for p in &mut self.parametrizations {
            let base = p.as_base_mut();
            let n_params = base.number_of_parameters();
            for k in 0..n_params {
                if let Some(param) = base.parameter_mut(k) {
                    let sz = param.size();
                    let next = Array::from_vec(slice[offset..offset + sz].to_vec());
                    param.set_params(next)?;
                    offset += sz;
                }
            }
        }
        self.update();
        Ok(())
    }

    fn constraint_test(&self, params: &Array) -> bool {
        self.constraint().test(params)
    }

    fn constraint(&self) -> Arc<dyn Constraint> {
        Arc::new(NoConstraint)
    }

    fn record_calibration_result(&mut self, result: &CalibrationResult) {
        self.last_calibration = Some(result.clone());
    }
}

/// Thread-safe shared wrapper around [`CrossAssetModel`] allowing pricing engines
/// and calibration optimizers to observe live parameter updates without global state.
#[derive(Debug, Clone)]
pub struct SharedCrossAssetModel(Arc<RwLock<CrossAssetModel>>);

impl SharedCrossAssetModel {
    /// Wraps a [`CrossAssetModel`] for shared calibration and pricing.
    pub fn from_model(model: CrossAssetModel) -> Self {
        Self(Arc::new(RwLock::new(model)))
    }

    /// Wraps an existing `Arc<RwLock<CrossAssetModel>>`.
    pub fn new(inner: Arc<RwLock<CrossAssetModel>>) -> Self {
        Self(inner)
    }

    /// Underlying `Arc<RwLock<CrossAssetModel>>`.
    #[inline]
    pub const fn inner(&self) -> &Arc<RwLock<CrossAssetModel>> {
        &self.0
    }

    /// Clones a snapshot of the inner [`CrossAssetModel`].
    pub fn snapshot(&self) -> CrossAssetModel {
        self.0
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    #[expect(clippy::too_many_arguments, reason = "internal helper forwarding 7 calibration args plus param index")]
    fn calibrate_ir_lgm1f_iterative_param<H: CalibrationHelper>(
        &mut self,
        param_idx: Size,
        ccy: Size,
        helpers: &mut [H],
        method: &mut dyn OptimizationMethod,
        end_criteria: &EndCriteria,
        constraint: Option<&Arc<dyn Constraint>>,
        weights: &[Real],
    ) -> Result<()> {
        for i in 0..helpers.len() {
            let fix = {
                let guard = self.0.read().unwrap_or_else(PoisonError::into_inner);
                guard.move_parameter(AssetType::Ir, Some(param_idx), ccy, Some(i))?
            };
            let w = if weights.is_empty() {
                &[][..]
            } else {
                &weights[i..=i]
            };
            calibrate_model(
                self,
                &mut helpers[i..=i],
                method,
                end_criteria,
                constraint.cloned(),
                w,
                &fix,
            )?;
        }
        self.0
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .update();
        Ok(())
    }

    /// Calibrates LGM1F volatilities iteratively while live-updating shared engines.
    pub fn calibrate_ir_lgm1f_volatilities_iterative<H: CalibrationHelper>(
        &mut self,
        ccy: Size,
        helpers: &mut [H],
        method: &mut dyn OptimizationMethod,
        end_criteria: &EndCriteria,
        constraint: Option<&Arc<dyn Constraint>>,
        weights: &[Real],
    ) -> Result<()> {
        self.calibrate_ir_lgm1f_iterative_param(
            0,
            ccy,
            helpers,
            method,
            end_criteria,
            constraint,
            weights,
        )
    }

    /// Calibrates LGM1F reversions iteratively while live-updating shared engines.
    pub fn calibrate_ir_lgm1f_reversions_iterative<H: CalibrationHelper>(
        &mut self,
        ccy: Size,
        helpers: &mut [H],
        method: &mut dyn OptimizationMethod,
        end_criteria: &EndCriteria,
        constraint: Option<&Arc<dyn Constraint>>,
        weights: &[Real],
    ) -> Result<()> {
        self.calibrate_ir_lgm1f_iterative_param(
            1,
            ccy,
            helpers,
            method,
            end_criteria,
            constraint,
            weights,
        )
    }

    /// Calibrates LGM1F parameters globally while live-updating shared engines.
    pub fn calibrate_ir_lgm1f_global<H: CalibrationHelper>(
        &mut self,
        ccy: Size,
        helpers: &mut [H],
        method: &mut dyn OptimizationMethod,
        end_criteria: &EndCriteria,
        constraint: Option<Arc<dyn Constraint>>,
        weights: &[Real],
    ) -> Result<()> {
        let fix = {
            let guard = self.0.read().unwrap_or_else(PoisonError::into_inner);
            guard.move_parameter(AssetType::Ir, None, ccy, None)?
        };
        calibrate_model(self, helpers, method, end_criteria, constraint, weights, &fix)?;
        self.0
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .update();
        Ok(())
    }

    /// Calibrates BS volatilities iteratively for FX or EQ while live-updating shared engines.
    #[expect(clippy::too_many_arguments, reason = "matches CrossAssetModel::calibrate_bs_volatilities_iterative")]
    pub fn calibrate_bs_volatilities_iterative<H: CalibrationHelper>(
        &mut self,
        asset_type: AssetType,
        idx: Size,
        helpers: &mut [H],
        method: &mut dyn OptimizationMethod,
        end_criteria: &EndCriteria,
        constraint: Option<&Arc<dyn Constraint>>,
        weights: &[Real],
    ) -> Result<()> {
        ql_require!(
            asset_type == AssetType::Fx || asset_type == AssetType::Eq,
            "unsupported asset type {asset_type:?} for BS calibration"
        );
        for i in 0..helpers.len() {
            let fix = {
                let guard = self.0.read().unwrap_or_else(PoisonError::into_inner);
                guard.move_parameter(asset_type, Some(0), idx, Some(i))?
            };
            let w = if weights.is_empty() {
                &[][..]
            } else {
                &weights[i..=i]
            };
            calibrate_model(
                self,
                &mut helpers[i..=i],
                method,
                end_criteria,
                constraint.cloned(),
                w,
                &fix,
            )?;
        }
        self.0
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .update();
        Ok(())
    }
}

impl CalibratedModel for SharedCrossAssetModel {
    fn params(&self) -> Array {
        self.0
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .params()
    }

    fn set_params(&mut self, params: &Array) -> Result<()> {
        self.0
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .set_params(params)
    }

    fn constraint_test(&self, params: &Array) -> bool {
        self.0
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .constraint_test(params)
    }

    fn constraint(&self) -> Arc<dyn Constraint> {
        self.0
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .constraint()
    }

    fn record_calibration_result(&mut self, result: &CalibrationResult) {
        self.0
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .record_calibration_result(result);
    }
}

/// Evaluates calibration error for a single [`CalibrationHelper`] without requiring `CalibratedModel`.
pub fn calibration_error_type_default() -> CalibrationErrorType {
    CalibrationErrorType::RelativePriceError
}
