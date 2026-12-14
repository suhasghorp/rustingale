//! Convex monotone yield-curve interpolation matching
//! `ql/math/interpolations/convexmonotoneinterpolation.hpp`.

use crate::interpolations::interpolation::{
    GridData, Interpolation, InterpolationImpl, Interpolator, impl_interpolation1d_boilerplate,
};
use rustingale_core::{QlError, Real, Result, Size, ql_require};

/// Precomputed piecewise section helper for [`ConvexMonotoneInterpolation`].
#[derive(Debug, Clone)]
pub struct SectionHelper(SectionHelperKind);

#[derive(Debug, Clone)]
enum SectionHelperKind {
    EverywhereConstant {
        val: Real,
        prev_primitive: Real,
        x_prev: Real,
    },
    ConstantGrad {
        f_prev: Real,
        prev_primitive: Real,
        x_prev: Real,
        f_grad: Real,
        f_next: Real,
    },
    ConvexMonotone2 {
        x_prev: Real,
        x_scaling: Real,
        g_prev: Real,
        g_next: Real,
        f_average: Real,
        eta2: Real,
        prev_primitive: Real,
    },
    ConvexMonotone3 {
        x_prev: Real,
        x_scaling: Real,
        g_prev: Real,
        g_next: Real,
        f_average: Real,
        eta3: Real,
        prev_primitive: Real,
    },
    ConvexMonotone4 {
        x_prev: Real,
        x_scaling: Real,
        g_prev: Real,
        g_next: Real,
        f_average: Real,
        eta4: Real,
        prev_primitive: Real,
        a: Real,
        split_region: bool,
        x_ratio: Real,
        x2: Real,
        x3: Real,
    },
    Quadratic {
        x_prev: Real,
        f_next: Real,
        prev_primitive: Real,
        x_scaling: Real,
        a: Real,
        b: Real,
        c: Real,
    },
    QuadraticMin {
        x1: Real,
        x2: Real,
        x3: Real,
        x4: Real,
        a: Real,
        b: Real,
        c: Real,
        primitive1: Real,
        primitive2: Real,
        f_next: Real,
        x_scaling: Real,
        x_ratio: Real,
        split_region: bool,
    },
    Combo {
        quadraticity: Real,
        quadratic_helper: Box<SectionHelperKind>,
        conv_mono_helper: Box<SectionHelperKind>,
    },
}

impl SectionHelper {
    fn value(&self, x: Real) -> Real {
        self.0.value(x)
    }

    fn primitive(&self, x: Real) -> Real {
        self.0.primitive(x)
    }

    fn f_next(&self) -> Real {
        self.0.f_next()
    }
}

impl SectionHelperKind {
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    fn new_cm4(
        x_prev: Real,
        x_next: Real,
        g_prev: Real,
        g_next: Real,
        f_average: Real,
        eta4: Real,
        prev_primitive: Real,
        force_positive: bool,
    ) -> Self {
        let x_scaling = x_next - x_prev;
        let a = -0.5 * (eta4 * g_prev + (1.0 - eta4) * g_next);
        if force_positive && a + f_average <= 0.0 {
            let f_prev = g_prev + f_average;
            let f_next = g_next + f_average;
            let reqd_shift = (eta4 * f_prev + (1.0 - eta4) * f_next) / 3.0 - f_average;
            let reqd_period = reqd_shift * x_scaling / (f_average + reqd_shift);
            let x_adjust = x_scaling - reqd_period;
            let x_ratio = x_adjust / x_scaling;

            let f_average = f_average + reqd_shift;
            let g_next = f_next - f_average;
            let g_prev = f_prev - f_average;
            let a = -(eta4 * g_prev + (1.0 - eta4) * g_next) / 2.0;
            let x2 = x_prev + x_adjust * eta4;
            let x3 = x_prev + x_scaling - x_adjust * (1.0 - eta4);
            Self::ConvexMonotone4 {
                x_prev,
                x_scaling,
                g_prev,
                g_next,
                f_average,
                eta4,
                prev_primitive,
                a,
                split_region: true,
                x_ratio,
                x2,
                x3,
            }
        } else {
            Self::ConvexMonotone4 {
                x_prev,
                x_scaling,
                g_prev,
                g_next,
                f_average,
                eta4,
                prev_primitive,
                a,
                split_region: false,
                x_ratio: 1.0,
                x2: 0.0,
                x3: 0.0,
            }
        }
    }

    fn new_quadratic(
        x_prev: Real,
        x_next: Real,
        f_prev: Real,
        f_next: Real,
        f_average: Real,
        prev_primitive: Real,
    ) -> Self {
        let a = 3.0 * f_prev + 3.0 * f_next - 6.0 * f_average;
        let b = -(4.0 * f_prev + 2.0 * f_next - 6.0 * f_average);
        let c = f_prev;
        let x_scaling = x_next - x_prev;
        Self::Quadratic {
            x_prev,
            f_next,
            prev_primitive,
            x_scaling,
            a,
            b,
            c,
        }
    }

    fn new_quadratic_min(
        x_prev: Real,
        x_next: Real,
        f_prev: Real,
        f_next: Real,
        f_average: Real,
        prev_primitive: Real,
    ) -> Self {
        let mut a = 3.0 * f_prev + 3.0 * f_next - 6.0 * f_average;
        let mut b = -(4.0 * f_prev + 2.0 * f_next - 6.0 * f_average);
        let mut c = f_prev;
        let d = b * b - 4.0 * a * c;
        let mut x_scaling = x_next - x_prev;
        let mut split_region = false;
        let mut x2 = 0.0;
        let mut x3 = 0.0;
        let mut primitive2 = 0.0;
        let mut x_ratio = 1.0;

        if d > 0.0 {
            let a_av = 36.0;
            let b_av = -24.0 * (f_prev + f_next);
            let c_av = 4.0 * (f_prev * f_prev + f_prev * f_next + f_next * f_next);
            let d_av = b_av * b_av - 4.0 * a_av * c_av;
            if d_av >= 0.0 {
                split_region = true;
                let av_root = (-b_av - d_av.sqrt()) / (2.0 * a_av);
                x_ratio = f_average / av_root;
                x_scaling *= x_ratio;

                a = 3.0 * f_prev + 3.0 * f_next - 6.0 * av_root;
                b = -(4.0 * f_prev + 2.0 * f_next - 6.0 * av_root);
                c = f_prev;
                let x_root = -b / (2.0 * a);
                x2 = x_prev + x_ratio * (x_next - x_prev) * x_root;
                x3 = x_next - x_ratio * (x_next - x_prev) * (1.0 - x_root);
                primitive2 = prev_primitive
                    + x_scaling * (a / 3.0 * x_root * x_root + b / 2.0 * x_root + c) * x_root;
            }
        }

        Self::QuadraticMin {
            x1: x_prev,
            x2,
            x3,
            x4: x_next,
            a,
            b,
            c,
            primitive1: prev_primitive,
            primitive2,
            f_next,
            x_scaling,
            x_ratio,
            split_region,
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "direct port of QuantLib C++ algorithm"
    )]
    fn value(&self, x: Real) -> Real {
        match self {
            Self::EverywhereConstant { val, .. } => *val,
            Self::ConstantGrad {
                f_prev,
                x_prev,
                f_grad,
                ..
            } => f_prev + (x - x_prev) * f_grad,
            Self::ConvexMonotone2 {
                x_prev,
                x_scaling,
                g_prev,
                g_next,
                f_average,
                eta2,
                ..
            } => {
                let x_val = (x - x_prev) / x_scaling;
                if x_val <= *eta2 {
                    f_average + g_prev
                } else {
                    f_average
                        + g_prev
                        + (g_next - g_prev) / ((1.0 - eta2) * (1.0 - eta2))
                            * (x_val - eta2)
                            * (x_val - eta2)
                }
            }
            Self::ConvexMonotone3 {
                x_prev,
                x_scaling,
                g_prev,
                g_next,
                f_average,
                eta3,
                ..
            } => {
                let x_val = (x - x_prev) / x_scaling;
                if x_val <= *eta3 {
                    f_average
                        + g_next
                        + (g_prev - g_next) / (eta3 * eta3) * (eta3 - x_val) * (eta3 - x_val)
                } else {
                    f_average + g_next
                }
            }
            Self::ConvexMonotone4 {
                x_prev,
                x_scaling,
                g_prev,
                g_next,
                f_average,
                eta4,
                a,
                split_region,
                x_ratio,
                x2,
                x3,
                ..
            } => {
                let mut x_val = (x - x_prev) / x_scaling;
                if !split_region {
                    if x_val <= *eta4 {
                        f_average
                            + a
                            + (g_prev - a) * (eta4 - x_val) * (eta4 - x_val) / (eta4 * eta4)
                    } else {
                        f_average
                            + a
                            + (g_next - a) * (x_val - eta4) * (x_val - eta4)
                                / ((1.0 - eta4) * (1.0 - eta4))
                    }
                } else if x <= *x2 {
                    x_val /= x_ratio;
                    f_average + a + (g_prev - a) * (eta4 - x_val) * (eta4 - x_val) / (eta4 * eta4)
                } else if x < *x3 {
                    0.0
                } else {
                    x_val = 1.0 - (1.0 - x_val) / x_ratio;
                    f_average
                        + a
                        + (g_next - a) * (x_val - eta4) * (x_val - eta4)
                            / ((1.0 - eta4) * (1.0 - eta4))
                }
            }
            Self::Quadratic {
                x_prev,
                x_scaling,
                a,
                b,
                c,
                ..
            } => {
                let x_val = (x - x_prev) / x_scaling;
                a * x_val * x_val + b * x_val + c
            }
            Self::QuadraticMin {
                x1,
                x2,
                x3,
                x4,
                a,
                b,
                c,
                x_ratio,
                split_region,
                ..
            } => {
                let mut x_val = (x - x1) / (x4 - x1);
                if *split_region {
                    if x <= *x2 {
                        x_val /= x_ratio;
                    } else if x < *x3 {
                        return 0.0;
                    } else {
                        x_val = 1.0 - (1.0 - x_val) / x_ratio;
                    }
                }
                c + b * x_val + a * x_val * x_val
            }
            Self::Combo {
                quadraticity,
                quadratic_helper,
                conv_mono_helper,
            } => {
                quadraticity * quadratic_helper.value(x)
                    + (1.0 - quadraticity) * conv_mono_helper.value(x)
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "direct port of QuantLib C++ algorithm"
    )]
    fn primitive(&self, x: Real) -> Real {
        match self {
            Self::EverywhereConstant {
                val,
                prev_primitive,
                x_prev,
            } => prev_primitive + (x - x_prev) * val,
            Self::ConstantGrad {
                f_prev,
                prev_primitive,
                x_prev,
                f_grad,
                ..
            } => prev_primitive + (x - x_prev) * (f_prev + 0.5 * (x - x_prev) * f_grad),
            Self::ConvexMonotone2 {
                x_prev,
                x_scaling,
                g_prev,
                g_next,
                f_average,
                eta2,
                prev_primitive,
            } => {
                let x_val = (x - x_prev) / x_scaling;
                if x_val <= *eta2 {
                    prev_primitive + x_scaling * (f_average * x_val + g_prev * x_val)
                } else {
                    prev_primitive
                        + x_scaling
                            * (f_average * x_val
                                + g_prev * x_val
                                + (g_next - g_prev) / ((1.0 - eta2) * (1.0 - eta2))
                                    * (1.0 / 3.0 * (x_val * x_val * x_val - eta2 * eta2 * eta2)
                                        - eta2 * x_val * x_val
                                        + eta2 * eta2 * x_val))
                }
            }
            Self::ConvexMonotone3 {
                x_prev,
                x_scaling,
                g_prev,
                g_next,
                f_average,
                eta3,
                prev_primitive,
            } => {
                let x_val = (x - x_prev) / x_scaling;
                if x_val <= *eta3 {
                    prev_primitive
                        + x_scaling
                            * (f_average * x_val
                                + g_next * x_val
                                + (g_prev - g_next) / (eta3 * eta3)
                                    * (1.0 / 3.0 * x_val * x_val * x_val - eta3 * x_val * x_val
                                        + eta3 * eta3 * x_val))
                } else {
                    prev_primitive
                        + x_scaling
                            * (f_average * x_val
                                + g_next * x_val
                                + (g_prev - g_next) / (eta3 * eta3)
                                    * (1.0 / 3.0 * eta3 * eta3 * eta3))
                }
            }
            Self::ConvexMonotone4 {
                x_prev,
                x_scaling,
                g_prev,
                g_next,
                f_average,
                eta4,
                prev_primitive,
                a,
                split_region,
                x_ratio,
                x2,
                x3,
            } => {
                let mut x_val = (x - x_prev) / x_scaling;
                if !split_region {
                    if x_val <= *eta4 {
                        prev_primitive
                            + x_scaling
                                * (f_average
                                    + a
                                    + (g_prev - a) / (eta4 * eta4)
                                        * (eta4 * eta4 - eta4 * x_val + 1.0 / 3.0 * x_val * x_val))
                                * x_val
                    } else {
                        prev_primitive
                            + x_scaling
                                * (f_average * x_val
                                    + a * x_val
                                    + (g_prev - a) * (1.0 / 3.0 * eta4)
                                    + (g_next - a) / ((1.0 - eta4) * (1.0 - eta4))
                                        * (1.0 / 3.0 * x_val * x_val * x_val
                                            - eta4 * x_val * x_val
                                            + eta4 * eta4 * x_val
                                            - 1.0 / 3.0 * eta4 * eta4 * eta4))
                    }
                } else if x <= *x2 {
                    x_val /= x_ratio;
                    prev_primitive
                        + x_scaling
                            * x_ratio
                            * (f_average
                                + a
                                + (g_prev - a) / (eta4 * eta4)
                                    * (eta4 * eta4 - eta4 * x_val + 1.0 / 3.0 * x_val * x_val))
                            * x_val
                } else if x <= *x3 {
                    prev_primitive
                        + x_scaling
                            * x_ratio
                            * (f_average * eta4
                                + a * eta4
                                + (g_prev - a) / (eta4 * eta4) * (1.0 / 3.0 * eta4 * eta4 * eta4))
                } else {
                    x_val = 1.0 - (1.0 - x_val) / x_ratio;
                    prev_primitive
                        + x_scaling
                            * x_ratio
                            * (f_average * x_val
                                + a * x_val
                                + (g_prev - a) * (1.0 / 3.0 * eta4)
                                + (g_next - a) / ((1.0 - eta4) * (1.0 - eta4))
                                    * (1.0 / 3.0 * x_val * x_val * x_val - eta4 * x_val * x_val
                                        + eta4 * eta4 * x_val
                                        - 1.0 / 3.0 * eta4 * eta4 * eta4))
                }
            }
            Self::Quadratic {
                x_prev,
                prev_primitive,
                x_scaling,
                a,
                b,
                c,
                ..
            } => {
                let x_val = (x - x_prev) / x_scaling;
                prev_primitive + x_scaling * (a / 3.0 * x_val * x_val + b / 2.0 * x_val + c) * x_val
            }
            Self::QuadraticMin {
                x1,
                x2,
                x3,
                x4,
                a,
                b,
                c,
                primitive1,
                primitive2,
                x_scaling,
                x_ratio,
                split_region,
                ..
            } => {
                let mut x_val = (x - x1) / (x4 - x1);
                if *split_region {
                    if x < *x2 {
                        x_val /= x_ratio;
                    } else if x < *x3 {
                        return *primitive2;
                    } else {
                        x_val = 1.0 - (1.0 - x_val) / x_ratio;
                    }
                }
                primitive1 + x_scaling * (a / 3.0 * x_val * x_val + b / 2.0 * x_val + c) * x_val
            }
            Self::Combo {
                quadraticity,
                quadratic_helper,
                conv_mono_helper,
            } => {
                quadraticity * quadratic_helper.primitive(x)
                    + (1.0 - quadraticity) * conv_mono_helper.primitive(x)
            }
        }
    }

    fn f_next(&self) -> Real {
        match self {
            Self::EverywhereConstant { val, .. } => *val,
            Self::ConstantGrad { f_next, .. }
            | Self::Quadratic { f_next, .. }
            | Self::QuadraticMin { f_next, .. } => *f_next,
            Self::ConvexMonotone2 {
                f_average, g_next, ..
            }
            | Self::ConvexMonotone3 {
                f_average, g_next, ..
            }
            | Self::ConvexMonotone4 {
                f_average, g_next, ..
            } => f_average + g_next,
            Self::Combo {
                quadraticity,
                quadratic_helper,
                conv_mono_helper,
            } => {
                quadraticity * quadratic_helper.f_next()
                    + (1.0 - quadraticity) * conv_mono_helper.f_next()
            }
        }
    }
}

/// Map of section end `x` coordinates to precomputed [`SectionHelper`] segments.
pub type HelperMap = Vec<(Real, SectionHelper)>;

/// Convex monotone interpolation implementation.
#[derive(Debug, Clone)]
pub(crate) struct ConvexMonotoneImpl {
    grid: GridData,
    section_helpers: HelperMap,
    pre_section_helpers: HelperMap,
    extrapolation_helper: Option<SectionHelper>,
    force_positive: bool,
    constant_last_period: bool,
    quadraticity: Real,
    monotonicity: Real,
    length: Size,
}

impl ConvexMonotoneImpl {
    fn new(
        x: Vec<Real>,
        y: Vec<Real>,
        quadraticity: Real,
        monotonicity: Real,
        force_positive: bool,
        constant_last_period: bool,
        pre_existing_helpers: HelperMap,
    ) -> Result<Self> {
        let grid = GridData::new(x, y, ConvexMonotone::REQUIRED_POINTS)?;
        let length = grid.len();
        ql_require!(
            (0.0..=1.0).contains(&monotonicity),
            "Monotonicity must lie between 0 and 1"
        );
        ql_require!(
            (0.0..=1.0).contains(&quadraticity),
            "Quadraticity must lie between 0 and 1"
        );
        ql_require!(
            length >= 2,
            "Single point provided, not supported by convex monotone method as first point is ignored"
        );
        ql_require!(
            length > pre_existing_helpers.len() + 1,
            "Too many existing helpers have been supplied"
        );

        Ok(Self {
            grid,
            section_helpers: Vec::new(),
            pre_section_helpers: pre_existing_helpers,
            extrapolation_helper: None,
            force_positive,
            constant_last_period,
            quadraticity,
            monotonicity,
            length,
        })
    }

    fn get_existing_helpers(&self) -> HelperMap {
        let mut ret = self.section_helpers.clone();
        if self.constant_last_period {
            let last_x = self.grid.x[self.length - 1];
            ret.retain(|(k, _)| (*k - last_x).abs() > 0.0);
        }
        ret
    }
}

impl InterpolationImpl for ConvexMonotoneImpl {
    #[expect(
        clippy::float_cmp,
        reason = "exact sentinel or endpoint float comparison"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "direct port of QuantLib C++ algorithm"
    )]
    fn update(&mut self) -> Result<()> {
        self.section_helpers.clear();
        if self.length == 2 {
            let single_helper = SectionHelper(SectionHelperKind::EverywhereConstant {
                val: self.grid.y[1],
                prev_primitive: 0.0,
                x_prev: self.grid.x[0],
            });
            self.section_helpers
                .push((self.grid.x[1], single_helper.clone()));
            self.extrapolation_helper = Some(single_helper);
            return Ok(());
        }

        let mut f = vec![0.0; self.length];
        self.section_helpers = self.pre_section_helpers.clone();
        let start_point = self.section_helpers.len() + 1;

        for i in start_point..self.length - 1 {
            let dx_prev = self.grid.x[i] - self.grid.x[i - 1];
            let dx = self.grid.x[i + 1] - self.grid.x[i];
            f[i] = dx / (dx + dx_prev) * self.grid.y[i]
                + dx_prev / (dx + dx_prev) * self.grid.y[i + 1];
        }

        if start_point > 1 {
            f[start_point - 1] = self
                .pre_section_helpers
                .last()
                .expect("start_point > 1 implies non-empty pre_section_helpers")
                .1
                .f_next();
        }
        if start_point == 1 {
            f[0] = 1.5 * self.grid.y[1] - 0.5 * f[1];
        }

        f[self.length - 1] = 1.5 * self.grid.y[self.length - 1] - 0.5 * f[self.length - 2];

        if self.force_positive {
            if f[0] < 0.0 {
                f[0] = 0.0;
            }
            if f[self.length - 1] < 0.0 {
                f[self.length - 1] = 0.0;
            }
        }

        let mut primitive = 0.0;
        for i in 0..start_point - 1 {
            primitive += self.grid.y[i + 1] * (self.grid.x[i + 1] - self.grid.x[i]);
        }

        let end_point = if self.constant_last_period {
            self.length - 1
        } else {
            self.length
        };

        for i in start_point..end_point {
            let g_prev = f[i - 1] - self.grid.y[i];
            let g_next = f[i] - self.grid.y[i];

            if g_prev.abs() < 1.0e-14 && g_next.abs() < 1.0e-14 {
                let single_helper = SectionHelper(SectionHelperKind::ConstantGrad {
                    f_prev: f[i - 1],
                    prev_primitive: primitive,
                    x_prev: self.grid.x[i - 1],
                    f_grad: (f[i] - f[i - 1]) / (self.grid.x[i] - self.grid.x[i - 1]),
                    f_next: f[i],
                });
                self.section_helpers.push((self.grid.x[i], single_helper));
            } else {
                let mut quadraticity = self.quadraticity;
                let mut quadratic_helper: Option<SectionHelperKind> = None;
                let mut conv_monotone_helper: Option<SectionHelperKind> = None;

                if self.quadraticity > 0.0 {
                    quadratic_helper = Some(
                        if g_prev >= -2.0 * g_next && g_prev > -0.5 * g_next && self.force_positive
                        {
                            SectionHelperKind::new_quadratic_min(
                                self.grid.x[i - 1],
                                self.grid.x[i],
                                f[i - 1],
                                f[i],
                                self.grid.y[i],
                                primitive,
                            )
                        } else {
                            SectionHelperKind::new_quadratic(
                                self.grid.x[i - 1],
                                self.grid.x[i],
                                f[i - 1],
                                f[i],
                                self.grid.y[i],
                                primitive,
                            )
                        },
                    );
                }

                if self.quadraticity < 1.0 {
                    if (g_prev > 0.0 && -0.5 * g_prev >= g_next && g_next >= -2.0 * g_prev)
                        || (g_prev < 0.0 && -0.5 * g_prev <= g_next && g_next <= -2.0 * g_prev)
                    {
                        quadraticity = 1.0;
                        if self.quadraticity == 0.0 {
                            quadratic_helper = Some(if self.force_positive {
                                SectionHelperKind::new_quadratic_min(
                                    self.grid.x[i - 1],
                                    self.grid.x[i],
                                    f[i - 1],
                                    f[i],
                                    self.grid.y[i],
                                    primitive,
                                )
                            } else {
                                SectionHelperKind::new_quadratic(
                                    self.grid.x[i - 1],
                                    self.grid.x[i],
                                    f[i - 1],
                                    f[i],
                                    self.grid.y[i],
                                    primitive,
                                )
                            });
                        }
                    } else if (g_prev < 0.0 && g_next > -2.0 * g_prev)
                        || (g_prev > 0.0 && g_next < -2.0 * g_prev)
                    {
                        let eta = (g_next + 2.0 * g_prev) / (g_next - g_prev);
                        let b2 = f64::midpoint(1.0, self.monotonicity);
                        if eta < b2 {
                            conv_monotone_helper = Some(SectionHelperKind::ConvexMonotone2 {
                                x_prev: self.grid.x[i - 1],
                                x_scaling: self.grid.x[i] - self.grid.x[i - 1],
                                g_prev,
                                g_next,
                                f_average: self.grid.y[i],
                                eta2: eta,
                                prev_primitive: primitive,
                            });
                        } else {
                            conv_monotone_helper = Some(SectionHelperKind::new_cm4(
                                self.grid.x[i - 1],
                                self.grid.x[i],
                                g_prev,
                                g_next,
                                self.grid.y[i],
                                b2,
                                primitive,
                                self.force_positive,
                            ));
                        }
                    } else if (g_prev > 0.0 && g_next < 0.0 && g_next > -0.5 * g_prev)
                        || (g_prev < 0.0 && g_next > 0.0 && g_next < -0.5 * g_prev)
                    {
                        let eta = g_next / (g_next - g_prev) * 3.0;
                        let b3 = (1.0 - self.monotonicity) / 2.0;
                        if eta > b3 {
                            conv_monotone_helper = Some(SectionHelperKind::ConvexMonotone3 {
                                x_prev: self.grid.x[i - 1],
                                x_scaling: self.grid.x[i] - self.grid.x[i - 1],
                                g_prev,
                                g_next,
                                f_average: self.grid.y[i],
                                eta3: eta,
                                prev_primitive: primitive,
                            });
                        } else {
                            conv_monotone_helper = Some(SectionHelperKind::new_cm4(
                                self.grid.x[i - 1],
                                self.grid.x[i],
                                g_prev,
                                g_next,
                                self.grid.y[i],
                                b3,
                                primitive,
                                self.force_positive,
                            ));
                        }
                    } else {
                        let b2 = f64::midpoint(1.0, self.monotonicity);
                        let b3 = (1.0 - self.monotonicity) / 2.0;
                        let eta = (g_next / (g_prev + g_next)).clamp(b3, b2);
                        conv_monotone_helper = Some(SectionHelperKind::new_cm4(
                            self.grid.x[i - 1],
                            self.grid.x[i],
                            g_prev,
                            g_next,
                            self.grid.y[i],
                            eta,
                            primitive,
                            self.force_positive,
                        ));
                    }
                }

                let helper = if quadraticity == 1.0 {
                    SectionHelper(quadratic_helper.expect("quadratic_helper must exist"))
                } else if quadraticity == 0.0 {
                    SectionHelper(conv_monotone_helper.expect("conv_monotone_helper must exist"))
                } else {
                    SectionHelper(SectionHelperKind::Combo {
                        quadraticity,
                        quadratic_helper: Box::new(
                            quadratic_helper.expect("quadratic_helper must exist"),
                        ),
                        conv_mono_helper: Box::new(
                            conv_monotone_helper.expect("conv_monotone_helper must exist"),
                        ),
                    })
                };
                self.section_helpers.push((self.grid.x[i], helper));
            }
            primitive += self.grid.y[i] * (self.grid.x[i] - self.grid.x[i - 1]);
        }

        if self.constant_last_period {
            let helper = SectionHelper(SectionHelperKind::EverywhereConstant {
                val: self.grid.y[self.length - 1],
                prev_primitive: primitive,
                x_prev: self.grid.x[self.length - 2],
            });
            self.section_helpers
                .push((self.grid.x[self.length - 1], helper.clone()));
            self.extrapolation_helper = Some(helper);
        } else {
            let x_end = self.grid.x[self.length - 1];
            let end_val = self
                .section_helpers
                .last()
                .expect("section_helpers must be non-empty")
                .1
                .value(x_end);
            self.extrapolation_helper =
                Some(SectionHelper(SectionHelperKind::EverywhereConstant {
                    val: end_val,
                    prev_primitive: primitive,
                    x_prev: x_end,
                }));
        }
        Ok(())
    }

    fn x_min(&self) -> Real {
        self.grid.x_min()
    }

    fn x_max(&self) -> Real {
        self.grid.x_max()
    }

    fn x_values(&self) -> &[Real] {
        &self.grid.x
    }

    fn y_values(&self) -> &[Real] {
        &self.grid.y
    }

    fn is_in_range(&self, x: Real) -> bool {
        self.grid.is_in_range(x)
    }

    fn value(&self, x: Real) -> Result<Real> {
        if x >= self.grid.x[self.length - 1] {
            return Ok(self
                .extrapolation_helper
                .as_ref()
                .expect("extrapolation_helper initialized in update")
                .value(x));
        }
        let idx = self.section_helpers.partition_point(|(k, _)| *k <= x);
        Ok(self.section_helpers[idx].1.value(x))
    }

    fn primitive(&self, x: Real) -> Result<Real> {
        if x >= self.grid.x[self.length - 1] {
            return Ok(self
                .extrapolation_helper
                .as_ref()
                .expect("extrapolation_helper initialized in update")
                .primitive(x));
        }
        let idx = self.section_helpers.partition_point(|(k, _)| *k <= x);
        Ok(self.section_helpers[idx].1.primitive(x))
    }

    fn derivative(&self, _x: Real) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "Convex-monotone spline derivative not implemented".to_string(),
        ))
    }

    fn second_derivative(&self, _x: Real) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "Convex-monotone spline second derivative not implemented".to_string(),
        ))
    }

    fn set_y_values(&mut self, y: Vec<Real>) -> Result<()> {
        self.grid.set_y(y)
    }

    fn clone_box(&self) -> Box<dyn InterpolationImpl> {
        Box::new(self.clone())
    }
}

/// Convex monotone yield-curve interpolation (`QuantLib::ConvexMonotoneInterpolation`).
#[derive(Debug, Clone)]
pub struct ConvexMonotoneInterpolation {
    impl_: ConvexMonotoneImpl,
    extrapolate: bool,
}

impl ConvexMonotoneInterpolation {
    /// Creates and initializes a `ConvexMonotoneInterpolation`.
    pub fn new(
        x: Vec<Real>,
        y: Vec<Real>,
        quadraticity: Real,
        monotonicity: Real,
        force_positive: bool,
        flat_final_period: bool,
        pre_existing_helpers: HelperMap,
    ) -> Result<Self> {
        Self::with_update(
            x,
            y,
            quadraticity,
            monotonicity,
            force_positive,
            flat_final_period,
            pre_existing_helpers,
            true,
        )
    }

    /// Creates a `ConvexMonotoneInterpolation`, optionally deferring `update()`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn with_update(
        x: Vec<Real>,
        y: Vec<Real>,
        quadraticity: Real,
        monotonicity: Real,
        force_positive: bool,
        flat_final_period: bool,
        pre_existing_helpers: HelperMap,
        update: bool,
    ) -> Result<Self> {
        let mut impl_ = ConvexMonotoneImpl::new(
            x,
            y,
            quadraticity,
            monotonicity,
            force_positive,
            flat_final_period,
            pre_existing_helpers,
        )?;
        if update {
            impl_.update()?;
        }
        Ok(Self {
            impl_,
            extrapolate: false,
        })
    }

    /// Returns the existing section helpers for incremental local bootstrapping.
    pub fn existing_helpers(&self) -> HelperMap {
        self.impl_.get_existing_helpers()
    }
}

impl_interpolation1d_boilerplate!(ConvexMonotoneInterpolation, ConvexMonotoneImpl);

/// Convex-monotone interpolation factory and traits (`QuantLib::ConvexMonotone`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConvexMonotone {
    quadraticity: Real,
    monotonicity: Real,
    force_positive: bool,
}

impl Default for ConvexMonotone {
    fn default() -> Self {
        Self::new(0.3, 0.7, true)
    }
}

impl ConvexMonotone {
    /// Whether this scheme is global (`true`).
    pub const GLOBAL: bool = true;
    /// Minimum number of points required (`2`).
    pub const REQUIRED_POINTS: Size = 2;
    /// Data size adjustment (`1`).
    pub const DATA_SIZE_ADJUSTMENT: Size = 1;

    /// Creates a `ConvexMonotone` interpolation factory.
    pub const fn new(quadraticity: Real, monotonicity: Real, force_positive: bool) -> Self {
        Self {
            quadraticity,
            monotonicity,
            force_positive,
        }
    }

    /// Performs local incremental interpolation matching `ConvexMonotone::localInterpolate`.
    pub fn local_interpolate(
        &self,
        x: Vec<Real>,
        y: Vec<Real>,
        localisation: Size,
        prev_interpolation: Option<&ConvexMonotoneInterpolation>,
        final_size: Size,
    ) -> Result<ConvexMonotoneInterpolation> {
        let length = x.len();
        let flat_final = length != final_size;
        if length - localisation == 1 || prev_interpolation.is_none() {
            return ConvexMonotoneInterpolation::new(
                x,
                y,
                self.quadraticity,
                self.monotonicity,
                self.force_positive,
                flat_final,
                Vec::new(),
            );
        }
        let helpers = prev_interpolation
            .expect("checked Some above")
            .existing_helpers();
        ConvexMonotoneInterpolation::new(
            x,
            y,
            self.quadraticity,
            self.monotonicity,
            self.force_positive,
            flat_final,
            helpers,
        )
    }
}

impl Interpolator for ConvexMonotone {
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        Ok(ConvexMonotoneInterpolation::new(
            x,
            y,
            self.quadraticity,
            self.monotonicity,
            self.force_positive,
            false,
            Vec::new(),
        )?
        .into_interpolation())
    }

    fn interpolate_without_update(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        Ok(ConvexMonotoneInterpolation::with_update(
            x,
            y,
            self.quadraticity,
            self.monotonicity,
            self.force_positive,
            false,
            Vec::new(),
            false,
        )?
        .into_interpolation())
    }

    fn is_global(&self) -> bool {
        Self::GLOBAL
    }

    fn required_points(&self) -> Size {
        Self::REQUIRED_POINTS
    }
}
