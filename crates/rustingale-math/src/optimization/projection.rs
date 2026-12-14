//! Parameter projection utilities matching `ql/math/optimization/projection.{hpp,cpp}`.

use crate::array::Array;
use rustingale_core::{Result, Size, ql_require};

/// Projects a full parameter vector onto a subset of free parameters and includes
/// free parameters back into the full parameter vector (`QuantLib::Projection`).
#[derive(Debug, Clone, PartialEq)]
pub struct Projection {
    num_free: Size,
    fixed_values: Array,
    fix_mask: Vec<bool>,
}

impl Projection {
    /// Creates a `Projection` from `parameter_values` and `fix_parameters` mask.
    ///
    /// If `fix_parameters` is empty, all parameters are treated as free.
    pub fn new(parameter_values: &Array, mut fix_parameters: Vec<bool>) -> Result<Self> {
        if fix_parameters.is_empty() {
            fix_parameters = vec![false; parameter_values.len()];
        }
        ql_require!(
            parameter_values.len() == fix_parameters.len(),
            "fixedParameters_.size()!=parametersFreedoms_.size()"
        );
        let num_free = fix_parameters.iter().filter(|&&fixed| !fixed).count();
        ql_require!(num_free > 0, "numberOfFreeParameters==0");
        Ok(Self {
            num_free,
            fixed_values: parameter_values.clone(),
            fix_mask: fix_parameters,
        })
    }

    /// Number of free (unfixed) parameters.
    pub const fn number_of_free_parameters(&self) -> Size {
        self.num_free
    }

    /// Returns the subset of free parameters corresponding to `parameters`.
    pub fn project(&self, parameters: &Array) -> Result<Array> {
        ql_require!(
            parameters.len() == self.fix_mask.len(),
            "parameters.size()!=parametersFreedoms_.size()"
        );
        let mut projected = Array::new(self.num_free);
        let mut i = 0;
        for (j, &fixed) in self.fix_mask.iter().enumerate() {
            if !fixed {
                projected[i] = parameters[j];
                i += 1;
            }
        }
        Ok(projected)
    }

    /// Returns the full parameter vector obtained by substituting `projected_parameters`
    /// into the free slots of `fixed_parameters`.
    pub fn include(&self, projected_parameters: &Array) -> Result<Array> {
        ql_require!(
            projected_parameters.len() == self.num_free,
            "projectedParameters.size()!=numberOfFreeParameters"
        );
        let mut y = self.fixed_values.clone();
        let mut i = 0;
        for (j, &fixed) in self.fix_mask.iter().enumerate() {
            if !fixed {
                y[j] = projected_parameters[i];
                i += 1;
            }
        }
        Ok(y)
    }
}
