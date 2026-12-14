//! Brownian bridge path construction matching `ql/methods/montecarlo/brownianbridge.{hpp,cpp}`.

use rustingale_core::{QlError, Real, Result, Size, Time};

/// Builds Wiener process paths using Gaussian variates (`QuantLib::BrownianBridge`).
///
/// Generates normalized (unit-variance) paths as sequences of variations. To obtain
/// the actual increments of a Wiener process, multiply each returned variation by
/// `sqrt(dt[i])`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BrownianBridge {
    size: Size,
    t: Vec<Time>,
    inv_sqrtdt: Vec<Real>,
    bridge_index: Vec<Size>,
    left_index: Vec<Size>,
    right_index: Vec<Size>,
    left_weight: Vec<Real>,
    right_weight: Vec<Real>,
    std_dev: Vec<Real>,
}

impl BrownianBridge {
    /// Creates a Brownian bridge with `steps` unit-length steps (`t = [1, 2, ..., steps]`).
    pub fn new(steps: Size) -> Result<Self> {
        if steps == 0 {
            return Err(QlError::InvalidArgument(
                "BrownianBridge requires at least 1 step".into(),
            ));
        }
        let t: Vec<Time> = (1..=steps).map(|i| i as Time).collect();
        Ok(Self::build(t))
    }

    /// Creates a Brownian bridge from step times `times`.
    ///
    /// The starting time `0.0` is assumed and must not be included in `times`.
    pub fn from_times(times: &[Time]) -> Result<Self> {
        if times.is_empty() {
            return Err(QlError::InvalidArgument(
                "BrownianBridge requires non-empty times".into(),
            ));
        }
        if !times[0].is_finite() || times[0] <= 0.0 {
            return Err(QlError::InvalidArgument(
                "BrownianBridge step times must be finite and strictly positive".into(),
            ));
        }
        for w in times.windows(2) {
            if !w[1].is_finite() || w[1] <= w[0] {
                return Err(QlError::InvalidArgument(
                    "BrownianBridge step times must be finite and strictly increasing".into(),
                ));
            }
        }
        Ok(Self::build(times.to_vec()))
    }

    /// Creates a Brownian bridge from a time grid slice whose first element is `0.0`
    /// (matching `QuantLib::BrownianBridge(const TimeGrid&)`).
    pub fn from_grid_times(grid_times: &[Time]) -> Result<Self> {
        if grid_times.len() < 2 {
            return Err(QlError::InvalidArgument(
                "BrownianBridge time grid must contain at least 2 points".into(),
            ));
        }
        Self::from_times(&grid_times[1..])
    }

    fn build(t: Vec<Time>) -> Self {
        let size = t.len();
        let mut inv_sqrtdt = vec![0.0; size];
        let mut bridge_index = vec![0; size];
        let mut left_index = vec![0; size];
        let mut right_index = vec![0; size];
        let mut left_weight = vec![0.0; size];
        let mut right_weight = vec![0.0; size];
        let mut std_dev = vec![0.0; size];

        inv_sqrtdt[0] = 1.0 / t[0].sqrt();
        for i in 1..size {
            inv_sqrtdt[i] = 1.0 / (t[i] - t[i - 1]).sqrt();
        }

        // map[i] == 0 indicates path point i is yet unconstructed.
        let mut map = vec![0usize; size];

        // The first point in the construction is the global step.
        map[size - 1] = 1;
        bridge_index[0] = size - 1;
        std_dev[0] = t[size - 1].sqrt();
        left_weight[0] = 0.0;
        right_weight[0] = 0.0;

        let mut j = 0usize;
        for i in 1..size {
            // Find the next unpopulated entry in the map.
            while map[j] != 0 {
                j += 1;
            }
            let mut k = j;
            // Find the next populated entry in the map from there.
            while map[k] == 0 {
                k += 1;
            }
            // l is now the index of the point to be constructed next.
            let l = j + ((k - 1 - j) >> 1);
            map[l] = i;
            bridge_index[i] = l;
            left_index[i] = j;
            right_index[i] = k;
            if j != 0 {
                let denom = t[k] - t[j - 1];
                left_weight[i] = (t[k] - t[l]) / denom;
                right_weight[i] = (t[l] - t[j - 1]) / denom;
                std_dev[i] = (((t[l] - t[j - 1]) * (t[k] - t[l])) / denom).sqrt();
            } else {
                left_weight[i] = (t[k] - t[l]) / t[k];
                right_weight[i] = t[l] / t[k];
                std_dev[i] = (t[l] * (t[k] - t[l]) / t[k]).sqrt();
            }
            j = k + 1;
            if j >= size {
                j = 0; // wrap around
            }
        }

        Self {
            size,
            t,
            inv_sqrtdt,
            bridge_index,
            left_index,
            right_index,
            left_weight,
            right_weight,
            std_dev,
        }
    }

    /// Number of steps in the bridge.
    pub const fn size(&self) -> Size {
        self.size
    }

    /// Step times (excluding `t = 0`).
    pub fn times(&self) -> &[Time] {
        &self.t
    }

    /// Bridge construction order indices.
    pub fn bridge_index(&self) -> &[Size] {
        &self.bridge_index
    }

    /// Left interpolation indices.
    pub fn left_index(&self) -> &[Size] {
        &self.left_index
    }

    /// Right interpolation indices.
    pub fn right_index(&self) -> &[Size] {
        &self.right_index
    }

    /// Left interpolation weights.
    pub fn left_weight(&self) -> &[Real] {
        &self.left_weight
    }

    /// Right interpolation weights.
    pub fn right_weight(&self) -> &[Real] {
        &self.right_weight
    }

    /// Standard deviations for each bridge step.
    pub fn std_deviation(&self) -> &[Real] {
        &self.std_dev
    }

    /// Transforms an input sequence of Gaussian variates into a sequence of
    /// normalized variations in a Brownian bridge path.
    pub fn transform(&self, input: &[Real], output: &mut [Real]) -> Result<()> {
        if input.len() != self.size {
            return Err(QlError::InvalidArgument(format!(
                "incompatible input sequence size: expected {}, got {}",
                self.size,
                input.len()
            )));
        }
        if output.len() != self.size {
            return Err(QlError::InvalidArgument(format!(
                "incompatible output sequence size: expected {}, got {}",
                self.size,
                output.len()
            )));
        }
        self.transform_indexed(|i| input[i], output)
    }

    /// Transforms Gaussian variates provided by index via `input_at` into `output`.
    pub fn transform_indexed<F>(&self, input_at: F, output: &mut [Real]) -> Result<()>
    where
        F: Fn(Size) -> Real,
    {
        if output.len() != self.size {
            return Err(QlError::InvalidArgument(format!(
                "incompatible output sequence size: expected {}, got {}",
                self.size,
                output.len()
            )));
        }
        // Store the bridge path in output...
        output[self.size - 1] = self.std_dev[0] * input_at(0);
        for i in 1..self.size {
            let j = self.left_index[i];
            let k = self.right_index[i];
            let l = self.bridge_index[i];
            if j != 0 {
                output[l] = self.left_weight[i] * output[j - 1]
                    + self.right_weight[i] * output[k]
                    + self.std_dev[i] * input_at(i);
            } else {
                output[l] = self.right_weight[i] * output[k] + self.std_dev[i] * input_at(i);
            }
        }
        // ...then compute variations and normalize to unit times
        for i in (1..self.size).rev() {
            output[i] -= output[i - 1];
            output[i] *= self.inv_sqrtdt[i];
        }
        output[0] *= self.inv_sqrtdt[0];
        Ok(())
    }
}
