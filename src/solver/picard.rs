//! Picard (fixed-point) iteration.

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use super::config::valid_positive;
use super::instance::IterationContext;
use crate::SolveError;
use crate::shared::NetworkAnalysisPriv;

/// Settings for Picard iteration.
///
/// Picard repeatedly solves the network using the latest component values.
/// If successive estimates oscillate instead of settling, reduce
/// [`relaxation`](Self::relaxation). This applies only part of the calculated
/// change on each iteration. For example, a relaxation of `0.5` moves halfway
/// from the current estimate towards the newly calculated one.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct PicardConfig {
    /// Fraction of each correction to apply, in `(0, 1]`. Try a smaller value
    /// if the network oscillates between solutions. Defaults to `1.0`.
    pub relaxation: f64,
}

impl Default for PicardConfig {
    fn default() -> Self {
        Self { relaxation: 1.0 }
    }
}

impl PicardConfig {
    pub(crate) fn validate(&self) -> Result<(), SolveError> {
        if valid_positive(self.relaxation) && self.relaxation <= 1.0 {
            Ok(())
        } else {
            Err(SolveError::InvalidSolverConfig)
        }
    }
}

/// Picard iteration with a fixed relaxation factor.
pub(crate) struct PicardIteration {
    relaxation: f64,
}

impl PicardIteration {
    pub(crate) fn new(config: &PicardConfig) -> Self {
        Self {
            relaxation: config.relaxation,
        }
    }

    /// Apply one relaxed fixed-point correction.
    pub(crate) fn step<N: NetworkAnalysisPriv>(
        &mut self,
        context: &mut IterationContext<'_, N>,
    ) -> Result<(), SolveError> {
        solve_fixed_point(context)?;
        {
            let buf = context.buffer();
            for (x, correction) in buf.x.iter_mut().zip(&buf.f_x) {
                *x -= self.relaxation * correction;
            }
            buf.update_prev();
        }
        Ok(())
    }
}

/// Solve the linearized network at the current state.
///
/// This is the common fixed-point calculation used by Picard and Anderson
/// iteration: the coefficient matrix is reused as the iteration matrix and its
/// solution overwrites the residual in `f_x`.
pub(crate) fn solve_fixed_point<N: NetworkAnalysisPriv>(
    context: &mut IterationContext<'_, N>,
) -> Result<(), SolveError> {
    context.copy_coefficient_matrix_to_jacobian();
    context.solve_correction()
}
