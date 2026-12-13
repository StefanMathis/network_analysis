//! Newton–Raphson iteration with optional numerical derivatives and
//! backtracking.

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use super::config::valid_positive;
use super::instance::{IterationContext, JacobianCallback};
use crate::SolveError;
use crate::shared::NetworkAnalysisPriv;

/// How Newton–Raphson chooses the size of each correction.
///
/// Backtracking starts with the full correction. If that makes the network
/// equations less accurate, it tries a shorter correction, repeating until
/// the equations improve or the permitted number of trials is exhausted.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum LineSearch {
    /// Apply the full Newton correction without checking whether it improves
    /// the network equations. This can be faster near a solution, but is less
    /// reliable when the initial estimate is poor.
    None,
    /// Shorten a correction until the network equations improve sufficiently,
    /// or report [`SolveError::LineSearchFailed`](crate::SolveError::LineSearchFailed).
    Backtracking {
        /// Multiplier applied after a rejected trial, in `(0, 1)`.
        /// Defaults to `0.5`.
        reduction_factor: f64,
        /// Required fractional decrease per unit of step, in `(0, 1)`.
        /// Defaults to `1e-4`.
        sufficient_decrease: f64,
        /// Maximum number of trial step lengths. Defaults to `20`.
        max_steps: usize,
    },
}

impl Default for LineSearch {
    fn default() -> Self {
        Self::Backtracking {
            reduction_factor: 0.5,
            sufficient_decrease: 1e-4,
            max_steps: 20,
        }
    }
}

impl LineSearch {
    pub(crate) fn validate(&self) -> Result<(), SolveError> {
        match self {
            Self::None => Ok(()),
            Self::Backtracking {
                reduction_factor,
                sufficient_decrease,
                max_steps,
            } => {
                if valid_positive(*reduction_factor)
                    && *reduction_factor < 1.0
                    && valid_positive(*sufficient_decrease)
                    && *sufficient_decrease < 1.0
                    && *max_steps > 0
                {
                    Ok(())
                } else {
                    Err(SolveError::InvalidSolverConfig)
                }
            }
        }
    }
}

/// Settings for Newton–Raphson, the default algorithm.
///
/// Unless [`NetworkAnalysis::with_custom_jacobian`](crate::NetworkAnalysis::with_custom_jacobian)
/// is used, each derivative is approximated by evaluating the complete
/// nonlinear network at slightly higher and lower unknown values. This
/// costs approximately two extra network evaluations per unknown per
/// iteration. Use a custom Jacobian callback when its derivatives are
/// available and have been checked against the complete residual equations.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct NewtonRaphsonConfig {
    /// Relative perturbation used when estimating derivatives numerically.
    /// Each unknown is evaluated at slightly higher and lower values, with
    /// perturbation `finite_difference_stepwidth * max(1, |unknown|)`.
    /// The default is `f64::EPSILON.cbrt()`; most users should leave this
    /// unchanged.
    pub finite_difference_stepwidth: f64,
    /// Safeguard for Newton corrections. Backtracking is enabled by default.
    pub line_search: LineSearch,
}

impl Default for NewtonRaphsonConfig {
    fn default() -> Self {
        Self {
            finite_difference_stepwidth: f64::EPSILON.cbrt(),
            line_search: LineSearch::default(),
        }
    }
}

impl NewtonRaphsonConfig {
    pub(crate) fn validate(&self) -> Result<(), SolveError> {
        if !valid_positive(self.finite_difference_stepwidth) {
            return Err(SolveError::InvalidSolverConfig);
        }
        self.line_search.validate()
    }
}

/// Newton–Raphson iteration and its optional custom Jacobian callback.
pub(crate) struct NewtonRaphsonIteration<'r, 'c> {
    config: NewtonRaphsonConfig,
    jacobian: Option<&'r mut JacobianCallback<'c>>,
}

impl<'r, 'c> NewtonRaphsonIteration<'r, 'c> {
    pub(crate) fn new(
        config: &NewtonRaphsonConfig,
        jacobian: Option<&'r mut JacobianCallback<'c>>,
    ) -> Self {
        Self {
            config: config.clone(),
            jacobian,
        }
    }

    /// Apply one Newton correction, using backtracking when configured.
    pub(crate) fn step<N: NetworkAnalysisPriv>(
        &mut self,
        context: &mut IterationContext<'_, N>,
    ) -> Result<(), SolveError> {
        let initial_merit = context.scaled_residual_norm();
        if let Some(jacobian) = self.jacobian.as_mut() {
            context.invoke_custom_jacobian(&mut **jacobian);
        } else {
            self.calculate_numerical_jacobian(context)?;
            // Restore the accepted state before calculating the correction.
            context.evaluate()?;
        }
        context.solve_correction()?;
        context.save_step_base();
        context.update_previous_values();
        self.line_search(context, initial_merit)
    }

    /// Fill the Jacobian with central differences of the complete residual.
    fn calculate_numerical_jacobian<N: NetworkAnalysisPriv>(
        &self,
        context: &mut IterationContext<'_, N>,
    ) -> Result<(), SolveError> {
        let unknown_count = context.number_of_unknowns();
        for column in 0..unknown_count {
            let unknown = context.unknown(column);
            let stepwidth = self.config.finite_difference_stepwidth * unknown.abs().max(1.0);
            context.set_unknown(column, unknown + stepwidth);
            context.evaluate()?;
            context.save_jacobian_residual();
            context.set_unknown(column, unknown - stepwidth);
            context.evaluate()?;
            context.store_jacobian_column(column, stepwidth);
            context.set_unknown(column, unknown);
        }
        Ok(())
    }

    /// Accept the full correction or shorten it until the residual decreases.
    fn line_search<N: NetworkAnalysisPriv>(
        &self,
        context: &mut IterationContext<'_, N>,
        initial_merit: f64,
    ) -> Result<(), SolveError> {
        let backtracking = !matches!(&self.config.line_search, LineSearch::None);
        let (reduction_factor, sufficient_decrease, max_steps) = match &self.config.line_search {
            LineSearch::None => (1.0, 0.0, 1),
            LineSearch::Backtracking {
                reduction_factor,
                sufficient_decrease,
                max_steps,
            } => (*reduction_factor, *sufficient_decrease, *max_steps),
        };
        let mut step = 1.0;
        for _ in 0..max_steps {
            context.set_trial_unknowns(step);
            let norm = if context.evaluate().is_ok() {
                context.scaled_residual_norm()
            } else {
                f64::INFINITY
            };
            if norm.is_finite()
                && (!backtracking || norm <= initial_merit * (1.0 - sufficient_decrease * step))
            {
                return Ok(());
            }
            step *= reduction_factor;
        }
        Err(SolveError::LineSearchFailed)
    }
}
