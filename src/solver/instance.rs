//! Instantiation and dispatch of nonlinear solver algorithms.

use super::anderson::AndersonIteration;
use super::config::SolverAlgorithm;
use super::newton_raphson::NewtonRaphsonIteration;
use super::picard::{PicardConfig, PicardIteration};
use crate::matrix::MatrixViewMut;
use crate::shared::{Buffer, NetworkAnalysisPriv, State};
use crate::{CurrentSources, Resistances, SolveError, SolverConfig, VoltageSources};

/// Callback that writes a custom Jacobian for the current network state.
pub(crate) type JacobianCallback<'c> = dyn for<'b> FnMut(MatrixViewMut<'b>, State<'b>) + 'c;

/// A solver algorithm together with the runtime state of one solution stage.
pub(crate) enum NonlinearSolverInstance<'r, 'c> {
    Picard(PicardIteration),
    Anderson(AndersonIteration),
    NewtonRaphson(NewtonRaphsonIteration<'r, 'c>),
}

impl NonlinearSolverInstance<'_, '_> {
    /// Request the next estimate of the unknown network values.
    ///
    /// Before a step, the network has been evaluated at the current unknowns
    /// and the convergence criterion has not been satisfied. On success, the
    /// unknowns contain the next estimate and the previous-iteration values
    /// have been recorded. A failed step is not an accepted result.
    pub(crate) fn step<N: NetworkAnalysisPriv>(
        &mut self,
        context: &mut IterationContext<'_, N>,
    ) -> Result<(), SolveError> {
        match self {
            Self::Picard(solver) => solver.step(context),
            Self::Anderson(solver) => solver.step(context),
            Self::NewtonRaphson(solver) => solver.step(context),
        }
    }
}

impl SolverAlgorithm {
    /// Create an instance of the selected algorithm for one solution stage.
    ///
    /// A custom Jacobian is rejected unless the selected algorithm uses one.
    pub(crate) fn initialize<'r, 'c>(
        &self,
        jacobian: Option<&'r mut JacobianCallback<'c>>,
    ) -> Result<NonlinearSolverInstance<'r, 'c>, SolveError> {
        match self {
            Self::Picard(config) => {
                if jacobian.is_some() {
                    return Err(SolveError::CustomJacobianUnsupported);
                }
                Ok(NonlinearSolverInstance::Picard(PicardIteration::new(
                    config,
                )))
            }
            Self::Anderson(config) => {
                if jacobian.is_some() {
                    return Err(SolveError::CustomJacobianUnsupported);
                }
                Ok(NonlinearSolverInstance::Anderson(AndersonIteration::new(
                    config,
                )))
            }
            Self::NewtonRaphson(config) => Ok(NonlinearSolverInstance::NewtonRaphson(
                NewtonRaphsonIteration::new(config, jacobian),
            )),
        }
    }

    /// Algorithm to try when this one has exhausted its numerical options.
    pub(crate) fn fallback_algorithm(&self) -> Option<Self> {
        match self {
            Self::NewtonRaphson(_) => Some(Self::Picard(PicardConfig::default())),
            Self::Picard(_) | Self::Anderson(_) => None,
        }
    }
}

/// Network operations and working data available during one solver step.
pub(crate) struct IterationContext<'a, N: NetworkAnalysisPriv> {
    analysis: &'a mut N,
    resistances: Resistances<'a>,
    current_src: CurrentSources<'a>,
    voltage_src: VoltageSources<'a>,
    config: &'a SolverConfig,
    current_equation_count: usize,
}

impl<'a, N: NetworkAnalysisPriv> IterationContext<'a, N> {
    pub(crate) fn new(
        analysis: &'a mut N,
        resistances: Resistances<'a>,
        current_src: CurrentSources<'a>,
        voltage_src: VoltageSources<'a>,
        config: &'a SolverConfig,
        current_equation_count: usize,
    ) -> Self {
        Self {
            analysis,
            resistances,
            current_src,
            voltage_src,
            config,
            current_equation_count,
        }
    }

    /// Evaluate the complete nonlinear network at the current unknowns.
    pub(crate) fn evaluate(&mut self) -> Result<(), SolveError> {
        self.analysis.evaluate(
            &self.resistances,
            &self.current_src,
            &self.voltage_src,
            self.config,
        )
    }

    /// Test whether the current residual satisfies the convergence criterion.
    pub(crate) fn has_converged(&mut self) -> bool {
        let config = self.config;
        let current_equation_count = self.current_equation_count;
        let (excitation, _, _, _, _, _, buf) = self.analysis.split_mut();
        config.is_root(&buf.f_x, excitation.network(), current_equation_count, 1.0)
    }

    /// Return the largest equation mismatch relative to its tolerance.
    pub(crate) fn scaled_residual_norm(&mut self) -> f64 {
        let config = self.config;
        let current_equation_count = self.current_equation_count;
        let (excitation, _, _, _, _, _, buf) = self.analysis.split_mut();
        config.scaled_residual_norm(&buf.f_x, excitation.network(), current_equation_count, 1.0)
    }

    /// Reuse the coefficient matrix as the next iteration matrix.
    ///
    /// Picard and Anderson iteration solve the network repeatedly with the
    /// component values from the latest evaluation.
    pub(crate) fn copy_coefficient_matrix_to_jacobian(&mut self) {
        self.analysis.copy_coefficient_matrix_to_jacobian();
    }

    /// Solve `J * correction = residual` in place.
    pub(crate) fn solve_correction(&mut self) -> Result<(), SolveError> {
        let parallelism = self.config.parallelism;
        let buf = self.buffer();
        if buf.jac.iter().any(|value| !value.is_finite()) {
            return Err(SolveError::NonFiniteEvaluation);
        }
        if !crate::linalg::solve(&mut buf.lu, &mut buf.jac, &mut buf.f_x, parallelism) {
            return Err(SolveError::SingularJacobian);
        }
        Ok(())
    }

    /// Invoke a custom Jacobian callback with the current network state.
    pub(crate) fn invoke_custom_jacobian(&mut self, jacobian: &mut JacobianCallback<'_>) {
        self.analysis.invoke_custom_jacobian(jacobian);
    }

    pub(crate) fn number_of_unknowns(&mut self) -> usize {
        self.buffer().x.len()
    }

    /// Read one component of the current unknown vector.
    pub(crate) fn unknown(&mut self, index: usize) -> f64 {
        self.buffer().x[index]
    }

    /// Overwrite one component of the current unknown vector.
    pub(crate) fn set_unknown(&mut self, index: usize, value: f64) {
        self.buffer().x[index] = value;
    }

    /// Store the residual at the positively perturbed unknowns.
    pub(crate) fn save_jacobian_residual(&mut self) {
        let buf = self.buffer();
        buf.jac_f_x.copy_from_slice(&buf.f_x);
    }

    /// Store one central-difference Jacobian column from the saved residuals.
    pub(crate) fn store_jacobian_column(&mut self, column: usize, stepwidth: f64) {
        let buf = self.buffer();
        let unknowns = buf.jac.nrows();
        let start = column * unknowns;
        crate::finite_diff::central_difference_column(
            &mut buf.jac.as_mut_slice()[start..start + unknowns],
            &buf.jac_f_x,
            &buf.f_x,
            stepwidth,
        );
    }

    /// Remember the state from which the current correction is calculated.
    pub(crate) fn save_step_base(&mut self) {
        let buf = self.buffer();
        buf.x_for_jac.copy_from_slice(&buf.x);
        buf.f_x_for_jac.copy_from_slice(&buf.f_x);
    }

    /// Set the unknowns to `base - step * correction`.
    pub(crate) fn set_trial_unknowns(&mut self, step: f64) {
        let buf = self.buffer();
        for ((trial, base), correction) in
            buf.x.iter_mut().zip(&buf.x_for_jac).zip(&buf.f_x_for_jac)
        {
            *trial = base - step * correction;
        }
    }

    /// Preserve the current values for the next iteration's `State`.
    pub(crate) fn update_previous_values(&mut self) {
        self.buffer().update_prev();
    }

    pub(crate) fn buffer(&mut self) -> &mut Buffer {
        self.analysis.buffer_mut()
    }
}
