#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use super::anderson::AndersonConfig;
use super::newton_raphson::NewtonRaphsonConfig;
use super::picard::PicardConfig;
use crate::SolveError;

pub(crate) fn valid_positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

/// Algorithm used when resistances or excitations depend on the network state.
///
/// Consider a network with a current--dependent resistance: Solving for the
/// current requires the resistance, but calculating the resistance value
/// requires the current in return. Such a problem needs to be solved
/// iteratively with the method defined by this enum.
///
/// The default [Newton–Raphson](SolverAlgorithm::NewtonRaphson) method uses
/// how the network equations respond to small changes to calculate a correction
/// to all unknowns. It can converge quickly, but estimating these responses
/// requires extra network evaluations. [Picard](SolverAlgorithm::Picard)
/// repeatedly solves the network using the latest component values. It is
/// simpler, but can take more iterations or oscillate between estimates.
/// [Anderson](SolverAlgorithm::Anderson) uses results from several recent
/// Picard iterations to estimate a better next step, at the cost of additional
/// memory. Constant networks are solved directly, without using these
/// algorithms. No algorithm is guaranteed to converge for every network.
///
/// # Choosing an algorithm
///
/// When in doubt, start with the default Newton–Raphson algorithm. The
/// following situations may suggest trying an alternative:
///
/// | Situation | Suggested choice |
/// | --- | --- |
/// | All component values are constant | The network is solved directly; the algorithm is not used. |
/// | The resistance characteristic is non-smooth, or derivatives are expensive to calculate | Consider Picard iteration. |
/// | Picard converges, but makes slow progress | Try Anderson acceleration; it uses additional memory. |
/// | Picard oscillates between estimates | Reduce its [`PicardConfig::relaxation`] so that it applies only part of each change. |
///
/// No algorithm is guaranteed to converge for every network. This guidance
/// describes general trade-offs; the best choice can depend on the network.
///
/// # Numerical background
///
/// These references describe the underlying methods, not this crate's exact
/// network formulation or convergence guarantees:
///
/// - Picard / fixed-point iteration: C. T. Kelley,
///   [*Iterative Methods for Linear and Nonlinear Equations* (1995), Chapter 4](https://doi.org/10.1137/1.9781611970944).
/// - Anderson acceleration: H. F. Walker and P. Ni,
///   [“Anderson Acceleration for Fixed-Point Iterations” (2011)](https://doi.org/10.1137/10078356X).
/// - Newton–Raphson: C. T. Kelley,
///   [*Solving Nonlinear Equations with Newton's Method* (2003)](https://doi.org/10.1137/1.9780898718898).
///
/// # Examples
///
/// ```
/// use network_analysis::{PicardConfig, SolverAlgorithm, SolverConfig};
///
/// let config = SolverConfig {
///     algorithm: SolverAlgorithm::Picard(PicardConfig {
///         relaxation: 0.5,
///     }),
///     ..SolverConfig::default()
/// };
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum SolverAlgorithm {
    /// Recalculate the network using the most recently evaluated component
    /// values, then repeat.
    ///
    /// Use a smaller [`PicardConfig::relaxation`] if successive estimates
    /// oscillate. Picard avoids calculating derivatives but may require more
    /// iterations than Newton–Raphson.
    Picard(PicardConfig),
    /// Improve Picard's next estimate using results from recent iterations.
    ///
    /// This may help when Picard makes slow progress. The method uses
    /// additional memory; see [`AndersonConfig::history_depth`].
    Anderson(AndersonConfig),
    /// Estimate how the network equations respond to changes in unknowns and
    /// use that information to calculate a correction.
    ///
    /// This is the default algorithm. By default, derivatives are estimated
    /// numerically and backtracking limits corrections that make the equations
    /// worse. A custom Jacobian can avoid the numerical derivative
    /// evaluations.
    NewtonRaphson(NewtonRaphsonConfig),
}

impl Default for SolverAlgorithm {
    fn default() -> Self {
        Self::NewtonRaphson(NewtonRaphsonConfig::default())
    }
}

impl SolverAlgorithm {
    pub(crate) fn validate(&self) -> Result<(), SolveError> {
        match self {
            Self::Picard(config) => config.validate(),
            Self::Anderson(config) => config.validate(),
            Self::NewtonRaphson(config) => config.validate(),
        }
    }
}

/// Policy for gradually increasing source excitations.
///
/// Source stepping is like easing a difficult circuit into operation rather
/// than switching every source on at full strength immediately. The solver
/// first finds a solution with weaker sources, then increases their strength
/// in stages, using each stage's solution to start the next. This can help
/// when the final operating point is difficult to reach directly. A returned
/// solution is still for the requested, full source strength.
///
/// For example, with a 1 V source and the default 20% step size, stepping
/// tries 0.2 V first, then 0.4 V, 0.6 V, 0.8 V, and finally 1 V. Each
/// successful result provides the starting point for the next voltage level.
///
/// The default [`OnFailure`](Self::OnFailure) first attempts the full network,
/// then uses stepping if that fails. [`Always`](Self::Always) starts with
/// partial excitation, while [`Disabled`](Self::Disabled) never uses stepping.
/// Failed increments are retried at smaller increments; successful solutions
/// are carried forward as the starting point for the next stage. A returned
/// solution is always for the full requested excitation.
///
/// This can help nonlinear networks whose final operating point is difficult
/// to reach directly from the initial guess. It does not guarantee convergence.
/// Source functions are evaluated at each trial state and **all** current and
/// voltage source values, including function results, are scaled at intermediate
/// stages. Resistances are never scaled.
///
/// A function-based source is multiplied *after* its callback returns.
/// If a source models feedback rather than an independent excitation,
/// scaling that feedback changes the intermediate equations; use
/// [`Disabled`](Self::Disabled) when this is inappropriate.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum SourceStepping {
    /// Never retry with source stepping.
    Disabled,
    /// Try full excitation first; continue adaptively after a numerical failure.
    /// Without a custom Jacobian, exhausted Newton retries make one final
    /// Picard attempt at full excitation.
    OnFailure(AdaptiveSourceStepping),
    /// Always start with partial excitation, adapting failed increments.
    Always(AdaptiveSourceStepping),
}

impl Default for SourceStepping {
    fn default() -> Self {
        Self::OnFailure(AdaptiveSourceStepping::default())
    }
}

impl SourceStepping {
    pub(crate) fn validate(&self) -> Result<(), SolveError> {
        match self {
            Self::Disabled => Ok(()),
            Self::OnFailure(config) | Self::Always(config) => config.validate(),
        }
    }
}

/// Configuration of the step size used during [`SourceStepping`].
///
/// If the solver cannot find a solution at an excitation level, the increase
/// is reduced and retried from the last successful solution. Successful
/// increments may grow. Each stage has its own
/// [`SolverConfig::maxiter`](crate::SolverConfig::maxiter) limit.
///
/// The currents and resistances obtained from the last successful solve are
/// reused as initial estimates for the next attempt, similar to supplying
/// initial values via
/// [`NetworkAnalysis::with_initial_values`](crate::NetworkAnalysis::with_initial_values).
///
/// For example, suppose the requested source is `1 V`, `initial_step` is
/// `0.2`, `reduction_factor` is `0.5`, and `growth_factor` is `1.0`. The solver
/// first tries `0.2 V`, then `0.4 V`. If it cannot solve at `0.6 V`, it halves
/// the increment from `0.2 V` to `0.1 V` and retries at `0.5 V`, starting from
/// the successful `0.4 V` solution. If it succeeds at `0.5 V`, the next attempt
/// is at `0.6 V`, since a `growth_factor` of `1.0` leaves the reduced increment
/// unchanged.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AdaptiveSourceStepping {
    /// Initial fraction of full excitation added per stage, in `(0, 1]`.
    /// Defaults to `0.2`.
    pub initial_step: f64,
    /// Smallest increment attempted after failures. Defaults to `0.0125`.
    pub minimum_step: f64,
    /// Factor by which successful increments may grow. Defaults to `1.0`, so
    /// an untroubled continuation uses five 20% increments.
    pub growth_factor: f64,
    /// Factor applied to a failed increment, in `(0, 1)`. Defaults to `0.5`.
    pub reduction_factor: f64,
    /// Maximum retries at a continuation point. Defaults to `8`.
    pub max_retries: usize,
}

impl Default for AdaptiveSourceStepping {
    fn default() -> Self {
        Self {
            initial_step: 0.2,
            minimum_step: 0.0125,
            growth_factor: 1.0,
            reduction_factor: 0.5,
            max_retries: 8,
        }
    }
}

impl AdaptiveSourceStepping {
    fn validate(&self) -> Result<(), SolveError> {
        if valid_positive(self.initial_step)
            && self.initial_step <= 1.0
            && valid_positive(self.minimum_step)
            && self.minimum_step <= self.initial_step
            && valid_positive(self.growth_factor)
            && self.growth_factor >= 1.0
            && valid_positive(self.reduction_factor)
            && self.reduction_factor < 1.0
        {
            Ok(())
        } else {
            Err(SolveError::InvalidSolverConfig)
        }
    }
}

/**
Solver parameters used in the
[`NetworkAnalysis::solve`](crate::NetworkAnalysis::solve) function.

For a nonlinear network, the solver starts with estimates for the unknown
currents and voltages, calculates the resulting component values, and repeats
the calculation until the network equations are satisfied closely enough.
This configuration controls which update method is used, how close the
equations must be to accept a result, and how much work is allowed.

# Choosing an algorithm

The default algorithm is Newton–Raphson with backtracking. It often converges
quickly, but its numerical derivative calculation requires extra network
evaluations. Picard iteration is a simpler alternative that avoids derivatives
but may need more iterations or may oscillate. Anderson acceleration uses
recent Picard results to improve progress, at the cost of additional memory.
See [`SolverAlgorithm`] for further explanation and references. No algorithm
is guaranteed to converge for every network.

# Tolerances

The solver cannot generally satisfy every network equation exactly using
floating-point arithmetic and iterative calculations. Tolerances specify how
small the mismatch must be before the solver accepts the solution. For example,
current balance at a node ideally sums to zero; the current tolerance specifies
how close that sum must be. Smaller tolerances demand a closer match and may
require more iterations or prevent a difficult solve from completing.

The absolute current and voltage tolerances are expressed in amperes and volts
for electrical networks. In magnetic, thermal, or other network applications,
they apply to the corresponding current-like and voltage-like equation
quantities in the units used by the model. Choose absolute tolerances that are
meaningful for those quantities; electrical defaults may not be appropriate.
The relative tolerance is useful across equations whose values have different
magnitudes. A relative tolerance of `1e-3` does not guarantee that every
reported current or voltage is accurate to 0.1%; it limits equation residuals.

The solver accepts a result when every equation residual `rᵢ = (A x - b)ᵢ`
satisfies
`|rᵢ| <= atolᵢ + relative_tolerance * max(|(A x)ᵢ|, |bᵢ|)`.
`atolᵢ` is `absolute_current_tolerance` for current-equation rows and
`absolute_voltage_tolerance` for voltage-equation rows. In mesh analysis,
current-source mesh equations come first, followed by voltage equations. In
nodal analysis, node current-balance equations come first, followed by
voltage-source and resistor voltage-law equations. The corresponding mesh
system has current-source mesh equations first, followed by mesh voltage
equations and resistor voltage-law equations. These tolerances are inspired by
the `RELTOL`, `ABSTOL`, and `VNTOL` tolerances documented in the
[ngspice User's Manual, §1.4, “Convergence”](https://ngspice.sourceforge.io/docs/ngspice-html-manual/manual.xhtml#magicparlabel-269),
but the solver applies them to equation residuals; ngspice's convergence
checks are not identical.

# Other settings

`maxiter` limits the number of nonlinear corrections at each source level.
Increasing it allows the solver to try longer, but does not make a
non-convergent network converge. Source stepping is an optional aid for
difficult nonlinear solves; see [`SourceStepping`] for its operation and
limitations. Parallelism thresholds control when the solver uses multiple
threads; leave them at their defaults unless you are tuning performance for
your network sizes and hardware.

# Features

This struct can be serialized and deserialized with
[serde](https://crates.io/crates/serde) when the `serde` feature is enabled.

*/
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct SolverConfig {
    /// Method used to update the solution estimate for nonlinear networks.
    /// Constant networks are solved directly.
    pub algorithm: SolverAlgorithm,
    /// Whether source strengths are increased gradually to help solve a
    /// difficult nonlinear network.
    pub source_stepping: SourceStepping,
    /// Allowed equation mismatch relative to equation magnitude. Default is
    /// `1e-3`; this does not directly limit the error in every reported value.
    pub relative_tolerance: f64,
    /// Absolute allowed mismatch in current equations, in amperes for
    /// electrical networks. Choose suitable model units and scale for other
    /// physical domains. Default is `1e-12`.
    pub absolute_current_tolerance: f64,
    /// Absolute allowed mismatch in voltage equations, in volts for electrical
    /// networks. Choose suitable model units and scale for other physical
    /// domains. Default is `1e-6`.
    pub absolute_voltage_tolerance: f64,
    /// Maximum nonlinear iterations allowed at each source level.
    /// Defaults to 200.
    pub maxiter: usize,
    /// Work thresholds controlling when solver-owned operations use parallelism.
    #[cfg_attr(feature = "serde", serde(default))]
    pub parallelism: ParallelismThresholds,
}

/// Work thresholds for parallel linear algebra operations.
///
/// Each operation runs sequentially below its threshold and may use parallel
/// execution at or above it. A threshold of `0` always permits parallelism;
/// `usize::MAX` disables it. Equation-count thresholds apply to factorization
/// and triangular solves; element-count thresholds apply to matrix-vector
/// products and coefficient assembly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct ParallelismThresholds {
    /// Minimum equation count for parallel LU factorization.
    pub lu_factorization: usize,
    /// Minimum equation count for parallel LU solve.
    pub lu_solve: usize,
    /// Minimum number of matrix elements for parallel matrix-vector products.
    pub matrix_vector_product: usize,
    /// Minimum coupling coefficient count for parallel coefficient assembly.
    pub coefficient_assembly: usize,
}

impl ParallelismThresholds {
    /// Thresholds that keep solver-owned operations sequential.
    pub const fn sequential() -> Self {
        Self {
            lu_factorization: usize::MAX,
            lu_solve: usize::MAX,
            matrix_vector_product: usize::MAX,
            coefficient_assembly: usize::MAX,
        }
    }

    /// Thresholds that permit parallel execution for every operation.
    pub const fn parallel() -> Self {
        Self {
            lu_factorization: 0,
            lu_solve: 0,
            matrix_vector_product: 0,
            coefficient_assembly: 0,
        }
    }
}

impl Default for ParallelismThresholds {
    fn default() -> Self {
        Self {
            lu_factorization: 128,
            lu_solve: 256,
            matrix_vector_product: 16_384,
            coefficient_assembly: 1_000_000,
        }
    }
}

impl SolverConfig {
    pub(crate) fn validate(&self) -> Result<(), SolveError> {
        let valid_positive = |value: f64| value.is_finite() && value > 0.0;
        if self.maxiter == 0
            || !valid_positive(self.absolute_current_tolerance)
            || !valid_positive(self.absolute_voltage_tolerance)
            || !self.relative_tolerance.is_finite()
            || self.relative_tolerance < 0.0
        {
            return Err(SolveError::InvalidSolverConfig);
        }
        self.algorithm.validate()?;
        self.source_stepping.validate()?;
        Ok(())
    }

    pub(crate) fn scaled_residual_norm(
        &self,
        residuals: &[f64],
        excitations: &[f64],
        current_equation_count: usize,
        source_scale: f64,
    ) -> f64 {
        residuals
            .iter()
            .zip(excitations)
            .enumerate()
            .map(|(row, (&residual, &excitation))| {
                let b = source_scale * excitation;
                let lhs = residual + b;
                if !residual.is_finite() || !b.is_finite() || !lhs.is_finite() {
                    return f64::INFINITY;
                }
                let atol = if row < current_equation_count {
                    self.absolute_current_tolerance
                } else {
                    self.absolute_voltage_tolerance
                };
                let bound = atol + self.relative_tolerance * lhs.abs().max(b.abs());
                if !bound.is_finite() {
                    f64::INFINITY
                } else {
                    residual.abs() / bound
                }
            })
            .fold(0.0_f64, f64::max)
    }

    /**
    Tests whether each residual satisfies the absolute and relative convergence
    criterion for its equation type.
    */
    #[inline]
    pub(crate) fn is_root(
        &self,
        residuals: &[f64],
        excitations: &[f64],
        current_equation_count: usize,
        excitation_scale: f64,
    ) -> bool {
        residuals
            .iter()
            .zip(excitations)
            .enumerate()
            .all(|(row, (&residual, &excitation))| {
                let excitation = excitation_scale * excitation;
                let lhs = residual + excitation;
                if !residual.is_finite() || !excitation.is_finite() || !lhs.is_finite() {
                    return false;
                }

                let absolute_tolerance = if row < current_equation_count {
                    self.absolute_current_tolerance
                } else {
                    self.absolute_voltage_tolerance
                };
                let scale = lhs.abs().max(excitation.abs());
                residual.abs() <= absolute_tolerance + self.relative_tolerance * scale
            })
    }
}

impl Default for SolverConfig {
    /**
    Creates a default [`SolverConfig`]. See the docstring of the struct for the
    default parameters values.
     */
    fn default() -> Self {
        Self {
            algorithm: SolverAlgorithm::default(),
            source_stepping: SourceStepping::default(),
            relative_tolerance: 1e-3,
            absolute_current_tolerance: 1e-12,
            absolute_voltage_tolerance: 1e-6,
            maxiter: 200,
            parallelism: ParallelismThresholds::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solver_convergence_uses_current_and_voltage_tolerances() {
        let config = SolverConfig::default();

        assert!(config.is_root(&[5e-13, 5e-7], &[0.0, 0.0], 1, 1.0));
        assert!(!config.is_root(&[5e-7, 5e-13], &[0.0, 0.0], 1, 1.0));
    }

    #[test]
    fn solver_convergence_uses_relative_tolerance() {
        let config = SolverConfig::default();

        assert!(config.is_root(&[0.5], &[1_000.0], 1, 1.0));
        assert!(!config.is_root(&[2.0], &[1_000.0], 1, 1.0));
    }
}
