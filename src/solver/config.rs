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
