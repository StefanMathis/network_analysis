//! Numerical methods used to solve nonlinear network equations.
//!
//! The configuration types are public. Each nonlinear solution stage creates a
//! private algorithm instance that owns its runtime state and improves the
//! current estimate until the network satisfies the convergence criterion.

mod anderson;
mod config;
mod instance;
mod newton_raphson;
mod picard;

pub use anderson::AndersonConfig;
pub use config::{
    AdaptiveSourceStepping, ParallelismThresholds, SolverAlgorithm, SolverConfig, SourceStepping,
};
pub(crate) use instance::IterationContext;
pub use newton_raphson::{LineSearch, NewtonRaphsonConfig};
pub use picard::PicardConfig;
