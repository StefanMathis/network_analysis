//! Anderson acceleration of a fixed-point mapping.

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use super::config::valid_positive;
use super::instance::IterationContext;
use super::picard::solve_fixed_point;
use crate::SolveError;
use crate::shared::NetworkAnalysisPriv;

/// Settings for Anderson-accelerated Picard iteration.
///
/// Anderson uses a few previous corrections to estimate a better next
/// solution than ordinary Picard iteration. If the previous results do not
/// provide useful independent information, the solver discards that history
/// and takes an ordinary Picard step. This method requires additional storage
/// proportional to the unknown count times history depth.
/// It may be useful when Picard converges slowly, but a larger history is not
/// guaranteed to improve convergence.
///
/// See [Walker and Ni (2011)](https://doi.org/10.1137/10078356X) for the
/// underlying algorithm.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AndersonConfig {
    /// Fraction of each accelerated correction to apply, in `(0, 1]`.
    /// Defaults to `1.0`.
    pub relaxation: f64,
    /// Number of recent fixed-point differences retained; must be positive.
    /// Defaults to `5`.
    pub history_depth: usize,
}

impl Default for AndersonConfig {
    fn default() -> Self {
        Self {
            relaxation: 1.0,
            history_depth: 5,
        }
    }
}

impl AndersonConfig {
    pub(crate) fn validate(&self) -> Result<(), SolveError> {
        if valid_positive(self.relaxation) && self.relaxation <= 1.0 && self.history_depth > 0 {
            Ok(())
        } else {
            Err(SolveError::InvalidSolverConfig)
        }
    }
}

/// Anderson-accelerated Picard iteration.
pub(crate) struct AndersonIteration {
    relaxation: f64,
    history: AndersonHistory,
}

impl AndersonIteration {
    pub(crate) fn new(config: &AndersonConfig) -> Self {
        Self {
            relaxation: config.relaxation,
            history: AndersonHistory::new(config.history_depth),
        }
    }

    /// Apply one accelerated fixed-point correction.
    pub(crate) fn step<N: NetworkAnalysisPriv>(
        &mut self,
        context: &mut IterationContext<'_, N>,
    ) -> Result<(), SolveError> {
        solve_fixed_point(context)?;
        let buf = context.buffer();
        let g: Vec<_> = buf
            .x
            .iter()
            .zip(&buf.f_x)
            .map(|(x, correction)| x - correction)
            .collect();
        let candidate = self.history.next(&buf.x, &g);
        for (x, next) in buf.x.iter_mut().zip(candidate) {
            *x += self.relaxation * (next - *x);
        }
        buf.update_prev();
        Ok(())
    }
}

/// Recent fixed-point evaluations; storage is bounded by `depth`.
pub(crate) struct AndersonHistory {
    depth: usize,
    previous_g: Option<Vec<f64>>,
    previous_f: Option<Vec<f64>>,
    delta_g: Vec<Vec<f64>>,
    delta_f: Vec<Vec<f64>>,
}

impl AndersonHistory {
    pub(crate) fn new(depth: usize) -> Self {
        Self {
            depth,
            previous_g: None,
            previous_f: None,
            delta_g: Vec::new(),
            delta_f: Vec::new(),
        }
    }

    /// Return an accelerated image, falling back to `g` when history is
    /// linearly dependent or cannot provide a finite correction.
    #[allow(clippy::needless_range_loop)] // QR uses column/triangular indices.
    pub(crate) fn next(&mut self, x: &[f64], g: &[f64]) -> Vec<f64> {
        let f: Vec<_> = g.iter().zip(x).map(|(g, x)| g - x).collect();
        if let (Some(old_g), Some(old_f)) = (&self.previous_g, &self.previous_f)
            && self.depth > 0
        {
            if self.delta_f.len() == self.depth {
                self.delta_f.remove(0);
                self.delta_g.remove(0);
            }
            self.delta_f
                .push(f.iter().zip(old_f).map(|(a, b)| a - b).collect());
            self.delta_g
                .push(g.iter().zip(old_g).map(|(a, b)| a - b).collect());
        }
        self.previous_g = Some(g.to_vec());
        self.previous_f = Some(f.clone());

        let m = self.delta_f.len();
        if m == 0 {
            return g.to_vec();
        }
        // Modified Gram–Schmidt on the small difference history, rather than
        // forming normal equations (which square the condition number).
        let mut q: Vec<Vec<f64>> = Vec::with_capacity(m);
        let mut r = vec![vec![0.0; m]; m];
        let mut max_norm: f64 = 0.0;
        for j in 0..m {
            let mut v = self.delta_f[j].clone();
            let column_norm = v.iter().map(|value| value * value).sum::<f64>().sqrt();
            max_norm = max_norm.max(column_norm);
            for i in 0..j {
                r[i][j] = q[i].iter().zip(&v).map(|(a, b)| a * b).sum();
                for (value, basis) in v.iter_mut().zip(&q[i]) {
                    *value -= r[i][j] * basis;
                }
            }
            r[j][j] = v.iter().map(|value| value * value).sum::<f64>().sqrt();
            if !r[j][j].is_finite() || r[j][j] <= 1e-10 * max_norm {
                self.delta_f.clear();
                self.delta_g.clear();
                return g.to_vec();
            }
            q.push(v.into_iter().map(|value| value / r[j][j]).collect());
        }
        let mut gamma = vec![0.0; m];
        for j in (0..m).rev() {
            let projection: f64 = q[j].iter().zip(&f).map(|(a, b)| a * b).sum();
            gamma[j] =
                (projection - ((j + 1)..m).map(|k| r[j][k] * gamma[k]).sum::<f64>()) / r[j][j];
        }
        let mut next = g.to_vec();
        for (weight, delta) in gamma.iter().zip(&self.delta_g) {
            for (value, correction) in next.iter_mut().zip(delta) {
                *value -= weight * correction;
            }
        }
        if next.iter().all(|value| value.is_finite()) {
            next
        } else {
            g.to_vec()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accelerates_scalar_contracting_mapping() {
        let mut history = AndersonHistory::new(2);
        let first = history.next(&[0.0], &[0.5]);
        assert_eq!(first, vec![0.5]);
        let second = history.next(&first, &[0.75]);
        assert!((second[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn dependent_history_falls_back_to_fixed_point() {
        let mut history = AndersonHistory::new(2);
        history.next(&[0.0], &[0.0]);
        assert_eq!(history.next(&[0.0], &[0.0]), vec![0.0]);
    }
}
