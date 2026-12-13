//! Linear algebra backend boundary for `faer`.

use crate::ParallelismThresholds;
use crate::matrix::Matrix;
use faer::Mat;
use faer::linalg::solvers::Solve;
use rayon::prelude::*;

/// Reusable allocations required for in-place LU factorization and solution.
pub(crate) struct LuWorkspace {
    dimension: usize,
}

impl Clone for LuWorkspace {
    fn clone(&self) -> Self {
        Self::new(self.dimension)
    }
}

impl std::fmt::Debug for LuWorkspace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LuWorkspace")
            .field("dimension", &self.dimension)
            .finish()
    }
}

impl LuWorkspace {
    pub(crate) fn new(dimension: usize) -> Self {
        Self { dimension }
    }
}

/// Factorize `matrix` in place and solve the square system `matrix * x = rhs`.
pub(crate) fn solve(
    workspace: &mut LuWorkspace,
    matrix: &mut Matrix,
    rhs: &mut [f64],
    thresholds: ParallelismThresholds,
) -> bool {
    let n = matrix.nrows();
    if n != matrix.ncols() || rhs.len() != n {
        return false;
    }
    let a = Mat::from_fn(n, n, |row, col| matrix[(row, col)]);
    let mut b = Mat::from_fn(n, 1, |row, _| rhs[row]);
    let lu = a.partial_piv_lu();
    lu.solve_in_place(&mut b);
    rhs.iter_mut()
        .enumerate()
        .for_each(|(row, value)| *value = b[(row, 0)]);
    let _ = (workspace, thresholds);
    rhs.iter().all(|value| value.is_finite())
}

pub(crate) fn gemv(output: &mut [f64], matrix: &Matrix, vector: &[f64], threshold: usize) {
    assert_eq!(output.len(), matrix.nrows());
    assert_eq!(vector.len(), matrix.ncols());
    let work = matrix.nrows().saturating_mul(matrix.ncols());
    if work >= threshold {
        output.par_iter_mut().enumerate().for_each(|(row, value)| {
            *value = (0..matrix.ncols())
                .map(|col| matrix[(row, col)] * vector[col])
                .sum();
        });
    } else {
        for (row, value) in output.iter_mut().enumerate() {
            *value = (0..matrix.ncols())
                .map(|col| matrix[(row, col)] * vector[col])
                .sum();
        }
    }
}
