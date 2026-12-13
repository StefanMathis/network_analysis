//! Central finite-difference approximation for a Jacobian column.

/// Differentiate a residual vector from evaluations on either side of one
/// unknown. `step` is the actual perturbation of that unknown.
pub(crate) fn central_difference_column(
    output: &mut [f64],
    positive: &[f64],
    negative: &[f64],
    step: f64,
) {
    debug_assert_eq!(output.len(), positive.len());
    debug_assert_eq!(output.len(), negative.len());
    for ((derivative, plus), minus) in output.iter_mut().zip(positive).zip(negative) {
        *derivative = (plus - minus) / (2.0 * step);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn approximates_independently_known_derivatives() {
        // f(x, y) = (x², y², xy). Its Jacobian at (1, 2) has
        // column-major entries (2, 0, 2, 0, 4, 1).
        let f = |x: f64, y: f64| [x * x, y * y, x * y];
        let step = f64::EPSILON.cbrt();
        let mut jacobian = [0.0; 6];
        central_difference_column(
            &mut jacobian[..3],
            &f(1.0 + step, 2.0),
            &f(1.0 - step, 2.0),
            step,
        );
        central_difference_column(
            &mut jacobian[3..],
            &f(1.0, 2.0 + step),
            &f(1.0, 2.0 - step),
            step,
        );
        for (actual, expected) in jacobian.into_iter().zip([2.0, 0.0, 2.0, 0.0, 4.0, 1.0]) {
            approxim::assert_abs_diff_eq!(actual, expected, epsilon = 1e-10);
        }
    }
}
