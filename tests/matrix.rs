//! Integration tests for the public `MatrixView` and `MatrixViewMut` API.

use network_analysis::{MatrixView, MatrixViewMut};
use rayon::prelude::*;

#[test]
fn constructors_validate_shape() {
    let values = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];

    let matrix = MatrixView::from_column_slice(&values, 2, 3).expect("valid shape");
    assert_eq!(matrix.shape(), (2, 3));

    assert!(MatrixView::from_column_slice(&values, 3, 3).is_none());
    assert!(MatrixView::from_column_slice(&values[..5], 2, 3).is_none());
    assert!(MatrixView::from_column_slice(&[], 0, 0).is_some());

    assert!(MatrixView::from_column_slice_with_stride(&values, 2, 3, 2).is_some());
    assert!(MatrixView::from_column_slice_with_stride(&values, 2, 3, 1).is_none());
    assert!(MatrixView::from_column_slice_with_stride(&values[..5], 2, 3, 3).is_none());
}

#[test]
fn mutable_constructors_validate_shape() {
    let mut values = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];

    {
        let matrix = MatrixViewMut::from_column_slice(&mut values, 2, 3).expect("valid shape");
        assert_eq!(matrix.shape(), (2, 3));
    }

    assert!(MatrixViewMut::from_column_slice(&mut values, 3, 3).is_none());
    assert!(MatrixViewMut::from_column_slice_with_stride(&mut values, 2, 3, 2).is_some());
    assert!(MatrixViewMut::from_column_slice_with_stride(&mut values, 2, 3, 1).is_none());
}

#[test]
fn accessors_use_row_column_indices() {
    // [1 2 3]
    // [4 5 6]
    let values = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
    let matrix = MatrixView::from_column_slice(&values, 2, 3).expect("valid shape");

    assert_eq!(matrix.nrows(), 2);
    assert_eq!(matrix.ncols(), 3);
    assert_eq!(matrix.shape(), (2, 3));
    assert_eq!(matrix[(1, 0)], 4.0);
    assert_eq!(matrix[(0, 2)], 3.0);
    assert_eq!(matrix.get(0, 1), Some(&2.0));
    assert_eq!(matrix.get(2, 0), None);
    assert_eq!(matrix.get(0, 3), None);
}

#[test]
fn columns_and_element_iteration_are_column_major() {
    let values = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
    let matrix = MatrixView::from_column_slice(&values, 2, 3).expect("valid shape");

    assert_eq!(matrix.column(0), &[1.0, 4.0]);
    assert_eq!(matrix.column(2), &[3.0, 6.0]);
    assert_eq!(
        matrix.columns().collect::<Vec<_>>(),
        vec![&[1.0, 4.0][..], &[2.0, 5.0], &[3.0, 6.0]]
    );
    assert_eq!(
        matrix.iter().copied().collect::<Vec<_>>(),
        [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );
}

#[test]
fn parallel_columns_preserve_order() {
    let values = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
    let matrix = MatrixView::from_column_slice(&values, 2, 3).expect("valid shape");

    let sums: Vec<f64> = matrix
        .par_columns()
        .map(|column| column.iter().sum())
        .collect();
    assert_eq!(sums, [5.0, 7.0, 9.0]);
}

#[test]
fn strided_view_skips_padding() {
    // Columns are [1, 2] and [3, 4]; 99 marks padding.
    let values = [1.0, 2.0, 99.0, 3.0, 4.0, 99.0];
    let matrix = MatrixView::from_column_slice_with_stride(&values, 2, 2, 3).expect("valid shape");

    assert_eq!(matrix[(1, 0)], 2.0);
    assert_eq!(matrix[(0, 1)], 3.0);
    assert_eq!(matrix.column(1), &[3.0, 4.0]);
    assert_eq!(
        matrix.columns().collect::<Vec<_>>(),
        vec![&[1.0, 2.0][..], &[3.0, 4.0]]
    );
    assert_eq!(
        matrix.iter().copied().collect::<Vec<_>>(),
        [1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(
        matrix
            .par_columns()
            .map(|column| column.to_vec())
            .collect::<Vec<_>>(),
        vec![vec![1.0, 2.0], vec![3.0, 4.0]]
    );
}

#[test]
fn mutable_accessors_modify_only_matrix_elements() {
    let mut values = [0.0, 0.0, 99.0, 0.0, 0.0, 99.0];
    let mut matrix =
        MatrixViewMut::from_column_slice_with_stride(&mut values, 2, 2, 3).expect("valid shape");

    matrix[(0, 1)] = 3.0;
    *matrix.get_mut(1, 1).expect("in bounds") = 4.0;
    assert_eq!(matrix.get_mut(2, 0), None);
    assert_eq!(&matrix.column_mut(0)[..], &[0.0, 0.0][..]);
    matrix.column_mut(0).copy_from_slice(&[1.0, 2.0]);

    assert_eq!(values, [1.0, 2.0, 99.0, 3.0, 4.0, 99.0]);
}

#[test]
fn mutable_columns_are_disjoint() {
    let mut values = [0.0; 6];
    let mut matrix = MatrixViewMut::from_column_slice(&mut values, 2, 3).expect("valid shape");
    for (col, column) in matrix.columns_mut().enumerate() {
        column.fill((col + 1) as f64);
    }
    assert_eq!(values, [1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);
}

#[test]
fn mutable_iteration_is_column_major() {
    let mut values = [0.0; 6];
    let mut matrix = MatrixViewMut::from_column_slice(&mut values, 2, 3).expect("valid shape");

    for (idx, value) in matrix.iter_mut().enumerate() {
        *value = idx as f64;
    }

    assert_eq!(values, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn fill_preserves_padding() {
    let mut values = [1.0, 2.0, 99.0, 3.0, 4.0, 99.0];
    let mut matrix =
        MatrixViewMut::from_column_slice_with_stride(&mut values, 2, 2, 3).expect("valid shape");

    matrix.fill(0.5);
    assert_eq!(values, [0.5, 0.5, 99.0, 0.5, 0.5, 99.0]);
}

#[test]
fn parallel_mutable_columns_are_disjoint_and_ordered() {
    let mut values = [0.0, 0.0, 99.0, 0.0, 0.0, 99.0];
    let mut matrix =
        MatrixViewMut::from_column_slice_with_stride(&mut values, 2, 2, 3).expect("valid shape");

    matrix
        .par_columns_mut()
        .enumerate()
        .for_each(|(col, column)| column.fill((col + 1) as f64));

    assert_eq!(values, [1.0, 1.0, 99.0, 2.0, 2.0, 99.0]);
}

#[test]
fn zero_sized_matrix_has_no_elements() {
    let values: [f64; 0] = [];
    let matrix = MatrixView::from_column_slice(&values, 0, 0).expect("valid shape");

    assert_eq!(matrix.shape(), (0, 0));
    assert_eq!(matrix.columns().count(), 0);
    assert_eq!(matrix.iter().count(), 0);
    assert_eq!(matrix.par_columns().count(), 0);
}

#[test]
#[should_panic(expected = "matrix index out of bounds")]
fn immutable_index_out_of_bounds_panics() {
    let values = [1.0, 2.0, 3.0, 4.0];
    let matrix = MatrixView::from_column_slice(&values, 2, 2).expect("valid shape");
    let _ = matrix[(2, 0)];
}

#[test]
#[should_panic(expected = "column index out of bounds")]
fn immutable_column_out_of_bounds_panics() {
    let values = [1.0, 2.0, 3.0, 4.0];
    let matrix = MatrixView::from_column_slice(&values, 2, 2).expect("valid shape");
    let _ = matrix.column(2);
}

#[test]
#[should_panic(expected = "matrix index out of bounds")]
fn mutable_index_out_of_bounds_panics() {
    let mut values = [1.0, 2.0, 3.0, 4.0];
    let mut matrix = MatrixViewMut::from_column_slice(&mut values, 2, 2).expect("valid shape");
    matrix[(0, 2)] = 5.0;
}

#[test]
#[should_panic(expected = "column index out of bounds")]
fn mutable_column_out_of_bounds_panics() {
    let mut values = [1.0, 2.0, 3.0, 4.0];
    let mut matrix = MatrixViewMut::from_column_slice(&mut values, 2, 2).expect("valid shape");
    let _ = matrix.column_mut(2);
}
