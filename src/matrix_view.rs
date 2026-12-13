//! Backend-independent borrowed views of column-major matrices.

use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSlice, ParallelSliceMut};
use std::ops::{Index, IndexMut};

/**
An immutable view of a column-major matrix.

Rows and columns are indexed from zero using `(row, column)`.
[`MatrixView::columns`] iterates columns in ascending order, with rows in
ascending order within each column. [`MatrixView::iter`] follows the same
column-major order. Each column is contiguous, but no guarantee is made that
adjacent columns are contiguous in memory.

# Example

```
use network_analysis::MatrixView;

// Column-major storage of the matrix
// [1 2 3]
// [4 5 6]
let values = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
let matrix = MatrixView::from_column_slice(&values, 2, 3).expect("valid shape");

assert_eq!(matrix[(0, 0)], 1.0);
assert_eq!(matrix[(1, 2)], 6.0);
assert_eq!(matrix.shape(), (2, 3));

assert_eq!(
    matrix.columns().collect::<Vec<_>>(),
    vec![&[1.0, 4.0][..], &[2.0, 5.0], &[3.0, 6.0]]
);

// Elements are visited in column-major order.
assert_eq!(
    matrix.iter().copied().collect::<Vec<_>>(),
    [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
);
```
*/
#[derive(Debug, Clone, Copy)]
pub struct MatrixView<'a> {
    values: &'a [f64],
    nrows: usize,
    ncols: usize,
    column_stride: usize,
}

impl<'a> MatrixView<'a> {
    /**
    Creates a view over a contiguous column-major slice.

    Returns `None` if the slice length is not exactly `nrows * ncols`.

    # Example

    ```
    use network_analysis::MatrixView;

    let values = [1.0, 2.0, 3.0, 4.0];
    let matrix =
        MatrixView::from_column_slice(&values, 2, 2).expect("valid shape");
    assert_eq!(matrix.shape(), (2, 2));

    assert!(MatrixView::from_column_slice(&values, 3, 2).is_none());
    ```
    */
    pub fn from_column_slice(values: &'a [f64], nrows: usize, ncols: usize) -> Option<Self> {
        let length = nrows.checked_mul(ncols)?;
        if values.len() != length {
            return None;
        }
        Some(Self {
            values,
            nrows,
            ncols,
            column_stride: nrows,
        })
    }

    /**
    Creates a view over a column-major buffer whose columns may contain padding.

    `column_stride` is the distance in elements between the starts of
    consecutive columns and must be at least `nrows`. The slice must cover the
    last element of the last column; trailing elements beyond that are ignored.
    Padding elements between columns are skipped by all accessors and iterators.

    Returns `None` if `column_stride < nrows` or the slice is too short.

    # Example

    ```
    use network_analysis::MatrixView;

    // The value 99 is padding and is not part of the matrix.
    let values = [1.0, 2.0, 99.0, 3.0, 4.0, 99.0];
    let matrix = MatrixView::from_column_slice_with_stride(&values, 2, 2, 3)
        .expect("valid shape");

    assert_eq!(matrix[(0, 0)], 1.0);
    assert_eq!(matrix[(1, 0)], 2.0);
    assert_eq!(matrix[(0, 1)], 3.0);
    assert_eq!(matrix[(1, 1)], 4.0);

    assert_eq!(
        matrix.iter().copied().collect::<Vec<_>>(),
        [1.0, 2.0, 3.0, 4.0]
    );

    // A stride smaller than the row count cannot describe distinct columns.
    assert!(
        MatrixView::from_column_slice_with_stride(&values, 2, 2, 1).is_none()
    );
    ```
    */
    pub fn from_column_slice_with_stride(
        values: &'a [f64],
        nrows: usize,
        ncols: usize,
        column_stride: usize,
    ) -> Option<Self> {
        if column_stride < nrows {
            return None;
        }
        let required = required_len(nrows, ncols, column_stride)?;
        if values.len() < required {
            return None;
        }
        Some(Self {
            values,
            nrows,
            ncols,
            column_stride,
        })
    }

    pub(crate) fn new(values: &'a [f64], nrows: usize, ncols: usize) -> Self {
        Self::from_column_slice(values, nrows, ncols)
            .expect("slice length must match the matrix shape")
    }

    /**
    Returns the number of rows.

    # Example

    ```
    use network_analysis::MatrixView;

    let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let matrix =
        MatrixView::from_column_slice(&values, 2, 3).expect("valid shape");
    assert_eq!(matrix.nrows(), 2);
    ```
    */
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /**
    Returns the number of columns.

    # Example

    ```
    use network_analysis::MatrixView;

    let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let matrix =
        MatrixView::from_column_slice(&values, 2, 3).expect("valid shape");
    assert_eq!(matrix.ncols(), 3);
    ```
    */
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /**
    Returns the matrix dimensions as `(rows, columns)`.

    # Example

    ```
    use network_analysis::MatrixView;

    let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let matrix =
        MatrixView::from_column_slice(&values, 2, 3).expect("valid shape");
    assert_eq!(matrix.shape(), (2, 3));
    ```
    */
    pub fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    /**
    Returns a reference to the element at `(row, column)`, or `None` if the
    index is out of bounds.

    # Example

    ```
    use network_analysis::MatrixView;

    let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let matrix =
        MatrixView::from_column_slice(&values, 2, 3).expect("valid shape");

    assert_eq!(matrix.get(1, 2), Some(&6.0));
    assert_eq!(matrix.get(2, 0), None);
    assert_eq!(matrix.get(0, 3), None);
    ```
    */
    pub fn get(&self, row: usize, col: usize) -> Option<&'a f64> {
        if row < self.nrows && col < self.ncols {
            self.values.get(col * self.column_stride + row)
        } else {
            None
        }
    }

    /**
    Returns a contiguous slice for `col`.

    # Panics

    Panics if `col >= self.ncols()`.

    # Example

    ```
    use network_analysis::MatrixView;

    // [1 2 3]
    // [4 5 6]
    let values = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
    let matrix =
        MatrixView::from_column_slice(&values, 2, 3).expect("valid shape");

    assert_eq!(matrix.column(0), &[1.0, 4.0]);
    assert_eq!(matrix.column(2), &[3.0, 6.0]);
    ```
    */
    pub fn column(&self, col: usize) -> &'a [f64] {
        assert!(col < self.ncols, "column index out of bounds");
        &self.values[col * self.column_stride..col * self.column_stride + self.nrows]
    }

    /**
    Iterates over columns in ascending order.

    Each item is a contiguous slice containing the rows of one column. Adjacent
    slices are not guaranteed to be contiguous with one another.

    # Example

    ```
    use network_analysis::MatrixView;

    let values = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
    let matrix =
        MatrixView::from_column_slice(&values, 2, 3).expect("valid shape");

    let columns: Vec<&[f64]> = matrix.columns().collect();
    assert_eq!(columns, vec![&[1.0, 4.0][..], &[2.0, 5.0], &[3.0, 6.0]]);
    ```
    */
    pub fn columns(&self) -> impl Iterator<Item = &'a [f64]> + '_ {
        (0..self.ncols).map(move |col| self.column(col))
    }

    /**
    Iterates over all elements in column-major order.

    # Example

    ```
    use network_analysis::MatrixView;

    let values = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
    let matrix =
        MatrixView::from_column_slice(&values, 2, 3).expect("valid shape");

    let elements: Vec<f64> = matrix.iter().copied().collect();
    assert_eq!(elements, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    ```
    */
    pub fn iter(&self) -> impl Iterator<Item = &'a f64> + '_ {
        self.columns().flat_map(|column| column.iter())
    }

    /**
    Iterates over columns in ascending order in parallel.

    The iterator is indexed and yields columns in the same order as
    [`MatrixView::columns`]. Parallel collection therefore preserves the column
    order.

    # Example

    ```
    use network_analysis::MatrixView;
    use rayon::prelude::*;

    let values = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
    let matrix =
        MatrixView::from_column_slice(&values, 2, 3).expect("valid shape");

    let column_sums: Vec<f64> = matrix
        .par_columns()
        .map(|column| column.iter().sum())
        .collect();
    assert_eq!(column_sums, [5.0, 7.0, 9.0]);
    ```
    */
    pub fn par_columns(&self) -> impl IndexedParallelIterator<Item = &'a [f64]> + '_ {
        self.values
            .par_chunks(self.column_stride.max(1))
            .take(self.ncols)
            .map(|column| &column[..self.nrows])
    }
}

impl Index<(usize, usize)> for MatrixView<'_> {
    type Output = f64;

    fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
        self.get(row, col).expect("matrix index out of bounds")
    }
}

/**
A mutable view of a column-major matrix.

Rows and columns are indexed from zero using `(row, column)`.
[`MatrixViewMut::columns_mut`] iterates columns in ascending order, with rows in
ascending order within each column. [`MatrixViewMut::iter_mut`] follows the same
column-major order. Each column is contiguous, but no guarantee is made that
adjacent columns are contiguous in memory.

# Example

```
use network_analysis::MatrixViewMut;

// Column-major storage of the matrix
// [1 2]
// [3 4]
let mut values = [1.0, 3.0, 2.0, 4.0];
let mut matrix =
    MatrixViewMut::from_column_slice(&mut values, 2, 2).expect("valid shape");

assert_eq!(matrix[(0, 0)], 1.0);
matrix[(1, 1)] = 10.0;

assert_eq!(values, [1.0, 3.0, 2.0, 10.0]);
```
*/
#[derive(Debug)]
pub struct MatrixViewMut<'a> {
    values: &'a mut [f64],
    nrows: usize,
    ncols: usize,
    column_stride: usize,
}

impl<'a> MatrixViewMut<'a> {
    /**
    Creates a mutable view over a contiguous column-major slice.

    Returns `None` if the slice length is not exactly `nrows * ncols`.

    # Example

    ```
    use network_analysis::MatrixViewMut;

    let mut values = [1.0, 2.0, 3.0, 4.0];
    let mut matrix =
    MatrixViewMut::from_column_slice(&mut values, 2, 2).expect("valid shape");
    matrix[(0, 1)] = 5.0;

    assert_eq!(values, [1.0, 2.0, 5.0, 4.0]);
    assert!(MatrixViewMut::from_column_slice(&mut values, 3, 2).is_none());
    ```
    */
    pub fn from_column_slice(values: &'a mut [f64], nrows: usize, ncols: usize) -> Option<Self> {
        let length = nrows.checked_mul(ncols)?;
        if values.len() != length {
            return None;
        }
        Some(Self {
            values,
            nrows,
            ncols,
            column_stride: nrows,
        })
    }

    /**
    Creates a mutable view over a column-major buffer whose columns may contain
    padding.

    `column_stride` is the distance in elements between the starts of
    consecutive columns and must be at least `nrows`. The slice must cover the
    last element of the last column; trailing elements beyond that are ignored.
    Padding elements between columns are skipped by all accessors and iterators.

    Returns `None` if `column_stride < nrows` or the slice is too short.

    # Example

    ```
    use network_analysis::MatrixViewMut;

    let mut values = [1.0, 2.0, 99.0, 3.0, 4.0, 99.0];
    let mut matrix =
        MatrixViewMut::from_column_slice_with_stride(&mut values, 2, 2, 3)
            .expect("valid shape");

    matrix[(0, 1)] = 30.0;
    matrix.fill(0.0);

    // The padding values are left untouched.
    assert_eq!(values, [0.0, 0.0, 99.0, 0.0, 0.0, 99.0]);
    assert!(
        MatrixViewMut::from_column_slice_with_stride(&mut values, 2, 2, 1)
            .is_none()
    );
    ```
    */
    pub fn from_column_slice_with_stride(
        values: &'a mut [f64],
        nrows: usize,
        ncols: usize,
        column_stride: usize,
    ) -> Option<Self> {
        if column_stride < nrows {
            return None;
        }
        let required = required_len(nrows, ncols, column_stride)?;
        if values.len() < required {
            return None;
        }
        Some(Self {
            values,
            nrows,
            ncols,
            column_stride,
        })
    }

    pub(crate) fn new(values: &'a mut [f64], nrows: usize, ncols: usize) -> Self {
        Self::from_column_slice(values, nrows, ncols)
            .expect("slice length must match the matrix shape")
    }

    /**
    Returns the number of rows.

    # Example

    ```
    use network_analysis::MatrixViewMut;

    let mut values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let matrix =
        MatrixViewMut::from_column_slice(&mut values, 2, 3)
            .expect("valid shape");
    assert_eq!(matrix.nrows(), 2);
    ```
    */
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /**
    Returns the number of columns.

    # Example

    ```
    use network_analysis::MatrixViewMut;

    let mut values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let matrix =
        MatrixViewMut::from_column_slice(&mut values, 2, 3)
            .expect("valid shape");
    assert_eq!(matrix.ncols(), 3);
    ```
    */
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /**
    Returns the matrix dimensions as `(rows, columns)`.

    # Example

    ```
    use network_analysis::MatrixViewMut;

    let mut values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let matrix =
        MatrixViewMut::from_column_slice(&mut values, 2, 3)
            .expect("valid shape");
    assert_eq!(matrix.shape(), (2, 3));
    ```
    */
    pub fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    /**
    Returns a mutable reference to the element at `(row, column)`, or `None` if
    the index is out of bounds.

    # Example

    ```
    use network_analysis::MatrixViewMut;

    let mut values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut matrix =
        MatrixViewMut::from_column_slice(&mut values, 2, 3)
            .expect("valid shape");

    *matrix.get_mut(0, 2).expect("in bounds") = 30.0;
    assert_eq!(matrix[(0, 2)], 30.0);
    assert_eq!(matrix.get_mut(2, 0), None);
    ```
    */
    pub fn get_mut(&mut self, row: usize, col: usize) -> Option<&mut f64> {
        if row < self.nrows && col < self.ncols {
            self.values.get_mut(col * self.column_stride + row)
        } else {
            None
        }
    }

    /**
    Returns a contiguous mutable slice for `col`.

    # Panics

    Panics if `col >= self.ncols()`.

    # Example

    ```
    use network_analysis::MatrixViewMut;

    // [1 2 3]
    // [4 5 6]
    let mut values = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
    let mut matrix =
        MatrixViewMut::from_column_slice(&mut values, 2, 3)
            .expect("valid shape");

    matrix.column_mut(0).fill(0.0);
    assert_eq!(values, [0.0, 0.0, 2.0, 5.0, 3.0, 6.0]);
    ```
    */
    pub fn column_mut(&mut self, col: usize) -> &mut [f64] {
        assert!(col < self.ncols, "column index out of bounds");
        &mut self.values[col * self.column_stride..col * self.column_stride + self.nrows]
    }

    /**
    Iterates over disjoint columns in ascending order.

    Each item is a contiguous slice containing the rows of one column. Adjacent
    slices are not guaranteed to be contiguous with one another.

    # Example

    ```
    use network_analysis::MatrixViewMut;

    let mut values = [0.0; 6];
    let mut matrix =
        MatrixViewMut::from_column_slice(&mut values, 2, 3)
            .expect("valid shape");

    for (col, column) in matrix.columns_mut().enumerate() {
        column.fill((col + 1) as f64);
    }

    assert_eq!(values, [1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);
    ```
    */
    pub fn columns_mut(&mut self) -> impl Iterator<Item = &mut [f64]> + '_ {
        self.values
            .chunks_mut(self.column_stride.max(1))
            .take(self.ncols)
            .map(|column| &mut column[..self.nrows])
    }

    /**
    Iterates mutably over all elements in column-major order.

    # Example

    ```
    use network_analysis::MatrixViewMut;

    let mut values = [0.0; 6];
    let mut matrix =
        MatrixViewMut::from_column_slice(&mut values, 2, 3)
            .expect("valid shape");

    for (idx, value) in matrix.iter_mut().enumerate() {
        *value = idx as f64;
    }

    assert_eq!(values, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    ```
    */
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut f64> + '_ {
        self.columns_mut().flat_map(|column| column.iter_mut())
    }

    /**
    Sets every matrix element to `value`.

    Padding and trailing elements outside the matrix shape are not modified.

    # Example

    ```
    use network_analysis::MatrixViewMut;

    let mut values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut matrix =
        MatrixViewMut::from_column_slice(&mut values, 2, 3)
            .expect("valid shape");

    matrix.fill(0.5);
    assert_eq!(values, [0.5; 6]);
    ```
    */
    pub fn fill(&mut self, value: f64) {
        for column in self.columns_mut() {
            column.fill(value);
        }
    }

    /**
    Iterates over disjoint columns in ascending order in parallel.

    The iterator is indexed and yields columns in the same order as
    [`MatrixViewMut::columns_mut`].

    # Example

    ```
    use network_analysis::MatrixViewMut;
    use rayon::prelude::*;

    let mut values = [0.0; 6];
    let mut matrix =
        MatrixViewMut::from_column_slice(&mut values, 2, 3)
            .expect("valid shape");

    matrix
        .par_columns_mut()
        .enumerate()
        .for_each(|(col, column)| column.fill((col + 1) as f64));

    assert_eq!(values, [1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);
    ```
    */
    pub fn par_columns_mut(&mut self) -> impl IndexedParallelIterator<Item = &mut [f64]> + '_ {
        self.values
            .par_chunks_mut(self.column_stride.max(1))
            .take(self.ncols)
            .map(|column| &mut column[..self.nrows])
    }
}

impl Index<(usize, usize)> for MatrixViewMut<'_> {
    type Output = f64;

    fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
        assert!(
            row < self.nrows && col < self.ncols,
            "matrix index out of bounds"
        );
        &self.values[col * self.column_stride + row]
    }
}

impl IndexMut<(usize, usize)> for MatrixViewMut<'_> {
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut Self::Output {
        assert!(
            row < self.nrows && col < self.ncols,
            "matrix index out of bounds"
        );
        &mut self.values[col * self.column_stride + row]
    }
}

/// Number of elements a column-major buffer must contain for the given shape.
fn required_len(nrows: usize, ncols: usize, column_stride: usize) -> Option<usize> {
    if ncols == 0 {
        return Some(0);
    }
    ncols
        .checked_sub(1)?
        .checked_mul(column_stride)?
        .checked_add(nrows)
}

#[cfg(test)]
mod tests {
    use super::*;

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

        let matrix = MatrixViewMut::from_column_slice(&mut values, 2, 3).expect("valid shape");
        assert_eq!(matrix.shape(), (2, 3));
        drop(matrix);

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
        let matrix =
            MatrixView::from_column_slice_with_stride(&values, 2, 2, 3).expect("valid shape");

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
        let mut matrix = MatrixViewMut::from_column_slice_with_stride(&mut values, 2, 2, 3)
            .expect("valid shape");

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
        let mut matrix = MatrixViewMut::new(&mut values, 2, 3);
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
        let mut matrix = MatrixViewMut::from_column_slice_with_stride(&mut values, 2, 2, 3)
            .expect("valid shape");

        matrix.fill(0.5);
        assert_eq!(values, [0.5, 0.5, 99.0, 0.5, 0.5, 99.0]);
    }

    #[test]
    fn parallel_mutable_columns_are_disjoint_and_ordered() {
        let mut values = [0.0, 0.0, 99.0, 0.0, 0.0, 99.0];
        let mut matrix = MatrixViewMut::from_column_slice_with_stride(&mut values, 2, 2, 3)
            .expect("valid shape");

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
}
