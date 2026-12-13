/*!
Column-major matrix types shared by the network analyses.

This module separates matrix ownership from matrix access, so that numerical
data is stored once and can be inspected or modified through lightweight
views.

- [`Matrix`] is the crate-internal, owning container. The analysis structs
  store their coefficient, coupling and excitation matrices in a `Matrix`,
  which owns a single contiguous allocation in column-major order. Its API is
  crate-private and oriented towards construction and in-place numerical
  work: whole-buffer access, element indexing, transposition and parallel
  column iteration. It is deliberately not part of the public interface, so
  the storage representation can change with the numerical backend.

- [`MatrixView`] and [`MatrixViewMut`] are the public, non-owning views. They
  borrow existing storage and expose the read-only and mutable matrix
  interfaces used by callers, for example for the coupling matrices returned
  by [`MeshAnalysis`](crate::MeshAnalysis) and
  [`NodalAnalysis`](crate::NodalAnalysis), or for the Jacobian handed to a
  custom Jacobian callback. Views can describe columns with padding between
  them, whereas the owning `Matrix` currently stores dense, contiguous
  columns, which keeps the public interface independent of the storage
  strategy of the numerical backend.

A view borrows its storage for the lifetime of the view, and a mutable view
guarantees exclusive access to the viewed elements. Neither view type owns
memory or controls the allocation it refers to. Consequently, internal code
keeps ownership in `Matrix` and only creates a view when data crosses into
the public API or a user callback.

All types in this module share the same conventions: rows and columns are
zero-based and indexed as `(row, column)`, iteration is column-major, and the
rows within each column are contiguous.

The [`linalg`](crate::linalg) module is the only place where storage is
handed to the numerical backend.
*/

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

/// Owned column-major matrix storage, kept private to the crate.

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Matrix<T = f64> {
    values: Vec<T>,
    nrows: usize,
    ncols: usize,
}

impl<T: Clone> Matrix<T> {
    pub(crate) fn repeat(nrows: usize, ncols: usize, value: T) -> Self {
        Self {
            values: vec![value; nrows * ncols],
            nrows,
            ncols,
        }
    }

    pub(crate) fn from_fn(
        nrows: usize,
        ncols: usize,
        mut f: impl FnMut(usize, usize) -> T,
    ) -> Self {
        let mut values = Vec::with_capacity(nrows * ncols);
        for col in 0..ncols {
            for row in 0..nrows {
                values.push(f(row, col));
            }
        }
        Self {
            values,
            nrows,
            ncols,
        }
    }
}

impl Matrix<f64> {
    pub(crate) fn scale_mut(&mut self, scale: f64) {
        self.values.iter_mut().for_each(|value| *value *= scale);
    }

    pub(crate) fn par_columns_mut(
        &mut self,
    ) -> impl IndexedParallelIterator<Item = &mut [f64]> + '_ {
        self.values
            .par_chunks_mut(self.nrows.max(1))
            .take(self.ncols)
    }
}

impl<T> Matrix<T> {
    pub(crate) fn nrows(&self) -> usize {
        self.nrows
    }

    pub(crate) fn ncols(&self) -> usize {
        self.ncols
    }

    pub(crate) fn as_slice(&self) -> &[T] {
        &self.values
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.values
    }

    pub(crate) fn iter(&self) -> std::slice::Iter<'_, T> {
        self.values.iter()
    }

    pub(crate) fn row_iter(&self) -> impl Iterator<Item = MatrixRow<'_, T>> {
        (0..self.nrows).map(|row| MatrixRow { matrix: self, row })
    }

    #[cfg(test)]
    pub(crate) fn row(&self, row: usize) -> MatrixRow<'_, T> {
        MatrixRow { matrix: self, row }
    }

    #[cfg(test)]
    pub(crate) fn column(&self, col: usize) -> &[T] {
        let start = col * self.nrows;
        &self.values[start..start + self.nrows]
    }

    pub(crate) fn transpose(&self) -> Self
    where
        T: Clone,
    {
        Self::from_fn(self.ncols, self.nrows, |row, col| self[(col, row)].clone())
    }
}

pub(crate) struct MatrixRow<'a, T> {
    matrix: &'a Matrix<T>,
    row: usize,
}

impl<T> MatrixRow<'_, T> {
    pub(crate) fn iter(&self) -> impl Iterator<Item = &T> {
        (0..self.matrix.ncols).map(|col| &self.matrix[(self.row, col)])
    }
}

impl<T> Index<usize> for MatrixRow<'_, T> {
    type Output = T;
    fn index(&self, col: usize) -> &Self::Output {
        &self.matrix[(self.row, col)]
    }
}

impl<T> Index<(usize, usize)> for Matrix<T> {
    type Output = T;
    fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
        &self.values[col * self.nrows + row]
    }
}

impl<T> IndexMut<(usize, usize)> for Matrix<T> {
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut Self::Output {
        &mut self.values[col * self.nrows + row]
    }
}

impl std::ops::Neg for Matrix<f64> {
    type Output = Self;
    fn neg(mut self) -> Self::Output {
        self.values.iter_mut().for_each(|value| *value = -*value);
        self
    }
}
