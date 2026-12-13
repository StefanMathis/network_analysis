//! Backend-independent borrowed views of column-major matrices.

use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSlice, ParallelSliceMut};
use std::ops::{Index, IndexMut};

/**
An immutable view of a column-major matrix.

Rows and columns are indexed from zero using `(row, column)`. [`MatrixView::columns`]
iterates columns in ascending order, with rows in ascending order within each column.
[`MatrixView::iter`] follows the same column-major order. Each column is contiguous,
but no guarantee is made that adjacent columns are contiguous in memory.
*/
#[derive(Debug, Clone, Copy)]
pub struct MatrixView<'a> {
    values: &'a [f64],
    nrows: usize,
    ncols: usize,
    column_stride: usize,
}

impl<'a> MatrixView<'a> {
    pub(crate) fn new(values: &'a [f64], nrows: usize, ncols: usize) -> Self {
        Self::with_column_stride(values, nrows, ncols, nrows)
    }

    pub(crate) fn with_column_stride(
        values: &'a [f64],
        nrows: usize,
        ncols: usize,
        column_stride: usize,
    ) -> Self {
        assert!(column_stride >= nrows);
        let required = ncols.saturating_sub(1) * column_stride + nrows;
        assert!(values.len() >= required);
        Self {
            values,
            nrows,
            ncols,
            column_stride,
        }
    }

    /// Number of rows.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns the matrix dimensions as `(rows, columns)`.
    pub fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    /// Returns a reference to the element at `(row, column)`, if in bounds.
    pub fn get(&self, row: usize, col: usize) -> Option<&'a f64> {
        if row < self.nrows && col < self.ncols {
            self.values.get(col * self.column_stride + row)
        } else {
            None
        }
    }

    /// Returns a contiguous column slice. Panics if `col` is out of bounds.
    pub fn column(&self, col: usize) -> &'a [f64] {
        assert!(col < self.ncols);
        &self.values[col * self.column_stride..col * self.column_stride + self.nrows]
    }

    /// Iterates over columns in ascending order. Each column is a contiguous slice.
    pub fn columns(&self) -> impl Iterator<Item = &'a [f64]> + '_ {
        (0..self.ncols).map(move |col| self.column(col))
    }

    /// Iterates over elements in column-major order.
    pub fn iter(&self) -> impl Iterator<Item = &'a f64> + '_ {
        self.columns().flat_map(|column| column.iter())
    }

    /// Iterates over columns in ascending order in parallel.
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

Rows and columns are indexed from zero using `(row, column)`. [`MatrixViewMut::columns_mut`]
iterates columns in ascending order, with rows in ascending order within each column.
[`MatrixViewMut::iter_mut`] follows the same column-major order. Each column is contiguous,
but no guarantee is made that adjacent columns are contiguous in memory.
*/
#[derive(Debug)]
pub struct MatrixViewMut<'a> {
    values: &'a mut [f64],
    nrows: usize,
    ncols: usize,
    column_stride: usize,
}

impl<'a> MatrixViewMut<'a> {
    pub(crate) fn new(values: &'a mut [f64], nrows: usize, ncols: usize) -> Self {
        Self::with_column_stride(values, nrows, ncols, nrows)
    }

    pub(crate) fn with_column_stride(
        values: &'a mut [f64],
        nrows: usize,
        ncols: usize,
        column_stride: usize,
    ) -> Self {
        assert!(column_stride >= nrows);
        let required = ncols.saturating_sub(1) * column_stride + nrows;
        assert!(values.len() >= required);
        Self {
            values,
            nrows,
            ncols,
            column_stride,
        }
    }

    /// Number of rows.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns the matrix dimensions as `(rows, columns)`.
    pub fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    /// Returns a mutable reference to the element at `(row, column)`, if in bounds.
    pub fn get_mut(&mut self, row: usize, col: usize) -> Option<&mut f64> {
        if row < self.nrows && col < self.ncols {
            self.values.get_mut(col * self.column_stride + row)
        } else {
            None
        }
    }

    /// Returns a contiguous mutable column slice. Panics if `col` is out of bounds.
    pub fn column_mut(&mut self, col: usize) -> &mut [f64] {
        assert!(col < self.ncols);
        &mut self.values[col * self.column_stride..col * self.column_stride + self.nrows]
    }

    /// Iterates over columns in ascending order as disjoint contiguous slices.
    pub fn columns_mut(&mut self) -> impl Iterator<Item = &mut [f64]> + '_ {
        self.values
            .chunks_mut(self.column_stride.max(1))
            .take(self.ncols)
            .map(|column| &mut column[..self.nrows])
    }

    /// Iterates mutably over elements in column-major order.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut f64> + '_ {
        self.columns_mut().flat_map(|column| column.iter_mut())
    }

    /// Sets every matrix element to `value`.
    pub fn fill(&mut self, value: f64) {
        for column in self.columns_mut() {
            column.fill(value);
        }
    }

    /// Iterates over disjoint columns in ascending order in parallel.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexing_and_iteration_are_column_major() {
        let matrix = MatrixView::new(&[1.0, 4.0, 2.0, 5.0, 3.0, 6.0], 2, 3);
        assert_eq!(matrix.shape(), (2, 3));
        assert_eq!(matrix[(0, 2)], 3.0);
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
    fn mutable_columns_are_disjoint() {
        let mut values = [0.0; 6];
        let mut matrix = MatrixViewMut::new(&mut values, 2, 3);
        for (col, column) in matrix.columns_mut().enumerate() {
            column.fill((col + 1) as f64);
        }
        assert_eq!(values, [1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);
    }

    #[test]
    fn strided_columns_skip_backend_padding() {
        let values = [1.0, 2.0, 99.0, 3.0, 4.0, 99.0];
        let matrix = MatrixView::with_column_stride(&values, 2, 2, 3);
        assert_eq!(matrix[(1, 0)], 2.0);
        assert_eq!(matrix[(0, 1)], 3.0);
        assert_eq!(
            matrix.iter().copied().collect::<Vec<_>>(),
            [1.0, 2.0, 3.0, 4.0]
        );

        let mut values = [0.0, 0.0, 99.0, 0.0, 0.0, 99.0];
        let mut matrix = MatrixViewMut::with_column_stride(&mut values, 2, 2, 3);
        for (col, column) in matrix.columns_mut().enumerate() {
            column.fill((col + 1) as f64);
        }
        assert_eq!(values, [1.0, 1.0, 99.0, 2.0, 2.0, 99.0]);
    }
}
