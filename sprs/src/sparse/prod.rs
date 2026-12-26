//! Sparse matrix product

use crate::dense_vector::{DenseVector, DenseVectorMut};
use crate::indexing::SpIndex;
use crate::sparse::compressed::SpMatView;
use crate::sparse::prelude::*;
use crate::Ix2;
use ndarray::{ArrayView, ArrayViewMut, Axis};
use num_traits::Num;

/// Compute the dot product of two sparse vectors, using binary search to find matching indices.
///
/// Runs in O(MlogN) time, where M and N are the number of non-zero entries in each vector.
pub fn csvec_dot_by_binary_search<N, I, A, B>(
    vec1: CsVecViewI<A, I>,
    vec2: CsVecViewI<B, I>,
) -> N
where
    I: SpIndex,
    N: crate::MulAcc<A, B> + num_traits::Zero,
{
    // Check vec1.nnz<vec2.nnz
    // Reverse the dot product vec1 and vec2, but preserve possibly non-commutative MulAcc
    // through a lamba.
    if vec1.nnz() > vec2.nnz() {
        csvec_dot_by_binary_search_impl(vec2, vec1, |acc: &mut N, a, b| {
            acc.mul_acc(b, a);
        })
    } else {
        csvec_dot_by_binary_search_impl(vec1, vec2, |acc: &mut N, a, b| {
            acc.mul_acc(a, b);
        })
    }
}

/// Inner routine of `csvec_dot_by_binary_search`, removes need for commutative `MulAcc`
pub(crate) fn csvec_dot_by_binary_search_impl<N, I, A, B, F>(
    vec1: CsVecViewI<A, I>,
    vec2: CsVecViewI<B, I>,
    mul_acc: F,
) -> N
where
    F: Fn(&mut N, &A, &B),
    I: SpIndex,
    N: num_traits::Zero,
{
    assert!(vec1.nnz() <= vec2.nnz());
    // vec1.nnz is smaller
    let (mut idx1, mut val1, mut idx2, mut val2) =
        (vec1.indices(), vec1.data(), vec2.indices(), vec2.data());

    let mut sum = N::zero();
    while !idx1.is_empty() && !idx2.is_empty() {
        debug_assert_eq!(idx1.len(), val1.len());
        debug_assert_eq!(idx2.len(), val2.len());

        let (found, i) = match idx2.binary_search(&idx1[0]) {
            Ok(i) => (true, i),
            Err(i) => (false, i),
        };
        if found {
            mul_acc(&mut sum, &val1[0], &val2[i]);
        }
        idx1 = &idx1[1..];
        val1 = &val1[1..];
        idx2 = &idx2[i..];
        val2 = &val2[i..];
    }
    sum
}

/// Multiply a sparse CSC matrix with a dense vector and accumulate the result
/// into another dense vector
pub fn mul_acc_mat_vec_csc<N, I, Iptr, V, VRes, A, B>(
    mat: CsMatViewI<A, I, Iptr>,
    in_vec: V,
    mut res_vec: VRes,
) where
    N: crate::MulAcc<A, B>,
    I: SpIndex,
    Iptr: SpIndex,
    V: DenseVector<Scalar = B>,
    VRes: DenseVectorMut<Scalar = N>,
{
    let mat = mat.view();
    assert!(
        mat.cols() == in_vec.dim() && mat.rows() == res_vec.dim(),
        "Dimension mismatch"
    );
    assert!(mat.is_csc(), "Storage mismatch");

    for (col_ind, vec) in mat.outer_iterator().enumerate() {
        let vec_elem = in_vec.index(col_ind);
        for (row_ind, mtx_elem) in vec.iter() {
            // TODO: unsafe access to value? needs bench
            res_vec.index_mut(row_ind).mul_acc(mtx_elem, vec_elem);
        }
    }
}

/// Contiguous-slice CSR matrix-vector multiply-accumulate (`y += A * x`) fast
/// path, shared by [`mul_acc_mat_vec_csr`] and [`csr_mulacc_dense_colmaj`].
///
/// Relies on the `CsMat` structural invariant documented on
/// [`CsMatBase::new_unchecked`]: `indptr` has length `rows + 1` with monotone
/// offsets within `0..=nnz`, `indices.len() == data.len() == nnz`, and every
/// column index is strictly less than `mat.cols() == in_slice.len()`.
#[inline]
fn mul_acc_mat_vec_csr_slices<N, A, B, I, Iptr>(
    mat: &CsMatViewI<A, I, Iptr>,
    in_slice: &[B],
    res_slice: &mut [N],
) where
    N: crate::MulAcc<A, B>,
    I: SpIndex,
    Iptr: SpIndex,
{
    debug_assert_eq!(mat.cols(), in_slice.len());
    debug_assert_eq!(mat.rows(), res_slice.len());
    debug_assert!(mat.is_csr());

    let indptr = mat.indptr();
    let indptr_raw = indptr.raw_storage();
    let indices = mat.indices();
    let data = mat.data();
    let nrows = mat.rows();

    if nrows == 0 {
        return;
    }

    assert_eq!(indptr_raw.len(), nrows + 1);
    assert_eq!(indices.len(), data.len());

    let offset = indptr_raw[0].index_unchecked();
    let nnz = indices.len();

    for (row, tv) in res_slice.iter_mut().enumerate() {
        // SAFETY: `indptr_raw.len() == nrows + 1 == res_slice.len() + 1` by
        // `CsMat` structural invariants.
        let start =
            unsafe { indptr_raw.get_unchecked(row).index_unchecked() } - offset;
        let end =
            unsafe { indptr_raw.get_unchecked(row + 1).index_unchecked() }
                - offset;
        debug_assert!(start <= end && end <= nnz);

        // SAFETY: `start <= end <= nnz == indices.len() == data.len()`, and
        // every column index is `< ncols == in_slice.len()` by `CsMat`
        // structural invariants.
        unsafe {
            let row_indices = indices.get_unchecked(start..end);
            let row_data = data.get_unchecked(start..end);
            tv.mul_acc_csr_row_unchecked(row_indices, row_data, in_slice);
        }
    }
}

/// Multiply a sparse CSR matrix with a dense vector and accumulate the result
/// into another dense vector
pub fn mul_acc_mat_vec_csr<N, A, B, I, Iptr, V, VRes>(
    mat: CsMatViewI<A, I, Iptr>,
    in_vec: V,
    mut res_vec: VRes,
) where
    N: crate::MulAcc<A, B>,
    I: SpIndex,
    Iptr: SpIndex,
    V: DenseVector<Scalar = B>,
    VRes: DenseVectorMut<Scalar = N>,
{
    assert!(
        mat.cols() == in_vec.dim() && mat.rows() == res_vec.dim(),
        "Dimension mismatch"
    );
    assert!(mat.is_csr(), "Storage mismatch");

    if let (Some(in_slice), Some(res_slice)) = (
        in_vec.as_contiguous_slice(),
        res_vec.as_contiguous_slice_mut(),
    ) {
        mul_acc_mat_vec_csr_slices(&mat, in_slice, res_slice);
        return;
    }

    for (row_ind, vec) in mat.outer_iterator().enumerate() {
        let tv = res_vec.index_mut(row_ind);
        for (col_ind, mtx_elem) in vec.iter() {
            tv.mul_acc(mtx_elem, in_vec.index(col_ind));
        }
    }
}

/// Allocate the appropriate workspace for a CSR-CSR product
pub fn workspace_csr<N, A, B, I, Iptr, Mat1, Mat2>(
    _: &Mat1,
    rhs: &Mat2,
) -> Vec<N>
where
    N: Clone + Num,
    I: SpIndex,
    Iptr: SpIndex,
    Mat1: SpMatView<A, I, Iptr>,
    Mat2: SpMatView<B, I, Iptr>,
{
    let len = rhs.view().cols();
    vec![N::zero(); len]
}

/// Allocate the appropriate workspace for a CSC-CSC product
pub fn workspace_csc<N, A, B, I, Iptr, Mat1, Mat2>(
    lhs: &Mat1,
    _: &Mat2,
) -> Vec<N>
where
    N: Clone + Num,
    I: SpIndex,
    Iptr: SpIndex,
    Mat1: SpMatView<A, I, Iptr>,
    Mat2: SpMatView<B, I, Iptr>,
{
    let len = lhs.view().rows();
    vec![N::zero(); len]
}

/// CSR-vector multiplication
pub fn csr_mul_csvec<N, A, B, I, Iptr>(
    lhs: CsMatViewI<A, I, Iptr>,
    rhs: CsVecViewI<B, I>,
) -> CsVecI<N, I>
where
    N: crate::MulAcc<A, B> + num_traits::Zero + PartialEq + Clone,
    I: SpIndex,
    Iptr: SpIndex,
{
    if rhs.dim == 0 {
        // create an empty sparse vector of correct dimension
        return CsVecI::empty(0);
    }
    assert_eq!(lhs.cols(), rhs.dim(), "Dimension mismatch");
    let mut res = CsVecI::empty(lhs.rows());
    for (row_ind, lvec) in lhs.outer_iterator().enumerate() {
        let val = lvec.dot_acc(&rhs);
        if val != N::zero() {
            res.append(row_ind, val);
        }
    }
    res
}

/// CSR-dense rowmaj multiplication
///
/// Performs better if rhs has a decent number of colums.
pub fn csr_mulacc_dense_rowmaj<'a, N, A, B, I, Iptr>(
    lhs: CsMatViewI<A, I, Iptr>,
    rhs: ArrayView<B, Ix2>,
    mut out: ArrayViewMut<'a, N, Ix2>,
) where
    N: 'a + crate::MulAcc<A, B>,
    I: 'a + SpIndex,
    Iptr: 'a + SpIndex,
{
    assert_eq!(lhs.cols(), rhs.shape()[0], "Dimension mismatch");
    assert_eq!(lhs.rows(), out.shape()[0], "Dimension mismatch");
    assert_eq!(rhs.shape()[1], out.shape()[1], "Dimension mismatch");
    assert!(lhs.is_csr(), "Storage mismatch");

    let axis0 = Axis(0);
    for (line, mut oline) in lhs.outer_iterator().zip(out.axis_iter_mut(axis0))
    {
        for (col_ind, lval) in line.iter() {
            let rline = rhs.row(col_ind);
            // TODO: call an axpy primitive to benefit from vectorisation?
            for (oval, rval) in oline.iter_mut().zip(rline.iter()) {
                oval.mul_acc(lval, rval);
            }
        }
    }
}

/// CSC-dense rowmaj multiplication
///
/// Performs better if rhs has a decent number of colums.
pub fn csc_mulacc_dense_rowmaj<'a, N, A, B, I, Iptr>(
    lhs: CsMatViewI<A, I, Iptr>,
    rhs: ArrayView<B, Ix2>,
    mut out: ArrayViewMut<'a, N, Ix2>,
) where
    N: 'a + crate::MulAcc<A, B>,
    I: 'a + SpIndex,
    Iptr: 'a + SpIndex,
{
    assert_eq!(lhs.cols(), rhs.shape()[0], "Dimension mismatch");
    assert_eq!(lhs.rows(), out.shape()[0], "Dimension mismatch");
    assert_eq!(rhs.shape()[1], out.shape()[1], "Dimension mismatch");
    assert!(lhs.is_csc(), "Storage mismatch");

    for (lcol, rline) in lhs.outer_iterator().zip(rhs.outer_iter()) {
        for (orow, lval) in lcol.iter() {
            let mut oline = out.row_mut(orow);
            for (oval, rval) in oline.iter_mut().zip(rline.iter()) {
                oval.mul_acc(lval, rval);
            }
        }
    }
}

/// CSC-dense colmaj multiplication
///
/// Performs better if rhs has few columns.
pub fn csc_mulacc_dense_colmaj<'a, N, A, B, I, Iptr>(
    lhs: CsMatViewI<A, I, Iptr>,
    rhs: ArrayView<B, Ix2>,
    mut out: ArrayViewMut<'a, N, Ix2>,
) where
    N: 'a + crate::MulAcc<A, B>,
    I: 'a + SpIndex,
    Iptr: 'a + SpIndex,
{
    assert_eq!(lhs.cols(), rhs.shape()[0], "Dimension mismatch");
    assert_eq!(lhs.rows(), out.shape()[0], "Dimension mismatch");
    assert_eq!(rhs.shape()[1], out.shape()[1], "Dimension mismatch");
    assert!(lhs.is_csc(), "Storage mismatch");

    let axis1 = Axis(1);
    for (mut ocol, rcol) in out.axis_iter_mut(axis1).zip(rhs.axis_iter(axis1)) {
        for (rrow, lcol) in lhs.outer_iterator().enumerate() {
            let rval = &rcol[[rrow]];
            for (orow, lval) in lcol.iter() {
                ocol[[orow]].mul_acc(lval, rval);
            }
        }
    }
}

/// CSR-dense colmaj multiplication
///
/// Performs better if rhs has few columns.
pub fn csr_mulacc_dense_colmaj<'a, N, A, B, I, Iptr>(
    lhs: CsMatViewI<A, I, Iptr>,
    rhs: ArrayView<B, Ix2>,
    mut out: ArrayViewMut<'a, N, Ix2>,
) where
    N: 'a + crate::MulAcc<A, B>,
    I: 'a + SpIndex,
    Iptr: 'a + SpIndex,
{
    assert_eq!(lhs.cols(), rhs.shape()[0], "Dimension mismatch");
    assert_eq!(lhs.rows(), out.shape()[0], "Dimension mismatch");
    assert_eq!(rhs.shape()[1], out.shape()[1], "Dimension mismatch");
    assert!(lhs.is_csr(), "Storage mismatch");

    let axis1 = Axis(1);
    for (mut ocol, rcol) in out.axis_iter_mut(axis1).zip(rhs.axis_iter(axis1)) {
        if let (Some(rslice), Some(oslice)) =
            (rcol.as_slice(), ocol.as_slice_mut())
        {
            mul_acc_mat_vec_csr_slices(&lhs, rslice, oslice);
        } else {
            for (orow, lrow) in lhs.outer_iterator().enumerate() {
                let oval = &mut ocol[[orow]];
                for (rrow, lval) in lrow.iter() {
                    let rval = &rcol[[rrow]];
                    oval.mul_acc(lval, rval);
                }
            }
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::sparse::{CsMat, CsMatView, CsVec};
    use crate::test_data::{
        mat1, mat1_csc, mat1_csc_matprod_mat4, mat1_matprod_mat2,
        mat1_self_matprod, mat2, mat4, mat5, mat_dense1, mat_dense1_colmaj,
        mat_dense2,
    };
    use ndarray::linalg::Dot;
    use ndarray::{arr1, arr2, s, Array, Array2, Dimension, ShapeBuilder};

    #[test]
    fn test_csvec_dot_by_binary_search() {
        let vec1 = CsVecI::new(8, vec![0, 2, 4, 6], vec![1.; 4]);
        let vec2 = CsVecI::new(8, vec![1, 3, 5, 7], vec![2.; 4]);
        let vec3 = CsVecI::new(8, vec![1, 2, 5, 6], vec![3.; 4]);

        assert_eq!(0., csvec_dot_by_binary_search(vec1.view(), vec2.view()));
        assert_eq!(4., csvec_dot_by_binary_search(vec1.view(), vec1.view()));
        assert_eq!(16., csvec_dot_by_binary_search(vec2.view(), vec2.view()));
        assert_eq!(6., csvec_dot_by_binary_search(vec1.view(), vec3.view()));
        assert_eq!(12., csvec_dot_by_binary_search(vec2.view(), vec3.view()));
    }

    #[test]
    fn mul_csc_vec() {
        let indptr: &[usize] = &[0, 2, 4, 5, 6, 7];
        let indices: &[usize] = &[2, 3, 3, 4, 2, 1, 3];
        let data: &[f64] = &[
            0.35310881, 0.42380633, 0.28035896, 0.58082095, 0.53350123,
            0.88132896, 0.72527863,
        ];

        let mat = CsMatView::new_csc((5, 5), indptr, indices, data);
        let vector = vec![0.1, 0.2, -0.1, 0.3, 0.9];
        let mut res_vec = vec![0., 0., 0., 0., 0.];
        mul_acc_mat_vec_csc(mat, &vector, &mut res_vec);

        let expected_output =
            vec![0., 0.26439869, -0.01803924, 0.75120319, 0.11616419];

        let epsilon = 1e-7; // TODO: get better values and increase precision

        assert!(res_vec
            .iter()
            .zip(expected_output.iter())
            .all(|(x, y)| (*x - *y).abs() < epsilon));
    }

    #[test]
    fn mul_csc_vec_ndarray() {
        let indptr: &[usize] = &[0, 2, 4, 5, 6, 7];
        let indices: &[usize] = &[2, 3, 3, 4, 2, 1, 3];
        let data: &[f64] = &[
            0.35310881, 0.42380633, 0.28035896, 0.58082095, 0.53350123,
            0.88132896, 0.72527863,
        ];

        let mat = CsMatView::new_csc((5, 5), indptr, indices, data);
        let vector = arr1(&[0.1f64, 0.2, -0.1, 0.3, 0.9]);
        let mut res_vec = Array::<f64, _>::zeros(5);
        mul_acc_mat_vec_csc(mat, vector, res_vec.view_mut());

        let expected_output =
            vec![0., 0.26439869, -0.01803924, 0.75120319, 0.11616419];

        let epsilon = 1e-7; // TODO: get better values and increase precision

        assert!(res_vec
            .iter()
            .zip(expected_output.iter())
            .all(|(x, y)| (*x - *y).abs() < epsilon));
    }

    #[test]
    fn mul_csr_vec() {
        let indptr: &[usize] = &[0, 3, 3, 5, 6, 7];
        let indices: &[usize] = &[1, 2, 3, 2, 3, 4, 4];
        let data: &[f64] = &[
            0.75672424, 0.1649078, 0.30140296, 0.10358244, 0.6283315,
            0.39244208, 0.57202407,
        ];

        let mat = CsMatView::new((5, 5), indptr, indices, data);
        let slice: &[f64] = &[0.1, 0.2, -0.1, 0.3, 0.9];
        let mut res_vec = vec![0., 0., 0., 0., 0.];
        mul_acc_mat_vec_csr(mat, slice, &mut res_vec);

        let expected_output =
            vec![0.22527496, 0., 0.17814121, 0.35319787, 0.51482166];

        let epsilon = 1e-7; // TODO: get better values and increase precision

        assert!(res_vec
            .iter()
            .zip(expected_output.iter())
            .all(|(x, y)| (*x - *y).abs() < epsilon));
    }

    #[test]
    fn mul_csr_vec_ndarray() {
        let indptr: &[usize] = &[0, 3, 3, 5, 6, 7];
        let indices: &[usize] = &[1, 2, 3, 2, 3, 4, 4];
        let data: &[f64] = &[
            0.75672424, 0.1649078, 0.30140296, 0.10358244, 0.6283315,
            0.39244208, 0.57202407,
        ];

        let mat = CsMatView::new((5, 5), indptr, indices, data);
        let vec = arr1(&[0.1f64, 0.2, -0.1, 0.3, 0.9]);
        let mut res_vec = Array::<f64, _>::zeros(5);
        mul_acc_mat_vec_csr(mat, vec.view(), res_vec.view_mut());

        let expected_output =
            [0.22527496, 0., 0.17814121, 0.35319787, 0.51482166];

        let epsilon = 1e-7; // TODO: get better values and increase precision

        assert!(res_vec
            .iter()
            .zip(expected_output.iter())
            .all(|(x, y)| (*x - *y).abs() < epsilon));
    }

    #[test]
    fn mul_csr_csr() {
        let a = mat1();
        let res = &a * &a;
        let expected_output = mat1_self_matprod();
        assert_eq!(expected_output, res);

        let b = mat2();
        let res = &a * &b;
        let expected_output = mat1_matprod_mat2();
        assert_eq!(expected_output, res);
    }

    #[test]
    fn mul_csc_csc() {
        let a = mat1_csc();
        let b = mat4();
        let res = &a * &b;
        let expected_output = mat1_csc_matprod_mat4();
        assert_eq!(expected_output, res);
    }

    #[test]
    fn mul_csc_csr() {
        let a = mat1();
        let a_ = mat1_csc();
        let expected_output = mat1_self_matprod();

        let res = &a * &a_;
        assert_eq!(expected_output, res);

        let res = (&a_ * &a).to_other_storage();
        assert_eq!(expected_output, res);
    }

    #[test]
    fn mul_csr_csvec() {
        let a = mat1();
        let v = CsVec::new(5, vec![0, 2, 4], vec![1.; 3]);
        let res = &a * &v;
        let expected_output = CsVec::new(5, vec![0, 1, 2], vec![3., 5., 5.]);
        assert_eq!(expected_output, res);
    }

    #[test]
    fn mul_csr_zero_csvec() {
        let zero = CsVec::new(0, vec![], vec![]);
        assert_eq!(&mat1() * &zero, zero);
    }

    #[test]
    fn mul_csvec_csr() {
        let a = mat1();
        let v = CsVec::new(5, vec![0, 2, 4], vec![1.; 3]);
        let res = &v * &a;
        let expected_output = CsVec::new(5, vec![2, 3], vec![8., 11.]);
        assert_eq!(expected_output, res);
    }

    #[test]
    fn mul_csc_csvec() {
        let a = mat1_csc();
        let v = CsVec::new(5, vec![0, 2, 4], vec![1.; 3]);
        let res = &a * &v;
        let expected_output = CsVec::new(5, vec![0, 1, 2], vec![3., 5., 5.]);
        assert_eq!(expected_output, res);
    }

    #[test]
    fn mul_csvec_csc() {
        let a = mat1_csc();
        let v = CsVec::new(5, vec![0, 2, 4], vec![1.; 3]);
        let res = &v * &a;
        let expected_output = CsVec::new(5, vec![2, 3], vec![8., 11.]);
        assert_eq!(expected_output, res);
    }

    #[test]
    fn mul_csr_dense_rowmaj() {
        let a: Array2<f64> = Array::eye(3);
        let e: CsMat<f64> = CsMat::eye(3);
        let mut res = Array::<f64, _>::zeros((3, 3));
        super::csr_mulacc_dense_rowmaj(e.view(), a.view(), res.view_mut());
        assert_eq!(res, a);

        let a = mat1();
        let b = mat_dense1();
        let mut res = Array::<f64, _>::zeros((5, 5));
        super::csr_mulacc_dense_rowmaj(a.view(), b.view(), res.view_mut());
        let expected_output = arr2(&[
            [24., 31., 24., 17., 10.],
            [11., 18., 11., 9., 2.],
            [20., 25., 20., 15., 10.],
            [40., 48., 40., 32., 24.],
            [21., 28., 21., 14., 7.],
        ]);
        assert_eq!(res, expected_output);

        let c = &a * &b;
        assert_eq!(c, expected_output);

        let a = mat5();
        let b = mat_dense2();
        let mut res = Array::<f64, _>::zeros((5, 7));
        super::csr_mulacc_dense_rowmaj(a.view(), b.view(), res.view_mut());
        let expected_output = arr2(&[
            [130.04, 150.1, 87.19, 90.89, 99.48, 80.43, 99.3],
            [217.72, 161.61, 79.47, 121.5, 124.23, 146.91, 157.79],
            [55.6, 59.95, 86.7, 0.9, 37.4, 71.66, 51.94],
            [118.18, 123.16, 128.04, 92.02, 106.84, 175.1, 87.36],
            [43.4, 54.1, 12.65, 44.35, 39.9, 23.4, 76.6],
        ]);
        let eps = 1e-8;
        assert!(res
            .iter()
            .zip(expected_output.iter())
            .all(|(&x, &y)| (x - y).abs() <= eps));
    }

    #[test]
    fn mul_csc_dense_rowmaj() {
        let a = mat1_csc();
        let b = mat_dense1();
        let mut res = Array::<f64, _>::zeros((5, 5));
        super::csc_mulacc_dense_rowmaj(a.view(), b.view(), res.view_mut());
        let expected_output = arr2(&[
            [24., 31., 24., 17., 10.],
            [11., 18., 11., 9., 2.],
            [20., 25., 20., 15., 10.],
            [40., 48., 40., 32., 24.],
            [21., 28., 21., 14., 7.],
        ]);
        assert_eq!(res, expected_output);

        let c = &a * &b;
        assert_eq!(c, expected_output);
    }

    #[test]
    fn mul_csc_dense_colmaj() {
        let a = mat1_csc();
        let b = mat_dense1_colmaj();
        let mut res = Array::<f64, _>::zeros((5, 5).f());
        super::csc_mulacc_dense_colmaj(a.view(), b.view(), res.view_mut());
        let v = vec![
            24., 11., 20., 40., 21., 31., 18., 25., 48., 28., 24., 11., 20.,
            40., 21., 17., 9., 15., 32., 14., 10., 2., 10., 24., 7.,
        ];
        let expected_output = Array::from_shape_vec((5, 5).f(), v).unwrap();
        assert_eq!(res, expected_output);

        let c = &a * &b;
        assert_eq!(c, expected_output);
    }

    #[test]
    fn mul_csr_dense_colmaj() {
        let a = mat1();
        let b = mat_dense1_colmaj();
        let mut res = Array::<f64, _>::zeros((5, 5).f());
        super::csr_mulacc_dense_colmaj(a.view(), b.view(), res.view_mut());
        let v = vec![
            24., 11., 20., 40., 21., 31., 18., 25., 48., 28., 24., 11., 20.,
            40., 21., 17., 9., 15., 32., 14., 10., 2., 10., 24., 7.,
        ];
        let expected_output = Array::from_shape_vec((5, 5).f(), v).unwrap();
        assert_eq!(res, expected_output);

        let c = &a * &b;
        assert_eq!(c, expected_output);
    }

    // stolen from ndarray - not currently exported.
    fn assert_close<D>(a: ArrayView<f64, D>, b: ArrayView<f64, D>)
    where
        D: Dimension,
    {
        let diff = (&a - &b).mapv_into(f64::abs);

        let rtol = 1e-7;
        let atol = 1e-12;
        let crtol = b.mapv(|x| x.abs() * rtol);
        let tol = crtol + atol;
        let tol_m_diff = &diff - &tol;
        let maxdiff = tol_m_diff.fold(0. / 0., |x, y| f64::max(x, *y));
        println!("diff offset from tolerance level= {:.2e}", maxdiff);
        if maxdiff > 0. {
            println!("{:.4?}", a);
            println!("{:.4?}", b);
            panic!("results differ");
        }
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "https://github.com/rust-ndarray/ndarray/issues/1178"
    )]
    fn test_sparse_dot_dense() {
        let sparse = [
            mat1(),
            mat1_csc(),
            mat2(),
            mat2().transpose_into(),
            mat4(),
            mat5(),
        ];
        let dense = [
            mat_dense1(),
            mat_dense1_colmaj(),
            mat_dense1().reversed_axes(),
            mat_dense2(),
            mat_dense2().reversed_axes(),
        ];

        // test sparse.dot(dense)
        for s in sparse.iter() {
            for d in dense.iter() {
                if d.shape()[0] < s.cols() {
                    continue;
                }

                let d = d.slice(s![0..s.cols(), ..]);

                let truth = s.to_dense().dot(&d);
                let test = s.dot(&d);
                assert_close(test.view(), truth.view());
            }
        }
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "https://github.com/rust-ndarray/ndarray/issues/1178"
    )]
    fn test_dense_dot_sparse() {
        let sparse = [
            mat1(),
            mat1_csc(),
            mat2(),
            mat2().transpose_into(),
            mat4(),
            mat5(),
        ];
        let dense = [
            mat_dense1(),
            mat_dense1_colmaj(),
            mat_dense1().reversed_axes(),
            mat_dense2(),
            mat_dense2().reversed_axes(),
        ];

        // test sparse.ldot(dense)
        for s in sparse.iter() {
            for d in dense.iter() {
                if d.shape()[1] < s.rows() {
                    continue;
                }

                let d = d.slice(s![.., 0..s.rows()]);

                let truth = d.dot(&s.to_dense());
                let test = d.dot(s);
                assert_close(test.view(), truth.view());
            }
        }
    }

    #[test]
    fn mul_csr_vec_row_lengths_and_accumulate() {
        let ncols = 40;
        let row_lens =
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 33];
        let mut indptr = Vec::with_capacity(row_lens.len() + 1);
        let mut indices = Vec::new();
        let mut data = Vec::new();
        indptr.push(0_usize);
        for (r, &len) in row_lens.iter().enumerate() {
            let mut row_cols = Vec::with_capacity(len);
            let mut col = (r * 7) % ncols;
            while row_cols.len() < len {
                if !row_cols.contains(&col) {
                    row_cols.push(col);
                }
                col = (col + 3) % ncols;
            }
            row_cols.sort_unstable();
            indices.extend_from_slice(&row_cols);
            for k in 0..len {
                // Dyadic values so 4-way and sequential match exactly
                let v = ((k as i32) - (r as i32) + 3) as f64 * 0.25;
                data.push(v);
            }
            indptr.push(indices.len());
        }

        let mat =
            CsMatView::new((row_lens.len(), ncols), &indptr, &indices, &data);
        let x: Vec<f64> = (0..ncols).map(|i| (i as f64 - 11.0) * 0.5).collect();
        let y0: Vec<f64> = (0..row_lens.len())
            .map(|i| (i as f64 + 1.0) * 0.125)
            .collect();

        // Exact reference computed sequentially
        let mut expected = y0.clone();
        for (r, row) in mat.outer_iterator().enumerate() {
            for (c, &v) in row.iter() {
                expected[r] += v * x[c];
            }
        }

        // Contiguous slice path (usize)
        let mut y_slice = y0.clone();
        mul_acc_mat_vec_csr(mat, x.as_slice(), &mut y_slice);
        assert_eq!(y_slice, expected);

        // u32 index & indptr path
        let indptr_u32: Vec<u32> = indptr.iter().map(|&v| v as u32).collect();
        let indices_u32: Vec<u32> = indices.iter().map(|&v| v as u32).collect();
        let mat_u32 = CsMatViewI::new(
            (row_lens.len(), ncols),
            &indptr_u32,
            &indices_u32,
            &data,
        );
        let mut y_u32 = y0.clone();
        mul_acc_mat_vec_csr(mat_u32, &x, &mut y_u32);
        assert_eq!(y_u32, expected);

        // f32 path
        let data_f32: Vec<f32> = data.iter().map(|&v| v as f32).collect();
        let x_f32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let mut y_f32: Vec<f32> = y0.iter().map(|&v| v as f32).collect();
        let mat_f32 = CsMatView::new(
            (row_lens.len(), ncols),
            &indptr,
            &indices,
            &data_f32,
        );
        mul_acc_mat_vec_csr(mat_f32, x_f32.as_slice(), &mut y_f32);
        for (got, &exp) in y_f32.iter().zip(expected.iter()) {
            assert_eq!(*got, exp as f32);
        }

        // `&CsMat * &Array1` (exercises csr_mulacc_dense_colmaj)
        let mat_owned = mat.to_owned();
        let x_arr = Array::from_vec(x.clone());
        let y_mul = &mat_owned * &x_arr;
        for (r, (&got, &exp)) in y_mul.iter().zip(expected.iter()).enumerate() {
            assert_eq!(got, exp - y0[r]);
        }

        // Non-contiguous strided ndarray views (exercises fallback path)
        let mut x_strided_buf = Vec::with_capacity(ncols * 2);
        for &v in &x {
            x_strided_buf.push(v);
            x_strided_buf.push(999.0);
        }
        let x_strided_arr = Array::from_vec(x_strided_buf);
        let x_strided = x_strided_arr.slice(s![..;2]);
        let mut y_strided_buf = Vec::with_capacity(row_lens.len() * 2);
        for &v in &y0 {
            y_strided_buf.push(v);
            y_strided_buf.push(-777.0);
        }
        let mut y_strided_arr = Array::from_vec(y_strided_buf);
        mul_acc_mat_vec_csr(mat, x_strided, y_strided_arr.slice_mut(s![..;2]));
        for (r, &exp) in expected.iter().enumerate() {
            assert_eq!(y_strided_arr[r * 2], exp);
            assert_eq!(y_strided_arr[r * 2 + 1], -777.0);
        }
    }

    #[test]
    fn mul_csr_vec_sliced_outer_and_empty() {
        let indptr: &[usize] = &[0, 2, 2, 11, 20, 21];
        let indices: &[usize] = &[
            0, 3, // row 0 (len 2)
            // row 1 (len 0)
            0, 1, 2, 3, 4, 5, 6, 7, 8, // row 2 (len 9: 4-way + tail)
            1, 2, 3, 4, 5, 6, 7, 8, 9, // row 3 (len 9: 4-way + tail)
            4, // row 4 (len 1)
        ];
        let data: &[f64] = &[
            1.0, 2.0, // row 0
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, // row 2
            -1.0, 2.0, -3.0, 4.0, -5.0, 6.0, -7.0, 8.0, -9.0, // row 3
            5.0,  // row 4
        ];
        let mat = CsMatView::new((5, 10), indptr, indices, data);
        let sliced = mat.slice_outer(1..4); // indptr offset != 0!
        let x: Vec<f64> = (1..=10).map(|v| v as f64).collect();
        let mut y = vec![0.5, -1.5, 2.5];
        mul_acc_mat_vec_csr(sliced, x.as_slice(), &mut y);

        let mut expected = vec![0.5, -1.5, 2.5];
        for (r, row) in sliced.outer_iterator().enumerate() {
            for (c, &v) in row.iter() {
                expected[r] += v * x[c];
            }
        }
        assert_eq!(y, expected);

        // Empty 0-row matrix
        let empty = CsMatView::<f64>::new((0, 5), &[0], &[], &[]);
        let mut y_empty: Vec<f64> = vec![];
        mul_acc_mat_vec_csr(empty, &[1.0; 5][..], &mut y_empty);
        assert!(y_empty.is_empty());
    }

    #[test]
    fn mul_csr_vec_custom_mul_acc_preserves_order() {
        #[derive(Clone, Debug, Default, PartialEq, Eq)]
        struct OrderedAcc(Vec<(i32, i32)>);

        impl std::ops::Add for OrderedAcc {
            type Output = Self;
            fn add(mut self, mut rhs: Self) -> Self {
                self.0.append(&mut rhs.0);
                self
            }
        }

        impl num_traits::Zero for OrderedAcc {
            fn zero() -> Self {
                Self(Vec::new())
            }
            fn is_zero(&self) -> bool {
                self.0.is_empty()
            }
        }

        impl crate::MulAcc<i32, i32> for OrderedAcc {
            fn mul_acc(&mut self, a: &i32, b: &i32) {
                self.0.push((*a, *b));
            }
        }

        let indptr: &[usize] = &[0, 9];
        let indices: &[usize] = &[0, 1, 2, 3, 4, 5, 6, 7, 8];
        let data: &[i32] = &[10, 20, 30, 40, 50, 60, 70, 80, 90];
        let mat = CsMatView::new((1, 9), indptr, indices, data);
        let x: &[i32] = &[1, 2, 3, 4, 5, 6, 7, 8, 9];
        let mut y = vec![OrderedAcc::default()];
        mul_acc_mat_vec_csr(mat, x, &mut y);
        let expected: Vec<(i32, i32)> =
            data.iter().copied().zip(x.iter().copied()).collect();
        assert_eq!(y[0].0, expected);
    }

    #[test]
    fn mul_csr_dense_colmaj_wide_rows_and_strided() {
        let ncols = 16;
        let nrows = 4;
        let indptr: &[usize] = &[0, 12, 12, 25, 28];
        let indices: &[usize] = &[
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, // row 0: 12
            // row 1: 0
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, // row 2: 13
            2, 7, 14, // row 3: 3
        ];
        let data: Vec<f64> =
            (0..28).map(|i| ((i as i32) - 10) as f64 * 0.5).collect();
        let mat = CsMatView::new((nrows, ncols), indptr, indices, &data);

        // Column-major (contiguous columns -> fast path)
        let rhs_f = Array2::from_shape_fn((ncols, 3).f(), |(i, j)| {
            ((i + j * 3) as f64) * 0.25
        });
        let mut out_f = Array2::<f64>::zeros((nrows, 3).f());
        super::csr_mulacc_dense_colmaj(mat, rhs_f.view(), out_f.view_mut());

        // Row-major (non-contiguous columns -> fallback path)
        let rhs_c = rhs_f.to_owned();
        let mut out_c = Array2::<f64>::zeros((nrows, 3));
        super::csr_mulacc_dense_colmaj(mat, rhs_c.view(), out_c.view_mut());

        assert_eq!(out_f, out_c);
    }
}
