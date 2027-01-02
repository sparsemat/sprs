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

    for (row_ind, vec) in mat.outer_iterator().enumerate() {
        let tv = res_vec.index_mut(row_ind);
        for (col_ind, mtx_elem) in vec.iter() {
            // TODO: unsafe access to value? needs bench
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

#[inline(always)]
fn axpy_slice<N, A, B>(out: &mut [N], lval: &A, rhs: &[B])
where
    N: crate::MulAcc<A, B>,
{
    for (oval, rval) in out.iter_mut().zip(rhs.iter()) {
        oval.mul_acc(lval, rval);
    }
}

#[inline(always)]
fn axpy_slice_4<N, A, B>(out: &mut [N], vals: [&A; 4], rows: [&[B]; 4])
where
    N: crate::MulAcc<A, B>,
{
    let [v0, v1, v2, v3] = vals;
    let [r0, r1, r2, r3] = rows;
    for ((((oval, x0), x1), x2), x3) in out
        .iter_mut()
        .zip(r0.iter())
        .zip(r1.iter())
        .zip(r2.iter())
        .zip(r3.iter())
    {
        oval.mul_acc(v0, x0);
        oval.mul_acc(v1, x1);
        oval.mul_acc(v2, x2);
        oval.mul_acc(v3, x3);
    }
}

#[inline(always)]
fn csr_mulacc_dense_rowmaj_slices<N, A, B, I, Iptr>(
    lhs: CsMatViewI<A, I, Iptr>,
    rhs_slice: &[B],
    out_slice: &mut [N],
    ncols: usize,
) where
    N: crate::MulAcc<A, B>,
    I: SpIndex,
    Iptr: SpIndex,
{
    for (line, oline) in
        lhs.outer_iterator().zip(out_slice.chunks_exact_mut(ncols))
    {
        let (ind_chunks, ind_rem) = line.indices().as_chunks::<4>();
        let (val_chunks, val_rem) = line.data().as_chunks::<4>();
        for ([i0, i1, i2, i3], [v0, v1, v2, v3]) in
            ind_chunks.iter().zip(val_chunks.iter())
        {
            let s0 = i0.index_unchecked() * ncols;
            let s1 = i1.index_unchecked() * ncols;
            let s2 = i2.index_unchecked() * ncols;
            let s3 = i3.index_unchecked() * ncols;
            axpy_slice_4(
                oline,
                [v0, v1, v2, v3],
                [
                    &rhs_slice[s0..s0 + ncols],
                    &rhs_slice[s1..s1 + ncols],
                    &rhs_slice[s2..s2 + ncols],
                    &rhs_slice[s3..s3 + ncols],
                ],
            );
        }
        for (col_ind, lval) in ind_rem.iter().zip(val_rem.iter()) {
            let start = col_ind.index_unchecked() * ncols;
            axpy_slice(oline, lval, &rhs_slice[start..start + ncols]);
        }
    }
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "avx2")
))]
#[target_feature(enable = "avx2")]
unsafe fn csr_mulacc_dense_rowmaj_slices_avx2<N, A, B, I, Iptr>(
    lhs: CsMatViewI<A, I, Iptr>,
    rhs_slice: &[B],
    out_slice: &mut [N],
    ncols: usize,
) where
    N: crate::MulAcc<A, B>,
    I: SpIndex,
    Iptr: SpIndex,
{
    csr_mulacc_dense_rowmaj_slices(lhs, rhs_slice, out_slice, ncols);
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

    let ncols = rhs.shape()[1];
    if ncols == 0 {
        return;
    }
    if let (Some(rhs_slice), Some(out_slice)) =
        (rhs.as_slice(), out.as_slice_mut())
    {
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            not(target_feature = "avx2")
        ))]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` support was just verified at runtime.
            unsafe {
                csr_mulacc_dense_rowmaj_slices_avx2(
                    lhs, rhs_slice, out_slice, ncols,
                );
            }
            return;
        }
        csr_mulacc_dense_rowmaj_slices(lhs, rhs_slice, out_slice, ncols);
        return;
    }

    let axis0 = Axis(0);
    for (line, mut oline) in lhs.outer_iterator().zip(out.axis_iter_mut(axis0))
    {
        for (col_ind, lval) in line.iter() {
            let rline = rhs.row(col_ind);
            for (oval, rval) in oline.iter_mut().zip(rline.iter()) {
                oval.mul_acc(lval, rval);
            }
        }
    }
}

#[inline(always)]
fn csc_mulacc_dense_rowmaj_slices<N, A, B, I, Iptr>(
    lhs: CsMatViewI<A, I, Iptr>,
    rhs_slice: &[B],
    out_slice: &mut [N],
    ncols: usize,
) where
    N: crate::MulAcc<A, B>,
    I: SpIndex,
    Iptr: SpIndex,
{
    for (lcol, rline) in lhs.outer_iterator().zip(rhs_slice.chunks_exact(ncols))
    {
        for (orow, lval) in lcol.iter() {
            let start = orow * ncols;
            let oline = &mut out_slice[start..start + ncols];
            axpy_slice(oline, lval, rline);
        }
    }
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "avx2")
))]
#[target_feature(enable = "avx2")]
unsafe fn csc_mulacc_dense_rowmaj_slices_avx2<N, A, B, I, Iptr>(
    lhs: CsMatViewI<A, I, Iptr>,
    rhs_slice: &[B],
    out_slice: &mut [N],
    ncols: usize,
) where
    N: crate::MulAcc<A, B>,
    I: SpIndex,
    Iptr: SpIndex,
{
    csc_mulacc_dense_rowmaj_slices(lhs, rhs_slice, out_slice, ncols);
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

    let ncols = rhs.shape()[1];
    if ncols == 0 {
        return;
    }
    if let (Some(rhs_slice), Some(out_slice)) =
        (rhs.as_slice(), out.as_slice_mut())
    {
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            not(target_feature = "avx2")
        ))]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` support was just verified at runtime.
            unsafe {
                csc_mulacc_dense_rowmaj_slices_avx2(
                    lhs, rhs_slice, out_slice, ncols,
                );
            }
            return;
        }
        csc_mulacc_dense_rowmaj_slices(lhs, rhs_slice, out_slice, ncols);
        return;
    }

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
        for (orow, lrow) in lhs.outer_iterator().enumerate() {
            let oval = &mut ocol[[orow]];
            for (rrow, lval) in lrow.iter() {
                let rval = &rcol[[rrow]];
                oval.mul_acc(lval, rval);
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

    fn naive_csr_rowmaj(
        lhs: CsMatView<f64>,
        rhs: ArrayView<f64, Ix2>,
        mut out: ArrayViewMut<f64, Ix2>,
    ) {
        for (line, mut oline) in
            lhs.outer_iterator().zip(out.axis_iter_mut(Axis(0)))
        {
            for (col_ind, lval) in line.iter() {
                let rline = rhs.row(col_ind);
                for (oval, rval) in oline.iter_mut().zip(rline.iter()) {
                    *oval += lval * rval;
                }
            }
        }
    }

    fn naive_csc_rowmaj(
        lhs: CsMatView<f64>,
        rhs: ArrayView<f64, Ix2>,
        mut out: ArrayViewMut<f64, Ix2>,
    ) {
        for (lcol, rline) in lhs.outer_iterator().zip(rhs.outer_iter()) {
            for (orow, lval) in lcol.iter() {
                let mut oline = out.row_mut(orow);
                for (oval, rval) in oline.iter_mut().zip(rline.iter()) {
                    *oval += lval * rval;
                }
            }
        }
    }

    #[test]
    fn rowmaj_slice_fast_path_bit_exact_across_shapes() {
        let nrows = 18;
        let ninner = 18;
        let mut indptr = Vec::with_capacity(nrows + 1);
        let mut indices = Vec::new();
        let mut data = Vec::new();
        indptr.push(0usize);
        for row in 0..nrows {
            // Row `row` has exactly `row` nonzeros (0..=17), exercising every
            // residue mod 4 in `axpy_slice_4` plus the scalar tail.
            for k in 0..row {
                indices.push(k);
                let val = ((row * 17 + k * 7 + 3) as f64) / 32.0 - 1.5;
                data.push(val);
            }
            indptr.push(indices.len());
        }
        let csr = CsMat::new((nrows, ninner), indptr, indices, data);
        let csc = csr.to_csc();

        for &ncols in &[0usize, 1, 3, 4, 7, 8, 9, 15, 16, 31, 32, 33] {
            let rhs_vals: Vec<f64> = (0..ninner * ncols)
                .map(|i| ((i * 13 + 5) % 97) as f64 / 16.0 - 3.0)
                .collect();
            let rhs =
                Array2::from_shape_vec((ninner, ncols), rhs_vals).unwrap();
            let init_vals: Vec<f64> = (0..nrows * ncols)
                .map(|i| ((i * 11 + 1) % 41) as f64 / 8.0 - 2.0)
                .collect();
            let init =
                Array2::from_shape_vec((nrows, ncols), init_vals).unwrap();

            let mut out_csr = init.clone();
            let mut ref_csr = init.clone();
            super::csr_mulacc_dense_rowmaj(
                csr.view(),
                rhs.view(),
                out_csr.view_mut(),
            );
            naive_csr_rowmaj(csr.view(), rhs.view(), ref_csr.view_mut());
            assert!(
                out_csr
                    .iter()
                    .zip(ref_csr.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "CSR mismatch at ncols={ncols}"
            );

            let mut out_csc = init.clone();
            let mut ref_csc = init.clone();
            super::csc_mulacc_dense_rowmaj(
                csc.view(),
                rhs.view(),
                out_csc.view_mut(),
            );
            naive_csc_rowmaj(csc.view(), rhs.view(), ref_csc.view_mut());
            assert!(
                out_csc
                    .iter()
                    .zip(ref_csc.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "CSC mismatch at ncols={ncols}"
            );
        }

        // Sliced outer view (non-zero indptr[0]) for both CSR and CSC.
        let rhs12 = Array2::from_shape_fn((ninner, 12), |(r, c)| {
            (r as f64) * 0.25 - (c as f64) * 0.125
        });
        let csr_slice = csr.slice_outer(3..14);
        let mut out_s = Array2::<f64>::zeros((csr_slice.rows(), 12));
        let mut ref_s = Array2::<f64>::zeros((csr_slice.rows(), 12));
        super::csr_mulacc_dense_rowmaj(
            csr_slice,
            rhs12.view(),
            out_s.view_mut(),
        );
        naive_csr_rowmaj(csr_slice, rhs12.view(), ref_s.view_mut());
        assert!(out_s
            .iter()
            .zip(ref_s.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits()));

        let csc_slice = csc.slice_outer(2..15);
        let rhs_sub = rhs12.slice(s![2..15, ..]);
        let mut out_cs = Array2::<f64>::zeros((nrows, 12));
        let mut ref_cs = Array2::<f64>::zeros((nrows, 12));
        super::csc_mulacc_dense_rowmaj(csc_slice, rhs_sub, out_cs.view_mut());
        naive_csc_rowmaj(csc_slice, rhs_sub, ref_cs.view_mut());
        assert!(out_cs
            .iter()
            .zip(ref_cs.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn rowmaj_non_contiguous_strided_and_reversed_views() {
        let csr = mat1();
        let csc = csr.to_csc();
        let big = Array2::from_shape_fn((10, 20), |(r, c)| {
            ((r * 7 + c * 3 + 1) as f64) / 4.0
        });
        let rhs_strided = big.slice(s![..;2, ..;2]);
        let rhs_reversed = big.slice(s![..;-2, ..;-2]);
        let rhs_fortran = {
            let mut a = Array2::zeros((5, 10).f());
            a.assign(&rhs_strided);
            a
        };

        for rhs in [rhs_strided, rhs_reversed, rhs_fortran.view()] {
            let mut out_csr = Array2::<f64>::zeros((5, 10));
            let mut ref_csr = Array2::<f64>::zeros((5, 10));
            super::csr_mulacc_dense_rowmaj(csr.view(), rhs, out_csr.view_mut());
            naive_csr_rowmaj(csr.view(), rhs, ref_csr.view_mut());
            assert!(out_csr
                .iter()
                .zip(ref_csr.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits()));

            let mut out_csc = Array2::<f64>::zeros((5, 10));
            let mut ref_csc = Array2::<f64>::zeros((5, 10));
            super::csc_mulacc_dense_rowmaj(csc.view(), rhs, out_csc.view_mut());
            naive_csc_rowmaj(csc.view(), rhs, ref_csc.view_mut());
            assert!(out_csc
                .iter()
                .zip(ref_csc.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }

        // Non-contiguous output (Fortran layout) falls back cleanly.
        let rhs_c = Array2::from_shape_fn((5, 10), |(r, c)| (r + c) as f64);
        let mut out_f_csr = Array2::<f64>::zeros((5, 10).f());
        let mut ref_f_csr = Array2::<f64>::zeros((5, 10));
        super::csr_mulacc_dense_rowmaj(
            csr.view(),
            rhs_c.view(),
            out_f_csr.view_mut(),
        );
        naive_csr_rowmaj(csr.view(), rhs_c.view(), ref_f_csr.view_mut());
        assert_eq!(out_f_csr, ref_f_csr);

        let mut out_f_csc = Array2::<f64>::zeros((5, 10).f());
        let mut ref_f_csc = Array2::<f64>::zeros((5, 10));
        super::csc_mulacc_dense_rowmaj(
            csc.view(),
            rhs_c.view(),
            out_f_csc.view_mut(),
        );
        naive_csc_rowmaj(csc.view(), rhs_c.view(), ref_f_csc.view_mut());
        assert_eq!(out_f_csc, ref_f_csc);
    }

    #[test]
    fn rowmaj_u32_f32_and_custom_mul_acc_order() {
        // u32 indices + f32 scalars
        let csr_u32 = CsMatI::new(
            (2, 6),
            vec![0_u32, 5, 6],
            vec![0_u32, 1, 2, 3, 5, 4],
            vec![1.5_f32, -2.0, 0.5, 3.0, -1.0, 2.5],
        );
        let csc_u32 = csr_u32.to_csc();
        let rhs_f32 = Array2::from_shape_fn((6, 10), |(r, c)| {
            (r as f32) * 0.5 + (c as f32) * 0.25
        });
        let out_csr_f32 = &csr_u32 * &rhs_f32;
        let out_csc_f32 = &csc_u32 * &rhs_f32;
        assert_eq!(out_csr_f32, out_csc_f32);

        // Order-sensitive non-Copy custom MulAcc verifies exact sequential order.
        #[derive(Clone, Debug, PartialEq, Eq)]
        struct TraceAcc(Vec<(i32, i32)>);

        impl crate::MulAcc<i32, i32> for TraceAcc {
            fn mul_acc(&mut self, a: &i32, b: &i32) {
                self.0.push((*a, *b));
            }
        }

        let csr_i = CsMat::new(
            (2, 6),
            vec![0, 5, 6],
            vec![0, 1, 2, 3, 5, 4],
            vec![10, 20, 30, 40, 50, 60],
        );
        let rhs_i = Array2::from_shape_fn((6, 9), |(r, c)| (r * 10 + c) as i32);
        let mut out_trace = Array2::from_elem((2, 9), TraceAcc(Vec::new()));
        super::csr_mulacc_dense_rowmaj(
            csr_i.view(),
            rhs_i.view(),
            out_trace.view_mut(),
        );
        assert_eq!(
            out_trace[[0, 3]].0,
            vec![(10, 3), (20, 13), (30, 23), (40, 33), (50, 53)]
        );
        assert_eq!(out_trace[[1, 7]].0, vec![(60, 47)]);

        let csc_i = csr_i.to_csc();
        let mut out_trace_csc = Array2::from_elem((2, 9), TraceAcc(Vec::new()));
        super::csc_mulacc_dense_rowmaj(
            csc_i.view(),
            rhs_i.view(),
            out_trace_csc.view_mut(),
        );
        assert_eq!(out_trace, out_trace_csc);

        // Empty matrices (0 rows / 0 cols)
        let empty_csr = CsMat::<f64>::zero((0, 4));
        let rhs_4x8 = Array2::<f64>::zeros((4, 8));
        let mut out_0x8 = Array2::<f64>::zeros((0, 8));
        super::csr_mulacc_dense_rowmaj(
            empty_csr.view(),
            rhs_4x8.view(),
            out_0x8.view_mut(),
        );
        let empty_csc = CsMat::<f64>::zero((4, 0)).into_csc();
        let rhs_0x8 = Array2::<f64>::zeros((0, 8));
        let mut out_4x8 = Array2::<f64>::zeros((4, 8));
        super::csc_mulacc_dense_rowmaj(
            empty_csc.view(),
            rhs_0x8.view(),
            out_4x8.view_mut(),
        );
    }
}
