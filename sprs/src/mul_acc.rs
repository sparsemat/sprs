//! Multiply-accumulate (MAC) trait and implementations
//! It's useful to define our own MAC trait as it's the main primitive we use
//! in matrix products, and defining it ourselves means we can define an
//! implementation that does not require cloning, which should prove useful
//! when defining sparse matrices per blocks (eg BSR, BSC)

use std::ops::{AddAssign, Mul};

/// Trait for types that have a multiply-accumulate operation, as required
/// in dot products and matrix products.
///
/// This trait is automatically implemented for numeric types that are `Copy`,
/// however the implementation is open for more complex types, to allow them
/// to provide the most performant implementation. For instance, we could have
/// a default implementation for numeric types that are `Clone`, but it would
/// make possibly unnecessary copies.
pub trait MulAcc<A = Self, B = A> {
    /// Multiply and accumulate in this variable, formally `*self += a * b`.
    fn mul_acc(&mut self, a: &A, b: &B);

    /// Accumulate a contiguous CSR row slice
    /// `sum_p data[p] * in_slice[indices[p]]` into `self`.
    ///
    /// Default preserves exact sequential `self.mul_acc` order for custom
    /// `MulAcc` implementations.
    ///
    /// # Safety
    /// Every index in `indices` must satisfy
    /// `idx.index_unchecked() < in_slice.len()`, and
    /// `indices.len() == data.len()`.
    #[doc(hidden)]
    #[inline(always)]
    unsafe fn mul_acc_csr_row_unchecked<I: crate::SpIndex>(
        &mut self,
        indices: &[I],
        data: &[A],
        in_slice: &[B],
    ) {
        let len = indices.len();
        debug_assert_eq!(len, data.len());
        let idx_ptr = indices.as_ptr();
        let data_ptr = data.as_ptr();
        let in_ptr = in_slice.as_ptr();
        let mut p = 0;
        let end4 = len & !3;
        while p < end4 {
            let c0 = (*idx_ptr.add(p)).index_unchecked();
            let c1 = (*idx_ptr.add(p + 1)).index_unchecked();
            let c2 = (*idx_ptr.add(p + 2)).index_unchecked();
            let c3 = (*idx_ptr.add(p + 3)).index_unchecked();
            debug_assert!(
                c0 < in_slice.len()
                    && c1 < in_slice.len()
                    && c2 < in_slice.len()
                    && c3 < in_slice.len()
            );
            self.mul_acc(&*data_ptr.add(p), &*in_ptr.add(c0));
            self.mul_acc(&*data_ptr.add(p + 1), &*in_ptr.add(c1));
            self.mul_acc(&*data_ptr.add(p + 2), &*in_ptr.add(c2));
            self.mul_acc(&*data_ptr.add(p + 3), &*in_ptr.add(c3));
            p += 4;
        }
        while p < len {
            let c = (*idx_ptr.add(p)).index_unchecked();
            debug_assert!(c < in_slice.len());
            self.mul_acc(&*data_ptr.add(p), &*in_ptr.add(c));
            p += 1;
        }
    }
}

/// Default for types which supports `mul_add`
impl<N, A, B> MulAcc<A, B> for N
where
    for<'x> &'x A: Mul<&'x B, Output = N>,
    N: AddAssign<N>,
{
    fn mul_acc(&mut self, a: &A, b: &B) {
        self.add_assign(a * b);
    }

    #[inline(always)]
    unsafe fn mul_acc_csr_row_unchecked<I: crate::SpIndex>(
        &mut self,
        indices: &[I],
        data: &[A],
        in_slice: &[B],
    ) {
        let len = indices.len();
        debug_assert_eq!(len, data.len());
        let idx_ptr = indices.as_ptr();
        let data_ptr = data.as_ptr();
        let in_ptr = in_slice.as_ptr();
        let mut p = 0;
        if len >= 8 {
            let c0 = (*idx_ptr).index_unchecked();
            let c1 = (*idx_ptr.add(1)).index_unchecked();
            let c2 = (*idx_ptr.add(2)).index_unchecked();
            let c3 = (*idx_ptr.add(3)).index_unchecked();
            debug_assert!(
                c0 < in_slice.len()
                    && c1 < in_slice.len()
                    && c2 < in_slice.len()
                    && c3 < in_slice.len()
            );
            let mut s0 = &*data_ptr * &*in_ptr.add(c0);
            let mut s1 = &*data_ptr.add(1) * &*in_ptr.add(c1);
            let mut s2 = &*data_ptr.add(2) * &*in_ptr.add(c2);
            let mut s3 = &*data_ptr.add(3) * &*in_ptr.add(c3);
            p = 4;
            let end4 = len & !3;
            while p < end4 {
                let c0 = (*idx_ptr.add(p)).index_unchecked();
                let c1 = (*idx_ptr.add(p + 1)).index_unchecked();
                let c2 = (*idx_ptr.add(p + 2)).index_unchecked();
                let c3 = (*idx_ptr.add(p + 3)).index_unchecked();
                debug_assert!(
                    c0 < in_slice.len()
                        && c1 < in_slice.len()
                        && c2 < in_slice.len()
                        && c3 < in_slice.len()
                );
                s0.add_assign(&*data_ptr.add(p) * &*in_ptr.add(c0));
                s1.add_assign(&*data_ptr.add(p + 1) * &*in_ptr.add(c1));
                s2.add_assign(&*data_ptr.add(p + 2) * &*in_ptr.add(c2));
                s3.add_assign(&*data_ptr.add(p + 3) * &*in_ptr.add(c3));
                p += 4;
            }
            s0.add_assign(s1);
            s2.add_assign(s3);
            s0.add_assign(s2);
            self.add_assign(s0);
        }
        while p < len {
            let c = (*idx_ptr.add(p)).index_unchecked();
            debug_assert!(c < in_slice.len());
            self.add_assign(&*data_ptr.add(p) * &*in_ptr.add(c));
            p += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::MulAcc;

    #[test]
    fn mul_acc_f64() {
        let mut a = 1f64;
        let b = 2.;
        let c = 3.;
        a.mul_acc(&b, &c);
        assert_eq!(a, 7.);
    }

    #[derive(Debug, Copy, Clone, Default)]
    struct Wrapped<T: Default + Copy + std::fmt::Debug>(T);

    impl MulAcc<Wrapped<i8>, Wrapped<i16>> for Wrapped<i32> {
        fn mul_acc(&mut self, a: &Wrapped<i8>, b: &Wrapped<i16>) {
            self.0 = self.0 + a.0 as i32 * b.0 as i32;
        }
    }

    #[test]
    fn mul_acc_mixed_param_sizes() {
        let mut a = Wrapped::<i32>(0x40000007i32);
        let b = Wrapped::<i8>(0x20i8);
        let c = Wrapped::<i16>(0x3000i16);
        a.mul_acc(&b, &c);
        assert_eq!(a.0, 0x40060007i32);
    }
}
