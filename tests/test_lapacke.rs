#![cfg(feature = "lapacke")]

use core::ffi::c_char;
use rivet_blas_sys::lapacke::*;

const ROW: i32 = LAPACK_ROW_MAJOR;
const COL: i32 = LAPACK_COL_MAJOR;
const N: c_char = b'N' as c_char;
const L: c_char = b'L' as c_char;

#[test]
fn padded_multiple_rhs_and_singular_info() {
    let mut a = [0., 2., -1., 1., 3., -1.];
    let mut b = [4., 8., -2., 7., 15., -2.];
    let mut piv = [-1; 2];
    unsafe {
        assert_eq!(
            LAPACKE_dgesv(
                ROW,
                2,
                2,
                a.as_mut_ptr(),
                3,
                piv.as_mut_ptr(),
                b.as_mut_ptr(),
                3
            ),
            0
        );
        assert_eq!(piv, [2, 2]);
        assert_eq!(b, [1., 3., -2., 2., 4., -2.]);
        assert_eq!((a[2], a[5]), (-1., -1.));
        let mut singular = [1., 2., 2., 4.];
        assert_eq!(
            LAPACKE_dgetrf(COL, 2, 2, singular.as_mut_ptr(), 2, piv.as_mut_ptr()),
            2
        );
    }
}

#[test]
fn complex_lu_adjoint_and_inverse() {
    use LapackComplexDouble as Z;
    let mut a = [Z { re: 1., im: 1. }];
    let mut piv = [-1];
    let mut b = [Z { re: 3., im: 1. }];
    unsafe {
        assert_eq!(
            LAPACKE_zgetrf(COL, 1, 1, a.as_mut_ptr(), 1, piv.as_mut_ptr()),
            0
        );
        assert_eq!(
            LAPACKE_zgetrs(
                COL,
                b'C' as c_char,
                1,
                1,
                a.as_ptr(),
                1,
                piv.as_ptr(),
                b.as_mut_ptr(),
                1
            ),
            0
        );
        assert!((b[0].re - 1.).abs() < 1e-12 && (b[0].im - 2.).abs() < 1e-12);
        assert_eq!(LAPACKE_zgetri(COL, 1, a.as_mut_ptr(), 1, piv.as_ptr()), 0);
        assert!((a[0].re - 0.5).abs() < 1e-12 && (a[0].im + 0.5).abs() < 1e-12);
    }
}

#[test]
fn cholesky_and_triangular_solve() {
    fn close<const N: usize>(actual: [f32; N], expected: [f32; N]) {
        for (x, y) in actual.into_iter().zip(expected) {
            assert!((x - y).abs() < 1e-5, "{x} differs from {y}");
        }
    }
    let mut a = [4., 2., 0., 5.];
    let mut b = [8., 12.];
    unsafe {
        assert_eq!(LAPACKE_spotrf(COL, L, 2, a.as_mut_ptr(), 2), 0);
        close(a, [2., 1., 0., 2.]);
        assert_eq!(
            LAPACKE_spotrs(COL, L, 2, 1, a.as_ptr(), 2, b.as_mut_ptr(), 2),
            0
        );
        close(b, [1., 2.]);
        assert_eq!(
            LAPACKE_strtrs(COL, L, N, N, 2, 1, a.as_ptr(), 2, b.as_mut_ptr(), 2),
            0
        );
        close(b, [0.5, 0.75]);
        assert_eq!(LAPACKE_spotri(COL, L, 2, a.as_mut_ptr(), 2), 0);
        close(a, [0.3125, -0.125, 0., 0.25]);
    }
}

#[test]
fn thin_q_and_least_squares() {
    let mut a = [3., 4., 0.];
    let mut qr = a;
    let mut tau = [0.];
    let mut b = [6., 8., 1.];
    unsafe {
        assert_eq!(
            LAPACKE_dgeqrf(COL, 3, 1, qr.as_mut_ptr(), 3, tau.as_mut_ptr()),
            0
        );
        let r = qr[0];
        assert_eq!(
            LAPACKE_dorgqr(COL, 3, 1, 1, qr.as_mut_ptr(), 3, tau.as_ptr()),
            0
        );
        for i in 0..3 {
            assert!((qr[i] * r - a[i]).abs() < 1e-12);
        }
        assert_eq!(
            LAPACKE_dgels(COL, N, 3, 1, 1, a.as_mut_ptr(), 3, b.as_mut_ptr(), 3),
            0
        );
        assert!((b[0] - 2.).abs() < 1e-12);
    }
}

#[test]
fn hermitian_spectrum_and_complex_svd() {
    use LapackComplexFloat as C;
    let d = C { re: 2., im: 0. };
    let mut a = [d, C { re: 0., im: 1. }, C { re: 0., im: -1. }, d];
    let mut eigen = a;
    let mut w = [0.; 2];
    let mut u = [C::default(); 4];
    let mut vt = u;
    unsafe {
        assert_eq!(
            LAPACKE_cheevd(COL, N, L, 2, eigen.as_mut_ptr(), 2, w.as_mut_ptr()),
            0
        );
        assert!((w[0] - 1.).abs() < 1e-5 && (w[1] - 3.).abs() < 1e-5);
        assert_eq!(
            LAPACKE_cgesdd(
                COL,
                b'S' as c_char,
                2,
                2,
                a.as_mut_ptr(),
                2,
                w.as_mut_ptr(),
                u.as_mut_ptr(),
                2,
                vt.as_mut_ptr(),
                2
            ),
            0
        );
        assert!((w[0] - 3.).abs() < 1e-5 && (w[1] - 1.).abs() < 1e-5);
    }
}

#[test]
fn rectangular_svd() {
    let mut a = [3., 0., 0., 0., 4., 0.];
    let mut s = [0.; 2];
    let mut u = [0.; 4];
    let mut vt = [0.; 6];
    let mut superb = [0.];
    let thin = b'S' as c_char;
    unsafe {
        assert_eq!(
            LAPACKE_dgesvd(
                ROW,
                thin,
                thin,
                2,
                3,
                a.as_mut_ptr(),
                3,
                s.as_mut_ptr(),
                u.as_mut_ptr(),
                2,
                vt.as_mut_ptr(),
                3,
                superb.as_mut_ptr()
            ),
            0
        );
    }
    assert!((s[0] - 4.).abs() < 1e-12 && (s[1] - 3.).abs() < 1e-12);
}
