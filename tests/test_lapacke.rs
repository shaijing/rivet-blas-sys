#![cfg(feature = "lapacke")]

use rivet_blas_sys::lapacke::*;

const ROW: LapackCInt = LAPACK_ROW_MAJOR;
const COL: LapackCInt = LAPACK_COL_MAJOR;
const N: LapackChar = b'N' as LapackChar;
const L: LapackChar = b'L' as LapackChar;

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
                b'C' as LapackChar,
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
    fn close<const N: usize>(actual: [LapackFloat; N], expected: [LapackFloat; N]) {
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
                b'S' as LapackChar,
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
    let thin = b'S' as LapackChar;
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

#[test]
fn pivoted_qr_and_workspace_query() {
    let mut a = [1., 0., 0., 0., 3., 4.];
    let mut piv = [0; 2];
    let mut tau = [0.; 2];
    let mut query = 0.;
    let mut factor = |work, len| unsafe {
        LAPACKE_dgeqp3_work(
            COL,
            3,
            2,
            a.as_mut_ptr(),
            3,
            piv.as_mut_ptr(),
            tau.as_mut_ptr(),
            work,
            len,
        )
    };
    assert_eq!(factor(&mut query, -1), 0);
    assert!(query >= 7.);
    let mut work = vec![0.; query as usize];
    assert_eq!(factor(work.as_mut_ptr(), work.len() as LapackInt), 0);
    assert_eq!(piv, [2, 1]);
    let mut b = [0., 3., 4.];
    unsafe {
        assert_eq!(
            LAPACKE_dormqr(
                COL,
                L,
                b'T' as LapackChar,
                3,
                1,
                2,
                a.as_ptr(),
                3,
                tau.as_ptr(),
                b.as_mut_ptr(),
                3
            ),
            0
        );
    }
    assert!((b[0] - a[0]).abs() < 1e-12 && b[1].abs() + b[2].abs() < 1e-12);
}

#[test]
fn rank_deficient_complex_least_squares() {
    use LapackComplexDouble as Z;
    // The minimum-norm solution of x + i*y = 2 splits the contribution equally.
    let mut a = [
        Z { re: 1., im: 0. },
        Z::default(),
        Z { re: 0., im: 1. },
        Z::default(),
    ];
    let mut b = [Z { re: 2., im: 0. }, Z::default()];
    let mut s = [0.; 2];
    let mut rank = -1;
    unsafe {
        assert_eq!(
            LAPACKE_zgelsd(
                COL,
                2,
                2,
                1,
                a.as_mut_ptr(),
                2,
                b.as_mut_ptr(),
                2,
                s.as_mut_ptr(),
                1e-12,
                &mut rank
            ),
            0
        );
    }
    assert_eq!(rank, 1);
    assert!((s[0] - 2f64.sqrt()).abs() < 1e-12 && s[1].abs() < 1e-12);
    assert!((b[0].re - 1.).abs() + b[0].im.abs() < 1e-12);
    assert!((b[1].im + 1.).abs() + b[1].re.abs() < 1e-12);
}

#[test]
fn schur_selection_and_general_eigenvalues() {
    unsafe extern "C" fn negative(
        re: *const LapackDouble,
        _: *const LapackDouble,
    ) -> LapackLogical {
        LapackLogical::from(unsafe { *re } < 0.)
    }
    let mut a = [2., 0., 1., -3.];
    let mut count = -1;
    let mut wr = [0.; 2];
    let mut wi = [0.; 2];
    let mut vs = [0.; 4];
    unsafe {
        assert_eq!(
            LAPACKE_dgees(
                COL,
                N,
                b'S' as LapackChar,
                Some(negative),
                2,
                a.as_mut_ptr(),
                2,
                &mut count,
                wr.as_mut_ptr(),
                wi.as_mut_ptr(),
                vs.as_mut_ptr(),
                2
            ),
            0
        );
        assert_eq!(count, 1);
        assert!((wr[0] + 3.).abs() < 1e-12 && (wr[1] - 2.).abs() < 1e-12);
        a = [0., 1., -1., 0.];
        let mut vl = [0.; 4];
        assert_eq!(
            LAPACKE_dgeev(
                COL,
                N,
                N,
                2,
                a.as_mut_ptr(),
                2,
                wr.as_mut_ptr(),
                wi.as_mut_ptr(),
                vl.as_mut_ptr(),
                2,
                vs.as_mut_ptr(),
                2
            ),
            0
        );
    }
    assert!(wr.iter().all(|x| x.abs() < 1e-12));
    assert!((wi[0] - 1.).abs() < 1e-12 && (wi[1] + 1.).abs() < 1e-12);
}

#[test]
fn complex_scalars_and_real_norm_return() {
    use LapackComplexFloat as C;
    let alpha = C { re: 3., im: 4. };
    let beta = C { re: -2., im: 0. };
    let mut a = [C::default(); 6];
    unsafe {
        assert_eq!(
            LAPACKE_claset(
                ROW,
                b'A' as LapackChar,
                2,
                2,
                alpha,
                beta,
                a.as_mut_ptr(),
                3
            ),
            0
        );
        assert_eq!(a, [beta, alpha, C::default(), alpha, beta, C::default()]);
        assert!((LAPACKE_clange(ROW, b'1' as LapackChar, 2, 2, a.as_ptr(), 3) - 7.).abs() < 1e-5);
    }
}

#[test]
fn banded_and_indefinite_solves() {
    // Diagonal in row 3, superdiagonal in row 2, subdiagonal in row 4.
    let mut ab = [0., 0., 2., 1., 0., 1., 2., 1., 0., 1., 2., 0.];
    let mut b = [4., 8., 8.];
    let mut ipiv = [0; 3];
    unsafe {
        assert_eq!(
            LAPACKE_dgbsv(
                COL,
                3,
                1,
                1,
                1,
                ab.as_mut_ptr(),
                4,
                ipiv.as_mut_ptr(),
                b.as_mut_ptr(),
                3
            ),
            0
        );
        for (actual, expected) in b.into_iter().zip([1., 2., 3.]) {
            assert!((actual - expected).abs() < 1e-12);
        }
        let mut a = [0., 1., 1., 0.];
        let mut rhs = [2., 1.];
        assert_eq!(
            LAPACKE_ssysv(
                COL,
                L,
                2,
                1,
                a.as_mut_ptr(),
                2,
                ipiv.as_mut_ptr(),
                rhs.as_mut_ptr(),
                2
            ),
            0
        );
        assert_eq!(rhs, [1., 2.]);
        assert!(ipiv[0] < 0 && ipiv[1] == ipiv[0]);
    }
}
