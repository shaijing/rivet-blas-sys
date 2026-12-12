//! High-level LAPACKE C entry points with internally allocated workspaces.
//!
//! Enable `lapacke` with a backend exporting ordinary `LAPACKE_*` symbols.
//! [LapackInt] follows the selected LP64 or ILP64 ABI, including pivot arrays
//! and return values. Layout always uses C `int`. Pass options as C characters,
//! e.g. `b'L' as c_char`. Zero means success, negative values indicate argument
//! or allocation errors, and positive values report numerical failures.
//!
//! ```no_run
#![doc = include_str!("../examples/lapacke_solve.rs")]
//! ```

use core::ffi::{c_char, c_int};

pub type LapackInt = crate::blas_types::BlasInt;
pub const LAPACK_ROW_MAJOR: c_int = 101;
pub const LAPACK_COL_MAJOR: c_int = 102;

/// Interleaved single-precision complex element.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LapackComplexFloat {
    pub re: f32,
    pub im: f32,
}

/// Interleaved double-precision complex element.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LapackComplexDouble {
    pub re: f64,
    pub im: f64,
}

// Each routine has the same storage contract across the four precisions.
macro_rules! routine {
    ($name:ident, $doc:literal, $($arg:ident: $ty:ty),+ $(,)?) => {
        unsafe extern "C" {
            #[doc = $doc]
            ///
            /// # Safety
            /// Use a LAPACKE backend matching [LapackInt]. Supply valid options,
            /// nonnegative dimensions and disjoint, aligned buffers covering the
            /// specified shapes, initialized for inputs and writable for outputs.
            /// For [LAPACK_ROW_MAJOR] each leading dimension is the row stride
            /// in elements (at least the column count). For [LAPACK_COL_MAJOR]
            /// it is the column stride (at least the row count). Use at least
            /// one for each stride and valid dummy storage for unused arrays.
            /// Vectors are contiguous. All sizes and offsets must fit the ABI.
            pub fn $name(layout: c_int, $($arg: $ty),+) -> LapackInt;
        }
    };
}

macro_rules! dense {
    ($t:ty, $real:ty,
     $gesv:ident, $getrf:ident, $getrs:ident, $getri:ident,
     $posv:ident, $potrf:ident, $potrs:ident, $potri:ident,
     $trtrs:ident, $gels:ident, $geqrf:ident, $genq:ident,
     [$($eig:ident),+], $gesvd:ident, $gesdd:ident) => {
        routine!($gesv, "Solves A X = B. Overwrites square A (order n) with pivoted LU,
            ipiv with n one-based pivots and B (n × nrhs) with X.",
            n: LapackInt, nrhs: LapackInt, a: *mut $t, lda: LapackInt,
            ipiv: *mut LapackInt, b: *mut $t, ldb: LapackInt);
        routine!($getrf, "Factors A = P L U in place (m × n). Stores the unit diagonal
            of L implicitly and writes min(m,n) one-based pivots to ipiv.",
            m: LapackInt, n: LapackInt, a: *mut $t, lda: LapackInt, ipiv: *mut LapackInt);
        routine!($getrs, "Solves op(A) X = B using square order-n getrf factors and
            their n one-based pivots. trans = N/T/C selects A, transpose or adjoint.
            Overwrites B (n × nrhs) with X.",
            trans: c_char, n: LapackInt, nrhs: LapackInt, a: *const $t, lda: LapackInt,
            ipiv: *const LapackInt, b: *mut $t, ldb: LapackInt);
        routine!($getri, "Replaces square order-n getrf factors with the inverse of A.
            Supply the matching n one-based pivots in ipiv.",
            n: LapackInt, a: *mut $t, lda: LapackInt, ipiv: *const LapackInt);
        routine!($posv, "Solves A X = B for positive definite A (order n). Overwrites
            its upper (U) or lower (L) triangle with the Cholesky factor and
            B (n × nrhs) with X.",
            uplo: c_char, n: LapackInt, nrhs: LapackInt, a: *mut $t, lda: LapackInt,
            b: *mut $t, ldb: LapackInt);
        routine!($potrf, "Factors positive definite A (order n) in place as Uᴴ U
            (uplo = U) or L Lᴴ (L), storing the factor in that triangle.",
            uplo: c_char, n: LapackInt, a: *mut $t, lda: LapackInt);
        routine!($potrs, "Solves A X = B using the upper (U) or lower (L) potrf
            factor of order n. Overwrites B (n × nrhs) with X.",
            uplo: c_char, n: LapackInt, nrhs: LapackInt, a: *const $t, lda: LapackInt,
            b: *mut $t, ldb: LapackInt);
        routine!($potri, "Replaces the upper (U) or lower (L) potrf factor of order n
            with the corresponding triangle of the inverse of A.",
            uplo: c_char, n: LapackInt, a: *mut $t, lda: LapackInt);
        routine!($trtrs, "Solves op(A) X = B for upper/lower (U/L) triangular A of order n.
            trans = N/T/C selects A, transpose or adjoint. diag = U/N selects unit
            or stored diagonal. Overwrites B (n × nrhs) with X.",
            uplo: c_char, trans: c_char, diag: c_char, n: LapackInt, nrhs: LapackInt,
            a: *const $t, lda: LapackInt, b: *mut $t, ldb: LapackInt);
        routine!($gels, "Minimizes ‖op(A) X − B‖ for full-rank A (m × n), choosing the
            minimum-norm solution when underdetermined. Overwrites A with QR/LQ data.
            Allocate B as max(m,n) × nrhs. For N its first m rows supply B and first n
            receive X. For T (real) or C (complex) these row counts are reversed.",
            trans: c_char, m: LapackInt, n: LapackInt, nrhs: LapackInt,
            a: *mut $t, lda: LapackInt, b: *mut $t, ldb: LapackInt);
        routine!($geqrf, "Factors A = Q R (m × n) in place. Stores R on and above
            the diagonal, reflector tails below it and min(m,n) coefficients in tau.",
            m: LapackInt, n: LapackInt, a: *mut $t, lda: LapackInt, tau: *mut $t);
        routine!($genq, "Forms the first n columns of Q in A (m × n) from the first k
            geqrf reflectors and k matching tau coefficients, m ≥ n ≥ k.",
            m: LapackInt, n: LapackInt, k: LapackInt, a: *mut $t, lda: LapackInt, tau: *const $t);
        $(
            routine!($eig, "Computes A Q = Q diag(w) for symmetric or Hermitian A (order n)
                using its upper (U) or lower (L) triangle. Writes n ascending eigenvalues.
                jobz = V replaces A with Q, N destroys the selected triangle.",
                jobz: c_char, uplo: c_char, n: LapackInt, a: *mut $t, lda: LapackInt, w: *mut $real);
        )*
        routine!($gesvd, "Computes A = U diag(s) Vᴴ, destroying A (m × n). For k = min(m,n)
            provide k descending singular values in output s and max(0,k−1) scratch
            elements in superb. jobu/jobvt = A requests full U (m × m) or VT = Vᴴ
            (n × n), S requests m × k or k × n, N omits it, O stores the thin
            result in A (at most one O).",
            jobu: c_char, jobvt: c_char, m: LapackInt, n: LapackInt, a: *mut $t,
            lda: LapackInt, s: *mut $real, u: *mut $t, ldu: LapackInt,
            vt: *mut $t, ldvt: LapackInt, superb: *mut $real);
        routine!($gesdd, "Computes A = U diag(s) Vᴴ by divide and conquer, destroying A
            (m × n) and writing k = min(m,n) descending singular values. jobz = A
            produces U (m × m) and VT = Vᴴ (n × n), S produces m × k and k × n,
            N omits both. O stores thin U in A and full VT separately when m ≥ n,
            otherwise thin VT in A and full U separately.",
            jobz: c_char, m: LapackInt, n: LapackInt, a: *mut $t, lda: LapackInt,
            s: *mut $real, u: *mut $t, ldu: LapackInt, vt: *mut $t, ldvt: LapackInt);
    };
}
dense!(
    f32,
    f32,
    LAPACKE_sgesv,
    LAPACKE_sgetrf,
    LAPACKE_sgetrs,
    LAPACKE_sgetri,
    LAPACKE_sposv,
    LAPACKE_spotrf,
    LAPACKE_spotrs,
    LAPACKE_spotri,
    LAPACKE_strtrs,
    LAPACKE_sgels,
    LAPACKE_sgeqrf,
    LAPACKE_sorgqr,
    [LAPACKE_ssyev, LAPACKE_ssyevd],
    LAPACKE_sgesvd,
    LAPACKE_sgesdd
);
dense!(
    f64,
    f64,
    LAPACKE_dgesv,
    LAPACKE_dgetrf,
    LAPACKE_dgetrs,
    LAPACKE_dgetri,
    LAPACKE_dposv,
    LAPACKE_dpotrf,
    LAPACKE_dpotrs,
    LAPACKE_dpotri,
    LAPACKE_dtrtrs,
    LAPACKE_dgels,
    LAPACKE_dgeqrf,
    LAPACKE_dorgqr,
    [LAPACKE_dsyev, LAPACKE_dsyevd],
    LAPACKE_dgesvd,
    LAPACKE_dgesdd
);
dense!(
    LapackComplexFloat,
    f32,
    LAPACKE_cgesv,
    LAPACKE_cgetrf,
    LAPACKE_cgetrs,
    LAPACKE_cgetri,
    LAPACKE_cposv,
    LAPACKE_cpotrf,
    LAPACKE_cpotrs,
    LAPACKE_cpotri,
    LAPACKE_ctrtrs,
    LAPACKE_cgels,
    LAPACKE_cgeqrf,
    LAPACKE_cungqr,
    [LAPACKE_cheev, LAPACKE_cheevd],
    LAPACKE_cgesvd,
    LAPACKE_cgesdd
);
dense!(
    LapackComplexDouble,
    f64,
    LAPACKE_zgesv,
    LAPACKE_zgetrf,
    LAPACKE_zgetrs,
    LAPACKE_zgetri,
    LAPACKE_zposv,
    LAPACKE_zpotrf,
    LAPACKE_zpotrs,
    LAPACKE_zpotri,
    LAPACKE_ztrtrs,
    LAPACKE_zgels,
    LAPACKE_zgeqrf,
    LAPACKE_zungqr,
    [LAPACKE_zheev, LAPACKE_zheevd],
    LAPACKE_zgesvd,
    LAPACKE_zgesdd
);
