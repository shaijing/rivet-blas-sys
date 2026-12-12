//! LAPACKE high-level and caller-managed workspace interfaces.
//!
//! Enable `lapacke` with a backend exporting ordinary `LAPACKE_*` symbols.
//! [LapackInt] follows the selected LP64 or ILP64 ABI, including pivot arrays
//! and status codes. Layouts use [LapackCInt]. Pass options as [LapackChar],
//! e.g. `b'L' as LapackChar`. For status returns, zero means success, negative
//! values indicate argument or allocation errors and positive values report
//! numerical issues. Norm routines such as [LAPACKE_dlange] return real values.
//!
//! These declarations follow Reference LAPACK 3.12.1. Check that the selected
//! native library exports each required symbol. Some builds omit matrix
//! generators, extended refinement or newer routines. Complex scalars passed
//! by value require a C calling convention compatible with the `repr(C)` pair.
//! Synchronize changes to the backend's global NaN checking flag.
//!
//! High-level routines allocate internal workspaces. The corresponding
//! `_work` functions expose LAPACK scratch arrays when needed. Reference
//! dimensions use column-major notation. For example, an m × n dense matrix
//! requires `lda >= max(1,m)` in column-major or `lda >= max(1,n)` in row-major.
//! Pivot indices are one-based. Indefinite factorizations may use negative
//! pivot entries to encode 2 × 2 blocks. See [LAPACKE_dgeqp3_work] for
//! pivoted QR and [LAPACKE_dgees] for a Schur decomposition with a selector.
//!
//! ```no_run
#![doc = include_str!("../examples/lapacke_solve.rs")]
//! ```

/// Backend-sized integer for dimensions, pivots and status codes.
pub type LapackInt = crate::blas_types::BlasInt;
/// C `int` for layouts and NaN-check flags, independent of the LAPACK integer ABI.
pub type LapackCInt = core::ffi::c_int;
/// C `char` for option codes, with the target platform's signedness.
pub type LapackChar = core::ffi::c_char;
/// Single-precision real scalar.
pub type LapackFloat = crate::blas_types::BlasFloat;
/// Double-precision real scalar.
pub type LapackDouble = crate::blas_types::BlasDouble;

pub const LAPACK_ROW_MAJOR: LapackCInt = 101;
pub const LAPACK_COL_MAJOR: LapackCInt = 102;

/// Interleaved single-precision complex element.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LapackComplexFloat {
    pub re: LapackFloat,
    pub im: LapackFloat,
}

/// Interleaved double-precision complex element.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LapackComplexDouble {
    pub re: LapackDouble,
    pub im: LapackDouble,
}

/// LAPACK LOGICAL has the integer width of the selected backend.
pub type LapackLogical = LapackInt;

/// LAPACKE could not allocate scratch storage.
pub const LAPACK_WORK_MEMORY_ERROR: LapackInt = -1010;
/// LAPACKE could not allocate a layout conversion buffer.
pub const LAPACK_TRANSPOSE_MEMORY_ERROR: LapackInt = -1011;

macro_rules! selectors {
    ($two:ident, $three:ident, $one:ident, $pair:ident, $real:ty, $complex:ty) => {
        /// Select a real Schur eigenvalue from its real and imaginary parts.
        pub type $two = Option<unsafe extern "C" fn(*const $real, *const $real) -> LapackLogical>;
        /// Select a real generalized Schur eigenvalue from alpha real, alpha imaginary and beta.
        pub type $three =
            Option<unsafe extern "C" fn(*const $real, *const $real, *const $real) -> LapackLogical>;
        /// Select a complex Schur eigenvalue.
        pub type $one = Option<unsafe extern "C" fn(*const $complex) -> LapackLogical>;
        /// Select a complex generalized Schur eigenvalue from alpha and beta.
        pub type $pair =
            Option<unsafe extern "C" fn(*const $complex, *const $complex) -> LapackLogical>;
    };
}

selectors!(
    LapackSSelect2,
    LapackSSelect3,
    LapackCSelect1,
    LapackCSelect2,
    LapackFloat,
    LapackComplexFloat
);
selectors!(
    LapackDSelect2,
    LapackDSelect3,
    LapackZSelect1,
    LapackZSelect2,
    LapackDouble,
    LapackComplexDouble
);

unsafe extern "C" {
    /// Enables high-level NaN checks for nonzero `flag` and disables them for zero.
    ///
    /// # Safety
    /// Use a backend exporting this API. Exclude concurrent LAPACKE calls
    /// while modifying this process-wide setting.
    pub fn LAPACKE_set_nancheck(flag: LapackCInt);
    /// Returns the backend's NaN checking flag, possibly initializing it.
    ///
    /// # Safety
    /// Use a backend exporting this API. Synchronize initialization and
    /// updates with all LAPACKE calls.
    pub fn LAPACKE_get_nancheck() -> LapackCInt;
}

// Pair both interfaces with the same mathematical and storage contract.
macro_rules! routine {
    ($doc:literal $(#[$extra:meta])* fn $name:ident($($arg:ident: $ty:ty),*) -> $ret:ty;
        $(fn $work:ident($($warg:ident: $wty:ty),*) -> $wret:ty;)?) => {
        routine!(@declare $doc $(#[$extra])* fn $name($($arg: $ty),*) -> $ret);
        $(routine!(@declare $doc
            /// Middle-level interface. Supply all scratch arrays in the signature.
            /// Use a length of −1 only for supported workspace queries and provide
            /// writable query outputs. Row-major conversion may still allocate.
            fn $work($($warg: $wty),*) -> $wret);)?
    };
    (@declare $doc:literal $(#[$extra:meta])* fn $name:ident($($arg:ident: $ty:ty),*) -> $ret:ty) => {
        unsafe extern "C" {
            #[doc = $doc]
            ///
            $(#[$extra])*
            ///
            /// # Safety
            /// Require a backend exporting this symbol with matching [LapackInt]
            /// and complex ABI. Follow the linked routine's option-dependent sizes,
            /// storage and workspace bounds for every supplied buffer. Use disjoint,
            /// aligned storage, initialized for reads and writable for outputs,
            /// with valid dummy storage for unused arguments. Sizes and offsets
            /// must fit the ABI. Dense leading dimensions are strides in elements,
            /// at least one and at least the stored column count for [LAPACK_ROW_MAJOR]
            /// or row count for [LAPACK_COL_MAJOR]. Use the specified compact format
            /// for band, packed and RFP data. Vectors are contiguous unless a stride
            /// is given. Required selectors must be valid throughout and never unwind.
            pub fn $name($($arg: $ty),*) -> $ret;
        }
    };
}

include!("lapacke/generated.rs");
