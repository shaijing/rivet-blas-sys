//! Shared scalar types for the ordinary BLAS, LAPACKE and MKL interfaces.

/// Integer for dimensions and strides. The selected backend uses 64 bits
/// for ILP64 and 32 bits for LP64. The docs.rs build shows ILP64.
#[cfg(any(docsrs, rivet_blas_ilp64))]
pub type BlasInt = i64;
/// Integer for dimensions and strides in the LP64 interface.
#[cfg(not(any(docsrs, rivet_blas_ilp64)))]
pub type BlasInt = i32;

/// Pointer-sized index returned by ordinary CBLAS index routines.
pub type BlasIndex = usize;
/// Single-precision real scalar.
pub type BlasFloat = f32;
/// Double-precision real scalar.
pub type BlasDouble = f64;
/// Raw storage for a half-precision scalar.
pub type BlasF16 = u16;
