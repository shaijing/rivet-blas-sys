//! # rivet-blas-sys
//! Low-level CBLAS, optional LAPACKE and Intel oneMKL Sparse BLAS bindings.

//! ## Configuration
//! The following implementations are available:

//! Complete native link configurations are exposed as features, for example
//! `openblas-static-lp64`, `mkl-static-ilp64-iomp`, and `mkl-sdl`.
//! Linux also supports system profiles such as `openblas-dynamic-lp64-pthread`
//! and `openblas-static-ilp64-openmp`. See `cblas::openblas` for runtime controls.
//! Exactly one complete configuration feature must be enabled.
//! With default features disabled, `openblas-static-lp64-bundle` statically
//! links the pinned OpenBLAS release with LP64 and the two-transpose GEADD ABI.
//!
//! [intel mkl]: https://software.intel.com/en-us/mkl
//! [openblas]: https://github.com/OpenMathLib/OpenBLAS

pub mod blas_types;
pub mod cblas;

#[cfg(feature = "lapacke")]
pub mod lapacke;

#[cfg(any(docsrs, rivet_blas_mkl))]
pub mod mkl;
