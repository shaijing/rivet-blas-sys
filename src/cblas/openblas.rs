//! OpenBLAS runtime controls. Both LP64 and ILP64 use C `int` here.
//!
//! ```no_run
//! use rivet_blas_sys::cblas::openblas::*;
//! unsafe {
//!     openblas_set_num_threads(1);
//!     assert_eq!(openblas_get_num_threads(), 1);
//! }
//! ```
use core::ffi::c_int;

/// Serial OpenBLAS build.
pub const OPENBLAS_SEQUENTIAL: c_int = 0;
/// OpenBLAS native thread pool.
pub const OPENBLAS_THREAD: c_int = 1;
/// OpenMP OpenBLAS build.
pub const OPENBLAS_OPENMP: c_int = 2;

unsafe extern "C" {
    /// Returns the compiled threading model, independent of the active thread count.
    /// See [`OPENBLAS_SEQUENTIAL`], [`OPENBLAS_THREAD`] and [`OPENBLAS_OPENMP`].
    ///
    /// # Safety
    /// Link an OpenBLAS runtime exporting this symbol. No buffers are accessed.
    pub fn openblas_get_parallel() -> c_int;

    /// Returns OpenBLAS's configured thread count. Individual kernels can use fewer.
    ///
    /// # Safety
    /// Link OpenBLAS and exclude concurrent changes to its thread settings.
    pub fn openblas_get_num_threads() -> c_int;

    /// Requests a thread count for subsequent OpenBLAS calls. The runtime can
    /// limit the count. Serial builds remain single-threaded.
    ///
    /// # Safety
    /// Pass a positive count and synchronize with all other OpenBLAS users.
    /// Set this before starting concurrent work. OpenMP settings may also change.
    pub fn openblas_set_num_threads(num_threads: c_int);
}
