#![cfg(rivet_blas_openblas)]

use rivet_blas_sys::cblas::prelude::*;

// Separate integration binary so changing the runtime cannot race other tests.
#[test]
fn openblas_threading() {
    unsafe {
        let mode = openblas_get_parallel();
        assert!(matches!(
            mode,
            OPENBLAS_SEQUENTIAL | OPENBLAS_THREAD | OPENBLAS_OPENMP
        ));
        #[cfg(any(
            feature = "openblas-dynamic-lp64-pthread",
            feature = "openblas-dynamic-ilp64-pthread",
            feature = "openblas-static-lp64-pthread",
            feature = "openblas-static-ilp64-pthread",
        ))]
        assert_eq!(mode, OPENBLAS_THREAD);
        #[cfg(any(
            feature = "openblas-dynamic-lp64-openmp",
            feature = "openblas-dynamic-ilp64-openmp",
            feature = "openblas-static-lp64-openmp",
            feature = "openblas-static-ilp64-openmp",
        ))]
        assert_eq!(mode, OPENBLAS_OPENMP);

        let initial = openblas_get_num_threads();
        assert!(initial > 0);
        openblas_set_num_threads(1);
        assert_eq!(openblas_get_num_threads(), 1);
        openblas_set_num_threads(initial);
        assert_eq!(openblas_get_num_threads(), initial);
    }
}
