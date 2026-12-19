use std::mem::size_of;

use rivet_blas_sys::cblas::cblas_types::{CBlasIndex, CBlasInt};

#[test]
fn cblas_index_is_pointer_sized() {
    assert_eq!(size_of::<CBlasIndex>(), size_of::<usize>());
}

#[cfg(any(
    feature = "openblas-dynamic-ilp64",
    feature = "openblas-dynamic-ilp64-pthread",
    feature = "openblas-dynamic-ilp64-openmp",
    feature = "openblas-static-ilp64",
    feature = "openblas-static-ilp64-pthread",
    feature = "openblas-static-ilp64-openmp",
    feature = "flexiblas-dynamic-ilp64",
    feature = "mkl-dynamic-ilp64-gomp",
    feature = "mkl-dynamic-ilp64-iomp",
    feature = "mkl-dynamic-ilp64-seq",
    feature = "mkl-dynamic-ilp64-tbb",
    feature = "mkl-static-ilp64-gomp",
    feature = "mkl-static-ilp64-iomp",
    feature = "mkl-static-ilp64-seq",
    feature = "mkl-static-ilp64-tbb",
))]
#[test]
fn ilp64_uses_64_bit_cblas_integers() {
    assert_eq!(size_of::<CBlasInt>(), 8);
}

#[cfg(any(
    feature = "openblas-dynamic-lp64",
    feature = "openblas-dynamic-lp64-pthread",
    feature = "openblas-dynamic-lp64-openmp",
    feature = "openblas-static-lp64",
    feature = "openblas-static-lp64-pthread",
    feature = "openblas-static-lp64-openmp",
    feature = "flexiblas-dynamic-lp64",
    feature = "mkl-dynamic-lp64-gomp",
    feature = "mkl-dynamic-lp64-iomp",
    feature = "mkl-dynamic-lp64-seq",
    feature = "mkl-dynamic-lp64-tbb",
    feature = "mkl-static-lp64-gomp",
    feature = "mkl-static-lp64-iomp",
    feature = "mkl-static-lp64-seq",
    feature = "mkl-static-lp64-tbb",
    feature = "mkl-sdl",
    feature = "netlib-dynamic-lp64",
    feature = "netlib-static-lp64",
    feature = "accelerate"
))]
#[test]
fn lp64_uses_32_bit_cblas_integers() {
    assert_eq!(size_of::<CBlasInt>(), 4);
}

#[test]
fn ordinary_interfaces_share_scalar_types() {
    use rivet_blas_sys::blas_types::*;
    use rivet_blas_sys::cblas::cblas_types::{CBlasDouble, CBlasF16, CBlasFloat};
    use std::any::TypeId;

    assert_eq!(TypeId::of::<CBlasInt>(), TypeId::of::<BlasInt>());
    assert_eq!(TypeId::of::<CBlasIndex>(), TypeId::of::<BlasIndex>());
    assert_eq!(TypeId::of::<CBlasFloat>(), TypeId::of::<BlasFloat>());
    assert_eq!(TypeId::of::<CBlasDouble>(), TypeId::of::<BlasDouble>());
    assert_eq!(TypeId::of::<CBlasF16>(), TypeId::of::<BlasF16>());

    #[cfg(feature = "lapacke")]
    {
        use rivet_blas_sys::lapacke::*;
        assert_eq!(TypeId::of::<LapackInt>(), TypeId::of::<BlasInt>());
        assert_eq!(TypeId::of::<LapackFloat>(), TypeId::of::<BlasFloat>());
        assert_eq!(TypeId::of::<LapackDouble>(), TypeId::of::<BlasDouble>());
        assert_eq!(size_of::<LapackCInt>(), 4);
    }

    #[cfg(rivet_blas_mkl)]
    {
        use rivet_blas_sys::mkl::types::{MklInt, MklInt64};
        assert_eq!(TypeId::of::<MklInt>(), TypeId::of::<BlasInt>());
        assert_eq!(size_of::<MklInt64>(), 8);
    }
}
