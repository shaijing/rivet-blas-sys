pub mod cblas_level_one;
pub mod cblas_level_three;
pub mod cblas_level_two;
pub mod cblas_types;

#[cfg(any(
    docsrs,
    feature = "mkl-dynamic-ilp64-gomp",
    feature = "mkl-dynamic-ilp64-iomp",
    feature = "mkl-dynamic-ilp64-seq",
    feature = "mkl-dynamic-ilp64-tbb",
    feature = "mkl-dynamic-lp64-gomp",
    feature = "mkl-dynamic-lp64-iomp",
    feature = "mkl-dynamic-lp64-seq",
    feature = "mkl-dynamic-lp64-tbb",
    feature = "mkl-static-ilp64-gomp",
    feature = "mkl-static-ilp64-iomp",
    feature = "mkl-static-ilp64-seq",
    feature = "mkl-static-ilp64-tbb",
    feature = "mkl-static-lp64-gomp",
    feature = "mkl-static-lp64-iomp",
    feature = "mkl-static-lp64-seq",
    feature = "mkl-static-lp64-tbb",
    feature = "mkl-sdl",
))]
pub mod cblas_level_one_mkl;
#[cfg(any(
    docsrs,
    feature = "mkl-dynamic-ilp64-gomp",
    feature = "mkl-dynamic-ilp64-iomp",
    feature = "mkl-dynamic-ilp64-seq",
    feature = "mkl-dynamic-ilp64-tbb",
    feature = "mkl-dynamic-lp64-gomp",
    feature = "mkl-dynamic-lp64-iomp",
    feature = "mkl-dynamic-lp64-seq",
    feature = "mkl-dynamic-lp64-tbb",
    feature = "mkl-static-ilp64-gomp",
    feature = "mkl-static-ilp64-iomp",
    feature = "mkl-static-ilp64-seq",
    feature = "mkl-static-ilp64-tbb",
    feature = "mkl-static-lp64-gomp",
    feature = "mkl-static-lp64-iomp",
    feature = "mkl-static-lp64-seq",
    feature = "mkl-static-lp64-tbb",
    feature = "mkl-sdl",
))]
pub mod cblas_level_one_mkl_64;
#[cfg(any(
    docsrs,
    feature = "mkl-dynamic-ilp64-gomp",
    feature = "mkl-dynamic-ilp64-iomp",
    feature = "mkl-dynamic-ilp64-seq",
    feature = "mkl-dynamic-ilp64-tbb",
    feature = "mkl-dynamic-lp64-gomp",
    feature = "mkl-dynamic-lp64-iomp",
    feature = "mkl-dynamic-lp64-seq",
    feature = "mkl-dynamic-lp64-tbb",
    feature = "mkl-static-ilp64-gomp",
    feature = "mkl-static-ilp64-iomp",
    feature = "mkl-static-ilp64-seq",
    feature = "mkl-static-ilp64-tbb",
    feature = "mkl-static-lp64-gomp",
    feature = "mkl-static-lp64-iomp",
    feature = "mkl-static-lp64-seq",
    feature = "mkl-static-lp64-tbb",
    feature = "mkl-sdl",
))]
pub mod cblas_level_three_mkl;
#[cfg(any(
    docsrs,
    feature = "mkl-dynamic-ilp64-gomp",
    feature = "mkl-dynamic-ilp64-iomp",
    feature = "mkl-dynamic-ilp64-seq",
    feature = "mkl-dynamic-ilp64-tbb",
    feature = "mkl-dynamic-lp64-gomp",
    feature = "mkl-dynamic-lp64-iomp",
    feature = "mkl-dynamic-lp64-seq",
    feature = "mkl-dynamic-lp64-tbb",
    feature = "mkl-static-ilp64-gomp",
    feature = "mkl-static-ilp64-iomp",
    feature = "mkl-static-ilp64-seq",
    feature = "mkl-static-ilp64-tbb",
    feature = "mkl-static-lp64-gomp",
    feature = "mkl-static-lp64-iomp",
    feature = "mkl-static-lp64-seq",
    feature = "mkl-static-lp64-tbb",
    feature = "mkl-sdl",
))]
pub mod cblas_level_three_mkl_64;
#[cfg(any(
    docsrs,
    feature = "mkl-dynamic-ilp64-gomp",
    feature = "mkl-dynamic-ilp64-iomp",
    feature = "mkl-dynamic-ilp64-seq",
    feature = "mkl-dynamic-ilp64-tbb",
    feature = "mkl-dynamic-lp64-gomp",
    feature = "mkl-dynamic-lp64-iomp",
    feature = "mkl-dynamic-lp64-seq",
    feature = "mkl-dynamic-lp64-tbb",
    feature = "mkl-static-ilp64-gomp",
    feature = "mkl-static-ilp64-iomp",
    feature = "mkl-static-ilp64-seq",
    feature = "mkl-static-ilp64-tbb",
    feature = "mkl-static-lp64-gomp",
    feature = "mkl-static-lp64-iomp",
    feature = "mkl-static-lp64-seq",
    feature = "mkl-static-lp64-tbb",
    feature = "mkl-sdl",
))]
pub mod cblas_level_two_mkl_64;

#[cfg(any(docsrs, rivet_blas_openblas, rivet_blas_flexiblas))]
pub mod cblas_level_one_openblas;
#[cfg(any(docsrs, rivet_blas_openblas, rivet_blas_flexiblas))]
pub mod cblas_level_three_openblas;

#[cfg(any(docsrs, rivet_blas_openblas))]
pub mod openblas;

pub mod prelude {
    pub use crate::cblas::cblas_level_one::*;
    pub use crate::cblas::cblas_level_three::*;
    pub use crate::cblas::cblas_level_two::*;
    pub use crate::cblas::cblas_types::*;
    #[cfg(any(docsrs, rivet_blas_openblas))]
    pub use crate::cblas::openblas::*;

    #[cfg(any(
        feature = "mkl-dynamic-ilp64-gomp",
        feature = "mkl-dynamic-ilp64-iomp",
        feature = "mkl-dynamic-ilp64-seq",
        feature = "mkl-dynamic-ilp64-tbb",
        feature = "mkl-dynamic-lp64-gomp",
        feature = "mkl-dynamic-lp64-iomp",
        feature = "mkl-dynamic-lp64-seq",
        feature = "mkl-dynamic-lp64-tbb",
        feature = "mkl-static-ilp64-gomp",
        feature = "mkl-static-ilp64-iomp",
        feature = "mkl-static-ilp64-seq",
        feature = "mkl-static-ilp64-tbb",
        feature = "mkl-static-lp64-gomp",
        feature = "mkl-static-lp64-iomp",
        feature = "mkl-static-lp64-seq",
        feature = "mkl-static-lp64-tbb",
        feature = "mkl-sdl",
    ))]
    pub use crate::cblas::cblas_level_one_mkl::*;
    #[cfg(any(
        feature = "mkl-dynamic-ilp64-gomp",
        feature = "mkl-dynamic-ilp64-iomp",
        feature = "mkl-dynamic-ilp64-seq",
        feature = "mkl-dynamic-ilp64-tbb",
        feature = "mkl-dynamic-lp64-gomp",
        feature = "mkl-dynamic-lp64-iomp",
        feature = "mkl-dynamic-lp64-seq",
        feature = "mkl-dynamic-lp64-tbb",
        feature = "mkl-static-ilp64-gomp",
        feature = "mkl-static-ilp64-iomp",
        feature = "mkl-static-ilp64-seq",
        feature = "mkl-static-ilp64-tbb",
        feature = "mkl-static-lp64-gomp",
        feature = "mkl-static-lp64-iomp",
        feature = "mkl-static-lp64-seq",
        feature = "mkl-static-lp64-tbb",
        feature = "mkl-sdl",
    ))]
    pub use crate::cblas::cblas_level_one_mkl_64::*;
    #[cfg(any(
        feature = "mkl-dynamic-ilp64-gomp",
        feature = "mkl-dynamic-ilp64-iomp",
        feature = "mkl-dynamic-ilp64-seq",
        feature = "mkl-dynamic-ilp64-tbb",
        feature = "mkl-dynamic-lp64-gomp",
        feature = "mkl-dynamic-lp64-iomp",
        feature = "mkl-dynamic-lp64-seq",
        feature = "mkl-dynamic-lp64-tbb",
        feature = "mkl-static-ilp64-gomp",
        feature = "mkl-static-ilp64-iomp",
        feature = "mkl-static-ilp64-seq",
        feature = "mkl-static-ilp64-tbb",
        feature = "mkl-static-lp64-gomp",
        feature = "mkl-static-lp64-iomp",
        feature = "mkl-static-lp64-seq",
        feature = "mkl-static-lp64-tbb",
        feature = "mkl-sdl",
    ))]
    pub use crate::cblas::cblas_level_three_mkl::*;
    #[cfg(any(
        feature = "mkl-dynamic-ilp64-gomp",
        feature = "mkl-dynamic-ilp64-iomp",
        feature = "mkl-dynamic-ilp64-seq",
        feature = "mkl-dynamic-ilp64-tbb",
        feature = "mkl-dynamic-lp64-gomp",
        feature = "mkl-dynamic-lp64-iomp",
        feature = "mkl-dynamic-lp64-seq",
        feature = "mkl-dynamic-lp64-tbb",
        feature = "mkl-static-ilp64-gomp",
        feature = "mkl-static-ilp64-iomp",
        feature = "mkl-static-ilp64-seq",
        feature = "mkl-static-ilp64-tbb",
        feature = "mkl-static-lp64-gomp",
        feature = "mkl-static-lp64-iomp",
        feature = "mkl-static-lp64-seq",
        feature = "mkl-static-lp64-tbb",
        feature = "mkl-sdl",
    ))]
    pub use crate::cblas::cblas_level_three_mkl_64::*;
    #[cfg(any(
        feature = "mkl-dynamic-ilp64-gomp",
        feature = "mkl-dynamic-ilp64-iomp",
        feature = "mkl-dynamic-ilp64-seq",
        feature = "mkl-dynamic-ilp64-tbb",
        feature = "mkl-dynamic-lp64-gomp",
        feature = "mkl-dynamic-lp64-iomp",
        feature = "mkl-dynamic-lp64-seq",
        feature = "mkl-dynamic-lp64-tbb",
        feature = "mkl-static-ilp64-gomp",
        feature = "mkl-static-ilp64-iomp",
        feature = "mkl-static-ilp64-seq",
        feature = "mkl-static-ilp64-tbb",
        feature = "mkl-static-lp64-gomp",
        feature = "mkl-static-lp64-iomp",
        feature = "mkl-static-lp64-seq",
        feature = "mkl-static-lp64-tbb",
        feature = "mkl-sdl",
    ))]
    pub use crate::cblas::cblas_level_two_mkl_64::*;

    #[cfg(any(docsrs, rivet_blas_openblas, rivet_blas_flexiblas))]
    pub use crate::cblas::cblas_level_one_openblas::*;
    #[cfg(any(docsrs, rivet_blas_openblas, rivet_blas_flexiblas))]
    pub use crate::cblas::cblas_level_three_openblas::*;
}
