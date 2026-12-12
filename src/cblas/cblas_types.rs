use crate::blas_types;

/// Integer for ordinary CBLAS entry points, selected by the LP64 or ILP64 ABI.
pub type CBlasInt = blas_types::BlasInt;
/// Return/index type used by CBLAS (`size_t` for the ordinary MKL API).
pub type CBlasIndex = blas_types::BlasIndex;
pub type CBlasFloat = blas_types::BlasFloat;
pub type CBlasDouble = blas_types::BlasDouble;
pub type CBlasF16 = blas_types::BlasF16;
pub type CBlasVoid = core::ffi::c_void;

/// Integer types used by Intel MKL's explicit `*_64` CBLAS interface.
///
/// These aliases are intentionally independent of the selected configuration's
/// ABI: MKL's suffixed interface always uses `MKL_INT64` and `MKL_UINT64`.
pub type MklCBlasInt64 = ::std::os::raw::c_longlong;
pub type MklCBlasIndex64 = ::std::os::raw::c_ulonglong;

#[repr(C)]
#[derive(Copy, Clone)]
pub enum CBlasLayout {
    CBlasRowMajor = 101,
    CBlasColMajor = 102,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub enum CBlasTranspose {
    CBlasNoTrans = 111,
    CBlasTrans = 112,
    CBlasConjTrans = 113,
    /// FlexiBLAS/OpenBLAS extension for conjugating without transposing.
    CBlasConjNoTrans = 114,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub enum CBlasUplo {
    CblasUpper = 121,
    CblasLower = 122,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub enum CBlasDiag {
    CblasNonUnit = 131,
    CblasUnit = 132,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub enum CBlasSide {
    CblasLeft = 141,
    CblasRight = 142,
}
