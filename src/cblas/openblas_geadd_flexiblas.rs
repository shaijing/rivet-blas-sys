// FlexiBLAS 3.5 can forward its nine-argument GEADD to OpenBLAS 0.3.34's
// eleven-argument implementation. Dispatch AXPBY instead, even if the
// application changes the active backend after initialization.
use crate::cblas::{cblas_level_one_openblas::*, cblas_types::*};

macro_rules! geadd {
    ($name:ident, $axpby:ident, $scalar:ty, $buffer:ty, $element:ty) => {
        /// Computes `C := alpha * A + beta * C` for two `rows × cols` matrices.
        /// Uses the selected FlexiBLAS LP64 or ILP64 AXPBY once per row
        /// (row-major) or column (column-major), without transposition.
        ///
        /// # Safety
        /// For nonempty matrices, `a` and `c` must point to disjoint, readable
        /// matrices and `c` must be writable. Leading dimensions `lda` and
        /// `ldc` count elements between rows (at least `cols`) or columns
        /// (at least `rows`). All offsets must fit within the respective allocations.
        /// Complex elements are interleaved real/imaginary pairs. Complex scalar
        /// pointers must remain readable and must not overlap the output.
        pub unsafe extern "C" fn $name(
            layout: CBlasLayout,
            rows: CBlasInt,
            cols: CBlasInt,
            alpha: $scalar,
            a: *const $buffer,
            lda: CBlasInt,
            beta: $scalar,
            c: *mut $buffer,
            ldc: CBlasInt,
        ) {
            let (count, len) = match layout {
                CBlasLayout::CBlasRowMajor => (rows, cols),
                CBlasLayout::CBlasColMajor => (cols, rows),
            };
            if count <= 0 || len <= 0 || lda < len || ldc < len {
                return;
            }
            for i in 0..count as usize {
                // SAFETY: the caller provides each complete contiguous vector.
                // Offset in matrix elements, including both parts of complex values.
                unsafe {
                    let x = a.cast::<$element>().add(i * lda as usize);
                    let y = c.cast::<$element>().add(i * ldc as usize);
                    $axpby(len, alpha, x.cast(), 1, beta, y.cast(), 1);
                }
            }
        }
    };
}

geadd!(
    cblas_sgeadd,
    cblas_saxpby,
    CBlasFloat,
    CBlasFloat,
    CBlasFloat
);
geadd!(
    cblas_dgeadd,
    cblas_daxpby,
    CBlasDouble,
    CBlasDouble,
    CBlasDouble
);
geadd!(
    cblas_cgeadd,
    cblas_caxpby,
    *const CBlasVoid,
    CBlasVoid,
    [CBlasFloat; 2]
);
geadd!(
    cblas_zgeadd,
    cblas_zaxpby,
    *const CBlasVoid,
    CBlasVoid,
    [CBlasDouble; 2]
);
