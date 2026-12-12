use rivet_blas_sys::cblas::prelude::*;

#[inline(always)]
pub fn sdot(x: &[f32], incx: i64, y: &[f32], incy: i64) -> f32 {
    unsafe {
        cblas_sdot(
            x.len() as CBlasInt,
            x.as_ptr(),
            incx as CBlasInt,
            y.as_ptr(),
            incy as CBlasInt,
        )
    }
}

#[inline(always)]
pub fn ddot(x: &[f64], incx: i64, y: &[f64], incy: i64) -> f64 {
    unsafe {
        cblas_ddot(
            x.len() as CBlasInt,
            x.as_ptr(),
            incx as CBlasInt,
            y.as_ptr(),
            incy as CBlasInt,
        )
    }
}

// cargo run --release --example mat_blas
// For Intel MKL: cargo run --release --no-default-features -F mkl-dynamic-ilp64-seq --example mat_blas
fn main() {
    const SIZE: usize = 4;
    let a = [1.0; SIZE * SIZE];
    let b = [2.0; SIZE * SIZE];
    let mut c = [0.0; SIZE * SIZE];
    let n = SIZE as CBlasInt;
    // SAFETY: All three arrays are disjoint, dense row-major n × n matrices.
    unsafe {
        cblas_dgemm(
            CBlasLayout::CBlasRowMajor,
            CBlasTranspose::CBlasNoTrans,
            CBlasTranspose::CBlasNoTrans,
            n,
            n,
            n,
            1.0,
            a.as_ptr(),
            n,
            b.as_ptr(),
            n,
            1.0,
            c.as_mut_ptr(),
            n,
        );
    }
    assert_eq!(c, [8.0; SIZE * SIZE]);
    println!("{c:?}");
}
