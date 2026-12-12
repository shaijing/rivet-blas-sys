use rivet_blas_sys::lapacke::*;

fn main() {
    // Solve 3x + y = 9, x + 2y = 8.
    let mut a = [3., 1., 1., 2.];
    let mut b = [9., 8.];
    let mut pivots = [0; 2];
    let info = unsafe {
        LAPACKE_dgesv(
            LAPACK_ROW_MAJOR,
            2,
            1,
            a.as_mut_ptr(),
            2,
            pivots.as_mut_ptr(),
            b.as_mut_ptr(),
            1,
        )
    };
    assert_eq!(info, 0);
    assert!((b[0] - 2.).abs() < 1e-12 && (b[1] - 3.).abs() < 1e-12);
    println!("x = {}, y = {}", b[0], b[1]);
}
