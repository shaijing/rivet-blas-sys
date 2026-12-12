//! Compile the Rust signatures as C function pointer assignments against the
//! installed header. No LAPACKE symbols need to be linked for this audit.
#![cfg(all(feature = "lapacke", target_os = "linux"))]

use rivet_blas_sys::lapacke::*;
use std::{
    env,
    fmt::Write,
    io::Write as _,
    process::{Command, Stdio},
};

fn c_type(ty: &str) -> String {
    if let Some(pointed) = ty.strip_prefix("*const ") {
        return format!("const {}*", c_type(pointed));
    }
    if let Some(pointed) = ty.strip_prefix("*mut ") {
        return format!("{}*", c_type(pointed));
    }
    match ty {
        "LapackInt" => "lapack_int",
        "LapackLogical" => "lapack_logical",
        "LapackComplexFloat" => "lapack_complex_float",
        "LapackComplexDouble" => "lapack_complex_double",
        "LapackFloat" => "float",
        "LapackDouble" => "double",
        "LapackCInt" => "int",
        "LapackChar" => "char",
        "()" => "void",
        selector if selector.contains("Select") => {
            let (kind, count) = selector
                .strip_prefix("Lapack")
                .unwrap()
                .split_once("Select")
                .unwrap();
            return format!("LAPACK_{kind}_SELECT{count}");
        }
        _ => panic!("unknown type {ty}"),
    }
    .to_owned()
}

#[test]
#[ignore = "requires GCC or Clang and LAPACKE_INCLUDE_DIR"]
fn lapacke_header() {
    let mkl = cfg!(rivet_blas_mkl);
    let header = if mkl { "mkl_lapacke.h" } else { "lapacke.h" };
    let mut c = format!("#include <{header}>\n");
    for (name, size, align) in [
        ("int", size_of::<LapackCInt>(), align_of::<LapackCInt>()),
        ("char", size_of::<LapackChar>(), align_of::<LapackChar>()),
        ("float", size_of::<LapackFloat>(), align_of::<LapackFloat>()),
        (
            "double",
            size_of::<LapackDouble>(),
            align_of::<LapackDouble>(),
        ),
        (
            "lapack_int",
            size_of::<LapackInt>(),
            align_of::<LapackInt>(),
        ),
        (
            "lapack_logical",
            size_of::<LapackLogical>(),
            align_of::<LapackLogical>(),
        ),
        (
            "lapack_complex_float",
            size_of::<LapackComplexFloat>(),
            align_of::<LapackComplexFloat>(),
        ),
        (
            "lapack_complex_double",
            size_of::<LapackComplexDouble>(),
            align_of::<LapackComplexDouble>(),
        ),
    ] {
        writeln!(
            c,
            "_Static_assert(sizeof({name}) == {size} && _Alignof({name}) == {align}, \"{name}\");"
        )
        .unwrap();
    }
    for (kind, ty, arities) in [
        ("S", "float", [2, 3]),
        ("D", "double", [2, 3]),
        ("C", "lapack_complex_float", [1, 2]),
        ("Z", "lapack_complex_double", [1, 2]),
    ] {
        for count in arities {
            let args = vec![format!("const {ty}*"); count].join(",");
            writeln!(
                c,
                "lapack_logical (*select_{kind}{count})({args}) = (LAPACK_{kind}_SELECT{count})0;"
            )
            .unwrap();
        }
    }
    c.push_str("int (*get_flag)(void) = LAPACKE_get_nancheck;\nvoid (*set_flag)(int) = LAPACKE_set_nancheck;\n");
    let mut checked = 2;
    for decl in include_str!("../src/lapacke/generated.rs")
        .split("    fn LAPACKE_")
        .skip(1)
    {
        let (name, rest) = decl.split_once('(').unwrap();
        let (params, rest) = rest.split_once(") -> ").unwrap();
        let ret = c_type(rest.split_once(';').unwrap().0);
        // The reference header omits nine high-level definitions. MKL declares
        // those but omits the eight LASSQ variants.
        if (!mkl && (name == "ctrsyl3" || matches!(&name[1..], "gedmd" | "gedmdq")))
            || (mkl && matches!(&name[1..], "lassq" | "lassq_work"))
        {
            continue;
        }
        let args = params
            .split(',')
            .map(|param| {
                let (var, ty) = param.trim().split_once(": ").unwrap();
                let mut ty = c_type(ty);
                // oneMKL 2026.2 omits const on the TSQR input T.
                if mkl && name.contains("gtsqr_row") && var == "t" {
                    ty = ty.trim_start_matches("const ").to_owned();
                }
                ty
            })
            .collect::<Vec<_>>()
            .join(",");
        writeln!(c, "{ret} (*check_{name})({args}) = LAPACKE_{name};").unwrap();
        checked += 1;
    }
    assert_eq!(checked, if mkl { 2515 } else { 2514 });
    let mut cc = Command::new(env::var_os("CC").unwrap_or_else(|| "cc".into()));
    if size_of::<LapackInt>() == 8 {
        cc.arg(if mkl { "-DMKL_ILP64" } else { "-DLAPACK_ILP64" });
    }
    let mut child = cc
        .args(["-std=c11", "-Werror", "-fsyntax-only", "-xc", "-", "-I"])
        .arg(env::var_os("LAPACKE_INCLUDE_DIR").expect("set LAPACKE_INCLUDE_DIR"))
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(c.as_bytes()).unwrap();
    assert!(child.wait().unwrap().success());
}
