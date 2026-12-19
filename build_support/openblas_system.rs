use super::config::{Abi, Backend, BuildConfig, LinkMode, OpenblasThreading};
use super::openblas;

pub(super) fn package_name(config: BuildConfig) -> &'static str {
    let Backend::Openblas(threading) = config.backend else {
        unreachable!()
    };
    if !cfg!(target_os = "linux") {
        return "openblas";
    }
    match (threading, config.abi) {
        (OpenblasThreading::System, Abi::Lp64) => "openblas",
        (OpenblasThreading::System, Abi::Ilp64) => "openblas64",
        (OpenblasThreading::Pthread, Abi::Lp64) => "openblasp",
        (OpenblasThreading::Pthread, Abi::Ilp64) => "openblasp64",
        (OpenblasThreading::Openmp, Abi::Lp64) => "openblaso",
        (OpenblasThreading::Openmp, Abi::Ilp64) => "openblaso64",
    }
}

// Metadata is queried without re-emitting linker directives. Never execute a target
// binary here: header/version detection also works for cross compilation.
pub(super) fn detect_openblas_geadd(config: BuildConfig) {
    let package = package_name(config);
    // Match build_system's preference for vcpkg on MSVC, even if an unrelated
    // pkg-config installation is also available.
    #[cfg(all(target_os = "windows", target_env = "msvc"))]
    if let Ok(library) = vcpkg::Config::new()
        .cargo_metadata(false)
        .find_package("openblas")
    {
        detect_geadd_metadata(library.include_paths, None);
        return;
    }
    let metadata = pkg_config::Config::new()
        .statik(config.link == LinkMode::Static)
        .cargo_metadata(false)
        .probe(package);
    let library =
        metadata.unwrap_or_else(|error| panic!("cannot detect OpenBLAS GEADD ABI: {error}"));
    detect_geadd_metadata(library.include_paths, Some(library.version));
}

fn detect_geadd_metadata(includes: Vec<std::path::PathBuf>, version: Option<String>) {
    for include in includes {
        for header in [include.join("cblas.h"), include.join("openblas/cblas.h")] {
            println!("cargo:rerun-if-changed={}", header.display());
            if let Ok(source) = std::fs::read_to_string(&header) {
                let abi = openblas::header_abi(&source).unwrap_or_else(|error| {
                    panic!(
                        "cannot detect OpenBLAS GEADD ABI from {}: {error}",
                        header.display()
                    )
                });
                emit_geadd_abi(abi, &header.display().to_string());
                return;
            }
        }
    }
    let version = version.expect("OpenBLAS headers are required when using vcpkg");
    let abi = openblas::version_abi(&version).unwrap_or_else(|error| panic!("{error}"));
    emit_geadd_abi(
        abi,
        &format!("pkg-config version {version} (no readable CBLAS header)"),
    );
}

pub(super) fn emit_geadd_abi(abi: openblas::GeaddAbi, source: &str) {
    if abi == openblas::GeaddAbi::Transpose {
        println!("cargo:rustc-cfg=rivet_blas_geadd_transpose");
    }
    println!("[info] OpenBLAS GEADD ABI: {abi:?}, detected from {source}");
}
