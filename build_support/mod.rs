mod config;
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod mkl;
mod openblas;
#[cfg(feature = "openblas-static-lp64-bundle")]
mod openblas_bundle;
mod openblas_system;
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod pkg_config_link;
mod system;

use std::env;

#[cfg(feature = "openblas-static-lp64-bundle")]
use config::feature_enabled;
use config::{Backend, emit_cfg_checks, emit_internal_cfg, selected_config};
use openblas_system::detect_openblas_geadd;
use system::build_system;

pub(crate) fn run() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build_support");
    println!("cargo:rerun-if-env-changed=DOCS_RS");
    // docs.rs renders all feature-gated APIs without linking a native backend.
    if env::var("DOCS_RS").is_ok() {
        emit_cfg_checks();
        return;
    }

    println!("cargo:rustc-check-cfg=cfg(docsrs)");
    emit_cfg_checks();

    let config = selected_config();
    if !cfg!(target_os = "linux")
        && matches!(config.backend, Backend::Openblas(model) if model != config::OpenblasThreading::System)
    {
        panic!("explicit OpenBLAS threading profiles require Linux");
    }
    if config.backend == Backend::Accelerate && !cfg!(target_os = "macos") {
        panic!("the `accelerate` configuration is only supported on macOS");
    }
    if config.backend == Backend::Flexiblas && !cfg!(target_os = "linux") {
        panic!("FlexiBLAS configurations are only supported on Linux");
    }
    if config.backend == Backend::IntelMkl && !cfg!(any(target_os = "windows", target_os = "linux"))
    {
        panic!("Intel MKL configurations are only supported on Windows and Linux");
    }
    if cfg!(feature = "lapacke") {
        match config.backend {
            Backend::Accelerate => panic!("Accelerate does not provide LAPACKE"),
            Backend::Openblas(_) if cfg!(feature = "openblas-static-lp64-bundle") => {
                panic!("bundled OpenBLAS excludes LAPACK; use a system OpenBLAS with LAPACKE")
            }
            Backend::Netlib => {
                // Link the LAPACKE front end before its LAPACK and BLAS dependencies.
                for package in ["lapacke", "lapack"] {
                    pkg_config::Config::new()
                        .statik(config.link == config::LinkMode::Static)
                        .probe(package)
                        .unwrap_or_else(|err| {
                            panic!("Netlib LAPACKE requires {package}.pc: {err}")
                        });
                }
            }
            // Linux OpenBLAS may need a separate LAPACKE front end.
            #[cfg(target_os = "linux")]
            Backend::Openblas(_) => openblas_system::link_lapacke(config),
            _ => {}
        }
    }
    emit_internal_cfg(config);

    #[cfg(feature = "openblas-static-lp64-bundle")]
    if feature_enabled("openblas-static-lp64-bundle") {
        openblas_bundle::build();
        return;
    }

    // The compiler picks the correct build_system() version based on the target OS.
    build_system(config);
    if matches!(config.backend, Backend::Openblas(_)) {
        detect_openblas_geadd(config);
    }
}
