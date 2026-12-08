#[cfg(all(target_os = "windows", target_env = "msvc"))]
use std::env;

#[cfg(target_os = "linux")]
use super::config::Abi;
use super::config::BuildConfig;
#[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
use super::config::{Backend, LinkMode};
#[cfg(any(target_os = "linux", target_os = "windows"))]
use super::mkl::{mkl_pkg_config_name, probe_mkl_pkg_config};
#[cfg(target_os = "linux")]
use super::pkg_config_link::probe_static_pkg_config;

// --- Windows Platform Logic ---
#[cfg(target_os = "windows")]
pub(super) fn build_system(config: BuildConfig) {
    #[cfg(target_env = "msvc")]
    {
        if config.backend == Backend::IntelMkl {
            if !probe_mkl_pkg_config(config) {
                panic!(
                    "Intel MKL pkg-config profile `{}` not found; configure PKG_CONFIG_PATH",
                    mkl_pkg_config_name(config)
                );
            }
            println!("[info] intel-mkl used (msvc via pkg-config)");
        } else if config.backend == Backend::Openblas {
            if config.link == LinkMode::Static {
                vcpkg::Config::new()
                    .find_package("openblas")
                    .expect("openblas not found via vcpkg for static linking");
            } else {
                unsafe { env::set_var("VCPKGRS_DYNAMIC", "1") };
                if vcpkg::find_package("openblas").is_ok() {
                    println!("[info] vcpkg openblas used");
                } else if pkg_config::Config::new()
                    .statik(false)
                    .probe("openblas")
                    .is_ok()
                {
                    println!("[info] pkg_config openblas used");
                } else {
                    panic!("OpenBLAS not found via vcpkg or pkg-config");
                }
            }
        } else if config.backend == Backend::Netlib {
            if pkg_config::Config::new()
                .statik(config.link == LinkMode::Static)
                .probe("blas")
                .is_ok()
            {
                println!("[info] pkg_config netlib blas used");
            } else {
                panic!("Netlib BLAS not found via pkg-config");
            }
        }
    }

    #[cfg(target_env = "gnu")]
    {
        if config.backend == Backend::IntelMkl {
            if !probe_mkl_pkg_config(config) {
                panic!(
                    "Intel MKL pkg-config profile `{}` not found; configure PKG_CONFIG_PATH",
                    mkl_pkg_config_name(config)
                );
            }
            println!("[info] intel-mkl used (windows gnu via pkg-config)");
        } else if config.backend == Backend::Openblas {
            if pkg_config::Config::new()
                .statik(config.link == LinkMode::Static)
                .probe("openblas")
                .is_ok()
            {
                println!("[info] pkg_config openblas used (windows gnu)");
            } else {
                panic!("OpenBLAS not found via pkg-config (windows gnu)");
            }
        } else if config.backend == Backend::Netlib {
            if pkg_config::Config::new()
                .statik(config.link == LinkMode::Static)
                .probe("blas")
                .is_ok()
            {
                println!("[info] pkg_config netlib blas used (windows gnu)");
            } else {
                panic!("Netlib BLAS not found via pkg-config (windows gnu)");
            }
        }
    }
}

// --- Linux Platform Logic ---
#[cfg(target_os = "linux")]
pub(super) fn build_system(config: BuildConfig) {
    if config.backend == Backend::IntelMkl {
        if !probe_mkl_pkg_config(config) {
            panic!(
                "Intel MKL pkg-config profile `{}` not found; configure PKG_CONFIG_PATH",
                mkl_pkg_config_name(config)
            );
        }
        println!("[info] intel-mkl used (linux)");
    } else if config.backend == Backend::Flexiblas {
        let flexiblas_pkg = if config.abi == Abi::Ilp64 {
            "flexiblas64"
        } else {
            "flexiblas"
        };
        pkg_config::Config::new()
            .statik(false)
            .probe(flexiblas_pkg)
            .expect("FlexiBLAS not found via pkg-config");
        println!("[info] pkg_config {} used", flexiblas_pkg);
    } else if config.backend == Backend::Openblas {
        let blas_pkg = if config.abi == Abi::Ilp64 {
            "openblas64"
        } else {
            "openblas"
        };
        if config.link == LinkMode::Static {
            probe_static_pkg_config(blas_pkg);
            println!("[info] pkg_config openblas static used");
        } else {
            if pkg_config::Config::new()
                .statik(false)
                .probe(blas_pkg)
                .is_ok()
            {
                println!("[info] pkg_config {} used", blas_pkg);
            } else {
                panic!("Error: Could not find {} via pkg-config.", blas_pkg);
            }
        }
    } else if config.backend == Backend::Netlib {
        if pkg_config::Config::new()
            .statik(config.link == LinkMode::Static)
            .probe("blas")
            .is_ok()
        {
            println!("[info] pkg_config netlib blas used");
        } else {
            panic!("Error: Could not find netlib BLAS via pkg-config.");
        }
    }
}

// --- macOS Platform Logic ---
#[cfg(target_os = "macos")]
pub(super) fn build_system(config: BuildConfig) {
    if config.backend == Backend::Openblas {
        if config.link == LinkMode::Static {
            pkg_config::Config::new()
                .statik(true)
                .probe("openblas")
                .expect("openblas not found via pkg-config for static linking on macOS");
            println!("[info] pkg_config openblas static used (macos)");
        } else if pkg_config::Config::new()
            .statik(false)
            .probe("openblas")
            .is_ok()
        {
            println!("[info] pkg_config openblas used (macos)");
        } else {
            panic!("Error: Could not find OpenBLAS via pkg-config on macOS.");
        }
    } else if config.backend == Backend::Accelerate {
        println!("cargo:rustc-link-lib=framework=Accelerate");
        println!("[info] accelerate framework used (macos)");
    } else if config.backend == Backend::Netlib {
        if pkg_config::Config::new()
            .statik(config.link == LinkMode::Static)
            .probe("blas")
            .is_ok()
        {
            println!("[info] pkg_config netlib blas used (macos)");
        } else {
            panic!("Error: Could not find netlib BLAS via pkg-config on macOS.");
        }
    } else {
        // Default: link against macOS Accelerate framework (includes BLAS)
        println!("cargo:rustc-link-lib=framework=Accelerate");
        println!("[info] macos Accelerate framework used (default)");
    }
}

// --- Unsupported Platforms ---
#[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
pub(super) fn build_system(config: BuildConfig) {
    let _ = config;
    println!("cargo:warning=unsupported platform for BLAS linking");
}
