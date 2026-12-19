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

// Inspect target files without executing target code. The same LAPACKE symbol
// names are used for both integer widths, so never mix their pkg-config profiles.
#[cfg(target_os = "linux")]
pub(super) fn link_lapacke(config: BuildConfig) {
    let package = package_name(config);
    let (kind, extension) = match config.link {
        LinkMode::Static => ("static", "a"),
        LinkMode::Dynamic => ("dylib", "so"),
    };
    let probe = |name: &str| {
        pkg_config::Config::new()
            .cargo_metadata(false)
            .statik(config.link == LinkMode::Static)
            .probe(name)
    };
    let openblas = probe(package).unwrap_or_else(|err| panic!("cannot find {package}: {err}"));
    let name = openblas
        .libs
        .iter()
        .find(|lib| lib.starts_with("openblas"))
        .unwrap_or_else(|| panic!("{package}.pc must link OpenBLAS"));
    let library = find_library(&openblas, name, extension);
    if exports_lapacke(&library) {
        return;
    }

    let frontend = match config.abi {
        Abi::Lp64 => "lapacke",
        Abi::Ilp64 => "lapacke64",
    };
    let lapacke = probe(frontend).unwrap_or_else(|err| {
        panic!("{} lacks LAPACKE_dgesv. Install a matching {frontend} development package (Ubuntu: lib{frontend}-dev) or set PKG_CONFIG_PATH: {err}", library.display())
    });
    assert!(
        lapacke.libs.iter().any(|lib| lib == frontend)
            && !lapacke.libs.iter().any(|lib| lib.starts_with("flexiblas")),
        "{frontend}.pc must provide standalone lib{frontend} without FlexiBLAS"
    );
    let path = find_library(&lapacke, frontend, extension);
    assert!(
        exports_lapacke(&path),
        "{} lacks LAPACKE_dgesv",
        path.display()
    );

    // Only add the C front end. OpenBLAS supplies LAPACK and BLAS, including
    // for static builds where lapacke.pc may request a different provider.
    // The front end can live in a system directory with another OpenBLAS.
    for file in [&library, &path] {
        println!(
            "cargo:rustc-link-search=native={}",
            file.parent().unwrap().display()
        );
    }
    println!("cargo:rustc-link-lib={kind}={frontend}");
}

#[cfg(target_os = "linux")]
fn find_library(metadata: &pkg_config::Library, name: &str, extension: &str) -> std::path::PathBuf {
    let file = format!("lib{name}.{extension}");
    metadata
        .link_paths
        .iter()
        .map(|dir| dir.join(&file))
        .find(|path| path.is_file())
        .unwrap_or_else(|| {
            panic!(
                "cannot find {file} in pkg-config paths {:?}",
                metadata.link_paths
            )
        })
}

#[cfg(target_os = "linux")]
fn exports_lapacke(path: &std::path::Path) -> bool {
    println!("cargo:rerun-if-changed={}", path.display());
    let mut nm = std::process::Command::new("nm");
    if path.extension().is_some_and(|ext| ext == "so") {
        nm.arg("-D");
    }
    let output = nm
        .args(["-g", "--defined-only"])
        .arg(path)
        .output()
        .expect("install binutils to inspect OpenBLAS and LAPACKE symbols with nm");
    assert!(
        output.status.success(),
        "cannot inspect {}: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).lines().any(|line| {
        line.split_whitespace().last().is_some_and(|symbol| {
            symbol == "LAPACKE_dgesv" || symbol.starts_with("LAPACKE_dgesv@@")
        })
    })
}
