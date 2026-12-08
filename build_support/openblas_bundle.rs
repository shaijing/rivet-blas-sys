use std::env;
use std::fs;
use std::path::Path;
use std::process::{Command, Output};

const VERSION: &str = "0.3.34";
const SOURCE_SHA256: &str = "cd7e129868320cc2d033afa920e31202dfe0b8066a5b66661900ccc0f197dfed";
const LIBRARY: &str = "rivet_openblas";

fn run(command: &mut Command) -> Output {
    let output = command
        .output()
        .unwrap_or_else(|error| panic!("could not run {command:?}: {error}"));
    assert!(
        output.status.success(),
        "{command:?} failed ({}):\n{}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    output
}

pub(super) fn build() {
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap();
    let msvc = target_env == "msvc";
    assert!(
        env::var("HOST").unwrap() == env::var("TARGET").unwrap()
            && matches!(arch.as_str(), "x86_64" | "aarch64")
            && (matches!(os.as_str(), "linux" | "macos") || (os == "windows" && msvc)),
        "`openblas-static-lp64-bundle` supports native x86_64/aarch64 builds on Linux, macOS and Windows MSVC",
    );

    let root = Path::new(&env::var_os("OUT_DIR").unwrap()).join(format!("openblas-{VERSION}"));
    let install = root.join("install");
    let lib_dir = install.join("lib");
    let archive = lib_dir.join(if msvc {
        format!("{LIBRARY}.lib")
    } else {
        format!("lib{LIBRARY}.a")
    });
    let header = install.join("include/openblas/cblas.h");
    let complete = root.join("complete");
    if !complete.is_file() || !archive.is_file() || !header.is_file() {
        if root.exists() {
            fs::remove_dir_all(&root).expect("could not clean incomplete OpenBLAS build");
        }
        fs::create_dir_all(&root).expect("could not create bundled OpenBLAS build directory");
        install_openblas(&root, &install, &arch);
        assert!(archive.is_file(), "missing OpenBLAS archive {archive:?}");
        assert!(header.is_file(), "missing OpenBLAS header {header:?}");
        fs::write(complete, "").expect("could not mark OpenBLAS build complete");
    }

    let source = fs::read_to_string(&header).expect("could not read bundled OpenBLAS header");
    let abi = super::openblas::header_abi(&source).unwrap_or_else(|error| {
        panic!("cannot detect OpenBLAS GEADD ABI from {header:?}: {error}")
    });
    super::openblas_system::emit_geadd_abi(abi, &header.display().to_string());
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=static={LIBRARY}");
    if os == "linux" {
        println!("cargo:rustc-link-lib=m");
        println!("cargo:rustc-link-lib=pthread");
    }
}

fn install_openblas(root: &Path, install: &Path, arch: &str) {
    let name = format!("OpenBLAS-{VERSION}");
    let tarball = root.join(format!("{name}.tar.gz"));
    let url = format!(
        "https://github.com/OpenMathLib/OpenBLAS/releases/download/v{VERSION}/{name}.tar.gz"
    );
    run(Command::new("curl")
        .args([
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--retry",
            "3",
            "--output",
        ])
        .arg(&tarball)
        .arg(url));
    let checksum = run(Command::new("cmake")
        .args(["-E", "sha256sum"])
        .arg(&tarball));
    assert_eq!(
        String::from_utf8_lossy(&checksum.stdout)
            .split_whitespace()
            .next(),
        Some(SOURCE_SHA256),
        "SHA-256 mismatch for bundled OpenBLAS source",
    );
    run(Command::new("cmake")
        .args(["-E", "tar", "xf"])
        .arg(tarball)
        .current_dir(root));

    let build = root.join("build");
    run(Command::new("cmake")
        .arg("-S")
        .arg(root.join(name))
        .arg("-B")
        .arg(&build)
        .args([
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
            "-DCMAKE_INSTALL_LIBDIR=lib",
            "-DCMAKE_INSTALL_INCLUDEDIR=include",
            "-DBUILD_STATIC_LIBS=ON",
            "-DBUILD_SHARED_LIBS=OFF",
            "-DBUILD_WITHOUT_LAPACK=ON",
            "-DBUILD_TESTING=OFF",
            "-DNOFORTRAN=ON",
            "-DINTERFACE64=OFF",
            "-DUSE_OPENMP=OFF",
            "-DLIBNAMEPREFIX=rivet_",
        ])
        .arg(if arch == "x86_64" {
            "-DDYNAMIC_ARCH=ON"
        } else {
            "-DDYNAMIC_ARCH=OFF"
        }));
    let jobs = env::var("NUM_JOBS").unwrap_or_else(|_| "1".to_owned());
    run(Command::new("cmake").arg("--build").arg(&build).args([
        "--config",
        "Release",
        "--target",
        "rivet_openblas_static",
        "--parallel",
        &jobs,
    ]));
    run(Command::new("cmake")
        .arg("--install")
        .arg(build)
        .args(["--config", "Release", "--prefix"])
        .arg(install));
}
