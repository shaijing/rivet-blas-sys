use super::config::{Abi, BuildConfig, LinkMode, MklThreading};
use super::pkg_config_link::emit_static_pkg_config_metadata;

pub(super) fn mkl_pkg_config_name(config: BuildConfig) -> &'static str {
    if config.mkl_threading == MklThreading::Sdl {
        return "mkl-sdl";
    }

    match (config.link, config.abi, config.mkl_threading) {
        (LinkMode::Dynamic, Abi::Ilp64, MklThreading::Gomp) => "mkl-dynamic-ilp64-gomp",
        (LinkMode::Dynamic, Abi::Ilp64, MklThreading::Iomp) => "mkl-dynamic-ilp64-iomp",
        (LinkMode::Dynamic, Abi::Ilp64, MklThreading::Seq) => "mkl-dynamic-ilp64-seq",
        (LinkMode::Dynamic, Abi::Ilp64, MklThreading::Tbb) => "mkl-dynamic-ilp64-tbb",
        (LinkMode::Dynamic, Abi::Lp64, MklThreading::Gomp) => "mkl-dynamic-lp64-gomp",
        (LinkMode::Dynamic, Abi::Lp64, MklThreading::Iomp) => "mkl-dynamic-lp64-iomp",
        (LinkMode::Dynamic, Abi::Lp64, MklThreading::Seq) => "mkl-dynamic-lp64-seq",
        (LinkMode::Dynamic, Abi::Lp64, MklThreading::Tbb) => "mkl-dynamic-lp64-tbb",
        (LinkMode::Static, Abi::Ilp64, MklThreading::Gomp) => "mkl-static-ilp64-gomp",
        (LinkMode::Static, Abi::Ilp64, MklThreading::Iomp) => "mkl-static-ilp64-iomp",
        (LinkMode::Static, Abi::Ilp64, MklThreading::Seq) => "mkl-static-ilp64-seq",
        (LinkMode::Static, Abi::Ilp64, MklThreading::Tbb) => "mkl-static-ilp64-tbb",
        (LinkMode::Static, Abi::Lp64, MklThreading::Gomp) => "mkl-static-lp64-gomp",
        (LinkMode::Static, Abi::Lp64, MklThreading::Iomp) => "mkl-static-lp64-iomp",
        (LinkMode::Static, Abi::Lp64, MklThreading::Seq) => "mkl-static-lp64-seq",
        (LinkMode::Static, Abi::Lp64, MklThreading::Tbb) => "mkl-static-lp64-tbb",
        _ => panic!("invalid Intel MKL configuration"),
    }
}

pub(super) fn probe_mkl_pkg_config(config: BuildConfig) -> bool {
    let package = mkl_pkg_config_name(config);
    let mut pkg_config = pkg_config::Config::new();
    pkg_config.statik(config.link == LinkMode::Static);
    let result = if config.link == LinkMode::Static {
        // Intel's static .pc files contain absolute .a paths. The pkg-config
        // crate otherwise turns those paths back into unqualified `-l` flags,
        // allowing the linker to choose a shared object. Emit the metadata
        // ourselves so MKL archives remain explicitly static.
        pkg_config
            .cargo_metadata(false)
            .probe(package)
            .map(|library| emit_static_pkg_config_metadata(&library, mkl_static_runtime(config)))
    } else {
        pkg_config
            .cargo_metadata(false)
            .probe(package)
            .map(|library| emit_dynamic_mkl_pkg_config_metadata(&library))
    };

    if result.is_ok() {
        println!("[info] pkg_config {} used for Intel MKL", package);
        true
    } else {
        false
    }
}

fn mkl_static_runtime(config: BuildConfig) -> &'static [&'static str] {
    match config.mkl_threading {
        MklThreading::Gomp => &["gomp"],
        MklThreading::Iomp => &["iomp5"],
        MklThreading::Seq | MklThreading::Tbb | MklThreading::Sdl | MklThreading::None => &[],
    }
}

fn emit_dynamic_mkl_pkg_config_metadata(library: &pkg_config::Library) {
    for path in &library.link_paths {
        println!("cargo:rustc-link-search=native={}", path.display());
    }

    // MKL's interface, threading, and core shared objects reference one
    // another. Keep all layers in the final DT_NEEDED list when the consumer
    // toolchain enables --as-needed by default.
    let mut link_arg = String::from("-Wl,--no-as-needed");
    for name in &library.libs {
        link_arg.push_str(", -l");
        link_arg.push_str(name);
    }
    link_arg.push_str(",--as-needed");
    println!("cargo:rustc-link-arg={}", link_arg.replace(", ", ","));

    for args in &library.ld_args {
        println!("cargo:rustc-link-arg=-Wl,{}", args.join(","));
    }
}
