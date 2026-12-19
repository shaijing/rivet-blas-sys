use std::env;

pub(super) fn feature_enabled(feature: &str) -> bool {
    let env_feature = feature.to_uppercase().replace('-', "_");
    env::var(format!("CARGO_FEATURE_{env_feature}")).is_ok()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Backend {
    Openblas(OpenblasThreading),
    Flexiblas,
    IntelMkl,
    Netlib,
    Accelerate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Abi {
    Ilp64,
    Lp64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LinkMode {
    Dynamic,
    Static,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MklThreading {
    Gomp,
    Iomp,
    Seq,
    Tbb,
    Sdl,
    None,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct BuildConfig {
    pub(super) backend: Backend,
    pub(super) abi: Abi,
    pub(super) link: LinkMode,
    pub(super) mkl_threading: MklThreading,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OpenblasThreading {
    System,
    Pthread,
    Openmp,
}

const fn openblas(abi: Abi, link: LinkMode, threading: OpenblasThreading) -> BuildConfig {
    BuildConfig {
        backend: Backend::Openblas(threading),
        abi,
        link,
        mkl_threading: MklThreading::None,
    }
}

const CONFIGS: &[(&str, BuildConfig)] = &[
    (
        "openblas-dynamic-ilp64",
        openblas(Abi::Ilp64, LinkMode::Dynamic, OpenblasThreading::System),
    ),
    (
        "openblas-dynamic-lp64",
        openblas(Abi::Lp64, LinkMode::Dynamic, OpenblasThreading::System),
    ),
    (
        "openblas-static-ilp64",
        openblas(Abi::Ilp64, LinkMode::Static, OpenblasThreading::System),
    ),
    (
        "openblas-static-lp64",
        openblas(Abi::Lp64, LinkMode::Static, OpenblasThreading::System),
    ),
    (
        "openblas-dynamic-ilp64-pthread",
        openblas(Abi::Ilp64, LinkMode::Dynamic, OpenblasThreading::Pthread),
    ),
    (
        "openblas-dynamic-lp64-pthread",
        openblas(Abi::Lp64, LinkMode::Dynamic, OpenblasThreading::Pthread),
    ),
    (
        "openblas-static-ilp64-pthread",
        openblas(Abi::Ilp64, LinkMode::Static, OpenblasThreading::Pthread),
    ),
    (
        "openblas-static-lp64-pthread",
        openblas(Abi::Lp64, LinkMode::Static, OpenblasThreading::Pthread),
    ),
    (
        "openblas-dynamic-ilp64-openmp",
        openblas(Abi::Ilp64, LinkMode::Dynamic, OpenblasThreading::Openmp),
    ),
    (
        "openblas-dynamic-lp64-openmp",
        openblas(Abi::Lp64, LinkMode::Dynamic, OpenblasThreading::Openmp),
    ),
    (
        "openblas-static-ilp64-openmp",
        openblas(Abi::Ilp64, LinkMode::Static, OpenblasThreading::Openmp),
    ),
    (
        "openblas-static-lp64-openmp",
        openblas(Abi::Lp64, LinkMode::Static, OpenblasThreading::Openmp),
    ),
    (
        "flexiblas-dynamic-ilp64",
        BuildConfig {
            backend: Backend::Flexiblas,
            abi: Abi::Ilp64,
            link: LinkMode::Dynamic,
            mkl_threading: MklThreading::None,
        },
    ),
    (
        "flexiblas-dynamic-lp64",
        BuildConfig {
            backend: Backend::Flexiblas,
            abi: Abi::Lp64,
            link: LinkMode::Dynamic,
            mkl_threading: MklThreading::None,
        },
    ),
    (
        "mkl-dynamic-ilp64-gomp",
        BuildConfig {
            backend: Backend::IntelMkl,
            abi: Abi::Ilp64,
            link: LinkMode::Dynamic,
            mkl_threading: MklThreading::Gomp,
        },
    ),
    (
        "mkl-dynamic-ilp64-iomp",
        BuildConfig {
            backend: Backend::IntelMkl,
            abi: Abi::Ilp64,
            link: LinkMode::Dynamic,
            mkl_threading: MklThreading::Iomp,
        },
    ),
    (
        "mkl-dynamic-ilp64-seq",
        BuildConfig {
            backend: Backend::IntelMkl,
            abi: Abi::Ilp64,
            link: LinkMode::Dynamic,
            mkl_threading: MklThreading::Seq,
        },
    ),
    (
        "mkl-dynamic-ilp64-tbb",
        BuildConfig {
            backend: Backend::IntelMkl,
            abi: Abi::Ilp64,
            link: LinkMode::Dynamic,
            mkl_threading: MklThreading::Tbb,
        },
    ),
    (
        "mkl-dynamic-lp64-gomp",
        BuildConfig {
            backend: Backend::IntelMkl,
            abi: Abi::Lp64,
            link: LinkMode::Dynamic,
            mkl_threading: MklThreading::Gomp,
        },
    ),
    (
        "mkl-dynamic-lp64-iomp",
        BuildConfig {
            backend: Backend::IntelMkl,
            abi: Abi::Lp64,
            link: LinkMode::Dynamic,
            mkl_threading: MklThreading::Iomp,
        },
    ),
    (
        "mkl-dynamic-lp64-seq",
        BuildConfig {
            backend: Backend::IntelMkl,
            abi: Abi::Lp64,
            link: LinkMode::Dynamic,
            mkl_threading: MklThreading::Seq,
        },
    ),
    (
        "mkl-dynamic-lp64-tbb",
        BuildConfig {
            backend: Backend::IntelMkl,
            abi: Abi::Lp64,
            link: LinkMode::Dynamic,
            mkl_threading: MklThreading::Tbb,
        },
    ),
    (
        "mkl-sdl",
        BuildConfig {
            backend: Backend::IntelMkl,
            abi: Abi::Lp64,
            link: LinkMode::Dynamic,
            mkl_threading: MklThreading::Sdl,
        },
    ),
    (
        "mkl-static-ilp64-gomp",
        BuildConfig {
            backend: Backend::IntelMkl,
            abi: Abi::Ilp64,
            link: LinkMode::Static,
            mkl_threading: MklThreading::Gomp,
        },
    ),
    (
        "mkl-static-ilp64-iomp",
        BuildConfig {
            backend: Backend::IntelMkl,
            abi: Abi::Ilp64,
            link: LinkMode::Static,
            mkl_threading: MklThreading::Iomp,
        },
    ),
    (
        "mkl-static-ilp64-seq",
        BuildConfig {
            backend: Backend::IntelMkl,
            abi: Abi::Ilp64,
            link: LinkMode::Static,
            mkl_threading: MklThreading::Seq,
        },
    ),
    (
        "mkl-static-ilp64-tbb",
        BuildConfig {
            backend: Backend::IntelMkl,
            abi: Abi::Ilp64,
            link: LinkMode::Static,
            mkl_threading: MklThreading::Tbb,
        },
    ),
    (
        "mkl-static-lp64-gomp",
        BuildConfig {
            backend: Backend::IntelMkl,
            abi: Abi::Lp64,
            link: LinkMode::Static,
            mkl_threading: MklThreading::Gomp,
        },
    ),
    (
        "mkl-static-lp64-iomp",
        BuildConfig {
            backend: Backend::IntelMkl,
            abi: Abi::Lp64,
            link: LinkMode::Static,
            mkl_threading: MklThreading::Iomp,
        },
    ),
    (
        "mkl-static-lp64-seq",
        BuildConfig {
            backend: Backend::IntelMkl,
            abi: Abi::Lp64,
            link: LinkMode::Static,
            mkl_threading: MklThreading::Seq,
        },
    ),
    (
        "mkl-static-lp64-tbb",
        BuildConfig {
            backend: Backend::IntelMkl,
            abi: Abi::Lp64,
            link: LinkMode::Static,
            mkl_threading: MklThreading::Tbb,
        },
    ),
    (
        "netlib-dynamic-lp64",
        BuildConfig {
            backend: Backend::Netlib,
            abi: Abi::Lp64,
            link: LinkMode::Dynamic,
            mkl_threading: MklThreading::None,
        },
    ),
    (
        "netlib-static-lp64",
        BuildConfig {
            backend: Backend::Netlib,
            abi: Abi::Lp64,
            link: LinkMode::Static,
            mkl_threading: MklThreading::None,
        },
    ),
    (
        "accelerate",
        BuildConfig {
            backend: Backend::Accelerate,
            abi: Abi::Lp64,
            link: LinkMode::Dynamic,
            mkl_threading: MklThreading::None,
        },
    ),
];

pub(super) fn selected_config() -> BuildConfig {
    let mut selected = CONFIGS
        .iter()
        .filter(|(feature, _)| feature_enabled(feature))
        .map(|(feature, config)| (*feature, *config));

    let Some((feature, config)) = selected.next() else {
        panic!("enable exactly one complete BLAS configuration feature");
    };
    if let Some((other, _)) = selected.next() {
        panic!("BLAS configuration features `{feature}` and `{other}` are mutually exclusive");
    }
    config
}

pub(super) fn emit_cfg_checks() {
    for cfg in [
        "rivet_blas_openblas",
        "rivet_blas_geadd_transpose",
        "rivet_blas_flexiblas",
        "rivet_blas_mkl",
        "rivet_blas_netlib",
        "rivet_blas_accelerate",
        "rivet_blas_ilp64",
        "rivet_blas_static",
        "rivet_blas_mkl_sdl",
    ] {
        println!("cargo:rustc-check-cfg=cfg({cfg})");
    }
}

pub(super) fn emit_internal_cfg(config: BuildConfig) {
    emit_cfg_checks();

    let backend_cfg = match config.backend {
        Backend::Openblas(_) => "rivet_blas_openblas",
        Backend::Flexiblas => "rivet_blas_flexiblas",
        Backend::IntelMkl => "rivet_blas_mkl",
        Backend::Netlib => "rivet_blas_netlib",
        Backend::Accelerate => "rivet_blas_accelerate",
    };
    println!("cargo:rustc-cfg={backend_cfg}");
    if config.abi == Abi::Ilp64 {
        println!("cargo:rustc-cfg=rivet_blas_ilp64");
    }
    if config.link == LinkMode::Static {
        println!("cargo:rustc-cfg=rivet_blas_static");
    }
    if config.mkl_threading == MklThreading::Sdl {
        println!("cargo:rustc-cfg=rivet_blas_mkl_sdl");
    }
}
