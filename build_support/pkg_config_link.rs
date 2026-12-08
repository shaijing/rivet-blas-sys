use std::path::Path;

fn static_archive_exists(library: &pkg_config::Library, name: &str) -> bool {
    let archive_names = [format!("lib{name}.a"), format!("{name}.lib")];

    if library.link_files.iter().any(|path| {
        path.file_name()
            .and_then(|file| file.to_str())
            .is_some_and(|file| archive_names.iter().any(|name| name == file))
    }) {
        return true;
    }

    if library
        .link_paths
        .iter()
        .any(|path| archive_names.iter().any(|name| path.join(name).is_file()))
    {
        return true;
    }

    [
        Path::new("/usr/lib64"),
        Path::new("/lib64"),
        Path::new("/usr/lib"),
        Path::new("/lib"),
    ]
    .iter()
    .any(|path| archive_names.iter().any(|name| path.join(name).is_file()))
}

pub(super) fn emit_static_pkg_config_metadata(library: &pkg_config::Library, static_libs: &[&str]) {
    for path in &library.link_paths {
        println!("cargo:rustc-link-search=native={}", path.display());
    }

    for path in &library.link_files {
        if let Some(parent) = path.parent() {
            println!("cargo:rustc-link-search=native={}", parent.display());
        }
        let Some(file_name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if let Some(name) = file_name
            .strip_prefix("lib")
            .and_then(|name| name.strip_suffix(".a"))
        {
            println!("cargo:rustc-link-lib=static={name}");
        }
    }

    // System libraries remain dynamic; iomp5 is static when the compiler
    // runtime archive is available in oneAPI's pkg-config search path.
    for name in &library.libs {
        let link_kind =
            if static_libs.contains(&name.as_str()) && static_archive_exists(library, name) {
                "static"
            } else {
                "dylib"
            };
        println!("cargo:rustc-link-lib={link_kind}={name}");
    }

    for args in &library.ld_args {
        println!("cargo:rustc-link-arg=-Wl,{}", args.join(","));
    }
}

#[cfg(target_os = "linux")]
pub(super) fn probe_static_pkg_config(package: &str) {
    let library = pkg_config::Config::new()
        .statik(true)
        .cargo_metadata(false)
        .probe(package)
        .unwrap_or_else(|error| panic!("{package} static pkg-config probe failed: {error}"));

    if !static_archive_exists(&library, package) {
        panic!("{package} pkg-config profile does not provide a static archive");
    }

    emit_static_pkg_config_metadata(&library, &[package]);
}
