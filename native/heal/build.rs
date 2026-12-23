fn main() {
    if std::env::var_os("CARGO_FEATURE_MODULE").is_some() {
        // Python's own symbols are found when Python loads the module.
        pyo3_build_config::add_extension_module_link_args();
    } else {
        pyo3_build_config::add_libpython_rpath_link_args(); // `cargo test` links with Python
    }
}
