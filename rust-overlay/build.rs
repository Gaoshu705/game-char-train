fn main() {
    // Optional local VS 2022 14.44 import library for older MSVC installations.
    let lib = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/msvc/msvcprt.lib");
    println!("cargo:rerun-if-changed=target/msvc");
    if lib.is_file() {
        println!("cargo:rustc-link-arg={}", lib.display());
    }
}
