fn main() {
    println!("cargo:rustc-link-arg=-Wl,--no-as-needed");
    println!("cargo:rustc-link-arg=-l:libopus.so.0");
    println!("cargo:rerun-if-changed=build.rs");
}
