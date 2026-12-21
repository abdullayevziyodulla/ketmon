use std::path::Path;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_nnue)");
    println!("cargo:rerun-if-changed=nnue/ketmon.nnue");
    if Path::new("nnue/ketmon.nnue").exists() {
        println!("cargo:rustc-cfg=has_nnue");
    }
}
