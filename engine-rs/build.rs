use std::fs::File;
use std::io::Read;
use std::path::Path;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_nnue)");
    println!("cargo:rustc-check-cfg=cfg(nnue_h384)");
    println!("cargo:rustc-check-cfg=cfg(nnue_h512)");
    println!("cargo:rustc-check-cfg=cfg(nnue_b8)");
    println!("cargo:rerun-if-changed=nnue/ketmon.nnue");

    let path = Path::new("nnue/ketmon.nnue");
    if !path.exists() {
        return;
    }

    let mut f = File::open(path).expect("failed to open nnue/ketmon.nnue");
    let mut header = [0u8; 32];
    f.read_exact(&mut header)
        .expect("nnue/ketmon.nnue header too short (expected >= 32 bytes)");

    let magic = &header[0..8];
    assert!(
        magic == b"KTNNUE01" || magic == b"KTNNUE02",
        "Unknown ketmon.nnue magic: {:?}",
        magic
    );

    let hidden = u32::from_le_bytes([header[12], header[13], header[14], header[15]]);
    let buckets_raw = u32::from_le_bytes([header[28], header[29], header[30], header[31]]);
    let buckets = if magic == b"KTNNUE01" || buckets_raw == 0 {
        1
    } else {
        buckets_raw
    };

    println!("cargo:rustc-cfg=has_nnue");
    match hidden {
        256 => {}
        384 => println!("cargo:rustc-cfg=nnue_h384"),
        512 => println!("cargo:rustc-cfg=nnue_h512"),
        other => panic!("Unsupported ketmon.nnue HIDDEN_SIZE={} (supported: 256, 384, 512)", other),
    }
    match buckets {
        1 => {}
        8 => println!("cargo:rustc-cfg=nnue_b8"),
        other => panic!("Unsupported ketmon.nnue OUTPUT_BUCKETS={} (supported: 1, 8)", other),
    }
}
