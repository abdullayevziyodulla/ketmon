use std::fs::File;
use std::io::Read;
use std::path::Path;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_nnue)");
    println!("cargo:rustc-check-cfg=cfg(nnue_h384)");
    println!("cargo:rustc-check-cfg=cfg(nnue_h512)");
    println!("cargo:rustc-check-cfg=cfg(nnue_h768)");
    println!("cargo:rustc-check-cfg=cfg(nnue_h1024)");
    println!("cargo:rustc-check-cfg=cfg(nnue_b8)");
    println!("cargo:rustc-check-cfg=cfg(nnue_kb8)");
    println!("cargo:rustc-check-cfg=cfg(nnue_kb16)");
    println!("cargo:rustc-check-cfg=cfg(nnue_qa181)");
    println!("cargo:rustc-check-cfg=cfg(nnue_qb64)");
    println!("cargo:rustc-check-cfg=cfg(nnue_pairwise)");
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
        magic == b"KTNNUE01" || magic == b"KTNNUE02" || magic == b"KTNNUE03" || magic == b"KTNNUE04",
        "Unknown ketmon.nnue magic: {:?}",
        magic
    );

    let hidden = u32::from_le_bytes([header[12], header[13], header[14], header[15]]);
    let qa = i32::from_le_bytes([header[16], header[17], header[18], header[19]]);
    let qb = i32::from_le_bytes([header[20], header[21], header[22], header[23]]);
    let out_buckets_raw = u16::from_le_bytes([header[28], header[29]]);
    let king_buckets_raw = u16::from_le_bytes([header[30], header[31]]);

    let out_buckets = if magic == b"KTNNUE01" || out_buckets_raw == 0 {
        1
    } else {
        out_buckets_raw
    };
    let king_buckets = if (magic == b"KTNNUE03" || magic == b"KTNNUE04") && king_buckets_raw > 0 {
        king_buckets_raw
    } else {
        1
    };

    println!("cargo:rustc-cfg=has_nnue");
    if magic == b"KTNNUE04" {
        println!("cargo:rustc-cfg=nnue_pairwise");
    }
    match qa {
        181 => println!("cargo:rustc-cfg=nnue_qa181"),
        255 => {}
        other => panic!("Unsupported ketmon.nnue QA={} (supported: 181, 255)", other),
    }
    match qb {
        64 => println!("cargo:rustc-cfg=nnue_qb64"),
        256 => {}
        other => panic!("Unsupported ketmon.nnue QB={} (supported: 64, 256)", other),
    }
    match hidden {
        256 => {}
        384 => println!("cargo:rustc-cfg=nnue_h384"),
        512 => println!("cargo:rustc-cfg=nnue_h512"),
        768 => println!("cargo:rustc-cfg=nnue_h768"),
        1024 => println!("cargo:rustc-cfg=nnue_h1024"),
        other => panic!(
            "Unsupported ketmon.nnue HIDDEN_SIZE={} (supported: 256, 384, 512, 768, 1024)",
            other
        ),
    }
    match out_buckets {
        1 => {}
        8 => println!("cargo:rustc-cfg=nnue_b8"),
        other => panic!(
            "Unsupported ketmon.nnue OUTPUT_BUCKETS={} (supported: 1, 8)",
            other
        ),
    }
    match king_buckets {
        1 => {}
        8 => println!("cargo:rustc-cfg=nnue_kb8"),
        16 => println!("cargo:rustc-cfg=nnue_kb16"),
        other => panic!(
            "Unsupported ketmon.nnue KING_BUCKETS={} (supported: 1, 8, 16)",
            other
        ),
    }
}
