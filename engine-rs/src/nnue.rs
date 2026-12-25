// Pure-Rust Incremental Perspective NNUE Inference with Runtime-Dispatched AVX2/SSE2 SIMD:
// Supports:
//   - Gen 1 (`KTNNUE01`): (768 -> 256)x2 -> 1
//   - Gen 2 (`KTNNUE02`): (768 -> 384/512)x2 -> 8 output buckets
//   - Gen 3 (`KTNNUE03`): (768x8 King Buckets w/ Horizontal Mirroring -> 512/768/1024)x2 -> 8 output buckets + Finny Table
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::OnceLock;

use crate::board::Board;
use crate::types::*;

pub const BASE_INPUT_SIZE: usize = 768;

#[cfg(nnue_kb16)]
pub const KING_BUCKETS: usize = 16;
#[cfg(all(not(nnue_kb16), nnue_kb8))]
pub const KING_BUCKETS: usize = 8;
#[cfg(not(any(nnue_kb16, nnue_kb8)))]
pub const KING_BUCKETS: usize = 1;

pub const INPUT_SIZE: usize = BASE_INPUT_SIZE * KING_BUCKETS;

#[cfg(nnue_h1024)]
pub const HIDDEN_SIZE: usize = 1024;
#[cfg(all(not(nnue_h1024), nnue_h768))]
pub const HIDDEN_SIZE: usize = 768;
#[cfg(all(not(any(nnue_h1024, nnue_h768)), nnue_h512))]
pub const HIDDEN_SIZE: usize = 512;
#[cfg(all(not(any(nnue_h1024, nnue_h768, nnue_h512)), nnue_h384))]
pub const HIDDEN_SIZE: usize = 384;
#[cfg(not(any(nnue_h1024, nnue_h768, nnue_h512, nnue_h384)))]
pub const HIDDEN_SIZE: usize = 256;

#[cfg(nnue_b8)]
pub const OUTPUT_BUCKETS: usize = 8;
#[cfg(not(nnue_b8))]
pub const OUTPUT_BUCKETS: usize = 1;

#[cfg(nnue_pairwise)]
pub const PAIRWISE: bool = true;
#[cfg(not(nnue_pairwise))]
pub const PAIRWISE: bool = false;

pub const OUT_PER_SIDE: usize = if PAIRWISE { HIDDEN_SIZE / 2 } else { HIDDEN_SIZE };
pub const OUT_TOTAL: usize = OUT_PER_SIDE * 2;

#[cfg(nnue_qa181)]
pub const QA: i32 = 181;
#[cfg(not(nnue_qa181))]
pub const QA: i32 = 255;
#[cfg(nnue_qb64)]
pub const QB: i32 = 64;
#[cfg(not(nnue_qb64))]
pub const QB: i32 = 256;
pub const EVAL_SCALE: i32 = 220;
const HEADER_SIZE: usize = 32;
const EXPECTED_FILE_BYTES: usize = HEADER_SIZE
    + (INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + OUTPUT_BUCKETS * OUT_TOTAL) * 2
    + OUTPUT_BUCKETS * 4;

/// 8 horizontally-symmetric King Buckets (indexed by perspective-relative king square `0..63`):
///   0: castled corner (a1/b1/g1/h1)   1: c1/f1   2: uncastled center (d1/e1)
///   3: rank-2 wing (a2/b2/g2/h2)      4: rank-2 center (c2..f2)
///   5: ranks 3-4   6: ranks 5-6       7: ranks 7-8
pub const KING_BUCKET_MAP_8: [usize; 64] = [
    0, 0, 1, 2, 2, 1, 0, 0,
    3, 3, 4, 4, 4, 4, 3, 3,
    5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5,
    6, 6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 6, 6, 6, 6,
    7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7,
];

/// 16 horizontally-symmetric King Buckets (full per-square resolution on ranks 1-2,
/// wing/center splits on ranks 3, 4, 5-6, and 7-8).
pub const KING_BUCKET_MAP_16: [usize; 64] = [
     0,  1,  2,  3,  3,  2,  1,  0,
     4,  5,  6,  7,  7,  6,  5,  4,
     8,  8,  9,  9,  9,  9,  8,  8,
    10, 10, 11, 11, 11, 11, 10, 10,
    12, 12, 13, 13, 13, 13, 12, 12,
    12, 12, 13, 13, 13, 13, 12, 12,
    14, 14, 15, 15, 15, 15, 14, 14,
    14, 14, 15, 15, 15, 15, 14, 14,
];

#[cfg(nnue_kb16)]
pub const KING_BUCKET_MAP: [usize; 64] = KING_BUCKET_MAP_16;
#[cfg(not(nnue_kb16))]
pub const KING_BUCKET_MAP: [usize; 64] = KING_BUCKET_MAP_8;

// Cached CPU feature flag: 0 = uninit, 1 = no AVX2, 2 = AVX2 supported
static AVX2_FLAG: AtomicU8 = AtomicU8::new(0);

#[inline(always)]
pub fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let f = AVX2_FLAG.load(Ordering::Relaxed);
        if f != 0 {
            return f == 2;
        }
        let detected = std::arch::is_x86_feature_detected!("avx2");
        AVX2_FLAG.store(if detected { 2 } else { 1 }, Ordering::Relaxed);
        detected
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Returns `(king_bucket, mirror_xor)` where `mirror_xor` is `7` when perspective king is on files e..h, else `0`.
#[inline(always)]
pub const fn king_bucket_and_mirror(perspective: usize, ksq: usize) -> (usize, usize) {
    if KING_BUCKETS == 1 {
        (0, 0)
    } else {
        let rel_k = if perspective == WHITE { ksq } else { ksq ^ 56 };
        let mirror_xor = if (rel_k & 7) >= 4 { 7 } else { 0 };
        let bucket = KING_BUCKET_MAP[rel_k];
        (bucket, mirror_xor)
    }
}

/// Returns true if moving a king of `perspective` from `from` to `to` crosses a bucket or horizontal-mirror boundary.
#[inline(always)]
pub const fn needs_king_refresh(perspective: usize, from: usize, to: usize) -> bool {
    if KING_BUCKETS == 1 {
        false
    } else {
        let (b1, m1) = king_bucket_and_mirror(perspective, from);
        let (b2, m2) = king_bucket_and_mirror(perspective, to);
        b1 != b2 || m1 != m2
    }
}

/// Compact deferred accumulator delta for per-perspective lazy NNUE updates.
#[derive(Copy, Clone, Default)]
pub struct DirtyOp {
    pub dirty: [u8; 2], // per perspective: 0 = clean, 1 = sub_add, 2 = sub_sub_add, 3 = castle
    pub ksq: [u8; 2],   // king squares after the move (for bucket + mirror lookup during lazy apply)
    pub us: u8,
    pub moved_piece: u8,
    pub from: u8,
    pub to_piece: u8,
    pub to: u8,
    pub cap_color: u8,
    pub cap_piece: u8,
    pub cap_sq: u8,
    pub r_from: u8,
    pub r_to: u8,
}

impl DirtyOp {
    #[inline(always)]
    pub const fn clean() -> Self {
        DirtyOp {
            dirty: [0, 0],
            ksq: [0, 0],
            us: 0,
            moved_piece: 0,
            from: 0,
            to_piece: 0,
            to: 0,
            cap_color: 0,
            cap_piece: 0,
            cap_sq: 0,
            r_from: 0,
            r_to: 0,
        }
    }

    #[inline(always)]
    pub const fn sub_add(
        ksq: [u8; 2],
        us: usize,
        moved_piece: usize,
        from: usize,
        to_piece: usize,
        to: usize,
    ) -> Self {
        DirtyOp {
            dirty: [1, 1],
            ksq,
            us: us as u8,
            moved_piece: moved_piece as u8,
            from: from as u8,
            to_piece: to_piece as u8,
            to: to as u8,
            cap_color: 0,
            cap_piece: 0,
            cap_sq: 0,
            r_from: 0,
            r_to: 0,
        }
    }

    #[inline(always)]
    pub const fn sub_sub_add(
        ksq: [u8; 2],
        us: usize,
        moved_piece: usize,
        from: usize,
        to_piece: usize,
        to: usize,
        cap_color: usize,
        cap_piece: usize,
        cap_sq: usize,
    ) -> Self {
        DirtyOp {
            dirty: [2, 2],
            ksq,
            us: us as u8,
            moved_piece: moved_piece as u8,
            from: from as u8,
            to_piece: to_piece as u8,
            to: to as u8,
            cap_color: cap_color as u8,
            cap_piece: cap_piece as u8,
            cap_sq: cap_sq as u8,
            r_from: 0,
            r_to: 0,
        }
    }

    #[inline(always)]
    pub const fn castle(
        ksq: [u8; 2],
        us: usize,
        k_from: usize,
        k_to: usize,
        r_from: usize,
        r_to: usize,
    ) -> Self {
        DirtyOp {
            dirty: [3, 3],
            ksq,
            us: us as u8,
            moved_piece: KING as u8,
            from: k_from as u8,
            to_piece: KING as u8,
            to: k_to as u8,
            cap_color: 0,
            cap_piece: 0,
            cap_sq: 0,
            r_from: r_from as u8,
            r_to: r_to as u8,
        }
    }
}

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Accumulator {
    pub sides: [[i16; HIDDEN_SIZE]; 2],
}

impl Default for Accumulator {
    fn default() -> Self {
        Accumulator {
            sides: [[0i16; HIDDEN_SIZE]; 2],
        }
    }
}

/// Finny Table entry: caches a `(perspective, mirror_half, king_bucket)` accumulator and its exact bitboard snapshot
/// so king bucket/mirror refreshes only apply the few changed pieces instead of all 20-32 pieces.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct FinnyEntry {
    pub acc: [i16; HIDDEN_SIZE],
    pub bb: [[u64; 6]; 2],
    pub valid: bool,
}

impl Default for FinnyEntry {
    fn default() -> Self {
        FinnyEntry {
            acc: [0i16; HIDDEN_SIZE],
            bb: [[0u64; 6]; 2],
            valid: false,
        }
    }
}

#[derive(Clone)]
pub struct FinnyTable {
    // [perspective 0..2][mirror 0..2][king_bucket 0..KING_BUCKETS]
    pub entries: [[[FinnyEntry; KING_BUCKETS]; 2]; 2],
}

impl Default for FinnyTable {
    fn default() -> Self {
        FinnyTable {
            entries: [[[FinnyEntry::default(); KING_BUCKETS]; 2]; 2],
        }
    }
}

impl FinnyTable {
    pub fn clear(&mut self) {
        for p in 0..2 {
            for m in 0..2 {
                for b in 0..KING_BUCKETS {
                    self.entries[p][m][b].valid = false;
                }
            }
        }
    }
}

#[repr(C, align(32))]
pub struct Network {
    pub ft_weights: [[i16; HIDDEN_SIZE]; INPUT_SIZE],
    pub ft_bias: [i16; HIDDEN_SIZE],
    pub out_weights: [[i16; OUT_TOTAL]; OUTPUT_BUCKETS],
    pub out_bias: [i32; OUTPUT_BUCKETS],
    pub eval_scale: i32,
}

impl Network {
    pub fn from_bytes(bytes: &[u8]) -> Box<Self> {
        assert_eq!(
            bytes.len(),
            EXPECTED_FILE_BYTES,
            "Invalid ketmon.nnue size: got {} expected {} (hidden={}, buckets={}, kbuckets={}, pairwise={})",
            bytes.len(),
            EXPECTED_FILE_BYTES,
            HIDDEN_SIZE,
            OUTPUT_BUCKETS,
            KING_BUCKETS,
            PAIRWISE
        );
        let magic = &bytes[0..8];
        assert!(
            magic == b"KTNNUE01" || magic == b"KTNNUE02" || magic == b"KTNNUE03" || magic == b"KTNNUE04",
            "Invalid ketmon.nnue magic header"
        );

        let eval_scale = i32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);

        let read_i16 = |off: usize| -> i16 {
            i16::from_le_bytes([bytes[off], bytes[off + 1]])
        };
        let read_i32 = |off: usize| -> i32 {
            i32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };

        // Heap-allocate directly to avoid overflowing stack on large KTNNUE03 networks (~9.4 MB)
        let mut net: Box<Network> = unsafe {
            let layout = std::alloc::Layout::new::<Network>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut Network;
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr)
        };
        net.eval_scale = if eval_scale > 0 { eval_scale } else { EVAL_SCALE };

        let mut off = HEADER_SIZE;
        for f in 0..INPUT_SIZE {
            for h in 0..HIDDEN_SIZE {
                net.ft_weights[f][h] = read_i16(off);
                off += 2;
            }
        }
        for h in 0..HIDDEN_SIZE {
            net.ft_bias[h] = read_i16(off);
            off += 2;
        }
        for b in 0..OUTPUT_BUCKETS {
            for h in 0..OUT_TOTAL {
                net.out_weights[b][h] = read_i16(off);
                off += 2;
            }
        }
        for b in 0..OUTPUT_BUCKETS {
            net.out_bias[b] = read_i32(off);
            off += 4;
        }
        net
    }
}

#[cfg(has_nnue)]
static RAW_NNUE: &[u8] = include_bytes!("../nnue/ketmon.nnue");

static NETWORK: OnceLock<Option<Box<Network>>> = OnceLock::new();

#[inline(always)]
pub fn network() -> Option<&'static Network> {
    NETWORK
        .get_or_init(|| {
            #[cfg(has_nnue)]
            {
                let _ = has_avx2();
                Some(Network::from_bytes(RAW_NNUE))
            }
            #[cfg(not(has_nnue))]
            {
                None
            }
        })
        .as_deref()
}

#[inline(always)]
pub fn is_enabled() -> bool {
    #[cfg(has_nnue)]
    {
        true
    }
    #[cfg(not(has_nnue))]
    {
        false
    }
}

/// Output material bucket in `0..OUTPUT_BUCKETS`:
///   `piece_count` in `2..=32` -> `(piece_count - 2) / 4` (8 buckets: endgame 0 -> opening 7).
#[inline(always)]
pub const fn output_bucket(piece_count: usize) -> usize {
    if OUTPUT_BUCKETS == 1 {
        0
    } else {
        let b = piece_count.saturating_sub(2) / 4;
        if b >= OUTPUT_BUCKETS {
            OUTPUT_BUCKETS - 1
        } else {
            b
        }
    }
}

/// Perspective feature index in `0..INPUT_SIZE`:
///   `king_bucket * 768 + rel_color * 384 + piece * 64 + (rel_sq ^ mirror_xor)`
#[inline(always)]
pub const fn feature_idx(
    perspective: usize,
    ksq: usize,
    piece_color: usize,
    piece: usize,
    sq: usize,
) -> usize {
    let (bucket, mirror_xor) = king_bucket_and_mirror(perspective, ksq);
    let rel_color = if perspective == piece_color { 0 } else { 1 };
    let rel_sq = (if perspective == WHITE { sq } else { sq ^ 56 }) ^ mirror_xor;
    bucket * BASE_INPUT_SIZE + rel_color * 384 + piece * 64 + rel_sq
}

// ================================
// Explicit x86_64 AVX2 & SSE2 SIMD Kernels
// ================================

#[cfg(target_arch = "x86_64")]
mod simd_x86 {
    use super::{HIDDEN_SIZE, OUT_PER_SIDE, QA, QB};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub unsafe fn add_inplace_avx2(dst: &mut [i16; HIDDEN_SIZE], add: &[i16; HIDDEN_SIZE]) {
        let dp = dst.as_mut_ptr();
        let ap = add.as_ptr();
        let mut i = 0;
        while i < HIDDEN_SIZE {
            let v0 = _mm256_loadu_si256(dp.add(i) as *const __m256i);
            let a0 = _mm256_loadu_si256(ap.add(i) as *const __m256i);
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, _mm256_add_epi16(v0, a0));

            let v1 = _mm256_loadu_si256(dp.add(i + 16) as *const __m256i);
            let a1 = _mm256_loadu_si256(ap.add(i + 16) as *const __m256i);
            _mm256_storeu_si256(dp.add(i + 16) as *mut __m256i, _mm256_add_epi16(v1, a1));
            i += 32;
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn sub_inplace_avx2(dst: &mut [i16; HIDDEN_SIZE], sub: &[i16; HIDDEN_SIZE]) {
        let dp = dst.as_mut_ptr();
        let sp = sub.as_ptr();
        let mut i = 0;
        while i < HIDDEN_SIZE {
            let v0 = _mm256_loadu_si256(dp.add(i) as *const __m256i);
            let s0 = _mm256_loadu_si256(sp.add(i) as *const __m256i);
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, _mm256_sub_epi16(v0, s0));

            let v1 = _mm256_loadu_si256(dp.add(i + 16) as *const __m256i);
            let s1 = _mm256_loadu_si256(sp.add(i + 16) as *const __m256i);
            _mm256_storeu_si256(dp.add(i + 16) as *mut __m256i, _mm256_sub_epi16(v1, s1));
            i += 32;
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn sub_add_avx2(
        src: &[i16; HIDDEN_SIZE],
        dst: &mut [i16; HIDDEN_SIZE],
        sub: &[i16; HIDDEN_SIZE],
        add: &[i16; HIDDEN_SIZE],
    ) {
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let subp = sub.as_ptr();
        let addp = add.as_ptr();
        let mut i = 0;
        while i < HIDDEN_SIZE {
            let s0 = _mm256_loadu_si256(sp.add(i) as *const __m256i);
            let r0 = _mm256_add_epi16(
                _mm256_sub_epi16(s0, _mm256_loadu_si256(subp.add(i) as *const __m256i)),
                _mm256_loadu_si256(addp.add(i) as *const __m256i),
            );
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, r0);

            let s1 = _mm256_loadu_si256(sp.add(i + 16) as *const __m256i);
            let r1 = _mm256_add_epi16(
                _mm256_sub_epi16(s1, _mm256_loadu_si256(subp.add(i + 16) as *const __m256i)),
                _mm256_loadu_si256(addp.add(i + 16) as *const __m256i),
            );
            _mm256_storeu_si256(dp.add(i + 16) as *mut __m256i, r1);
            i += 32;
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn sub_sub_add_avx2(
        src: &[i16; HIDDEN_SIZE],
        dst: &mut [i16; HIDDEN_SIZE],
        sub1: &[i16; HIDDEN_SIZE],
        sub2: &[i16; HIDDEN_SIZE],
        add: &[i16; HIDDEN_SIZE],
    ) {
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let s1p = sub1.as_ptr();
        let s2p = sub2.as_ptr();
        let ap = add.as_ptr();
        let mut i = 0;
        while i < HIDDEN_SIZE {
            let v0 = _mm256_sub_epi16(
                _mm256_loadu_si256(sp.add(i) as *const __m256i),
                _mm256_loadu_si256(s1p.add(i) as *const __m256i),
            );
            let r0 = _mm256_add_epi16(
                _mm256_sub_epi16(v0, _mm256_loadu_si256(s2p.add(i) as *const __m256i)),
                _mm256_loadu_si256(ap.add(i) as *const __m256i),
            );
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, r0);

            let v1 = _mm256_sub_epi16(
                _mm256_loadu_si256(sp.add(i + 16) as *const __m256i),
                _mm256_loadu_si256(s1p.add(i + 16) as *const __m256i),
            );
            let r1 = _mm256_add_epi16(
                _mm256_sub_epi16(v1, _mm256_loadu_si256(s2p.add(i + 16) as *const __m256i)),
                _mm256_loadu_si256(ap.add(i + 16) as *const __m256i),
            );
            _mm256_storeu_si256(dp.add(i + 16) as *mut __m256i, r1);
            i += 32;
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn castle_avx2(
        src: &[i16; HIDDEN_SIZE],
        dst: &mut [i16; HIDDEN_SIZE],
        sub_k: &[i16; HIDDEN_SIZE],
        add_k: &[i16; HIDDEN_SIZE],
        sub_r: &[i16; HIDDEN_SIZE],
        add_r: &[i16; HIDDEN_SIZE],
    ) {
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let skp = sub_k.as_ptr();
        let akp = add_k.as_ptr();
        let srp = sub_r.as_ptr();
        let arp = add_r.as_ptr();
        let mut i = 0;
        while i < HIDDEN_SIZE {
            let v0 = _mm256_add_epi16(
                _mm256_sub_epi16(
                    _mm256_loadu_si256(sp.add(i) as *const __m256i),
                    _mm256_loadu_si256(skp.add(i) as *const __m256i),
                ),
                _mm256_loadu_si256(akp.add(i) as *const __m256i),
            );
            let r0 = _mm256_add_epi16(
                _mm256_sub_epi16(v0, _mm256_loadu_si256(srp.add(i) as *const __m256i)),
                _mm256_loadu_si256(arp.add(i) as *const __m256i),
            );
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, r0);
            i += 16;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn hsum_i32_avx2(v: __m256i) -> i64 {
        let mut buf = [0i32; 8];
        _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, v);
        (buf[0] as i64)
            + (buf[1] as i64)
            + (buf[2] as i64)
            + (buf[3] as i64)
            + (buf[4] as i64)
            + (buf[5] as i64)
            + (buf[6] as i64)
            + (buf[7] as i64)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn eval_screlu_avx2(
        us: &[i16; HIDDEN_SIZE],
        them: &[i16; HIDDEN_SIZE],
        w_us: &[i16],
        w_them: &[i16],
    ) -> i64 {
        let zero = _mm256_setzero_si256();
        let v_qa = _mm256_set1_epi16(QA as i16);
        let up = us.as_ptr();
        let tp = them.as_ptr();
        let wu = w_us.as_ptr();
        let wt = w_them.as_ptr();

        if QA == 181 {
            // Fast single-pass SCReLU: 181^2 = 32761 < 32767 (exact i16!), works at full QB=256 precision!
            let mut sum_us = _mm256_setzero_si256();
            let mut sum_th = _mm256_setzero_si256();
            let mut i = 0;
            while i < HIDDEN_SIZE {
                let vu = _mm256_min_epi16(
                    _mm256_max_epi16(_mm256_loadu_si256(up.add(i) as *const __m256i), zero),
                    v_qa,
                );
                let vt = _mm256_min_epi16(
                    _mm256_max_epi16(_mm256_loadu_si256(tp.add(i) as *const __m256i), zero),
                    v_qa,
                );
                let w0 = _mm256_loadu_si256(wu.add(i) as *const __m256i);
                let w1 = _mm256_loadu_si256(wt.add(i) as *const __m256i);
                sum_us = _mm256_add_epi32(sum_us, _mm256_madd_epi16(_mm256_mullo_epi16(vu, vu), w0));
                sum_th = _mm256_add_epi32(sum_th, _mm256_madd_epi16(_mm256_mullo_epi16(vt, vt), w1));
                i += 16;
            }
            return hsum_i32_avx2(sum_us) + hsum_i32_avx2(sum_th);
        }

        if QB == 64 {
            // Fast single-pass SCReLU: |w| <= 127 => |vu * w| <= 255 * 127 = 32385 < 32767 (exact i16!)
            let mut sum_us = _mm256_setzero_si256();
            let mut sum_th = _mm256_setzero_si256();
            let mut i = 0;
            while i < HIDDEN_SIZE {
                let vu = _mm256_min_epi16(
                    _mm256_max_epi16(_mm256_loadu_si256(up.add(i) as *const __m256i), zero),
                    v_qa,
                );
                let vt = _mm256_min_epi16(
                    _mm256_max_epi16(_mm256_loadu_si256(tp.add(i) as *const __m256i), zero),
                    v_qa,
                );
                let w0 = _mm256_loadu_si256(wu.add(i) as *const __m256i);
                let w1 = _mm256_loadu_si256(wt.add(i) as *const __m256i);
                sum_us = _mm256_add_epi32(sum_us, _mm256_madd_epi16(_mm256_mullo_epi16(vu, w0), vu));
                sum_th = _mm256_add_epi32(sum_th, _mm256_madd_epi16(_mm256_mullo_epi16(vt, w1), vt));
                i += 16;
            }
            return hsum_i32_avx2(sum_us) + hsum_i32_avx2(sum_th);
        }

        let mask3 = _mm256_set1_epi16(3);
        let mut sum_q_us = _mm256_setzero_si256();
        let mut sum_r_us = _mm256_setzero_si256();
        let mut sum_q_th = _mm256_setzero_si256();
        let mut sum_r_th = _mm256_setzero_si256();

        let mut i = 0;
        while i < HIDDEN_SIZE {
            let vu = _mm256_min_epi16(
                _mm256_max_epi16(_mm256_loadu_si256(up.add(i) as *const __m256i), zero),
                v_qa,
            );
            let vt = _mm256_min_epi16(
                _mm256_max_epi16(_mm256_loadu_si256(tp.add(i) as *const __m256i), zero),
                v_qa,
            );

            let w0 = _mm256_loadu_si256(wu.add(i) as *const __m256i);
            let qu = _mm256_mullo_epi16(vu, _mm256_srai_epi16(w0, 2));
            let ru = _mm256_mullo_epi16(vu, _mm256_and_si256(w0, mask3));
            sum_q_us = _mm256_add_epi32(sum_q_us, _mm256_madd_epi16(qu, vu));
            sum_r_us = _mm256_add_epi32(sum_r_us, _mm256_madd_epi16(ru, vu));

            let w1 = _mm256_loadu_si256(wt.add(i) as *const __m256i);
            let qt = _mm256_mullo_epi16(vt, _mm256_srai_epi16(w1, 2));
            let rt = _mm256_mullo_epi16(vt, _mm256_and_si256(w1, mask3));
            sum_q_th = _mm256_add_epi32(sum_q_th, _mm256_madd_epi16(qt, vt));
            sum_r_th = _mm256_add_epi32(sum_r_th, _mm256_madd_epi16(rt, vt));

            i += 16;
        }

        let total_q = hsum_i32_avx2(sum_q_us) + hsum_i32_avx2(sum_q_th);
        let total_r = hsum_i32_avx2(sum_r_us) + hsum_i32_avx2(sum_r_th);
        (total_q << 2) + total_r
    }

    #[target_feature(enable = "sse2")]
    #[inline]
    unsafe fn hsum_i32_sse2(v: __m128i) -> i64 {
        let mut buf = [0i32; 4];
        _mm_storeu_si128(buf.as_mut_ptr() as *mut __m128i, v);
        (buf[0] as i64) + (buf[1] as i64) + (buf[2] as i64) + (buf[3] as i64)
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn eval_screlu_sse2(
        us: &[i16; HIDDEN_SIZE],
        them: &[i16; HIDDEN_SIZE],
        w_us: &[i16],
        w_them: &[i16],
    ) -> i64 {
        let zero = _mm_setzero_si128();
        let v_qa = _mm_set1_epi16(QA as i16);
        let up = us.as_ptr();
        let tp = them.as_ptr();
        let wu = w_us.as_ptr();
        let wt = w_them.as_ptr();

        if QA == 181 {
            let mut sum_us = _mm_setzero_si128();
            let mut sum_th = _mm_setzero_si128();
            let mut i = 0;
            while i < HIDDEN_SIZE {
                let vu = _mm_min_epi16(
                    _mm_max_epi16(_mm_loadu_si128(up.add(i) as *const __m128i), zero),
                    v_qa,
                );
                let vt = _mm_min_epi16(
                    _mm_max_epi16(_mm_loadu_si128(tp.add(i) as *const __m128i), zero),
                    v_qa,
                );
                let w0 = _mm_loadu_si128(wu.add(i) as *const __m128i);
                let w1 = _mm_loadu_si128(wt.add(i) as *const __m128i);
                sum_us = _mm_add_epi32(sum_us, _mm_madd_epi16(_mm_mullo_epi16(vu, vu), w0));
                sum_th = _mm_add_epi32(sum_th, _mm_madd_epi16(_mm_mullo_epi16(vt, vt), w1));
                i += 8;
            }
            return hsum_i32_sse2(sum_us) + hsum_i32_sse2(sum_th);
        }

        if QB == 64 {
            let mut sum_us = _mm_setzero_si128();
            let mut sum_th = _mm_setzero_si128();
            let mut i = 0;
            while i < HIDDEN_SIZE {
                let vu = _mm_min_epi16(
                    _mm_max_epi16(_mm_loadu_si128(up.add(i) as *const __m128i), zero),
                    v_qa,
                );
                let vt = _mm_min_epi16(
                    _mm_max_epi16(_mm_loadu_si128(tp.add(i) as *const __m128i), zero),
                    v_qa,
                );
                let w0 = _mm_loadu_si128(wu.add(i) as *const __m128i);
                let w1 = _mm_loadu_si128(wt.add(i) as *const __m128i);
                sum_us = _mm_add_epi32(sum_us, _mm_madd_epi16(_mm_mullo_epi16(vu, w0), vu));
                sum_th = _mm_add_epi32(sum_th, _mm_madd_epi16(_mm_mullo_epi16(vt, w1), vt));
                i += 8;
            }
            return hsum_i32_sse2(sum_us) + hsum_i32_sse2(sum_th);
        }

        let mask3 = _mm_set1_epi16(3);
        let mut sum_q_us = _mm_setzero_si128();
        let mut sum_r_us = _mm_setzero_si128();
        let mut sum_q_th = _mm_setzero_si128();
        let mut sum_r_th = _mm_setzero_si128();

        let mut i = 0;
        while i < HIDDEN_SIZE {
            let vu = _mm_min_epi16(
                _mm_max_epi16(_mm_loadu_si128(up.add(i) as *const __m128i), zero),
                v_qa,
            );
            let vt = _mm_min_epi16(
                _mm_max_epi16(_mm_loadu_si128(tp.add(i) as *const __m128i), zero),
                v_qa,
            );

            let w0 = _mm_loadu_si128(wu.add(i) as *const __m128i);
            let qu = _mm_mullo_epi16(vu, _mm_srai_epi16(w0, 2));
            let ru = _mm_mullo_epi16(vu, _mm_and_si128(w0, mask3));
            sum_q_us = _mm_add_epi32(sum_q_us, _mm_madd_epi16(qu, vu));
            sum_r_us = _mm_add_epi32(sum_r_us, _mm_madd_epi16(ru, vu));

            let w1 = _mm_loadu_si128(wt.add(i) as *const __m128i);
            let qt = _mm_mullo_epi16(vt, _mm_srai_epi16(w1, 2));
            let rt = _mm_mullo_epi16(vt, _mm_and_si128(w1, mask3));
            sum_q_th = _mm_add_epi32(sum_q_th, _mm_madd_epi16(qt, vt));
            sum_r_th = _mm_add_epi32(sum_r_th, _mm_madd_epi16(rt, vt));

            i += 8;
        }

        let total_q = hsum_i32_sse2(sum_q_us) + hsum_i32_sse2(sum_q_th);
        let total_r = hsum_i32_sse2(sum_r_us) + hsum_i32_sse2(sum_r_th);
        (total_q << 2) + total_r
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn eval_pairwise_avx2(
        us: &[i16; HIDDEN_SIZE],
        them: &[i16; HIDDEN_SIZE],
        w_us: &[i16],
        w_them: &[i16],
    ) -> i64 {
        let zero = _mm256_setzero_si256();
        let v_qa = _mm256_set1_epi16(QA as i16);
        let up = us.as_ptr();
        let tp = them.as_ptr();
        let wu = w_us.as_ptr();
        let wt = w_them.as_ptr();

        if QA == 181 {
            let mut sum_us = _mm256_setzero_si256();
            let mut sum_th = _mm256_setzero_si256();
            let mut i = 0;
            while i < OUT_PER_SIDE {
                let vu0 = _mm256_min_epi16(
                    _mm256_max_epi16(_mm256_loadu_si256(up.add(i) as *const __m256i), zero),
                    v_qa,
                );
                let vu1 = _mm256_min_epi16(
                    _mm256_max_epi16(_mm256_loadu_si256(up.add(i + OUT_PER_SIDE) as *const __m256i), zero),
                    v_qa,
                );
                let w0 = _mm256_loadu_si256(wu.add(i) as *const __m256i);
                sum_us = _mm256_add_epi32(sum_us, _mm256_madd_epi16(_mm256_mullo_epi16(vu0, vu1), w0));

                let vt0 = _mm256_min_epi16(
                    _mm256_max_epi16(_mm256_loadu_si256(tp.add(i) as *const __m256i), zero),
                    v_qa,
                );
                let vt1 = _mm256_min_epi16(
                    _mm256_max_epi16(_mm256_loadu_si256(tp.add(i + OUT_PER_SIDE) as *const __m256i), zero),
                    v_qa,
                );
                let w1 = _mm256_loadu_si256(wt.add(i) as *const __m256i);
                sum_th = _mm256_add_epi32(sum_th, _mm256_madd_epi16(_mm256_mullo_epi16(vt0, vt1), w1));
                i += 16;
            }
            return hsum_i32_avx2(sum_us) + hsum_i32_avx2(sum_th);
        }

        if QB == 64 {
            let mut sum_us = _mm256_setzero_si256();
            let mut sum_th = _mm256_setzero_si256();
            let mut i = 0;
            while i < OUT_PER_SIDE {
                let vu0 = _mm256_min_epi16(
                    _mm256_max_epi16(_mm256_loadu_si256(up.add(i) as *const __m256i), zero),
                    v_qa,
                );
                let vu1 = _mm256_min_epi16(
                    _mm256_max_epi16(_mm256_loadu_si256(up.add(i + OUT_PER_SIDE) as *const __m256i), zero),
                    v_qa,
                );
                let w0 = _mm256_loadu_si256(wu.add(i) as *const __m256i);
                sum_us = _mm256_add_epi32(sum_us, _mm256_madd_epi16(_mm256_mullo_epi16(vu0, w0), vu1));

                let vt0 = _mm256_min_epi16(
                    _mm256_max_epi16(_mm256_loadu_si256(tp.add(i) as *const __m256i), zero),
                    v_qa,
                );
                let vt1 = _mm256_min_epi16(
                    _mm256_max_epi16(_mm256_loadu_si256(tp.add(i + OUT_PER_SIDE) as *const __m256i), zero),
                    v_qa,
                );
                let w1 = _mm256_loadu_si256(wt.add(i) as *const __m256i);
                sum_th = _mm256_add_epi32(sum_th, _mm256_madd_epi16(_mm256_mullo_epi16(vt0, w1), vt1));
                i += 16;
            }
            return hsum_i32_avx2(sum_us) + hsum_i32_avx2(sum_th);
        }

        let mask3 = _mm256_set1_epi16(3);
        let mut sum_q_us = _mm256_setzero_si256();
        let mut sum_r_us = _mm256_setzero_si256();
        let mut sum_q_th = _mm256_setzero_si256();
        let mut sum_r_th = _mm256_setzero_si256();

        let mut i = 0;
        while i < OUT_PER_SIDE {
            let vu0 = _mm256_min_epi16(
                _mm256_max_epi16(_mm256_loadu_si256(up.add(i) as *const __m256i), zero),
                v_qa,
            );
            let vu1 = _mm256_min_epi16(
                _mm256_max_epi16(_mm256_loadu_si256(up.add(i + OUT_PER_SIDE) as *const __m256i), zero),
                v_qa,
            );
            let w0 = _mm256_loadu_si256(wu.add(i) as *const __m256i);
            let qu = _mm256_mullo_epi16(vu0, _mm256_srai_epi16(w0, 2));
            let ru = _mm256_mullo_epi16(vu0, _mm256_and_si256(w0, mask3));
            sum_q_us = _mm256_add_epi32(sum_q_us, _mm256_madd_epi16(qu, vu1));
            sum_r_us = _mm256_add_epi32(sum_r_us, _mm256_madd_epi16(ru, vu1));

            let vt0 = _mm256_min_epi16(
                _mm256_max_epi16(_mm256_loadu_si256(tp.add(i) as *const __m256i), zero),
                v_qa,
            );
            let vt1 = _mm256_min_epi16(
                _mm256_max_epi16(_mm256_loadu_si256(tp.add(i + OUT_PER_SIDE) as *const __m256i), zero),
                v_qa,
            );
            let w1 = _mm256_loadu_si256(wt.add(i) as *const __m256i);
            let qt = _mm256_mullo_epi16(vt0, _mm256_srai_epi16(w1, 2));
            let rt = _mm256_mullo_epi16(vt0, _mm256_and_si256(w1, mask3));
            sum_q_th = _mm256_add_epi32(sum_q_th, _mm256_madd_epi16(qt, vt1));
            sum_r_th = _mm256_add_epi32(sum_r_th, _mm256_madd_epi16(rt, vt1));

            i += 16;
        }

        let total_q = hsum_i32_avx2(sum_q_us) + hsum_i32_avx2(sum_q_th);
        let total_r = hsum_i32_avx2(sum_r_us) + hsum_i32_avx2(sum_r_th);
        (total_q << 2) + total_r
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn eval_pairwise_sse2(
        us: &[i16; HIDDEN_SIZE],
        them: &[i16; HIDDEN_SIZE],
        w_us: &[i16],
        w_them: &[i16],
    ) -> i64 {
        let zero = _mm_setzero_si128();
        let v_qa = _mm_set1_epi16(QA as i16);
        let up = us.as_ptr();
        let tp = them.as_ptr();
        let wu = w_us.as_ptr();
        let wt = w_them.as_ptr();

        if QA == 181 {
            let mut sum_us = _mm_setzero_si128();
            let mut sum_th = _mm_setzero_si128();
            let mut i = 0;
            while i < OUT_PER_SIDE {
                let vu0 = _mm_min_epi16(
                    _mm_max_epi16(_mm_loadu_si128(up.add(i) as *const __m128i), zero),
                    v_qa,
                );
                let vu1 = _mm_min_epi16(
                    _mm_max_epi16(_mm_loadu_si128(up.add(i + OUT_PER_SIDE) as *const __m128i), zero),
                    v_qa,
                );
                let w0 = _mm_loadu_si128(wu.add(i) as *const __m128i);
                sum_us = _mm_add_epi32(sum_us, _mm_madd_epi16(_mm_mullo_epi16(vu0, vu1), w0));

                let vt0 = _mm_min_epi16(
                    _mm_max_epi16(_mm_loadu_si128(tp.add(i) as *const __m128i), zero),
                    v_qa,
                );
                let vt1 = _mm_min_epi16(
                    _mm_max_epi16(_mm_loadu_si128(tp.add(i + OUT_PER_SIDE) as *const __m128i), zero),
                    v_qa,
                );
                let w1 = _mm_loadu_si128(wt.add(i) as *const __m128i);
                sum_th = _mm_add_epi32(sum_th, _mm_madd_epi16(_mm_mullo_epi16(vt0, vt1), w1));
                i += 8;
            }
            return hsum_i32_sse2(sum_us) + hsum_i32_sse2(sum_th);
        }

        if QB == 64 {
            let mut sum_us = _mm_setzero_si128();
            let mut sum_th = _mm_setzero_si128();
            let mut i = 0;
            while i < OUT_PER_SIDE {
                let vu0 = _mm_min_epi16(
                    _mm_max_epi16(_mm_loadu_si128(up.add(i) as *const __m128i), zero),
                    v_qa,
                );
                let vu1 = _mm_min_epi16(
                    _mm_max_epi16(_mm_loadu_si128(up.add(i + OUT_PER_SIDE) as *const __m128i), zero),
                    v_qa,
                );
                let w0 = _mm_loadu_si128(wu.add(i) as *const __m128i);
                sum_us = _mm_add_epi32(sum_us, _mm_madd_epi16(_mm_mullo_epi16(vu0, w0), vu1));

                let vt0 = _mm_min_epi16(
                    _mm_max_epi16(_mm_loadu_si128(tp.add(i) as *const __m128i), zero),
                    v_qa,
                );
                let vt1 = _mm_min_epi16(
                    _mm_max_epi16(_mm_loadu_si128(tp.add(i + OUT_PER_SIDE) as *const __m128i), zero),
                    v_qa,
                );
                let w1 = _mm_loadu_si128(wt.add(i) as *const __m128i);
                sum_th = _mm_add_epi32(sum_th, _mm_madd_epi16(_mm_mullo_epi16(vt0, w1), vt1));
                i += 8;
            }
            return hsum_i32_sse2(sum_us) + hsum_i32_sse2(sum_th);
        }

        let mask3 = _mm_set1_epi16(3);
        let mut sum_q_us = _mm_setzero_si128();
        let mut sum_r_us = _mm_setzero_si128();
        let mut sum_q_th = _mm_setzero_si128();
        let mut sum_r_th = _mm_setzero_si128();

        let mut i = 0;
        while i < OUT_PER_SIDE {
            let vu0 = _mm_min_epi16(
                _mm_max_epi16(_mm_loadu_si128(up.add(i) as *const __m128i), zero),
                v_qa,
            );
            let vu1 = _mm_min_epi16(
                _mm_max_epi16(_mm_loadu_si128(up.add(i + OUT_PER_SIDE) as *const __m128i), zero),
                v_qa,
            );
            let w0 = _mm_loadu_si128(wu.add(i) as *const __m128i);
            let qu = _mm_mullo_epi16(vu0, _mm_srai_epi16(w0, 2));
            let ru = _mm_mullo_epi16(vu0, _mm_and_si128(w0, mask3));
            sum_q_us = _mm_add_epi32(sum_q_us, _mm_madd_epi16(qu, vu1));
            sum_r_us = _mm_add_epi32(sum_r_us, _mm_madd_epi16(ru, vu1));

            let vt0 = _mm_min_epi16(
                _mm_max_epi16(_mm_loadu_si128(tp.add(i) as *const __m128i), zero),
                v_qa,
            );
            let vt1 = _mm_min_epi16(
                _mm_max_epi16(_mm_loadu_si128(tp.add(i + OUT_PER_SIDE) as *const __m128i), zero),
                v_qa,
            );
            let w1 = _mm_loadu_si128(wt.add(i) as *const __m128i);
            let qt = _mm_mullo_epi16(vt0, _mm_srai_epi16(w1, 2));
            let rt = _mm_mullo_epi16(vt0, _mm_and_si128(w1, mask3));
            sum_q_th = _mm_add_epi32(sum_q_th, _mm_madd_epi16(qt, vt1));
            sum_r_th = _mm_add_epi32(sum_r_th, _mm_madd_epi16(rt, vt1));

            i += 8;
        }

        let total_q = hsum_i32_sse2(sum_q_us) + hsum_i32_sse2(sum_q_th);
        let total_r = hsum_i32_sse2(sum_r_us) + hsum_i32_sse2(sum_r_th);
        (total_q << 2) + total_r
    }
}

#[inline(always)]
fn add_inplace(dst: &mut [i16; HIDDEN_SIZE], add: &[i16; HIDDEN_SIZE], use_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        unsafe {
            simd_x86::add_inplace_avx2(dst, add);
        }
        return;
    }
    let _ = use_avx2;
    for i in 0..HIDDEN_SIZE {
        dst[i] = dst[i].wrapping_add(add[i]);
    }
}

#[inline(always)]
fn sub_inplace(dst: &mut [i16; HIDDEN_SIZE], sub: &[i16; HIDDEN_SIZE], use_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        unsafe {
            simd_x86::sub_inplace_avx2(dst, sub);
        }
        return;
    }
    let _ = use_avx2;
    for i in 0..HIDDEN_SIZE {
        dst[i] = dst[i].wrapping_sub(sub[i]);
    }
}

/// Recompute both perspectives of `acc` from scratch for `board`.
pub fn refresh(board: &Board, acc: &mut Accumulator) {
    let Some(net) = network() else {
        return;
    };
    refresh_with(net, board, acc);
}

pub fn refresh_with(net: &Network, board: &Board, acc: &mut Accumulator) {
    acc.sides[WHITE] = net.ft_bias;
    acc.sides[BLACK] = net.ft_bias;

    let wk = board.king_sq(WHITE);
    let bk = board.king_sq(BLACK);
    let use_avx2 = has_avx2();
    for color in 0..2 {
        for piece in 0..6 {
            let mut bb = board.piece_bb(color, piece);
            while bb != 0 {
                let sq = bb.trailing_zeros() as usize;
                bb &= bb - 1;
                let fw = &net.ft_weights[feature_idx(WHITE, wk, color, piece, sq)];
                let fb = &net.ft_weights[feature_idx(BLACK, bk, color, piece, sq)];
                let [dst_w, dst_b] = &mut acc.sides;
                add_inplace(dst_w, fw, use_avx2);
                add_inplace(dst_b, fb, use_avx2);
            }
        }
    }
}

/// Fast Finny-table refresh for a single perspective `p` (zero heap allocation via disjoint board borrows).
#[inline]
pub fn finny_refresh_side(
    net: &Network,
    pieces: &[u64; 6],
    colors: &[u64; 2],
    ksq: usize,
    finny: &mut FinnyTable,
    dst_side: &mut [i16; HIDDEN_SIZE],
    p: usize,
) {
    let (bucket, mirror_xor) = king_bucket_and_mirror(p, ksq);
    let mirror_idx = usize::from(mirror_xor != 0);
    let entry = &mut finny.entries[p][mirror_idx][bucket];
    let use_avx2 = has_avx2();

    if !entry.valid {
        entry.acc = net.ft_bias;
        for color in 0..2 {
            for piece in 0..6 {
                let mut bb = pieces[piece] & colors[color];
                entry.bb[color][piece] = bb;
                while bb != 0 {
                    let sq = bb.trailing_zeros() as usize;
                    bb &= bb - 1;
                    let f = &net.ft_weights[feature_idx(p, ksq, color, piece, sq)];
                    add_inplace(&mut entry.acc, f, use_avx2);
                }
            }
        }
        entry.valid = true;
    } else {
        for color in 0..2 {
            for piece in 0..6 {
                let cur = pieces[piece] & colors[color];
                let prev = entry.bb[color][piece];
                let diff = cur ^ prev;
                if diff == 0 {
                    continue;
                }
                let mut removed = prev & diff;
                let mut added = cur & diff;
                while removed != 0 {
                    let sq = removed.trailing_zeros() as usize;
                    removed &= removed - 1;
                    let f = &net.ft_weights[feature_idx(p, ksq, color, piece, sq)];
                    sub_inplace(&mut entry.acc, f, use_avx2);
                }
                while added != 0 {
                    let sq = added.trailing_zeros() as usize;
                    added &= added - 1;
                    let f = &net.ft_weights[feature_idx(p, ksq, color, piece, sq)];
                    add_inplace(&mut entry.acc, f, use_avx2);
                }
                entry.bb[color][piece] = cur;
            }
        }
    }

    *dst_side = entry.acc;
}

/// Apply a deferred `DirtyOp` for a SINGLE perspective `p` from `src` into `dst`.
#[inline]
pub fn apply_dirty_side(
    net: &Network,
    src: &[i16; HIDDEN_SIZE],
    dst: &mut [i16; HIDDEN_SIZE],
    op: DirtyOp,
    p: usize,
) {
    let use_avx2 = has_avx2();
    let us = op.us as usize;
    let ksq = op.ksq[p] as usize;
    match op.dirty[p] {
        1 => {
            let sub = &net.ft_weights[feature_idx(p, ksq, us, op.moved_piece as usize, op.from as usize)];
            let add = &net.ft_weights[feature_idx(p, ksq, us, op.to_piece as usize, op.to as usize)];
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    simd_x86::sub_add_avx2(src, dst, sub, add);
                }
                return;
            }
            for i in 0..HIDDEN_SIZE {
                dst[i] = src[i].wrapping_sub(sub[i]).wrapping_add(add[i]);
            }
        }
        2 => {
            let sub1 = &net.ft_weights[feature_idx(p, ksq, us, op.moved_piece as usize, op.from as usize)];
            let sub2 = &net.ft_weights[feature_idx(
                p,
                ksq,
                op.cap_color as usize,
                op.cap_piece as usize,
                op.cap_sq as usize,
            )];
            let add = &net.ft_weights[feature_idx(p, ksq, us, op.to_piece as usize, op.to as usize)];
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    simd_x86::sub_sub_add_avx2(src, dst, sub1, sub2, add);
                }
                return;
            }
            for i in 0..HIDDEN_SIZE {
                dst[i] = src[i]
                    .wrapping_sub(sub1[i])
                    .wrapping_sub(sub2[i])
                    .wrapping_add(add[i]);
            }
        }
        3 => {
            let sub_k = &net.ft_weights[feature_idx(p, ksq, us, KING, op.from as usize)];
            let add_k = &net.ft_weights[feature_idx(p, ksq, us, KING, op.to as usize)];
            let sub_r = &net.ft_weights[feature_idx(p, ksq, us, ROOK, op.r_from as usize)];
            let add_r = &net.ft_weights[feature_idx(p, ksq, us, ROOK, op.r_to as usize)];
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    simd_x86::castle_avx2(src, dst, sub_k, add_k, sub_r, add_r);
                }
                return;
            }
            for i in 0..HIDDEN_SIZE {
                dst[i] = src[i]
                    .wrapping_sub(sub_k[i])
                    .wrapping_add(add_k[i])
                    .wrapping_sub(sub_r[i])
                    .wrapping_add(add_r[i]);
            }
        }
        _ => {}
    }
    let _ = use_avx2;
}

/// Portable scalar reference SCReLU / Pairwise evaluation (used on non-x86_64 and in SIMD bit-exactness tests).
#[inline]
pub fn evaluate_acc_scalar(net: &Network, acc: &Accumulator, stm: usize, piece_count: usize) -> i32 {
    let bucket = output_bucket(piece_count);
    let us = &acc.sides[stm];
    let them = &acc.sides[stm ^ 1];
    let w_us = &net.out_weights[bucket][0..OUT_PER_SIDE];
    let w_them = &net.out_weights[bucket][OUT_PER_SIDE..OUT_TOTAL];

    let mut total: i64 = 0;
    if PAIRWISE {
        for chunk in 0..(OUT_PER_SIDE / 32) {
            let base = chunk * 32;
            let mut s_us: i32 = 0;
            let mut s_them: i32 = 0;
            for j in 0..32 {
                let idx = base + j;
                let vu0 = us[idx].clamp(0, QA as i16) as i32;
                let vu1 = us[idx + OUT_PER_SIDE].clamp(0, QA as i16) as i32;
                let vt0 = them[idx].clamp(0, QA as i16) as i32;
                let vt1 = them[idx + OUT_PER_SIDE].clamp(0, QA as i16) as i32;
                s_us += (vu0 * (w_us[idx] as i32)) * vu1;
                s_them += (vt0 * (w_them[idx] as i32)) * vt1;
            }
            total += (s_us as i64) + (s_them as i64);
        }
    } else {
        for chunk in 0..(OUT_PER_SIDE / 32) {
            let base = chunk * 32;
            let mut s_us: i32 = 0;
            let mut s_them: i32 = 0;
            for j in 0..32 {
                let idx = base + j;
                let vu = us[idx].clamp(0, QA as i16) as i32;
                let vt = them[idx].clamp(0, QA as i16) as i32;
                s_us += (vu * (w_us[idx] as i32)) * vu;
                s_them += (vt * (w_them[idx] as i32)) * vt;
            }
            total += (s_us as i64) + (s_them as i64);
        }
    }

    let out = total / (QA as i64) + (net.out_bias[bucket] as i64);
    ((out * (net.eval_scale as i64)) / ((QA * QB) as i64)) as i32
}

#[inline]
pub fn evaluate_acc(acc: &Accumulator, stm: usize, piece_count: usize) -> i32 {
    let Some(net) = network() else {
        return 0;
    };
    evaluate_acc_with(net, acc, stm, piece_count)
}

#[inline]
pub fn evaluate_acc_with(net: &Network, acc: &Accumulator, stm: usize, piece_count: usize) -> i32 {
    let bucket = output_bucket(piece_count);
    let us = &acc.sides[stm];
    let them = &acc.sides[stm ^ 1];

    #[cfg(target_arch = "x86_64")]
    {
        let w_us = &net.out_weights[bucket][0..OUT_PER_SIDE];
        let w_th = &net.out_weights[bucket][OUT_PER_SIDE..OUT_TOTAL];
        let total = if PAIRWISE {
            if has_avx2() {
                unsafe { simd_x86::eval_pairwise_avx2(us, them, w_us, w_th) }
            } else {
                unsafe { simd_x86::eval_pairwise_sse2(us, them, w_us, w_th) }
            }
        } else if has_avx2() {
            unsafe { simd_x86::eval_screlu_avx2(us, them, w_us, w_th) }
        } else {
            unsafe { simd_x86::eval_screlu_sse2(us, them, w_us, w_th) }
        };
        let out = total / (QA as i64) + (net.out_bias[bucket] as i64);
        return ((out * (net.eval_scale as i64)) / ((QA * QB) as i64)) as i32;
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        evaluate_acc_scalar(net, acc, stm, piece_count)
    }
}
