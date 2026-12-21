// Pure-Rust Incremental Perspective NNUE Inference with Runtime-Dispatched AVX2/SSE2 SIMD:
// Supports Gen 1 (`KTNNUE01`: (768 -> 256)x2 -> 1) and Gen 2 (`KTNNUE02`: (768 -> 384/512)x2 -> 8 output buckets)
// with exact bit-for-bit SCReLU SIMD evaluation, lazy accumulator updates, and 32-byte aligned buffers.
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::OnceLock;

use crate::board::Board;
use crate::types::*;

pub const INPUT_SIZE: usize = 768;

#[cfg(nnue_h512)]
pub const HIDDEN_SIZE: usize = 512;
#[cfg(all(not(nnue_h512), nnue_h384))]
pub const HIDDEN_SIZE: usize = 384;
#[cfg(not(any(nnue_h512, nnue_h384)))]
pub const HIDDEN_SIZE: usize = 256;

#[cfg(nnue_b8)]
pub const OUTPUT_BUCKETS: usize = 8;
#[cfg(not(nnue_b8))]
pub const OUTPUT_BUCKETS: usize = 1;

pub const QA: i32 = 255;
pub const QB: i32 = 256;
pub const EVAL_SCALE: i32 = 220;
const HEADER_SIZE: usize = 32;
const EXPECTED_FILE_BYTES: usize = HEADER_SIZE
    + (INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + OUTPUT_BUCKETS * HIDDEN_SIZE * 2) * 2
    + OUTPUT_BUCKETS * 4;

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

/// Compact 12-byte deferred accumulator delta for lazy NNUE updates.
#[derive(Copy, Clone, Default)]
pub struct DirtyOp {
    pub kind: u8, // 0 = clean, 1 = sub_add, 2 = sub_sub_add, 3 = castle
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
            kind: 0,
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
    pub const fn sub_add(us: usize, moved_piece: usize, from: usize, to_piece: usize, to: usize) -> Self {
        DirtyOp {
            kind: 1,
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
            kind: 2,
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
    pub const fn castle(us: usize, k_from: usize, k_to: usize, r_from: usize, r_to: usize) -> Self {
        DirtyOp {
            kind: 3,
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

#[repr(C, align(32))]
pub struct Network {
    pub ft_weights: [[i16; HIDDEN_SIZE]; INPUT_SIZE],
    pub ft_bias: [i16; HIDDEN_SIZE],
    pub out_weights: [[i16; HIDDEN_SIZE * 2]; OUTPUT_BUCKETS],
    pub out_bias: [i32; OUTPUT_BUCKETS],
    pub eval_scale: i32,
}

impl Network {
    pub fn from_bytes(bytes: &[u8]) -> Self {
        assert_eq!(
            bytes.len(),
            EXPECTED_FILE_BYTES,
            "Invalid ketmon.nnue size: got {} expected {} (hidden={}, buckets={})",
            bytes.len(),
            EXPECTED_FILE_BYTES,
            HIDDEN_SIZE,
            OUTPUT_BUCKETS
        );
        let magic = &bytes[0..8];
        assert!(
            magic == b"KTNNUE01" || magic == b"KTNNUE02",
            "Invalid ketmon.nnue magic header"
        );

        let eval_scale = i32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);

        let read_i16 = |off: usize| -> i16 {
            i16::from_le_bytes([bytes[off], bytes[off + 1]])
        };
        let read_i32 = |off: usize| -> i32 {
            i32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };

        let mut net = Network {
            ft_weights: [[0i16; HIDDEN_SIZE]; INPUT_SIZE],
            ft_bias: [0i16; HIDDEN_SIZE],
            out_weights: [[0i16; HIDDEN_SIZE * 2]; OUTPUT_BUCKETS],
            out_bias: [0i32; OUTPUT_BUCKETS],
            eval_scale: if eval_scale > 0 { eval_scale } else { EVAL_SCALE },
        };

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
            for h in 0..(HIDDEN_SIZE * 2) {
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
                Some(Box::new(Network::from_bytes(RAW_NNUE)))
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

/// Perspective feature index in `0..768`:
///   `rel_color * 384 + piece * 64 + rel_sq`
#[inline(always)]
pub const fn feature_idx(perspective: usize, piece_color: usize, piece: usize, sq: usize) -> usize {
    let rel_color = if perspective == piece_color { 0 } else { 1 };
    let rel_sq = if perspective == WHITE { sq } else { sq ^ 56 };
    rel_color * 384 + piece * 64 + rel_sq
}

// ================================
// Explicit x86_64 AVX2 & SSE2 SIMD Kernels
// ================================

#[cfg(target_arch = "x86_64")]
mod simd_x86 {
    use super::{HIDDEN_SIZE, QA};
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
        let mask3 = _mm256_set1_epi16(3);

        let mut sum_q_us = _mm256_setzero_si256();
        let mut sum_r_us = _mm256_setzero_si256();
        let mut sum_q_th = _mm256_setzero_si256();
        let mut sum_r_th = _mm256_setzero_si256();

        let up = us.as_ptr();
        let tp = them.as_ptr();
        let wu = w_us.as_ptr();
        let wt = w_them.as_ptr();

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
        let mask3 = _mm_set1_epi16(3);

        let mut sum_q_us = _mm_setzero_si128();
        let mut sum_r_us = _mm_setzero_si128();
        let mut sum_q_th = _mm_setzero_si128();
        let mut sum_r_th = _mm_setzero_si128();

        let up = us.as_ptr();
        let tp = them.as_ptr();
        let wu = w_us.as_ptr();
        let wt = w_them.as_ptr();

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

    let use_avx2 = has_avx2();
    for color in 0..2 {
        for piece in 0..6 {
            let mut bb = board.piece_bb(color, piece);
            while bb != 0 {
                let sq = bb.trailing_zeros() as usize;
                bb &= bb - 1;
                let fw = &net.ft_weights[feature_idx(WHITE, color, piece, sq)];
                let fb = &net.ft_weights[feature_idx(BLACK, color, piece, sq)];
                let [dst_w, dst_b] = &mut acc.sides;
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe {
                        simd_x86::add_inplace_avx2(dst_w, fw);
                        simd_x86::add_inplace_avx2(dst_b, fb);
                    }
                    continue;
                }
                let _ = use_avx2;
                for i in 0..HIDDEN_SIZE {
                    dst_w[i] = dst_w[i].wrapping_add(fw[i]);
                    dst_b[i] = dst_b[i].wrapping_add(fb[i]);
                }
            }
        }
    }
}

/// Apply a deferred `DirtyOp` from `src` into `dst` using the fastest available SIMD path.
#[inline]
pub fn apply_dirty(net: &Network, src: &Accumulator, dst: &mut Accumulator, op: DirtyOp) {
    let use_avx2 = has_avx2();
    let us = op.us as usize;
    match op.kind {
        1 => {
            // sub_add (quiet / double pawn / quiet promotion)
            for p in 0..2 {
                let sub = &net.ft_weights[feature_idx(p, us, op.moved_piece as usize, op.from as usize)];
                let add = &net.ft_weights[feature_idx(p, us, op.to_piece as usize, op.to as usize)];
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe {
                        simd_x86::sub_add_avx2(&src.sides[p], &mut dst.sides[p], sub, add);
                    }
                    continue;
                }
                let s = &src.sides[p];
                let d = &mut dst.sides[p];
                for i in 0..HIDDEN_SIZE {
                    d[i] = s[i].wrapping_sub(sub[i]).wrapping_add(add[i]);
                }
            }
        }
        2 => {
            // sub_sub_add (capture / en passant / capture promotion)
            for p in 0..2 {
                let sub1 = &net.ft_weights[feature_idx(p, us, op.moved_piece as usize, op.from as usize)];
                let sub2 = &net.ft_weights[feature_idx(
                    p,
                    op.cap_color as usize,
                    op.cap_piece as usize,
                    op.cap_sq as usize,
                )];
                let add = &net.ft_weights[feature_idx(p, us, op.to_piece as usize, op.to as usize)];
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe {
                        simd_x86::sub_sub_add_avx2(&src.sides[p], &mut dst.sides[p], sub1, sub2, add);
                    }
                    continue;
                }
                let s = &src.sides[p];
                let d = &mut dst.sides[p];
                for i in 0..HIDDEN_SIZE {
                    d[i] = s[i]
                        .wrapping_sub(sub1[i])
                        .wrapping_sub(sub2[i])
                        .wrapping_add(add[i]);
                }
            }
        }
        3 => {
            // castle
            for p in 0..2 {
                let sub_k = &net.ft_weights[feature_idx(p, us, KING, op.from as usize)];
                let add_k = &net.ft_weights[feature_idx(p, us, KING, op.to as usize)];
                let sub_r = &net.ft_weights[feature_idx(p, us, ROOK, op.r_from as usize)];
                let add_r = &net.ft_weights[feature_idx(p, us, ROOK, op.r_to as usize)];
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe {
                        simd_x86::castle_avx2(&src.sides[p], &mut dst.sides[p], sub_k, add_k, sub_r, add_r);
                    }
                    continue;
                }
                let s = &src.sides[p];
                let d = &mut dst.sides[p];
                for i in 0..HIDDEN_SIZE {
                    d[i] = s[i]
                        .wrapping_sub(sub_k[i])
                        .wrapping_add(add_k[i])
                        .wrapping_sub(sub_r[i])
                        .wrapping_add(add_r[i]);
                }
            }
        }
        _ => {}
    }
    let _ = use_avx2;
}

/// Portable scalar reference SCReLU evaluation (used on non-x86_64 and in SIMD bit-exactness tests).
#[inline]
pub fn evaluate_acc_scalar(net: &Network, acc: &Accumulator, stm: usize, piece_count: usize) -> i32 {
    let bucket = output_bucket(piece_count);
    let us = &acc.sides[stm];
    let them = &acc.sides[stm ^ 1];
    let w_us = &net.out_weights[bucket][0..HIDDEN_SIZE];
    let w_them = &net.out_weights[bucket][HIDDEN_SIZE..HIDDEN_SIZE * 2];

    let mut total: i64 = 0;
    for chunk in 0..(HIDDEN_SIZE / 32) {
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
        let w_us = &net.out_weights[bucket][0..HIDDEN_SIZE];
        let w_th = &net.out_weights[bucket][HIDDEN_SIZE..HIDDEN_SIZE * 2];
        let total = if has_avx2() {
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
