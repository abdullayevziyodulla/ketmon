// Pure-Rust Incremental Perspective NNUE Inference:
// Supports both Gen 1 (`KTNNUE01`: (768 -> 256)x2 -> 1) and Gen 2 (`KTNNUE02`: (768 -> 384/512)x2 -> 8 output buckets)
// with SCReLU activation, int16 quantization, and 32-byte aligned accumulators for LLVM SSE2/AVX2 auto-vectorization.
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
/// where `rel_color = 0` for friendly piece, `1` for opponent piece,
/// and `rel_sq = sq ^ 56` for Black's perspective.
#[inline(always)]
pub const fn feature_idx(perspective: usize, piece_color: usize, piece: usize, sq: usize) -> usize {
    let rel_color = if perspective == piece_color { 0 } else { 1 };
    let rel_sq = if perspective == WHITE { sq } else { sq ^ 56 };
    rel_color * 384 + piece * 64 + rel_sq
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

    for color in 0..2 {
        for piece in 0..6 {
            let mut bb = board.piece_bb(color, piece);
            while bb != 0 {
                let sq = bb.trailing_zeros() as usize;
                bb &= bb - 1;
                let fw = &net.ft_weights[feature_idx(WHITE, color, piece, sq)];
                let fb = &net.ft_weights[feature_idx(BLACK, color, piece, sq)];
                let [dst_w, dst_b] = &mut acc.sides;
                for i in 0..HIDDEN_SIZE {
                    dst_w[i] = dst_w[i].wrapping_add(fw[i]);
                    dst_b[i] = dst_b[i].wrapping_add(fb[i]);
                }
            }
        }
    }
}

/// Single-pass fused accumulator copy + quiet move (`-from +to`).
#[inline]
pub fn copy_sub_add(
    src: &Accumulator,
    dst: &mut Accumulator,
    us: usize,
    piece: usize,
    from: usize,
    to: usize,
) {
    let Some(net) = network() else {
        return;
    };
    for p in 0..2 {
        let sub = &net.ft_weights[feature_idx(p, us, piece, from)];
        let add = &net.ft_weights[feature_idx(p, us, piece, to)];
        let s = &src.sides[p];
        let d = &mut dst.sides[p];
        for i in 0..HIDDEN_SIZE {
            d[i] = s[i].wrapping_sub(sub[i]).wrapping_add(add[i]);
        }
    }
}

/// Single-pass fused accumulator copy + capture (`-from -cap +to`).
#[inline]
pub fn copy_sub_sub_add(
    src: &Accumulator,
    dst: &mut Accumulator,
    us: usize,
    moved_piece: usize,
    from: usize,
    to_piece: usize,
    to: usize,
    cap_color: usize,
    cap_piece: usize,
    cap_sq: usize,
) {
    let Some(net) = network() else {
        return;
    };
    for p in 0..2 {
        let sub1 = &net.ft_weights[feature_idx(p, us, moved_piece, from)];
        let sub2 = &net.ft_weights[feature_idx(p, cap_color, cap_piece, cap_sq)];
        let add = &net.ft_weights[feature_idx(p, us, to_piece, to)];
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

/// Single-pass fused accumulator copy + promotion without capture (`-pawn@from +promo@to`).
#[inline]
pub fn copy_sub_add_promo(
    src: &Accumulator,
    dst: &mut Accumulator,
    us: usize,
    from: usize,
    promo_piece: usize,
    to: usize,
) {
    let Some(net) = network() else {
        return;
    };
    for p in 0..2 {
        let sub = &net.ft_weights[feature_idx(p, us, PAWN, from)];
        let add = &net.ft_weights[feature_idx(p, us, promo_piece, to)];
        let s = &src.sides[p];
        let d = &mut dst.sides[p];
        for i in 0..HIDDEN_SIZE {
            d[i] = s[i].wrapping_sub(sub[i]).wrapping_add(add[i]);
        }
    }
}

/// Single-pass fused accumulator copy + castling (`-K@kf +K@kt -R@rf +R@rt`).
#[inline]
pub fn copy_castle(
    src: &Accumulator,
    dst: &mut Accumulator,
    us: usize,
    k_from: usize,
    k_to: usize,
    r_from: usize,
    r_to: usize,
) {
    let Some(net) = network() else {
        return;
    };
    for p in 0..2 {
        let sub_k = &net.ft_weights[feature_idx(p, us, KING, k_from)];
        let add_k = &net.ft_weights[feature_idx(p, us, KING, k_to)];
        let sub_r = &net.ft_weights[feature_idx(p, us, ROOK, r_from)];
        let add_r = &net.ft_weights[feature_idx(p, us, ROOK, r_to)];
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

/// Overflow-proof SIMD-friendly SCReLU evaluation from side-to-move's perspective (centipawns).
/// Processes 32-element blocks in pure 32-bit integer SIMD (`32 * 255^2 * 511 = 1.06B < i32::MAX`)
/// and widens only once per 32 elements into `i64` for zero overflow risk at QB=256 precision.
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
