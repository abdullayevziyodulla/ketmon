// Bitboard Tapered Evaluation with O(1) Lazy Eval, Pawn Hash Table, Pawn-Safe Mobility,
// Coordinated King Safety, Outposts, 7th-Rank Rooks, Mop-Up & 50-Move Progress Damping.
#[cfg(not(has_nnue))]
use crate::attacks::{bishop_attacks, queen_attacks, rook_attacks};
use crate::attacks::tables;
#[cfg(not(has_nnue))]
use crate::bitboard::{
    bit, black_pawn_attacks, pop_lsb, white_pawn_attacks, ADJACENT_FILES, FILES, RANK_3, RANK_4,
    RANK_5, RANK_6,
};
#[cfg(has_nnue)]
use crate::bitboard::{bit, pop_lsb, ADJACENT_FILES, FILES, RANK_3, RANK_4, RANK_5, RANK_6};
use crate::board::Board;
use crate::types::*;

const LAZY_MARGIN: i32 = 260;

const PASSED_MG: [i32; 8] = [0, 5, 10, 18, 34, 60, 95, 0];
const PASSED_EG: [i32; 8] = [0, 10, 18, 34, 64, 110, 175, 0];

const OUTPOST_WHITE: u64 = RANK_4 | RANK_5 | RANK_6;
const OUTPOST_BLACK: u64 = RANK_3 | RANK_4 | RANK_5;
const DARK_SQUARES: u64 = 0xAA55_AA55_AA55_AA55;

// 65,536-entry Pawn Structure Hash Table (~2 MB, ~95%+ hit rate, caches passed-pawn masks too)
const PAWN_TT_SIZE: usize = 1 << 16;
const PAWN_TT_MASK: usize = PAWN_TT_SIZE - 1;

#[derive(Copy, Clone, Default)]
struct PawnEntry {
    key: u64,
    w_passers: u64,
    b_passers: u64,
    mg: i16,
    eg: i16,
}

pub struct PawnTable {
    entries: Vec<PawnEntry>,
}

impl PawnTable {
    pub fn new() -> Self {
        PawnTable {
            entries: vec![PawnEntry::default(); PAWN_TT_SIZE],
        }
    }

    pub fn clear(&mut self) {
        self.entries.fill(PawnEntry::default());
    }

    #[inline(always)]
    fn probe_or_compute(&mut self, board: &Board, w_pawn_atk: u64, b_pawn_atk: u64) -> (i32, i32, u64, u64) {
        let key = board.pawn_hash;
        let idx = (key as usize) & PAWN_TT_MASK;
        let e = unsafe { *self.entries.get_unchecked(idx) };
        if e.key == key && key != 0 {
            return (e.mg as i32, e.eg as i32, e.w_passers, e.b_passers);
        }

        let (mg, eg, w_passers, b_passers) = eval_pawns(board, w_pawn_atk, b_pawn_atk);
        unsafe {
            *self.entries.get_unchecked_mut(idx) = PawnEntry {
                key,
                w_passers,
                b_passers,
                mg: mg as i16,
                eg: eg as i16,
            };
        }
        (mg, eg, w_passers, b_passers)
    }
}

fn eval_pawns(board: &Board, w_pawn_atk: u64, b_pawn_atk: u64) -> (i32, i32, u64, u64) {
    let wp = board.piece_bb(WHITE, PAWN);
    let bp = board.piece_bb(BLACK, PAWN);
    let t = tables();

    let mut mg = 0i32;
    let mut eg = 0i32;
    let mut w_passers = 0u64;
    let mut b_passers = 0u64;

    // Doubled & isolated pawns via file bitmasks
    for f in 0..8 {
        let file_mask = FILES[f];
        let wf = wp & file_mask;
        if wf != 0 {
            let cnt = wf.count_ones() as i32;
            if cnt > 1 {
                mg -= 11 * (cnt - 1);
                eg -= 18 * (cnt - 1);
            }
            if (wp & ADJACENT_FILES[f]) == 0 {
                mg -= 11 * cnt;
                eg -= 15 * cnt;
            }
        }
        let bf = bp & file_mask;
        if bf != 0 {
            let cnt = bf.count_ones() as i32;
            if cnt > 1 {
                mg += 11 * (cnt - 1);
                eg += 18 * (cnt - 1);
            }
            if (bp & ADJACENT_FILES[f]) == 0 {
                mg += 11 * cnt;
                eg += 15 * cnt;
            }
        }
    }

    // Connected / phalanx pawns (protected by friendly pawn)
    let w_conn = (wp & w_pawn_atk).count_ones() as i32;
    let b_conn = (bp & b_pawn_atk).count_ones() as i32;
    mg += (w_conn - b_conn) * 8;
    eg += (w_conn - b_conn) * 6;

    // Passed pawns (+ protected passed pawn bonus)
    let mut w_iter = wp;
    while w_iter != 0 {
        let sq = pop_lsb(&mut w_iter);
        if (t.passed_mask[WHITE][sq] & bp) == 0 {
            // Ensure no own pawn strictly ahead on same file
            let ahead_same = t.passed_mask[WHITE][sq] & FILES[sq & 7];
            if (ahead_same & wp) == 0 {
                w_passers |= bit(sq);
                let r = sq >> 3;
                mg += PASSED_MG[r];
                eg += PASSED_EG[r];
                if (w_pawn_atk & bit(sq)) != 0 {
                    mg += 10;
                    eg += 20;
                }
            }
        }
    }

    let mut b_iter = bp;
    while b_iter != 0 {
        let sq = pop_lsb(&mut b_iter);
        if (t.passed_mask[BLACK][sq] & wp) == 0 {
            let ahead_same = t.passed_mask[BLACK][sq] & FILES[sq & 7];
            if (ahead_same & bp) == 0 {
                b_passers |= bit(sq);
                let rel_r = 7 - (sq >> 3);
                mg -= PASSED_MG[rel_r];
                eg -= PASSED_EG[rel_r];
                if (b_pawn_atk & bit(sq)) != 0 {
                    mg -= 10;
                    eg -= 20;
                }
            }
        }
    }

    (mg, eg, w_passers, b_passers)
}

#[inline(always)]
fn chebyshev_dist(a: usize, b: usize) -> i32 {
    let dr = ((a >> 3) as i32 - (b >> 3) as i32).abs();
    let df = ((a & 7) as i32 - (b & 7) as i32).abs();
    dr.max(df)
}

#[inline(always)]
pub fn evaluate_exact(board: &mut Board, pawn_tt: &mut PawnTable) -> i32 {
    evaluate_inner(board, pawn_tt, -INF, INF, false)
}

#[inline(always)]
pub fn evaluate(board: &mut Board, pawn_tt: &mut PawnTable, alpha: i32, beta: i32) -> i32 {
    evaluate_inner(board, pawn_tt, alpha, beta, true)
}

#[inline(always)]
#[cfg(has_nnue)]
fn evaluate_inner(board: &mut Board, _pawn_tt: &mut PawnTable, _alpha: i32, _beta: i32, _allow_lazy: bool) -> i32 {
    let mut score = board.evaluate_nnue();
    // Material phase scaling: sharpen middlegame advantages and dampen endgame evals smoothly
    let phase = board.phase.clamp(0, 24);
    score = (score * (800 + phase * 12)) / 1024;

    // Endgame draw scaling (Opposite-Colored Bishops & lone minor with zero pawns)
    if phase <= 4 {
        let w_bishops = board.piece_bb(WHITE, BISHOP);
        let b_bishops = board.piece_bb(BLACK, BISHOP);
        if w_bishops.count_ones() == 1
            && b_bishops.count_ones() == 1
            && (board.piece_bb(WHITE, QUEEN)
                | board.piece_bb(BLACK, QUEEN)
                | board.piece_bb(WHITE, ROOK)
                | board.piece_bb(BLACK, ROOK)
                | board.piece_bb(WHITE, KNIGHT)
                | board.piece_bb(BLACK, KNIGHT))
                == 0
            && ((w_bishops & DARK_SQUARES) != 0) != ((b_bishops & DARK_SQUARES) != 0)
        {
            score = (score * 65) / 100;
        } else if phase <= 1 {
            let white_adv = if board.side == WHITE { score > 0 } else { score < 0 };
            let strong = if white_adv { WHITE } else { BLACK };
            if board.piece_bb(strong, PAWN) == 0 {
                let others = board.colors[strong] ^ bit(board.king_sq(strong));
                if others.count_ones() == 1
                    && (others & (board.piece_bb(strong, KNIGHT) | board.piece_bb(strong, BISHOP))) != 0
                {
                    score /= 8;
                }
            }
        }
    }

    // Smooth 50-move progress damping (Stockfish-style (200 - halfmove) / 200)
    if board.halfmove > 0 {
        let hm = (board.halfmove as i32).min(100);
        score = (score * (200 - hm)) / 200;
    }
    score.clamp(-MATE_THRESHOLD + 1, MATE_THRESHOLD - 1)
}

#[cfg(not(has_nnue))]
fn evaluate_inner(board: &mut Board, pawn_tt: &mut PawnTable, alpha: i32, beta: i32, allow_lazy: bool) -> i32 {
    // === PASS 1: O(1) Incremental Material + PeSTO + Bishop Pair ===
    let mut mg = board.mg;
    let mut eg = board.eg;

    let w_bishops = board.piece_bb(WHITE, BISHOP);
    let b_bishops = board.piece_bb(BLACK, BISHOP);
    if w_bishops.count_ones() >= 2 {
        mg += 30;
        eg += 48;
    }
    if b_bishops.count_ones() >= 2 {
        mg -= 30;
        eg -= 48;
    }

    let mg_phase = board.phase.min(24);
    let eg_phase = 24 - mg_phase;

    // Lazy Evaluation fast exit (only in quiescence when far outside alpha/beta)
    if allow_lazy && mg_phase > 6 && (alpha > -INF + 500 || beta < INF - 500) {
        let fast = (mg * mg_phase + eg * eg_phase) / 24;
        let lazy = if board.side == WHITE { fast } else { -fast } + 12;
        if lazy - LAZY_MARGIN >= beta || lazy + LAZY_MARGIN <= alpha {
            return lazy;
        }
    }

    // === PASS 2: Full Bitboard Positional Evaluation ===
    let wp = board.piece_bb(WHITE, PAWN);
    let bp = board.piece_bb(BLACK, PAWN);
    let all_pawns = wp | bp;
    let w_pawn_atk = white_pawn_attacks(wp);
    let b_pawn_atk = black_pawn_attacks(bp);

    let (pmg, peg, w_passers, b_passers) = pawn_tt.probe_or_compute(board, w_pawn_atk, b_pawn_atk);
    mg += pmg;
    eg += peg;

    // Pawn threats against enemy non-pawn pieces (calibrated mild bonus)
    let b_non_pawn = board.colors[BLACK] & !bp & !board.piece_bb(BLACK, KING);
    let w_non_pawn = board.colors[WHITE] & !wp & !board.piece_bb(WHITE, KING);
    let w_pawn_threats = (w_pawn_atk & b_non_pawn).count_ones() as i32;
    let b_pawn_threats = (b_pawn_atk & w_non_pawn).count_ones() as i32;
    mg += (w_pawn_threats - b_pawn_threats) * 18;
    eg += (w_pawn_threats - b_pawn_threats) * 14;

    let occ = board.occ();
    let t = tables();
    let wk_sq = board.king_sq(WHITE);
    let bk_sq = board.king_sq(BLACK);
    let wk_zone = t.king_zone[wk_sq];
    let bk_zone = t.king_zone[bk_sq];

    let w_safe = !board.colors[WHITE] & !b_pawn_atk;
    let b_safe = !board.colors[BLACK] & !w_pawn_atk;

    let mut w_atk_cnt = 0i32;
    let mut w_atk_wt = 0i32;
    let mut b_atk_cnt = 0i32;
    let mut b_atk_wt = 0i32;

    // White Knights
    let mut bb = board.piece_bb(WHITE, KNIGHT);
    while bb != 0 {
        let sq = pop_lsb(&mut bb);
        let atk = t.knight[sq];
        let mob = (atk & w_safe).count_ones() as i32;
        mg += (mob - 4) * 4;
        eg += (mob - 4) * 4;
        if (atk & bk_zone) != 0 {
            w_atk_cnt += 1;
            w_atk_wt += 2;
        }
        let b = bit(sq);
        if (b & OUTPOST_WHITE & w_pawn_atk & !b_pawn_atk) != 0 {
            mg += 20;
            eg += 12;
        }
    }

    // Black Knights
    bb = board.piece_bb(BLACK, KNIGHT);
    while bb != 0 {
        let sq = pop_lsb(&mut bb);
        let atk = t.knight[sq];
        let mob = (atk & b_safe).count_ones() as i32;
        mg -= (mob - 4) * 4;
        eg -= (mob - 4) * 4;
        if (atk & wk_zone) != 0 {
            b_atk_cnt += 1;
            b_atk_wt += 2;
        }
        let b = bit(sq);
        if (b & OUTPOST_BLACK & b_pawn_atk & !w_pawn_atk) != 0 {
            mg -= 20;
            eg -= 12;
        }
    }

    // White Bishops
    bb = w_bishops;
    while bb != 0 {
        let sq = pop_lsb(&mut bb);
        let atk = bishop_attacks(sq, occ);
        let mob = (atk & w_safe).count_ones() as i32;
        mg += (mob - 6) * 4;
        eg += (mob - 6) * 4;
        if (atk & bk_zone) != 0 {
            w_atk_cnt += 1;
            w_atk_wt += 2;
        }
    }

    // Black Bishops
    bb = b_bishops;
    while bb != 0 {
        let sq = pop_lsb(&mut bb);
        let atk = bishop_attacks(sq, occ);
        let mob = (atk & b_safe).count_ones() as i32;
        mg -= (mob - 6) * 4;
        eg -= (mob - 6) * 4;
        if (atk & wk_zone) != 0 {
            b_atk_cnt += 1;
            b_atk_wt += 2;
        }
    }

    // White Rooks
    let bk_rank = bk_sq >> 3;
    let wk_rank = wk_sq >> 3;
    bb = board.piece_bb(WHITE, ROOK);
    while bb != 0 {
        let sq = pop_lsb(&mut bb);
        let atk = rook_attacks(sq, occ);
        let mob = (atk & w_safe).count_ones() as i32;
        mg += (mob - 7) * 2;
        eg += (mob - 7) * 3;
        if (atk & bk_zone) != 0 {
            w_atk_cnt += 1;
            w_atk_wt += 3;
        }
        let fmask = FILES[sq & 7];
        if (wp & fmask) == 0 {
            if (bp & fmask) == 0 {
                mg += 22;
                eg += 12;
            } else {
                mg += 11;
                eg += 6;
            }
        }
        if (sq >> 3) == 6 && bk_rank == 7 {
            mg += 20;
            eg += 30;
        }
    }

    // Black Rooks
    bb = board.piece_bb(BLACK, ROOK);
    while bb != 0 {
        let sq = pop_lsb(&mut bb);
        let atk = rook_attacks(sq, occ);
        let mob = (atk & b_safe).count_ones() as i32;
        mg -= (mob - 7) * 2;
        eg -= (mob - 7) * 3;
        if (atk & wk_zone) != 0 {
            b_atk_cnt += 1;
            b_atk_wt += 3;
        }
        let fmask = FILES[sq & 7];
        if (bp & fmask) == 0 {
            if (wp & fmask) == 0 {
                mg -= 22;
                eg -= 12;
            } else {
                mg -= 11;
                eg -= 6;
            }
        }
        if (sq >> 3) == 1 && wk_rank == 0 {
            mg -= 20;
            eg -= 30;
        }
    }

    // White Queens
    bb = board.piece_bb(WHITE, QUEEN);
    while bb != 0 {
        let sq = pop_lsb(&mut bb);
        let atk = queen_attacks(sq, occ);
        let mob = (atk & w_safe).count_ones() as i32;
        mg += (mob - 14) * 1;
        eg += (mob - 14) * 2;
        if (atk & bk_zone) != 0 {
            w_atk_cnt += 1;
            w_atk_wt += 5;
        }
    }

    // Black Queens
    bb = board.piece_bb(BLACK, QUEEN);
    while bb != 0 {
        let sq = pop_lsb(&mut bb);
        let atk = queen_attacks(sq, occ);
        let mob = (atk & b_safe).count_ones() as i32;
        mg -= (mob - 14) * 1;
        eg -= (mob - 14) * 2;
        if (atk & wk_zone) != 0 {
            b_atk_cnt += 1;
            b_atk_wt += 5;
        }
    }

    // Coordinated King Safety
    if w_atk_cnt >= 2 {
        mg += ((w_atk_wt * w_atk_wt * 3) / 4).min(260);
    }
    if b_atk_cnt >= 2 {
        mg -= ((b_atk_wt * b_atk_wt * 3) / 4).min(260);
    }

    // Middlegame King Pawn Shield + Open-File-Near-King Penalty
    let wk_file = wk_sq & 7;
    if wk_rank <= 1 && (wk_file <= 2 || wk_file >= 5) {
        for f in wk_file.saturating_sub(1)..=(wk_file + 1).min(7) {
            if (wp & bit((wk_rank + 1) * 8 + f)) != 0 {
                mg += 13;
            } else if wk_rank == 0 && (wp & bit(16 + f)) != 0 {
                mg += 6;
            } else if (all_pawns & FILES[f]) == 0 {
                mg -= 18;
            } else if (wp & FILES[f]) == 0 {
                mg -= 12;
            }
        }
    }
    let bk_file = bk_sq & 7;
    if bk_rank >= 6 && (bk_file <= 2 || bk_file >= 5) {
        for f in bk_file.saturating_sub(1)..=(bk_file + 1).min(7) {
            if (bp & bit((bk_rank - 1) * 8 + f)) != 0 {
                mg -= 13;
            } else if bk_rank == 7 && (bp & bit(40 + f)) != 0 {
                mg -= 6;
            } else if (all_pawns & FILES[f]) == 0 {
                mg += 18;
            } else if (bp & FILES[f]) == 0 {
                mg += 12;
            }
        }
    }

    // Dynamic Passed-Pawn Endgame Terms (King proximity, unblocked push, rook behind passer)
    if w_passers != 0 || b_passers != 0 {
        let w_rooks = board.piece_bb(WHITE, ROOK);
        let b_rooks = board.piece_bb(BLACK, ROOK);

        let mut p = w_passers;
        while p != 0 {
            let sq = pop_lsb(&mut p);
            let r = sq >> 3;
            if r >= 3 {
                let push_sq = sq + 8;
                let w = (r as i32 - 2) * 3;
                eg += chebyshev_dist(bk_sq, push_sq) * w;
                eg -= chebyshev_dist(wk_sq, push_sq) * (w / 2);
                if (occ & bit(push_sq)) == 0 {
                    mg += w;
                    eg += w * 2;
                }
            }
            let behind = FILES[sq & 7] & ((1u64 << sq).wrapping_sub(1));
            if (w_rooks & behind) != 0 {
                mg += 10;
                eg += 20;
            }
            if (b_rooks & behind) != 0 {
                mg -= 5;
                eg -= 12;
            }
        }

        p = b_passers;
        while p != 0 {
            let sq = pop_lsb(&mut p);
            let rel_r = 7 - (sq >> 3);
            if rel_r >= 3 {
                let push_sq = sq - 8;
                let w = (rel_r as i32 - 2) * 3;
                eg -= chebyshev_dist(wk_sq, push_sq) * w;
                eg += chebyshev_dist(bk_sq, push_sq) * (w / 2);
                if (occ & bit(push_sq)) == 0 {
                    mg -= w;
                    eg -= w * 2;
                }
            }
            let behind = FILES[sq & 7] & (!0u64 << (sq + 1));
            if (b_rooks & behind) != 0 {
                mg -= 10;
                eg -= 20;
            }
            if (w_rooks & behind) != 0 {
                mg += 5;
                eg += 12;
            }
        }
    }

    let mut score = (mg * mg_phase + eg * eg_phase) / 24;

    // Opposite-Colored Bishops endgame draw scaling
    if mg_phase <= 4
        && w_bishops.count_ones() == 1
        && b_bishops.count_ones() == 1
        && (board.piece_bb(WHITE, QUEEN)
            | board.piece_bb(BLACK, QUEEN)
            | board.piece_bb(WHITE, ROOK)
            | board.piece_bb(BLACK, ROOK)
            | board.piece_bb(WHITE, KNIGHT)
            | board.piece_bb(BLACK, KNIGHT))
            == 0
        && ((w_bishops & DARK_SQUARES) != 0) != ((b_bishops & DARK_SQUARES) != 0)
    {
        score = (score * 58) / 100;
    }

    // Lone minor piece with zero pawns cannot force checkmate
    if score > 0 && wp == 0 {
        let w_others = board.colors[WHITE] ^ bit(wk_sq);
        if w_others.count_ones() == 1 && (w_others & (board.piece_bb(WHITE, KNIGHT) | w_bishops)) != 0 {
            score /= 8;
        }
    } else if score < 0 && bp == 0 {
        let b_others = board.colors[BLACK] ^ bit(bk_sq);
        if b_others.count_ones() == 1 && (b_others & (board.piece_bb(BLACK, KNIGHT) | b_bishops)) != 0 {
            score /= 8;
        }
    }

    // Endgame mop-up (push lone king to edge + bring friendly king close)
    if mg_phase <= 6 {
        let w_cnt = board.colors[WHITE].count_ones();
        let b_cnt = board.colors[BLACK].count_ones();
        if score > 250 && b_cnt <= 2 {
            let kdist = (wk_rank as i32 - bk_rank as i32).abs()
                + (wk_file as i32 - bk_file as i32).abs();
            score += t.center_dist[bk_sq] * 12 + (14 - kdist) * 5;
        } else if score < -250 && w_cnt <= 2 {
            let kdist = (wk_rank as i32 - bk_rank as i32).abs()
                + (wk_file as i32 - bk_file as i32).abs();
            score -= t.center_dist[wk_sq] * 12 + (14 - kdist) * 5;
        }
    }

    // 50-move progress damping so winning side pushes pawns/trades instead of shuffling
    if board.halfmove >= 14 && board.halfmove < 100 {
        score = (score * (100 - board.halfmove as i32)) / 100;
    }

    if board.side == WHITE {
        score + 12
    } else {
        -score + 12
    }
}
