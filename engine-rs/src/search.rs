// High-speed PVS Alpha-Beta Search Engine (Ketmon 2.1):
// Iterative Deepening, Aspiration Windows, TT-backed Quiescence (delta + SEE),
// Singular Extensions + Multi-Cut, IIR, RFP, Razoring, NMP, LMP, Futility, History Pruning,
// Main-Search SEE Pruning, Logarithmic LMR, Killers, Countermoves,
// Main + 1-ply/2-ply Continuation History Gravity, Capture History,
// Pawn Correction History (corrhist), and Node-Fraction/Stability Smart Time Management.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use crate::board::Board;
use crate::book::probe_book;
use crate::eval::{evaluate, evaluate_exact, PawnTable};
use crate::movegen::{generate_moves, MoveList};
use crate::see::see;
use crate::tt::{TranspositionTable, EVAL_NONE, TT_EXACT, TT_LOWER, TT_NONE, TT_UPPER};
use crate::types::*;

const MVV_VAL: [i32; 7] = [100, 320, 330, 500, 900, 20_000, 0];
const HISTORY_MAX: i32 = 16_384;

// 1-ply Continuation history: [prev_piece (6)][prev_to (64)][cur_piece (6)][cur_to (64)] (~288 KB, L2-friendly)
const CONT_HIST_STRIDE: usize = 6 * 64;
const CONT_HIST_LEN: usize = 6 * 64 * CONT_HIST_STRIDE;

// Pawn correction history: [side (2)][pawn_hash & 16383]
const CORR_SIZE: usize = 1 << 14;
const CORR_MASK: usize = CORR_SIZE - 1;
const CORR_GRAIN: i32 = 256;
const CORR_MAX: i32 = CORR_GRAIN * 96;

static LMR_TABLE: OnceLock<[[i32; 64]; 64]> = OnceLock::new();

#[inline(always)]
fn lmr_table() -> &'static [[i32; 64]; 64] {
    LMR_TABLE.get_or_init(|| {
        let mut t = [[0i32; 64]; 64];
        for d in 1..64 {
            for m in 1..64 {
                t[d][m] = (0.65 + ((d as f64).ln() * (m as f64).ln()) / 2.25)
                    .floor()
                    .max(0.0) as i32;
            }
        }
        t
    })
}

#[inline(always)]
fn cont_base(prev_piece: usize, prev_to: usize) -> usize {
    (prev_piece * 64 + prev_to) * CONT_HIST_STRIDE
}

#[derive(Clone, Default)]
pub struct SearchOptions {
    pub depth: Option<i32>,
    pub movetime_ms: Option<u64>,
    pub wtime_ms: Option<u64>,
    pub btime_ms: Option<u64>,
    pub winc_ms: Option<u64>,
    pub binc_ms: Option<u64>,
    pub movestogo: Option<u64>,
    pub max_nodes: Option<u64>,
    pub multi_pv: usize,
    pub infinite: bool,
    pub use_book: bool,
    pub emit_uci: bool,
}

#[derive(Clone)]
pub struct SearchResult {
    pub best_move: Move,
    pub score: i32,
    pub depth: i32,
    pub nodes: u64,
    pub time_ms: u64,
    pub pv: Vec<Move>,
    pub book: bool,
}

pub struct Searcher {
    pub tt: TranspositionTable,
    pub pawn_tt: PawnTable,
    pub own_book: bool,
    pub multi_pv: usize,

    // Heuristics
    killers: [[Move; 2]; MAX_PLY + 4],
    history: [[[i32; 64]; 64]; 2],
    counter_moves: [[[Move; 64]; 64]; 2],
    cap_history: [[[i32; 6]; 64]; 6], // [attacker][to][captured]
    cont_history: Vec<i16>,           // 1-ply & 2-ply continuation history (~576 KB)
    pawn_corr: Vec<[i32; CORR_SIZE]>, // Pawn correction history (~128 KB)

    // Per-ply search stacks
    pv_table: [[Move; MAX_PLY + 4]; MAX_PLY + 4],
    pv_len: [usize; MAX_PLY + 4],
    static_eval: [i32; MAX_PLY + 4],
    move_stack: [Move; MAX_PLY + 4],
    piece_stack: [u8; MAX_PLY + 4],
    excluded: [Move; MAX_PLY + 4],
    root_excluded: [Move; 16],
    root_excluded_len: usize,
    root_nodes: [[u64; 64]; 64],

    // Control & stats
    nodes: u64,
    seldepth: usize,
    stopped: bool,
    completed_depth: i32,
    start_time: Instant,
    soft_limit_ms: u64,
    hard_limit_ms: u64,
    max_nodes: u64,
    external_stop: Arc<AtomicBool>,
}

impl Searcher {
    pub fn new(hash_mb: usize, external_stop: Arc<AtomicBool>) -> Self {
        Searcher {
            tt: TranspositionTable::new(hash_mb),
            pawn_tt: PawnTable::new(),
            own_book: true,
            multi_pv: 1,
            killers: [[Move::NONE; 2]; MAX_PLY + 4],
            history: [[[0; 64]; 64]; 2],
            counter_moves: [[[Move::NONE; 64]; 64]; 2],
            cap_history: [[[0; 6]; 64]; 6],
            cont_history: vec![0i16; CONT_HIST_LEN],
            pawn_corr: vec![[0i32; CORR_SIZE]; 2],
            pv_table: [[Move::NONE; MAX_PLY + 4]; MAX_PLY + 4],
            pv_len: [0; MAX_PLY + 4],
            static_eval: [-INF; MAX_PLY + 4],
            move_stack: [Move::NONE; MAX_PLY + 4],
            piece_stack: [NO_PIECE; MAX_PLY + 4],
            excluded: [Move::NONE; MAX_PLY + 4],
            root_excluded: [Move::NONE; 16],
            root_excluded_len: 0,
            root_nodes: [[0; 64]; 64],
            nodes: 0,
            seldepth: 0,
            stopped: false,
            completed_depth: 0,
            start_time: Instant::now(),
            soft_limit_ms: u64::MAX,
            hard_limit_ms: u64::MAX,
            max_nodes: u64::MAX,
            external_stop,
        }
    }

    pub fn clear(&mut self) {
        self.tt.clear();
        self.pawn_tt.clear();
        self.killers = [[Move::NONE; 2]; MAX_PLY + 4];
        self.history = [[[0; 64]; 64]; 2];
        self.counter_moves = [[[Move::NONE; 64]; 64]; 2];
        self.cap_history = [[[0; 6]; 64]; 6];
        self.cont_history.fill(0);
        for side in 0..2 {
            self.pawn_corr[side].fill(0);
        }
    }

    fn age_heuristics(&mut self) {
        self.killers = [[Move::NONE; 2]; MAX_PLY + 4];
        for c in 0..2 {
            for f in 0..64 {
                for t in 0..64 {
                    self.history[c][f][t] >>= 1;
                }
            }
        }
        for a in 0..6 {
            for t in 0..64 {
                for v in 0..6 {
                    self.cap_history[a][t][v] >>= 1;
                }
            }
        }
    }

    #[inline(always)]
    fn adjust_eval(&self, side: usize, pawn_hash: u64, raw_eval: i32) -> i32 {
        let corr = self.pawn_corr[side][(pawn_hash as usize) & CORR_MASK] / CORR_GRAIN;
        (raw_eval + corr).clamp(-MATE_THRESHOLD + 1, MATE_THRESHOLD - 1)
    }

    #[inline(always)]
    fn update_pawn_corr(&mut self, side: usize, pawn_hash: u64, diff: i32, depth: i32) {
        let weight = (depth + 1).min(12);
        let entry = &mut self.pawn_corr[side][(pawn_hash as usize) & CORR_MASK];
        let scaled_diff = (diff * CORR_GRAIN).clamp(-CORR_MAX, CORR_MAX);
        let new_val = (*entry * (256 - weight) + scaled_diff * weight) / 256;
        *entry = new_val.clamp(-CORR_MAX, CORR_MAX);
    }

    #[inline(always)]
    fn update_history(&mut self, color: usize, from: usize, to: usize, delta: i32) {
        let clamped = delta.clamp(-HISTORY_MAX, HISTORY_MAX);
        let cur = &mut self.history[color][from][to];
        *cur += clamped - (*cur * clamped.abs()) / HISTORY_MAX;
    }

    #[inline(always)]
    fn cont_base_for_ply(&self, ply: usize) -> Option<usize> {
        if ply >= 1 {
            let p1 = self.piece_stack[ply - 1] as usize;
            let m1 = self.move_stack[ply - 1];
            if p1 < 6 && !m1.is_none() {
                return Some(cont_base(p1, m1.to_sq()));
            }
        }
        None
    }

    #[inline(always)]
    fn update_quiet_histories(&mut self, us: usize, cont_b: Option<usize>, mv: Move, cur_piece: usize, delta: i32) {
        let from = mv.from_sq();
        let to = mv.to_sq();
        self.update_history(us, from, to, delta);
        if let Some(base) = cont_b {
            if cur_piece < 6 {
                let idx = base + cur_piece * 64 + to;
                let clamped = delta.clamp(-HISTORY_MAX, HISTORY_MAX);
                let cur = unsafe { *self.cont_history.get_unchecked(idx) } as i32;
                let next = (cur + clamped - (cur * clamped.abs()) / HISTORY_MAX).clamp(-HISTORY_MAX, HISTORY_MAX);
                unsafe {
                    *self.cont_history.get_unchecked_mut(idx) = next as i16;
                }
            }
        }
    }

    #[inline(always)]
    fn update_cap_history(&mut self, attacker: usize, to: usize, victim: usize, delta: i32) {
        let clamped = delta.clamp(-HISTORY_MAX, HISTORY_MAX);
        let cur = &mut self.cap_history[attacker][to][victim];
        *cur += clamped - (*cur * clamped.abs()) / HISTORY_MAX;
    }

    #[inline(always)]
    fn check_time(&mut self) -> bool {
        if self.external_stop.load(Ordering::Relaxed) {
            self.stopped = true;
            return true;
        }
        if self.nodes >= self.max_nodes {
            self.stopped = true;
            return true;
        }
        if self.completed_depth >= 1 && self.start_time.elapsed().as_millis() as u64 >= self.hard_limit_ms {
            self.stopped = true;
            return true;
        }
        false
    }

    fn score_moves(
        &self,
        board: &Board,
        list: &mut MoveList,
        tt_move: Move,
        ply: usize,
        counter: Move,
        cont_b: Option<usize>,
    ) {
        let k1 = self.killers[ply][0];
        let k2 = self.killers[ply][1];
        let us = board.side;
        let cont_slice: Option<&[i16]> = cont_b.map(|b| &self.cont_history[b..b + CONT_HIST_STRIDE]);

        for i in 0..list.len {
            let m = list.moves[i];
            if m == tt_move {
                list.scores[i] = 2_000_000;
            } else if m.is_tactical() {
                let from = m.from_sq();
                let to = m.to_sq();
                let attacker = board.mailbox[from] as usize;
                let victim = if m.flag() == FLAG_EN_PASSANT {
                    PAWN
                } else {
                    board.mailbox[to] as usize
                };
                let vic_val = MVV_VAL[victim];
                let att_val = MVV_VAL[attacker];
                let promo_bonus = if m.is_promo() { MVV_VAL[m.promo_piece()] } else { 0 };
                let ch = if victim < 6 { self.cap_history[attacker][to][victim] / 16 } else { 0 };

                if m.is_promo() || vic_val >= att_val {
                    list.scores[i] = 1_000_000 + vic_val * 10 - att_val + promo_bonus + ch;
                } else {
                    let s = see(board, m);
                    if s >= 0 {
                        list.scores[i] = 1_000_000 + s + vic_val * 4 - att_val + ch;
                    } else {
                        list.scores[i] = -100_000 + s + ch;
                    }
                }
            } else if m == k1 {
                list.scores[i] = 900_000;
            } else if m == k2 {
                list.scores[i] = 850_000;
            } else if m == counter && !counter.is_none() {
                list.scores[i] = 800_000;
            } else {
                let from = m.from_sq();
                let to = m.to_sq();
                let mut sc = self.history[us][from][to];
                if let Some(cs) = cont_slice {
                    let pc = board.mailbox[from] as usize;
                    if pc < 6 {
                        sc += unsafe { *cs.get_unchecked(pc * 64 + to) } as i32;
                    }
                }
                list.scores[i] = sc;
            }
        }
    }

    fn quiesce(&mut self, board: &mut Board, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.nodes += 1;
        if (self.nodes & 1023) == 0 && self.check_time() {
            return 0;
        }
        if ply > self.seldepth {
            self.seldepth = ply;
        }
        if ply >= MAX_PLY {
            let raw = evaluate_exact(board, &mut self.pawn_tt);
            return self.adjust_eval(board.side, board.pawn_hash, raw);
        }

        let is_pv = beta - alpha > 1;
        let orig_alpha = alpha;

        // Probe TT in Quiescence Search
        let mut tt_move = Move::NONE;
        let mut tt_eval = EVAL_NONE;
        if let Some(hit) = self.tt.probe(board.hash, ply) {
            tt_move = hit.mv;
            tt_eval = hit.eval;
            if !is_pv {
                if hit.bound == TT_EXACT {
                    return hit.score;
                }
                if hit.bound == TT_LOWER && hit.score >= beta {
                    return hit.score;
                }
                if hit.bound == TT_UPPER && hit.score <= alpha {
                    return hit.score;
                }
            }
        }

        let in_check = board.in_check();
        let mut best_score = -INF;
        let mut stand_pat = -INF;

        if !in_check {
            stand_pat = if tt_eval != EVAL_NONE {
                self.adjust_eval(board.side, board.pawn_hash, tt_eval)
            } else {
                let raw = evaluate(board, &mut self.pawn_tt, alpha - 160, beta + 160);
                self.adjust_eval(board.side, board.pawn_hash, raw)
            };
            best_score = stand_pat;
            if stand_pat >= beta {
                return stand_pat;
            }
            if stand_pat > alpha {
                alpha = stand_pat;
            }
        }

        let mut list = MoveList::new();
        generate_moves(board, &mut list, !in_check);
        self.score_moves(board, &mut list, tt_move, ply, Move::NONE, None);

        let mut legal_count = 0;
        let mut best_move = Move::NONE;

        for i in 0..list.len {
            let m = list.pick_next(i);

            if !in_check && !m.is_promo() && m.is_capture() {
                let victim = if m.flag() == FLAG_EN_PASSANT {
                    PAWN
                } else {
                    board.mailbox[m.to_sq()] as usize
                };
                // Delta pruning
                if stand_pat + MVV_VAL[victim] + 200 < alpha {
                    continue;
                }
                // SEE pruning: skip losing captures in qsearch
                if list.scores[i] < 0 {
                    continue;
                }
            }

            if !board.make_move(m) {
                continue;
            }
            legal_count += 1;

            let score = -self.quiesce(board, -beta, -alpha, ply + 1);
            board.unmake_move();

            if self.stopped {
                return 0;
            }
            if score > best_score {
                best_score = score;
                best_move = m;
                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }

        if in_check && legal_count == 0 {
            return -MATE_SCORE + ply as i32;
        }

        if !best_move.is_none() || in_check {
            let bound = if best_score <= orig_alpha {
                TT_UPPER
            } else if best_score >= beta {
                TT_LOWER
            } else {
                TT_EXACT
            };
            self.tt.store(board.hash, 0, best_score, tt_eval, bound, best_move, ply);
        }

        best_score
    }

    fn negamax(
        &mut self,
        board: &mut Board,
        mut depth: i32,
        mut alpha: i32,
        mut beta: i32,
        ply: usize,
        allow_null: bool,
    ) -> i32 {
        self.pv_len[ply] = ply;

        if self.stopped {
            return 0;
        }
        if (self.nodes & 1023) == 0 && self.check_time() {
            return 0;
        }

        let is_root = ply == 0;
        let is_pv = beta - alpha > 1;
        let excluded = self.excluded[ply];

        if !is_root {
            if board.is_draw() {
                return 0;
            }
            // Mate distance pruning
            let mating = MATE_SCORE - ply as i32;
            if mating < beta {
                beta = mating;
                if alpha >= mating {
                    return mating;
                }
            }
            let mated = -MATE_SCORE + ply as i32;
            if mated > alpha {
                alpha = mated;
                if beta <= mated {
                    return mated;
                }
            }
        }

        if ply >= MAX_PLY {
            let raw = evaluate_exact(board, &mut self.pawn_tt);
            return self.adjust_eval(board.side, board.pawn_hash, raw);
        }

        let in_check = board.in_check();
        if in_check && depth < (MAX_PLY as i32 - 4) {
            depth += 1;
        }

        if depth <= 0 {
            return self.quiesce(board, alpha, beta, ply);
        }

        self.nodes += 1;
        if ply > self.seldepth {
            self.seldepth = ply;
        }

        let orig_alpha = alpha;

        // Transposition Table probe
        let mut tt_move = Move::NONE;
        let mut tt_score = -INF;
        let mut tt_eval = EVAL_NONE;
        let mut tt_depth = -1;
        let mut tt_bound = TT_NONE;

        if excluded.is_none() {
            if let Some(hit) = self.tt.probe(board.hash, ply) {
                tt_move = hit.mv;
                tt_score = hit.score;
                tt_eval = hit.eval;
                tt_depth = hit.depth;
                tt_bound = hit.bound;

                if !is_pv && !is_root && tt_depth >= depth {
                    if tt_bound == TT_EXACT {
                        return tt_score;
                    }
                    if tt_bound == TT_LOWER && tt_score >= beta {
                        return tt_score;
                    }
                    if tt_bound == TT_UPPER && tt_score <= alpha {
                        return tt_score;
                    }
                }
            }
        }

        // Internal Iterative Reductions (IIR)
        if !in_check && excluded.is_none() && depth >= 4 && tt_move.is_none() {
            depth -= 1;
        }

        // Static evaluation (cached in TT + adjusted by pawn correction history + refined by TT score)
        let raw_eval;
        let corrected_eval;
        let eval;
        let improving;
        if in_check {
            raw_eval = EVAL_NONE;
            corrected_eval = -INF;
            eval = -INF;
            self.static_eval[ply] = -INF;
            improving = false;
        } else {
            raw_eval = if tt_eval != EVAL_NONE {
                tt_eval
            } else {
                evaluate_exact(board, &mut self.pawn_tt)
            };
            corrected_eval = self.adjust_eval(board.side, board.pawn_hash, raw_eval);
            self.static_eval[ply] = corrected_eval;
            improving =
                ply >= 2 && self.static_eval[ply - 2] != -INF && corrected_eval > self.static_eval[ply - 2];

            // Refine eval using TT score bound if tighter
            let mut refined = corrected_eval;
            if tt_bound != TT_NONE && tt_score.abs() < MATE_THRESHOLD {
                if tt_bound == TT_EXACT
                    || (tt_bound == TT_LOWER && tt_score > refined)
                    || (tt_bound == TT_UPPER && tt_score < refined)
                {
                    refined = tt_score;
                }
            }
            eval = refined;
        }

        // Pre-loop pruning (non-PV, non-check, non-singular)
        if !in_check && !is_pv && excluded.is_none() {
            // Reverse Futility Pruning (Static Null Move Pruning)
            if depth <= 5 && beta.abs() < MATE_THRESHOLD {
                let rfp_margin = (if improving { 70 } else { 90 }) * depth;
                if eval - rfp_margin >= beta {
                    return eval;
                }
            }

            // Razoring at shallow depth when far below alpha
            if depth <= 2 && alpha.abs() < MATE_THRESHOLD {
                if eval + 260 * depth <= alpha {
                    let q = self.quiesce(board, alpha, beta, ply);
                    if q <= alpha {
                        return q;
                    }
                }
            }

            // Null Move Pruning
            if allow_null && depth >= 3 && eval >= beta && board.has_non_pawn_material(board.side) {
                let r = 2 + depth / 4 + ((eval - beta) / 200).min(2);
                self.move_stack[ply] = Move::NONE;
                self.piece_stack[ply] = NO_PIECE;
                board.make_null_move();
                let null_score = -self.negamax(board, depth - 1 - r, -beta, -beta + 1, ply + 1, false);
                board.unmake_null_move();
                if self.stopped {
                    return 0;
                }
                if null_score >= beta && null_score < MATE_THRESHOLD {
                    return beta;
                }
            }
        }

        let prev_move = if ply > 0 { self.move_stack[ply - 1] } else { Move::NONE };
        let counter_move = if !prev_move.is_none() {
            self.counter_moves[board.side ^ 1][prev_move.from_sq()][prev_move.to_sq()]
        } else {
            Move::NONE
        };
        let cont_b = self.cont_base_for_ply(ply);

        let mut list = MoveList::new();
        generate_moves(board, &mut list, false);
        self.score_moves(board, &mut list, tt_move, ply, counter_move, cont_b);

        let mut quiets = [(Move::NONE, NO_PIECE); MAX_MOVES];
        let mut quiet_count = 0usize;
        let mut captures = [(0usize, 0usize, 0usize); MAX_MOVES]; // (attacker, to, victim)
        let mut cap_count = 0usize;

        let mut best_score = -INF;
        let mut best_move = Move::NONE;
        let mut legal_moves = 0i32;

        const FUTILITY_MARGINS: [i32; 4] = [0, 110, 220, 340];
        let can_futility = !in_check && !is_pv && depth <= 3 && alpha.abs() < MATE_THRESHOLD;

        let k1 = self.killers[ply][0];
        let k2 = self.killers[ply][1];
        let lmr = lmr_table();
        let us = board.side;

        for i in 0..list.len {
            let m = list.pick_next(i);
            if m == excluded {
                continue;
            }
            if is_root && self.root_excluded_len > 0 {
                if self.root_excluded[..self.root_excluded_len].contains(&m) {
                    continue;
                }
            }

            let is_capture = m.is_capture();
            let is_promo = m.is_promo();
            let is_quiet = !is_capture && !is_promo;
            let attacker_before = board.mailbox[m.from_sq()] as usize;

            // Main-search low-depth pruning
            if !is_root && !is_pv && !in_check && legal_moves > 0 && depth <= 4 {
                // Late Move Pruning (LMP)
                let lmp_limit = if improving {
                    (5 + depth * depth) as usize
                } else {
                    (3 + depth * depth) as usize
                };
                if is_quiet
                    && depth <= 3
                    && quiet_count >= lmp_limit
                    && m != k1
                    && m != k2
                    && m != counter_move
                {
                    continue;
                }
                // Main-search SEE pruning for losing captures
                if is_capture && !is_promo && list.scores[i] < 0 && see(board, m) < -65 * depth {
                    continue;
                }
            }

            // Singular Extension & Multi-Cut at depth >= 7
            let mut extension = 0i32;
            if !is_root
                && excluded.is_none()
                && m == tt_move
                && depth >= 7
                && ply < MAX_PLY - 6
                && tt_bound != TT_UPPER
                && tt_depth >= depth - 3
                && tt_score.abs() < MATE_THRESHOLD
            {
                let singular_beta = (tt_score - 2 * depth).max(-MATE_THRESHOLD + 1);
                let singular_depth = (depth - 1) / 2;
                self.excluded[ply] = m;
                let s_score = self.negamax(board, singular_depth, singular_beta - 1, singular_beta, ply, false);
                self.excluded[ply] = Move::NONE;
                if self.stopped {
                    return 0;
                }
                if s_score < singular_beta {
                    extension = 1;
                } else if singular_beta >= beta {
                    return singular_beta; // Multi-Cut pruning
                }
            }

            let victim_before = if m.flag() == FLAG_EN_PASSANT {
                PAWN
            } else {
                board.mailbox[m.to_sq()] as usize
            };

            if !board.make_move(m) {
                continue;
            }
            legal_moves += 1;
            self.move_stack[ply] = m;
            self.piece_stack[ply] = attacker_before as u8;

            let gives_check = board.in_check();

            // Futility pruning for quiet non-checking moves
            if can_futility
                && legal_moves > 1
                && is_quiet
                && !gives_check
                && extension == 0
                && eval + FUTILITY_MARGINS[depth as usize] <= alpha
            {
                board.unmake_move();
                continue;
            }

            if is_quiet {
                quiets[quiet_count] = (m, attacker_before as u8);
                quiet_count += 1;
            } else if is_capture && victim_before < 6 {
                captures[cap_count] = (attacker_before, m.to_sq(), victim_before);
                cap_count += 1;
            }

            let root_nodes_before = if is_root { self.nodes } else { 0 };
            let next_depth = depth - 1 + extension;
            let score;
            if legal_moves == 1 {
                score = -self.negamax(board, next_depth, -beta, -alpha, ply + 1, true);
            } else {
                let mut reduction = 0i32;
                if depth >= 3
                    && legal_moves >= 3
                    && is_quiet
                    && !in_check
                    && !gives_check
                    && extension == 0
                    && m.flag() != FLAG_CASTLE_KING
                    && m.flag() != FLAG_CASTLE_QUEEN
                {
                    let mut r = lmr[(depth as usize).min(63)][(legal_moves as usize).min(63)];
                    if is_pv {
                        r -= 1;
                    }
                    if !improving {
                        r += 1;
                    }
                    if m == k1 || m == k2 || m == counter_move {
                        r -= 1;
                    }
                    let mut h = self.history[us][m.from_sq()][m.to_sq()];
                    if let Some(base) = cont_b {
                        if attacker_before < 6 {
                            h += unsafe { *self.cont_history.get_unchecked(base + attacker_before * 64 + m.to_sq()) }
                                as i32;
                        }
                    }
                    r -= (h / 6000).clamp(-2, 2);
                    reduction = r.clamp(0, (next_depth - 1).max(0));
                }

                // Zero-window PVS scout search
                let mut s = -self.negamax(board, next_depth - reduction, -alpha - 1, -alpha, ply + 1, true);

                // Re-search at full depth if LMR beat alpha
                if reduction > 0 && s > alpha && !self.stopped {
                    s = -self.negamax(board, next_depth, -alpha - 1, -alpha, ply + 1, true);
                }

                // Re-search full window if zero-window beat alpha inside PV window
                if s > alpha && s < beta && !self.stopped {
                    s = -self.negamax(board, next_depth, -beta, -alpha, ply + 1, true);
                }
                score = s;
            }

            board.unmake_move();
            if self.stopped {
                return 0;
            }

            if is_root {
                self.root_nodes[m.from_sq()][m.to_sq()] += self.nodes - root_nodes_before;
            }

            if score > best_score {
                best_score = score;
                best_move = m;

                if score > alpha {
                    alpha = score;

                    // Update triangular PV
                    let child_len = self.pv_len[ply + 1];
                    self.pv_table[ply][ply] = m;
                    for j in (ply + 1)..child_len {
                        self.pv_table[ply][j] = self.pv_table[ply + 1][j];
                    }
                    self.pv_len[ply] = child_len;

                    if alpha >= beta {
                        let bonus = (depth * depth * 16).min(2000);
                        if is_quiet {
                            if self.killers[ply][0] != m {
                                self.killers[ply][1] = self.killers[ply][0];
                                self.killers[ply][0] = m;
                            }
                            if !prev_move.is_none() {
                                self.counter_moves[us ^ 1][prev_move.from_sq()][prev_move.to_sq()] = m;
                            }
                            self.update_quiet_histories(us, cont_b, m, attacker_before, bonus);
                            for q in 0..(quiet_count.saturating_sub(1)) {
                                let (qm, qpc) = quiets[q];
                                self.update_quiet_histories(us, cont_b, qm, qpc as usize, -bonus);
                            }
                        } else if is_capture && victim_before < 6 {
                            self.update_cap_history(attacker_before, m.to_sq(), victim_before, bonus);
                            for c in 0..(cap_count.saturating_sub(1)) {
                                let (att, to_sq, vic) = captures[c];
                                self.update_cap_history(att, to_sq, vic, -bonus);
                            }
                        }
                        break;
                    }
                }
            }
        }

        if legal_moves == 0 {
            if !excluded.is_none() {
                return alpha;
            }
            return if in_check { -MATE_SCORE + ply as i32 } else { 0 };
        }

        if excluded.is_none() && !(is_root && self.root_excluded_len > 0) {
            let bound = if best_score <= orig_alpha {
                TT_UPPER
            } else if best_score >= beta {
                TT_LOWER
            } else {
                TT_EXACT
            };

            // Update Pawn Correction History on quiet/non-tactical resolved nodes (depth >= 2)
            if depth >= 2
                && !in_check
                && raw_eval != EVAL_NONE
                && best_score.abs() < MATE_THRESHOLD
                && (best_move.is_none() || !best_move.is_tactical())
                && (bound == TT_EXACT
                    || (bound == TT_LOWER && best_score > corrected_eval)
                    || (bound == TT_UPPER && best_score < corrected_eval))
            {
                self.update_pawn_corr(us, board.pawn_hash, best_score - raw_eval, depth);
            }

            self.tt
                .store(board.hash, depth, best_score, raw_eval, bound, best_move, ply);
        }

        best_score
    }

    fn compute_time_budget(&self, board: &Board, opts: &SearchOptions) -> (u64, u64) {
        if opts.infinite {
            return (u64::MAX, u64::MAX);
        }
        if let Some(mt) = opts.movetime_ms {
            let t = mt.max(10);
            return (t, t);
        }
        let my_time = if board.side == WHITE { opts.wtime_ms } else { opts.btime_ms };
        let my_inc = if board.side == WHITE { opts.winc_ms } else { opts.binc_ms }.unwrap_or(0);
        if let Some(mt) = my_time {
            if my_inc == 0 {
                if mt < 2000 {
                    let soft = ((mt as f64) * 0.018).clamp(8.0, 22.0) as u64;
                    let hard = ((soft as f64) * 1.6).min(mt.saturating_sub(40).max(12) as f64) as u64;
                    return (soft, hard.max(soft));
                }
                if mt < 5000 {
                    let soft = ((mt as f64) * 0.022).clamp(15.0, 65.0) as u64;
                    let hard = ((soft as f64) * 1.6).min(mt.saturating_sub(60).max(20) as f64) as u64;
                    return (soft, hard.max(soft));
                }
                if mt < 16000 {
                    // UltraBullet (15+0) & low-clock Bullet: crisp 40..300ms moves so we never flag
                    let soft = ((mt as f64) * 0.024).clamp(35.0, 300.0) as u64;
                    let hard = ((soft as f64) * 1.65).min((mt as f64) * 0.09) as u64;
                    return (soft, hard.max(soft));
                }
            }
            let default_mtg = if my_inc == 0 { 52.0 } else { 30.0 };
            let mtg = opts.movestogo.map(|m| m.max(1) as f64).unwrap_or(default_mtg);
            let move_num = board.fullmove.max(1);
            let phase_factor = if move_num <= 6 {
                0.35
            } else if move_num <= 10 {
                0.65
            } else {
                1.0
            };
            let base = ((mt as f64) / mtg + (my_inc as f64) * 0.68) * phase_factor;
            let max_frac = if mt < 15000 { 0.25 } else { 0.42 };
            let hard_cap = (mt.saturating_sub(200) as f64).min((mt as f64) * max_frac).max(20.0);
            let hard = (base * 2.2).min(hard_cap).max(20.0) as u64;
            let soft = (base * 0.85).min((hard as f64) * 0.72).max(12.0) as u64;
            return (soft, hard);
        }
        if opts.depth.is_some() || opts.max_nodes.is_some() {
            return (u64::MAX, u64::MAX);
        }
        (1200, 2500)
    }

    pub fn search(&mut self, board: &mut Board, opts: &SearchOptions) -> SearchResult {
        self.start_time = Instant::now();

        let multi_pv_req = if opts.multi_pv > 0 { opts.multi_pv } else { self.multi_pv };

        // Instant built-in GM book for timed single-PV games
        let allow_book = self.own_book
            && opts.use_book
            && !opts.infinite
            && opts.depth.is_none()
            && opts.max_nodes.is_none()
            && multi_pv_req <= 1;
        if allow_book {
            if let Some(book_mv) = probe_book(board) {
                if opts.emit_uci {
                    println!(
                        "info depth 0 seldepth 0 score cp 0 nodes 0 nps 0 time 0 pv {}",
                        book_mv.to_uci()
                    );
                }
                return SearchResult {
                    best_move: book_mv,
                    score: 0,
                    depth: 0,
                    nodes: 0,
                    time_ms: 0,
                    pv: vec![book_mv],
                    book: true,
                };
            }
        }

        self.tt.new_search();
        self.age_heuristics();
        self.move_stack = [Move::NONE; MAX_PLY + 4];
        self.piece_stack = [NO_PIECE; MAX_PLY + 4];
        self.static_eval = [-INF; MAX_PLY + 4];
        self.excluded = [Move::NONE; MAX_PLY + 4];
        self.root_excluded_len = 0;
        self.root_nodes = [[0; 64]; 64];

        self.nodes = 0;
        self.seldepth = 0;
        self.stopped = false;
        self.completed_depth = 0;

        let max_depth = opts.depth.unwrap_or(64).min(MAX_PLY as i32 - 4);
        self.max_nodes = opts.max_nodes.unwrap_or(u64::MAX);
        let (soft, hard) = self.compute_time_budget(board, opts);
        self.soft_limit_ms = soft;
        self.hard_limit_ms = hard;

        let smart_tm = !opts.infinite
            && opts.movetime_ms.is_none()
            && opts.depth.is_none()
            && opts.max_nodes.is_none()
            && self.soft_limit_ms < u64::MAX;

        // Collect legal moves to guarantee a fallback move & detect single-move positions
        let mut root_list = MoveList::new();
        generate_moves(board, &mut root_list, false);
        let mut first_legal = Move::NONE;
        let mut legal_count = 0usize;
        for i in 0..root_list.len {
            let m = root_list.moves[i];
            if board.make_move(m) {
                if first_legal.is_none() {
                    first_legal = m;
                }
                legal_count += 1;
                board.unmake_move();
            }
        }

        if legal_count == 0 {
            return SearchResult {
                best_move: Move::NONE,
                score: 0,
                depth: 0,
                nodes: 0,
                time_ms: 0,
                pv: Vec::new(),
                book: false,
            };
        }

        let multi_pv = multi_pv_req.clamp(1, legal_count.min(16));

        let mut best_move = first_legal;
        let mut best_score: i32 = 0;
        let mut best_pv = vec![first_legal];
        let mut prev_best_move = Move::NONE;
        let mut bm_stability: i32 = 0;

        let effective_max_depth = if legal_count == 1 && !opts.infinite && opts.depth.is_none() {
            max_depth.min(4)
        } else {
            max_depth
        };

        let format_score = |sc: i32| -> String {
            if sc.abs() >= MATE_THRESHOLD {
                let plies = MATE_SCORE - sc.abs();
                let moves = (plies + 1) / 2;
                let signed = if sc > 0 { moves } else { -moves };
                format!("mate {}", signed)
            } else {
                format!("cp {}", sc)
            }
        };

        for depth in 1..=effective_max_depth {
            self.seldepth = 0;

            if multi_pv == 1 {
                self.root_excluded_len = 0;
                let score;

                if depth >= 5 && best_score.abs() < MATE_THRESHOLD {
                    let mut delta = 24;
                    let mut alpha = (best_score - delta).max(-INF);
                    let mut beta = (best_score + delta).min(INF);
                    let mut s;
                    loop {
                        s = self.negamax(board, depth, alpha, beta, 0, true);
                        if self.stopped {
                            break;
                        }
                        if s <= alpha {
                            alpha = (alpha - delta).max(-INF);
                            delta *= 2;
                        } else if s >= beta {
                            beta = (beta + delta).min(INF);
                            delta *= 2;
                        } else {
                            break;
                        }
                        if delta > 1000 {
                            alpha = -INF;
                            beta = INF;
                        }
                    }
                    score = s;
                } else {
                    score = self.negamax(board, depth, -INF, INF, 0, true);
                }

                if self.stopped && self.completed_depth >= 1 {
                    break;
                }

                self.completed_depth = depth;
                let prev_best_score = if depth == 1 { score } else { best_score };
                best_score = score;

                let pv_len = self.pv_len[0];
                if pv_len > 0 && !self.pv_table[0][0].is_none() {
                    best_move = self.pv_table[0][0];
                    best_pv = self.pv_table[0][0..pv_len].to_vec();
                }

                if best_move == prev_best_move {
                    bm_stability += 1;
                } else {
                    bm_stability = 0;
                    prev_best_move = best_move;
                }

                let elapsed_ms = (self.start_time.elapsed().as_millis() as u64).max(1);
                let nps = (self.nodes * 1000) / elapsed_ms;

                if opts.emit_uci {
                    let pv_str: Vec<String> = best_pv.iter().map(|m| m.to_uci()).collect();
                    println!(
                        "info depth {} seldepth {} multipv 1 score {} nodes {} nps {} hashfull {} time {} pv {}",
                        depth,
                        self.seldepth,
                        format_score(best_score),
                        self.nodes,
                        nps,
                        self.tt.hashfull(),
                        elapsed_ms,
                        pv_str.join(" ")
                    );
                }

                if best_score.abs() >= MATE_THRESHOLD && !opts.infinite {
                    let plies = MATE_SCORE - best_score.abs();
                    if plies <= depth {
                        break;
                    }
                }

                if smart_tm && depth >= 6 {
                    let bm_nodes = self.root_nodes[best_move.from_sq()][best_move.to_sq()];
                    let node_frac = (bm_nodes as f64) / (self.nodes.max(1) as f64);
                    // Gentle early-stop on dominant moves (saves clock + Fly.io CPU burst credits);
                    // extend on unstable moves or sudden score drops to dodge tactical blunders.
                    let mut scale = (1.35 - node_frac * 0.60).clamp(0.75, 1.25);
                    if bm_stability >= 4 && node_frac > 0.72 {
                        scale *= 0.88;
                    } else if bm_stability == 0 {
                        scale *= 1.22;
                    }
                    if depth >= 7 && (prev_best_score - best_score) >= 35 && best_score.abs() < MATE_THRESHOLD {
                        scale *= 1.30;
                    }
                    let dynamic_soft = ((self.soft_limit_ms as f64) * scale)
                        .min((self.hard_limit_ms as f64) * 0.92)
                        .max(10.0) as u64;
                    if elapsed_ms >= dynamic_soft {
                        break;
                    }
                } else if elapsed_ms >= self.soft_limit_ms {
                    break;
                }
            } else {
                // MultiPV mode: find top N distinct root moves at this depth
                self.root_excluded_len = 0;
                let mut lines: Vec<(i32, Move, Vec<Move>)> = Vec::with_capacity(multi_pv);

                for _ in 0..multi_pv {
                    let sc = self.negamax(board, depth, -INF, INF, 0, true);
                    if self.stopped && self.completed_depth >= 1 {
                        break;
                    }
                    let pv_len = self.pv_len[0];
                    let mv = if pv_len > 0 { self.pv_table[0][0] } else { Move::NONE };
                    if mv.is_none() {
                        break;
                    }
                    let pv = self.pv_table[0][0..pv_len].to_vec();
                    lines.push((sc, mv, pv));
                    self.root_excluded[self.root_excluded_len] = mv;
                    self.root_excluded_len += 1;
                }

                self.root_excluded_len = 0;
                if self.stopped && self.completed_depth >= 1 {
                    break;
                }
                if lines.is_empty() {
                    break;
                }

                lines.sort_by(|a, b| b.0.cmp(&a.0));
                self.completed_depth = depth;
                best_score = lines[0].0;
                best_move = lines[0].1;
                best_pv = lines[0].2.clone();

                let elapsed_ms = (self.start_time.elapsed().as_millis() as u64).max(1);
                let nps = (self.nodes * 1000) / elapsed_ms;
                let hf = self.tt.hashfull();

                if opts.emit_uci {
                    for (idx, (sc, _, pv)) in lines.iter().enumerate() {
                        let pv_str: Vec<String> = pv.iter().map(|m| m.to_uci()).collect();
                        println!(
                            "info depth {} seldepth {} multipv {} score {} nodes {} nps {} hashfull {} time {} pv {}",
                            depth,
                            self.seldepth,
                            idx + 1,
                            format_score(*sc),
                            self.nodes,
                            nps,
                            hf,
                            elapsed_ms,
                            pv_str.join(" ")
                        );
                    }
                }

                if elapsed_ms >= self.soft_limit_ms {
                    break;
                }
            }
        }

        self.root_excluded_len = 0;
        SearchResult {
            best_move,
            score: best_score,
            depth: self.completed_depth,
            nodes: self.nodes,
            time_ms: self.start_time.elapsed().as_millis() as u64,
            pv: best_pv,
            book: false,
        }
    }
}
