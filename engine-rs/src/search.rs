// High-speed PVS Alpha-Beta Search Engine (Ketmon 2.2):
// Staged Move Generation (MovePicker), Multi-Table Correction History (Pawn + Non-Pawn + Minor),
// ProbCut, 1-ply & 2-ply Continuation History Gravity, Capture History, Quiet History Pruning,
// Iterative Deepening, Aspiration Windows, TT-backed Quiescence (delta + SEE),
// Singular Extensions + Multi-Cut, IIR, RFP, Razoring, NMP, LMP, Futility,
// Main-Search SEE Pruning, Logarithmic LMR, Killers, Countermoves,
// and Node-Fraction/Stability Smart Time Management.
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::board::Board;
use crate::book::probe_book;
use crate::eval::{evaluate, evaluate_exact, PawnTable};
use crate::movegen::{generate_moves, generate_quiets, generate_tacticals, MoveList};
use crate::see::see;
use crate::tt::{TranspositionTable, EVAL_NONE, TT_EXACT, TT_LOWER, TT_NONE, TT_UPPER};
use crate::types::*;

const MVV_VAL: [i32; 7] = [100, 320, 330, 500, 900, 20_000, 0];
const HISTORY_MAX: i32 = 16_384;

// 1-ply & 2-ply Continuation history: [prev_piece (6)][prev_to (64)][cur_piece (6)][cur_to (64)] (~288 KB each)
const CONT_HIST_STRIDE: usize = 6 * 64;
const CONT_HIST_LEN: usize = 6 * 64 * CONT_HIST_STRIDE;

// Multi-table correction history (Pawn, White Non-Pawn, Black Non-Pawn, Minor): [side (2)][hash & 16383]
const CORR_SIZE: usize = 1 << 14;
const CORR_MASK: usize = CORR_SIZE - 1;
const CORR_GRAIN: i32 = 256;
const CORR_MAX: i32 = CORR_GRAIN * 80;

#[derive(Copy, Clone)]
pub struct SearchParams {
    pub rfp_impr: i32,
    pub rfp_non_impr: i32,
    pub razor_margin: i32,
    pub nmp_eval_div: i32,
    pub probcut_margin: i32,
    pub futility_base: i32,
    pub see_cap_margin: i32,
    pub qhist_impr: i32,
    pub qhist_non_impr: i32,
    pub lmr_base: i32,
    pub lmr_div: i32,
    pub lmr_hist_div: i32,
    pub asp_delta: i32,
    pub qs_delta: i32,
}

impl Default for SearchParams {
    fn default() -> Self {
        SearchParams {
            rfp_impr: 56,
            rfp_non_impr: 82,
            razor_margin: 237,
            nmp_eval_div: 179,
            probcut_margin: 209,
            futility_base: 110,
            see_cap_margin: 70,
            qhist_impr: 3758,
            qhist_non_impr: 2769,
            lmr_base: 63,
            lmr_div: 211,
            lmr_hist_div: 7892,
            asp_delta: 16,
            qs_delta: 207,
        }
    }
}

fn build_lmr_table(lmr_base: i32, lmr_div: i32) -> [[i32; 64]; 64] {
    let mut t = [[0i32; 64]; 64];
    let base = (lmr_base as f64) / 100.0;
    let div = (lmr_div.max(50) as f64) / 100.0;
    for d in 1..64 {
        for m in 1..64 {
            t[d][m] = (base + ((d as f64).ln() * (m as f64).ln()) / div)
                .floor()
                .max(0.0) as i32;
        }
    }
    t
}

#[inline(always)]
fn cont_base(prev_piece: usize, prev_to: usize) -> usize {
    (prev_piece * 64 + prev_to) * CONT_HIST_STRIDE
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum PickStage {
    TtMove,
    GenCaptures,
    GoodCaptures,
    Killer1,
    Killer2,
    CounterMove,
    GenQuiets,
    Quiets,
    BadCaptures,
    Done,
}

/// Zero-allocation staged move picker backed by a single stack MoveList:
///   [0 .. good_end]          = Good captures & promotions (SEE >= 0)
///   [good_end .. bad_end]    = Losing captures (SEE < 0)
///   [bad_end .. quiet_end]   = Quiet moves (generated & scored ONLY if earlier stages didn't cut off)
struct MovePicker {
    stage: PickStage,
    tt_move: Move,
    k1: Move,
    k2: Move,
    counter: Move,
    list: MoveList,
    idx: usize,
    good_end: usize,
    bad_end: usize,
    quiet_end: usize,
}

impl MovePicker {
    #[inline(always)]
    fn new(tt_move: Move, k1: Move, k2: Move, counter: Move) -> Self {
        MovePicker {
            stage: PickStage::TtMove,
            tt_move,
            k1,
            k2,
            counter,
            list: MoveList::new(),
            idx: 0,
            good_end: 0,
            bad_end: 0,
            quiet_end: 0,
        }
    }

    #[inline]
    fn next(
        &mut self,
        board: &Board,
        searcher: &Searcher,
        ply: usize,
    ) -> Option<(Move, i32, bool)> {
        loop {
            match self.stage {
                PickStage::TtMove => {
                    self.stage = PickStage::GenCaptures;
                    if !self.tt_move.is_none() && board.is_pseudo_legal(self.tt_move) {
                        return Some((self.tt_move, 2_000_000, false));
                    }
                }
                PickStage::GenCaptures => {
                    self.list.len = 0;
                    generate_tacticals(board, &mut self.list, true);
                    let total_caps = self.list.len;

                    // Score captures and partition good (>= 0) to front, bad (< 0) to back
                    let mut good = 0usize;
                    let mut bad_buf_moves = [const { MaybeUninit::<Move>::uninit() }; 128];
                    let mut bad_buf_scores = [const { MaybeUninit::<i32>::uninit() }; 128];
                    let mut bad_count = 0usize;

                    for i in 0..total_caps {
                        let m = self.list.get_move(i);
                        if m == self.tt_move {
                            continue;
                        }
                        let sc = searcher.score_tactical(board, m);
                        if sc >= 0 || bad_count >= 128 {
                            self.list.set_move(good, m);
                            self.list.set_score(good, sc);
                            good += 1;
                        } else {
                            bad_buf_moves[bad_count].write(m);
                            bad_buf_scores[bad_count].write(sc);
                            bad_count += 1;
                        }
                    }

                    self.good_end = good;
                    for b in 0..bad_count {
                        unsafe {
                            self.list.set_move(good + b, bad_buf_moves[b].assume_init());
                            self.list.set_score(good + b, bad_buf_scores[b].assume_init());
                        }
                    }
                    self.bad_end = good + bad_count;
                    self.list.len = self.bad_end;
                    self.idx = 0;
                    self.stage = PickStage::GoodCaptures;
                }
                PickStage::GoodCaptures => {
                    if self.idx < self.good_end {
                        let (m, sc) = self.list.pick_next_range(self.idx, self.good_end);
                        self.idx += 1;
                        return Some((m, sc, false));
                    }
                    self.stage = PickStage::Killer1;
                }
                PickStage::Killer1 => {
                    self.stage = PickStage::Killer2;
                    let m = self.k1;
                    if !m.is_none() && m != self.tt_move && m.is_quiet() && board.is_pseudo_legal(m) {
                        return Some((m, 900_000, false));
                    }
                }
                PickStage::Killer2 => {
                    self.stage = PickStage::CounterMove;
                    let m = self.k2;
                    if !m.is_none()
                        && m != self.tt_move
                        && m != self.k1
                        && m.is_quiet()
                        && board.is_pseudo_legal(m)
                    {
                        return Some((m, 850_000, false));
                    }
                }
                PickStage::CounterMove => {
                    self.stage = PickStage::GenQuiets;
                    let m = self.counter;
                    if !m.is_none()
                        && m != self.tt_move
                        && m != self.k1
                        && m != self.k2
                        && m.is_quiet()
                        && board.is_pseudo_legal(m)
                    {
                        return Some((m, 800_000, false));
                    }
                }
                PickStage::GenQuiets => {
                    let start = self.bad_end;
                    self.list.len = start;
                    generate_quiets(board, &mut self.list);
                    let end = self.list.len;

                    // Score quiets with main history + 1-ply + 2-ply continuation history
                    // (only fetched when quiet stage is actually reached!)
                    let us = board.side;
                    let c1 = searcher
                        .cont_base_for_ply(ply)
                        .map(|b| &searcher.cont_history[b..b + CONT_HIST_STRIDE]);
                    let c2 = searcher
                        .cont_base_for_ply2(ply)
                        .map(|b| &searcher.cont_history_2[b..b + CONT_HIST_STRIDE]);

                    for i in start..end {
                        let m = self.list.get_move(i);
                        let from = m.from_sq();
                        let to = m.to_sq();
                        let mut sc = searcher.history[us][from][to];
                        let pc = board.mailbox[from] as usize;
                        if pc < 6 {
                            let idx = pc * 64 + to;
                            if let Some(s1) = c1 {
                                sc += unsafe { *s1.get_unchecked(idx) } as i32;
                            }
                            if let Some(s2) = c2 {
                                sc += unsafe { *s2.get_unchecked(idx) } as i32;
                            }
                        }
                        self.list.set_score(i, sc);
                    }

                    self.idx = start;
                    self.quiet_end = end;
                    self.stage = PickStage::Quiets;
                }
                PickStage::Quiets => {
                    while self.idx < self.quiet_end {
                        let (m, sc) = self.list.pick_next_range(self.idx, self.quiet_end);
                        self.idx += 1;
                        if m == self.tt_move || m == self.k1 || m == self.k2 || m == self.counter {
                            continue;
                        }
                        return Some((m, sc, false));
                    }
                    self.idx = self.good_end;
                    self.stage = PickStage::BadCaptures;
                }
                PickStage::BadCaptures => {
                    if self.idx < self.bad_end {
                        let (m, sc) = self.list.pick_next_range(self.idx, self.bad_end);
                        self.idx += 1;
                        return Some((m, sc, true));
                    }
                    self.stage = PickStage::Done;
                }
                PickStage::Done => return None,
            }
        }
    }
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
    pub tt: Arc<TranspositionTable>,
    pub pawn_tt: PawnTable,
    pub own_book: bool,
    pub multi_pv: usize,
    pub threads: usize,
    pub params: SearchParams,
    lmr_table: [[i32; 64]; 64],

    // Heuristics
    killers: [[Move; 2]; MAX_PLY + 4],
    history: [[[i32; 64]; 64]; 2],
    counter_moves: [[[Move; 64]; 64]; 2],
    cap_history: [[[i32; 6]; 64]; 6],         // [attacker][to][captured]
    cont_history: Vec<i16>,                   // 1-ply continuation history (~288 KB)
    cont_history_2: Vec<i16>,                 // 2-ply continuation history (~288 KB)
    pawn_corr: Vec<[i32; CORR_SIZE]>,         // Pawn correction history (~128 KB)
    non_pawn_corr: [Vec<[i32; CORR_SIZE]>; 2],// White & Black non-pawn correction history (~256 KB)
    minor_corr: Vec<[i32; CORR_SIZE]>,        // Minor-piece + king correction history (~128 KB)
    cont_corr_1: [[[i32; 64]; 6]; 2],         // 1-ply continuation correction history (3 KB, L1-resident)
    cont_corr_2: Vec<[i32; CORR_SIZE]>,       // 2-ply pair continuation correction history (~128 KB)

    // Per-ply search stacks
    pv_table: [[Move; MAX_PLY + 4]; MAX_PLY + 4],
    pv_len: [usize; MAX_PLY + 4],
    static_eval: [i32; MAX_PLY + 4],
    move_stack: [Move; MAX_PLY + 4],
    piece_stack: [u8; MAX_PLY + 4],
    excluded: [Move; MAX_PLY + 4],
    double_exts: [i32; MAX_PLY + 4],
    nmp_min_ply: usize,
    root_excluded: [Move; 16],
    root_excluded_len: usize,
    root_nodes: [[u64; 64]; 64],

    // Control & stats
    thread_id: usize,
    nodes: u64,
    last_flushed_nodes: u64,
    seldepth: usize,
    stopped: bool,
    completed_depth: i32,
    start_time: Instant,
    soft_limit_ms: u64,
    hard_limit_ms: u64,
    max_nodes: u64,
    external_stop: Arc<AtomicBool>,
    smp_stop: Arc<AtomicBool>,
    shared_nodes: Arc<AtomicU64>,
    helpers: Vec<Searcher>,
}

impl Searcher {
    pub fn new(hash_mb: usize, external_stop: Arc<AtomicBool>) -> Self {
        let tt = Arc::new(TranspositionTable::new(hash_mb));
        let smp_stop = Arc::new(AtomicBool::new(false));
        let shared_nodes = Arc::new(AtomicU64::new(0));
        Self::new_with_shared(tt, external_stop, smp_stop, shared_nodes, 0)
    }

    fn new_with_shared(
        tt: Arc<TranspositionTable>,
        external_stop: Arc<AtomicBool>,
        smp_stop: Arc<AtomicBool>,
        shared_nodes: Arc<AtomicU64>,
        thread_id: usize,
    ) -> Self {
        let params = SearchParams::default();
        let lmr_table = build_lmr_table(params.lmr_base, params.lmr_div);
        Searcher {
            tt,
            pawn_tt: PawnTable::new(),
            own_book: true,
            multi_pv: 1,
            threads: 1,
            params,
            lmr_table,
            killers: [[Move::NONE; 2]; MAX_PLY + 4],
            history: [[[0; 64]; 64]; 2],
            counter_moves: [[[Move::NONE; 64]; 64]; 2],
            cap_history: [[[0; 6]; 64]; 6],
            cont_history: vec![0i16; CONT_HIST_LEN],
            cont_history_2: vec![0i16; CONT_HIST_LEN],
            pawn_corr: vec![[0i32; CORR_SIZE]; 2],
            non_pawn_corr: [vec![[0i32; CORR_SIZE]; 2], vec![[0i32; CORR_SIZE]; 2]],
            minor_corr: vec![[0i32; CORR_SIZE]; 2],
            cont_corr_1: [[[0i32; 64]; 6]; 2],
            cont_corr_2: vec![[0i32; CORR_SIZE]; 2],
            pv_table: [[Move::NONE; MAX_PLY + 4]; MAX_PLY + 4],
            pv_len: [0; MAX_PLY + 4],
            static_eval: [-INF; MAX_PLY + 4],
            move_stack: [Move::NONE; MAX_PLY + 4],
            piece_stack: [NO_PIECE; MAX_PLY + 4],
            excluded: [Move::NONE; MAX_PLY + 4],
            double_exts: [0; MAX_PLY + 4],
            nmp_min_ply: 0,
            root_excluded: [Move::NONE; 16],
            root_excluded_len: 0,
            root_nodes: [[0; 64]; 64],
            thread_id,
            nodes: 0,
            last_flushed_nodes: 0,
            seldepth: 0,
            stopped: false,
            completed_depth: 0,
            start_time: Instant::now(),
            soft_limit_ms: u64::MAX,
            hard_limit_ms: u64::MAX,
            max_nodes: u64::MAX,
            external_stop,
            smp_stop,
            shared_nodes,
            helpers: Vec::new(),
        }
    }

    pub fn set_param(&mut self, name: &str, val: i32) {
        let mut rebuild_lmr = false;
        match name {
            "rfp_impr" => self.params.rfp_impr = val.clamp(10, 200),
            "rfp_non_impr" => self.params.rfp_non_impr = val.clamp(10, 240),
            "razor_margin" => self.params.razor_margin = val.clamp(50, 600),
            "nmp_eval_div" => self.params.nmp_eval_div = val.clamp(40, 500),
            "probcut_margin" => self.params.probcut_margin = val.clamp(50, 500),
            "futility_base" => self.params.futility_base = val.clamp(20, 300),
            "see_cap_margin" => self.params.see_cap_margin = val.clamp(10, 250),
            "qhist_impr" => self.params.qhist_impr = val.clamp(500, 12000),
            "qhist_non_impr" => self.params.qhist_non_impr = val.clamp(500, 12000),
            "lmr_base" => {
                self.params.lmr_base = val.clamp(0, 200);
                rebuild_lmr = true;
            }
            "lmr_div" => {
                self.params.lmr_div = val.clamp(100, 450);
                rebuild_lmr = true;
            }
            "lmr_hist_div" => self.params.lmr_hist_div = val.clamp(1500, 25000),
            "asp_delta" => self.params.asp_delta = val.clamp(4, 80),
            "qs_delta" => self.params.qs_delta = val.clamp(40, 400),
            _ => return,
        }
        if rebuild_lmr {
            self.lmr_table = build_lmr_table(self.params.lmr_base, self.params.lmr_div);
        }
        for h in &mut self.helpers {
            h.params = self.params;
            if rebuild_lmr {
                h.lmr_table = self.lmr_table;
            }
        }
    }

    pub fn set_threads(&mut self, n: usize) {
        let clamped = n.clamp(1, 64);
        self.threads = clamped;
        let want_helpers = clamped - 1;
        while self.helpers.len() > want_helpers {
            self.helpers.pop();
        }
        while self.helpers.len() < want_helpers {
            let tid = self.helpers.len() + 1;
            let mut h = Self::new_with_shared(
                Arc::clone(&self.tt),
                Arc::clone(&self.external_stop),
                Arc::clone(&self.smp_stop),
                Arc::clone(&self.shared_nodes),
                tid,
            );
            h.params = self.params;
            h.lmr_table = self.lmr_table;
            self.helpers.push(h);
        }
    }

    pub fn resize_tt(&mut self, mb: usize) {
        let new_tt = Arc::new(TranspositionTable::new(mb));
        self.tt = Arc::clone(&new_tt);
        for h in &mut self.helpers {
            h.tt = Arc::clone(&new_tt);
        }
    }

    fn clear_histories(&mut self) {
        self.pawn_tt.clear();
        self.killers = [[Move::NONE; 2]; MAX_PLY + 4];
        self.history = [[[0; 64]; 64]; 2];
        self.counter_moves = [[[Move::NONE; 64]; 64]; 2];
        self.cap_history = [[[0; 6]; 64]; 6];
        self.cont_history.fill(0);
        self.cont_history_2.fill(0);
        for side in 0..2 {
            self.pawn_corr[side].fill(0);
            self.non_pawn_corr[WHITE][side].fill(0);
            self.non_pawn_corr[BLACK][side].fill(0);
            self.minor_corr[side].fill(0);
            self.cont_corr_1[side] = [[0i32; 64]; 6];
            self.cont_corr_2[side].fill(0);
        }
    }

    pub fn clear(&mut self) {
        self.tt.clear();
        self.clear_histories();
        for h in &mut self.helpers {
            h.clear_histories();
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
    fn cont_corr_2_idx(p2: usize, to2: usize, p1: usize, to1: usize) -> usize {
        (((p2 * 64 + to2) * 389 + (p1 * 64 + to1)).wrapping_mul(2_654_435_761usize) >> 12) & CORR_MASK
    }

    #[inline(always)]
    fn adjust_eval(&self, board: &Board, raw_eval: i32, ply: usize) -> i32 {
        let side = board.side;
        let cp = self.pawn_corr[side][(board.pawn_hash as usize) & CORR_MASK];
        let cw = self.non_pawn_corr[WHITE][side][(board.non_pawn_hash[WHITE] as usize) & CORR_MASK];
        let cb = self.non_pawn_corr[BLACK][side][(board.non_pawn_hash[BLACK] as usize) & CORR_MASK];
        let cm = self.minor_corr[side][(board.minor_hash as usize) & CORR_MASK];
        let mut corr_sum = cp + ((cw + cb) * 3) / 4 + (cm * 2) / 3;
        if ply >= 1 {
            let p1 = self.piece_stack[ply - 1] as usize;
            let m1 = self.move_stack[ply - 1];
            if p1 < 6 && !m1.is_none() {
                let to1 = m1.to_sq();
                corr_sum += (self.cont_corr_1[side][p1][to1] * 2) / 3;
                if ply >= 2 {
                    let p2 = self.piece_stack[ply - 2] as usize;
                    let m2 = self.move_stack[ply - 2];
                    if p2 < 6 && !m2.is_none() {
                        let k2 = Self::cont_corr_2_idx(p2, m2.to_sq(), p1, to1);
                        corr_sum += (self.cont_corr_2[side][k2] * 2) / 3;
                    }
                }
            }
        }
        let corr = corr_sum / CORR_GRAIN;
        (raw_eval + corr).clamp(-MATE_THRESHOLD + 1, MATE_THRESHOLD - 1)
    }

    #[inline(always)]
    fn update_corr_entry(entry: &mut i32, scaled_err: i32, weight: i32) {
        let next = *entry + (scaled_err * weight) / 256 - (*entry * weight) / 1024;
        *entry = next.clamp(-CORR_MAX, CORR_MAX);
    }

    #[inline(always)]
    fn update_corr_history(&mut self, board: &Board, diff: i32, depth: i32, ply: usize) {
        let side = board.side;
        let weight = (depth + 1).min(12);
        let scaled_err = (diff * CORR_GRAIN).clamp(-CORR_MAX, CORR_MAX);

        Self::update_corr_entry(
            &mut self.pawn_corr[side][(board.pawn_hash as usize) & CORR_MASK],
            scaled_err,
            weight,
        );
        Self::update_corr_entry(
            &mut self.non_pawn_corr[WHITE][side][(board.non_pawn_hash[WHITE] as usize) & CORR_MASK],
            scaled_err,
            weight,
        );
        Self::update_corr_entry(
            &mut self.non_pawn_corr[BLACK][side][(board.non_pawn_hash[BLACK] as usize) & CORR_MASK],
            scaled_err,
            weight,
        );
        Self::update_corr_entry(
            &mut self.minor_corr[side][(board.minor_hash as usize) & CORR_MASK],
            scaled_err,
            weight,
        );
        if ply >= 1 {
            let p1 = self.piece_stack[ply - 1] as usize;
            let m1 = self.move_stack[ply - 1];
            if p1 < 6 && !m1.is_none() {
                let to1 = m1.to_sq();
                Self::update_corr_entry(&mut self.cont_corr_1[side][p1][to1], scaled_err, weight);
                if ply >= 2 {
                    let p2 = self.piece_stack[ply - 2] as usize;
                    let m2 = self.move_stack[ply - 2];
                    if p2 < 6 && !m2.is_none() {
                        let k2 = Self::cont_corr_2_idx(p2, m2.to_sq(), p1, to1);
                        Self::update_corr_entry(&mut self.cont_corr_2[side][k2], scaled_err, weight);
                    }
                }
            }
        }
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
    fn cont_base_for_ply2(&self, ply: usize) -> Option<usize> {
        if ply >= 2 {
            let p2 = self.piece_stack[ply - 2] as usize;
            let m2 = self.move_stack[ply - 2];
            if p2 < 6 && !m2.is_none() {
                return Some(cont_base(p2, m2.to_sq()));
            }
        }
        None
    }

    #[inline(always)]
    fn update_cont_slot(table: &mut [i16], base: usize, cur_piece: usize, to: usize, delta: i32) {
        let idx = base + cur_piece * 64 + to;
        let clamped = delta.clamp(-HISTORY_MAX, HISTORY_MAX);
        let cur = unsafe { *table.get_unchecked(idx) } as i32;
        let next = (cur + clamped - (cur * clamped.abs()) / HISTORY_MAX).clamp(-HISTORY_MAX, HISTORY_MAX);
        unsafe {
            *table.get_unchecked_mut(idx) = next as i16;
        }
    }

    #[inline(always)]
    fn update_quiet_histories(
        &mut self,
        us: usize,
        cont_b1: Option<usize>,
        cont_b2: Option<usize>,
        mv: Move,
        cur_piece: usize,
        delta: i32,
    ) {
        let from = mv.from_sq();
        let to = mv.to_sq();
        self.update_history(us, from, to, delta);
        if cur_piece < 6 {
            if let Some(b1) = cont_b1 {
                Self::update_cont_slot(&mut self.cont_history, b1, cur_piece, to, delta);
            }
            if let Some(b2) = cont_b2 {
                Self::update_cont_slot(&mut self.cont_history_2, b2, cur_piece, to, delta);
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
        if self.thread_id > 0 {
            let delta = self.nodes - self.last_flushed_nodes;
            if delta > 0 {
                self.shared_nodes.fetch_add(delta, Ordering::Relaxed);
                self.last_flushed_nodes = self.nodes;
            }
            if self.smp_stop.load(Ordering::Relaxed) || self.external_stop.load(Ordering::Relaxed) {
                self.stopped = true;
                return true;
            }
            return false;
        }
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

    #[inline(always)]
    fn score_tactical(&self, board: &Board, m: Move) -> i32 {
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
        let ch = if victim < 6 {
            self.cap_history[attacker][to][victim] / 16
        } else {
            0
        };

        if m.is_promo() || vic_val >= att_val {
            1_000_000 + vic_val * 10 - att_val + promo_bonus + ch
        } else {
            let s = see(board, m);
            if s >= 0 {
                1_000_000 + s + vic_val * 4 - att_val + ch
            } else {
                -100_000 + s + ch
            }
        }
    }

    fn score_qsearch_moves(&self, board: &Board, list: &mut MoveList, tt_move: Move) {
        let us = board.side;
        for i in 0..list.len {
            let m = list.get_move(i);
            let sc = if m == tt_move {
                2_000_000
            } else if m.is_tactical() {
                self.score_tactical(board, m)
            } else {
                self.history[us][m.from_sq()][m.to_sq()]
            };
            list.set_score(i, sc);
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
            return self.adjust_eval(board, raw, ply);
        }

        let is_pv = beta - alpha > 1;
        let orig_alpha = alpha;

        // Probe TT in Quiescence Search
        let mut tt_move = Move::NONE;
        let mut tt_eval = EVAL_NONE;
        let mut tt_was_pv = false;
        if let Some(hit) = self.tt.probe(board.hash, ply) {
            tt_move = hit.mv;
            tt_eval = hit.eval;
            tt_was_pv = hit.tt_pv;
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
        let tt_pv = is_pv || tt_was_pv;

        let in_check = board.in_check();
        let mut best_score = -INF;
        let mut stand_pat = -INF;

        if !in_check {
            stand_pat = if tt_eval != EVAL_NONE {
                self.adjust_eval(board, tt_eval, ply)
            } else {
                let raw = evaluate(board, &mut self.pawn_tt, alpha - 160, beta + 160);
                self.adjust_eval(board, raw, ply)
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
        if in_check {
            generate_moves(board, &mut list, false);
        } else {
            generate_tacticals(board, &mut list, false);
        }
        self.score_qsearch_moves(board, &mut list, tt_move);

        let mut legal_count = 0;
        let mut best_move = Move::NONE;

        for i in 0..list.len {
            let (m, m_score) = list.pick_next_range(i, list.len);

            if !in_check && !m.is_promo() && m.is_capture() {
                let victim = if m.flag() == FLAG_EN_PASSANT {
                    PAWN
                } else {
                    board.mailbox[m.to_sq()] as usize
                };
                // Delta pruning
                if stand_pat + MVV_VAL[victim] + self.params.qs_delta < alpha {
                    continue;
                }
                // SEE pruning: skip losing captures in qsearch
                if m_score < 0 {
                    continue;
                }
            }

            if !board.make_move(m) {
                continue;
            }
            self.tt.prefetch(board.hash);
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
            self.tt
                .store(board.hash, 0, best_score, tt_eval, bound, best_move, ply, tt_pv);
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
        cut_node: bool,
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
            return self.adjust_eval(board, raw, ply);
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
        let mut tt_was_pv = false;

        if excluded.is_none() {
            if let Some(hit) = self.tt.probe(board.hash, ply) {
                tt_move = hit.mv;
                tt_score = hit.score;
                tt_eval = hit.eval;
                tt_depth = hit.depth;
                tt_bound = hit.bound;
                tt_was_pv = hit.tt_pv;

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
        let tt_pv = is_pv || tt_was_pv;
        let tt_capture = !tt_move.is_none() && tt_move.is_capture();

        // Internal Iterative Reductions (IIR)
        if !in_check && excluded.is_none() && depth >= 4 && tt_move.is_none() {
            depth -= 1;
        }

        // Static evaluation (cached in TT + adjusted by multi-table corrhist + refined by TT score)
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
            corrected_eval = self.adjust_eval(board, raw_eval, ply);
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
            if depth <= 7 && beta.abs() < MATE_THRESHOLD {
                let rfp_margin = (if improving { self.params.rfp_impr } else { self.params.rfp_non_impr }) * depth;
                if eval - rfp_margin >= beta {
                    return eval;
                }
            }

            // Razoring at shallow depth when far below alpha
            if depth <= 2 && alpha.abs() < MATE_THRESHOLD {
                if eval + self.params.razor_margin * depth <= alpha {
                    let q = self.quiesce(board, alpha, beta, ply);
                    if q <= alpha {
                        return q;
                    }
                }
            }

            // Null Move Pruning (with verification search at depth >= 12)
            if allow_null
                && ply >= self.nmp_min_ply
                && depth >= 3
                && eval >= beta
                && board.has_non_pawn_material(board.side)
            {
                let r = 3 + depth / 3 + ((eval - beta) / self.params.nmp_eval_div).min(3);
                self.move_stack[ply] = Move::NONE;
                self.piece_stack[ply] = NO_PIECE;
                self.double_exts[ply + 1] = self.double_exts[ply];
                board.make_null_move();
                self.tt.prefetch(board.hash);
                let null_score = -self.negamax(board, depth - 1 - r, -beta, -beta + 1, ply + 1, false, !cut_node);
                board.unmake_null_move();
                if self.stopped {
                    return 0;
                }
                if null_score >= beta && null_score < MATE_THRESHOLD {
                    if depth < 12 || self.nmp_min_ply > 0 {
                        return beta;
                    }
                    // Zugzwang-safe NMP verification search at high depth
                    let verif_depth = (depth - r).max(1);
                    self.nmp_min_ply = ply + (3 * verif_depth as usize) / 4;
                    let v = self.negamax(board, verif_depth, beta - 1, beta, ply, false, false);
                    self.nmp_min_ply = 0;
                    if self.stopped {
                        return 0;
                    }
                    if v >= beta {
                        return beta;
                    }
                }
            }

            // ProbCut: if a shallow capture search strongly beats beta + margin, prune immediately
            if depth >= 5 && beta.abs() < MATE_THRESHOLD {
                let pc_beta = (beta + self.params.probcut_margin - if improving { 30 } else { 0 }).min(MATE_THRESHOLD - 1);
                let pc_depth = depth - 4;
                if !(tt_bound != TT_NONE && tt_depth >= pc_depth && tt_score < pc_beta) {
                    let see_thresh = (pc_beta - corrected_eval).max(1);
                    let mut pc_list = MoveList::new();
                    generate_tacticals(board, &mut pc_list, false);
                    for i in 0..pc_list.len {
                        let m = pc_list.get_move(i);
                        pc_list.set_score(i, self.score_tactical(board, m));
                    }
                    for i in 0..pc_list.len {
                        let (m, m_score) = pc_list.pick_next_range(i, pc_list.len);
                        if m_score < 0 {
                            break;
                        }
                        if !m.is_promo() && see(board, m) < see_thresh {
                            continue;
                        }
                        let att = board.mailbox[m.from_sq()] as usize;
                        if !board.make_move(m) {
                            continue;
                        }
                        self.tt.prefetch(board.hash);
                        self.move_stack[ply] = m;
                        self.piece_stack[ply] = att as u8;
                        self.double_exts[ply + 1] = self.double_exts[ply];
                        let mut score = -self.quiesce(board, -pc_beta, -pc_beta + 1, ply + 1);
                        if score >= pc_beta && !self.stopped {
                            score = -self.negamax(board, pc_depth, -pc_beta, -pc_beta + 1, ply + 1, true, !cut_node);
                        }
                        board.unmake_move();
                        if self.stopped {
                            return 0;
                        }
                        if score >= pc_beta {
                            self.tt.store(board.hash, pc_depth, score, raw_eval, TT_LOWER, m, ply, tt_pv);
                            return score;
                        }
                    }
                }
            }
        }

        let prev_move = if ply > 0 { self.move_stack[ply - 1] } else { Move::NONE };
        let counter_move = if !prev_move.is_none() {
            self.counter_moves[board.side ^ 1][prev_move.from_sq()][prev_move.to_sq()]
        } else {
            Move::NONE
        };

        let k1 = self.killers[ply][0];
        let k2 = self.killers[ply][1];
        let mut picker = MovePicker::new(tt_move, k1, k2, counter_move);

        let mut quiets = [const { MaybeUninit::<(Move, u8)>::uninit() }; 64];
        let mut quiet_count = 0usize;
        let mut captures = [const { MaybeUninit::<(u8, u8, u8)>::uninit() }; 64]; // (attacker, to, victim)
        let mut cap_count = 0usize;

        let mut best_score = -INF;
        let mut best_move = Move::NONE;
        let mut legal_moves = 0i32;

        let can_futility = !in_check && !is_pv && depth <= 3 && alpha.abs() < MATE_THRESHOLD;

        let us = board.side;

        while let Some((m, move_score, is_bad_cap)) = picker.next(board, self, ply) {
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
                if is_quiet && m != tt_move && m != k1 && m != k2 && m != counter_move {
                    // Late Move Pruning (LMP)
                    let lmp_limit = if improving {
                        (4 + depth * depth) as usize
                    } else {
                        (2 + depth * depth) as usize
                    };
                    if quiet_count >= lmp_limit {
                        continue;
                    }
                    // Quiet History Pruning for strongly negative late quiets
                    let hist_limit = if improving {
                        -self.params.qhist_impr * depth
                    } else {
                        -self.params.qhist_non_impr * depth
                    };
                    if move_score < hist_limit {
                        continue;
                    }
                }
                // Main-search SEE pruning for losing captures
                if is_capture && !is_promo && is_bad_cap && see(board, m) < -self.params.see_cap_margin * depth {
                    continue;
                }
            }

            // Singular Extension (Single + Double), Multi-Cut & Negative Extension at depth >= 7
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
                let s_score = self.negamax(board, singular_depth, singular_beta - 1, singular_beta, ply, false, cut_node);
                self.excluded[ply] = Move::NONE;
                if self.stopped {
                    return 0;
                }
                if s_score < singular_beta {
                    extension = 1;
                    if !is_pv && s_score < singular_beta - 35 && self.double_exts[ply] < 6 {
                        extension = 2;
                    }
                } else if singular_beta >= beta {
                    return singular_beta; // Multi-Cut pruning
                } else if tt_score >= beta {
                    extension = -1; // Negative extension when non-singular above beta
                } else if cut_node {
                    extension = -1; // Negative extension on expected cut-nodes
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
            self.tt.prefetch(board.hash);
            legal_moves += 1;
            self.move_stack[ply] = m;
            self.piece_stack[ply] = attacker_before as u8;
            self.double_exts[ply + 1] = self.double_exts[ply] + i32::from(extension == 2);

            let gives_check = board.in_check();

            // Futility pruning for quiet non-checking moves
            if can_futility
                && legal_moves > 1
                && is_quiet
                && !gives_check
                && extension == 0
                && eval + self.params.futility_base * depth <= alpha
            {
                board.unmake_move();
                continue;
            }

            if is_quiet {
                if quiet_count < 64 {
                    quiets[quiet_count].write((m, attacker_before as u8));
                    quiet_count += 1;
                }
            } else if is_capture && victim_before < 6 {
                if cap_count < 64 {
                    captures[cap_count].write((attacker_before as u8, m.to_sq() as u8, victim_before as u8));
                    cap_count += 1;
                }
            }

            let root_nodes_before = if is_root { self.nodes } else { 0 };
            let next_depth = depth - 1 + extension;
            let score;
            if legal_moves == 1 {
                let child_cut = if is_pv { false } else { !cut_node };
                score = -self.negamax(board, next_depth, -beta, -alpha, ply + 1, true, child_cut);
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
                    let mut r = self.lmr_table[(depth as usize).min(63)][(legal_moves as usize).min(63)];
                    if tt_pv {
                        r -= 1;
                    }
                    if !tt_pv && cut_node {
                        r += 1;
                    }
                    if tt_capture && !tt_pv {
                        r += 1;
                    }
                    if !improving {
                        r += 1;
                    }
                    let is_special_quiet = m == k1 || m == k2 || m == counter_move;
                    if is_special_quiet {
                        r -= 1;
                    }
                    let h = if is_special_quiet || m == tt_move {
                        let mut v = self.history[us][m.from_sq()][m.to_sq()];
                        if attacker_before < 6 {
                            let idx = attacker_before * 64 + m.to_sq();
                            if let Some(b1) = self.cont_base_for_ply(ply) {
                                v += unsafe { *self.cont_history.get_unchecked(b1 + idx) } as i32;
                            }
                            if let Some(b2) = self.cont_base_for_ply2(ply) {
                                v += unsafe { *self.cont_history_2.get_unchecked(b2 + idx) } as i32;
                            }
                        }
                        v
                    } else {
                        move_score
                    };
                    r -= (h / self.params.lmr_hist_div).clamp(-2, 2);
                    reduction = r.clamp(0, (next_depth - 1).max(0));
                } else if !is_root
                    && depth >= 3
                    && legal_moves >= 3
                    && is_capture
                    && !is_promo
                    && is_bad_cap
                    && !in_check
                    && !gives_check
                    && extension == 0
                {
                    let mut r = 1 + (depth / 6).min(1);
                    if tt_pv {
                        r -= 1;
                    }
                    if !tt_pv && cut_node {
                        r += 1;
                    }
                    reduction = r.clamp(0, (next_depth - 1).max(0));
                }

                // Zero-window PVS scout search
                let scout_cut = if reduction > 0 { true } else { !cut_node };
                let mut s = -self.negamax(board, next_depth - reduction, -alpha - 1, -alpha, ply + 1, true, scout_cut);

                // Re-search at full depth if LMR beat alpha
                if reduction > 0 && s > alpha && !self.stopped {
                    s = -self.negamax(board, next_depth, -alpha - 1, -alpha, ply + 1, true, !cut_node);
                }

                // Re-search full window if zero-window beat alpha inside PV window
                if s > alpha && s < beta && !self.stopped {
                    s = -self.negamax(board, next_depth, -beta, -alpha, ply + 1, true, false);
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
                            let cont_b1 = self.cont_base_for_ply(ply);
                            let cont_b2 = self.cont_base_for_ply2(ply);
                            self.update_quiet_histories(us, cont_b1, cont_b2, m, attacker_before, bonus);
                            for q in 0..(quiet_count.saturating_sub(1)) {
                                let (qm, qpc) = unsafe { quiets[q].assume_init() };
                                self.update_quiet_histories(us, cont_b1, cont_b2, qm, qpc as usize, -bonus);
                            }
                        } else if is_capture && victim_before < 6 {
                            self.update_cap_history(attacker_before, m.to_sq(), victim_before, bonus);
                            for c in 0..(cap_count.saturating_sub(1)) {
                                let (att, to_sq, vic) = unsafe { captures[c].assume_init() };
                                self.update_cap_history(att as usize, to_sq as usize, vic as usize, -bonus);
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

            // Update Multi-Table Correction History on quiet/non-tactical resolved nodes (depth >= 2)
            if depth >= 2
                && !in_check
                && raw_eval != EVAL_NONE
                && best_score.abs() < MATE_THRESHOLD
                && (best_move.is_none() || !best_move.is_tactical())
                && (bound == TT_EXACT
                    || (bound == TT_LOWER && best_score > corrected_eval)
                    || (bound == TT_UPPER && best_score < corrected_eval))
            {
                self.update_corr_history(board, best_score - corrected_eval, depth, ply);
            }

            self.tt
                .store(board.hash, depth, best_score, raw_eval, bound, best_move, ply, tt_pv);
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
            let default_mtg = if my_inc == 0 {
                if mt >= 90_000 {
                    34.0
                } else if mt >= 45_000 {
                    39.0
                } else {
                    44.0
                }
            } else if mt < 30_000 {
                34.0
            } else if mt < 130_000 && my_inc <= 1500 {
                32.0
            } else {
                26.0
            };
            let mtg = opts.movestogo.map(|m| m.max(1) as f64).unwrap_or(default_mtg);
            let move_num = board.fullmove.max(1);
            let phase_factor = if move_num <= 6 {
                0.50
            } else if move_num <= 10 {
                0.78
            } else {
                1.0
            };
            let inc_mul = if mt < 3_500 {
                0.35
            } else if mt < 10_000 {
                0.55
            } else if mt < 25_000 {
                0.65
            } else {
                0.75
            };
            let base = ((mt as f64) / mtg + (my_inc as f64) * inc_mul) * phase_factor;
            let (max_frac, hard_mul) = if mt < 3_500 {
                (0.14, 1.65)
            } else if mt < 10_000 {
                (0.16, 1.80)
            } else if mt < 25_000 {
                (0.20, 1.90)
            } else if my_inc > 0 && mt < 130_000 && my_inc <= 1500 {
                (0.24, 1.95)
            } else {
                (0.42, 2.50)
            };
            let reserve = if mt < 4_000 { 250 } else { 350 };
            let hard_cap = (mt.saturating_sub(reserve) as f64).min((mt as f64) * max_frac).max(20.0);
            let hard = (base * hard_mul).min(hard_cap).max(20.0) as u64;
            let soft = (base * 0.88).min((hard as f64) * 0.72).max(12.0) as u64;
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
        self.double_exts = [0; MAX_PLY + 4];
        self.nmp_min_ply = 0;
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
            let m = root_list.get_move(i);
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

        let use_smp = self.threads > 1 && multi_pv == 1 && !self.helpers.is_empty();
        self.smp_stop.store(false, Ordering::Release);
        self.shared_nodes.store(0, Ordering::Relaxed);
        let mut helpers = if use_smp {
            std::mem::take(&mut self.helpers)
        } else {
            Vec::new()
        };
        let helper_board = if use_smp { Some(board.clone()) } else { None };

        std::thread::scope(|scope| {
            if use_smp {
                let hb = helper_board.as_ref().unwrap();
                for helper in helpers.iter_mut() {
                    let mut b_clone = hb.clone();
                    let max_d = effective_max_depth;
                    std::thread::Builder::new()
                        .name(format!("ketmon-smp-{}", helper.thread_id))
                        .stack_size(16 * 1024 * 1024)
                        .spawn_scoped(scope, move || {
                            helper.run_smp_helper(&mut b_clone, max_d);
                        })
                        .expect("spawn smp helper thread");
                }
            }

            for depth in 1..=effective_max_depth {
                self.seldepth = 0;

                if multi_pv == 1 {
                    self.root_excluded_len = 0;
                    let score;

                    if depth >= 4 && best_score.abs() < MATE_THRESHOLD {
                        let mut delta = self.params.asp_delta;
                        let mut alpha = (best_score - delta).max(-INF);
                        let mut beta = (best_score + delta).min(INF);
                        let mut s;
                        loop {
                            s = self.negamax(board, depth, alpha, beta, 0, true, false);
                            if self.stopped {
                                break;
                            }
                            if s <= alpha {
                                beta = (alpha + beta) / 2;
                                alpha = (alpha - delta).max(-INF);
                                delta += delta / 2 + 4;
                            } else if s >= beta {
                                beta = (beta + delta).min(INF);
                                delta += delta / 2 + 4;
                            } else {
                                break;
                            }
                            if delta > 800 {
                                alpha = -INF;
                                beta = INF;
                            }
                        }
                        score = s;
                    } else {
                        score = self.negamax(board, depth, -INF, INF, 0, true, false);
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
                    let total_nodes = self.nodes
                        + if use_smp {
                            self.shared_nodes.load(Ordering::Relaxed)
                        } else {
                            0
                        };
                    let nps = (total_nodes * 1000) / elapsed_ms;

                    if opts.emit_uci {
                        let pv_str: Vec<String> = best_pv.iter().map(|m| m.to_uci()).collect();
                        println!(
                            "info depth {} seldepth {} multipv 1 score {} nodes {} nps {} hashfull {} time {} pv {}",
                            depth,
                            self.seldepth,
                            format_score(best_score),
                            total_nodes,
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

                    if smart_tm && depth >= 5 {
                        let bm_nodes = self.root_nodes[best_move.from_sq()][best_move.to_sq()];
                        let node_frac = (bm_nodes as f64) / (self.nodes.max(1) as f64);
                        // Viridithas/Stockfish-style node-fraction + stability + eval-drop time scaling:
                        // bank time on obvious moves, invest up to 1.85x on unstable / sharp positions.
                        const BM_STAB: [f64; 6] = [1.28, 1.10, 0.98, 0.90, 0.83, 0.76];
                        let node_mul = (1.50 - node_frac) * 1.30;
                        let stab_mul = BM_STAB[(bm_stability as usize).min(5)];
                        let drop = prev_best_score - best_score;
                        let drop_mul = if depth >= 6 && best_score.abs() < MATE_THRESHOLD {
                            if drop >= 60 {
                                1.35
                            } else if drop >= 25 {
                                1.18
                            } else {
                                1.0
                            }
                        } else {
                            1.0
                        };
                        let scale = (node_mul * stab_mul * drop_mul).clamp(0.48, 1.85);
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
                        let sc = self.negamax(board, depth, -INF, INF, 0, true, false);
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

            if use_smp {
                self.smp_stop.store(true, Ordering::Release);
            }
        });

        if use_smp {
            self.helpers = helpers;
        }

        let total_nodes = self.nodes
            + if use_smp {
                self.shared_nodes.load(Ordering::Relaxed)
            } else {
                0
            };

        self.root_excluded_len = 0;
        SearchResult {
            best_move,
            score: best_score,
            depth: self.completed_depth,
            nodes: total_nodes,
            time_ms: self.start_time.elapsed().as_millis() as u64,
            pv: best_pv,
            book: false,
        }
    }

    fn run_smp_helper(&mut self, board: &mut Board, max_depth: i32) {
        self.age_heuristics();
        self.move_stack = [Move::NONE; MAX_PLY + 4];
        self.piece_stack = [NO_PIECE; MAX_PLY + 4];
        self.static_eval = [-INF; MAX_PLY + 4];
        self.excluded = [Move::NONE; MAX_PLY + 4];
        self.double_exts = [0; MAX_PLY + 4];
        self.nmp_min_ply = 0;
        self.root_excluded_len = 0;
        self.nodes = 0;
        self.last_flushed_nodes = 0;
        self.seldepth = 0;
        self.stopped = false;
        self.completed_depth = 0;
        self.max_nodes = u64::MAX;
        self.soft_limit_ms = u64::MAX;
        self.hard_limit_ms = u64::MAX;

        let tid = self.thread_id;
        let mut best_score = 0i32;
        let start_d = 1 + (tid as i32 & 1);
        for depth in start_d..=max_depth {
            // Classic Lazy SMP depth diversification: stagger helper depths to maximize shared TT coverage
            if depth > 3 && ((tid % 2 == 1 && depth % 2 == 0) || (tid % 4 == 2 && depth % 3 == 0)) {
                continue;
            }
            if self.smp_stop.load(Ordering::Relaxed) || self.external_stop.load(Ordering::Relaxed) {
                break;
            }
            self.seldepth = 0;
            let score = if depth >= 4 && best_score.abs() < MATE_THRESHOLD {
                let mut delta = self.params.asp_delta + ((tid & 3) as i32) * 4;
                let mut alpha = (best_score - delta).max(-INF);
                let mut beta = (best_score + delta).min(INF);
                let mut s;
                loop {
                    s = self.negamax(board, depth, alpha, beta, 0, true, false);
                    if self.stopped {
                        break;
                    }
                    if s <= alpha {
                        beta = (alpha + beta) / 2;
                        alpha = (alpha - delta).max(-INF);
                        delta += delta / 2 + 4;
                    } else if s >= beta {
                        beta = (beta + delta).min(INF);
                        delta += delta / 2 + 4;
                    } else {
                        break;
                    }
                    if delta > 800 {
                        alpha = -INF;
                        beta = INF;
                    }
                }
                s
            } else {
                self.negamax(board, depth, -INF, INF, 0, true, false)
            };
            if self.stopped {
                break;
            }
            self.completed_depth = depth;
            best_score = score;
        }
        let rem = self.nodes.saturating_sub(self.last_flushed_nodes);
        if rem > 0 {
            self.shared_nodes.fetch_add(rem, Ordering::Relaxed);
            self.last_flushed_nodes = self.nodes;
        }
    }
}
