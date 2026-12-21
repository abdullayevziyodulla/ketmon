// Multi-threaded self-play NNUE training data generator (native 32-byte Bullet `ChessBoard` format).
// Usage:
//   ketmon --datagen [--out ketmon.data] [--threads 8] [--positions 1000000] [--nodes 8000] [--hash 16] [--seed 42]
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::bitboard::pop_lsb;
use crate::board::Board;
use crate::movegen::{generate_moves, MoveList};
use crate::search::{SearchOptions, Searcher};
use crate::types::*;

/// Exact 32-byte `bulletformat::ChessBoard` binary record layout (STM-relative).
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct BulletRecord {
    pub occ: u64,        // 0..8:   occupancy bitboard from STM perspective
    pub pcs: [u8; 16],   // 8..24:  4-bit piece nibbles (bits 0..2 = piece 0..5, bit 3 = 0 STM / 1 opp)
    pub score: i16,      // 24..26: search score in centipawns (STM-relative)
    pub result: u8,      // 26:     game result (0 = STM loss, 1 = draw, 2 = STM win)
    pub ksq: u8,         // 27:     friendly king square (STM-relative, 0..63)
    pub opp_ksq: u8,     // 28:     opponent king square (opponent-relative, 0..63)
    pub extra: [u8; 3],  // 29..32: padding
}

impl BulletRecord {
    /// Encode `board` into STM-relative 32-byte Bullet format.
    pub fn from_board(board: &Board, stm_score: i32, stm_result: u8) -> Self {
        let stm = board.side;
        let opp = stm ^ 1;
        let flip = if stm == BLACK { 56usize } else { 0usize };

        let raw_occ = board.occ();
        let occ = if stm == BLACK { raw_occ.swap_bytes() } else { raw_occ };

        let mut pcs = [0u8; 16];
        let mut iter_occ = occ;
        let mut idx = 0usize;
        while iter_occ != 0 {
            let stm_sq = pop_lsb(&mut iter_occ);
            let board_sq = stm_sq ^ flip;
            let piece = board.mailbox[board_sq];
            let is_opp = if (board.colors[opp] & (1u64 << board_sq)) != 0 { 8u8 } else { 0u8 };
            let nibble = (piece & 7) | is_opp;
            pcs[idx >> 1] |= nibble << ((idx & 1) * 4);
            idx += 1;
        }

        let ksq = (board.king_sq(stm) ^ flip) as u8;
        let opp_ksq = (board.king_sq(opp) ^ (flip ^ 56)) as u8;

        BulletRecord {
            occ,
            pcs,
            score: stm_score.clamp(i16::MIN as i32 + 1, i16::MAX as i32) as i16,
            result: stm_result,
            ksq,
            opp_ksq,
            extra: [0; 3],
        }
    }

    #[inline(always)]
    pub fn to_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&self.occ.to_le_bytes());
        out[8..24].copy_from_slice(&self.pcs);
        out[24..26].copy_from_slice(&self.score.to_le_bytes());
        out[26] = self.result;
        out[27] = self.ksq;
        out[28] = self.opp_ksq;
        out[29..32].copy_from_slice(&self.extra);
        out
    }
}

struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        if s == 0 {
            s = 0xD1B5_4A32_D192_ED03;
        }
        XorShift64 { state: s }
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline(always)]
    fn gen_range(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

pub struct DatagenConfig {
    pub out_path: String,
    pub threads: usize,
    pub target_positions: u64,
    pub nodes_per_move: u64,
    pub hash_mb: usize,
    pub seed: u64,
}

impl DatagenConfig {
    pub fn from_args(args: &[String]) -> Self {
        let mut out_path = String::from("ketmon_datagen.data");
        let mut threads = thread::available_parallelism()
            .map(|n| n.get().saturating_sub(2).max(1))
            .unwrap_or(4);
        let mut target_positions = 1_000_000u64;
        let mut nodes_per_move = 8_000u64;
        let mut hash_mb = 16usize;
        let mut seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0xCAFE_BABE_1234_5678);

        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--out" => {
                    if let Some(v) = args.get(i + 1) {
                        out_path = v.clone();
                        i += 1;
                    }
                }
                "--threads" => {
                    if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                        threads = v.max(1);
                        i += 1;
                    }
                }
                "--positions" => {
                    if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                        target_positions = v.max(1);
                        i += 1;
                    }
                }
                "--nodes" => {
                    if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                        nodes_per_move = v.max(500);
                        i += 1;
                    }
                }
                "--hash" => {
                    if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                        hash_mb = v.clamp(1, 256);
                        i += 1;
                    }
                }
                "--seed" => {
                    if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                        seed = v;
                        i += 1;
                    }
                }
                _ => {}
            }
            i += 1;
        }

        DatagenConfig {
            out_path,
            threads,
            target_positions,
            nodes_per_move,
            hash_mb,
            seed,
        }
    }
}

fn play_random_opening(board: &mut Board, rng: &mut XorShift64) -> bool {
    board.load_fen(START_FEN).unwrap();
    let plies = 8 + rng.gen_range(2); // 8 or 9 random plies for balanced color variety
    let mut list = MoveList::new();
    let mut legal = [Move::NONE; MAX_MOVES];

    for _ in 0..plies {
        list.len = 0;
        generate_moves(board, &mut list, false);
        let mut count = 0usize;
        for i in 0..list.len {
            let m = list.get_move(i);
            if board.make_move(m) {
                legal[count] = m;
                count += 1;
                board.unmake_move();
            }
        }
        if count == 0 {
            return false;
        }
        let chosen = legal[rng.gen_range(count)];
        if !board.make_move(chosen) {
            return false;
        }
        if board.is_draw() {
            return false;
        }
    }
    true
}

fn generate_one_game(
    board: &mut Board,
    searcher: &mut Searcher,
    rng: &mut XorShift64,
    nodes_per_move: u64,
    buf: &mut Vec<(BulletRecord, usize)>,
) -> Option<u8> {
    buf.clear();

    // Retry until we get a balanced random opening (|eval| <= 350 cp)
    let mut opened = false;
    for _ in 0..16 {
        if !play_random_opening(board, rng) {
            continue;
        }
        searcher.clear();
        let verify = searcher.search(
            board,
            &SearchOptions {
                max_nodes: Some(5_000),
                use_book: false,
                emit_uci: false,
                ..Default::default()
            },
        );
        if verify.best_move.is_none() || verify.score.abs() > 350 {
            continue;
        }
        opened = true;
        break;
    }
    if !opened {
        return None;
    }

    let mut win_streak = 0u32;
    let mut win_side = WHITE;
    let mut draw_streak = 0u32;

    let mut white_result: u8 = 1; // 0 = Black win, 1 = Draw, 2 = White win

    for ply in 0..320usize {
        if board.is_draw() {
            white_result = 1;
            break;
        }

        let in_check = board.in_check();
        let res = searcher.search(
            board,
            &SearchOptions {
                max_nodes: Some(nodes_per_move),
                use_book: false,
                emit_uci: false,
                ..Default::default()
            },
        );

        if res.best_move.is_none() {
            white_result = if in_check {
                if board.side == WHITE { 0 } else { 2 }
            } else {
                1
            };
            break;
        }

        let stm = board.side;
        let score = res.score;

        // Filter: keep quiet, non-check, non-mate positions past initial opening moves
        if ply >= 6 && !in_check && !res.best_move.is_tactical() && score.abs() < 3_000 {
            let rec = BulletRecord::from_board(board, score, 1);
            buf.push((rec, stm));
        }

        // Win adjudication: |score| >= 2000 for 4 consecutive plies
        if score.abs() >= 2_000 {
            let ahead = if score > 0 { stm } else { stm ^ 1 };
            if win_streak > 0 && ahead == win_side {
                win_streak += 1;
            } else {
                win_side = ahead;
                win_streak = 1;
            }
            if win_streak >= 4 {
                white_result = if win_side == WHITE { 2 } else { 0 };
                break;
            }
        } else {
            win_streak = 0;
        }

        // Draw adjudication: ply >= 60, |score| <= 10 for 8 consecutive plies
        if ply >= 60 && score.abs() <= 10 && board.halfmove >= 8 {
            draw_streak += 1;
            if draw_streak >= 8 {
                white_result = 1;
                break;
            }
        } else {
            draw_streak = 0;
        }

        if !board.make_move(res.best_move) {
            return None;
        }
    }

    // Backfill STM-relative game outcome onto every buffered quiet position
    for (rec, stm) in buf.iter_mut() {
        rec.result = if *stm == WHITE { white_result } else { 2 - white_result };
    }

    Some(white_result)
}

pub fn run_datagen(args: &[String]) {
    let cfg = DatagenConfig::from_args(args);
    assert_eq!(std::mem::size_of::<BulletRecord>(), 32);

    println!("=== Ketmon 2.2 NNUE Self-Play Datagen (Bullet 32-byte .data) ===");
    println!(
        "Output: {} | Threads: {} | Target: {} positions | Nodes/move: {} | Hash/thread: {} MB",
        cfg.out_path, cfg.threads, cfg.target_positions, cfg.nodes_per_move, cfg.hash_mb
    );

    let file = File::create(&cfg.out_path).expect("failed to create datagen output file");
    let writer = Arc::new(Mutex::new(BufWriter::with_capacity(1 << 20, file)));

    let total_positions = Arc::new(AtomicU64::new(0));
    let total_games = Arc::new(AtomicU64::new(0));
    let wins_w = Arc::new(AtomicU64::new(0));
    let wins_b = Arc::new(AtomicU64::new(0));
    let draws = Arc::new(AtomicU64::new(0));
    let done = Arc::new(AtomicBool::new(false));
    let start = Instant::now();

    let mut handles = Vec::with_capacity(cfg.threads);
    for tid in 0..cfg.threads {
        let writer = Arc::clone(&writer);
        let total_positions = Arc::clone(&total_positions);
        let total_games = Arc::clone(&total_games);
        let wins_w = Arc::clone(&wins_w);
        let wins_b = Arc::clone(&wins_b);
        let draws = Arc::clone(&draws);
        let done = Arc::clone(&done);
        let target = cfg.target_positions;
        let nodes = cfg.nodes_per_move;
        let hash_mb = cfg.hash_mb;
        let seed = cfg.seed.wrapping_add((tid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));

        handles.push(thread::spawn(move || {
            let mut rng = XorShift64::new(seed);
            let mut board = Board::new();
            let stop = Arc::new(AtomicBool::new(false));
            let mut searcher = Searcher::new(hash_mb, stop);
            searcher.own_book = false;
            let mut game_buf: Vec<(BulletRecord, usize)> = Vec::with_capacity(256);
            let mut raw_bytes: Vec<u8> = Vec::with_capacity(256 * 32);

            while !done.load(Ordering::Relaxed) {
                let Some(w_res) = generate_one_game(&mut board, &mut searcher, &mut rng, nodes, &mut game_buf) else {
                    continue;
                };
                if game_buf.is_empty() {
                    continue;
                }

                raw_bytes.clear();
                for (rec, _) in &game_buf {
                    raw_bytes.extend_from_slice(&rec.to_bytes());
                }

                let added = game_buf.len() as u64;
                {
                    let mut guard = writer.lock().unwrap();
                    let cur = total_positions.load(Ordering::Relaxed);
                    if cur >= target {
                        done.store(true, Ordering::Relaxed);
                        break;
                    }
                    let take = (target - cur).min(added) as usize;
                    guard
                        .write_all(&raw_bytes[..take * 32])
                        .expect("failed writing datagen batch");
                    let next_total = total_positions.fetch_add(take as u64, Ordering::Relaxed) + take as u64;
                    if next_total >= target {
                        done.store(true, Ordering::Relaxed);
                    }
                }

                total_games.fetch_add(1, Ordering::Relaxed);
                match w_res {
                    2 => {
                        wins_w.fetch_add(1, Ordering::Relaxed);
                    }
                    0 => {
                        wins_b.fetch_add(1, Ordering::Relaxed);
                    }
                    _ => {
                        draws.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }));
    }

    // Progress reporter loop
    while !done.load(Ordering::Relaxed) {
        thread::sleep(Duration::from_secs(2));
        let pos = total_positions.load(Ordering::Relaxed);
        let games = total_games.load(Ordering::Relaxed);
        let elapsed = start.elapsed().as_secs_f64().max(0.001);
        let rate = (pos as f64) / elapsed;
        let rem = cfg.target_positions.saturating_sub(pos);
        let eta = if rate > 1.0 { (rem as f64) / rate } else { 0.0 };
        let ww = wins_w.load(Ordering::Relaxed);
        let wb = wins_b.load(Ordering::Relaxed);
        let dr = draws.load(Ordering::Relaxed);
        println!(
            "[datagen] {:>9} / {} pos | {:>7.0} pos/s | {:>5} games (W:{} D:{} B:{}) | ETA: {:.0}s",
            pos, cfg.target_positions, rate, games, ww, dr, wb, eta
        );
        if pos >= cfg.target_positions {
            done.store(true, Ordering::Relaxed);
            break;
        }
    }

    for h in handles {
        let _ = h.join();
    }
    writer.lock().unwrap().flush().expect("failed to flush datagen output");

    let pos = total_positions.load(Ordering::Relaxed);
    let games = total_games.load(Ordering::Relaxed);
    let elapsed = start.elapsed().as_secs_f64().max(0.001);
    println!(
        "Done! Generated {} positions across {} games in {:.1}s ({:.0} pos/s) -> {}",
        pos,
        games,
        elapsed,
        (pos as f64) / elapsed,
        cfg.out_path
    );
}
