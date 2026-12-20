#![allow(dead_code)]

mod attacks;
mod bitboard;
mod board;
mod book;
mod eval;
mod movegen;
mod pst;
mod search;
mod see;
mod tt;
mod types;
mod uci;
mod zobrist;

use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use board::Board;
use movegen::perft;
use search::{SearchOptions, Searcher};
use types::START_FEN;

fn run_perft_suite() {
    let suite: &[(&str, &str, u32, u64)] = &[
        ("Startpos (depth 5)", START_FEN, 5, 4_865_609),
        (
            "Kiwipete (depth 4)",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            4,
            4_085_603,
        ),
        (
            "Position 3 - EP & pins (depth 5)",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            5,
            674_624,
        ),
        (
            "Position 4 - promos & castling (depth 4)",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            4,
            422_333,
        ),
        (
            "Position 5 - tricky promos (depth 4)",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            4,
            2_103_487,
        ),
        (
            "Position 6 - middlegame (depth 4)",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            4,
            3_894_594,
        ),
    ];

    // Warm up magic tables before timing
    let _ = attacks::tables();

    println!("=== Ketmon 2.0 (Rust) Perft Suite ===");
    let mut total_nodes = 0u64;
    let total_start = Instant::now();
    let mut all_ok = true;

    for &(name, fen, depth, expected) in suite {
        let mut board = Board::new();
        board.load_fen(fen).unwrap();
        let t0 = Instant::now();
        let got = perft(&mut board, depth);
        let secs = t0.elapsed().as_secs_f64().max(1e-6);
        let mnps = (got as f64) / secs / 1e6;
        let ok = got == expected;
        if !ok {
            all_ok = false;
        }
        total_nodes += got;
        println!(
            "[{}] {:<42} got={:>10} expected={:>10} ({:>5.1}ms, {:>6.2}M nps)",
            if ok { "PASS" } else { "FAIL" },
            name,
            got,
            expected,
            secs * 1000.0,
            mnps
        );
    }

    let total_secs = total_start.elapsed().as_secs_f64().max(1e-6);
    println!(
        "\nTotal: {} nodes in {:.1}ms ({:.2}M nodes/sec)",
        total_nodes,
        total_secs * 1000.0,
        (total_nodes as f64) / total_secs / 1e6
    );
    if !all_ok {
        std::process::exit(1);
    }
}

fn run_bench() {
    let _ = attacks::tables();
    let stop = Arc::new(AtomicBool::new(false));
    let mut searcher = Searcher::new(64, stop);
    let mut board = Board::new();

    let positions = [
        ("Startpos (d12)", START_FEN, 12),
        (
            "Kiwipete (d10)",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            10,
        ),
        (
            "Tactical middlegame (d11)",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            11,
        ),
    ];

    println!("=== Ketmon 2.0 (Rust) Search Benchmark ===");
    let mut total_nodes = 0u64;
    let total_t0 = Instant::now();

    for &(label, fen, depth) in &positions {
        board.load_fen(fen).unwrap();
        searcher.clear();
        let opts = SearchOptions {
            depth: Some(depth),
            use_book: false,
            emit_uci: false,
            ..Default::default()
        };
        let res = searcher.search(&mut board, &opts);
        let ms = res.time_ms.max(1);
        let nps = (res.nodes * 1000) / ms;
        total_nodes += res.nodes;
        let pv_str: Vec<String> = res.pv.iter().take(8).map(|m| m.to_uci()).collect();
        println!(
            "{:<28} best={:<5} score={:>5}cp nodes={:>9} time={:>5}ms ({:.2}M nps) pv: {}",
            label,
            res.best_move.to_uci(),
            res.score,
            res.nodes,
            ms,
            (nps as f64) / 1e6,
            pv_str.join(" ")
        );
    }

    let total_ms = total_t0.elapsed().as_millis().max(1) as u64;
    println!(
        "\nTotal: {} nodes in {}ms ({:.2}M nodes/sec)",
        total_nodes,
        total_ms,
        ((total_nodes * 1000) as f64) / (total_ms as f64) / 1e6
    );
}

fn main() {
    // Initialize magic bitboards & Zobrist keys upfront
    let _ = attacks::tables();
    let _ = zobrist::keys();

    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--perft") {
        run_perft_suite();
    } else if args.iter().any(|a| a == "--bench") {
        run_bench();
    } else {
        uci::run_uci_loop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::see::see;
    use crate::types::MATE_THRESHOLD;

    #[test]
    fn test_fen_roundtrip_and_hash() {
        let fens = [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ];
        for fen in fens {
            let mut b = Board::new();
            b.load_fen(fen).unwrap();
            assert_eq!(b.to_fen(), fen);
            assert_eq!(b.hash, b.compute_hash());
        }
    }

    #[test]
    fn test_magic_bitboards_vs_slow_rays() {
        let test_occs = [0u64, 0xFFFF_0000_0000_FFFF, 0x00FF_183C_3C18_FF00, 0xA5A5_5A5A_A5A5_5A5A];
        for sq in 0..64 {
            for &occ in &test_occs {
                assert_eq!(attacks::rook_attacks(sq, occ), attacks::rook_attacks_slow(sq, occ));
                assert_eq!(attacks::bishop_attacks(sq, occ), attacks::bishop_attacks_slow(sq, occ));
            }
        }
    }

    #[test]
    fn test_see_accuracy() {
        let mut b1 = Board::new();
        b1.load_fen("4k3/3p4/4p3/8/4Q3/8/8/4K3 w - - 0 1").unwrap();
        let m1 = b1.parse_uci_move("e4e6").unwrap();
        assert_eq!(see(&b1, m1), -800);

        let mut b2 = Board::new();
        b2.load_fen("4r1k1/8/8/4r3/8/8/4R3/4R1K1 w - - 0 1").unwrap();
        let m2 = b2.parse_uci_move("e2e5").unwrap();
        assert_eq!(see(&b2, m2), 500);
    }

    #[test]
    fn test_tactical_mates() {
        let stop = Arc::new(AtomicBool::new(false));
        let mut searcher = Searcher::new(16, stop);
        let mut b = Board::new();

        // Mate in 1 (Qxf7#)
        b.load_fen("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4").unwrap();
        let r1 = searcher.search(&mut b, &SearchOptions { depth: Some(4), ..Default::default() });
        assert_eq!(r1.best_move.to_uci(), "h5f7");
        assert!(r1.score > MATE_THRESHOLD);

        // Clearance Mate in 2 (Nf6+ gxf6 Bxf7#)
        searcher.clear();
        b.load_fen("r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 0").unwrap();
        let r2 = searcher.search(&mut b, &SearchOptions { depth: Some(6), ..Default::default() });
        assert_eq!(r2.best_move.to_uci(), "d5f6");
        assert!(r2.score > MATE_THRESHOLD);

        // Smothered Mate in 2 (Qg8+ Rxg8 Nf7#)
        searcher.clear();
        b.load_fen("r6k/6pp/7N/8/8/1Q6/8/6K1 w - - 0 1").unwrap();
        let r3 = searcher.search(&mut b, &SearchOptions { depth: Some(6), ..Default::default() });
        assert_eq!(r3.best_move.to_uci(), "b3g8");
        assert!(r3.score > MATE_THRESHOLD);
    }

    #[test]
    fn test_incremental_hash_and_eval_integrity() {
        let stop = Arc::new(AtomicBool::new(false));
        let mut searcher = Searcher::new(16, stop);
        let mut b = Board::new();
        for _ in 0..16 {
            let res = searcher.search(
                &mut b,
                &SearchOptions {
                    depth: Some(5),
                    use_book: false,
                    ..Default::default()
                },
            );
            assert!(!res.best_move.is_none());
            assert!(b.make_move(res.best_move));
            assert_eq!(b.hash, b.compute_hash());
            let mut fresh = Board::new();
            fresh.load_fen(&b.to_fen()).unwrap();
            assert_eq!(b.mg, fresh.mg);
            assert_eq!(b.eg, fresh.eg);
            assert_eq!(b.phase, fresh.phase);
            assert_eq!(b.pawn_hash, fresh.pawn_hash);
        }
    }
}
