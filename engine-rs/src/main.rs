#![allow(dead_code)]

mod attacks;
mod bitboard;
mod board;
mod book;
mod datagen;
mod eval;
mod movegen;
mod nnue;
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
    // Initialize magic bitboards, Zobrist keys & NNUE (if embedded) upfront
    let _ = attacks::tables();
    let _ = zobrist::keys();
    let _ = nnue::network();

    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--perft") {
        run_perft_suite();
    } else if args.iter().any(|a| a == "--bench") {
        run_bench();
    } else if args.iter().any(|a| a == "--datagen") {
        datagen::run_datagen(&args[1..]);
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

        // Quiet blunder onto pawn-defended square
        let mut b3 = Board::new();
        b3.load_fen("4k3/3p4/8/8/4Q3/8/8/4K3 w - - 0 1").unwrap();
        let m3 = b3.parse_uci_move("e4e6").unwrap();
        assert_eq!(see(&b3, m3), -900);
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
            assert_eq!(b.non_pawn_hash, fresh.non_pawn_hash);
            assert_eq!(b.minor_hash, fresh.minor_hash);
        }
    }

    #[test]
    fn test_split_movegen_and_pseudo_legal() {
        let fens = [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2",
        ];

        for fen in fens {
            let mut b = Board::new();
            b.load_fen(fen).unwrap();

            let mut all = movegen::MoveList::new();
            movegen::generate_moves(&b, &mut all, false);

            let mut split = movegen::MoveList::new();
            movegen::generate_tacticals(&b, &mut split, true);
            movegen::generate_quiets(&b, &mut split);

            let mut all_v: Vec<u16> = (0..all.len).map(|i| all.get_move(i).0).collect();
            let mut split_v: Vec<u16> = (0..split.len).map(|i| split.get_move(i).0).collect();
            all_v.sort_unstable();
            split_v.sort_unstable();
            assert_eq!(all_v, split_v, "split movegen mismatch for FEN: {}", fen);

            // Every generated move must pass is_pseudo_legal
            for i in 0..all.len {
                let m = all.get_move(i);
                assert!(
                    b.is_pseudo_legal(m),
                    "generated move {:?} ({}) rejected by is_pseudo_legal in {}",
                    m,
                    m.to_uci(),
                    fen
                );
            }

            // Every move passing is_pseudo_legal across a full 16-bit sweep must be in all_v
            for raw in 1u16..=u16::MAX {
                let m = types::Move(raw);
                if b.is_pseudo_legal(m) {
                    assert!(
                        all_v.binary_search(&raw).is_ok(),
                        "illegal move {:?} (flag={}, from={}, to={}) accepted by is_pseudo_legal in {}",
                        m,
                        m.flag(),
                        m.from_sq(),
                        m.to_sq(),
                        fen
                    );
                }
            }
        }
    }

    #[test]
    fn test_bullet_record_size_and_symmetry() {
        assert_eq!(std::mem::size_of::<datagen::BulletRecord>(), 32);

        // Asymmetric position (White to move) and its exact vertical/color mirror (Black to move)
        let mut bw = Board::new();
        bw.load_fen("r1bq1rk1/ppp2ppp/2n1pn2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R w KQ - 0 6")
            .unwrap();
        let mut bb = Board::new();
        bb.load_fen("r1bqkb1r/pp2pppp/2n2n2/2pp4/3P4/2N1PN2/PPP2PPP/R1BQ1RK1 b kq - 0 6")
            .unwrap();

        let rw = datagen::BulletRecord::from_board(&bw, 42, 2);
        let rb = datagen::BulletRecord::from_board(&bb, 42, 2);
        assert_eq!(rw.to_bytes(), rb.to_bytes());
        assert_eq!(rw.occ.count_ones(), 31); // exercises odd piece count / last nibble
        assert_eq!(rw.ksq, 4); // e1 from White STM perspective
        assert_eq!(rw.opp_ksq, 6); // g8 flipped vertically -> g1 (sq 6)
    }

    #[test]
    fn test_nnue_feature_symmetry_and_incremental() {
        // Heap-allocate synthetic deterministic network (avoids stack overflow on large KTNNUE03)
        let mut net: Box<nnue::Network> = unsafe {
            let layout = std::alloc::Layout::new::<nnue::Network>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut nnue::Network;
            assert!(!ptr.is_null());
            Box::from_raw(ptr)
        };
        net.ft_bias = [12i16; nnue::HIDDEN_SIZE];
        net.out_bias = [7i32; nnue::OUTPUT_BUCKETS];
        net.eval_scale = nnue::EVAL_SCALE;
        for f in 0..nnue::INPUT_SIZE {
            for h in 0..nnue::HIDDEN_SIZE {
                net.ft_weights[f][h] = (((f * 31 + h * 17) % 101) as i16) - 50;
            }
        }
        for b in 0..nnue::OUTPUT_BUCKETS {
            for h in 0..(nnue::HIDDEN_SIZE * 2) {
                net.out_weights[b][h] = (((h * 13 + b * 7) % 997) as i16) - 498;
            }
        }

        let mut bw = Board::new();
        bw.load_fen("r1bq1rk1/ppp2ppp/2n1pn2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R w KQ - 0 6")
            .unwrap();
        let mut bb = Board::new();
        bb.load_fen("r1bqkb1r/pp2pppp/2n2n2/2pp4/3P4/2N1PN2/PPP2PPP/R1BQ1RK1 b kq - 0 6")
            .unwrap();

        let mut acc_w = nnue::Accumulator::default();
        let mut acc_b = nnue::Accumulator::default();
        nnue::refresh_with(&net, &bw, &mut acc_w);
        nnue::refresh_with(&net, &bb, &mut acc_b);

        let eval_w = nnue::evaluate_acc_with(&net, &acc_w, types::WHITE, bw.occ().count_ones() as usize);
        let eval_b = nnue::evaluate_acc_with(&net, &acc_b, types::BLACK, bb.occ().count_ones() as usize);
        let scalar_w = nnue::evaluate_acc_scalar(&net, &acc_w, types::WHITE, bw.occ().count_ones() as usize);
        let scalar_b = nnue::evaluate_acc_scalar(&net, &acc_b, types::BLACK, bb.occ().count_ones() as usize);
        assert_eq!(eval_w, eval_b);
        assert_eq!(eval_w, scalar_w, "SIMD eval diverged from scalar (W)");
        assert_eq!(eval_b, scalar_b, "SIMD eval diverged from scalar (B)");

        // When embedded ketmon.nnue is present, verify lazy incremental + Finny + SIMD across 2 plies (incl. castling/king moves)
        #[cfg(has_nnue)]
        {
            let embedded = nnue::network().unwrap();
            let mut b = Board::new();
            b.load_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
                .unwrap();
            let mut list = movegen::MoveList::new();
            movegen::generate_moves(&b, &mut list, false);
            for i in 0..list.len {
                let m = list.get_move(i);
                if b.make_move(m) {
                    let simd_sc = b.evaluate_nnue();
                    let mut fresh = nnue::Accumulator::default();
                    nnue::refresh(&b, &mut fresh);
                    assert_eq!(b.nnue_stack[b.nnue_ply].sides, fresh.sides, "NNUE mismatch after {}", m.to_uci());
                    let scalar_sc = nnue::evaluate_acc_scalar(embedded, &fresh, b.side, b.occ().count_ones() as usize);
                    assert_eq!(simd_sc, scalar_sc, "SIMD vs scalar mismatch after {}", m.to_uci());

                    // Also test a 2-ply deep king/castle response (exercises Finny cache reuse!)
                    let mut list2 = movegen::MoveList::new();
                    movegen::generate_moves(&b, &mut list2, false);
                    for j in 0..list2.len.min(6) {
                        let m2 = list2.get_move(j);
                        if b.make_move(m2) {
                            let simd_sc2 = b.evaluate_nnue();
                            let mut fresh2 = nnue::Accumulator::default();
                            nnue::refresh(&b, &mut fresh2);
                            assert_eq!(b.nnue_stack[b.nnue_ply].sides, fresh2.sides, "NNUE 2-ply mismatch after {} {}", m.to_uci(), m2.to_uci());
                            let scalar_sc2 = nnue::evaluate_acc_scalar(embedded, &fresh2, b.side, b.occ().count_ones() as usize);
                            assert_eq!(simd_sc2, scalar_sc2);
                            b.unmake_move();
                        }
                    }
                    b.unmake_move();
                }
            }
        }
    }
}
