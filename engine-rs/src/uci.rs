// Non-blocking UCI protocol handler using a dedicated search worker thread + AtomicBool stop flag.
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::Instant;

use crate::board::Board;
use crate::eval::{evaluate, PawnTable};
use crate::movegen::perft;
use crate::search::{SearchOptions, Searcher};
use crate::types::{INF, START_FEN};

#[cfg(all(has_nnue, any(nnue_kb16, nnue_qb64)))]
pub const ENGINE_NAME: &str = "Ketmon 6.1 NNUE";
#[cfg(all(has_nnue, not(any(nnue_kb16, nnue_qb64)), nnue_pairwise))]
pub const ENGINE_NAME: &str = "Ketmon 5.0 NNUE Pairwise";
#[cfg(all(has_nnue, not(any(nnue_kb16, nnue_qb64)), not(nnue_pairwise), nnue_kb8))]
pub const ENGINE_NAME: &str = "Ketmon 6.1 NNUE";
#[cfg(all(has_nnue, not(any(nnue_kb16, nnue_qb64)), not(nnue_pairwise), not(nnue_kb8), nnue_b8))]
pub const ENGINE_NAME: &str = "Ketmon 6.1 Lite NNUE";
#[cfg(all(has_nnue, not(any(nnue_kb16, nnue_qb64)), not(nnue_pairwise), not(nnue_kb8), not(nnue_b8)))]
pub const ENGINE_NAME: &str = "Ketmon 3.0 NNUE";
#[cfg(not(has_nnue))]
pub const ENGINE_NAME: &str = "Ketmon 2.2";
pub const ENGINE_AUTHOR: &str = "Built from scratch in Rust";

enum WorkerCmd {
    IsReady,
    NewGame,
    SetHash(usize),
    SetThreads(usize),
    SetOwnBook(bool),
    SetMultiPv(usize),
    SetParam(String, i32),
    Position(String, Vec<String>),
    Go(SearchOptions),
    DebugBoard,
    Eval,
    Perft(u32),
    Quit,
}

fn parse_position(tokens: &[&str]) -> (String, Vec<String>) {
    let mut idx = 1;
    let mut fen = START_FEN.to_string();
    if tokens.get(idx) == Some(&"startpos") {
        idx += 1;
    } else if tokens.get(idx) == Some(&"fen") {
        idx += 1;
        let mut fen_parts = Vec::new();
        while idx < tokens.len() && tokens[idx] != "moves" {
            fen_parts.push(tokens[idx]);
            idx += 1;
        }
        fen = fen_parts.join(" ");
    }
    let mut moves = Vec::new();
    if tokens.get(idx) == Some(&"moves") {
        idx += 1;
        while idx < tokens.len() {
            moves.push(tokens[idx].to_string());
            idx += 1;
        }
    }
    (fen, moves)
}

fn parse_go(tokens: &[&str]) -> SearchOptions {
    let mut opts = SearchOptions {
        use_book: true,
        emit_uci: true,
        ..Default::default()
    };
    let mut i = 1;
    while i < tokens.len() {
        match tokens[i] {
            "infinite" => opts.infinite = true,
            "depth" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse().ok()) {
                    opts.depth = Some(v);
                    i += 1;
                }
            }
            "movetime" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse().ok()) {
                    opts.movetime_ms = Some(v);
                    i += 1;
                }
            }
            "nodes" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse().ok()) {
                    opts.max_nodes = Some(v);
                    i += 1;
                }
            }
            "wtime" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse().ok()) {
                    opts.wtime_ms = Some(v);
                    i += 1;
                }
            }
            "btime" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse().ok()) {
                    opts.btime_ms = Some(v);
                    i += 1;
                }
            }
            "winc" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse().ok()) {
                    opts.winc_ms = Some(v);
                    i += 1;
                }
            }
            "binc" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse().ok()) {
                    opts.binc_ms = Some(v);
                    i += 1;
                }
            }
            "movestogo" => {
                if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse().ok()) {
                    opts.movestogo = Some(v);
                    i += 1;
                }
            }
            _ => {}
        }
        i += 1;
    }
    opts
}

pub fn run_uci_loop() {
    let stop_flag = Arc::new(AtomicBool::new(false));
    let worker_stop = Arc::clone(&stop_flag);
    let (tx, rx) = mpsc::channel::<WorkerCmd>();

    let handle = thread::Builder::new()
        .name("ketmon-search".into())
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
            let mut board = Board::new();
            let mut searcher = Searcher::new(64, Arc::clone(&worker_stop));
            let mut eval_pawn_tt = PawnTable::new();

            for cmd in rx {
                match cmd {
                    WorkerCmd::IsReady => {
                        println!("readyok");
                        let _ = io::stdout().flush();
                    }
                    WorkerCmd::NewGame => {
                        board = Board::new();
                        searcher.clear();
                    }
                    WorkerCmd::SetHash(mb) => {
                        searcher.resize_tt(mb);
                    }
                    WorkerCmd::SetThreads(n) => {
                        searcher.set_threads(n);
                    }
                    WorkerCmd::SetOwnBook(v) => {
                        searcher.own_book = v;
                    }
                    WorkerCmd::SetMultiPv(n) => {
                        searcher.multi_pv = n.clamp(1, 16);
                    }
                    WorkerCmd::SetParam(name, val) => {
                        searcher.set_param(&name, val);
                    }
                    WorkerCmd::Position(fen, moves) => {
                        if let Err(e) = board.load_fen(&fen) {
                            println!("info string error: {}", e);
                            continue;
                        }
                        for uci in moves {
                            if let Some(mv) = board.parse_uci_move(&uci) {
                                board.make_move(mv);
                            } else {
                                println!("info string illegal move: {}", uci);
                                break;
                            }
                        }
                    }
                    WorkerCmd::Go(opts) => {
                        worker_stop.store(false, Ordering::SeqCst);
                        let res = searcher.search(&mut board, &opts);
                        println!("bestmove {}", res.best_move.to_uci());
                        let _ = io::stdout().flush();
                    }
                    WorkerCmd::DebugBoard => {
                        print!("{}", board.to_ascii());
                        let _ = io::stdout().flush();
                    }
                    WorkerCmd::Eval => {
                        let sc = evaluate(&mut board, &mut eval_pawn_tt, -INF, INF);
                        println!("Static eval (side to move): {} cp", sc);
                        let _ = io::stdout().flush();
                    }
                    WorkerCmd::Perft(depth) => {
                        let t0 = Instant::now();
                        let nodes = perft(&mut board, depth);
                        let ms = t0.elapsed().as_millis().max(1);
                        let nps = (nodes as u128 * 1000) / ms;
                        println!("perft({}) = {} nodes in {}ms ({} nps)", depth, nodes, ms, nps);
                        let _ = io::stdout().flush();
                    }
                    WorkerCmd::Quit => break,
                }
            }
        })
        .expect("spawn search worker");

    let stdin = io::stdin();
    for line_res in stdin.lock().lines() {
        let Ok(raw) = line_res else { break };
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        match tokens[0] {
            "uci" => {
                println!("id name {}", ENGINE_NAME);
                println!("id author {}", ENGINE_AUTHOR);
                println!("option name Hash type spin default 64 min 1 max 4096");
                println!("option name Threads type spin default 1 min 1 max 64");
                println!("option name OwnBook type check default true");
                println!("option name MultiPV type spin default 1 min 1 max 16");
                println!("uciok");
                let _ = io::stdout().flush();
            }
            "isready" => {
                let _ = tx.send(WorkerCmd::IsReady);
            }
            "ucinewgame" => {
                stop_flag.store(true, Ordering::SeqCst);
                let _ = tx.send(WorkerCmd::NewGame);
            }
            "setoption" => {
                if let (Some(ni), Some(vi)) = (
                    tokens.iter().position(|&t| t == "name"),
                    tokens.iter().position(|&t| t == "value"),
                ) {
                    let name = tokens[(ni + 1)..vi].join(" ").to_ascii_lowercase();
                    let val = tokens[(vi + 1)..].join(" ");
                    if name == "hash" {
                        if let Ok(mb) = val.parse::<usize>() {
                            let _ = tx.send(WorkerCmd::SetHash(mb));
                        }
                    } else if name == "threads" {
                        if let Ok(n) = val.parse::<usize>() {
                            let _ = tx.send(WorkerCmd::SetThreads(n));
                        }
                    } else if name == "ownbook" {
                        let _ = tx.send(WorkerCmd::SetOwnBook(val.eq_ignore_ascii_case("true")));
                    } else if name == "multipv" {
                        if let Ok(n) = val.parse::<usize>() {
                            let _ = tx.send(WorkerCmd::SetMultiPv(n));
                        }
                    } else if let Ok(v) = val.parse::<i32>() {
                        let _ = tx.send(WorkerCmd::SetParam(name, v));
                    }
                }
            }
            "position" => {
                let (fen, moves) = parse_position(&tokens);
                let _ = tx.send(WorkerCmd::Position(fen, moves));
            }
            "go" => {
                let opts = parse_go(&tokens);
                let _ = tx.send(WorkerCmd::Go(opts));
            }
            "stop" => {
                stop_flag.store(true, Ordering::SeqCst);
            }
            "d" => {
                let _ = tx.send(WorkerCmd::DebugBoard);
            }
            "eval" => {
                let _ = tx.send(WorkerCmd::Eval);
            }
            "perft" => {
                let d = tokens.get(1).and_then(|s| s.parse().ok()).unwrap_or(5);
                let _ = tx.send(WorkerCmd::Perft(d));
            }
            "quit" => {
                stop_flag.store(true, Ordering::SeqCst);
                let _ = tx.send(WorkerCmd::Quit);
                break;
            }
            _ => {}
        }
    }

    stop_flag.store(true, Ordering::SeqCst);
    let _ = tx.send(WorkerCmd::Quit);
    let _ = handle.join();
}
