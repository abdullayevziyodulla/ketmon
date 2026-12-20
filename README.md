# Ketmon 2.0

A **from-scratch 64-bit bitboard chess engine in Rust** (with a zero-dependency JavaScript engine, dark-studio Web UI, UCI protocol support, and native Lichess BOT runner).

**Live on Lichess:** https://lichess.org/@/KetmonChess

---

## Performance (Single CPU Core)

| Benchmark | Ketmon 1.0 (JS) | **Ketmon 2.0 (Rust)** | Speedup |
| :--- | :---: | :---: | :---: |
| **Perft Suite (16.05M nodes)** | `2,852 ms` (`5.63M nps`) | **`421 ms` (`38.11M nps`)** | **6.8×** |
| **Kiwipete Depth 10** | `1,113 ms` (`276k nps`) | **`150 ms` (`2.18M nps`)** | **7.4×** |
| **Startpos Depth 12** | ~`2,000+ ms` | **`116 ms` (`2.27M nps`)** | **~17×** |

---

## Architecture

### Core Rust Engine (`engine-rs/`, 0 external crates)
- **Bitboards & Magic Attacks** ([bitboard.rs](engine-rs/src/bitboard.rs), [attacks.rs](engine-rs/src/attacks.rs), [board.rs](engine-rs/src/board.rs), [movegen.rs](engine-rs/src/movegen.rs)):
  - 64-bit hardware bitboards (`POPCNT`/`TZCNT` via `-C target-cpu=native`), compact fancy magic bitboards, 16-bit packed moves, O(1) incremental Zobrist + Pawn Hash + PeSTO accumulators, and zero-allocation stack `MoveList`.
  - Verified 100% exact across all 6 canonical Perft benchmarks.
- **Evaluation** ([eval.rs](engine-rs/src/eval.rs), [pst.rs](engine-rs/src/pst.rs)):
  - O(1) Lazy Evaluation (`±2.40` pawn margin) + 1 MB Pawn Structure Hash Table.
  - PeSTO tapered MG/EG tables, pawn-safe bitboard mobility, coordinated king attack-zone safety, open-file king penalties, knight outposts, connected/passed/protected pawns, rooks on open files & 7th rank, 50-move progress damping, and endgame mop-up.
- **Search & Transposition Table** ([search.rs](engine-rs/src/search.rs), [see.rs](engine-rs/src/see.rs), [tt.rs](engine-rs/src/tt.rs)):
  - 64 MB cache-friendly **2-bucket Transposition Table** (depth-preferred with demotion + always-replace).
  - Bitboard X-ray **Static Exchange Evaluation (SEE)**, Iterative Deepening, Aspiration Windows, PVS, Quiescence Search (delta + SEE pruning), Singular Extensions, Razoring, RFP, NMP, IIR, LMP, Futility, Main-Search SEE Pruning, Logarithmic LMR, Killers, Countermoves, History Gravity (bonus + malus), and Capture History.
- **UCI & Opening Book** ([uci.rs](engine-rs/src/uci.rs), [book.rs](engine-rs/src/book.rs)):
  - Non-blocking UCI loop (`Arc<AtomicBool>` instant `stop`/`quit`), configurable `Hash` & `OwnBook`, built-in transposition-aware GM opening book.

### Lichess BOT & Playable Web UI (`src/`, `web/`)
- **Lichess BOT** ([src/lichess-bot.js](src/lichess-bot.js)): Auto-detects the compiled Rust binary (`ketmon.exe` / `ketmon`) with Below-Normal OS priority, **Cloud Masters Opening Explorer** (`explorer.lichess.ovh/masters`), **7-piece Cloud Syzygy Endgame Tablebase** (`tablebase.lichess.ovh`), and automated increment-only rated Blitz matchmaking.
- **Playable Web UI** ([src/server.js](src/server.js), [web/](web/)): Dark-studio interactive chessboard with Web Worker MultiPV live suggestions, climbing depth counter, SVG board arrows, flipped eval bar, SAN move list, and FEN puzzle loader.

---

## Quick Start

```bash
# Build native Rust Ketmon 2.0 binary
cd engine-rs
cargo build --release
./target/release/ketmon --perft
./target/release/ketmon --bench
cd ..

# Play in your browser (http://127.0.0.1:3456)
npm run web

# Run Ketmon as a Lichess BOT (uses Rust binary automatically if built)
npm run lichess:matchmake
```

### Docker (24/7 Cloud / VPS / Raspberry Pi)

```bash
docker build -t ketmon .
docker run -d --restart unless-stopped -e LICHESS_TOKEN=lip_your_token ketmon
```
