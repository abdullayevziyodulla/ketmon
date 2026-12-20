# Ketmon

A **100% from-scratch 64-bit bitboard chess engine in Rust** (0 external crates), paired with a dark-studio Web UI, UCI protocol support, native Lichess BOT runner, and 24/7 Fly.io cloud deployment.

- **Live on Lichess:** https://lichess.org/@/KetmonChess
- **Development Roadmap & HP Victus NNUE Handoff:** [ROADMAP.md](ROADMAP.md)

---

## Performance (Single CPU Core)

| Benchmark | Ketmon 1.0 (JS) | Ketmon 2.0 (Rust) | **Ketmon 2.1 (Rust)** |
| :--- | :---: | :---: | :---: |
| **Perft Suite (16.05M nodes)** | `2,852 ms` (`5.63M nps`) | `421 ms` (`38.11M nps`) | **`409 ms` (`39.25M nps`)** |
| **Kiwipete Depth 10** | `1,113 ms` | `148 ms` (`326k` nodes) | **`57 ms` (`121k` nodes)** |
| **Tactical Middlegame Depth 11** | — | `141 ms` (`324k` nodes) | **`68 ms` (`141k` nodes)** |
| **Startpos Depth 12** | ~`2,000+ ms` | `112 ms` (`263k` nodes) | **`103 ms` (`215k` nodes)** |
| **Head-to-Head vs v2.0 (24g)** | — | baseline | **`+9 -0 =15` (`68.8%`, `+137 Elo`)** |

---

## Architecture

### Core Rust Engine (`engine-rs/`, 0 external crates)
- **Bitboards & Magic Attacks** ([bitboard.rs](engine-rs/src/bitboard.rs), [attacks.rs](engine-rs/src/attacks.rs), [board.rs](engine-rs/src/board.rs), [movegen.rs](engine-rs/src/movegen.rs)):
  - 64-bit hardware bitboards (`POPCNT`/`TZCNT`), compact fancy magic bitboards, 16-bit packed moves, O(1) incremental Zobrist + Pawn Hash + PeSTO accumulators, and zero-allocation stack `MoveList`.
  - Verified 100% exact across all 6 canonical Perft benchmarks.
- **Evaluation** ([eval.rs](engine-rs/src/eval.rs), [pst.rs](engine-rs/src/pst.rs)):
  - PeSTO tapered MG/EG tables + 2 MB Pawn Structure Hash Table (caching passed-pawn bitmasks) + O(1) Lazy Evaluation in quiescence.
  - Pawn-safe bitboard mobility, coordinated king attack-zone safety, open-file king penalties, pawn threats, knight outposts, connected/passed/protected pawns, king-to-passed-pawn endgame distance, rook behind passer, rooks on open files & 7th rank, opposite-colored bishop & lone-minor draw scaling, 50-move progress damping, and endgame mop-up.
- **Search & Transposition Table** ([search.rs](engine-rs/src/search.rs), [see.rs](engine-rs/src/see.rs), [tt.rs](engine-rs/src/tt.rs)):
  - Cache-friendly **2-bucket Transposition Table** (16 bytes/entry with zero-extra-byte `static_eval` cache & Slot-1 main-search protection; `256 MB` on Fly.io).
  - Bitboard X-ray **Static Exchange Evaluation (SEE)**, Iterative Deepening, Aspiration Windows, PVS, TT-backed Quiescence Search (delta + SEE pruning), Singular Extensions + Multi-Cut, Razoring, RFP, NMP, IIR, LMP, Futility, Main-Search SEE Pruning, Logarithmic LMR.
  - Killers, Countermoves, History Gravity (bonus + malus), Capture History, L2-friendly **1-ply Continuation History**, **Pawn Correction History (`corrhist`)**, and node-fraction/stability Smart Time Management.
- **UCI & Opening Book** ([uci.rs](engine-rs/src/uci.rs), [book.rs](engine-rs/src/book.rs)):
  - Non-blocking UCI loop (`Arc<AtomicBool>` instant `stop`/`quit`), configurable `Hash`, `MultiPV`, & `OwnBook`, built-in transposition-aware GM opening book.

### Lichess BOT, Web UI & Testing (`src/`, `web/`, `scripts/`)
- **Lichess BOT** ([src/lichess-bot.js](src/lichess-bot.js)): Drives the native Rust binary with Below-Normal OS priority, **Cloud Masters Opening Explorer**, **7-piece Cloud Syzygy Endgame Tablebase**, configurable `KETMON_HASH_MB` & `KETMON_OVERHEAD_MS`, and automated rated Blitz/Bullet matchmaking.
- **Playable Web UI** ([src/server.js](src/server.js), [web/](web/)): Dark-studio interactive chessboard powered by live Rust SSE MultiPV=3 analysis, climbing depth counter, SVG board arrows, flipped eval bar, SAN move list, and FEN puzzle loader.
- **Elo Match Runner** ([scripts/match.mjs](scripts/match.mjs)): Portable UCI head-to-head tournament script across 20 balanced openings (both colors per pair).

---

## Quick Start

```bash
# Build native Rust binary & run tests/benchmarks
cd engine-rs
cargo build --release
cargo test --release
./target/release/ketmon --perft
./target/release/ketmon --bench
cd ..

# Play in your browser (http://127.0.0.1:3456)
npm run web

# Run head-to-head match between two binaries
node scripts/match.mjs <old_bin> <new_bin> 24 1500 40
```

### 24/7 Cloud Hosting on Fly.io (<$5/month)

Configured in [fly.toml](fly.toml) + [Dockerfile](Dockerfile) for **Frankfurt (`fra`)** (`shared-cpu-1x`, `512 MB` RAM, `256 MB` Hash, no public IPv4 — ~$3.65/month):

```bash
fly secrets set --stage LICHESS_TOKEN=lip_your_token
fly deploy --ha=false --remote-only
```
