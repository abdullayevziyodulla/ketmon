# Ketmon 1.0

A **zero-dependency chess engine built completely from scratch in JavaScript/Node.js**, featuring an interactive dark-studio Web UI, full UCI protocol support, and a native Lichess BOT runner (`BOT KetmonChess`).

**Live on Lichess:** https://lichess.org/@/KetmonChess

---

## Architecture & Features

- **Board & Move Generator** ([src/board.js](src/board.js), [src/constants.js](src/constants.js), [src/pst.js](src/pst.js)):
  - `0x88` board with incremental per-side piece lists, 24-bit packed moves, and zero-GC pre-allocated undo stacks.
  - O(1) incremental Material, PeSTO PST, game phase, and bishop-pair accumulators updated inside `makeMove`/`unmakeMove`.
  - Complete rules: castling, en passant (including discovered-check legality), promotions, 50-move rule, threefold repetition, insufficient material, checkmate, stalemate, FEN import/export, and SAN formatting.
  - Verified **100% exact** across all 6 canonical Perft benchmarks (**16.05M nodes at 5.63M nodes/sec**).
- **Zobrist Hashing & 2-Bucket Transposition Table** ([src/zobrist.js](src/zobrist.js), [src/tt.js](src/tt.js)):
  - Incremental 64-bit Zobrist hashing split into two 32-bit unsigned integers (zero `BigInt` allocations).
  - Flat `TypedArray` **2-bucket Transposition Table** (depth-preferred + always-replace with demotion, 32 MB default, configurable 1–512 MB via UCI `Hash`).
- **Evaluation** ([src/eval.js](src/eval.js)):
  - **O(1) Lazy Evaluation** fast path (`±2.40` pawn margin) skipping ray scans on lopsided subtrees.
  - PeSTO tapered middlegame/endgame tables, pawn-safe piece mobility (using zero-fill generation-stamped pawn attack maps), coordinated king attack-zone safety, knight outposts, rooks on the 7th rank & open files, bishop pair, passed/protected/doubled/isolated pawns, 50-move progress damping, and endgame mop-up.
- **Search** ([src/search.js](src/search.js), [src/see.js](src/see.js)):
  - Iterative deepening, aspiration windows, Principal Variation Search (PVS), MultiPV (top-N live candidate lines), and Quiescence Search with delta & SEE pruning.
  - **Static Exchange Evaluation (SEE)** with full X-ray slider discovery for capture ordering, quiescence pruning, and low-depth main-search capture pruning.
  - Singular Extensions, logarithmic LMR, History Gravity (bonus + malus), Killer moves, Countermove heuristic, Null-Move Pruning, Reverse Futility Pruning, Futility Pruning, Late Move Pruning, Internal Iterative Reductions (IIR), Improving flag, and check extensions.
- **Opening Book & Cloud Endgame Tablebase** ([src/book.js](src/book.js), [src/lichess-bot.js](src/lichess-bot.js)):
  - Built-in transposition-aware GM opening book (**48 lines / 407 unique positions**, `0 ms` lookup).
  - Native Lichess BOT runner with **Cloud Masters Opening Explorer** (`explorer.lichess.ovh/masters`), **7-piece Cloud Syzygy Endgame Tablebase** (`tablebase.lichess.ovh`), Below-Normal OS priority, and automated rated matchmaking.
- **Playable Web UI** ([src/server.js](src/server.js), [web/](web/)):
  - Runs Ketmon off the main thread in a Web Worker with atomic `SharedArrayBuffer` cancellation.
  - Drag-and-drop & click-to-move, offline Staunton SVG pieces, flipped eval bar, live climbing Depth counter, real-time MultiPV top-3 suggestion chips & board arrows, SAN move list, FEN puzzle loader, and Engine-vs-Engine mode.

---

## Quick Start

Requires **Node.js 18+** (zero `npm install` needed).

```bash
# Play against Ketmon in your browser (http://127.0.0.1:3456)
npm run web

# Run Ketmon as a UCI engine in the terminal
npm run uci

# Run tactical, SEE, book, MultiPV, and UCI tests
npm test

# Run the 6-position Perft move-generation verification suite
npm run perft
```

### Connecting to a Chess GUI (Arena, CuteChess, BanksiaGUI, Nibbler)

Add `ketmon.bat` (Windows) or `node src/uci.js` as a UCI engine.

---

## Running as a 24/7 Lichess BOT

1. Create a fresh Lichess account (0 games played) and generate an API token with `bot:play`, `challenge:read`, and `challenge:write`.
2. Copy `.env.example` to `.env` and set `LICHESS_TOKEN=lip_...`.
3. Upgrade and launch:

```bash
npm run lichess:upgrade
npm run lichess:matchmake
```

### Docker (Fly.io / Railway / VPS / Raspberry Pi)

```bash
docker build -t ketmon .
docker run -d --restart unless-stopped -e LICHESS_TOKEN=lip_your_token ketmon
```
