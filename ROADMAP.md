# Ketmon Roadmap & Handoff Guide (HP Victus → 3000+ Lichess)

> **Purpose of this document:** Complete context, architecture state, constraints, and step-by-step plan so development can seamlessly continue on the **HP Victus** laptop (Ryzen 5, 16 GB RAM, NVIDIA RTX 3050/3060 GPU) without losing any context or duplicating work.

---

## 1. Where Ketmon Stands Right Now

- **Engine:** **Ketmon 2.1** — 100% from-scratch **64-bit bitboard chess engine in Rust** (`engine-rs/`, zero external crates).
- **Lichess BOT Account:** [`BOT KetmonChess`](https://lichess.org/@/KetmonChess)
  - Established Blitz rating: ~`2194` (pre-v2.1, currently climbing after v2.1 deploy)
  - Bullet rating: ~`2384?` (13 games)
- **Verified Strength & Speed (Single Core):**
  - **Perft Suite:** `6/6` exact (`16,046,250` nodes in `408.8 ms` → **`39.25M nps`**)
  - **Unit Tests:** `5/5` passing (`cargo test --release`)
  - **Search Benchmark (`--bench`):** `479,062` nodes in `247 ms` (**47.6% fewer nodes** than v2.0's `914,784` nodes)
  - **Head-to-Head Match (v2.1 vs v2.0, 24 games, `1500ms+40ms`):** **`+9 -0 =15` (`68.8%`, undefeated — est. `+137 Elo`)**
- **Current Search & Eval Features Already Built:**
  - Magic bitboards, 16-bit packed moves, O(1) incremental Zobrist + Pawn Hash + PeSTO accumulators
  - 2-bucket TT with zero-extra-byte `static_eval` cache + Slot-1 main-search protection from qsearch eviction
  - PVS, Iterative Deepening, Aspiration Windows, TT-backed Quiescence Search (delta + SEE), Singular Extensions + Multi-Cut, IIR, RFP, Razoring, NMP, LMP, Futility, Main-Search SEE Pruning, Logarithmic LMR
  - Killers, Countermoves, History Gravity (bonus + malus), Capture History, L2-friendly 1-ply Continuation History (`conthist`), Pawn Correction History (`corrhist`)
  - Node-fraction + best-move-stability + eval-drop Smart Time Management
  - Tapered PeSTO eval, Pawn Hash Table (caching passed-pawn bitmasks), pawn-safe mobility, coordinated king safety, pawn threats, passed-pawn king-distance & rook-behind-passer, OCB & lone-minor draw scaling, 50-move progress damping, mop-up
  - Lichess BOT runner (`src/lichess-bot.js`): Cloud Masters Opening Explorer (`>= 60` GM games, `>= 43%` score) + 7-piece Cloud Syzygy Endgame Tablebase + Web UI SSE MultiPV=3 server (`src/server.js`)

---

## 2. Live 24/7 Production Hosting (Fly.io — Strictly Under $5/mo)

- **App:** `ketmon-lichess-bot` on **Fly.io** (Frankfurt, Germany — `fra`, ~12 ms ping to Lichess's France servers)
- **Machine:** 1 single worker (`78495e5f104138`), `shared-cpu-1x`, `512 MB` RAM, **no public IPv4**, no `[http_service]`
- **Fly.io Optimizations (`fly.toml`):**
  - `KETMON_HASH_MB = "256"` (exact 256 MB TT inside the existing 512 MB RAM → ~325 MB total, 0 extra cost)
  - `KETMON_OVERHEAD_MS = "200"` (tight overhead for ~12 ms Frankfurt ping)
  - `Dockerfile` automatically enables `RUSTFLAGS="-C target-cpu=x86-64-v2"` (hardware `POPCNT`/`SSE4.2`) on `x86_64` builds
- **Monthly Cost:** **~$3.65/month** → **$0** under Fly.io's $5/month free credit.

### Non-Negotiable Constraints
1. **Stay under $5/month on Fly.io** — keep strictly **1** `shared-cpu-1x` (`512mb`) machine (`fly deploy --ha=false`), no dedicated IPv4, no Oracle Cloud.
2. **Never run two bot instances simultaneously** on `KetmonChess` — the Fly.io worker is running 24/7 right now, so do **not** run `npm run lichess:matchmake` locally unless you stop Fly.io first (`fly machine stop` / `fly scale count worker=0`).
3. **100% Original Engine ("No Copy-Cat")** — learn algorithms & ideas from Chess Programming Wiki, Viridithas, Reckless, Stockfish PRs, and use open-source NNUE trainers like `bullet`, **but write all Ketmon engine code and generate all Ketmon NNUE training data from scratch** (no copying Stockfish/other engines or stealing weights!).
4. **Never commit `.env`** (contains secret `LICHESS_TOKEN`). On Fly.io it is already stored securely via `fly secrets`.

---

## 3. Why We Are Switching to the HP Victus

- **Previous PC (work PC):** Intel i3-10100 (4 cores / 8 threads, 12 GB RAM, no NVIDIA GPU) actively running Chrome, Telegram, and RingCentral — fine for compiling Rust (~9s) and small 24-game tests, but **cannot** run heavy multi-core self-play data generation or CUDA neural-network training.
- **New Dev Machine (HP Victus):** **AMD Ryzen 5 (multi-core CPU) + 16 GB RAM + NVIDIA RTX 3050/3060 GPU**
  - **Ryzen 5** → can run multi-threaded Ketmon self-play data generation (`10M–150M` positions) at full speed without interfering with work apps.
  - **NVIDIA RTX 3050/3060 (CUDA)** → trains custom quantized NNUE networks via [**Bullet**](https://github.com/jw1912/bullet) **50×–100× faster than CPU** (~10–20 minutes per NNUE generation!).
  - **Deploy Back to Fly.io:** The resulting quantized NNUE weights are only **~400 KB–1.5 MB** (`include_bytes!` embedded directly inside the Rust binary), stay well inside Fly.io's `512 MB` RAM limit, and still cost **$0/month** under the $5 Fly.io credit!

---

## 4. Step-by-Step Roadmap Toward `3000+` Lichess

### Phase 1: Fast Zero-Increment Mode (`1+0` Bullet / `3+0` Blitz) on Fly.io *(Optional Quick Win)*
- Now that Ketmon runs in Frankfurt (~12 ms ping), zero-increment `1+0` Bullet and `3+0` Blitz are safe and finish faster — making better use of Fly.io's `shared-cpu-1x` burst CPU bucket!
- Add a tight low-clock guard in `engine-rs/src/search.rs` (when `inc == 0` and clock `< 5s`, cap hard time to `3%` / `40–80 ms`) and add a `--bullet-zero` / `--blitz-zero` mode in `src/lichess-bot.js`.

### Phase 2: Pure-Rust Search Upgrades *(Target: **+100–200 Elo** → ~2550–2650 Lichess)*
Always verify every single change with the built-in head-to-head match runner (`scripts/match.mjs`) before keeping it!
1. **Staged Move Generation (`MovePicker`)**: Try `tt_move` first (pseudo-legality check) before even generating moves, then generate/score captures, then killers/countermove, then quiets last. Eliminates move-gen & scoring overhead on the ~85% of nodes that cut off on move #1!
2. **Non-Pawn & Minor-Piece Correction History (`corrhist`)**: Extend our existing `pawn_corr` with `white_non_pawn_corr`, `black_non_pawn_corr`, and `minor_corr` hash tables (one of the highest-Elo modern classical/NNUE search features).
3. **ProbCut**: At `depth >= 5`, if a shallow capture search beats `beta + margin`, prune immediately.
4. **2-ply Continuation History (Only When Needed)** & **Threat-Aware History / Capture History Tuning**: Add `2-ply` continuation history cleanly inside `MovePicker` (only fetched when quiet stage is actually reached → zero cache penalty on TT/capture cutoffs!).
5. **Countermeasure against Fly.io `shared-cpu-1x` throttling**: Keep `Hash = 256 MB` and tune smart time management so easy moves exit early and preserve burst CPU credits for tactical positions.

### Phase 3: Custom From-Scratch NNUE Pipeline on HP Victus *(Target: **+500–700 Elo** → **2850–3050+ Lichess**)*
1. **Build `ketmon --datagen` in Rust (`engine-rs/src/datagen.rs`)**:
   - Multi-threaded self-play using all Ryzen 5 threads (`--threads 8` or `10`).
   - Play random 8–9 ply balanced openings, search each move to fixed nodes (e.g. `5,000`–`10,000` nodes with soft randomization on move 1–2), adjudicate clear wins/draws, and save quiet non-check positions `(fen/board, eval, game_result)` in Bullet binary format (`.data` / Viriformat).
2. **Gen 1 NNUE (Trained on RTX 3050/3060 with `bullet`)**:
   - Generate **15M–30M positions** using Ketmon v2.2 (classical + Phase 2 search).
   - Train a compact perspective network: **`(768 → 256)×2 → 1`** with **SCReLU** activation and `int16` quantization (~400 KB weights file!).
   - Takes ~10–20 minutes on RTX 3050/3060.
3. **Pure-Rust Incremental NNUE Inference (`engine-rs/src/nnue.rs`)**:
   - Embed trained weights via `include_bytes!("../nnue/ketmon.nnue")`.
   - Maintain an accumulator stack `[Accumulator; MAX_PLY + 4]` updated incrementally (`add_feature` / `sub_feature`) inside `make_move` / `unmake_move`.
   - Write clean autovectorizable / SIMD (`SSE2` / `AVX2`) dot-product inference so Fly.io `x86-64-v2` evaluates NNUE at **~1.5M–2.5M+ nps** (often faster than heavy classical eval!).
   - Verify `+250 to +400 Elo` jump over classical Ketmon via `scripts/match.mjs`!
4. **Iterative Self-Play (Gen 2 → Gen 3) to Push Toward `3000+`**:
   - Use **Gen 1 NNUE** to generate **50M–150M** much higher-quality positions on the Victus Ryzen 5.
   - Train **Gen 2 / Gen 3 NNUE**: upgrade architecture to **`(768 → 512)×2 → 1`** (or **`(768 → 384)×2 → 1`** with **Horizontal Mirroring + 4–8 King Buckets** + **8 Output Material Buckets**) — still only ~1–2 MB embedded binary and blazing fast on Fly.io!
   - Re-verify every generation head-to-head with `scripts/match.mjs`, push to GitHub, and deploy to Fly.io (`fly deploy --ha=false --remote-only`).

---

## 5. Quick Setup Checklist on the HP Victus

```powershell
# 1. Prerequisites on HP Victus (Windows):
#    - Git, Node.js 22 LTS, Rust (https://rustup.rs)
#    - NVIDIA CUDA Toolkit (for Bullet GPU NNUE training)
#    - Fly.io CLI:
iwr https://fly.io/install.ps1 -useb | iex

# 2. Clone repo and build native Rust binary
git clone https://github.com/abdullayevziyodulla/ketmon.git
cd ketmon/engine-rs
cargo build --release
.\target\release\ketmon.exe --perft
.\target\release\ketmon.exe --bench
cd ..

# 3. Run a head-to-head Elo test between two binaries anytime:
node scripts/match.mjs <old_ketmon.exe> <new_ketmon.exe> 40 2000 50

# 4. Log into Fly.io and deploy updates directly to Frankfurt (still 1 worker, <$5/mo):
fly auth login
fly deploy --ha=false --remote-only
fly logs -a ketmon-lichess-bot
```

> **Tip for your next AI assistant session on the HP Victus:** Just say *"Read `ROADMAP.md` and let's start Phase 2 (or Phase 3 NNUE datagen)"* and it will have the entire history, goals, benchmarks, and Fly.io constraints immediately!
