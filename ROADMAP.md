# Ketmon Master Notes & Engineering Roadmap (v6.1 → v9.0)

> **Single source of truth** for Ketmon's current state, verified benchmarks, hard-won engineering lessons, and the step-by-step roadmap to **`3700+` CCRL Blitz (1T) / `2900–3000` Lichess BOT**.

---

## 1. Current State (`Ketmon 6.1 NNUE`)

- **Repository:** https://github.com/abdullayevziyodulla/ketmon (`v6.1.0` Release, GPL-3.0, GitHub Actions CI passing)
- **Live Lichess BOT:** [`BOT KetmonChess`](https://lichess.org/@/KetmonChess)
  - Ratings: **Blitz `~2586–2590`** (`284g`), **Bullet `2527`** (`107g`), **Rapid `2555`** (`14g`)
  - Active rules in `src/lichess-bot.js`:
    - `--blitz --rapid --blitz-goal 2600 --games 1` (plays Blitz until `>= 2600`, then auto-switches to Rapid)
    - Dynamic rating window: **`[my_live_rating .. 2699]`** (never loses Elo on a draw; never challenges `2700+` Stockfish/Leela clusters)
    - Blocked bots (both ways): `AggressiveStockfish`, `Weiawaga`
    - 6× `429` & network-drop retry on both engine and Cloud Syzygy moves
- **Editions (`v6.1.0`):**
  - **Ketmon 6.1 Full (`6.70 MB` `.exe`):** `6.02 MB` `KTNNUE03` `(768×8 HM+Fact → 512)×2 → SCReLU → 8` (`QA=255, QB=256`, `val_loss=0.011098`, `MAE=1.56 cp`), trained on **`378,875,366` pure Gen 4 (`nodes=6000`)** positions.
    - Verified vs Ketmon 5.1 (1T, 60g, `2s+50ms`): **`+11 -5 =44` (`55.0%`, `+35 Elo`)**
    - Verified vs Full-Power Stockfish 19 (1T, 40g, `2s+50ms`): **`+0 -16 =24` (`30.0%`, `60%` draws, `-147 Elo` — `+81 Elo` stronger than v5.1!)**
    - Estimated strength: **`~3350–3440` CCRL 40/15 (1T) / `~3460–3550` (4T)** · **`~3500–3580` CCRL Blitz (1T) / `~3600–3680` (4T)**
  - **Ketmon 6.1 Lite (`1.03 MB` `.exe`):** `0.38 MB` `KTNNUE02` `(768 → 256)×2 → SCReLU → 8` (`QA=181, QB=256`, `val_loss=0.011415`, `2.30M nps` 1T).
    - Verified vs Full 6.1 (1T, 60g): **`-76 Elo`** · vs SF19 `3190` (1T, 40g): **`-17 Elo`**
    - Estimated strength: **`~3280–3360` CCRL 40/15 (1T)** · **`~3425–3500` CCRL Blitz (1T) / `~3525–3600` (4T)**
- **Hardware & Cloud Status:**
  - **HP Victus Laptop:** Ryzen 5 5600H (6C/12T), 16 GB RAM, RTX 3050 4 GB CUDA.
    - **Plugged into AC (45W Turbo):** `8` threads hits **`9.5M – 14.8M nps`** (over **2× faster** than Azure `g4-be4` or laptop on battery!).
    - **On Battery:** Throttles to `~4.8M nps` — always plug in for rated games & GPU training.
  - **Azure (`ketmon-gen4-rg`):** `g4-be4` is **`VM deallocated`** (`$0.00/hr` compute). Remaining Student credit: **`$15.51` USD** (valid through `2027-12-21`).
  - **Fly.io:** Machine `78495e5f104138` is **`stopped`** (`$0/mo`).
  - **Local Datasets on Disk (gitignored):** `gen4_shards/` (**15 shards = `378,875,366` pure Gen 4 positions**, `11.29 GB` raw `.data` + `5.41 GB` `.zst`).

---

## 2. Hard-Won Engineering Lessons (Never Repeat!)

1. **Always test against BOTH previous Ketmon AND external Stockfish 19 Full Power:**
   - Self-play alone can hide overfitting! Our `16KB × 512` net won `+6 Elo` vs `8KB × 512` in self-play, yet lost **`-191 Elo`** against Stockfish 19 (`12.5%` vs `30.0%`) because its validation loss was worse (`0.011221` vs `0.011098`) and rare king squares were under-trained.
2. **Keep NNUE weights inside L3 cache (`<= 12 MB`) & watch real-time NPS:**
   - `1024`-wide (`12.6 MB`) and `16KB × 768` (`18.9 MB`) slowed NPS by `-17% to -30%`, wiping out eval gains in real-time games.
3. **Use `QA=181, QB=256` (NOT `QB=64`) for fast single-pass AVX2:**
   - `QB=64` introduced `11.37 cp` quantization error (`MAE`). `QA=181` (`181² = 32761 < 32767`) fits `vu * vu` in signed `i16`, giving the exact same 2.3× faster single-pass AVX2 loop while keeping full `QB=256` precision (`~1.9–2.4 cp` MAE).
4. **Never dilute newer self-play data with weaker older generations:**
   - Pure `378.9M` Gen 4 beat mixed `562M` (Gen 3 + Gen 4) dramatically (`+114 Elo` vs `+17 Elo`).
5. **Opposite-Colored Bishop (OCB) Endgame Bug Caught Live (`lUuGc8fk` vs `simple-bot`):**
   - Ketmon 6.1 was `+1.38` pawns up with rooks + opposite-colored bishops and voluntarily traded rooks (`57. Rf6?! Rxf6`), throwing away the win into a dead drawn OCB endgame. Why? Our OCB draw damper (`score * 58 / 100`) only exists in classical `#[cfg(not(has_nnue))]` in `eval.rs`, **not** in `#[cfg(has_nnue)]`!
6. **Local Rust build on Windows:**
   - Strip `LLVM-MinGW` from `$env:PATH` and prepend `$env:USERPROFILE\.cargo\bin` before running `cargo`. Always compile with `RUSTFLAGS="-C target-cpu=native"`.

---

## 3. Phase 1 — Everything Without New Self-Play Data (`Ketmon 6.1 → 7.0`, `$0` Local)

> **Rule:** Finish Phase 1 **before** generating Gen 5 so every future self-play position is `+80 to +140 Elo` higher quality! Test every patch one-by-one against **both** previous Ketmon (60g) **and** Full-Power Stockfish 19 (40g, 1T).

| # | Upgrade | What It Takes | Est. Time | Est. Elo Gain |
|---|---|---|---:|---:|
| **0** | **OCB & Drawish Endgame Scaling in NNUE `eval.rs`** | Port opposite-colored bishop draw scaling (`phase <= 4`, `score * 65 / 100`) + lone-minor zero-pawn damping into `#[cfg(has_nnue)]` in `engine-rs/src/eval.rs` | **~15 min** | **`+5 to +15 Elo`** *(endgame conversion)* |
| **1** | **Fractional `1024`-Scale LMR + `doDeeperSearch` Re-Search** | Replace coarse integer `±1` ply LMR adjustments in `engine-rs/src/search.rs` with fixed-point `1024`-unit reductions + deeper/shallower LMR re-search + SPSA tune | **~45 min** | **`+15 to +30 Elo`** |
| **2** | **4-Ply Continuation History + Pawn-Structure History + Capture History LMR** | Add 4-ply ContHist & pawn-hash quiet history tables in `engine-rs/src/search.rs` + capture history LMR adjustment | **~30 min** | **`+15 to +25 Elo`** |
| **3** | **Bigger Self-Built Opening Book (`1,800 → 10,000` positions)** | Expand `engine-rs/book/ketmon_book.tsv` via `scripts/build-book.mjs` using Ketmon 6.1/7.0 at depth 16–18 (10 threads) | **~2–3 hrs** *(background)* | **`+10 to +20 Elo`** *(Lichess)* |
| **4** | **Multi-Layer NNUE (`(768×8 → 512)×2 → L2(16) → L3(32) → 1`)** | Add quantized `i8/i16` AVX2 L2+L3 hidden layers in `nnue.rs` & `train_nnue.py`; train 5 epochs on existing `378.9M` Gen 4 shards on RTX 3050 | **~2.5 hrs** *(30m code + 2h GPU)* | **`+25 to +50 Elo`** |
| **5** | **NNUE Threat Inputs *(Esperimental `3016` / SF18 secret)*** | Add piece-attacks-piece / defends-piece sparse features in `board.rs` & `nnue.rs`; retrain on `378.9M` shards | **~4–6 hrs** *(2h Rust/SIMD + 3h GPU)* | **`+40 to +70 Elo`** |
| **6** | **Local 5-Piece Syzygy Probing Inside Search** | Download 5-piece Syzygy (~1 GB SSD) + add WDL probe inside `negamax` | **~1–2 hrs** | **`+15 to +25 Elo`** *(endgames)* |

- **Phase 1 Combined Realistic Target (`Ketmon 7.0`, accounting for overlap):** **`+80 to +140 Elo`**
  - **1 Thread:** `~3480` CCRL 40/15 · `~3630` CCRL Blitz
  - **4–8 Threads:** `~3620` CCRL 40/15 · **`~3740` CCRL Blitz** (`~2720–2820` Lichess BOT)

---

## 4. Phase 2 — Two-Wave `1B` Self-Play Datagen (`Ketmon 7.0 → 8.0 → 9.0`, `$0` Local)

> **Pro Tip:** Never generate all `1B` positions with one engine! Splitting into **two `500M` waves** yields **`+40 to +60 Elo` more** for the exact same compute.

- **Storage:** `1B` Bullet 32-byte records = **`32 GB`** raw `.data` (`~14 GB` `.zst` compressed).
- **Local Ryzen 5 5600H Speed (plugged in, 10 threads, `$0`):** `~160M–190M` positions per 24h (`~40M–50M` per overnight run).
- **RTX 3050 GPU Training (`$0`):** `~48 min/epoch` on `1B` (~3.2 hrs for 4 epochs) / `~24 min/epoch` on `500M` (~2 hrs for 5 epochs).

### Wave 1 — Gen 5 (`Ketmon 8.0`, **`+60 to +90 Elo`**)
- Generate **`500M` positions** at **`--nodes 8000`** using **Ketmon 7.0** (~2.5–3 days total or ~6 overnights on laptop).
- Train **Ketmon 8.0** NNUE (Multi-Layer + Threat Inputs + `16KB` now that data is 500M+!).
- **Projected Strength:** `~3550` CCRL 40/15 (1T) · **`~3700` CCRL Blitz (1T)** · **`~3800` CCRL Blitz (8T)** · `~2800–2900` Lichess BOT.

### Wave 2 — Gen 6 (`Ketmon 9.0`, **`+30 to +55 Elo`**)
- Generate **`500M` deeper positions** at **`--nodes 10000`** using the stronger **Ketmon 8.0** (~3–3.5 days total or ~7 overnights).
- Train **Ketmon 9.0** NNUE (on pure Gen 6 or weighted Gen 5 + Gen 6 `1B` total).
- **Projected Strength:** **`~3590` CCRL 40/15 (1T)** · **`~3740` CCRL Blitz (1T)** · **`~3840` CCRL Blitz (8T)** · **`~2860–2980+` Lichess BOT** (top-5 open-source engine territory!).

---

## 5. Non-Negotiable Constraints

1. **100% Original Engine:** Zero copied engine code, zero third-party NNUE weights, zero third-party datasets (CCRL/TCEC clean).
2. **Strict Verification:** Keep a patch ONLY if it passes `cargo test --release` AND proves real Elo against both the previous Ketmon baseline and Full-Power Stockfish 19.
3. **Never run two Lichess bot instances simultaneously** (`BOT KetmonChess` runs on ONE host at a time).
4. **Never commit** `.env`, `*.data`, `*.zst`, `gen*_shards/`, `.venv-nnue/`, `engines/`, or `ketmon-*-baseline.exe`.
5. **Azure Cost Safety:** Never spin up Azure VMs without explicit approval; always `az vm deallocate` / `delete` finished VMs.
