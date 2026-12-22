// Parallel SPSA (Simultaneous Perturbation Stochastic Approximation) Search Tuner for Ketmon
// Simultaneously tunes all 14 core pruning/reduction/search parameters via ultra-fast self-play.
//
// Usage: node scripts/spsa.mjs [iterations=120] [pairs_per_iter=8] [workers=8] [base_ms=450] [inc_ms=12]
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { Board } from '../src/board.js';

try {
  os.setPriority(os.constants.priority.PRIORITY_BELOW_NORMAL);
} catch {}

const ITERS = Math.max(10, parseInt(process.argv[2] || '120', 10));
const PAIRS_PER_ITER = Math.max(2, parseInt(process.argv[3] || '8', 10));
const WORKERS = Math.max(1, parseInt(process.argv[4] || '8', 10));
const BASE_MS = Math.max(150, parseInt(process.argv[5] || '450', 10));
const INC_MS = Math.max(5, parseInt(process.argv[6] || '12', 10));
const ENGINE_BIN = path.resolve('engine-rs/target/release/ketmon.exe');
const OUT_JSON = path.resolve('spsa_tuned.json');

// 14 core search parameters (scaled cleanly with Fishtest-style c_0 perturbation widths)
const PARAMS = [
  { name: 'rfp_impr', val: 66, min: 20, max: 130, c: 8, r: 0.08 },
  { name: 'rfp_non_impr', val: 86, min: 25, max: 150, c: 10, r: 0.08 },
  { name: 'razor_margin', val: 250, min: 80, max: 420, c: 24, r: 0.08 },
  { name: 'nmp_eval_div', val: 180, min: 60, max: 320, c: 20, r: 0.08 },
  { name: 'probcut_margin', val: 210, min: 70, max: 360, c: 22, r: 0.08 },
  { name: 'futility_base', val: 110, min: 35, max: 210, c: 14, r: 0.08 },
  { name: 'see_cap_margin', val: 65, min: 20, max: 150, c: 10, r: 0.08 },
  { name: 'qhist_impr', val: 3600, min: 1000, max: 7500, c: 400, r: 0.08 },
  { name: 'qhist_non_impr', val: 2600, min: 800, max: 6000, c: 320, r: 0.08 },
  { name: 'lmr_base', val: 65, min: 15, max: 140, c: 12, r: 0.08 },
  { name: 'lmr_div', val: 225, min: 130, max: 350, c: 18, r: 0.08 },
  { name: 'lmr_hist_div', val: 7500, min: 2500, max: 16000, c: 900, r: 0.08 },
  { name: 'asp_delta', val: 16, min: 6, max: 40, c: 3, r: 0.08 },
  { name: 'qs_delta', val: 200, min: 60, max: 340, c: 22, r: 0.08 },
];

// 32 sharp & balanced openings for high decisive-game rate in SPSA
const OPENINGS = [
  ['e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1b5', 'a7a6'],
  ['e2e4', 'c7c5', 'g1f3', 'd7d6', 'd2d4', 'c5d4', 'f3d4', 'g8f6', 'b1c3'],
  ['d2d4', 'd7d5', 'c2c4', 'e7e6', 'b1c3', 'g8f6'],
  ['d2d4', 'g8f6', 'c2c4', 'g7g6', 'b1c3', 'f8g7', 'e2e4', 'd7d6'],
  ['e2e4', 'e7e6', 'd2d4', 'd7d5', 'b1c3', 'g8f6'],
  ['e2e4', 'c7c6', 'd2d4', 'd7d5', 'b1c3', 'd5e4', 'c3e4'],
  ['c2c4', 'e7e5', 'b1c3', 'g8f6', 'g1f3', 'b8c6'],
  ['d2d4', 'g8f6', 'c2c4', 'e7e6', 'g1f3', 'd7d5'],
  ['e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1c4', 'f8c5', 'c2c3'],
  ['g1f3', 'd7d5', 'd2d4', 'g8f6', 'c2c4', 'c7c6'],
  ['e2e4', 'c7c5', 'g1f3', 'e7e6', 'd2d4', 'c5d4', 'f3d4', 'a7a6'],
  ['d2d4', 'f7f5', 'g2g3', 'g8f6', 'f1g2', 'e7e6'],
  ['e2e4', 'd7d6', 'd2d4', 'g8f6', 'b1c3', 'g7g6'],
  ['d2d4', 'g8f6', 'c2c4', 'e7e6', 'b1c3', 'f8b4'],
  ['e2e4', 'e7e5', 'b1c3', 'g8f6', 'f2f4', 'd7d5'],
  ['d2d4', 'd7d5', 'c1f4', 'g8f6', 'e2e3', 'c7c5'],
  ['e2e4', 'e7e5', 'g1f3', 'g8f6', 'f3e5', 'd7d6', 'e5f3', 'f6e4'],
  ['d2d4', 'g8f6', 'c2c4', 'c7c5', 'd4d5', 'e7e6', 'b1c3'],
  ['e2e4', 'c7c5', 'b1c3', 'b8c6', 'g2g3', 'g7g6', 'f1g2'],
  ['g1f3', 'g8f6', 'g2g3', 'd7d5', 'f1g2', 'c7c6'],
  ['e2e4', 'e7e5', 'f2f4', 'e5f4', 'g1f3', 'd7d5'],
  ['e2e4', 'c7c5', 'g1f3', 'b8c6', 'd2d4', 'c5d4', 'f3d4', 'g8f6', 'b1c3', 'e7e5'],
  ['d2d4', 'g8f6', 'c2c4', 'g7g6', 'b1c3', 'd7d5', 'c4d5', 'f6d5', 'e2e4'],
  ['e2e4', 'e7e6', 'd2d4', 'd7d5', 'b1c3', 'f8b4', 'e4e5', 'c7c5'],
  ['e2e4', 'c7c6', 'd2d4', 'd7d5', 'e4e5', 'c8f5', 'g1f3', 'e7e6'],
  ['d2d4', 'd7d5', 'c2c4', 'd5c4', 'g1f3', 'g8f6', 'e2e3'],
  ['e2e4', 'e7e5', 'g1f3', 'b8c6', 'd2d4', 'e5d4', 'f3d4', 'g8f6'],
  ['d2d4', 'g8f6', 'c1g5', 'e7e6', 'e2e4', 'h7h6'],
  ['e2e4', 'g8f6', 'e4e5', 'f6d5', 'd2d4', 'd7d6'],
  ['e2e4', 'd7d5', 'e4d5', 'd8d5', 'b1c3', 'd5a5'],
  ['c2c4', 'c7c5', 'b1c3', 'b8c6', 'g2g3', 'g7g6'],
  ['d2d4', 'g8f6', 'c2c4', 'c7c5', 'd4d5', 'b7b5', 'c4b5', 'a7a6'],
];

class PersistentEngine {
  constructor(binPath) {
    this.child = spawn(binPath, [], { stdio: ['pipe', 'pipe', 'ignore'] });
    try {
      if (this.child.pid) os.setPriority(this.child.pid, os.constants.priority.PRIORITY_BELOW_NORMAL);
    } catch {}
    this.buf = '';
    this.waiter = null;
    this.child.stdout.on('data', (chunk) => {
      this.buf += chunk.toString('utf8');
      let nl;
      while ((nl = this.buf.indexOf('\n')) !== -1) {
        const line = this.buf.slice(0, nl).trim();
        this.buf = this.buf.slice(nl + 1);
        if (this.waiter && this.waiter.match(line)) {
          const w = this.waiter;
          this.waiter = null;
          w.resolve(line);
        }
      }
    });
  }

  send(cmd) {
    this.child.stdin.write(cmd + '\n');
  }

  waitFor(match) {
    return new Promise((resolve) => {
      this.waiter = { match, resolve };
    });
  }

  async init() {
    this.send('uci');
    await this.waitFor((l) => l === 'uciok');
    this.send('setoption name Threads value 1');
    this.send('setoption name Hash value 16');
    this.send('setoption name OwnBook value false');
    this.send('isready');
    await this.waitFor((l) => l === 'readyok');
  }

  async setParams(paramMap) {
    for (const [k, v] of Object.entries(paramMap)) {
      this.send(`setoption name ${k} value ${v}`);
    }
    this.send('ucinewgame');
    this.send('isready');
    await this.waitFor((l) => l === 'readyok');
  }

  async newGame() {
    this.send('ucinewgame');
    this.send('isready');
    await this.waitFor((l) => l === 'readyok');
  }

  async go(moves, wtime, btime) {
    this.send(moves.length ? `position startpos moves ${moves.join(' ')}` : 'position startpos');
    this.send(`go wtime ${Math.max(10, Math.floor(wtime))} btime ${Math.max(10, Math.floor(btime))} winc ${INC_MS} binc ${INC_MS}`);
    const line = await this.waitFor((l) => l.startsWith('bestmove '));
    return line.split(/\s+/)[1];
  }

  quit() {
    try {
      this.send('quit');
    } catch {}
    setTimeout(() => {
      try {
        this.child.kill();
      } catch {}
    }, 150);
  }
}

async function playGame(whiteEng, blackEng, opening) {
  await whiteEng.newGame();
  await blackEng.newGame();
  const board = new Board();
  const moves = [];
  for (const uci of opening) {
    const m = board.parseUciMove(uci);
    if (!m) throw new Error(`Bad opening move ${uci}`);
    board.makeMove(m);
    moves.push(uci);
  }

  let wtime = BASE_MS;
  let btime = BASE_MS;

  for (let ply = 0; ply < 220; ply++) {
    const legal = board.generateLegalMoves();
    if (legal.length === 0) {
      if (board.inCheck()) return board.side === 0 ? -1 : 1;
      return 0;
    }
    if (board.isDraw()) return 0;

    const isWhite = board.side === 0;
    const eng = isWhite ? whiteEng : blackEng;
    const t0 = Date.now();
    const uci = await eng.go(moves, wtime, btime);
    const dt = Date.now() - t0;

    if (isWhite) {
      wtime = wtime - dt + INC_MS;
      if (wtime <= -150) return -1;
    } else {
      btime = btime - dt + INC_MS;
      if (btime <= -150) return 1;
    }

    const mv = board.parseUciMove(uci);
    if (!mv) return isWhite ? -1 : 1;
    board.makeMove(mv);
    moves.push(uci);
  }
  return 0;
}

async function main() {
  if (!fs.existsSync(ENGINE_BIN)) throw new Error(`Missing ${ENGINE_BIN}`);

  console.log(
    `=== Ketmon SPSA Search Tuner | ${PARAMS.length} params | ${ITERS} iters x ${PAIRS_PER_ITER * 2}g = ${ITERS * PAIRS_PER_ITER * 2} games | TC: ${BASE_MS}ms+${INC_MS}ms | Workers: ${WORKERS} ===`
  );

  // Persistent worker pool (each worker owns 1 Plus engine and 1 Minus engine)
  const pool = [];
  for (let i = 0; i < WORKERS; i++) {
    const ePlus = new PersistentEngine(ENGINE_BIN);
    const eMinus = new PersistentEngine(ENGINE_BIN);
    await ePlus.init();
    await eMinus.init();
    pool.push({ ePlus, eMinus });
  }

  const theta = PARAMS.map((p) => p.val);
  const A = Math.max(10, Math.round(ITERS * 0.1));
  const alpha = 0.602;
  const gamma = 0.101;
  const t0 = Date.now();
  let totalGames = 0;
  let opCursor = 0;

  for (let k = 0; k < ITERS; k++) {
    const cScale = 1.0 / Math.pow(k + 1, gamma);
    const aScale = Math.pow(A + 1, alpha) / Math.pow(A + k + 1, alpha);

    const delta = PARAMS.map(() => (Math.random() < 0.5 ? -1 : 1));
    const plusMap = {};
    const minusMap = {};
    const cK = [];

    for (let i = 0; i < PARAMS.length; i++) {
      const p = PARAMS[i];
      const ck = Math.max(1.0, p.c * cScale);
      cK.push(ck);
      plusMap[p.name] = Math.round(Math.min(p.max, Math.max(p.min, theta[i] + ck * delta[i])));
      minusMap[p.name] = Math.round(Math.min(p.max, Math.max(p.min, theta[i] - ck * delta[i])));
    }

    // Configure all workers with this iteration's (plus, minus) vectors
    await Promise.all(
      pool.map(async ({ ePlus, eMinus }) => {
        await ePlus.setParams(plusMap);
        await eMinus.setParams(minusMap);
      })
    );

    // Play PAIRS_PER_ITER color-swapped pairs across the persistent worker pool
    let nextPair = 0;
    let wPlus = 0, wMinus = 0, draws = 0;
    const baseOp = opCursor;
    opCursor = (opCursor + PAIRS_PER_ITER) % OPENINGS.length;

    await Promise.all(
      pool.map(async ({ ePlus, eMinus }) => {
        while (true) {
          const pIdx = nextPair++;
          if (pIdx >= PAIRS_PER_ITER) break;
          const op = OPENINGS[(baseOp + pIdx) % OPENINGS.length];
          const rA = await playGame(ePlus, eMinus, op);
          if (rA === 1) wPlus++;
          else if (rA === -1) wMinus++;
          else draws++;

          const rB = await playGame(eMinus, ePlus, op);
          if (rB === -1) wPlus++;
          else if (rB === 1) wMinus++;
          else draws++;
        }
      })
    );

    const nGames = wPlus + wMinus + draws;
    totalGames += nGames;
    const scoreDiff = (wPlus - wMinus) / Math.max(1, nGames); // in [-1, +1]

    // SPSA update: step proportional to r * c * aScale * scoreDiff * delta
    for (let i = 0; i < PARAMS.length; i++) {
      const p = PARAMS[i];
      const step = p.r * p.c * aScale * scoreDiff * delta[i] * 3.0;
      theta[i] = Math.min(p.max, Math.max(p.min, theta[i] + step));
    }

    if ((k + 1) % 5 === 0 || k === 0 || k + 1 === ITERS) {
      const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
      const gpm = ((totalGames * 60) / Math.max(1, (Date.now() - t0) / 1000)).toFixed(0);
      const summary = PARAMS.map((p, i) => `${p.name}=${Math.round(theta[i])}`).join(' ');
      console.log(
        `Iter ${String(k + 1).padStart(3)}/${ITERS} | +${wPlus} -${wMinus} =${draws} (diff=${scoreDiff >= 0 ? '+' : ''}${scoreDiff.toFixed(2)}) | ${totalGames}g (${gpm} g/m, ${elapsed}s)\n  ${summary}`
      );
      const outObj = {};
      PARAMS.forEach((p, i) => {
        outObj[p.name] = Math.round(theta[i]);
      });
      fs.writeFileSync(OUT_JSON, JSON.stringify({ iter: k + 1, totalGames, params: outObj }, null, 2) + '\n', 'utf8');
    }
  }

  for (const { ePlus, eMinus } of pool) {
    ePlus.quit();
    eMinus.quit();
  }

  console.log(`\n=== SPSA TUNING COMPLETE (${totalGames} games) ===`);
  console.log('Parameter Comparison (Old -> Tuned):');
  for (let i = 0; i < PARAMS.length; i++) {
    const p = PARAMS[i];
    console.log(`  ${p.name.padEnd(16)}: ${String(p.val).padStart(5)} -> ${String(Math.round(theta[i])).padStart(5)}`);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
