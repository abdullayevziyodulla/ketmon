// Portable UCI Head-to-Head Match Runner for Ketmon Elo testing.
// Usage: node scripts/match.mjs <old_bin> <new_bin> [games=20] [base_ms=2000] [inc_ms=50] [concurrency=1]
import os from 'node:os';
import { spawn } from 'node:child_process';
import { Board } from '../src/board.js';

try {
  os.setPriority(os.constants.priority.PRIORITY_BELOW_NORMAL);
} catch {
  // ignore if OS disallows changing priority
}

const [
  oldBin,
  newBin,
  gamesArg = '20',
  baseMsArg = '2000',
  incMsArg = '50',
  concArg = '1',
  oldEloArg = '0',
  oldThreadsArg = '1',
  newThreadsArg = '1',
] = process.argv.slice(2);
if (!oldBin || !newBin) {
  console.error(
    'Usage: node scripts/match.mjs <old_bin> <new_bin> [games=20] [base_ms=2000] [inc_ms=50] [concurrency=1] [old_uci_elo=0] [old_threads=1] [new_threads=1]'
  );
  process.exit(1);
}

const BASE_MS = parseInt(baseMsArg, 10);
const INC_MS = parseInt(incMsArg, 10);
const CONCURRENCY = Math.max(1, parseInt(concArg, 10) || 1);
const OLD_UCI_ELO = parseInt(oldEloArg, 10) || 0;
const OLD_THREADS = Math.max(1, parseInt(oldThreadsArg, 10) || 1);
const NEW_THREADS = Math.max(1, parseInt(newThreadsArg, 10) || 1);

// Diverse balanced opening book lines (played from both colors per pair)
const OPENINGS = [
  ['e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1b5', 'a7a6'], // Ruy Lopez
  ['e2e4', 'c7c5', 'g1f3', 'd7d6', 'd2d4', 'c5d4', 'f3d4', 'g8f6', 'b1c3'], // Open Sicilian
  ['d2d4', 'd7d5', 'c2c4', 'e7e6', 'b1c3', 'g8f6'], // QGD
  ['d2d4', 'g8f6', 'c2c4', 'g7g6', 'b1c3', 'f8g7', 'e2e4', 'd7d6'], // King's Indian
  ['e2e4', 'e7e6', 'd2d4', 'd7d5', 'b1c3', 'g8f6'], // French
  ['e2e4', 'c7c6', 'd2d4', 'd7d5', 'b1c3', 'd5e4', 'c3e4'], // Caro-Kann
  ['c2c4', 'e7e5', 'b1c3', 'g8f6', 'g1f3', 'b8c6'], // English Four Knights
  ['d2d4', 'g8f6', 'c2c4', 'e7e6', 'g1f3', 'd7d5'], // Neo-QGD
  ['e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1c4', 'f8c5', 'c2c3'], // Italian
  ['g1f3', 'd7d5', 'd2d4', 'g8f6', 'c2c4', 'c7c6'], // Slav
  ['e2e4', 'c7c5', 'g1f3', 'e7e6', 'd2d4', 'c5d4', 'f3d4', 'a7a6'], // Kan Sicilian
  ['d2d4', 'f7f5', 'g2g3', 'g8f6', 'f1g2', 'e7e6'], // Dutch
  ['e2e4', 'd7d6', 'd2d4', 'g8f6', 'b1c3', 'g7g6'], // Pirc
  ['d2d4', 'g8f6', 'c2c4', 'e7e6', 'b1c3', 'f8b4'], // Nimzo-Indian
  ['e2e4', 'e7e5', 'b1c3', 'g8f6', 'f2f4', 'd7d5'], // Vienna
  ['d2d4', 'd7d5', 'c1f4', 'g8f6', 'e2e3', 'c7c5'], // London
  ['e2e4', 'e7e5', 'g1f3', 'g8f6', 'f3e5', 'd7d6', 'e5f3', 'f6e4'], // Petrov
  ['d2d4', 'g8f6', 'c2c4', 'c7c5', 'd4d5', 'e7e6', 'b1c3'], // Benoni
  ['e2e4', 'c7c5', 'b1c3', 'b8c6', 'g2g3', 'g7g6', 'f1g2'], // Closed Sicilian
  ['g1f3', 'g8f6', 'g2g3', 'd7d5', 'f1g2', 'c7c6'], // Reti
];

function startEngine(binPath, uciElo = 0, threads = 1) {
  const child = spawn(binPath, [], { stdio: ['pipe', 'pipe', 'ignore'] });
  try {
    if (child.pid) os.setPriority(child.pid, os.constants.priority.PRIORITY_BELOW_NORMAL);
  } catch {
    // ignore
  }
  let buf = '';
  let waiter = null;

  child.stdout.on('data', (chunk) => {
    buf += chunk.toString('utf8');
    let nl;
    while ((nl = buf.indexOf('\n')) !== -1) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (waiter && waiter.match(line)) {
        const w = waiter;
        waiter = null;
        w.resolve(line);
      }
    }
  });

  const send = (cmd) => child.stdin.write(cmd + '\n');
  const waitFor = (match) => new Promise((resolve) => { waiter = { match, resolve }; });

  return {
    async init() {
      send('uci');
      await waitFor((l) => l === 'uciok');
      send(`setoption name Threads value ${threads}`);
      send(`setoption name Hash value ${threads > 1 ? 64 : 32}`);
      send('setoption name OwnBook value false');
      if (uciElo > 0) {
        send('setoption name UCI_LimitStrength value true');
        send(`setoption name UCI_Elo value ${uciElo}`);
      }
      send('isready');
      await waitFor((l) => l === 'readyok');
    },
    async newGame() {
      send('ucinewgame');
      send('isready');
      await waitFor((l) => l === 'readyok');
    },
    async go(moves, wtime, btime) {
      send(moves.length ? `position startpos moves ${moves.join(' ')}` : 'position startpos');
      send(`go wtime ${Math.max(10, Math.floor(wtime))} btime ${Math.max(10, Math.floor(btime))} winc ${INC_MS} binc ${INC_MS}`);
      const line = await waitFor((l) => l.startsWith('bestmove '));
      return line.split(/\s+/)[1];
    },
    quit() {
      try { send('quit'); } catch {}
      setTimeout(() => { try { child.kill(); } catch {} }, 150);
    },
  };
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

  for (let ply = 0; ply < 260; ply++) {
    const legal = board.generateLegalMoves();
    if (legal.length === 0) {
      if (board.inCheck(board.side)) {
        return { result: board.side === 0 ? -1 : 1, reason: 'mate', plies: moves.length };
      }
      return { result: 0, reason: 'stalemate', plies: moves.length };
    }
    if (board.isDraw()) {
      return { result: 0, reason: 'draw', plies: moves.length };
    }

    const isWhite = board.side === 0;
    const eng = isWhite ? whiteEng : blackEng;
    const t0 = performance.now();
    const uci = await eng.go(moves, wtime, btime);
    const dt = performance.now() - t0;

    if (isWhite) {
      wtime = wtime - dt + INC_MS;
      if (wtime <= -150) return { result: -1, reason: 'flag', plies: moves.length };
    } else {
      btime = btime - dt + INC_MS;
      if (btime <= -150) return { result: 1, reason: 'flag', plies: moves.length };
    }

    const mv = board.parseUciMove(uci);
    if (!mv) return { result: isWhite ? -1 : 1, reason: `illegal(${uci})`, plies: moves.length };
    board.makeMove(mv);
    moves.push(uci);
  }
  return { result: 0, reason: 'adjudicated-len', plies: moves.length };
}

const totalGames = parseInt(gamesArg, 10);
const pairs = Math.floor(totalGames / 2);
const workers = Math.min(CONCURRENCY, Math.max(1, pairs));

let newW = 0, newL = 0, newD = 0;
let nextPair = 0;
let completedPairs = 0;
console.log(
  `Match: NEW(${NEW_THREADS}T) vs OLD(${OLD_THREADS}T)${OLD_UCI_ELO > 0 ? ` (UCI_Elo=${OLD_UCI_ELO})` : ''} | ${pairs * 2} games | TC: ${BASE_MS}ms + ${INC_MS}ms | Workers: ${workers}`
);

async function runWorker() {
  const eOld = startEngine(oldBin, OLD_UCI_ELO, OLD_THREADS);
  const eNew = startEngine(newBin, 0, NEW_THREADS);
  await eOld.init();
  await eNew.init();

  while (true) {
    const p = nextPair++;
    if (p >= pairs) break;
    const op = OPENINGS[p % OPENINGS.length];
    const gA = await playGame(eNew, eOld, op);
    if (gA.result === 1) newW++;
    else if (gA.result === -1) newL++;
    else newD++;

    const gB = await playGame(eOld, eNew, op);
    if (gB.result === -1) newW++;
    else if (gB.result === 1) newL++;
    else newD++;

    completedPairs++;
    const score = newW + 0.5 * newD;
    const n = newW + newL + newD;
    const pct = ((score / n) * 100).toFixed(1);
    console.log(
      `Pair ${completedPairs}/${pairs}: [${gA.result === 1 ? 'W' : gA.result === -1 ? 'L' : 'D'}(${gA.reason}), ${gB.result === -1 ? 'W' : gB.result === 1 ? 'L' : 'D'}(${gB.reason})]  Total NEW: +${newW} -${newL} =${newD} (${pct}%)`
    );
  }

  eOld.quit();
  eNew.quit();
}

await Promise.all(Array.from({ length: workers }, () => runWorker()));

const n = newW + newL + newD;
const s = (newW + 0.5 * newD) / n;
const elo = s <= 0 ? -999 : s >= 1 ? 999 : Math.round(-400 * Math.log10(1 / s - 1));
console.log(`\nFINAL: NEW +${newW} -${newL} =${newD} (${(s * 100).toFixed(1)}%) | Est. Elo diff: ${elo >= 0 ? '+' : ''}${elo}`);
