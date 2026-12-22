// Ketmon 4.0 Self-Built Engine Opening Book Generator
// Uses Ketmon's own deep MultiPV/single-PV search across parallel workers to compute
// a 100%-original, transposition-aware, engine-verified opening book embedded in Rust.
//
// Usage: node scripts/build-book.mjs [workers=8] [max_positions=1800]
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { Board } from '../src/board.js';

try {
  os.setPriority(os.constants.priority.PRIORITY_BELOW_NORMAL);
} catch {}

const WORKERS = Math.max(1, parseInt(process.argv[2] || '8', 10));
const MAX_POSITIONS = Math.max(100, parseInt(process.argv[3] || '1800', 10));
const ENGINE_BIN = path.resolve('engine-rs/target/release/ketmon.exe');
const OUT_FILE = path.resolve('engine-rs/book/ketmon_book.tsv');

// Broad opening tree of reachable positions (mainlines + blitz sidelines + gambits).
// NOTE: Seed moves are ONLY used to discover positions an opponent may play into;
// every actual book recommendation is computed from scratch by Ketmon 4.0's own deep search!
const SEED_LINES = [
  // First-move breadth (so Black has instant deep replies to every legal/common White 1st move)
  'e2e4', 'd2d4', 'c2c4', 'g1f3', 'g2g3', 'b2b3', 'f2f4', 'b1c3', 'e2e3', 'd2d3', 'b2b4', 'c2c3', 'a2a3', 'h2h3',
  // 1. e4 e5 — Ruy Lopez, Italian, Scotch, Petrov, Four Knights, Vienna, King's Gambit, Philidor, Bishop's, Center, Ponziani
  'e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6 c2c3 e8g8',
  'e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f6e4 d2d4 b7b5 a4b3 d7d5',
  'e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5c6 d7c6 e1g1 f7f6',
  'e2e4 e7e5 g1f3 b8c6 f1b5 g8f6 e1g1 f6e4 d2d4 f8e7',
  'e2e4 e7e5 g1f3 b8c6 f1b5 g8f6 d2d3 f8c5 c2c3 e8g8',
  'e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6 d2d3 d7d6 e1g1 a7a6',
  'e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 b2b4 c5b4 c2c3 b4a5', // Evans Gambit
  'e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d3 f8c5 c2c3 d7d6',
  'e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 f3g5 d7d5 e4d5 c6a5', // Fried Liver / Two Knights
  'e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d4 e5d4 e1g1 f6e4',
  'e2e4 e7e5 g1f3 b8c6 d2d4 e5d4 f3d4 g8f6 d4c6 b7c6',
  'e2e4 e7e5 g1f3 b8c6 d2d4 e5d4 f3d4 f8c5 c1e3 d8f6',
  'e2e4 e7e5 g1f3 b8c6 b1c3 g8f6 f1b5 f8b4 e1g1 e8g8',
  'e2e4 e7e5 g1f3 b8c6 c2c3 g8f6 d2d4 f6e4', // Ponziani
  'e2e4 e7e5 g1f3 g8f6 f3e5 d7d6 e5f3 f6e4 d2d4 d6d5', // Petrov
  'e2e4 e7e5 g1f3 g8f6 b1c3 b8c6 f1b5 f8b4',
  'e2e4 e7e5 g1f3 g8f6 f3e5 b8c6', // Stafford
  'e2e4 e7e5 g1f3 d7d6 d2d4 e5d4 f3d4 g8f6 b1c3', // Philidor
  'e2e4 e7e5 b1c3 g8f6 f2f4 d7d5 f4e5 f6e4', // Vienna Gambit
  'e2e4 e7e5 b1c3 g8f6 f1c4 f6e4',
  'e2e4 e7e5 f2f4 e5f4 g1f3 g7g5', // King's Gambit
  'e2e4 e7e5 f2f4 d7d5 e4d5 e5f4',
  'e2e4 e7e5 f1c4 g8f6 d2d3 c7c6', // Bishop's Opening
  'e2e4 e7e5 d2d4 e5d4 d1d4 b8c6', // Center Game
  'e2e4 e7e5 d1h5 b8c6 f1c4 g7g6', // Wayward Queen
  // 1. e4 c5 — Open Sicilian, Najdorf, Sveshnikov, Classical, Dragon, Kan, Taimanov, Rossolimo, Moscow, Alapin, Closed, Grand Prix, Smith-Morra
  'e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 f1e2 e7e5 d4b3 f8e7',
  'e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 c1e3 e7e5 d4b3 c8e6',
  'e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 c1g5 e7e6 f2f4',
  'e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 f2f3 e7e5',
  'e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 g7g6 c1e3 f8g7 f2f3',
  'e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 b8c6 c1g5 e7e6',
  'e2e4 c7c5 g1f3 d7d6 f1b5 c8d7 b5d7 d8d7 e1g1 b8c6',
  'e2e4 c7c5 g1f3 d7d6 f1b5 b8d7 e1g1 g8f6 f1e1 a7a6',
  'e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6 b1c3 e7e5 d4b5 d7d6',
  'e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g7g6 c2c4 f8g7',
  'e2e4 c7c5 g1f3 b8c6 f1b5 g7g6 e1g1 f8g7 f1e1 g8f6',
  'e2e4 c7c5 g1f3 b8c6 f1b5 e7e6 e1g1 g8e7',
  'e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 a7a6 f1d3 g8f6',
  'e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 b8c6 b1c3 d8c7',
  'e2e4 c7c5 c2c3 g8f6 e4e5 f6d5 d2d4 c5d4', // Alapin
  'e2e4 c7c5 c2c3 d7d5 e4d5 d8d5 d2d4 g8f6',
  'e2e4 c7c5 b1c3 b8c6 g2g3 g7g6 f1g2 f8g7 d2d3 d7d6', // Closed Sicilian
  'e2e4 c7c5 b1c3 b8c6 f2f4 g7g6 g1f3 f8g7', // Grand Prix
  'e2e4 c7c5 d2d4 c5d4 c2c3 d4c3 b1c3 b8c6', // Smith-Morra
  'e2e4 c7c5 b1c3 d7d6 g2g3 g7g6 f1g2 f8g7',
  // 1. e4 e6 (French)
  'e2e4 e7e6 d2d4 d7d5 b1c3 g8f6 c1g5 f8e7 e4e5 f6d7',
  'e2e4 e7e6 d2d4 d7d5 b1c3 f8b4 e4e5 c7c5 a2a3 b4c3',
  'e2e4 e7e6 d2d4 d7d5 b1d2 g8f6 e4e5 f6d7 f1d3 c7c5',
  'e2e4 e7e6 d2d4 d7d5 b1d2 c7c5 e4d5 d8d5 g1f3',
  'e2e4 e7e6 d2d4 d7d5 e4e5 c7c5 c2c3 b8c6 g1f3',
  'e2e4 e7e6 d2d4 d7d5 e4d5 e6d5 g1f3 g8f6 f1d3',
  'e2e4 e7e6 g1f3 d7d5 b1c3 g8f6',
  // 1. e4 c6 (Caro-Kann)
  'e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 c8f5 e4g3 f5g6',
  'e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 g8f6 e4f6 e7f6',
  'e2e4 c7c6 d2d4 d7d5 e4e5 c8f5 g1f3 e7e6 f1e2 c6c5',
  'e2e4 c7c6 d2d4 d7d5 e4e5 c6c5 d4c5 e7e6',
  'e2e4 c7c6 d2d4 d7d5 e4d5 c6d5 f1d3 b8c6 c2c3 g8f6',
  'e2e4 c7c6 d2d4 d7d5 e4d5 c6d5 c2c4 g8f6 b1c3', // Panov
  'e2e4 c7c6 b1c3 d7d5 g1f3 c8g4 h2h3 g4f3', // Two Knights Caro
  // 1. e4 other: Scandinavian, Pirc, Modern, Alekhine, Owen
  'e2e4 d7d5 e4d5 d8d5 b1c3 d5a5 d2d4 g8f6 g1f3',
  'e2e4 d7d5 e4d5 g8f6 d2d4 f6d5 g1f3',
  'e2e4 d7d6 d2d4 g8f6 b1c3 g7g6 g1f3 f8g7',
  'e2e4 g7g6 d2d4 f8g7 b1c3 d7d6 g1f3',
  'e2e4 g8f6 e4e5 f6d5 d2d4 d7d6 g1f3',
  'e2e4 b7b6 d2d4 c8b7 f1d3 e7e6',
  'e2e4 b8c6 d2d4 d7d5',
  // 1. d4 d5 — QGD, Slav, Semi-Slav, QGA, London, Jobava, Colle, Exchange, Ragozin, Catalan
  'd2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c4d5 e6d5 c1g5 f8e7 e2e3 e8g8',
  'd2d4 d7d5 c2c4 e7e6 b1c3 g8f6 g1f3 f8e7 c1f4 e8g8',
  'd2d4 d7d5 c2c4 e7e6 g1f3 g8f6 b1c3 f8b4 c4d5 e6d5', // Ragozin
  'd2d4 d7d5 c2c4 e7e6 g1f3 g8f6 g2g3 f8e7 f1g2 e8g8', // Catalan
  'd2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 d5c4 a2a4 c8f5', // Slav
  'd2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 e7e6 e2e3 b8d7', // Semi-Slav
  'd2d4 d7d5 c2c4 c7c6 c4d5 c6d5 b1c3 g8f6 c1f4', // Exchange Slav
  'd2d4 d7d5 c2c4 d5c4 g1f3 g8f6 e2e3 e7e6 f1c4 c7c5', // QGA
  'd2d4 d7d5 c1f4 g8f6 e2e3 c7c5 c2c3 b8c6 b1d2 e7e6', // London
  'd2d4 d7d5 c1f4 c7c5 e2e3 b8c6 c2c3 g8f6',
  'd2d4 d7d5 b1c3 g8f6 c1f4 c7c5 e2e3', // Jobava London
  'd2d4 d7d5 g1f3 g8f6 c1f4 c7c5 e2e3 b8c6',
  'd2d4 d7d5 g1f3 g8f6 e2e3 c7c5 c2c3 b8c6', // Colle
  // 1. d4 Nf6 — Nimzo, QID, Bogo, Catalan, KID, Grunfeld, Benoni, Benko, Trompowsky, London
  'd2d4 g8f6 c2c4 e7e6 b1c3 f8b4 e2e3 e8g8 f1d3 d7d5',
  'd2d4 g8f6 c2c4 e7e6 b1c3 f8b4 d1c2 e8g8 a2a3 b4c3',
  'd2d4 g8f6 c2c4 e7e6 b1c3 f8b4 f2f3 d7d5 a2a3 b4c3',
  'd2d4 g8f6 c2c4 e7e6 g1f3 d7d5 b1c3 f8e7 c1f4',
  'd2d4 g8f6 c2c4 e7e6 g1f3 d7d5 g2g3 f8e7 f1g2 e8g8',
  'd2d4 g8f6 c2c4 e7e6 g1f3 b7b6 g2g3 c8b7 f1g2',
  'd2d4 g8f6 c2c4 e7e6 g1f3 f8b4 c1d2 d8e7',
  'd2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6 g1f3 e8g8', // KID
  'd2d4 g8f6 c2c4 g7g6 b1c3 d7d5 c4d5 f6d5 e2e4 d5c3', // Grunfeld
  'd2d4 g8f6 c2c4 g7g6 g1f3 f8g7 g2g3 e8g8 f1g2 d7d6',
  'd2d4 g8f6 c2c4 c7c5 d4d5 e7e6 b1c3 e6d5 c4d5 d7d6', // Benoni
  'd2d4 g8f6 c2c4 c7c5 d4d5 b7b5 c4b5 a7a6', // Benko
  'd2d4 g8f6 c1g5 e7e6 e2e4 h7h6 g5f6 d8f6', // Trompowsky
  'd2d4 g8f6 c1g5 f6e4 g5f4 d7d5',
  'd2d4 g8f6 c1f4 d7d5 e2e3 c7c5 c2c3 b8c6',
  'd2d4 g8f6 c1f4 g7g6 e2e3 f8g7 g1f3 e8g8',
  'd2d4 g8f6 c2c4 e7e5 d4e5 f6g4', // Budapest Gambit
  // 1. d4 other: Dutch, Englund, Modern
  'd2d4 f7f5 g2g3 g8f6 f1g2 e7e6 g1f3 f8e7',
  'd2d4 f7f5 c2c4 g8f6 g1f3 e7e6',
  'd2d4 e7e5 d4e5 b8c6 g1f3 d8e7', // Englund Gambit
  'd2d4 g7g6 c2c4 f8g7 b1c3 d7d6',
  'd2d4 e7e6 c2c4 g8f6 g1f3 d7d5',
  // 1. c4 (English) & 1. Nf3 (Reti) & Flank openings
  'c2c4 e7e5 b1c3 g8f6 g1f3 b8c6 g2g3 d7d5 c4d5 f6d5',
  'c2c4 e7e5 b1c3 g8f6 g2g3 d7d5 c4d5 f6d5 f1g2',
  'c2c4 e7e5 g2g3 g8f6 f1g2 d7d5 c4d5 f6d5',
  'c2c4 g8f6 b1c3 e7e6 g1f3 d7d5 d2d4 f8e7',
  'c2c4 c7c5 b1c3 b8c6 g2g3 g7g6 f1g2 f8g7',
  'c2c4 e7e6 g1f3 d7d5 d2d4 g8f6',
  'g1f3 d7d5 d2d4 g8f6 c2c4 e7e6',
  'g1f3 d7d5 g2g3 g8f6 f1g2 c7c6 e1g1 c8f5',
  'g1f3 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6',
  'g1f3 g8f6 g2g3 d7d5 f1g2 e7e6 e1g1',
  'g1f3 c7c5 c2c4 b8c6 b1c3 g7g6',
  'g2g3 d7d5 f1g2 g8f6 g1f3 c7c6',
  'b2b3 e7e5 c1b2 b8c6 e2e3 g8f6',
  'f2f4 d7d5 g1f3 g8f6 e2e3 g7g6',
  'b1c3 d7d5 d2d4 g8f6 c1f4 c7c5',
];

function normFen(board) {
  return board.toFen().split(' ').slice(0, 4).join(' ');
}

function replayMoves(moves) {
  const b = new Board();
  for (const uci of moves) {
    const m = b.parseUciMove(uci);
    if (!m) throw new Error(`Illegal move ${uci} in [${moves.join(' ')}]`);
    b.makeMove(m);
  }
  return b;
}

class UciWorker {
  constructor(binPath) {
    this.child = spawn(binPath, [], { stdio: ['pipe', 'pipe', 'ignore'] });
    try {
      if (this.child.pid) os.setPriority(this.child.pid, os.constants.priority.PRIORITY_BELOW_NORMAL);
    } catch {}
    this.buf = '';
    this.waiter = null;
    this.lines = [];
    this.child.stdout.on('data', (chunk) => {
      this.buf += chunk.toString('utf8');
      let nl;
      while ((nl = this.buf.indexOf('\n')) !== -1) {
        const line = this.buf.slice(0, nl).trim();
        this.buf = this.buf.slice(nl + 1);
        if (this.waiter) {
          this.lines.push(line);
          if (this.waiter.match(line)) {
            const w = this.waiter;
            const out = this.lines;
            this.waiter = null;
            this.lines = [];
            w.resolve(out);
          }
        }
      }
    });
  }

  send(cmd) {
    this.child.stdin.write(cmd + '\n');
  }

  waitFor(match) {
    this.lines = [];
    return new Promise((resolve) => {
      this.waiter = { match, resolve };
    });
  }

  async init() {
    this.send('uci');
    await this.waitFor((l) => l === 'uciok');
    this.send('setoption name OwnBook value false');
    this.send('setoption name Hash value 64');
    this.send('isready');
    await this.waitFor((l) => l === 'readyok');
    this.currentMultiPv = 1;
  }

  async analyze(moves, nodes, multiPv) {
    if (this.currentMultiPv !== multiPv) {
      this.send(`setoption name MultiPV value ${multiPv}`);
      this.send('isready');
      await this.waitFor((l) => l === 'readyok');
      this.currentMultiPv = multiPv;
    }
    this.send(moves.length ? `position startpos moves ${moves.join(' ')}` : 'position startpos');
    this.send(`go nodes ${nodes}`);
    const out = await this.waitFor((l) => l.startsWith('bestmove '));

    // Parse highest completed depth for each multipv slot
    const byPv = new Map();
    let bestMove = null;
    for (const line of out) {
      if (line.startsWith('bestmove ')) {
        bestMove = line.split(/\s+/)[1];
        continue;
      }
      if (!line.startsWith('info depth ')) continue;
      const dm = line.match(/depth (\d+)/);
      const pm = line.match(/multipv (\d+)/);
      const sm = line.match(/score (cp|mate) (-?\d+)/);
      const pvm = line.match(/ pv (.+)$/);
      if (!dm || !sm || !pvm) continue;
      const depth = parseInt(dm[1], 10);
      const pvIdx = pm ? parseInt(pm[1], 10) : 1;
      const score = sm[1] === 'mate' ? (parseInt(sm[2], 10) > 0 ? 30000 : -30000) : parseInt(sm[2], 10);
      const pvMoves = pvm[1].trim().split(/\s+/);
      const prev = byPv.get(pvIdx);
      if (!prev || depth >= prev.depth) {
        byPv.set(pvIdx, { pvIdx, depth, score, move: pvMoves[0], pv: pvMoves });
      }
    }

    const results = [...byPv.values()].sort((a, b) => a.pvIdx - b.pvIdx);
    if (results.length === 0 && bestMove && bestMove !== '0000') {
      results.push({ pvIdx: 1, depth: 1, score: 0, move: bestMove, pv: [bestMove] });
    }
    return results;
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

function chooseBookEntries(ply, pvs) {
  if (!pvs || pvs.length === 0) return [];
  const best = pvs[0];
  if (ply === 0) {
    // Move 1 as White: top classical moves within 25cp of #1 for healthy repertoire variety
    const kept = pvs.filter((p) => best.score - p.score <= 25).slice(0, 4);
    const totalW = kept.reduce((acc, p) => acc + Math.max(10, 45 - (best.score - p.score)), 0);
    return kept.map((p) => ({
      move: p.move,
      weight: Math.max(10, Math.round((100 * Math.max(10, 45 - (best.score - p.score))) / totalW)),
      score: p.score,
      depth: p.depth,
    }));
  }
  if (ply <= 6 && pvs.length >= 2) {
    const second = pvs[1];
    const gap = best.score - second.score;
    if (gap <= 6) {
      return [
        { move: best.move, weight: 60, score: best.score, depth: best.depth },
        { move: second.move, weight: 40, score: second.score, depth: second.depth },
      ];
    }
    if (gap <= 14) {
      return [
        { move: best.move, weight: 75, score: best.score, depth: best.depth },
        { move: second.move, weight: 25, score: second.score, depth: second.depth },
      ];
    }
  }
  return [{ move: best.move, weight: 100, score: best.score, depth: best.depth }];
}

async function main() {
  if (!fs.existsSync(ENGINE_BIN)) {
    throw new Error(`Engine binary not found: ${ENGINE_BIN}`);
  }

  // Phase 1: Collect unique seeded positions (transposition-deduplicated)
  const queue = [];
  const seen = new Set();
  const enqueue = (moves, priority = 0) => {
    if (moves.length > 16) return false;
    const b = replayMoves(moves);
    const key = normFen(b);
    if (seen.has(key)) return false;
    seen.add(key);
    queue.push({ key, moves: [...moves], ply: moves.length, priority });
    return true;
  };

  enqueue([], 100);
  for (const line of SEED_LINES) {
    const seq = line.trim().split(/\s+/);
    for (let len = 1; len <= seq.length; len++) {
      enqueue(seq.slice(0, len), Math.max(1, 30 - len));
    }
  }

  // Sort by shallowest ply first so early opening positions are always covered first
  queue.sort((a, b) => a.ply - b.ply || b.priority - a.priority);
  console.log(
    `[BookGen] Seeded ${queue.length} unique positions | Target max: ${MAX_POSITIONS} | Workers: ${WORKERS}`
  );

  const workers = [];
  for (let i = 0; i < WORKERS; i++) {
    const w = new UciWorker(ENGINE_BIN);
    await w.init();
    workers.push(w);
  }

  const bookRows = []; // { moves, entries, ply }
  let processed = 0;
  let cursor = 0;
  const t0 = Date.now();

  const nextJob = () => {
    if (processed >= MAX_POSITIONS) return null;
    if (cursor >= queue.length) return null;
    const item = queue[cursor++];
    processed++;
    return item;
  };

  const runWorker = async (worker) => {
    while (true) {
      const job = nextJob();
      if (!job) break;

      const { moves, ply } = job;
      let multiPv = 1;
      let nodes = 1_100_000;
      if (ply === 0) {
        multiPv = 4;
        nodes = 3_000_000;
      } else if (ply <= 4) {
        multiPv = 3;
        nodes = 1_800_000;
      } else if (ply <= 7) {
        multiPv = 2;
        nodes = 1_400_000;
      } else {
        multiPv = 1;
        nodes = 1_100_000;
      }

      const pvs = await worker.analyze(moves, nodes, multiPv);
      if (!pvs.length) continue;

      const entries = chooseBookEntries(ply, pvs);
      if (!entries.length) continue;

      // Keep every position unless completely lost for the side to move (< -350cp)
      if (entries[0].score >= -350) {
        bookRows.push({ moves, entries, ply });
      }

      // Self-guided expansion: follow Ketmon 4.0's own deep PVs so Ketmon knows its own
      // preferred sidelines deeply (up to ply 14 for mainlines, ply 10 for branches)!
      if (ply <= 12 && entries[0].score >= -180 && entries[0].score <= 220 && queue.length < MAX_POSITIONS * 2) {
        // Expand after Ketmon's own chosen book moves + expected opponent PV reply
        for (const e of entries) {
          const afterOurMove = [...moves, e.move];
          enqueue(afterOurMove, 10 - Math.floor(ply / 2));
        }
        // Also follow top opponent replies from MultiPV on early plies (0..4)
        if (ply <= 4) {
          for (const p of pvs) {
            if (p.pv.length >= 2) {
              enqueue([...moves, p.pv[0], p.pv[1]], 12 - ply);
            }
          }
        }
        // Follow Ketmon's own main PV 2 plies deeper so mainlines reach 8 full moves smoothly
        const mainPv = pvs[0].pv;
        if (mainPv.length >= 2 && ply <= 10) {
          enqueue([...moves, mainPv[0], mainPv[1]], 8);
        }
      }

      if (bookRows.length % 100 === 0) {
        const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
        const rate = (bookRows.length / Math.max(0.1, (Date.now() - t0) / 1000)).toFixed(1);
        console.log(
          `[BookGen] ${bookRows.length}/${MAX_POSITIONS} positions | queue=${queue.length} | ${elapsed}s (${rate} pos/s) | last d${entries[0].depth} (${entries[0].score}cp)`
        );
      }
    }
  };

  await Promise.all(workers.map((w) => runWorker(w)));
  for (const w of workers) w.quit();

  // Sort deterministically by ply then move sequence
  bookRows.sort((a, b) => a.ply - b.ply || a.moves.join(' ').localeCompare(b.moves.join(' ')));

  fs.mkdirSync(path.dirname(OUT_FILE), { recursive: true });
  const header = [
    `# Ketmon 4.0 Self-Built Engine Opening Book`,
    `# Generated by Ketmon 4.0 NNUE Gen3 (${bookRows.length} unique positions, 1.1M-3.0M nodes/pos)`,
    `# Format: <uci_moves_from_startpos>\\t<uci:weight[,uci:weight]>`,
  ];
  const lines = bookRows.map(
    (r) => `${r.moves.join(' ')}\t${r.entries.map((e) => `${e.move}:${e.weight}`).join(',')}`
  );
  fs.writeFileSync(OUT_FILE, [...header, ...lines].join('\n') + '\n', 'utf8');

  const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
  console.log(`\n[BookGen] DONE! Wrote ${bookRows.length} Ketmon-verified positions to ${OUT_FILE} in ${elapsed}s.`);
  const startRow = bookRows.find((r) => r.ply === 0);
  if (startRow) {
    console.log(
      `[BookGen] Startpos choices: ${startRow.entries.map((e) => `${e.move}(w=${e.weight}, ${e.score}cp, d${e.depth})`).join(', ')}`
    );
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
