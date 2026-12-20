import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Board } from '../src/board.js';
import { ChessEngine } from '../src/engine.js';
import { getBookStats } from '../src/book.js';
import { see } from '../src/see.js';
import { START_FEN } from '../src/constants.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
let passed = 0;

function test(name, fn) {
  fn();
  passed++;
  console.log(`[PASS] ${name}`);
}

async function testAsync(name, fn) {
  await fn();
  passed++;
  console.log(`[PASS] ${name}`);
}

console.log('=== Ketmon Engine Test Suite ===\n');

// 1. FEN Round-Trip
test('FEN parsing and serialization round-trip', () => {
  const fens = [
    START_FEN,
    'r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1',
    '8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1',
    'rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2',
  ];
  for (const fen of fens) {
    const b = new Board(fen);
    assert.equal(b.toFen(), fen);
  }
});

// 2. SAN formatting (castling, disambiguation, captures, check, checkmate, promotion)
test('SAN formatting for castling, check, mate, promotion, disambiguation', () => {
  const b = new Board('r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4');
  const mateMove = b.parseUciMove('h5f7');
  assert.equal(b.moveToSan(mateMove), 'Qxf7#');

  const b2 = new Board('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1');
  assert.equal(b2.moveToSan(b2.parseUciMove('e1g1')), 'O-O');
  assert.equal(b2.moveToSan(b2.parseUciMove('e1c1')), 'O-O-O');

  const b3 = new Board('4k3/P7/8/8/8/8/8/4K3 w - - 0 1');
  assert.equal(b3.moveToSan(b3.parseUciMove('a7a8q')), 'a8=Q+');

  // Rook disambiguation on same rank (Rad1 vs Rfd1)
  const b4 = new Board('4k3/8/8/8/8/8/8/R4RK1 w - - 0 1');
  assert.equal(b4.moveToSan(b4.parseUciMove('a1d1')), 'Rad1');
  assert.equal(b4.moveToSan(b4.parseUciMove('f1d1')), 'Rfd1');
});

// 3. Draw detection (Stalemate, Insufficient Material, 50-move, Threefold repetition)
test('Game status: checkmate, stalemate, insufficient material, 50-move & repetition', () => {
  const mate = new Board('r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4');
  assert.equal(mate.getGameStatus().reason, 'checkmate');
  assert.equal(mate.getGameStatus().winner, 'white');

  const stale = new Board('7k/5Q2/6K1/8/8/8/8/8 b - - 0 1');
  assert.equal(stale.getGameStatus().reason, 'stalemate');

  const insuff = new Board('8/8/4k3/8/8/4K3/4N3/8 w - - 0 1');
  assert.equal(insuff.getGameStatus().reason, 'insufficient material');

  const fifty = new Board('4k3/8/8/8/8/8/4R3/4K3 w - - 100 60');
  assert.equal(fifty.getGameStatus().reason, '50-move rule');

  // Threefold repetition
  const rep = new Board(START_FEN);
  const seq = ['g1f3', 'g8f6', 'f3g1', 'f6g8', 'g1f3', 'g8f6', 'f3g1', 'f6g8'];
  for (const uci of seq) {
    assert.ok(rep.makeMove(rep.parseUciMove(uci)));
  }
  assert.equal(rep.getGameStatus().reason, 'threefold repetition');
});

// 4. Tactical Puzzle: Mate in 1 (Scholar's Mate)
test('Tactics: Finds Mate in 1 (Qxf7#)', () => {
  const engine = new ChessEngine(16);
  engine.setPosition('r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4');
  const res = engine.search({ depth: 4 });
  assert.equal(res.bestMoveUci, 'h5f7');
  assert.ok(res.score > 28000, `Expected mate score, got ${res.score}`);
});

// 5. Tactical Puzzle: Mate in 2 (Clearance sacrifice: 1. Nf6+ gxf6 2. Bxf7#)
test('Tactics: Finds Mate in 2 (Nf6+ gxf6 Bxf7#)', () => {
  const engine = new ChessEngine(16);
  engine.setPosition('r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 0');
  const res = engine.search({ depth: 6 });
  assert.equal(res.bestMoveUci, 'd5f6');
  assert.ok(res.score > 28000, `Expected mate score, got ${res.score}`);
});

// 6. Tactical Puzzle: Mate in 2 (Philidor's Legacy Smothered Mate: 1. Qg8+ Rxg8 2. Nf7#)
test('Tactics: Finds Smothered Mate in 2 (Qg8+ Rxg8 Nf7#)', () => {
  const engine = new ChessEngine(16);
  engine.setPosition('r6k/6pp/7N/8/8/1Q6/8/6K1 w - - 0 1');
  const res = engine.search({ depth: 6 });
  assert.equal(res.bestMoveUci, 'b3g8');
  assert.ok(res.score > 28000, `Expected mate score, got ${res.score}`);
});

// 7. Tactical Puzzle: Captures free Queen / tactical fork
test('Tactics: Wins hanging queen cleanly', () => {
  const engine = new ChessEngine(16);
  engine.setPosition('rnb1kbnr/pppp1ppp/8/4p3/4P2q/3P1N2/PPP2PPP/RNBQKB1R w KQkq - 1 3');
  // Knight on f3 takes queen on h4
  const res = engine.search({ depth: 5 });
  assert.equal(res.bestMoveUci, 'f3h4');
  assert.ok(res.score > 500, `Expected big advantage, got ${res.score}`);
});

// 8. Search Benchmark (Depth 8 from Startpos & Kiwipete)
test('Search speed benchmark (Startpos depth 8)', () => {
  const engine = new ChessEngine(32);
  const res = engine.search({ depth: 8 });
  assert.ok(res.bestMove !== 0);
  assert.equal(res.depth, 8);
  console.log(
    `       -> startpos d8: best=${res.bestMoveUci} score=${res.score}cp nodes=${res.nodes.toLocaleString()} time=${res.timeMs}ms (${(res.nps / 1e6).toFixed(2)}M nps)`
  );
  console.log(`       -> PV: ${engine.formatPvSan(res.pv).join(' ')}`);
});

// 9. Static Exchange Evaluation (SEE) accuracy & X-ray discovery
test('SEE evaluates losing captures, winning captures, and X-ray batteries accurately', () => {
  // Queen takes pawn defended by pawn -> loses Q for P (-800)
  const b1 = new Board('4k3/3p4/4p3/8/4Q3/8/8/4K3 w - - 0 1');
  const m1 = b1.parseUciMove('e4e6');
  assert.equal(see(b1, m1), -800);
  assert.equal(b1.toFen(), '4k3/3p4/4p3/8/4Q3/8/8/4K3 w - - 0 1'); // board untouched

  // Rook battery X-ray (Re1 + Re2 vs Re7 + Re8? Wait: R on e2 & e1 vs R on e5 defended by R on e8 -> R takes R, R takes R, X-ray R takes R = +500!)
  const b2 = new Board('4r1k1/8/8/4r3/8/8/4R3/4R1K1 w - - 0 1');
  const m2 = b2.parseUciMove('e2e5');
  assert.equal(see(b2, m2), 500);
  assert.equal(b2.toFen(), '4r1k1/8/8/4r3/8/8/4R3/4R1K1 w - - 0 1');
});

// 10. Opening book test (100% legal lines, instant lookup, transpositions)
test('Opening book compiles cleanly and returns instant book moves', () => {
  const stats = getBookStats();
  assert.ok(stats.lines >= 40 && stats.positions >= 300, `Unexpected book size: ${JSON.stringify(stats)}`);
  const engine = new ChessEngine(16);
  const res = engine.search({ wtime: 180000, btime: 180000, winc: 2000, binc: 2000 });
  assert.equal(res.book, true);
  assert.ok(['e2e4', 'd2d4', 'c2c4', 'g1f3'].includes(res.bestMoveUci), `Unexpected opening move: ${res.bestMoveUci}`);
  assert.ok(res.timeMs <= 5);
  console.log(`       -> Book loaded: ${stats.lines} GM lines, ${stats.positions} unique positions (move=${res.bestMoveUci}, ${res.timeMs}ms)`);
});

// 10. MultiPV test (top 3 distinct legal moves sorted by score)
test('MultiPV returns 3 distinct legal moves sorted by score', () => {
  const engine = new ChessEngine(16);
  const depthUpdates = [];
  const res = engine.search({ depth: 6, multiPv: 3 }, (info) => {
    depthUpdates.push({ depth: info.depth, lines: info.lines });
  });
  assert.equal(res.lines.length, 3);
  const ucis = new Set(res.lines.map((l) => l.uci));
  assert.equal(ucis.size, 3, 'MultiPV moves must be distinct');
  assert.ok(res.lines[0].score >= res.lines[1].score && res.lines[1].score >= res.lines[2].score);
  assert.equal(depthUpdates.length, 6);
  console.log(
    `       -> MultiPV d6: ${res.lines.map((l) => `#${l.multipv} ${l.uci} (${l.score}cp)`).join(' | ')}`
  );
});

// 12. Self-play stability test (20 plies) — verifies Zobrist hash AND O(1) incremental PeSTO/phase/bishopCount
test('Self-play 20 plies with board, Zobrist hash & incremental PeSTO integrity check', () => {
  const engine = new ChessEngine(16);
  for (let i = 0; i < 20; i++) {
    const res = engine.search({ movetime: 40, useBook: false });
    assert.ok(res.bestMove !== 0);
    const m = engine.board.parseUciMove(res.bestMoveUci);
    assert.ok(m !== 0, `Engine produced illegal move: ${res.bestMoveUci}`);
    assert.ok(engine.board.makeMove(m));
    const [lo, hi] = engine.board.computeHash();
    assert.equal(engine.board.hashLo, lo);
    assert.equal(engine.board.hashHi, hi);
    // Verify incremental PeSTO/phase/bishopCount match fresh board from FEN
    const fresh = new Board(engine.board.toFen());
    assert.equal(engine.board.mgScore, fresh.mgScore);
    assert.equal(engine.board.egScore, fresh.egScore);
    assert.equal(engine.board.gamePhase, fresh.gamePhase);
    assert.equal(engine.board.bishopCount[0], fresh.bishopCount[0]);
    assert.equal(engine.board.bishopCount[1], fresh.bishopCount[1]);
    if (engine.board.getGameStatus().over) break;
  }
});

// 10. End-to-end UCI protocol test (including non-blocking `go infinite` + `stop`)
await testAsync('UCI protocol end-to-end (uci, isready, position, go depth, go infinite + stop, quit)', async () => {
  const uciPath = path.resolve(__dirname, '../src/uci.js');
  const child = spawn(process.execPath, [uciPath], { stdio: ['pipe', 'pipe', 'pipe'] });

  const lines = [];
  let buffer = '';
  const waiters = [];

  child.stdout.on('data', (chunk) => {
    buffer += chunk.toString('utf8');
    let nl;
    while ((nl = buffer.indexOf('\n')) !== -1) {
      const line = buffer.slice(0, nl).trim();
      buffer = buffer.slice(nl + 1);
      if (line) {
        lines.push(line);
        for (let i = waiters.length - 1; i >= 0; i--) {
          if (waiters[i].pred(line)) {
            const w = waiters.splice(i, 1)[0];
            clearTimeout(w.timer);
            w.resolve(line);
          }
        }
      }
    }
  });

  function waitFor(pred, timeoutMs = 5000) {
    const existing = lines.find(pred);
    if (existing) return Promise.resolve(existing);
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('UCI response timeout')), timeoutMs);
      waiters.push({ pred, resolve, timer });
    });
  }

  function send(cmd) {
    child.stdin.write(cmd + '\n');
  }

  send('uci');
  await waitFor((l) => l === 'uciok');
  assert.ok(lines.some((l) => l.startsWith('id name Ketmon')));

  send('setoption name Hash value 16');
  send('isready');
  await waitFor((l) => l === 'readyok');

  send('position startpos moves e2e4 e7e5 g1f3 b8c6');
  send('go depth 5');
  const bm1 = await waitFor((l) => l.startsWith('bestmove '));
  assert.match(bm1, /^bestmove [a-h][1-8][a-h][1-8][qrbn]?$/);

  // Test non-blocking `go infinite` + `stop`
  lines.length = 0;
  send('go infinite');
  await waitFor((l) => l.startsWith('info depth 4'));
  send('stop');
  const bm2 = await waitFor((l) => l.startsWith('bestmove '));
  assert.match(bm2, /^bestmove [a-h][1-8][a-h][1-8][qrbn]?$/);

  send('quit');
  await new Promise((resolve) => child.on('exit', resolve));
});

console.log(`\nAll ${passed} tests passed!`);
