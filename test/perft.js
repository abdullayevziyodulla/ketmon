import { performance } from 'node:perf_hooks';
import { Board } from '../src/board.js';
import { MAX_MOVES, START_FEN } from '../src/constants.js';

const moveBuffers = Array.from({ length: 16 }, () => new Int32Array(MAX_MOVES));

export function perft(board, depth, verifyHash = false) {
  if (depth === 0) return 1;
  const buf = moveBuffers[depth];
  const n = board.generateMoves(buf, false);
  let nodes = 0;
  for (let i = 0; i < n; i++) {
    if (board.makeMove(buf[i])) {
      if (verifyHash) {
        const [lo, hi] = board.computeHash();
        if (lo !== board.hashLo || hi !== board.hashHi) {
          throw new Error(`Zobrist hash mismatch at FEN ${board.toFen()}`);
        }
      }
      nodes += depth === 1 ? 1 : perft(board, depth - 1, verifyHash);
      board.unmakeMove();
    }
  }
  return nodes;
}

const SUITE = [
  {
    name: 'Startpos (depth 5)',
    fen: START_FEN,
    depth: 5,
    expected: 4865609,
  },
  {
    name: 'Kiwipete (depth 4)',
    fen: 'r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1',
    depth: 4,
    expected: 4085603,
  },
  {
    name: 'Position 3 - EP & pins (depth 5)',
    fen: '8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1',
    depth: 5,
    expected: 674624,
  },
  {
    name: 'Position 4 - promotions & castling (depth 4)',
    fen: 'r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1',
    depth: 4,
    expected: 422333,
  },
  {
    name: 'Position 5 - tricky promotions (depth 4)',
    fen: 'rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8',
    depth: 4,
    expected: 2103487,
  },
  {
    name: 'Position 6 - symmetric middlegame (depth 4)',
    fen: 'r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10',
    depth: 4,
    expected: 3894594,
  },
];

// Run when executed directly
if (process.argv[1] && process.argv[1].endsWith('perft.js')) {
  console.log('=== Perft Move Generation Verification ===');
  let totalNodes = 0;
  let allPassed = true;
  const totalStart = performance.now();

  // First verify incremental Zobrist hashing thoroughly at depth 3 on Kiwipete & Pos 3
  for (const pos of [SUITE[0], SUITE[1], SUITE[2]]) {
    const b = new Board(pos.fen);
    perft(b, 3, true);
  }
  console.log('[PASS] Incremental 64-bit Zobrist hash verified on every node (depth 3)');

  for (const test of SUITE) {
    const board = new Board(test.fen);
    const t0 = performance.now();
    const got = perft(board, test.depth, false);
    const ms = performance.now() - t0;
    const nps = Math.round((got / Math.max(ms, 0.001)) * 1000);
    const ok = got === test.expected;
    if (!ok) allPassed = false;
    totalNodes += got;
    console.log(
      `[${ok ? 'PASS' : 'FAIL'}] ${test.name.padEnd(44)} got=${got.toLocaleString().padStart(10)} expected=${test.expected.toLocaleString().padStart(10)} (${ms.toFixed(0)}ms, ${(nps / 1e6).toFixed(2)}M nps)`
    );
  }

  const totalMs = performance.now() - totalStart;
  const totalNps = (totalNodes / Math.max(totalMs, 0.001)) * 1000;
  console.log(`\nTotal: ${totalNodes.toLocaleString()} nodes in ${totalMs.toFixed(0)}ms (${(totalNps / 1e6).toFixed(2)}M nodes/sec)`);
  if (!allPassed) process.exit(1);
}
