// Built-in transposition-aware opening book for Ketmon.
// Lines are verified and compiled via Board at startup (~1ms), guaranteeing 100% legal moves.
import { Board } from './board.js';
import { START_FEN } from './constants.js';

// Each entry: [weight, space-separated UCI moves from startpos]
const BOOK_LINES = [
  // === 1. e4 e5 (Ruy Lopez, Italian, Scotch, Petrov) ===
  [6, 'e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6 c2c3 e8g8'],
  [5, 'e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f6e4 d2d4 b7b5 a4b3 d7d5 d4e5 c8e6'],
  [4, 'e2e4 e7e5 g1f3 b8c6 f1b5 g8f6 e1g1 f6e4 d2d4 f8e7 d1e2 e4d6 b5c6 b7c6 d4e5 d6b7'],
  [6, 'e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6 d2d3 d7d6 e1g1 a7a6 a2a4 e8g8'],
  [5, 'e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d3 f8c5 c2c3 d7d6 e1g1 a7a6'],
  [4, 'e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d4 e5d4 e1g1 f6e4 f1e1 d7d5 c4d5 d8d5 b1c3'],
  [4, 'e2e4 e7e5 g1f3 b8c6 d2d4 e5d4 f3d4 g8f6 d4c6 b7c6 e4e5 d8e7 d1e2 f6d5'],
  [4, 'e2e4 e7e5 g1f3 b8c6 d2d4 e5d4 f3d4 f8c5 c1e3 d8f6 c2c3 g8e7'],
  [4, 'e2e4 e7e5 g1f3 g8f6 f3e5 d7d6 e5f3 f6e4 d2d4 d6d5 f1d3 f8d6 e1g1 e8g8'],
  [3, 'e2e4 e7e5 b1c3 g8f6 f1c4 f6e4 d1h5 e4d6 c4b3 b8c6'],

  // === 1. e4 c5 (Sicilian: Najdorf, Classical, Dragon, Sveshnikov, Rossolimo, Alapin) ===
  [6, 'e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 f1e2 e7e5 d4b3 f8e7 e1g1 e8g8'],
  [5, 'e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 c1e3 e7e5 d4b3 c8e6 f2f3 f8e7'],
  [4, 'e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 b8c6 c1g5 e7e6 d1d2 a7a6 e1c1'],
  [4, 'e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 g7g6 c1e3 f8g7 f2f3 e8g8 d1d2 b8c6'],
  [5, 'e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6 b1c3 e7e5 d4b5 d7d6 c1g5 a7a6 b5a3 b7b5'],
  [4, 'e2e4 c7c5 g1f3 b8c6 f1b5 g7g6 e1g1 f8g7 f1e1 g8f6 b1c3 e8g8'],
  [4, 'e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 a7a6 f1d3 g8f6 e1g1 d8c7'],
  [4, 'e2e4 c7c5 c2c3 g8f6 e4e5 f6d5 d2d4 c5d4 g1f3 b8c6 c3d4 d7d6'],

  // === 1. e4 e6 (French Defense) ===
  [5, 'e2e4 e7e6 d2d4 d7d5 b1c3 g8f6 c1g5 f8e7 e4e5 f6d7 g5e7 d8e7 f2f4 e8g8'],
  [4, 'e2e4 e7e6 d2d4 d7d5 b1d2 g8f6 e4e5 f6d7 f1d3 c7c5 c2c3 b8c6 g1e2'],
  [4, 'e2e4 e7e6 d2d4 d7d5 e4e5 c7c5 c2c3 b8c6 g1f3 d8b6 f1e2'],
  [3, 'e2e4 e7e6 d2d4 d7d5 e4d5 e6d5 g1f3 g8f6 f1d3 f8d6 e1g1 e8g8'],

  // === 1. e4 c6 (Caro-Kann) ===
  [5, 'e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 c8f5 e4g3 f5g6 h2h4 h7h6 g1f3 b8d7'],
  [5, 'e2e4 c7c6 d2d4 d7d5 e4e5 c8f5 g1f3 e7e6 f1e2 c6c5 c1e3 c5d4 f3d4'],
  [4, 'e2e4 c7c6 d2d4 d7d5 e4d5 c6d5 f1d3 b8c6 c2c3 g8f6 c1f4 c8g4'],

  // === 1. e4 d5 / d6 / Nf6 (Scandinavian, Pirc, Alekhine) ===
  [3, 'e2e4 d7d5 e4d5 d8d5 b1c3 d5a5 d2d4 g8f6 g1f3 c7c6 f1c4 c8f5'],
  [3, 'e2e4 d7d6 d2d4 g8f6 b1c3 g7g6 g1f3 f8g7 f1e2 e8g8 e1g1'],
  [3, 'e2e4 g8f6 e4e5 f6d5 d2d4 d7d6 g1f3 c8g4 f1e2 e7e6 e1g1'],

  // === 1. d4 d5 (QGD, Slav, Catalan, London) ===
  [6, 'd2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c4d5 e6d5 c1g5 f8e7 e2e3 e8g8 f1d3 c7c6'],
  [5, 'd2d4 d7d5 c2c4 e7e6 g1f3 g8f6 b1c3 f8e7 c1f4 e8g8 e2e3 c7c5'],
  [5, 'd2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 d5c4 a2a4 c8f5 e2e3 e7e6 f1c4 f8b4'],
  [4, 'd2d4 d7d5 c2c4 c7c6 b1c3 g8f6 e2e3 e7e6 g1f3 b8d7 f1d3 d5c4 d3c4 b7b5'],
  [4, 'd2d4 d7d5 c2c4 d5c4 g1f3 g8f6 e2e3 e7e6 f1c4 c7c5 e1g1 a7a6'],
  [4, 'd2d4 d7d5 c1f4 g8f6 e2e3 c7c5 c2c3 b8c6 b1d2 e7e6 g1f3 f8d6'],

  // === 1. d4 Nf6 (Nimzo-Indian, QID, King's Indian, Grünfeld, Benoni) ===
  [6, 'd2d4 g8f6 c2c4 e7e6 b1c3 f8b4 e2e3 e8g8 f1d3 d7d5 g1f3 c7c5 e1g1'],
  [5, 'd2d4 g8f6 c2c4 e7e6 b1c3 f8b4 d1c2 e8g8 a2a3 b4c3 c2c3 b7b6 c1g5'],
  [5, 'd2d4 g8f6 c2c4 e7e6 g1f3 d7d5 g2g3 f8e7 f1g2 e8g8 e1g1 d5c4'],
  [5, 'd2d4 g8f6 c2c4 e7e6 g1f3 b7b6 g2g3 c8b7 f1g2 f8e7 e1g1 e8g8'],
  [6, 'd2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6 g1f3 e8g8 f1e2 e7e5 e1g1 b8c6'],
  [5, 'd2d4 g8f6 c2c4 g7g6 b1c3 d7d5 c4d5 f6d5 e2e4 d5c3 b2c3 f8g7 g1f3 c7c5'],
  [3, 'd2d4 g8f6 c2c4 c7c5 d4d5 e7e6 b1c3 e6d5 c4d5 d7d6 e2e4 g7g6'],

  // === 1. c4 & 1. Nf3 (English, Reti) ===
  [5, 'c2c4 e7e5 b1c3 g8f6 g1f3 b8c6 g2g3 d7d5 c4d5 f6d5 f1g2 d5b6 e1g1 f8e7'],
  [5, 'c2c4 g8f6 b1c3 e7e6 g1f3 d7d5 d2d4 f8e7 c1f4 e8g8 e2e3'],
  [4, 'c2c4 c7c5 b1c3 b8c6 g2g3 g7g6 f1g2 f8g7 g1f3 g8f6 e1g1 e8g8'],
  [5, 'g1f3 d7d5 d2d4 g8f6 c2c4 e7e6 b1c3 f8e7 c1f4 e8g8 e2e3'],
  [5, 'g1f3 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6 d2d4 e8g8 f1e2'],
  [4, 'g1f3 d7d5 g2g3 g8f6 f1g2 c7c6 e1g1 c8f5 d2d3 e7e6'],
  [4, 'g1f3 c7c5 c2c4 b8c6 b1c3 g7g6 e2e3 g8f6 d2d4 c5d4 e3d4 d7d5'],
];

// Normalize FEN to first 4 fields (board + side + castling + ep) so transpositions match cleanly
function positionKey(board) {
  const parts = board.toFen().split(' ');
  return `${parts[0]} ${parts[1]} ${parts[2]} ${parts[3]}`;
}

// Map: positionKey -> Map<uciMove, totalWeight>
const BOOK_MAP = new Map();
let totalPositions = 0;

function buildBook() {
  const board = new Board(START_FEN);
  for (const [weight, line] of BOOK_LINES) {
    board.loadFen(START_FEN);
    const ucis = line.trim().split(/\s+/);
    for (const uci of ucis) {
      const m = board.parseUciMove(uci);
      if (!m) {
        throw new Error(`Invalid book move '${uci}' in line: ${line}`);
      }
      const key = positionKey(board);
      let entries = BOOK_MAP.get(key);
      if (!entries) {
        entries = new Map();
        BOOK_MAP.set(key, entries);
        totalPositions++;
      }
      entries.set(uci, (entries.get(uci) || 0) + weight);
      if (!board.makeMove(m)) {
        throw new Error(`Illegal book move '${uci}' in line: ${line}`);
      }
    }
  }
}

buildBook();

export function getBookStats() {
  return { lines: BOOK_LINES.length, positions: totalPositions };
}

// Returns a legal packed move int if position is in book, or 0 if out of book.
export function probeBook(board) {
  const entries = BOOK_MAP.get(positionKey(board));
  if (!entries || entries.size === 0) return 0;

  let totalWeight = 0;
  for (const w of entries.values()) totalWeight += w;

  let pick = Math.random() * totalWeight;
  let chosenUci = null;
  for (const [uci, w] of entries.entries()) {
    pick -= w;
    if (pick <= 0) {
      chosenUci = uci;
      break;
    }
  }
  if (!chosenUci) chosenUci = entries.keys().next().value;
  return board.parseUciMove(chosenUci);
}
