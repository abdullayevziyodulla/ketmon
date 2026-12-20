// Static Exchange Evaluation (SEE) on 0x88 board with full X-ray slider discovery.
// Zero heap allocations — uses pre-allocated scratch buffers and restores board.squares cleanly.
import {
  EMPTY, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING,
  WHITE, BLACK,
  KNIGHT_OFFSETS, BISHOP_OFFSETS, ROOK_OFFSETS, KING_OFFSETS,
  FLAG_EN_PASSANT,
  moveFrom, moveTo, moveCaptured, movePromo, moveFlags,
} from './constants.js';

export const SEE_VALUES = new Int16Array([0, 100, 320, 330, 500, 900, 20000]);

// Pre-allocated scratch buffers (single-threaded engine)
const gain = new Int32Array(32);
const removedSq = new Uint8Array(32);
const removedPiece = new Uint8Array(32);

// Find the least valuable piece of `color` currently attacking `sq` on `squares`.
// Returns 0x88 square index, or -1 if none.
function findLeastValuableAttacker(squares, sq, color) {
  // 1. Pawns
  const pawn = color | PAWN;
  if (color === WHITE) {
    const s1 = sq - 17;
    if ((s1 & 0x88) === 0 && squares[s1] === pawn) return s1;
    const s2 = sq - 15;
    if ((s2 & 0x88) === 0 && squares[s2] === pawn) return s2;
  } else {
    const s1 = sq + 17;
    if ((s1 & 0x88) === 0 && squares[s1] === pawn) return s1;
    const s2 = sq + 15;
    if ((s2 & 0x88) === 0 && squares[s2] === pawn) return s2;
  }

  // 2. Knights
  const knight = color | KNIGHT;
  for (let i = 0; i < 8; i++) {
    const t = sq + KNIGHT_OFFSETS[i];
    if ((t & 0x88) === 0 && squares[t] === knight) return t;
  }

  // 3. Bishops (also remember any Queen seen on diagonals to avoid rescanning)
  const bishop = color | BISHOP;
  const queen = color | QUEEN;
  let queenSq = -1;
  for (let i = 0; i < 4; i++) {
    const off = BISHOP_OFFSETS[i];
    let t = sq + off;
    while ((t & 0x88) === 0) {
      const p = squares[t];
      if (p !== EMPTY) {
        if (p === bishop) return t;
        if (p === queen && queenSq === -1) queenSq = t;
        break;
      }
      t += off;
    }
  }

  // 4. Rooks (also remember any Queen seen on ranks/files)
  const rook = color | ROOK;
  for (let i = 0; i < 4; i++) {
    const off = ROOK_OFFSETS[i];
    let t = sq + off;
    while ((t & 0x88) === 0) {
      const p = squares[t];
      if (p !== EMPTY) {
        if (p === rook) return t;
        if (p === queen && queenSq === -1) queenSq = t;
        break;
      }
      t += off;
    }
  }

  // 5. Queen (found during diagonal/orthogonal scans)
  if (queenSq !== -1) return queenSq;

  // 6. King
  const king = color | KING;
  for (let i = 0; i < 8; i++) {
    const t = sq + KING_OFFSETS[i];
    if ((t & 0x88) === 0 && squares[t] === king) return t;
  }

  return -1;
}

// Compute exact material exchange result (in centipawns) of playing `move` on `board`.
export function see(board, move) {
  const squares = board.squares;
  const from = moveFrom(move);
  const to = moveTo(move);
  const captured = moveCaptured(move);
  const promo = movePromo(move);
  const flags = moveFlags(move);

  const movedPiece = squares[from];
  const movedType = movedPiece & 7;
  let removedCount = 0;

  // Initial gain from immediate capture + promotion delta
  let value = captured !== 0 ? SEE_VALUES[captured & 7] : 0;
  let attackerType = movedType;
  if (promo !== 0) {
    value += SEE_VALUES[promo] - SEE_VALUES[PAWN];
    attackerType = promo;
  }

  // Fast exit: quiet non-promotion moves have 0 immediate capture gain
  if (captured === 0 && promo === 0) return 0;

  gain[0] = value;

  // Temporarily clear the moving piece (and EP captured pawn) to expose X-ray sliders
  removedSq[removedCount] = from;
  removedPiece[removedCount] = movedPiece;
  removedCount++;
  squares[from] = EMPTY;

  if (flags === FLAG_EN_PASSANT) {
    const capSq = board.side === WHITE ? to - 16 : to + 16;
    removedSq[removedCount] = capSq;
    removedPiece[removedCount] = squares[capSq];
    removedCount++;
    squares[capSq] = EMPTY;
  }

  let side = board.side ^ 8;
  let d = 1;
  let nextVictimVal = SEE_VALUES[attackerType];

  while (d < 31) {
    const attSq = findLeastValuableAttacker(squares, to, side);
    if (attSq === -1) break;

    const attPiece = squares[attSq];
    const attType = attPiece & 7;

    gain[d] = nextVictimVal - gain[d - 1];
    // Pruning cutoff: even if the recapturing side loses the new attacker for free, it can't improve
    if (Math.max(-gain[d - 1], gain[d]) < 0) {
      d++;
      break;
    }

    removedSq[removedCount] = attSq;
    removedPiece[removedCount] = attPiece;
    removedCount++;
    squares[attSq] = EMPTY;

    nextVictimVal = SEE_VALUES[attType];
    side ^= 8;
    d++;

    // Stop if a King captured (can't legally recapture if defended, handled on next iteration)
    if (attType === KING) {
      const oppAtt = findLeastValuableAttacker(squares, to, side);
      if (oppAtt !== -1) {
        // King capture was illegal because square is still defended — undo king's gain
        d--;
      }
      break;
    }
  }

  // Restore all temporarily cleared squares in reverse order
  for (let i = removedCount - 1; i >= 0; i--) {
    squares[removedSq[i]] = removedPiece[i];
  }

  // Negamax backward through exchange sequence
  for (let i = d - 1; i > 0; i--) {
    gain[i - 1] = -Math.max(-gain[i - 1], gain[i]);
  }

  return gain[0];
}
