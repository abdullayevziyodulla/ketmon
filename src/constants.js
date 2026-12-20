// Core constants, piece encodings, 0x88 helpers, and 24-bit move packing.

export const EMPTY = 0;

// Piece types (bits 0..2)
export const PAWN = 1;
export const KNIGHT = 2;
export const BISHOP = 3;
export const ROOK = 4;
export const QUEEN = 5;
export const KING = 6;

// Colors (bit 3)
export const WHITE = 0;
export const BLACK = 8;

// Colored piece codes
export const WP = WHITE | PAWN;     // 1
export const WN = WHITE | KNIGHT;   // 2
export const WB = WHITE | BISHOP;   // 3
export const WR = WHITE | ROOK;     // 4
export const WQ = WHITE | QUEEN;    // 5
export const WK = WHITE | KING;     // 6

export const BP = BLACK | PAWN;     // 9
export const BN = BLACK | KNIGHT;   // 10
export const BB = BLACK | BISHOP;   // 11
export const BR = BLACK | ROOK;     // 12
export const BQ = BLACK | QUEEN;    // 13
export const BK = BLACK | KING;     // 14

export const PIECE_CHARS = '.PNBRQK..pnbrqk.';

export const CHAR_TO_PIECE = {
  P: WP, N: WN, B: WB, R: WR, Q: WQ, K: WK,
  p: BP, n: BN, b: BB, r: BR, q: BQ, k: BK,
};

export const PROMO_CHARS = ['', '', 'n', 'b', 'r', 'q'];

// Castling rights bitmask
export const CASTLE_WK = 1;
export const CASTLE_WQ = 2;
export const CASTLE_BK = 4;
export const CASTLE_BQ = 8;

// Move flags (3 bits)
export const FLAG_NONE = 0;
export const FLAG_DOUBLE_PAWN = 1;
export const FLAG_EN_PASSANT = 2;
export const FLAG_CASTLE_KING = 3;
export const FLAG_CASTLE_QUEEN = 4;

// Search score constants
export const INF = 30000;
export const MATE_SCORE = 29000;
export const MATE_THRESHOLD = 28000;
export const MAX_PLY = 96;
export const MAX_MOVES = 256;

export const START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';

// Square indices in 0x88 (rank 0 = Rank 1, rank 7 = Rank 8; file 0 = a, file 7 = h)
export const SQ_A1 = 0x00, SQ_B1 = 0x01, SQ_C1 = 0x02, SQ_D1 = 0x03, SQ_E1 = 0x04, SQ_F1 = 0x05, SQ_G1 = 0x06, SQ_H1 = 0x07;
export const SQ_A8 = 0x70, SQ_B8 = 0x71, SQ_C8 = 0x72, SQ_D8 = 0x73, SQ_E8 = 0x74, SQ_F8 = 0x75, SQ_G8 = 0x76, SQ_H8 = 0x77;

// Castling rights update table indexed by 0x88 square
export const CASTLE_MASK = new Uint8Array(128).fill(15);
CASTLE_MASK[SQ_A1] &= ~CASTLE_WQ;
CASTLE_MASK[SQ_E1] &= ~(CASTLE_WK | CASTLE_WQ);
CASTLE_MASK[SQ_H1] &= ~CASTLE_WK;
CASTLE_MASK[SQ_A8] &= ~CASTLE_BQ;
CASTLE_MASK[SQ_E8] &= ~(CASTLE_BK | CASTLE_BQ);
CASTLE_MASK[SQ_H8] &= ~CASTLE_BK;

// Piece movement deltas in 0x88
export const KNIGHT_OFFSETS = new Int8Array([-33, -31, -18, -14, 14, 18, 31, 33]);
export const BISHOP_OFFSETS = new Int8Array([-17, -15, 15, 17]);
export const ROOK_OFFSETS = new Int8Array([-16, -1, 1, 16]);
export const KING_OFFSETS = new Int8Array([-17, -16, -15, -1, 1, 15, 16, 17]);

// Inline helpers
export function sqFromRF(rank, file) {
  return (rank << 4) | file;
}

export function sqRank(sq) {
  return sq >> 4;
}

export function sqFile(sq) {
  return sq & 7;
}

export function sqTo64(sq) {
  return ((sq >> 4) << 3) | (sq & 7);
}

export function sqFrom64(sq64) {
  return ((sq64 >> 3) << 4) | (sq64 & 7);
}

export function sqToAlgebraic(sq) {
  return String.fromCharCode(97 + (sq & 7)) + String.fromCharCode(49 + (sq >> 4));
}

export function algebraicToSq(str) {
  if (!str || str.length < 2) return -1;
  const file = str.charCodeAt(0) - 97;
  const rank = str.charCodeAt(1) - 49;
  if (file < 0 || file > 7 || rank < 0 || rank > 7) return -1;
  return (rank << 4) | file;
}

// 24-bit move packing:
// bits 0..6:   from (0..127)
// bits 7..13:  to (0..127)
// bits 14..17: captured piece (0..14)
// bits 18..20: promoType (0, 2=N, 3=B, 4=R, 5=Q)
// bits 21..23: flags (0..4)
export function encodeMove(from, to, captured = 0, promoType = 0, flags = 0) {
  return from | (to << 7) | (captured << 14) | (promoType << 18) | (flags << 21);
}

export function moveFrom(move) {
  return move & 0x7f;
}

export function moveTo(move) {
  return (move >> 7) & 0x7f;
}

export function moveCaptured(move) {
  return (move >> 14) & 0xf;
}

export function movePromo(move) {
  return (move >> 18) & 0x7;
}

export function moveFlags(move) {
  return (move >> 21) & 0x7;
}

export function moveToUci(move) {
  if (!move) return '0000';
  const from = sqToAlgebraic(move & 0x7f);
  const to = sqToAlgebraic((move >> 7) & 0x7f);
  const promo = (move >> 18) & 0x7;
  return promo ? from + to + PROMO_CHARS[promo] : from + to;
}
