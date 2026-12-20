import {
  EMPTY, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING,
  WHITE, BLACK, WP, WN, WB, WR, WQ, WK, BP, BN, BB, BR, BQ, BK,
  PIECE_CHARS, CHAR_TO_PIECE, PROMO_CHARS,
  CASTLE_WK, CASTLE_WQ, CASTLE_BK, CASTLE_BQ, CASTLE_MASK,
  FLAG_NONE, FLAG_DOUBLE_PAWN, FLAG_EN_PASSANT, FLAG_CASTLE_KING, FLAG_CASTLE_QUEEN,
  SQ_A1, SQ_B1, SQ_C1, SQ_D1, SQ_E1, SQ_F1, SQ_G1, SQ_H1,
  SQ_A8, SQ_B8, SQ_C8, SQ_D8, SQ_E8, SQ_F8, SQ_G8, SQ_H8,
  KNIGHT_OFFSETS, BISHOP_OFFSETS, ROOK_OFFSETS, KING_OFFSETS,
  START_FEN, MAX_MOVES,
  sqTo64, sqToAlgebraic, algebraicToSq,
  encodeMove, moveFrom, moveTo, moveCaptured, movePromo, moveFlags, moveToUci,
} from './constants.js';

import {
  PIECE_KEY_LO, PIECE_KEY_HI,
  CASTLE_KEY_LO, CASTLE_KEY_HI,
  EP_KEY_LO, EP_KEY_HI,
  SIDE_KEY_LO, SIDE_KEY_HI,
} from './zobrist.js';

import { SIGNED_MG_TABLE, SIGNED_EG_TABLE, PHASE_WEIGHT } from './pst.js';

const MAX_HISTORY = 1024;
const PROMO_PIECES = [QUEEN, ROOK, BISHOP, KNIGHT];

export class Board {
  constructor(fen = START_FEN) {
    this.squares = new Uint8Array(128);

    // Piece lists per side: index 0 = WHITE, index 1 = BLACK
    this.pieceList = [new Uint8Array(32), new Uint8Array(32)];
    this.pieceCount = new Uint8Array(2);
    this.listIdx = new Int8Array(128);
    this.kingSq = new Uint8Array(2);

    this.side = WHITE;
    this.castling = 0;
    this.epSquare = -1;
    this.halfmoveClock = 0;
    this.fullmoveNumber = 1;

    // 64-bit Zobrist hash split into two uint32 values
    this.hashLo = 0;
    this.hashHi = 0;

    // O(1) incremental PeSTO & phase accumulators (White - Black)
    this.mgScore = 0;
    this.egScore = 0;
    this.gamePhase = 0;
    this.bishopCount = new Uint8Array(2);

    // Pre-allocated zero-GC undo stack
    this.plyIndex = 0;
    this.histCastling = new Uint8Array(MAX_HISTORY);
    this.histEp = new Int16Array(MAX_HISTORY);
    this.histHalfmove = new Uint16Array(MAX_HISTORY);
    this.histHashLo = new Uint32Array(MAX_HISTORY);
    this.histHashHi = new Uint32Array(MAX_HISTORY);
    this.histMove = new Int32Array(MAX_HISTORY);
    this.histMg = new Int16Array(MAX_HISTORY);
    this.histEg = new Int16Array(MAX_HISTORY);
    this.histPhase = new Uint8Array(MAX_HISTORY);

    this.loadFen(fen);
  }

  clear() {
    this.squares.fill(EMPTY);
    this.pieceCount[0] = 0;
    this.pieceCount[1] = 0;
    this.listIdx.fill(-1);
    this.kingSq[0] = 0;
    this.kingSq[1] = 0;
    this.side = WHITE;
    this.castling = 0;
    this.epSquare = -1;
    this.halfmoveClock = 0;
    this.fullmoveNumber = 1;
    this.hashLo = 0;
    this.hashHi = 0;
    this.mgScore = 0;
    this.egScore = 0;
    this.gamePhase = 0;
    this.bishopCount[0] = 0;
    this.bishopCount[1] = 0;
    this.plyIndex = 0;
  }

  putPiece(sq, piece) {
    this.squares[sq] = piece;
    const ci = piece >> 3;
    const type = piece & 7;
    const idx = this.pieceCount[ci]++;
    this.pieceList[ci][idx] = sq;
    this.listIdx[sq] = idx;
    if (type === KING) this.kingSq[ci] = sq;
    else if (type === BISHOP) this.bishopCount[ci]++;

    const pIdx = (piece << 7) | sq;
    this.mgScore += SIGNED_MG_TABLE[pIdx];
    this.egScore += SIGNED_EG_TABLE[pIdx];
    this.gamePhase += PHASE_WEIGHT[type];

    const kIdx = (piece << 6) | sqTo64(sq);
    this.hashLo = (this.hashLo ^ PIECE_KEY_LO[kIdx]) >>> 0;
    this.hashHi = (this.hashHi ^ PIECE_KEY_HI[kIdx]) >>> 0;
  }

  removePiece(sq) {
    const piece = this.squares[sq];
    this.squares[sq] = EMPTY;
    const ci = piece >> 3;
    const type = piece & 7;
    const idx = this.listIdx[sq];
    const lastSq = this.pieceList[ci][--this.pieceCount[ci]];
    this.pieceList[ci][idx] = lastSq;
    this.listIdx[lastSq] = idx;
    this.listIdx[sq] = -1;
    if (type === BISHOP) this.bishopCount[ci]--;

    const pIdx = (piece << 7) | sq;
    this.mgScore -= SIGNED_MG_TABLE[pIdx];
    this.egScore -= SIGNED_EG_TABLE[pIdx];
    this.gamePhase -= PHASE_WEIGHT[type];

    const kIdx = (piece << 6) | sqTo64(sq);
    this.hashLo = (this.hashLo ^ PIECE_KEY_LO[kIdx]) >>> 0;
    this.hashHi = (this.hashHi ^ PIECE_KEY_HI[kIdx]) >>> 0;
  }

  movePiece(from, to) {
    const piece = this.squares[from];
    this.squares[from] = EMPTY;
    this.squares[to] = piece;
    const ci = piece >> 3;
    const idx = this.listIdx[from];
    this.pieceList[ci][idx] = to;
    this.listIdx[to] = idx;
    this.listIdx[from] = -1;
    if ((piece & 7) === KING) this.kingSq[ci] = to;

    const pFrom = (piece << 7) | from;
    const pTo = (piece << 7) | to;
    this.mgScore += SIGNED_MG_TABLE[pTo] - SIGNED_MG_TABLE[pFrom];
    this.egScore += SIGNED_EG_TABLE[pTo] - SIGNED_EG_TABLE[pFrom];

    const kFrom = (piece << 6) | sqTo64(from);
    const kTo = (piece << 6) | sqTo64(to);
    this.hashLo = (this.hashLo ^ PIECE_KEY_LO[kFrom] ^ PIECE_KEY_LO[kTo]) >>> 0;
    this.hashHi = (this.hashHi ^ PIECE_KEY_HI[kFrom] ^ PIECE_KEY_HI[kTo]) >>> 0;
  }

  putPieceNoHash(sq, piece) {
    this.squares[sq] = piece;
    const ci = piece >> 3;
    const type = piece & 7;
    const idx = this.pieceCount[ci]++;
    this.pieceList[ci][idx] = sq;
    this.listIdx[sq] = idx;
    if (type === KING) this.kingSq[ci] = sq;
    else if (type === BISHOP) this.bishopCount[ci]++;
  }

  removePieceNoHash(sq) {
    const piece = this.squares[sq];
    this.squares[sq] = EMPTY;
    const ci = piece >> 3;
    const idx = this.listIdx[sq];
    const lastSq = this.pieceList[ci][--this.pieceCount[ci]];
    this.pieceList[ci][idx] = lastSq;
    this.listIdx[lastSq] = idx;
    this.listIdx[sq] = -1;
    if ((piece & 7) === BISHOP) this.bishopCount[ci]--;
  }

  movePieceNoHash(from, to) {
    const piece = this.squares[from];
    this.squares[from] = EMPTY;
    this.squares[to] = piece;
    const ci = piece >> 3;
    const idx = this.listIdx[from];
    this.pieceList[ci][idx] = to;
    this.listIdx[to] = idx;
    this.listIdx[from] = -1;
    if ((piece & 7) === KING) this.kingSq[ci] = to;
  }

  computeHash() {
    let lo = 0;
    let hi = 0;
    for (let ci = 0; ci < 2; ci++) {
      const list = this.pieceList[ci];
      const count = this.pieceCount[ci];
      for (let i = 0; i < count; i++) {
        const sq = list[i];
        const piece = this.squares[sq];
        const kIdx = (piece << 6) | sqTo64(sq);
        lo = (lo ^ PIECE_KEY_LO[kIdx]) >>> 0;
        hi = (hi ^ PIECE_KEY_HI[kIdx]) >>> 0;
      }
    }
    lo = (lo ^ CASTLE_KEY_LO[this.castling]) >>> 0;
    hi = (hi ^ CASTLE_KEY_HI[this.castling]) >>> 0;
    if (this.epSquare !== -1) {
      const f = this.epSquare & 7;
      lo = (lo ^ EP_KEY_LO[f]) >>> 0;
      hi = (hi ^ EP_KEY_HI[f]) >>> 0;
    }
    if (this.side === BLACK) {
      lo = (lo ^ SIDE_KEY_LO) >>> 0;
      hi = (hi ^ SIDE_KEY_HI) >>> 0;
    }
    return [lo, hi];
  }

  loadFen(fen) {
    this.clear();
    const parts = fen.trim().split(/\s+/);
    if (parts.length < 2) {
      throw new Error(`Invalid FEN: ${fen}`);
    }

    const rows = parts[0].split('/');
    if (rows.length !== 8) {
      throw new Error(`Invalid FEN board: ${fen}`);
    }

    for (let r = 0; r < 8; r++) {
      const rank = 7 - r;
      let file = 0;
      for (const ch of rows[r]) {
        if (ch >= '1' && ch <= '8') {
          file += ch.charCodeAt(0) - 48;
        } else {
          const piece = CHAR_TO_PIECE[ch];
          if (!piece) throw new Error(`Invalid FEN piece '${ch}' in ${fen}`);
          this.putPiece((rank << 4) | file, piece);
          file++;
        }
      }
      if (file !== 8) throw new Error(`Invalid FEN rank width in ${fen}`);
    }

    this.side = parts[1] === 'b' ? BLACK : WHITE;

    const castleStr = parts[2] || '-';
    let c = 0;
    if (castleStr !== '-') {
      if (castleStr.includes('K')) c |= CASTLE_WK;
      if (castleStr.includes('Q')) c |= CASTLE_WQ;
      if (castleStr.includes('k')) c |= CASTLE_BK;
      if (castleStr.includes('q')) c |= CASTLE_BQ;
    }
    this.castling = c;

    const epStr = parts[3] || '-';
    this.epSquare = epStr === '-' ? -1 : algebraicToSq(epStr);

    this.halfmoveClock = parts[4] ? parseInt(parts[4], 10) || 0 : 0;
    this.fullmoveNumber = parts[5] ? parseInt(parts[5], 10) || 1 : 1;

    // Finalize hash (piece keys were already XORed in by putPiece)
    this.hashLo = (this.hashLo ^ CASTLE_KEY_LO[this.castling]) >>> 0;
    this.hashHi = (this.hashHi ^ CASTLE_KEY_HI[this.castling]) >>> 0;
    if (this.epSquare !== -1) {
      const f = this.epSquare & 7;
      this.hashLo = (this.hashLo ^ EP_KEY_LO[f]) >>> 0;
      this.hashHi = (this.hashHi ^ EP_KEY_HI[f]) >>> 0;
    }
    if (this.side === BLACK) {
      this.hashLo = (this.hashLo ^ SIDE_KEY_LO) >>> 0;
      this.hashHi = (this.hashHi ^ SIDE_KEY_HI) >>> 0;
    }
  }

  toFen() {
    let fen = '';
    for (let rank = 7; rank >= 0; rank--) {
      let empty = 0;
      for (let file = 0; file < 8; file++) {
        const piece = this.squares[(rank << 4) | file];
        if (piece === EMPTY) {
          empty++;
        } else {
          if (empty > 0) {
            fen += empty;
            empty = 0;
          }
          fen += PIECE_CHARS[piece];
        }
      }
      if (empty > 0) fen += empty;
      if (rank > 0) fen += '/';
    }

    fen += this.side === WHITE ? ' w ' : ' b ';

    let castleStr = '';
    if (this.castling & CASTLE_WK) castleStr += 'K';
    if (this.castling & CASTLE_WQ) castleStr += 'Q';
    if (this.castling & CASTLE_BK) castleStr += 'k';
    if (this.castling & CASTLE_BQ) castleStr += 'q';
    fen += (castleStr || '-') + ' ';

    fen += (this.epSquare !== -1 ? sqToAlgebraic(this.epSquare) : '-') + ' ';
    fen += `${this.halfmoveClock} ${this.fullmoveNumber}`;
    return fen;
  }

  toAscii() {
    let out = '\n  +---+---+---+---+---+---+---+---+\n';
    for (let rank = 7; rank >= 0; rank--) {
      out += `${rank + 1} |`;
      for (let file = 0; file < 8; file++) {
        const p = this.squares[(rank << 4) | file];
        out += ` ${p === EMPTY ? ' ' : PIECE_CHARS[p]} |`;
      }
      out += '\n  +---+---+---+---+---+---+---+---+\n';
    }
    out += '    a   b   c   d   e   f   g   h\n';
    out += `FEN: ${this.toFen()}\n`;
    return out;
  }

  isSquareAttacked(sq, byColor) {
    const squares = this.squares;

    // Pawn attacks
    if (byColor === WHITE) {
      const s1 = sq - 17;
      if ((s1 & 0x88) === 0 && squares[s1] === WP) return true;
      const s2 = sq - 15;
      if ((s2 & 0x88) === 0 && squares[s2] === WP) return true;
    } else {
      const s1 = sq + 17;
      if ((s1 & 0x88) === 0 && squares[s1] === BP) return true;
      const s2 = sq + 15;
      if ((s2 & 0x88) === 0 && squares[s2] === BP) return true;
    }

    // Knight attacks
    const enemyKnight = byColor | KNIGHT;
    for (let i = 0; i < 8; i++) {
      const t = sq + KNIGHT_OFFSETS[i];
      if ((t & 0x88) === 0 && squares[t] === enemyKnight) return true;
    }

    // King attacks
    const enemyKing = byColor | KING;
    for (let i = 0; i < 8; i++) {
      const t = sq + KING_OFFSETS[i];
      if ((t & 0x88) === 0 && squares[t] === enemyKing) return true;
    }

    // Diagonal sliders (Bishop / Queen)
    const enemyBishop = byColor | BISHOP;
    const enemyQueen = byColor | QUEEN;
    for (let i = 0; i < 4; i++) {
      const off = BISHOP_OFFSETS[i];
      let t = sq + off;
      while ((t & 0x88) === 0) {
        const p = squares[t];
        if (p !== EMPTY) {
          if (p === enemyBishop || p === enemyQueen) return true;
          break;
        }
        t += off;
      }
    }

    // Orthogonal sliders (Rook / Queen)
    const enemyRook = byColor | ROOK;
    for (let i = 0; i < 4; i++) {
      const off = ROOK_OFFSETS[i];
      let t = sq + off;
      while ((t & 0x88) === 0) {
        const p = squares[t];
        if (p !== EMPTY) {
          if (p === enemyRook || p === enemyQueen) return true;
          break;
        }
        t += off;
      }
    }

    return false;
  }

  inCheck(color = this.side) {
    return this.isSquareAttacked(this.kingSq[color >> 3], color ^ 8);
  }

  // Generate pseudo-legal moves into pre-allocated Int32Array `out` starting at index 0.
  // Returns number of generated moves.
  generateMoves(out, capturesOnly = false) {
    const squares = this.squares;
    const us = this.side;
    const them = us ^ 8;
    const ci = us >> 3;
    const list = this.pieceList[ci];
    const pCount = this.pieceCount[ci];
    let count = 0;

    for (let i = 0; i < pCount; i++) {
      const sq = list[i];
      const piece = squares[sq];
      const type = piece & 7;

      if (type === PAWN) {
        if (us === WHITE) {
          const rank = sq >> 4;
          const isPromo = rank === 6;
          const oneStep = sq + 16;

          if (squares[oneStep] === EMPTY) {
            if (isPromo) {
              if (capturesOnly) {
                out[count++] = encodeMove(sq, oneStep, 0, QUEEN, FLAG_NONE);
              } else {
                for (let p = 0; p < 4; p++) {
                  out[count++] = encodeMove(sq, oneStep, 0, PROMO_PIECES[p], FLAG_NONE);
                }
              }
            } else if (!capturesOnly) {
              out[count++] = encodeMove(sq, oneStep, 0, 0, FLAG_NONE);
              if (rank === 1) {
                const twoStep = sq + 32;
                if (squares[twoStep] === EMPTY) {
                  out[count++] = encodeMove(sq, twoStep, 0, 0, FLAG_DOUBLE_PAWN);
                }
              }
            }
          }

          // Pawn captures left (+15) and right (+17)
          for (let d = 0; d < 2; d++) {
            const target = sq + (d === 0 ? 15 : 17);
            if ((target & 0x88) !== 0) continue;
            const cap = squares[target];
            if (cap !== EMPTY && (cap & 8) === BLACK) {
              if (isPromo) {
                if (capturesOnly) {
                  out[count++] = encodeMove(sq, target, cap, QUEEN, FLAG_NONE);
                } else {
                  for (let p = 0; p < 4; p++) {
                    out[count++] = encodeMove(sq, target, cap, PROMO_PIECES[p], FLAG_NONE);
                  }
                }
              } else {
                out[count++] = encodeMove(sq, target, cap, 0, FLAG_NONE);
              }
            } else if (target === this.epSquare) {
              out[count++] = encodeMove(sq, target, BP, 0, FLAG_EN_PASSANT);
            }
          }
        } else {
          // BLACK pawn
          const rank = sq >> 4;
          const isPromo = rank === 1;
          const oneStep = sq - 16;

          if (squares[oneStep] === EMPTY) {
            if (isPromo) {
              if (capturesOnly) {
                out[count++] = encodeMove(sq, oneStep, 0, QUEEN, FLAG_NONE);
              } else {
                for (let p = 0; p < 4; p++) {
                  out[count++] = encodeMove(sq, oneStep, 0, PROMO_PIECES[p], FLAG_NONE);
                }
              }
            } else if (!capturesOnly) {
              out[count++] = encodeMove(sq, oneStep, 0, 0, FLAG_NONE);
              if (rank === 6) {
                const twoStep = sq - 32;
                if (squares[twoStep] === EMPTY) {
                  out[count++] = encodeMove(sq, twoStep, 0, 0, FLAG_DOUBLE_PAWN);
                }
              }
            }
          }

          // Pawn captures (-15, -17)
          for (let d = 0; d < 2; d++) {
            const target = sq + (d === 0 ? -15 : -17);
            if ((target & 0x88) !== 0) continue;
            const cap = squares[target];
            if (cap !== EMPTY && (cap & 8) === WHITE) {
              if (isPromo) {
                if (capturesOnly) {
                  out[count++] = encodeMove(sq, target, cap, QUEEN, FLAG_NONE);
                } else {
                  for (let p = 0; p < 4; p++) {
                    out[count++] = encodeMove(sq, target, cap, PROMO_PIECES[p], FLAG_NONE);
                  }
                }
              } else {
                out[count++] = encodeMove(sq, target, cap, 0, FLAG_NONE);
              }
            } else if (target === this.epSquare) {
              out[count++] = encodeMove(sq, target, WP, 0, FLAG_EN_PASSANT);
            }
          }
        }
      } else if (type === KNIGHT) {
        for (let d = 0; d < 8; d++) {
          const target = sq + KNIGHT_OFFSETS[d];
          if ((target & 0x88) !== 0) continue;
          const cap = squares[target];
          if (cap === EMPTY) {
            if (!capturesOnly) out[count++] = encodeMove(sq, target, 0, 0, FLAG_NONE);
          } else if ((cap & 8) === them) {
            out[count++] = encodeMove(sq, target, cap, 0, FLAG_NONE);
          }
        }
      } else if (type === KING) {
        for (let d = 0; d < 8; d++) {
          const target = sq + KING_OFFSETS[d];
          if ((target & 0x88) !== 0) continue;
          const cap = squares[target];
          if (cap === EMPTY) {
            if (!capturesOnly) out[count++] = encodeMove(sq, target, 0, 0, FLAG_NONE);
          } else if ((cap & 8) === them) {
            out[count++] = encodeMove(sq, target, cap, 0, FLAG_NONE);
          }
        }

        // Castling
        if (!capturesOnly) {
          if (us === WHITE && sq === SQ_E1) {
            if (
              (this.castling & CASTLE_WK) !== 0 &&
              squares[SQ_F1] === EMPTY &&
              squares[SQ_G1] === EMPTY &&
              squares[SQ_H1] === WR &&
              !this.isSquareAttacked(SQ_E1, BLACK) &&
              !this.isSquareAttacked(SQ_F1, BLACK) &&
              !this.isSquareAttacked(SQ_G1, BLACK)
            ) {
              out[count++] = encodeMove(SQ_E1, SQ_G1, 0, 0, FLAG_CASTLE_KING);
            }
            if (
              (this.castling & CASTLE_WQ) !== 0 &&
              squares[SQ_D1] === EMPTY &&
              squares[SQ_C1] === EMPTY &&
              squares[SQ_B1] === EMPTY &&
              squares[SQ_A1] === WR &&
              !this.isSquareAttacked(SQ_E1, BLACK) &&
              !this.isSquareAttacked(SQ_D1, BLACK) &&
              !this.isSquareAttacked(SQ_C1, BLACK)
            ) {
              out[count++] = encodeMove(SQ_E1, SQ_C1, 0, 0, FLAG_CASTLE_QUEEN);
            }
          } else if (us === BLACK && sq === SQ_E8) {
            if (
              (this.castling & CASTLE_BK) !== 0 &&
              squares[SQ_F8] === EMPTY &&
              squares[SQ_G8] === EMPTY &&
              squares[SQ_H8] === BR &&
              !this.isSquareAttacked(SQ_E8, WHITE) &&
              !this.isSquareAttacked(SQ_F8, WHITE) &&
              !this.isSquareAttacked(SQ_G8, WHITE)
            ) {
              out[count++] = encodeMove(SQ_E8, SQ_G8, 0, 0, FLAG_CASTLE_KING);
            }
            if (
              (this.castling & CASTLE_BQ) !== 0 &&
              squares[SQ_D8] === EMPTY &&
              squares[SQ_C8] === EMPTY &&
              squares[SQ_B8] === EMPTY &&
              squares[SQ_A8] === BR &&
              !this.isSquareAttacked(SQ_E8, WHITE) &&
              !this.isSquareAttacked(SQ_D8, WHITE) &&
              !this.isSquareAttacked(SQ_C8, WHITE)
            ) {
              out[count++] = encodeMove(SQ_E8, SQ_C8, 0, 0, FLAG_CASTLE_QUEEN);
            }
          }
        }
      } else {
        // Sliders: BISHOP, ROOK, QUEEN
        if (type === BISHOP || type === QUEEN) {
          for (let d = 0; d < 4; d++) {
            const off = BISHOP_OFFSETS[d];
            let target = sq + off;
            while ((target & 0x88) === 0) {
              const cap = squares[target];
              if (cap === EMPTY) {
                if (!capturesOnly) out[count++] = encodeMove(sq, target, 0, 0, FLAG_NONE);
              } else {
                if ((cap & 8) === them) {
                  out[count++] = encodeMove(sq, target, cap, 0, FLAG_NONE);
                }
                break;
              }
              target += off;
            }
          }
        }
        if (type === ROOK || type === QUEEN) {
          for (let d = 0; d < 4; d++) {
            const off = ROOK_OFFSETS[d];
            let target = sq + off;
            while ((target & 0x88) === 0) {
              const cap = squares[target];
              if (cap === EMPTY) {
                if (!capturesOnly) out[count++] = encodeMove(sq, target, 0, 0, FLAG_NONE);
              } else {
                if ((cap & 8) === them) {
                  out[count++] = encodeMove(sq, target, cap, 0, FLAG_NONE);
                }
                break;
              }
              target += off;
            }
          }
        }
      }
    }

    return count;
  }

  generateLegalMoves() {
    const buf = new Int32Array(MAX_MOVES);
    const n = this.generateMoves(buf, false);
    const legal = [];
    for (let i = 0; i < n; i++) {
      const m = buf[i];
      if (this.makeMove(m)) {
        legal.push(m);
        this.unmakeMove();
      }
    }
    return legal;
  }

  makeMove(move) {
    const ply = this.plyIndex;
    this.histCastling[ply] = this.castling;
    this.histEp[ply] = this.epSquare;
    this.histHalfmove[ply] = this.halfmoveClock;
    this.histHashLo[ply] = this.hashLo;
    this.histHashHi[ply] = this.hashHi;
    this.histMove[ply] = move;
    this.histMg[ply] = this.mgScore;
    this.histEg[ply] = this.egScore;
    this.histPhase[ply] = this.gamePhase;
    this.plyIndex = ply + 1;

    // XOR out old castling & ep keys
    this.hashLo = (this.hashLo ^ CASTLE_KEY_LO[this.castling]) >>> 0;
    this.hashHi = (this.hashHi ^ CASTLE_KEY_HI[this.castling]) >>> 0;
    if (this.epSquare !== -1) {
      const ef = this.epSquare & 7;
      this.hashLo = (this.hashLo ^ EP_KEY_LO[ef]) >>> 0;
      this.hashHi = (this.hashHi ^ EP_KEY_HI[ef]) >>> 0;
    }

    const from = moveFrom(move);
    const to = moveTo(move);
    const captured = moveCaptured(move);
    const promo = movePromo(move);
    const flags = moveFlags(move);

    const us = this.side;
    const them = us ^ 8;
    const moved = this.squares[from];

    if ((moved & 7) === PAWN || captured !== 0) {
      this.halfmoveClock = 0;
    } else {
      this.halfmoveClock++;
    }
    if (us === BLACK) this.fullmoveNumber++;

    this.epSquare = -1;

    if (flags === FLAG_EN_PASSANT) {
      const capSq = us === WHITE ? to - 16 : to + 16;
      this.removePiece(capSq);
      this.movePiece(from, to);
    } else {
      if (captured !== 0) {
        this.removePiece(to);
      }
      if (promo !== 0) {
        this.removePiece(from);
        this.putPiece(to, us | promo);
      } else {
        this.movePiece(from, to);
      }

      if (flags === FLAG_DOUBLE_PAWN) {
        this.epSquare = us === WHITE ? from + 16 : from - 16;
      } else if (flags === FLAG_CASTLE_KING) {
        this.movePiece(from + 3, from + 1);
      } else if (flags === FLAG_CASTLE_QUEEN) {
        this.movePiece(from - 4, from - 1);
      }
    }

    this.castling &= CASTLE_MASK[from] & CASTLE_MASK[to];
    this.side = them;

    // XOR in new castling, ep, and side keys
    this.hashLo = (this.hashLo ^ CASTLE_KEY_LO[this.castling] ^ SIDE_KEY_LO) >>> 0;
    this.hashHi = (this.hashHi ^ CASTLE_KEY_HI[this.castling] ^ SIDE_KEY_HI) >>> 0;
    if (this.epSquare !== -1) {
      const ef = this.epSquare & 7;
      this.hashLo = (this.hashLo ^ EP_KEY_LO[ef]) >>> 0;
      this.hashHi = (this.hashHi ^ EP_KEY_HI[ef]) >>> 0;
    }

    // Verify our king is not left in check
    if (this.isSquareAttacked(this.kingSq[us >> 3], them)) {
      this.unmakeMove();
      return false;
    }
    return true;
  }

  unmakeMove() {
    const ply = --this.plyIndex;
    const move = this.histMove[ply];

    this.side ^= 8;
    const us = this.side;
    if (us === BLACK) this.fullmoveNumber--;

    const from = moveFrom(move);
    const to = moveTo(move);
    const captured = moveCaptured(move);
    const promo = movePromo(move);
    const flags = moveFlags(move);

    if (flags === FLAG_EN_PASSANT) {
      this.movePieceNoHash(to, from);
      const capSq = us === WHITE ? to - 16 : to + 16;
      this.putPieceNoHash(capSq, captured);
    } else {
      if (promo !== 0) {
        this.removePieceNoHash(to);
        this.putPieceNoHash(from, us | PAWN);
      } else {
        this.movePieceNoHash(to, from);
      }
      if (captured !== 0) {
        this.putPieceNoHash(to, captured);
      }
      if (flags === FLAG_CASTLE_KING) {
        this.movePieceNoHash(from + 1, from + 3);
      } else if (flags === FLAG_CASTLE_QUEEN) {
        this.movePieceNoHash(from - 1, from - 4);
      }
    }

    this.castling = this.histCastling[ply];
    this.epSquare = this.histEp[ply];
    this.halfmoveClock = this.histHalfmove[ply];
    this.hashLo = this.histHashLo[ply];
    this.hashHi = this.histHashHi[ply];
    this.mgScore = this.histMg[ply];
    this.egScore = this.histEg[ply];
    this.gamePhase = this.histPhase[ply];
  }

  makeNullMove() {
    const ply = this.plyIndex;
    this.histCastling[ply] = this.castling;
    this.histEp[ply] = this.epSquare;
    this.histHalfmove[ply] = this.halfmoveClock;
    this.histHashLo[ply] = this.hashLo;
    this.histHashHi[ply] = this.hashHi;
    this.histMove[ply] = 0;
    this.histMg[ply] = this.mgScore;
    this.histEg[ply] = this.egScore;
    this.histPhase[ply] = this.gamePhase;
    this.plyIndex = ply + 1;

    if (this.epSquare !== -1) {
      const ef = this.epSquare & 7;
      this.hashLo = (this.hashLo ^ EP_KEY_LO[ef]) >>> 0;
      this.hashHi = (this.hashHi ^ EP_KEY_HI[ef]) >>> 0;
      this.epSquare = -1;
    }

    this.side ^= 8;
    this.hashLo = (this.hashLo ^ SIDE_KEY_LO) >>> 0;
    this.hashHi = (this.hashHi ^ SIDE_KEY_HI) >>> 0;
  }

  unmakeNullMove() {
    const ply = --this.plyIndex;
    this.side ^= 8;
    this.castling = this.histCastling[ply];
    this.epSquare = this.histEp[ply];
    this.halfmoveClock = this.histHalfmove[ply];
    this.hashLo = this.histHashLo[ply];
    this.hashHi = this.histHashHi[ply];
  }

  hasNonPawnMaterial(color = this.side) {
    const ci = color >> 3;
    const list = this.pieceList[ci];
    const count = this.pieceCount[ci];
    for (let i = 0; i < count; i++) {
      const type = this.squares[list[i]] & 7;
      if (type !== PAWN && type !== KING) return true;
    }
    return false;
  }

  // Returns true if current position occurred previously within halfmoveClock window.
  // In search, 2-fold repetition is treated as draw; for game-end detection pass threshold=2 (meaning 3 occurrences total).
  isRepetition(priorOccurrencesNeeded = 1) {
    const limit = Math.max(0, this.plyIndex - this.halfmoveClock);
    let hits = 0;
    for (let i = this.plyIndex - 2; i >= limit; i -= 2) {
      if (this.histMove[i] === 0) break; // stop at null move boundary
      if (this.histHashLo[i] === this.hashLo && this.histHashHi[i] === this.hashHi) {
        hits++;
        if (hits >= priorOccurrencesNeeded) return true;
      }
    }
    return false;
  }

  isInsufficientMaterial() {
    const wCount = this.pieceCount[0];
    const bCount = this.pieceCount[1];
    const total = wCount + bCount;
    if (total === 2) return true; // K vs K
    if (total === 3) {
      // K+N vs K or K+B vs K
      for (let ci = 0; ci < 2; ci++) {
        for (let i = 0; i < this.pieceCount[ci]; i++) {
          const t = this.squares[this.pieceList[ci][i]] & 7;
          if (t === KNIGHT || t === BISHOP) return true;
        }
      }
      return false;
    }
    if (total === 4 && wCount === 2 && bCount === 2) {
      // K+B vs K+B on same color squares
      let wbSq = -1;
      let bbSq = -1;
      for (let i = 0; i < wCount; i++) {
        const sq = this.pieceList[0][i];
        if ((this.squares[sq] & 7) === BISHOP) wbSq = sq;
      }
      for (let i = 0; i < bCount; i++) {
        const sq = this.pieceList[1][i];
        if ((this.squares[sq] & 7) === BISHOP) bbSq = sq;
      }
      if (wbSq !== -1 && bbSq !== -1) {
        const wSqColor = ((wbSq >> 4) + (wbSq & 7)) & 1;
        const bSqColor = ((bbSq >> 4) + (bbSq & 7)) & 1;
        return wSqColor === bSqColor;
      }
    }
    return false;
  }

  isDraw(forGameEnd = false) {
    if (this.halfmoveClock >= 100) return true;
    if (this.isInsufficientMaterial()) return true;
    if (this.isRepetition(forGameEnd ? 2 : 1)) return true;
    return false;
  }

  getGameStatus() {
    const legal = this.generateLegalMoves();
    if (legal.length === 0) {
      if (this.inCheck()) {
        return {
          over: true,
          result: this.side === WHITE ? '0-1' : '1-0',
          reason: 'checkmate',
          winner: this.side === WHITE ? 'black' : 'white',
        };
      }
      return { over: true, result: '1/2-1/2', reason: 'stalemate', winner: null };
    }
    if (this.halfmoveClock >= 100) {
      return { over: true, result: '1/2-1/2', reason: '50-move rule', winner: null };
    }
    if (this.isInsufficientMaterial()) {
      return { over: true, result: '1/2-1/2', reason: 'insufficient material', winner: null };
    }
    if (this.isRepetition(2)) {
      return { over: true, result: '1/2-1/2', reason: 'threefold repetition', winner: null };
    }
    return { over: false, result: '*', reason: null, winner: null };
  }

  parseUciMove(uci) {
    if (!uci || uci.length < 4) return 0;
    const from = algebraicToSq(uci.slice(0, 2));
    const to = algebraicToSq(uci.slice(2, 4));
    const promoChar = uci.length >= 5 ? uci[4].toLowerCase() : '';
    const promoMap = { n: KNIGHT, b: BISHOP, r: ROOK, q: QUEEN };
    const promoType = promoChar ? (promoMap[promoChar] || 0) : 0;

    const legal = this.generateLegalMoves();
    for (const m of legal) {
      if (moveFrom(m) === from && moveTo(m) === to && movePromo(m) === promoType) {
        return m;
      }
    }
    return 0;
  }

  // Format a legal move as Standard Algebraic Notation (SAN), e.g. Nf3, exd5+, O-O, e8=Q#
  moveToSan(move) {
    const flags = moveFlags(move);
    const from = moveFrom(move);
    const to = moveTo(move);
    const captured = moveCaptured(move);
    const promo = movePromo(move);
    const piece = this.squares[from];
    const type = piece & 7;

    let san = '';
    if (flags === FLAG_CASTLE_KING) {
      san = 'O-O';
    } else if (flags === FLAG_CASTLE_QUEEN) {
      san = 'O-O-O';
    } else {
      if (type === PAWN) {
        if (captured !== 0) {
          san += String.fromCharCode(97 + (from & 7)) + 'x';
        }
        san += sqToAlgebraic(to);
        if (promo !== 0) {
          san += '=' + PROMO_CHARS[promo].toUpperCase();
        }
      } else {
        san += PIECE_CHARS[type].toUpperCase();
        // Disambiguation among legal moves of same piece type to same destination
        const legal = this.generateLegalMoves();
        let needFile = false;
        let needRank = false;
        let ambiguous = false;
        for (const other of legal) {
          if (other === move) continue;
          const oFrom = moveFrom(other);
          const oTo = moveTo(other);
          if (oTo === to && this.squares[oFrom] === piece) {
            ambiguous = true;
            if ((oFrom & 7) === (from & 7)) needRank = true;
            if ((oFrom >> 4) === (from >> 4)) needFile = true;
          }
        }
        if (ambiguous) {
          if (!needFile && !needRank) {
            san += String.fromCharCode(97 + (from & 7));
          } else {
            if (needFile) san += String.fromCharCode(97 + (from & 7));
            if (needRank) san += String.fromCharCode(49 + (from >> 4));
          }
        }
        if (captured !== 0) san += 'x';
        san += sqToAlgebraic(to);
      }
    }

    // Check / Checkmate suffix
    if (this.makeMove(move)) {
      if (this.inCheck()) {
        const replies = this.generateLegalMoves();
        san += replies.length === 0 ? '#' : '+';
      }
      this.unmakeMove();
    }
    return san;
  }

  clone() {
    const copy = new Board(this.toFen());
    copy.plyIndex = this.plyIndex;
    copy.histCastling.set(this.histCastling.subarray(0, this.plyIndex));
    copy.histEp.set(this.histEp.subarray(0, this.plyIndex));
    copy.histHalfmove.set(this.histHalfmove.subarray(0, this.plyIndex));
    copy.histHashLo.set(this.histHashLo.subarray(0, this.plyIndex));
    copy.histHashHi.set(this.histHashHi.subarray(0, this.plyIndex));
    copy.histMove.set(this.histMove.subarray(0, this.plyIndex));
    return copy;
  }
}

export { moveToUci };
