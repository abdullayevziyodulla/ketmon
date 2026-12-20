import {
  EMPTY, PAWN, KNIGHT, BISHOP, ROOK, QUEEN,
  WHITE, BLACK, WP, BP, INF,
  KNIGHT_OFFSETS, BISHOP_OFFSETS, ROOK_OFFSETS,
} from './constants.js';

const LAZY_MARGIN = 240;

// Passed pawn bonus by relative rank (0..7)
const PASSED_MG = new Int16Array([0, 4, 8, 16, 30, 52, 85, 0]);
const PASSED_EG = new Int16Array([0, 8, 16, 30, 55, 95, 155, 0]);

// Center Manhattan distance for endgame mop-up
const CENTER_DIST = new Uint8Array(128);
for (let r = 0; r < 8; r++) {
  for (let f = 0; f < 8; f++) {
    const dr = Math.max(3 - r, r - 4);
    const df = Math.max(3 - f, f - 4);
    CENTER_DIST[(r << 4) | f] = dr + df;
  }
}

// Reusable scratch buffers (zero GC, zero .fill(0) for pawn attack maps via generation stamp!)
const wPawnCount = new Uint8Array(8);
const bPawnCount = new Uint8Array(8);
const wPawnMaxRank = new Int8Array(8);
const bPawnMinRank = new Int8Array(8);
const wPawnRanks = new Uint8Array(8);
const wPawnFiles = new Uint8Array(8);
const bPawnRanks = new Uint8Array(8);
const bPawnFiles = new Uint8Array(8);
const wRookFiles = new Uint8Array(10);
const bRookFiles = new Uint8Array(10);

const wPawnAtkStamp = new Uint32Array(128);
const bPawnAtkStamp = new Uint32Array(128);
let atkStamp = 1;

function inKingZone(t, kRank, kFile) {
  const dr = (t >> 4) - kRank;
  const df = (t & 7) - kFile;
  return dr >= -1 && dr <= 1 && df >= -1 && df <= 1;
}

export function evaluate(board, alpha = -INF, beta = INF) {
  // === PASS 1 (O(1) — ZERO LOOPS!): Incremental Material + PeSTO + Bishop Pair ===
  let mg = board.mgScore;
  let eg = board.egScore;
  if (board.bishopCount[0] >= 2) { mg += 28; eg += 45; }
  if (board.bishopCount[1] >= 2) { mg -= 28; eg -= 45; }

  const mgPhase = board.gamePhase > 24 ? 24 : board.gamePhase;
  const egPhase = 24 - mgPhase;

  if (mgPhase > 6 && (alpha > -INF + 500 || beta < INF - 500)) {
    const fastTapered = ((mg * mgPhase + eg * egPhase) / 24) | 0;
    const lazyScore = (board.side === WHITE ? fastTapered : -fastTapered) + 12;
    if (lazyScore - LAZY_MARGIN >= beta || lazyScore + LAZY_MARGIN <= alpha) {
      return lazyScore;
    }
  }

  // === PASS 2: Pawn Attack Maps + Pawn-Safe Mobility + King Safety + Pawn Structure ===
  const squares = board.squares;
  const wList = board.pieceList[0];
  const wLen = board.pieceCount[0];
  const bList = board.pieceList[1];
  const bLen = board.pieceCount[1];

  const wkSq = board.kingSq[0];
  const bkSq = board.kingSq[1];
  const wkRank = wkSq >> 4;
  const wkFile = wkSq & 7;
  const bkRank = bkSq >> 4;
  const bkFile = bkSq & 7;

  // Advance generation stamp (handle rare uint32 wrap cleanly)
  atkStamp = (atkStamp + 1) >>> 0;
  if (atkStamp === 0) {
    wPawnAtkStamp.fill(0);
    bPawnAtkStamp.fill(0);
    atkStamp = 1;
  }
  const stamp = atkStamp;

  wPawnCount.fill(0);
  bPawnCount.fill(0);
  wPawnMaxRank.fill(-1);
  bPawnMinRank.fill(8);

  let wNumPawns = 0;
  let bNumPawns = 0;

  // Quick pawn pre-pass so piece mobility can exclude enemy-pawn-controlled squares
  for (let i = 0; i < wLen; i++) {
    const sq = wList[i];
    if ((squares[sq] & 7) === PAWN) {
      const f = sq & 7;
      const r = sq >> 4;
      wPawnCount[f]++;
      if (r > wPawnMaxRank[f]) wPawnMaxRank[f] = r;
      if (wNumPawns < 8) {
        wPawnFiles[wNumPawns] = f;
        wPawnRanks[wNumPawns] = r;
        wNumPawns++;
      }
      const a1 = sq + 15;
      if ((a1 & 0x88) === 0) wPawnAtkStamp[a1] = stamp;
      const a2 = sq + 17;
      if ((a2 & 0x88) === 0) wPawnAtkStamp[a2] = stamp;
    }
  }

  for (let i = 0; i < bLen; i++) {
    const sq = bList[i];
    if ((squares[sq] & 7) === PAWN) {
      const f = sq & 7;
      const r = sq >> 4;
      bPawnCount[f]++;
      if (r < bPawnMinRank[f]) bPawnMinRank[f] = r;
      if (bNumPawns < 8) {
        bPawnFiles[bNumPawns] = f;
        bPawnRanks[bNumPawns] = r;
        bNumPawns++;
      }
      const a1 = sq - 15;
      if ((a1 & 0x88) === 0) bPawnAtkStamp[a1] = stamp;
      const a2 = sq - 17;
      if ((a2 & 0x88) === 0) bPawnAtkStamp[a2] = stamp;
    }
  }

  let wNumRooks = 0;
  let bNumRooks = 0;
  let wKingAttackCount = 0;
  let wKingAttackWeight = 0;
  let bKingAttackCount = 0;
  let bKingAttackWeight = 0;

  // White non-pawn pieces: pawn-safe mobility, outposts, 7th-rank rooks, king zone attacks
  for (let i = 0; i < wLen; i++) {
    const sq = wList[i];
    const type = squares[sq] & 7;
    if (type === PAWN || type === 6) continue;

    if (type === KNIGHT) {
      let mob = 0;
      let attacksKing = false;
      for (let d = 0; d < 8; d++) {
        const t = sq + KNIGHT_OFFSETS[d];
        if ((t & 0x88) !== 0) continue;
        const p = squares[t];
        if (p === EMPTY || (p & 8) === BLACK) {
          if (bPawnAtkStamp[t] !== stamp) mob++;
          if (!attacksKing && inKingZone(t, bkRank, bkFile)) attacksKing = true;
        }
      }
      mg += (mob - 4) * 4;
      eg += (mob - 4) * 4;
      if (attacksKing) { wKingAttackCount++; wKingAttackWeight += 2; }
      const r = sq >> 4;
      if (r >= 3 && r <= 5 && wPawnAtkStamp[sq] === stamp && bPawnAtkStamp[sq] !== stamp) {
        mg += 18;
        eg += 10;
      }
    } else if (type === BISHOP) {
      let mob = 0;
      let attacksKing = false;
      for (let d = 0; d < 4; d++) {
        const off = BISHOP_OFFSETS[d];
        let t = sq + off;
        while ((t & 0x88) === 0) {
          const p = squares[t];
          if (p === EMPTY) {
            if (bPawnAtkStamp[t] !== stamp) mob++;
            if (!attacksKing && inKingZone(t, bkRank, bkFile)) attacksKing = true;
          } else {
            if ((p & 8) === BLACK) {
              mob++;
              if (!attacksKing && inKingZone(t, bkRank, bkFile)) attacksKing = true;
            }
            break;
          }
          t += off;
        }
      }
      mg += (mob - 6) * 4;
      eg += (mob - 6) * 4;
      if (attacksKing) { wKingAttackCount++; wKingAttackWeight += 2; }
    } else if (type === ROOK) {
      const f = sq & 7;
      const r = sq >> 4;
      if (wNumRooks < 10) wRookFiles[wNumRooks++] = f;
      if (r === 6 && bkRank === 7) { mg += 18; eg += 28; }
      let mob = 0;
      let attacksKing = false;
      for (let d = 0; d < 4; d++) {
        const off = ROOK_OFFSETS[d];
        let t = sq + off;
        while ((t & 0x88) === 0) {
          const p = squares[t];
          if (p === EMPTY) {
            if (bPawnAtkStamp[t] !== stamp) mob++;
            if (!attacksKing && inKingZone(t, bkRank, bkFile)) attacksKing = true;
          } else {
            if ((p & 8) === BLACK) {
              mob++;
              if (!attacksKing && inKingZone(t, bkRank, bkFile)) attacksKing = true;
            }
            break;
          }
          t += off;
        }
      }
      mg += (mob - 7) * 2;
      eg += (mob - 7) * 3;
      if (attacksKing) { wKingAttackCount++; wKingAttackWeight += 3; }
    } else if (type === QUEEN) {
      let attacksKing = false;
      for (let d = 0; d < 4 && !attacksKing; d++) {
        const off = BISHOP_OFFSETS[d];
        let t = sq + off;
        while ((t & 0x88) === 0) {
          if (inKingZone(t, bkRank, bkFile)) { attacksKing = true; break; }
          if (squares[t] !== EMPTY) break;
          t += off;
        }
      }
      for (let d = 0; d < 4 && !attacksKing; d++) {
        const off = ROOK_OFFSETS[d];
        let t = sq + off;
        while ((t & 0x88) === 0) {
          if (inKingZone(t, bkRank, bkFile)) { attacksKing = true; break; }
          if (squares[t] !== EMPTY) break;
          t += off;
        }
      }
      if (attacksKing) { wKingAttackCount++; wKingAttackWeight += 5; }
    }
  }

  // Black non-pawn pieces
  for (let i = 0; i < bLen; i++) {
    const sq = bList[i];
    const type = squares[sq] & 7;
    if (type === PAWN || type === 6) continue;

    if (type === KNIGHT) {
      let mob = 0;
      let attacksKing = false;
      for (let d = 0; d < 8; d++) {
        const t = sq + KNIGHT_OFFSETS[d];
        if ((t & 0x88) !== 0) continue;
        const p = squares[t];
        if (p === EMPTY || (p & 8) === WHITE) {
          if (wPawnAtkStamp[t] !== stamp) mob++;
          if (!attacksKing && inKingZone(t, wkRank, wkFile)) attacksKing = true;
        }
      }
      mg -= (mob - 4) * 4;
      eg -= (mob - 4) * 4;
      if (attacksKing) { bKingAttackCount++; bKingAttackWeight += 2; }
      const r = sq >> 4;
      if (r >= 2 && r <= 4 && bPawnAtkStamp[sq] === stamp && wPawnAtkStamp[sq] !== stamp) {
        mg -= 18;
        eg -= 10;
      }
    } else if (type === BISHOP) {
      let mob = 0;
      let attacksKing = false;
      for (let d = 0; d < 4; d++) {
        const off = BISHOP_OFFSETS[d];
        let t = sq + off;
        while ((t & 0x88) === 0) {
          const p = squares[t];
          if (p === EMPTY) {
            if (wPawnAtkStamp[t] !== stamp) mob++;
            if (!attacksKing && inKingZone(t, wkRank, wkFile)) attacksKing = true;
          } else {
            if ((p & 8) === WHITE) {
              mob++;
              if (!attacksKing && inKingZone(t, wkRank, wkFile)) attacksKing = true;
            }
            break;
          }
          t += off;
        }
      }
      mg -= (mob - 6) * 4;
      eg -= (mob - 6) * 4;
      if (attacksKing) { bKingAttackCount++; bKingAttackWeight += 2; }
    } else if (type === ROOK) {
      const f = sq & 7;
      const r = sq >> 4;
      if (bNumRooks < 10) bRookFiles[bNumRooks++] = f;
      if (r === 1 && wkRank === 0) { mg -= 18; eg -= 28; }
      let mob = 0;
      let attacksKing = false;
      for (let d = 0; d < 4; d++) {
        const off = ROOK_OFFSETS[d];
        let t = sq + off;
        while ((t & 0x88) === 0) {
          const p = squares[t];
          if (p === EMPTY) {
            if (wPawnAtkStamp[t] !== stamp) mob++;
            if (!attacksKing && inKingZone(t, wkRank, wkFile)) attacksKing = true;
          } else {
            if ((p & 8) === WHITE) {
              mob++;
              if (!attacksKing && inKingZone(t, wkRank, wkFile)) attacksKing = true;
            }
            break;
          }
          t += off;
        }
      }
      mg -= (mob - 7) * 2;
      eg -= (mob - 7) * 3;
      if (attacksKing) { bKingAttackCount++; bKingAttackWeight += 3; }
    } else if (type === QUEEN) {
      let attacksKing = false;
      for (let d = 0; d < 4 && !attacksKing; d++) {
        const off = BISHOP_OFFSETS[d];
        let t = sq + off;
        while ((t & 0x88) === 0) {
          if (inKingZone(t, wkRank, wkFile)) { attacksKing = true; break; }
          if (squares[t] !== EMPTY) break;
          t += off;
        }
      }
      for (let d = 0; d < 4 && !attacksKing; d++) {
        const off = ROOK_OFFSETS[d];
        let t = sq + off;
        while ((t & 0x88) === 0) {
          if (inKingZone(t, wkRank, wkFile)) { attacksKing = true; break; }
          if (squares[t] !== EMPTY) break;
          t += off;
        }
      }
      if (attacksKing) { bKingAttackCount++; bKingAttackWeight += 5; }
    }
  }

  // Coordinated King Safety
  if (wKingAttackCount >= 2) {
    mg += Math.min(240, (wKingAttackWeight * wKingAttackWeight * 3) >> 2);
  }
  if (bKingAttackCount >= 2) {
    mg -= Math.min(240, (bKingAttackWeight * bKingAttackWeight * 3) >> 2);
  }

  // Doubled & isolated pawns
  for (let f = 0; f < 8; f++) {
    const wc = wPawnCount[f];
    if (wc > 0) {
      if (wc > 1) {
        const extra = wc - 1;
        mg -= 10 * extra;
        eg -= 16 * extra;
      }
      const left = f > 0 ? wPawnCount[f - 1] : 0;
      const right = f < 7 ? wPawnCount[f + 1] : 0;
      if (left === 0 && right === 0) { mg -= 10; eg -= 14; }
    }
    const bc = bPawnCount[f];
    if (bc > 0) {
      if (bc > 1) {
        const extra = bc - 1;
        mg += 10 * extra;
        eg += 16 * extra;
      }
      const left = f > 0 ? bPawnCount[f - 1] : 0;
      const right = f < 7 ? bPawnCount[f + 1] : 0;
      if (left === 0 && right === 0) { mg += 10; eg += 14; }
    }
  }

  // Passed pawns (+ protected passed pawn bonus)
  for (let i = 0; i < wNumPawns; i++) {
    const f = wPawnFiles[i];
    const r = wPawnRanks[i];
    const blocked =
      (bPawnCount[f] > 0 && bPawnMinRank[f] > r) ||
      (f > 0 && bPawnCount[f - 1] > 0 && bPawnMinRank[f - 1] > r) ||
      (f < 7 && bPawnCount[f + 1] > 0 && bPawnMinRank[f + 1] > r);
    if (!blocked && wPawnMaxRank[f] === r) {
      mg += PASSED_MG[r];
      eg += PASSED_EG[r];
      if (wPawnAtkStamp[(r << 4) | f] === stamp) { mg += 8; eg += 18; }
    }
  }
  for (let i = 0; i < bNumPawns; i++) {
    const f = bPawnFiles[i];
    const r = bPawnRanks[i];
    const blocked =
      (wPawnCount[f] > 0 && wPawnMaxRank[f] < r) ||
      (f > 0 && wPawnCount[f - 1] > 0 && wPawnMaxRank[f - 1] < r) ||
      (f < 7 && wPawnCount[f + 1] > 0 && wPawnMaxRank[f + 1] < r);
    if (!blocked && bPawnMinRank[f] === r) {
      const relRank = 7 - r;
      mg -= PASSED_MG[relRank];
      eg -= PASSED_EG[relRank];
      if (bPawnAtkStamp[(r << 4) | f] === stamp) { mg -= 8; eg -= 18; }
    }
  }

  // Rooks on open / semi-open files
  for (let i = 0; i < wNumRooks; i++) {
    const f = wRookFiles[i];
    if (wPawnCount[f] === 0) {
      if (bPawnCount[f] === 0) { mg += 20; eg += 12; }
      else { mg += 10; eg += 6; }
    }
  }
  for (let i = 0; i < bNumRooks; i++) {
    const f = bRookFiles[i];
    if (bPawnCount[f] === 0) {
      if (wPawnCount[f] === 0) { mg -= 20; eg -= 12; }
      else { mg -= 10; eg -= 6; }
    }
  }

  // Middlegame king pawn shield
  if (wkRank <= 1 && (wkFile <= 2 || wkFile >= 5)) {
    const fStart = wkFile > 0 ? wkFile - 1 : 0;
    const fEnd = wkFile < 7 ? wkFile + 1 : 7;
    for (let f = fStart; f <= fEnd; f++) {
      if (squares[((wkRank + 1) << 4) | f] === WP) mg += 12;
      else if (wkRank === 0 && squares[(2 << 4) | f] === WP) mg += 6;
      else if (wPawnCount[f] === 0) mg -= 14;
    }
  }
  if (bkRank >= 6 && (bkFile <= 2 || bkFile >= 5)) {
    const fStart = bkFile > 0 ? bkFile - 1 : 0;
    const fEnd = bkFile < 7 ? bkFile + 1 : 7;
    for (let f = fStart; f <= fEnd; f++) {
      if (squares[((bkRank - 1) << 4) | f] === BP) mg -= 12;
      else if (bkRank === 7 && squares[(5 << 4) | f] === BP) mg -= 6;
      else if (bPawnCount[f] === 0) mg += 14;
    }
  }

  let score = ((mg * mgPhase + eg * egPhase) / 24) | 0;

  // Endgame mop-up bonus
  if (mgPhase <= 6) {
    if (score > 250 && bLen <= 2) {
      const kDist = Math.abs(wkRank - bkRank) + Math.abs(wkFile - bkFile);
      score += CENTER_DIST[bkSq] * 12 + (14 - kDist) * 5;
    } else if (score < -250 && wLen <= 2) {
      const kDist = Math.abs(wkRank - bkRank) + Math.abs(wkFile - bkFile);
      score -= CENTER_DIST[wkSq] * 12 + (14 - kDist) * 5;
    }
  }

  // 50-move progress damping: encourages winning side to push pawns / trade instead of shuffling
  if (board.halfmoveClock >= 14 && board.halfmoveClock < 100) {
    score = ((score * (100 - board.halfmoveClock)) / 100) | 0;
  }

  return (board.side === WHITE ? score : -score) + 12;
}
