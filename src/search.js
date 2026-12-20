import {
  INF, MATE_SCORE, MATE_THRESHOLD, MAX_PLY, MAX_MOVES, WHITE,
  moveFrom, moveTo, moveCaptured, movePromo, moveFlags, moveToUci,
  FLAG_CASTLE_KING, FLAG_CASTLE_QUEEN,
  sqTo64,
} from './constants.js';
import { evaluate } from './eval.js';
import { see } from './see.js';
import { TT_EXACT, TT_LOWER, TT_UPPER } from './tt.js';

// MVV-LVA victim/attacker scores (indexed by pieceType 0..6)
const PIECE_ORDER_VAL = new Int16Array([0, 100, 320, 330, 500, 900, 20000]);
const HISTORY_MAX = 16384;

// Precomputed logarithmic Late Move Reduction table [depth][moveIndex]
const LMR_TABLE = Array.from({ length: 64 }, () => new Uint8Array(64));
for (let d = 1; d < 64; d++) {
  for (let m = 1; m < 64; m++) {
    LMR_TABLE[d][m] = Math.max(0, Math.floor(0.65 + (Math.log(d) * Math.log(m)) / 2.25));
  }
}

function nowMs() {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

export class Searcher {
  constructor(tt) {
    this.tt = tt;

    // Pre-allocated per-ply buffers (zero GC in search)
    this.moveBufs = Array.from({ length: MAX_PLY + 4 }, () => new Int32Array(MAX_MOVES));
    this.scoreBufs = Array.from({ length: MAX_PLY + 4 }, () => new Int32Array(MAX_MOVES));
    this.quietsBufs = Array.from({ length: MAX_PLY + 4 }, () => new Int32Array(MAX_MOVES));
    // Dedicated buffers for singular verification searches so outer ply buffers are never aliased
    this.singularMoveBufs = Array.from({ length: MAX_PLY + 4 }, () => new Int32Array(MAX_MOVES));
    this.singularScoreBufs = Array.from({ length: MAX_PLY + 4 }, () => new Int32Array(MAX_MOVES));
    this.singularQuietsBufs = Array.from({ length: MAX_PLY + 4 }, () => new Int32Array(MAX_MOVES));

    // Per-ply search context (static eval for improving flag, previous move for countermove, singular exclusion)
    this.staticEvalStack = new Int32Array(MAX_PLY + 4);
    this.moveStack = new Int32Array(MAX_PLY + 4);
    this.excludedMove = new Int32Array(MAX_PLY + 4);

    // Triangular Principal Variation table
    this.pvTable = Array.from({ length: MAX_PLY + 4 }, () => new Int32Array(MAX_PLY + 4));
    this.pvLength = new Int32Array(MAX_PLY + 4);

    // Move ordering heuristics
    this.killers = new Int32Array((MAX_PLY + 4) * 2);
    this.history = new Int32Array(2 * 64 * 64);
    this.counterMoves = new Int32Array(2 * 64 * 64);

    // Search telemetry & control state
    this.nodes = 0;
    this.seldepth = 0;
    this.stopped = false;
    this.startTime = 0;
    this.softLimit = Infinity;
    this.hardLimit = Infinity;
    this.maxNodes = Infinity;
    this.completedDepth = 0;
    this.stopFlag = null;
    this.expectedStopVal = 0;

    // MultiPV root exclusion list
    this.rootExcluded = new Int32Array(MAX_MOVES);
    this.rootExcludedCount = 0;
  }

  setStopFlag(int32Array) {
    this.stopFlag = int32Array;
  }

  stop() {
    this.stopped = true;
  }

  resetHeuristics() {
    this.killers.fill(0);
    // Decay history smoothly across searches so cross-move knowledge persists without saturating
    for (let i = 0; i < this.history.length; i++) {
      this.history[i] >>= 1;
    }
  }

  clearHeuristics() {
    this.killers.fill(0);
    this.history.fill(0);
    this.counterMoves.fill(0);
  }

  // Gravity update: smoothly clamps history into [-HISTORY_MAX, +HISTORY_MAX]
  updateHistory(idx, delta) {
    const clamped = Math.max(-HISTORY_MAX, Math.min(HISTORY_MAX, delta));
    const cur = this.history[idx];
    this.history[idx] = (cur + clamped - Math.trunc((cur * Math.abs(clamped)) / HISTORY_MAX)) | 0;
  }

  checkTime() {
    if (this.stopFlag !== null && Atomics.load(this.stopFlag, 0) !== this.expectedStopVal) {
      this.stopped = true;
      return true;
    }
    if (this.nodes >= this.maxNodes) {
      this.stopped = true;
      return true;
    }
    if (this.completedDepth >= 1 && nowMs() - this.startTime >= this.hardLimit) {
      this.stopped = true;
      return true;
    }
    return false;
  }

  scoreMoves(board, moves, scores, count, ttMove, ply, counterMove) {
    const squares = board.squares;
    const killer1 = this.killers[ply * 2];
    const killer2 = this.killers[ply * 2 + 1];
    const colorOffset = (board.side >> 3) * 4096;

    for (let i = 0; i < count; i++) {
      const m = moves[i];
      if (m === ttMove) {
        scores[i] = 2000000;
        continue;
      }
      const cap = moveCaptured(m);
      const promo = movePromo(m);
      if (cap !== 0 || promo !== 0) {
        const victimVal = cap !== 0 ? PIECE_ORDER_VAL[cap & 7] : 0;
        const attackerVal = PIECE_ORDER_VAL[squares[moveFrom(m)] & 7];
        const promoBonus = promo !== 0 ? PIECE_ORDER_VAL[promo] : 0;
        // Fast path: clearly winning captures (victim >= attacker or promo) don't need SEE for ordering
        if (promo !== 0 || victimVal >= attackerVal) {
          scores[i] = 1000000 + victimVal * 10 - attackerVal + promoBonus;
        } else {
          const seeScore = see(board, m);
          if (seeScore >= 0) {
            scores[i] = 1000000 + seeScore + victimVal * 4 - attackerVal;
          } else {
            // Sort losing captures below killers, countermove, and positive history quiet moves
            scores[i] = -100000 + seeScore;
          }
        }
      } else if (m === killer1) {
        scores[i] = 900000;
      } else if (m === killer2) {
        scores[i] = 850000;
      } else if (m === counterMove && counterMove !== 0) {
        scores[i] = 800000;
      } else {
        const histIdx = colorOffset + (sqTo64(moveFrom(m)) << 6) + sqTo64(moveTo(m));
        scores[i] = this.history[histIdx];
      }
    }
  }

  pickNextMove(moves, scores, startIdx, count) {
    let bestIdx = startIdx;
    let bestScore = scores[startIdx];
    for (let i = startIdx + 1; i < count; i++) {
      if (scores[i] > bestScore) {
        bestScore = scores[i];
        bestIdx = i;
      }
    }
    if (bestIdx !== startIdx) {
      const tmpM = moves[startIdx];
      moves[startIdx] = moves[bestIdx];
      moves[bestIdx] = tmpM;

      const tmpS = scores[startIdx];
      scores[startIdx] = scores[bestIdx];
      scores[bestIdx] = tmpS;
    }
    return moves[startIdx];
  }

  quiesce(board, alpha, beta, ply) {
    this.nodes++;
    if ((this.nodes & 2047) === 0 && this.checkTime()) return 0;

    if (ply > this.seldepth) this.seldepth = ply;
    if (ply >= MAX_PLY) return evaluate(board);

    const inCheck = board.inCheck();
    let standPat = -INF;

    if (!inCheck) {
      standPat = evaluate(board, alpha, beta);
      if (standPat >= beta) return beta;
      if (standPat > alpha) alpha = standPat;
    }

    const moves = this.moveBufs[ply];
    const scores = this.scoreBufs[ply];
    const count = board.generateMoves(moves, !inCheck);
    this.scoreMoves(board, moves, scores, count, 0, ply, 0);

    let legalCount = 0;

    for (let i = 0; i < count; i++) {
      const m = this.pickNextMove(moves, scores, i, count);

      if (!inCheck) {
        const cap = moveCaptured(m);
        const promo = movePromo(m);
        // Delta pruning
        if (promo === 0 && cap !== 0) {
          if (standPat + PIECE_ORDER_VAL[cap & 7] + 200 < alpha) {
            continue;
          }
          // SEE pruning: skip losing captures in quiescence search
          if (scores[i] < 0) {
            continue;
          }
        }
      }

      if (!board.makeMove(m)) continue;
      legalCount++;

      const score = -this.quiesce(board, -beta, -alpha, ply + 1);
      board.unmakeMove();

      if (this.stopped) return 0;
      if (score >= beta) return beta;
      if (score > alpha) alpha = score;
    }

    if (inCheck && legalCount === 0) {
      return -MATE_SCORE + ply;
    }
    return alpha;
  }

  negamax(board, depth, alpha, beta, ply, allowNull) {
    this.pvLength[ply] = ply;

    if (this.stopped) return 0;
    if ((this.nodes & 2047) === 0 && this.checkTime()) return 0;

    const isRoot = ply === 0;
    const isPv = beta - alpha > 1;

    if (!isRoot) {
      if (board.isDraw(false)) return 0;

      // Mate distance pruning
      const matingVal = MATE_SCORE - ply;
      if (matingVal < beta) {
        beta = matingVal;
        if (alpha >= matingVal) return matingVal;
      }
      const matedVal = -MATE_SCORE + ply;
      if (matedVal > alpha) {
        alpha = matedVal;
        if (beta <= matedVal) return matedVal;
      }
    }

    if (ply >= MAX_PLY) return evaluate(board);

    const inCheck = board.inCheck();

    // Check extension
    if (inCheck && depth < MAX_PLY - 4) {
      depth++;
    }

    if (depth <= 0) {
      return this.quiesce(board, alpha, beta, ply);
    }

    this.nodes++;
    if (ply > this.seldepth) this.seldepth = ply;

    // Transposition Table probe (skipped when running a singular verification search at this ply)
    const origAlpha = alpha;
    const excluded = this.excludedMove[ply];
    let ttMove = 0;
    let ttScore = -INF;
    let ttDepth = -1;
    let ttBound = 0;
    const ttIdx = excluded === 0 ? this.tt.probeIndex(board.hashLo, board.hashHi) : -1;
    if (ttIdx !== -1) {
      ttMove = this.tt.moves[ttIdx];
      ttDepth = this.tt.depths[ttIdx];
      ttBound = this.tt.getBound(ttIdx);
      ttScore = this.tt.getScore(ttIdx, ply);
      if (!isPv && !isRoot && ttDepth >= depth) {
        if (ttBound === TT_EXACT) return ttScore;
        if (ttBound === TT_LOWER && ttScore >= beta) return ttScore;
        if (ttBound === TT_UPPER && ttScore <= alpha) return ttScore;
      }
    }

    // Internal Iterative Reductions (IIR): search slightly shallower when no TT move exists
    if (!inCheck && excluded === 0 && depth >= 4 && ttMove === 0) {
      depth--;
    }

    // Static evaluation & improving flag
    let staticEval = -INF;
    let improving = false;
    if (inCheck) {
      this.staticEvalStack[ply] = -INF;
    } else {
      staticEval = evaluate(board, alpha - 350, beta + 350);
      this.staticEvalStack[ply] = staticEval;
      improving =
        ply >= 2 &&
        this.staticEvalStack[ply - 2] !== -INF &&
        staticEval > this.staticEvalStack[ply - 2];
    }

    // Pre-loop pruning (non-PV, non-check, non-singular)
    if (!inCheck && !isPv && excluded === 0) {
      // Reverse Futility Pruning (tighter when not improving)
      if (depth <= 4 && Math.abs(beta) < MATE_THRESHOLD) {
        const rfpMargin = (improving ? 75 : 95) * depth;
        if (staticEval - rfpMargin >= beta) {
          return staticEval;
        }
      }

      // Null Move Pruning
      if (
        allowNull &&
        depth >= 3 &&
        staticEval >= beta &&
        board.hasNonPawnMaterial(board.side)
      ) {
        const R = 2 + Math.floor(depth / 4) + Math.min(2, Math.floor((staticEval - beta) / 200));
        this.moveStack[ply] = 0;
        board.makeNullMove();
        const nullScore = -this.negamax(board, depth - 1 - R, -beta, -beta + 1, ply + 1, false);
        board.unmakeNullMove();
        if (this.stopped) return 0;
        if (nullScore >= beta && nullScore < MATE_THRESHOLD) {
          return beta;
        }
      }
    }

    // Countermove lookup from opponent's previous move
    let counterMove = 0;
    const prevMove = ply > 0 ? this.moveStack[ply - 1] : 0;
    if (prevMove !== 0) {
      const oppColorOff = ((board.side ^ 8) >> 3) * 4096;
      counterMove = this.counterMoves[oppColorOff + (sqTo64(moveFrom(prevMove)) << 6) + sqTo64(moveTo(prevMove))];
    }

    const moves = excluded !== 0 ? this.singularMoveBufs[ply] : this.moveBufs[ply];
    const scores = excluded !== 0 ? this.singularScoreBufs[ply] : this.scoreBufs[ply];
    const quiets = excluded !== 0 ? this.singularQuietsBufs[ply] : this.quietsBufs[ply];
    const count = board.generateMoves(moves, false);
    this.scoreMoves(board, moves, scores, count, ttMove, ply, counterMove);

    let bestScore = -INF;
    let bestMove = 0;
    let legalMoves = 0;
    let quietCount = 0;

    const futilityMargins = [0, 110, 220, 340];
    const canFutility =
      !inCheck && !isPv && depth <= 3 && Math.abs(alpha) < MATE_THRESHOLD;

    const killer1 = this.killers[ply * 2];
    const killer2 = this.killers[ply * 2 + 1];

    for (let i = 0; i < count; i++) {
      const m = this.pickNextMove(moves, scores, i, count);

      if (m === excluded) continue;

      // Skip already-selected MultiPV moves at root
      if (isRoot && this.rootExcludedCount > 0) {
        let isRootExcl = false;
        for (let e = 0; e < this.rootExcludedCount; e++) {
          if (this.rootExcluded[e] === m) {
            isRootExcl = true;
            break;
          }
        }
        if (isRootExcl) continue;
      }

      const isCapture = moveCaptured(m) !== 0;
      const isPromo = movePromo(m) !== 0;
      const isQuiet = !isCapture && !isPromo;

      // Main-search pruning for low depths (non-root, non-PV, non-check, after searching >= 1 legal move)
      if (!isRoot && !isPv && !inCheck && legalMoves > 0 && depth <= 4) {
        // Late Move Pruning (LMP) for very late quiet moves
        if (
          isQuiet &&
          depth <= 3 &&
          quietCount >= (improving ? 5 + depth * depth : 3 + depth * depth) &&
          m !== killer1 &&
          m !== killer2 &&
          m !== counterMove
        ) {
          continue;
        }
        // Main-search SEE pruning for bad captures
        if (isCapture && !isPromo && scores[i] < 0 && see(board, m) < -65 * depth) {
          continue;
        }
      }

      // Singular Extension: extend TT move by +1 ply when it is significantly better than all alternatives
      let extension = 0;
      if (
        !isRoot &&
        excluded === 0 &&
        m === ttMove &&
        depth >= 7 &&
        ply < MAX_PLY - 6 &&
        ttBound !== TT_UPPER &&
        ttDepth >= depth - 3 &&
        Math.abs(ttScore) < MATE_THRESHOLD
      ) {
        const singularBeta = Math.max(-MATE_THRESHOLD + 1, ttScore - 2 * depth);
        const singularDepth = (depth - 1) >> 1;
        this.excludedMove[ply] = m;
        const sScore = this.negamax(board, singularDepth, singularBeta - 1, singularBeta, ply, false);
        this.excludedMove[ply] = 0;
        if (this.stopped) return 0;
        if (sScore < singularBeta) {
          extension = 1;
        }
      }

      if (!board.makeMove(m)) continue;
      legalMoves++;
      this.moveStack[ply] = m;

      const givesCheck = board.inCheck();

      // Futility pruning for quiet non-checking moves
      if (
        canFutility &&
        legalMoves > 1 &&
        isQuiet &&
        !givesCheck &&
        extension === 0 &&
        staticEval + futilityMargins[depth] <= alpha
      ) {
        board.unmakeMove();
        continue;
      }

      if (isQuiet) {
        quiets[quietCount++] = m;
      }

      const nextDepth = depth - 1 + extension;
      let score;
      if (legalMoves === 1) {
        score = -this.negamax(board, nextDepth, -beta, -alpha, ply + 1, true);
      } else {
        // Logarithmic Late Move Reductions (LMR)
        let reduction = 0;
        if (
          depth >= 3 &&
          legalMoves >= 3 &&
          isQuiet &&
          !inCheck &&
          !givesCheck &&
          extension === 0 &&
          moveFlags(m) !== FLAG_CASTLE_KING &&
          moveFlags(m) !== FLAG_CASTLE_QUEEN
        ) {
          reduction = LMR_TABLE[Math.min(63, depth)][Math.min(63, legalMoves)];
          if (isPv) reduction = Math.max(0, reduction - 1);
          if (!improving) reduction++;
          if (m === killer1 || m === killer2 || m === counterMove) {
            reduction = Math.max(0, reduction - 1);
          }
          const hIdx = (board.side >> 3) * 4096 + (sqTo64(moveFrom(m)) << 6) + sqTo64(moveTo(m));
          const hVal = this.history[hIdx];
          if (hVal > 4000) reduction = Math.max(0, reduction - 1);
          else if (hVal < -4000) reduction++;

          reduction = Math.min(nextDepth - 1, Math.max(0, reduction));
        }

        // Zero-window scout search (PVS)
        score = -this.negamax(board, nextDepth - reduction, -alpha - 1, -alpha, ply + 1, true);

        // Re-search at full depth if LMR beat alpha
        if (reduction > 0 && score > alpha && !this.stopped) {
          score = -this.negamax(board, nextDepth, -alpha - 1, -alpha, ply + 1, true);
        }

        // Re-search with full window if zero-window search beat alpha inside PV window
        if (score > alpha && score < beta && !this.stopped) {
          score = -this.negamax(board, nextDepth, -beta, -alpha, ply + 1, true);
        }
      }

      board.unmakeMove();
      if (this.stopped) return 0;

      if (score > bestScore) {
        bestScore = score;
        bestMove = m;

        if (score > alpha) {
          alpha = score;

          // Update triangular PV table
          const row = this.pvTable[ply];
          const childRow = this.pvTable[ply + 1];
          const childLen = this.pvLength[ply + 1];
          row[ply] = m;
          for (let j = ply + 1; j < childLen; j++) {
            row[j] = childRow[j];
          }
          this.pvLength[ply] = childLen;

          if (alpha >= beta) {
            if (isQuiet) {
              // Update Killer moves
              const kIdx = ply * 2;
              if (this.killers[kIdx] !== m) {
                this.killers[kIdx + 1] = this.killers[kIdx];
                this.killers[kIdx] = m;
              }
              // Update Countermove
              if (prevMove !== 0) {
                const oppColorOff = ((board.side ^ 8) >> 3) * 4096;
                this.counterMoves[oppColorOff + (sqTo64(moveFrom(prevMove)) << 6) + sqTo64(moveTo(prevMove))] = m;
              }
              // History Gravity: reward cutoff move & penalize earlier quiet moves (malus)
              const colorOff = (board.side >> 3) * 4096;
              const bonus = Math.min(2000, depth * depth * 16);
              const winIdx = colorOff + (sqTo64(moveFrom(m)) << 6) + sqTo64(moveTo(m));
              this.updateHistory(winIdx, bonus);
              for (let q = 0; q < quietCount - 1; q++) {
                const qm = quiets[q];
                const qIdx = colorOff + (sqTo64(moveFrom(qm)) << 6) + sqTo64(moveTo(qm));
                this.updateHistory(qIdx, -bonus);
              }
            }
            break;
          }
        }
      }
    }

    if (legalMoves === 0) {
      if (excluded !== 0) return alpha;
      return inCheck ? -MATE_SCORE + ply : 0;
    }

    if (excluded === 0 && !(isRoot && this.rootExcludedCount > 0)) {
      let bound = TT_EXACT;
      if (bestScore <= origAlpha) bound = TT_UPPER;
      else if (bestScore >= beta) bound = TT_LOWER;

      this.tt.store(board.hashLo, board.hashHi, depth, bestScore, bound, bestMove, ply);
    }
    return bestScore;
  }

  computeTimeBudget(board, options) {
    if (options.infinite) {
      return { soft: Infinity, hard: Infinity };
    }
    if (options.movetime != null) {
      const mt = Math.max(10, options.movetime);
      return { soft: mt, hard: mt };
    }
    const myTime = board.side === WHITE ? options.wtime : options.btime;
    const myInc = (board.side === WHITE ? options.winc : options.binc) || 0;
    if (myTime != null) {
      // Emergency time-scramble guard for no-increment games (accounts for Lichess HTTP latency)
      if (myInc === 0 && myTime < 8000) {
        const panic = Math.max(15, Math.floor(myTime * 0.04));
        return { soft: panic, hard: panic * 2 };
      }
      const defaultMovesToGo = myInc === 0 ? 45 : 30;
      const movesToGo = options.movestogo ? Math.max(1, options.movestogo) : defaultMovesToGo;
      const moveNum = board.fullmoveNumber || 1;
      const phaseFactor = moveNum <= 6 ? 0.35 : moveNum <= 10 ? 0.65 : 1.0;
      const base = (myTime / movesToGo + myInc * 0.68) * phaseFactor;
      const maxFrac = myTime < 15000 ? 0.25 : 0.42;
      const hardCap = Math.max(20, Math.min(myTime - 200, myTime * maxFrac));
      const hard = Math.max(20, Math.min(hardCap, base * 2.0));
      const soft = Math.max(12, Math.min(hard * 0.72, base * 0.82));
      return { soft, hard };
    }
    if (options.depth != null || options.nodes != null) {
      return { soft: Infinity, hard: Infinity };
    }
    return { soft: 1200, hard: 2500 };
  }

  search(board, options = {}, onInfo = null) {
    this.expectedStopVal = options.expectedStopVal != null ? options.expectedStopVal : 0;
    if (this.stopFlag !== null && Atomics.load(this.stopFlag, 0) !== this.expectedStopVal) {
      return { bestMove: 0, bestMoveUci: '0000', score: 0, depth: 0, nodes: 0, nps: 0, pv: [], lines: [], timeMs: 0 };
    }

    this.tt.newSearch();
    this.resetHeuristics();
    this.moveStack.fill(0);
    this.staticEvalStack.fill(-INF);
    this.excludedMove.fill(0);

    this.nodes = 0;
    this.seldepth = 0;
    this.stopped = false;
    this.completedDepth = 0;
    this.rootExcludedCount = 0;
    this.startTime = nowMs();

    const maxDepth = Math.min(MAX_PLY - 4, options.depth || 64);
    this.maxNodes = options.nodes || Infinity;
    const budget = this.computeTimeBudget(board, options);
    this.softLimit = budget.soft;
    this.hardLimit = budget.hard;

    const legal = board.generateLegalMoves();
    if (legal.length === 0) {
      return { bestMove: 0, bestMoveUci: '0000', score: 0, depth: 0, nodes: 0, nps: 0, pv: [], lines: [], timeMs: 0 };
    }

    const multiPv = Math.max(1, Math.min(legal.length, options.multiPv || 1));

    let bestMove = legal[0];
    let bestScore = 0;
    let bestPv = [legal[0]];
    let bestLines = [];

    const singleMove = legal.length === 1 && !options.infinite && options.depth == null;
    const effectiveMaxDepth = singleMove ? Math.min(4, maxDepth) : maxDepth;

    const formatMate = (sc) => {
      const isMate = Math.abs(sc) >= MATE_THRESHOLD;
      if (!isMate) return { isMate: false, mateIn: null };
      const plies = MATE_SCORE - Math.abs(sc);
      const moves = Math.ceil(plies / 2);
      return { isMate: true, mateIn: sc > 0 ? moves : -moves };
    };

    for (let depth = 1; depth <= effectiveMaxDepth; depth++) {
      this.seldepth = 0;

      if (multiPv === 1) {
        this.rootExcludedCount = 0;
        let score;

        if (depth >= 5 && Math.abs(bestScore) < MATE_THRESHOLD) {
          let delta = 30;
          let alpha = Math.max(-INF, bestScore - delta);
          let beta = Math.min(INF, bestScore + delta);
          while (true) {
            score = this.negamax(board, depth, alpha, beta, 0, true);
            if (this.stopped) break;
            if (score <= alpha) {
              alpha = Math.max(-INF, alpha - delta);
              delta *= 2;
            } else if (score >= beta) {
              beta = Math.min(INF, beta + delta);
              delta *= 2;
            } else {
              break;
            }
            if (delta > 1000) {
              alpha = -INF;
              beta = INF;
            }
          }
        } else {
          score = this.negamax(board, depth, -INF, INF, 0, true);
        }

        if (this.stopped && this.completedDepth >= 1) {
          break;
        }

        this.completedDepth = depth;
        bestScore = score;
        const pvLen = this.pvLength[0];
        if (pvLen > 0 && this.pvTable[0][0] !== 0) {
          bestMove = this.pvTable[0][0];
          bestPv = [];
          for (let i = 0; i < pvLen; i++) {
            bestPv.push(this.pvTable[0][i]);
          }
        }

        const elapsed = Math.max(1, nowMs() - this.startTime);
        const nps = Math.round((this.nodes / elapsed) * 1000);
        const { isMate, mateIn } = formatMate(bestScore);
        const pvUci = bestPv.map(moveToUci);

        bestLines = [{
          multipv: 1,
          move: bestMove,
          uci: moveToUci(bestMove),
          score: bestScore,
          isMate,
          mateIn,
          pv: pvUci,
        }];

        if (onInfo) {
          onInfo({
            depth,
            seldepth: this.seldepth,
            score: bestScore,
            isMate,
            mateIn,
            nodes: this.nodes,
            nps,
            timeMs: Math.round(elapsed),
            hashfull: this.tt.hashfull(),
            pv: pvUci,
            lines: bestLines,
          });
        }

        if (isMate && !options.infinite && Math.abs(mateIn) * 2 <= depth) {
          break;
        }

        if (elapsed >= this.softLimit) {
          break;
        }
      } else {
        this.rootExcludedCount = 0;
        const depthLines = [];

        for (let pvIdx = 0; pvIdx < multiPv; pvIdx++) {
          const score = this.negamax(board, depth, -INF, INF, 0, true);
          if (this.stopped && this.completedDepth >= 1) {
            break;
          }

          const pvLen = this.pvLength[0];
          const mv = pvLen > 0 ? this.pvTable[0][0] : 0;
          if (!mv) break;

          const pvMoves = [];
          for (let i = 0; i < pvLen; i++) pvMoves.push(this.pvTable[0][i]);

          const { isMate, mateIn } = formatMate(score);
          depthLines.push({
            multipv: pvIdx + 1,
            move: mv,
            uci: moveToUci(mv),
            score,
            isMate,
            mateIn,
            pv: pvMoves.map(moveToUci),
          });

          this.rootExcluded[this.rootExcludedCount++] = mv;
        }

        this.rootExcludedCount = 0;
        if (this.stopped && this.completedDepth >= 1) {
          break;
        }
        if (depthLines.length === 0) break;

        depthLines.sort((a, b) => b.score - a.score);
        for (let i = 0; i < depthLines.length; i++) {
          depthLines[i].multipv = i + 1;
        }

        this.completedDepth = depth;
        bestLines = depthLines;
        bestMove = depthLines[0].move;
        bestScore = depthLines[0].score;
        bestPv = depthLines[0].pv;

        const elapsed = Math.max(1, nowMs() - this.startTime);
        const nps = Math.round((this.nodes / elapsed) * 1000);

        if (onInfo) {
          onInfo({
            depth,
            seldepth: this.seldepth,
            score: bestScore,
            isMate: depthLines[0].isMate,
            mateIn: depthLines[0].mateIn,
            nodes: this.nodes,
            nps,
            timeMs: Math.round(elapsed),
            hashfull: this.tt.hashfull(),
            pv: depthLines[0].pv,
            lines: depthLines,
          });
        }

        if (elapsed >= this.softLimit) {
          break;
        }
      }
    }

    this.rootExcludedCount = 0;
    const totalMs = Math.round(nowMs() - this.startTime);
    const finalPv = typeof bestPv[0] === 'string' ? bestPv : bestPv.map(moveToUci);
    return {
      bestMove,
      bestMoveUci: moveToUci(bestMove),
      score: bestScore,
      depth: this.completedDepth,
      nodes: this.nodes,
      nps: Math.round((this.nodes / Math.max(1, totalMs)) * 1000),
      pv: finalPv,
      lines: bestLines,
      timeMs: totalMs,
    };
  }
}
