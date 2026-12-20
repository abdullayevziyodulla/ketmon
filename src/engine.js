import { Board } from './board.js';
import { TranspositionTable } from './tt.js';
import { Searcher } from './search.js';
import { probeBook } from './book.js';
import { START_FEN, moveToUci } from './constants.js';

export const ENGINE_NAME = 'Ketmon 1.0';
export const ENGINE_AUTHOR = 'Built from scratch in JS';

export class ChessEngine {
  constructor(hashMB = 32) {
    this.board = new Board(START_FEN);
    this.tt = new TranspositionTable(hashMB);
    this.searcher = new Searcher(this.tt);
    this.useBook = true;
  }

  newGame() {
    this.board.loadFen(START_FEN);
    this.tt.clear();
    this.searcher.clearHeuristics();
  }

  setHashSize(sizeMB) {
    this.tt.resize(sizeMB);
  }

  setUseBook(enabled) {
    this.useBook = Boolean(enabled);
  }

  setPosition(fen = START_FEN, uciMoves = []) {
    this.board.loadFen(fen);
    for (const uci of uciMoves) {
      const m = this.board.parseUciMove(uci);
      if (!m || !this.board.makeMove(m)) {
        throw new Error(`Illegal move in position command: ${uci}`);
      }
    }
  }

  search(options = {}, onInfo = null) {
    // Use instant master opening book only for live timed moves (not fixed-depth tests, MultiPV, or infinite analysis)
    const allowBook =
      this.useBook &&
      options.useBook !== false &&
      !options.infinite &&
      options.depth == null &&
      options.nodes == null &&
      (options.multiPv || 1) === 1;

    if (allowBook) {
      const bookMove = probeBook(this.board);
      if (bookMove) {
        const uci = moveToUci(bookMove);
        if (onInfo) {
          onInfo({
            depth: 0,
            seldepth: 0,
            score: 0,
            isMate: false,
            mateIn: null,
            nodes: 0,
            nps: 0,
            timeMs: 0,
            hashfull: 0,
            pv: [uci],
            book: true,
          });
        }
        return {
          bestMove: bookMove,
          bestMoveUci: uci,
          score: 0,
          depth: 0,
          nodes: 0,
          nps: 0,
          pv: [uci],
          lines: [],
          book: true,
          timeMs: 0,
        };
      }
    }

    return this.searcher.search(this.board, options, onInfo);
  }

  stop() {
    this.searcher.stop();
  }

  formatPvSan(pvUci) {
    const clone = this.board.clone();
    const sans = [];
    for (const uci of pvUci) {
      const m = clone.parseUciMove(uci);
      if (!m) break;
      sans.push(clone.moveToSan(m));
      if (!clone.makeMove(m)) break;
    }
    return sans;
  }

  getLegalMovesDetailed() {
    const legal = this.board.generateLegalMoves();
    return legal.map((m) => ({
      move: m,
      uci: moveToUci(m),
      san: this.board.moveToSan(m),
    }));
  }
}
