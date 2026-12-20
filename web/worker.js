// Browser Web Worker running Ketmon off the main UI thread.
// Supports both move-playing searches ('search') and continuous MultiPV background analysis ('analyze').
import { ChessEngine } from '../src/engine.js';
import { WHITE, moveFrom, moveTo } from '../src/constants.js';

const engine = new ChessEngine(32);
let stopFlag = null;

function isStale(searchId) {
  return stopFlag !== null && Atomics.load(stopFlag, 0) !== searchId;
}

self.onmessage = (event) => {
  const msg = event.data;
  try {
    if (msg.type === 'init') {
      if (msg.stopBuffer) {
        stopFlag = new Int32Array(msg.stopBuffer);
        engine.searcher.setStopFlag(stopFlag);
      }
      self.postMessage({ type: 'ready' });
      return;
    }

    if (msg.type === 'newgame') {
      engine.newGame();
      return;
    }

    if (msg.type === 'search') {
      if (isStale(msg.searchId)) return;
      engine.setPosition(msg.fen, msg.moves || []);
      const sideSign = engine.board.side === WHITE ? 1 : -1;

      const opts = { ...(msg.options || {}), expectedStopVal: msg.searchId, multiPv: 1 };
      const res = engine.search(opts, (info) => {
        if (isStale(msg.searchId)) return;
        const pvSan = engine.formatPvSan(info.pv.slice(0, 8));
        self.postMessage({
          type: 'info',
          searchId: msg.searchId,
          depth: info.depth,
          seldepth: info.seldepth,
          scoreWhite: info.score * sideSign,
          isMate: info.isMate,
          mateWhite: info.mateIn != null ? info.mateIn * sideSign : null,
          nodes: info.nodes,
          nps: info.nps,
          timeMs: info.timeMs,
          hashfull: info.hashfull,
          pv: info.pv,
          pvSan,
        });
      });

      if (isStale(msg.searchId)) return;
      self.postMessage({
        type: 'bestmove',
        searchId: msg.searchId,
        bestMoveUci: res.bestMoveUci,
        scoreWhite: res.score * sideSign,
        depth: res.depth,
        nodes: res.nodes,
        nps: res.nps,
        timeMs: res.timeMs,
        pv: res.pv,
      });
      return;
    }

    if (msg.type === 'analyze') {
      if (isStale(msg.searchId)) return;
      engine.setPosition(msg.fen, msg.moves || []);
      const sideSign = engine.board.side === WHITE ? 1 : -1;
      const sideToMove = engine.board.side === WHITE ? 'white' : 'black';

      const opts = {
        depth: msg.maxDepth || 22,
        infinite: true,
        multiPv: msg.multiPv || 3,
        expectedStopVal: msg.searchId,
      };

      engine.search(opts, (info) => {
        if (isStale(msg.searchId)) return;
        const formattedLines = (info.lines || []).map((line) => {
          const pvSan = engine.formatPvSan(line.pv.slice(0, 8));
          return {
            rank: line.multipv,
            uci: line.uci,
            from: moveFrom(line.move),
            to: moveTo(line.move),
            san: pvSan[0] || line.uci,
            pvSan,
            scoreWhite: line.score * sideSign,
            scoreSide: line.score,
            isMate: line.isMate,
            mateWhite: line.mateIn != null ? line.mateIn * sideSign : null,
            mateSide: line.mateIn,
          };
        });

        self.postMessage({
          type: 'analysis',
          searchId: msg.searchId,
          sideToMove,
          depth: info.depth,
          seldepth: info.seldepth,
          scoreWhite: info.score * sideSign,
          isMate: info.isMate,
          mateWhite: info.mateIn != null ? info.mateIn * sideSign : null,
          nodes: info.nodes,
          nps: info.nps,
          timeMs: info.timeMs,
          lines: formattedLines,
        });
      });

      if (!isStale(msg.searchId)) {
        self.postMessage({ type: 'analysis_done', searchId: msg.searchId });
      }
    }
  } catch (err) {
    self.postMessage({ type: 'error', searchId: msg.searchId, message: err.message });
  }
};
