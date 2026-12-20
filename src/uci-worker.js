import { parentPort, workerData } from 'node:worker_threads';
import { ChessEngine } from './engine.js';
import { evaluate } from './eval.js';
import { START_FEN } from './constants.js';
import { perft } from '../test/perft.js';

const stopFlag = new Int32Array(workerData.stopBuffer);
const engine = new ChessEngine(32);
engine.searcher.setStopFlag(stopFlag);

function post(line) {
  parentPort.postMessage({ type: 'stdout', line });
}

parentPort.on('message', (msg) => {
  try {
    switch (msg.type) {
      case 'isready':
        post('readyok');
        break;

      case 'ucinewgame':
        engine.newGame();
        break;

      case 'setoption':
        if (msg.name === 'hash') {
          const mb = parseInt(msg.value, 10);
          if (!Number.isNaN(mb)) engine.setHashSize(mb);
        } else if (msg.name === 'ownbook') {
          engine.setUseBook(String(msg.value).toLowerCase() === 'true');
        }
        break;

      case 'position':
        engine.setPosition(msg.fen || START_FEN, msg.moves || []);
        break;

      case 'go': {
        Atomics.store(stopFlag, 0, 0);
        const res = engine.search(msg.options || {}, (info) => {
          const scoreStr = info.isMate ? `mate ${info.mateIn}` : `cp ${info.score}`;
          const pvStr = info.pv.join(' ');
          post(
            `info depth ${info.depth} seldepth ${info.seldepth} score ${scoreStr} nodes ${info.nodes} nps ${info.nps} hashfull ${info.hashfull} time ${info.timeMs} pv ${pvStr}`
          );
        });
        post(`bestmove ${res.bestMoveUci}`);
        break;
      }

      case 'debug_board':
        post(engine.board.toAscii().trimEnd());
        break;

      case 'eval':
        post(`Static eval (side to move): ${evaluate(engine.board)} cp`);
        break;

      case 'perft': {
        const depth = Math.max(1, Math.min(7, msg.depth || 4));
        const t0 = performance.now();
        const nodes = perft(engine.board, depth, false);
        const ms = Math.max(1, performance.now() - t0);
        const nps = Math.round((nodes / ms) * 1000);
        post(`perft(${depth}) = ${nodes} nodes in ${ms.toFixed(0)}ms (${nps.toLocaleString()} nps)`);
        break;
      }

      default:
        break;
    }
  } catch (err) {
    post(`info string error: ${err.message}`);
  }
});
