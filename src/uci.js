import readline from 'node:readline';
import { Worker } from 'node:worker_threads';
import { ENGINE_NAME, ENGINE_AUTHOR } from './engine.js';
import { START_FEN } from './constants.js';

const stopBuffer = new SharedArrayBuffer(4);
const stopFlag = new Int32Array(stopBuffer);

const worker = new Worker(new URL('./uci-worker.js', import.meta.url), {
  workerData: { stopBuffer },
});

worker.on('message', (msg) => {
  if (msg.type === 'stdout') {
    process.stdout.write(msg.line + '\n');
  }
});

worker.on('error', (err) => {
  process.stderr.write(`Worker error: ${err.stack || err.message}\n`);
});

function parsePosition(tokens) {
  let idx = 1;
  let fen = START_FEN;
  if (tokens[idx] === 'startpos') {
    idx++;
  } else if (tokens[idx] === 'fen') {
    idx++;
    const fenParts = [];
    while (idx < tokens.length && tokens[idx] !== 'moves') {
      fenParts.push(tokens[idx++]);
    }
    fen = fenParts.join(' ');
  }
  const moves = [];
  if (tokens[idx] === 'moves') {
    idx++;
    while (idx < tokens.length) {
      moves.push(tokens[idx++]);
    }
  }
  return { fen, moves };
}

function parseGo(tokens) {
  const options = {};
  for (let i = 1; i < tokens.length; i++) {
    const t = tokens[i];
    if (t === 'infinite') options.infinite = true;
    else if (t === 'depth' && tokens[i + 1]) options.depth = parseInt(tokens[++i], 10);
    else if (t === 'movetime' && tokens[i + 1]) options.movetime = parseInt(tokens[++i], 10);
    else if (t === 'nodes' && tokens[i + 1]) options.nodes = parseInt(tokens[++i], 10);
    else if (t === 'wtime' && tokens[i + 1]) options.wtime = parseInt(tokens[++i], 10);
    else if (t === 'btime' && tokens[i + 1]) options.btime = parseInt(tokens[++i], 10);
    else if (t === 'winc' && tokens[i + 1]) options.winc = parseInt(tokens[++i], 10);
    else if (t === 'binc' && tokens[i + 1]) options.binc = parseInt(tokens[++i], 10);
    else if (t === 'movestogo' && tokens[i + 1]) options.movestogo = parseInt(tokens[++i], 10);
  }
  return options;
}

const rl = readline.createInterface({
  input: process.stdin,
  crlfDelay: Infinity,
});

rl.on('line', (raw) => {
  const line = raw.trim();
  if (!line) return;
  const tokens = line.split(/\s+/);
  const cmd = tokens[0];

  switch (cmd) {
    case 'uci':
      process.stdout.write(`id name ${ENGINE_NAME}\n`);
      process.stdout.write(`id author ${ENGINE_AUTHOR}\n`);
      process.stdout.write('option name Hash type spin default 32 min 1 max 512\n');
      process.stdout.write('option name OwnBook type check default true\n');
      process.stdout.write('uciok\n');
      break;

    case 'isready':
      worker.postMessage({ type: 'isready' });
      break;

    case 'ucinewgame':
      Atomics.store(stopFlag, 0, 1);
      worker.postMessage({ type: 'ucinewgame' });
      break;

    case 'setoption': {
      const nameIdx = tokens.indexOf('name');
      const valIdx = tokens.indexOf('value');
      if (nameIdx !== -1 && valIdx !== -1) {
        const name = tokens.slice(nameIdx + 1, valIdx).join(' ').toLowerCase();
        const value = tokens.slice(valIdx + 1).join(' ');
        worker.postMessage({ type: 'setoption', name, value });
      }
      break;
    }

    case 'position': {
      const pos = parsePosition(tokens);
      worker.postMessage({ type: 'position', fen: pos.fen, moves: pos.moves });
      break;
    }

    case 'go': {
      const options = parseGo(tokens);
      worker.postMessage({ type: 'go', options });
      break;
    }

    case 'stop':
      Atomics.store(stopFlag, 0, 1);
      break;

    case 'd':
      worker.postMessage({ type: 'debug_board' });
      break;

    case 'eval':
      worker.postMessage({ type: 'eval' });
      break;

    case 'perft':
      worker.postMessage({ type: 'perft', depth: parseInt(tokens[1], 10) || 4 });
      break;

    case 'quit':
      Atomics.store(stopFlag, 0, 1);
      worker.terminate().finally(() => process.exit(0));
      break;

    default:
      break;
  }
});

rl.on('close', () => {
  Atomics.store(stopFlag, 0, 1);
  worker.terminate().finally(() => process.exit(0));
});
