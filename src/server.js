// Local HTTP + Server-Sent Events (SSE) bridge connecting the Web UI directly to Rust Ketmon 2.0.
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { Board } from './board.js';
import { START_FEN, WHITE, moveFrom, moveTo } from './constants.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, '..');
const PORT = parseInt(process.env.PORT || process.argv[2] || '3456', 10);

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.ico': 'image/x-icon',
};

function findRustBinary() {
  const exe = process.platform === 'win32' ? 'ketmon.exe' : 'ketmon';
  const uiExe = process.platform === 'win32' ? 'ketmon-ui.exe' : 'ketmon-ui';
  const candidates = [
    path.join(ROOT_DIR, 'engine-rs', 'target', 'release', uiExe),
    path.join(ROOT_DIR, 'engine-rs', 'target', 'release', exe),
    path.join(ROOT_DIR, exe),
  ];
  for (const p of candidates) {
    if (fs.existsSync(p)) return p;
  }
  throw new Error('Compiled Rust binary not found. Run `npm run build` first.');
}

// Parse standard UCI `info depth ... multipv ... score ... pv ...` lines
function parseInfoLine(line) {
  const tokens = line.split(/\s+/);
  const out = {
    depth: 0,
    seldepth: 0,
    multipv: 1,
    score: 0,
    isMate: false,
    mateIn: null,
    nodes: 0,
    nps: 0,
    timeMs: 0,
    pv: [],
  };
  for (let i = 1; i < tokens.length; i++) {
    const t = tokens[i];
    if (t === 'depth') out.depth = parseInt(tokens[++i], 10) || 0;
    else if (t === 'seldepth') out.seldepth = parseInt(tokens[++i], 10) || 0;
    else if (t === 'multipv') out.multipv = parseInt(tokens[++i], 10) || 1;
    else if (t === 'score') {
      const kind = tokens[++i];
      const val = parseInt(tokens[++i], 10) || 0;
      if (kind === 'mate') {
        out.isMate = true;
        out.mateIn = val;
        out.score = val > 0 ? 29000 - Math.abs(val) * 2 : -29000 + Math.abs(val) * 2;
      } else {
        out.score = val;
      }
    } else if (t === 'nodes') out.nodes = parseInt(tokens[++i], 10) || 0;
    else if (t === 'nps') out.nps = parseInt(tokens[++i], 10) || 0;
    else if (t === 'time') out.timeMs = parseInt(tokens[++i], 10) || 0;
    else if (t === 'pv') {
      out.pv = tokens.slice(i + 1);
      break;
    }
  }
  return out;
}

function formatPvSan(board, pvUci) {
  const clone = board.clone();
  const sans = [];
  for (const uci of pvUci.slice(0, 8)) {
    const m = clone.parseUciMove(uci);
    if (!m) break;
    sans.push(clone.moveToSan(m));
    if (!clone.makeMove(m)) break;
  }
  return sans;
}

// Persistent Rust UCI subprocess controller for the Web UI
class RustUciBridge {
  constructor() {
    this.binPath = findRustBinary();
    this.child = null;
    this.buf = '';
    this.activeJob = null;
    this.nextJob = null;
    this.spawnEngine();
  }

  spawnEngine() {
    this.child = spawn(this.binPath, [], { stdio: ['pipe', 'pipe', 'inherit'] });
    try {
      if (this.child.pid) os.setPriority(this.child.pid, os.constants.priority.PRIORITY_BELOW_NORMAL);
    } catch {
      // ignore if OS disallows
    }
    this.child.stdout.on('data', (chunk) => this.onData(chunk));
    this.child.on('exit', () => {
      this.activeJob = null;
      this.child = null;
    });
    this.send('uci');
    this.send('setoption name Hash value 64');
    this.send('isready');
  }

  send(cmd) {
    if (!this.child) this.spawnEngine();
    this.child.stdin.write(cmd + '\n');
  }

  newGame() {
    if (this.activeJob) {
      this.activeJob.cancelled = true;
      this.send('stop');
    }
    this.nextJob = null;
    this.send('ucinewgame');
  }

  startJob(job) {
    if (this.activeJob) {
      this.activeJob.cancelled = true;
      this.nextJob = job;
      this.send('stop');
    } else {
      this.launchJob(job);
    }
  }

  cancelJob(job) {
    if (this.activeJob === job) {
      job.cancelled = true;
      this.send('stop');
    } else if (this.nextJob === job) {
      this.nextJob = null;
    }
  }

  launchJob(job) {
    this.activeJob = job;
    this.nextJob = null;
    const multiPv = job.mode === 'analyze' ? job.multiPv || 3 : 1;
    this.send(`setoption name MultiPV value ${multiPv}`);

    const posCmd =
      job.fen && job.fen !== START_FEN
        ? `position fen ${job.fen}${job.moves.length ? ' moves ' + job.moves.join(' ') : ''}`
        : `position startpos${job.moves.length ? ' moves ' + job.moves.join(' ') : ''}`;
    this.send(posCmd);

    if (job.mode === 'analyze') {
      this.send(`go depth ${job.maxDepth || 22}`);
    } else {
      const parts = ['go'];
      if (job.depth) parts.push('depth', String(job.depth));
      else parts.push('movetime', String(job.movetime || 1000));
      this.send(parts.join(' '));
    }
  }

  onData(chunk) {
    this.buf += chunk.toString('utf8');
    let nl;
    while ((nl = this.buf.indexOf('\n')) !== -1) {
      const line = this.buf.slice(0, nl).trim();
      this.buf = this.buf.slice(nl + 1);
      if (!line || !this.activeJob) continue;

      const job = this.activeJob;
      if (line.startsWith('info depth ')) {
        if (!job.cancelled) job.onInfo(parseInfoLine(line));
      } else if (line.startsWith('bestmove ')) {
        const bestMoveUci = line.split(/\s+/)[1] || '0000';
        this.activeJob = null;
        if (!job.cancelled) job.onBestMove(bestMoveUci);
        if (this.nextJob) {
          const queued = this.nextJob;
          this.nextJob = null;
          this.launchJob(queued);
        }
      }
    }
  }
}

const bridge = new RustUciBridge();

function handleSseStream(req, res, parsedUrl) {
  const mode = parsedUrl.searchParams.get('mode') || 'analyze';
  const fen = parsedUrl.searchParams.get('fen') || START_FEN;
  const movesStr = (parsedUrl.searchParams.get('moves') || '').trim();
  const moves = movesStr ? movesStr.split(/\s+/).filter(Boolean) : [];
  const movetime = parseInt(parsedUrl.searchParams.get('movetime') || '1000', 10);
  const depth = parsedUrl.searchParams.get('depth') ? parseInt(parsedUrl.searchParams.get('depth'), 10) : null;
  const multiPv = parseInt(parsedUrl.searchParams.get('multipv') || '3', 10);

  const board = new Board(fen);
  for (const uci of moves) {
    const m = board.parseUciMove(uci);
    if (m) board.makeMove(m);
  }
  const sideSign = board.side === WHITE ? 1 : -1;

  res.writeHead(200, {
    'Content-Type': 'text/event-stream; charset=utf-8',
    'Cache-Control': 'no-cache, no-store',
    Connection: 'keep-alive',
  });

  const emit = (payload) => {
    if (!res.writableEnded) {
      res.write(`data: ${JSON.stringify(payload)}\n\n`);
    }
  };

  let curDepth = -1;
  let depthLines = [];

  const job = {
    mode,
    fen,
    moves,
    movetime,
    depth,
    multiPv,
    maxDepth: 22,
    cancelled: false,
    onInfo(info) {
      if (mode === 'search') {
        const pvSan = formatPvSan(board, info.pv);
        emit({
          type: 'info',
          depth: info.depth,
          seldepth: info.seldepth,
          scoreWhite: info.score * sideSign,
          isMate: info.isMate,
          mateWhite: info.mateIn != null ? info.mateIn * sideSign : null,
          nodes: info.nodes,
          nps: info.nps,
          timeMs: info.timeMs,
          pv: info.pv,
          pvSan,
        });
      } else {
        // Group MultiPV lines per depth and stream smoothly
        if (info.depth !== curDepth) {
          curDepth = info.depth;
          depthLines = [];
        }
        const uci = info.pv[0] || '';
        const mv = uci ? board.parseUciMove(uci) : 0;
        const pvSan = formatPvSan(board, info.pv);
        depthLines[info.multipv - 1] = {
          rank: info.multipv,
          uci,
          from: mv ? moveFrom(mv) : 0,
          to: mv ? moveTo(mv) : 0,
          san: pvSan[0] || uci,
          pvSan,
          scoreWhite: info.score * sideSign,
          scoreSide: info.score,
          isMate: info.isMate,
          mateWhite: info.mateIn != null ? info.mateIn * sideSign : null,
        };
        const readyLines = depthLines.filter(Boolean);
        emit({
          type: 'analysis',
          depth: info.depth,
          seldepth: info.seldepth,
          scoreWhite: readyLines[0].scoreWhite,
          isMate: readyLines[0].isMate,
          mateWhite: readyLines[0].mateWhite,
          nodes: info.nodes,
          nps: info.nps,
          timeMs: info.timeMs,
          lines: readyLines,
        });
      }
    },
    onBestMove(bestMoveUci) {
      if (mode === 'search') {
        emit({ type: 'bestmove', bestMoveUci });
      } else {
        emit({ type: 'analysis_done' });
      }
      if (!res.writableEnded) res.end();
    },
  };

  req.on('close', () => {
    bridge.cancelJob(job);
  });

  bridge.startJob(job);
}

const server = http.createServer((req, res) => {
  const parsedUrl = new URL(req.url || '/', `http://127.0.0.1:${PORT}`);
  const urlPath = parsedUrl.pathname;

  if (urlPath === '/api/stream') {
    return handleSseStream(req, res, parsedUrl);
  }
  if (urlPath === '/api/newgame' && req.method === 'POST') {
    bridge.newGame();
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end('{"ok":true}');
    return;
  }

  const relPath = urlPath === '/' ? 'web/index.html' : urlPath.replace(/^\/+/, '');
  let filePath;
  if (relPath.startsWith('src/')) filePath = path.resolve(ROOT_DIR, relPath);
  else if (relPath.startsWith('web/')) filePath = path.resolve(ROOT_DIR, relPath);
  else filePath = path.resolve(ROOT_DIR, 'web', relPath);

  if (!filePath.startsWith(ROOT_DIR)) {
    res.writeHead(403);
    res.end('Forbidden');
    return;
  }

  fs.readFile(filePath, (err, data) => {
    if (err) {
      res.writeHead(404, { 'Content-Type': 'text/plain' });
      res.end('Not found');
      return;
    }
    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, {
      'Content-Type': MIME[ext] || 'application/octet-stream',
      'Cache-Control': 'no-store',
    });
    res.end(data);
  });
});

server.listen(PORT, '127.0.0.1', () => {
  console.log(`Ketmon 2.0 (Rust-powered) Web UI running at http://127.0.0.1:${PORT}`);
});
