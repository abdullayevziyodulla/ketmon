import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { START_FEN } from './constants.js';
import { Board } from './board.js';

// Keep Node.js controller at NORMAL priority so Lichess network I/O and move POSTs are never starved.
// Only the heavy multi-threaded engine child process runs at Below-Normal priority.

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, '..');
const API_BASE = 'https://lichess.org';

// Load .env if present (without external deps)
function loadDotEnv() {
  const envPath = path.join(ROOT_DIR, '.env');
  if (!fs.existsSync(envPath)) return;
  const lines = fs.readFileSync(envPath, 'utf8').split(/\r?\n/);
  for (const raw of lines) {
    const line = raw.trim();
    if (!line || line.startsWith('#')) continue;
    const eq = line.indexOf('=');
    if (eq === -1) continue;
    const key = line.slice(0, eq).trim();
    const val = line.slice(eq + 1).trim().replace(/^["']|["']$/g, '');
    if (key && !process.env[key]) process.env[key] = val;
  }
}

loadDotEnv();

const TOKEN = process.env.LICHESS_TOKEN;
const args = process.argv.slice(2);
const CMD_UPGRADE = args.includes('--upgrade');
const CMD_BULLET_ALL = args.includes('--bullet-all');
const CMD_BULLET_ZERO = args.includes('--bullet0');
const CMD_BULLET = args.includes('--bullet') || CMD_BULLET_ZERO || CMD_BULLET_ALL;
const CMD_RAPID = args.includes('--rapid');
const CMD_BLITZ = args.includes('--blitz') || (args.includes('--matchmake') && !CMD_BULLET && !CMD_RAPID);
const CMD_MATCHMAKE = args.includes('--matchmake') || CMD_BULLET || CMD_RAPID || CMD_BLITZ;
const CHALLENGE_IDX = args.indexOf('--challenge');
const CHALLENGE_TARGET = CHALLENGE_IDX !== -1 ? args[CHALLENGE_IDX + 1] : null;
const GAMES_IDX = args.indexOf('--games');
const MAX_CONCURRENT_GAMES = GAMES_IDX !== -1 ? Math.max(1, Math.min(4, parseInt(args[GAMES_IDX + 1], 10) || 2)) : 2;
const BLITZ_GOAL_IDX = args.indexOf('--blitz-goal');
const BLITZ_GOAL_RATING = BLITZ_GOAL_IDX !== -1 ? parseInt(args[BLITZ_GOAL_IDX + 1], 10) || 0 : 0;
const CASUAL_MODE = args.includes('--casual');
const AUTO_REMATCH = !args.includes('--no-rematch');

const MOVE_OVERHEAD_MS = Math.max(
  60,
  parseInt(process.env.KETMON_OVERHEAD_MS || '', 10) || (CMD_BULLET ? 420 : 600)
);
const ENGINE_HASH_MB = Math.max(16, Math.min(4096, parseInt(process.env.KETMON_HASH_MB || '', 10) || 64));
const ENGINE_THREADS = Math.max(1, Math.min(64, parseInt(process.env.KETMON_THREADS || '', 10) || 1));
const ENV_MIN_BOT_RATING = parseInt(process.env.KETMON_MIN_BOT_RATING || '', 10);
const MIN_BOT_RATING = Number.isFinite(ENV_MIN_BOT_RATING) ? Math.max(0, ENV_MIN_BOT_RATING) : 2400;
const ENV_MAX_BOT_RATING = parseInt(process.env.KETMON_MAX_BOT_RATING || '', 10);
const MAX_OUTGOING_BOT_RATING = Number.isFinite(ENV_MAX_BOT_RATING) && ENV_MAX_BOT_RATING > 0 ? ENV_MAX_BOT_RATING : 2699;
const ALLOWED_SPEEDS = (() => {
  if (!CMD_MATCHMAKE) return new Set(['ultraBullet', 'bullet', 'blitz', 'rapid', 'classical']);
  const s = new Set();
  if (CMD_BULLET) {
    s.add('bullet');
    if (CMD_BULLET_ALL) s.add('ultraBullet');
  }
  if (CMD_BLITZ) s.add('blitz');
  if (CMD_RAPID) s.add('rapid');
  return s.size > 0 ? s : new Set(['ultraBullet', 'bullet', 'blitz', 'rapid', 'classical']);
})();

if (!TOKEN) {
  console.error('\nMissing LICHESS_TOKEN!');
  console.error('1. Create a fresh Lichess account (0 games played).');
  console.error('2. Generate a Personal API Token with `bot:play`, `challenge:read`, `challenge:write` scopes at:');
  console.error('   https://lichess.org/account/oauth/token/create?scopes[]=bot:play&scopes[]=challenge:read&scopes[]=challenge:write&description=Ketmon');
  console.error('3. Save it in chess-engine/.env as:  LICHESS_TOKEN=lip_your_token_here');
  console.error('   (or set $env:LICHESS_TOKEN="lip_..." in PowerShell)\n');
  process.exit(1);
}

const AUTH_HEADERS = {
  Authorization: `Bearer ${TOKEN}`,
};

async function apiFetch(endpoint, options = {}) {
  const { stream, timeoutMs = 15_000, ...rest } = options;
  const signal = rest.signal || (!stream ? AbortSignal.timeout(timeoutMs) : undefined);
  const res = await fetch(`${API_BASE}${endpoint}`, {
    ...rest,
    signal,
    headers: {
      ...AUTH_HEADERS,
      ...(rest.headers || {}),
    },
  });
  return res;
}

async function probeSyzygyTablebase(fen) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 1400);
  try {
    const url = `https://tablebase.lichess.ovh/standard?fen=${encodeURIComponent(fen)}`;
    const res = await fetch(url, { signal: controller.signal });
    if (!res.ok) return null;
    const data = await res.json();
    if (!data || !Array.isArray(data.moves) || data.moves.length === 0) return null;
    // Lichess tablebase API returns moves sorted from best to worst (optimal WDL + DTZ)
    const best = data.moves[0];
    return { uci: best.uci, category: data.category || 'tb', dtm: best.dtm, dtz: best.dtz };
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

async function readNdjsonStream(response, onJson, signal, idleTimeoutMs = 0) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  try {
    while (true) {
      if (signal?.aborted) break;
      let timer;
      const readPromise = reader.read();
      const { value, done } = idleTimeoutMs > 0
        ? await Promise.race([
            readPromise,
            new Promise((_, reject) => {
              timer = setTimeout(() => {
                reader.cancel().catch(() => {});
                reject(new Error(`Stream idle timeout (${Math.round(idleTimeoutMs / 1000)}s)`));
              }, idleTimeoutMs);
            }),
          ])
        : await readPromise;
      if (timer) clearTimeout(timer);
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buffer.indexOf('\n')) !== -1) {
        const line = buffer.slice(0, nl).trim();
        buffer = buffer.slice(nl + 1);
        if (!line) continue; // Ignore Lichess 7-second keep-alive newlines
        try {
          await onJson(JSON.parse(line));
        } catch (err) {
          console.error('[NDJSON parse/handler error]', err.message);
        }
      }
    }
  } finally {
    reader.releaseLock();
  }
}

// Detect compiled Rust Ketmon 2.0 binary (falls back to JS worker if not built)
function findNativeBinary() {
  const exeName = process.platform === 'win32' ? 'ketmon.exe' : 'ketmon';
  const candidates = [
    path.join(ROOT_DIR, 'engine-rs', 'target', 'release', exeName),
    path.join(ROOT_DIR, exeName),
  ];
  for (const p of candidates) {
    if (fs.existsSync(p)) return p;
  }
  return null;
}

// Persistent dedicated search engine runner (prefers native Rust UCI binary, falls back to JS worker)
function createEngineRunner() {
  const nativeBin = findNativeBinary();
  if (nativeBin) {
    console.log(`[Engine] Using native Rust binary: ${nativeBin}`);
    const child = spawn(nativeBin, [], { stdio: ['pipe', 'pipe', 'inherit'] });
    try {
      if (child.pid) os.setPriority(child.pid, os.constants.priority.PRIORITY_BELOW_NORMAL);
    } catch {
      // ignore if OS disallows setting child priority
    }

    let pendingResolve = null;
    let lastInfo = '';
    let buf = '';
    let queue = Promise.resolve();

    child.stdout.on('data', (chunk) => {
      buf += chunk.toString('utf8');
      let nl;
      while ((nl = buf.indexOf('\n')) !== -1) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line) continue;
        if (line.startsWith('info depth ')) {
          lastInfo = line;
        } else if (line.startsWith('bestmove ')) {
          const move = line.split(/\s+/)[1];
          const r = pendingResolve;
          pendingResolve = null;
          if (r) r({ move, info: lastInfo });
        }
      }
    });

    const send = (cmd) => child.stdin.write(cmd + '\n');
    send('uci');
    send(`setoption name Hash value ${ENGINE_HASH_MB}`);
    send(`setoption name Threads value ${ENGINE_THREADS}`);
    send('isready');

    return {
      newGame() {
        queue = queue.then(() => {
          send('ucinewgame');
          send('isready');
        });
      },
      findBestMove(fen, moves, options) {
        const run = () =>
          new Promise((resolve) => {
            lastInfo = '';
            const posCmd =
              fen && fen !== START_FEN
                ? `position fen ${fen}${moves.length ? ' moves ' + moves.join(' ') : ''}`
                : `position startpos${moves.length ? ' moves ' + moves.join(' ') : ''}`;
            send(posCmd);
            const parts = ['go'];
            if (options.wtime != null) parts.push('wtime', String(Math.round(options.wtime)));
            if (options.btime != null) parts.push('btime', String(Math.round(options.btime)));
            if (options.winc != null) parts.push('winc', String(Math.round(options.winc)));
            if (options.binc != null) parts.push('binc', String(Math.round(options.binc)));
            if (options.movetime != null) parts.push('movetime', String(Math.round(options.movetime)));
            if (options.depth != null) parts.push('depth', String(options.depth));
            pendingResolve = resolve;
            send(parts.join(' '));
          });
        const next = queue.then(run, run);
        queue = next.then(() => {}, () => {});
        return next;
      },
      stop() {
        send('stop');
      },
      terminate() {
        send('quit');
        setTimeout(() => child.kill(), 300);
        return Promise.resolve();
      },
    };
  }

  throw new Error('Compiled Rust binary not found. Run `npm run build` inside chess-engine/ first.');
}

async function getAccount() {
  const res = await apiFetch('/api/account');
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`Failed to fetch account (${res.status}): ${txt}`);
  }
  return res.json();
}

function formatRatings(account) {
  const p = account.perfs || {};
  const fmt = (k) => (p[k] ? `${k}:${p[k].rating}${p[k].prov ? '?' : ''}(${p[k].games}g)` : `${k}:—`);
  return [fmt('bullet'), fmt('blitz'), fmt('rapid'), fmt('classical')].join(' | ');
}

async function upgradeToBot() {
  const acc = await getAccount();
  console.log(`Authenticated as: ${acc.username} (title: ${acc.title || 'none'})`);
  if (acc.title === 'BOT') {
    console.log('This account is ALREADY a Lichess BOT account! You can run `npm run lichess` now.');
    return;
  }
  console.log('Upgrading account to permanent Lichess BOT account...');
  const res = await apiFetch('/api/bot/account/upgrade', { method: 'POST' });
  const body = await res.text();
  if (!res.ok) {
    console.error(`Upgrade failed (${res.status}): ${body}`);
    console.error('Reminder: Lichess only upgrades accounts that have 0 games played.');
    process.exit(1);
  }
  console.log('SUCCESS! Your account is now an official Lichess BOT account.');
  console.log('Run `npm run lichess` to go online, or `npm run lichess:matchmake` to auto-play other bots.');
}

async function sendChallenge(username, rated = !CASUAL_MODE, limitSec = 180, incSec = 2, myUsername = '') {
  const body = new URLSearchParams({
    rated: String(rated),
    'clock.limit': String(limitSec),
    'clock.increment': String(incSec),
    variant: 'standard',
  });
  const res = await apiFetch(`/api/challenge/${encodeURIComponent(username)}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
    body,
  });
  if (!res.ok) {
    const txt = await res.text();
    const retryAfter = res.headers.get('retry-after');
    console.log(
      `[Matchmake] Challenge to ${username} declined/failed (${res.status}${retryAfter ? `, retry-after=${retryAfter}s` : ''}): ${txt.slice(0, 180)}`
    );

    // Parse Lichess's exact "please wait until <ISO>" timestamp (100 bot-vs-bot games / 24h cap)
    const isoMatch = txt.match(/(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z)/);
    const resetMs = isoMatch ? Date.parse(isoMatch[1]) : NaN;
    const lower = txt.toLowerCase();
    const targetLower = username.toLowerCase();
    const myLower = myUsername.toLowerCase();

    if (Number.isFinite(resetMs) && resetMs > Date.now()) {
      const isOpponentCap = lower.includes(`${targetLower} played`) || lower.includes(`to challenge them`);
      const isMyCap =
        !isOpponentCap ||
        lower.includes('you played') ||
        (myLower && lower.includes(`${myLower} played`));
      if (isMyCap) {
        return { kind: 'SELF_DAILY_LIMIT', untilMs: resetMs + 30_000 };
      }
      return { kind: 'OPPONENT_DAILY_LIMIT', untilMs: resetMs + 30_000 };
    }

    if (res.status === 429) {
      const waitSec = retryAfter ? Math.max(60, parseInt(retryAfter, 10) || 900) : 900;
      return { kind: 'RATE_LIMITED', waitSec };
    }
    if (lower.includes('played 100 games') && !lower.includes(targetLower)) {
      return { kind: 'SELF_DAILY_LIMIT', untilMs: Date.now() + 60 * 60 * 1000 };
    }
    return null;
  }
  const data = await res.json().catch(() => ({}));
  const challengeId = data.challenge?.id || data.id || null;
  console.log(`[Matchmake] Challenged ${username} (${limitSec / 60}+${incSec} ${rated ? 'rated' : 'casual'})`);
  return { kind: 'OK', id: challengeId || 'ok' };
}

async function cancelChallenge(challengeId) {
  if (!challengeId || challengeId === 'ok') return;
  try {
    await apiFetch(`/api/challenge/${challengeId}/cancel`, { method: 'POST' });
  } catch {
    // ignore if already accepted/declined
  }
}

async function fetchOnlineBots(limit = 150) {
  const res = await apiFetch(`/api/bot/online?nb=${limit}`);
  if (!res.ok) return [];
  const bots = [];
  await readNdjsonStream(res, (bot) => bots.push(bot));
  return bots;
}

async function fetchBusyBotIds(ids) {
  const busy = new Set();
  if (!ids.length) return busy;
  // Batch in chunks of 100 per Lichess API limit
  for (let i = 0; i < ids.length; i += 100) {
    const chunk = ids.slice(i, i + 100);
    const res = await apiFetch(`/api/users/status?ids=${encodeURIComponent(chunk.join(','))}`);
    if (!res.ok) continue;
    const list = await res.json().catch(() => []);
    for (const u of list) {
      if (u.playing) busy.add(u.id.toLowerCase());
    }
  }
  return busy;
}

async function runBot() {
  let account = await getAccount();
  const myId = account.id.toLowerCase();

  console.log(`\n=== Ketmon Lichess BOT ===`);
  console.log(`Account : ${account.username} (${account.title || 'NOT A BOT'})`);
  console.log(`Ratings : ${formatRatings(account)}`);

  if (account.title !== 'BOT') {
    console.error('\nThis account is not upgraded to a BOT account yet!');
    console.error('Run `npm run lichess:upgrade` first (account must have 0 games played).\n');
    process.exit(1);
  }

  const activeGames = new Set();
  const activeEngines = new Set();
  const recentlyChallenged = new Map(); // botId -> timestamp
  const BLOCKED_BOTS = new Set(['aggressivestockfish', 'weiawaga', 'simple-bot']);
  const BLOCKED_BY_SPEED = {
    bullet: new Set(['rookrusty']),
    ultraBullet: new Set(['rookrusty']),
  };
  const isBlockedForSpeed = (id, speed) =>
    BLOCKED_BOTS.has(id) || Boolean(speed && BLOCKED_BY_SPEED[speed]?.has(id));
  const permanentSkip = new Set(BLOCKED_BOTS); // blocked bots + bots that declined with nobot / casual
  let pendingOutgoingChallenge = false;

  // Dynamic rating floor: never play rated games where a draw loses Elo (opponent_rating < my_rating)
  const getMinRatingForPerf = (perfKey) => {
    const myPerf = account?.perfs?.[perfKey];
    const myRating = myPerf && (myPerf.games || 0) > 0 ? myPerf.rating || 0 : 0;
    return Math.max(MIN_BOT_RATING, myRating);
  };

  const cleanupAllEngines = () => {
    for (const eng of activeEngines) {
      try { eng.terminate(); } catch {}
    }
    activeEngines.clear();
  };
  process.on('SIGINT', () => { cleanupAllEngines(); process.exit(0); });
  process.on('SIGTERM', () => { cleanupAllEngines(); process.exit(0); });
  process.on('exit', cleanupAllEngines);

  async function playGame(gameId) {
    if (activeGames.has(gameId)) return;
    activeGames.add(gameId);
    pendingOutgoingChallenge = false;
    const engine = createEngineRunner();
    activeEngines.add(engine);
    engine.newGame();

    console.log(`\n[Game ${gameId}] Joined (${activeGames.size}/${MAX_CONCURRENT_GAMES} active) -> https://lichess.org/${gameId}`);
    const ac = new AbortController();
    let opponentIsBot = false;
    let opponentUsername = null;
    let opponentId = null;
    let gameSpeed = null;
    let gameRated = !CASUAL_MODE;
    let clockLimitSec = 0;
    let clockIncSec = 0;
    let preGameRating = 0;
    let finalStatus = null;
    let finalWinner = null;

    try {
      const res = await apiFetch(`/api/bot/game/stream/${gameId}`, { signal: ac.signal, stream: true });
      if (!res.ok) {
        console.error(`[Game ${gameId}] Stream failed (${res.status})`);
        return;
      }

      let myColor = null; // 'white' | 'black'
      let initialFen = START_FEN;
      let busyThinking = false;

      const handlePosition = async (state) => {
        if (!state || state.status !== 'started') {
          if (state && state.status && state.status !== 'created') {
            finalStatus = state.status;
            finalWinner = state.winner || null;
            console.log(`[Game ${gameId}] Finished — status: ${state.status}${state.winner ? ` (winner: ${state.winner})` : ''}`);
          }
          return;
        }
        if (busyThinking || !myColor) return;

        const moves = state.moves ? state.moves.trim().split(/\s+/).filter(Boolean) : [];
        const board = new Board(initialFen);
        for (const uci of moves) {
          const m = board.parseUciMove(uci);
          if (m) board.makeMove(m);
        }

        const turnColor = board.side === 0 ? 'white' : 'black';
        if (turnColor !== myColor) return;

        busyThinking = true;
        try {
          const myClockMs = myColor === 'white' ? (state.wtime ?? 60000) : (state.btime ?? 60000);
          const myIncMs = myColor === 'white' ? (state.winc ?? 0) : (state.binc ?? 0);
          // Skip external HTTP Syzygy lookups in UltraBullet or whenever our clock is low (<= 15s, even with increment!)
          // Opening moves are handled at 0ms directly by Ketmon's embedded self-built OwnBook.
          const skipExternalHttp = myClockMs <= 15_000 || (myIncMs === 0 && myClockMs <= 20_000);

          const postTimeoutMs = myClockMs <= 15_000 ? 1800 : 4000;
          const postMoveWithRetry = async (uci) => {
            let lastErr = null;
            let lastRes = null;
            for (let attempt = 1; attempt <= 6; attempt++) {
              try {
                const r = await apiFetch(`/api/bot/game/${gameId}/move/${uci}`, {
                  method: 'POST',
                  timeoutMs: postTimeoutMs,
                });
                if (r.ok || (r.status >= 400 && r.status < 500 && r.status !== 429)) return r;
                lastRes = r;
                lastErr = new Error(`HTTP ${r.status}`);
                if (r.status === 429 && attempt < 6) {
                  const ra = parseInt(r.headers.get('retry-after') || '', 10);
                  const waitMs = Number.isFinite(ra) && ra > 0 ? Math.min(ra * 1000, 15_000) : 1000 * attempt;
                  console.log(`[Game ${gameId}] Move ${uci} got 429 — retrying in ${waitMs}ms (attempt ${attempt}/6)`);
                  await new Promise((res) => setTimeout(res, waitMs));
                  continue;
                }
              } catch (err) {
                lastErr = err;
              }
              if (attempt < 6) {
                await new Promise((res) => setTimeout(res, myClockMs <= 15_000 ? 150 * attempt : 350 * attempt));
              }
            }
            if (lastRes) return lastRes;
            throw lastErr;
          };

          // 7-piece Cloud Syzygy Tablebase
          const totalPieces = board.pieceCount[0] + board.pieceCount[1];
          if (totalPieces <= 7 && board.castling === 0 && !skipExternalHttp) {
            const tb = await probeSyzygyTablebase(board.toFen());
            if (tb && tb.uci && board.parseUciMove(tb.uci)) {
              const tbRes = await postMoveWithRetry(tb.uci);
              if (tbRes.ok) {
                console.log(`[Game ${gameId}] Played ${tb.uci} | SYZYGY (${tb.category}, dtz=${tb.dtz ?? '?'})`);
                return;
              }
            }
          }

          const effOverhead = myClockMs <= 15_000
            ? Math.min(MOVE_OVERHEAD_MS, Math.max(120, Math.floor(myClockMs * 0.12)))
            : MOVE_OVERHEAD_MS;
          const rawW = state.wtime ?? 60000;
          const rawB = state.btime ?? 60000;
          const winc = state.winc || 0;
          const binc = state.binc || 0;

          // Guard against unlimited / correspondence games where Lichess sends 2147483647ms (~24 days!)
          const isUnlimited = rawW > 3_600_000 || rawB > 3_600_000;
          const searchOpts = isUnlimited
            ? { movetime: 2500 }
            : {
                wtime: Math.max(40, rawW - effOverhead),
                btime: Math.max(40, rawB - effOverhead),
                winc,
                binc,
              };

          // Hard JS-side anti-flag watchdog: if the engine ever overruns on low clock, force an immediate `stop`
          let watchdogTimer = null;
          if (!isUnlimited && myClockMs < 60_000) {
            const maxSafeMs = Math.max(
              180,
              Math.min(Math.floor(myClockMs * 0.30) + Math.floor(myIncMs * 0.5), myClockMs - Math.max(850, effOverhead + 350))
            );
            watchdogTimer = setTimeout(() => {
              console.log(`[Game ${gameId}] Watchdog stop at ${maxSafeMs}ms (clk=${(myClockMs / 1000).toFixed(1)}s)`);
              engine.stop();
            }, maxSafeMs);
          }

          const tSearchStart = Date.now();
          let move, info;
          try {
            ({ move, info } = await engine.findBestMove(initialFen, moves, searchOpts));
          } finally {
            if (watchdogTimer) clearTimeout(watchdogTimer);
          }
          const searchMs = Date.now() - tSearchStart;
          if (!move || move === '0000') return;

          const tPostStart = Date.now();
          const moveRes = await postMoveWithRetry(move);
          const postMs = Date.now() - tPostStart;
          if (moveRes.ok) {
            const depthMatch = info.match(/depth (\d+)/);
            const scoreMatch = info.match(/score (cp -?\d+|mate -?\d+)/);
            const npsMatch = info.match(/nps (\d+)/);
            const depthLabel = depthMatch && depthMatch[1] === '0' ? 'BOOK' : `d${depthMatch ? depthMatch[1] : '?'}`;
            console.log(
              `[Game ${gameId}] Played ${move} | ${depthLabel} | ${scoreMatch ? scoreMatch[1] : ''} | ${npsMatch ? Math.round(Number(npsMatch[1]) / 1000) + 'k nps' : ''} | ${searchMs}ms+${postMs}ms (clk ${(myClockMs / 1000).toFixed(1)}s)`
            );
          } else {
            const errTxt = await moveRes.text();
            console.error(`[Game ${gameId}] Move ${move} rejected (${moveRes.status}): ${errTxt}`);
          }
        } finally {
          busyThinking = false;
        }
      };

      await readNdjsonStream(
        res,
        async (ev) => {
          if (ev.type === 'gameFull') {
            const whiteId = ev.white?.id?.toLowerCase();
            myColor = whiteId === myId ? 'white' : 'black';
            initialFen = ev.initialFen && ev.initialFen !== 'startpos' ? ev.initialFen : START_FEN;
            const opp = myColor === 'white' ? ev.black : ev.white;
            const me = myColor === 'white' ? ev.white : ev.black;
            opponentIsBot = opp?.title === 'BOT';
            opponentUsername = opp?.name || opp?.id || null;
            opponentId = (opp?.id || opp?.name || '').toLowerCase() || null;
            gameSpeed = ev.speed || null;
            gameRated = Boolean(ev.rated);
            clockLimitSec = Math.round((ev.clock?.initial || 0) / 1000);
            clockIncSec = Math.round((ev.clock?.increment || 0) / 1000);
            preGameRating = me?.rating || (gameSpeed ? account?.perfs?.[gameSpeed]?.rating || 0 : 0);
            console.log(
              `[Game ${gameId}] Playing ${myColor.toUpperCase()} vs ${opp?.name || 'Anonymous'} (${opp?.rating || '?'}) | ${ev.speed || ''} ${ev.rated ? 'rated' : 'casual'}`
            );
            await handlePosition(ev.state);
          } else if (ev.type === 'gameState') {
            await handlePosition(ev);
          }
        },
        ac.signal,
        120_000
      );
    } catch (err) {
      if (!ac.signal.aborted) {
        console.error(`[Game ${gameId}] Error:`, err.message);
      }
    } finally {
      activeGames.delete(gameId);
      activeEngines.delete(engine);
      engine.terminate();
      if (opponentIsBot && onBotGameFinished) {
        onBotGameFinished();
      }
      try {
        account = await getAccount();
        console.log(`[Ratings Updated] ${formatRatings(account)}`);
      } catch {
        // ignore transient refresh failure
      }

      const postGameRating = gameSpeed ? account?.perfs?.[gameSpeed]?.rating || 0 : 0;
      const ratingDiff = preGameRating > 0 && postGameRating > 0 ? postGameRating - preGameRating : 0;
      const won = Boolean(finalWinner && finalWinner === myColor);
      const drew = ['draw', 'stalemate', 'fiftyMoves', 'repetition', 'insufficientMaterial'].includes(finalStatus || '');
      const gainedEloOnDraw = drew && ratingDiff > 0;

      if (
        AUTO_REMATCH &&
        requestRematch &&
        (won || gainedEloOnDraw) &&
        opponentUsername &&
        opponentId &&
        !permanentSkip.has(opponentId) &&
        gameSpeed &&
        !isBlockedForSpeed(opponentId, gameSpeed) &&
        ALLOWED_SPEEDS.has(gameSpeed) &&
        clockLimitSec > 0
      ) {
        const reason = won
          ? `won${ratingDiff ? ` (${ratingDiff > 0 ? '+' : ''}${ratingDiff} Elo)` : ''}`
          : `drew and gained +${ratingDiff} Elo`;
        setTimeout(() => {
          requestRematch({
            username: opponentUsername,
            id: opponentId,
            limitSec: clockLimitSec,
            incSec: clockIncSec,
            rated: gameRated,
            reason,
          });
        }, 5000);
      }

      if (tryMatchmake && activeGames.size < MAX_CONCURRENT_GAMES) {
        setTimeout(tryMatchmake, 360_000);
      }
    }
  }

  // Optional immediate direct challenge (--challenge <username>)
  if (CHALLENGE_TARGET) {
    pendingOutgoingChallenge = true;
    await sendChallenge(CHALLENGE_TARGET, !CASUAL_MODE, 180, 2);
  }

  let tryMatchmake = null;
  let onBotGameFinished = null;
  let requestRematch = null;

  // Optional auto-matchmaking loop (--matchmake/--blitz, --bullet/--bullet0/--bullet-all, --rapid; combinable)
  if (CMD_MATCHMAKE) {
    const bulletClocks = CMD_BULLET_ALL
      ? [
          { perf: 'bullet', limit: 60, inc: 0 },  // 1+0 Bullet
          { perf: 'bullet', limit: 60, inc: 1 },  // 1+1 Bullet
          { perf: 'bullet', limit: 120, inc: 1 }, // 2+1 Bullet
          { perf: 'bullet', limit: 120, inc: 0 }, // 2+0 Bullet
          { perf: 'bullet', limit: 30, inc: 0 },  // 1/2+0 HyperBullet
        ]
      : CMD_BULLET_ZERO
      ? [{ perf: 'bullet', limit: 60, inc: 0 }]
      : CMD_BULLET
      ? [
          { perf: 'bullet', limit: 120, inc: 1 }, // 2+1 Bullet
          { perf: 'bullet', limit: 60, inc: 1 },  // 1+1 Bullet
        ]
      : [];
    const rapidClocks = CMD_RAPID
      ? [
          { perf: 'rapid', limit: 600, inc: 0 }, // 10+0 Rapid
          { perf: 'rapid', limit: 480, inc: 0 }, // 8+0 Rapid
          { perf: 'rapid', limit: 600, inc: 5 }, // 10+5 Rapid
        ]
      : [];
    const blitzClocks = CMD_BLITZ
      ? [
          { perf: 'blitz', limit: 180, inc: 2 }, // 3+2 Blitz
          { perf: 'blitz', limit: 300, inc: 3 }, // 5+3 Blitz
          { perf: 'blitz', limit: 180, inc: 1 }, // 3+1 Blitz
        ]
      : [];

    // Interleave enabled speed buckets round-robin so combined modes (e.g. --bullet --rapid) alternate cleanly
    const buckets = [bulletClocks, rapidClocks, blitzClocks].filter((b) => b.length > 0);
    const maxLen = Math.max(...buckets.map((b) => b.length));
    const clocks = [];
    for (let i = 0; i < maxLen; i++) {
      for (const b of buckets) {
        clocks.push(b[i % b.length]);
      }
    }

    const modeParts = [];
    if (CMD_BULLET_ALL) modeParts.push('All Bullet (1/2+0..2+1)');
    else if (CMD_BULLET_ZERO) modeParts.push('Bullet 1+0');
    else if (CMD_BULLET) modeParts.push('Bullet 2+1 / 1+1');
    if (CMD_RAPID) modeParts.push('Rapid 10+0 / 8+0 / 10+5');
    if (CMD_BLITZ) modeParts.push('Blitz 3+2 / 5+3 / 3+1');
    const modeLabel =
      BLITZ_GOAL_RATING > 0 && blitzClocks.length > 0 && rapidClocks.length > 0
        ? `Blitz until >=${BLITZ_GOAL_RATING}, then Rapid`
        : modeParts.join(' + ');
    const capLabel = Number.isFinite(MAX_OUTGOING_BOT_RATING) ? `${MIN_BOT_RATING}-${MAX_OUTGOING_BOT_RATING}` : `${MIN_BOT_RATING}+ (no upper cap)`;
    console.log(
      `[Matchmake] Auto-matchmaking enabled (${modeLabel} rated, ${capLabel} bots, polite pacing: >=3m/challenge, 6m post-game, <=90/24h)`
    );
    let clockIdx = 0;
    let blitzGoalAnnounced = false;
    let rateLimitUntil = 0;
    let lastChallengeSentAt = 0;
    let lastBotGameEndedAt = 0;
    let consecutive429s = 0;
    let matchmakingInFlight = false;
    const recentBotGames = []; // timestamps of completed bot-vs-bot games in rolling 24h window
    const MIN_CHALLENGE_GAP_MS = 180_000; // >= 3 min between outgoing challenges (zero 429 risk)
    const POST_GAME_COOLDOWN_MS = 360_000; // 6 min breather after each bot game (~1 game / 12-14 min -> never hits 100/24h cap)
    const MAX_OUTGOING_BOT_GAMES_24H = 90; // Leave 10-game safety buffer below Lichess's 100/24h limit

    onBotGameFinished = () => {
      const now = Date.now();
      lastBotGameEndedAt = now;
      recentBotGames.push(now);
      while (recentBotGames.length > 0 && now - recentBotGames[0] > 86_400_000) {
        recentBotGames.shift();
      }
    };

    requestRematch = async ({ username, id, limitSec, incSec, rated, reason }) => {
      if (matchmakingInFlight || activeGames.size >= MAX_CONCURRENT_GAMES || pendingOutgoingChallenge) return;
      const nowCheck = Date.now();
      while (recentBotGames.length > 0 && nowCheck - recentBotGames[0] > 86_400_000) {
        recentBotGames.shift();
      }
      if (recentBotGames.length >= MAX_OUTGOING_BOT_GAMES_24H) return;
      if (nowCheck < rateLimitUntil) return;
      if (permanentSkip.has(id)) return;
      matchmakingInFlight = true;
      pendingOutgoingChallenge = true;
      try {
        console.log(`[Rematch] Requesting rematch vs ${username} (${limitSec / 60}+${incSec} ${rated ? 'rated' : 'casual'}) — ${reason}`);
        lastChallengeSentAt = Date.now();
        let chRes = null;
        try {
          chRes = await sendChallenge(username, rated, limitSec, incSec, account.username || '');
        } catch (sendErr) {
          pendingOutgoingChallenge = false;
          throw sendErr;
        }
        if (!chRes) {
          pendingOutgoingChallenge = false;
        } else if (chRes.kind === 'SELF_DAILY_LIMIT') {
          pendingOutgoingChallenge = false;
          rateLimitUntil = Math.max(rateLimitUntil, chRes.untilMs);
          const mins = Math.max(1, Math.round((rateLimitUntil - Date.now()) / 60000));
          console.log(`[Rematch] Hit Lichess 100 bot-games/24h cap — pausing for ${mins} min`);
        } else if (chRes.kind === 'OPPONENT_DAILY_LIMIT') {
          pendingOutgoingChallenge = false;
          recentlyChallenged.set(id, chRes.untilMs);
          console.log(`[Rematch] ${username} hit their 100-game daily cap — skipping`);
        } else if (chRes.kind === 'RATE_LIMITED') {
          pendingOutgoingChallenge = false;
          consecutive429s++;
          const backoffSec = Math.max(chRes.waitSec || 900, consecutive429s === 1 ? 900 : 1800);
          rateLimitUntil = Date.now() + backoffSec * 1000;
          console.log(`[Rematch] Lichess 429 rate limit (#${consecutive429s}) — pausing for ${Math.round(backoffSec / 60)} min`);
        } else {
          const chId = chRes.id;
          consecutive429s = 0;
          setTimeout(async () => {
            if (pendingOutgoingChallenge && activeGames.size < MAX_CONCURRENT_GAMES) {
              await cancelChallenge(chId);
              pendingOutgoingChallenge = false;
            }
          }, 20000);
        }
      } catch (err) {
        console.error('[Rematch] Error:', err.message);
      } finally {
        matchmakingInFlight = false;
      }
    };

    tryMatchmake = async () => {
      if (matchmakingInFlight || activeGames.size >= MAX_CONCURRENT_GAMES || pendingOutgoingChallenge) return;
      const nowCheck = Date.now();
      while (recentBotGames.length > 0 && nowCheck - recentBotGames[0] > 86_400_000) {
        recentBotGames.shift();
      }
      if (recentBotGames.length >= MAX_OUTGOING_BOT_GAMES_24H) return;
      if (nowCheck < rateLimitUntil) return;
      if (nowCheck - lastChallengeSentAt < MIN_CHALLENGE_GAP_MS) return;
      if (nowCheck - lastBotGameEndedAt < POST_GAME_COOLDOWN_MS) return;
      matchmakingInFlight = true;
      try {
        const bots = await fetchOnlineBots(180);
        const now = Date.now();

        let activeClocks = clocks;
        if (BLITZ_GOAL_RATING > 0 && blitzClocks.length > 0 && rapidClocks.length > 0) {
          const curBlitz = account?.perfs?.blitz?.rating || 0;
          if (curBlitz >= BLITZ_GOAL_RATING) {
            if (!blitzGoalAnnounced) {
              blitzGoalAnnounced = true;
              console.log(`[Matchmake] GOAL REACHED! Blitz is ${curBlitz} (>= ${BLITZ_GOAL_RATING}) — switching to Rapid!`);
            }
            activeClocks = rapidClocks;
          } else {
            activeClocks = blitzClocks;
          }
        }

        let selectedClock = null;
        let eligible = [];
        for (let attempt = 0; attempt < activeClocks.length; attempt++) {
          const candidateClock = activeClocks[(clockIdx + attempt) % activeClocks.length];
          const minRating = getMinRatingForPerf(candidateClock.perf);
          const maxRating = Math.max(MAX_OUTGOING_BOT_RATING, minRating + 120);
          const found = bots.filter((b) => {
            const id = b.id?.toLowerCase();
            if (!id || id === myId || permanentSkip.has(id) || isBlockedForSpeed(id, candidateClock.perf)) return false;
            if (now < (recentlyChallenged.get(id) || 0)) return false;
            const p = b.perfs?.[candidateClock.perf];
            const r = p?.rating || 0;
            return (p?.games || 0) > 0 && r >= minRating && r <= maxRating;
          });
          if (found.length > 0) {
            selectedClock = candidateClock;
            eligible = found;
            clockIdx = (clockIdx + attempt + 1) % activeClocks.length;
            break;
          }
        }
        if (!selectedClock || eligible.length === 0) return;

        const { perf: perfKey, limit: limitSec, inc: incSec } = selectedClock;

        // Filter out bots already playing a game
        const busyIds = await fetchBusyBotIds(eligible.map((b) => b.id));
        const idlePool = eligible.filter((b) => !busyIds.has(b.id.toLowerCase()));
        const pool = idlePool.length > 0 ? idlePool : eligible;

        const pick = pool[Math.floor(Math.random() * pool.length)];
        recentlyChallenged.set(pick.id.toLowerCase(), now + 10 * 60 * 1000);
        pendingOutgoingChallenge = true;

        const pickRating = pick.perfs?.[perfKey]?.rating || '?';
        console.log(`[Matchmake] Trying ${pick.username} (${pickRating} ${perfKey}) — ${limitSec / 60}+${incSec} rated`);
        lastChallengeSentAt = Date.now();
        let chRes = null;
        try {
          chRes = await sendChallenge(pick.username, !CASUAL_MODE, limitSec, incSec, account.username || '');
        } catch (sendErr) {
          pendingOutgoingChallenge = false;
          throw sendErr;
        }
        if (!chRes) {
          pendingOutgoingChallenge = false;
        } else if (chRes.kind === 'SELF_DAILY_LIMIT') {
          pendingOutgoingChallenge = false;
          rateLimitUntil = Math.max(rateLimitUntil, chRes.untilMs);
          const mins = Math.max(1, Math.round((rateLimitUntil - Date.now()) / 60000));
          console.log(
            `[Matchmake] Hit Lichess 100 bot-games/24h cap — pausing outgoing matchmaking for ${mins} min until ${new Date(rateLimitUntil).toISOString()}`
          );
          setTimeout(tryMatchmake, Math.min(2_000_000_000, Math.max(60_000, rateLimitUntil - Date.now() + 2000)));
        } else if (chRes.kind === 'OPPONENT_DAILY_LIMIT') {
          pendingOutgoingChallenge = false;
          recentlyChallenged.set(pick.id.toLowerCase(), chRes.untilMs);
          // Don't burn the full 3m gap when an opponent is already at their 100-game daily cap; try next bot in 20s
          lastChallengeSentAt = Date.now() - MIN_CHALLENGE_GAP_MS + 20_000;
          console.log(
            `[Matchmake] ${pick.username} hit their 100-game daily cap — skipping them until ${new Date(chRes.untilMs).toISOString()}`
          );
        } else if (chRes.kind === 'RATE_LIMITED') {
          pendingOutgoingChallenge = false;
          consecutive429s++;
          const backoffSec = Math.max(chRes.waitSec || 900, consecutive429s === 1 ? 900 : 1800);
          rateLimitUntil = Date.now() + backoffSec * 1000;
          console.log(
            `[Matchmake] Lichess 429 rate limit (#${consecutive429s}) — pausing outgoing challenges for ${Math.round(backoffSec / 60)} min`
          );
          setTimeout(tryMatchmake, backoffSec * 1000 + 1000);
        } else {
          const chId = chRes.id;
          consecutive429s = 0;
          // Cancel unanswered challenge after 20s so we move on cleanly
          setTimeout(async () => {
            if (pendingOutgoingChallenge && activeGames.size < MAX_CONCURRENT_GAMES) {
              await cancelChallenge(chId);
              pendingOutgoingChallenge = false;
            }
          }, 20000);
        }
      } catch (err) {
        console.error('[Matchmake] Error:', err.message);
      } finally {
        matchmakingInFlight = false;
      }
    };
    setInterval(tryMatchmake, 15000);
  }

  // Main Lichess event stream loop (with automatic reconnect + 45s keepalive watchdog)
  console.log('\nListening for Lichess challenges & games... (Press Ctrl+C to stop)');
  while (true) {
    const streamAc = new AbortController();
    try {
      const res = await apiFetch('/api/stream/event', { signal: streamAc.signal, stream: true });
      if (!res.ok) {
        throw new Error(`Event stream HTTP ${res.status}`);
      }
      await readNdjsonStream(
        res,
        async (ev) => {
          if (ev.type === 'challenge') {
            const c = ev.challenge;
            if (c.challenger?.id?.toLowerCase() === myId) return; // Ignore our own outgoing challenge echo

            let declineReason = null;
            const challengerId = c.challenger?.id?.toLowerCase() || '';
            const isBotChallenger = c.challenger?.title === 'BOT';
            const challengerRating = c.challenger?.rating || 0;
            const dynamicFloor = getMinRatingForPerf(c.speed);
            if (isBlockedForSpeed(challengerId, c.speed)) declineReason = 'generic';
            else if (c.variant?.key !== 'standard') declineReason = 'standard';
            else if (!ALLOWED_SPEEDS.has(c.speed)) declineReason = 'timeControl';
            else if (c.rated && challengerRating < dynamicFloor) declineReason = 'tooWeak';
            else if (isBotChallenger && MIN_BOT_RATING > 0 && challengerRating < MIN_BOT_RATING) declineReason = 'tooWeak';
            else if (activeGames.size >= MAX_CONCURRENT_GAMES) declineReason = 'later';

            if (declineReason) {
              console.log(`[Challenge] Declining ${c.challenger?.name} (${challengerRating || '?'}, ${c.variant?.key}/${c.speed}) -> ${declineReason}`);
              await apiFetch(`/api/challenge/${c.id}/decline`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
                body: new URLSearchParams({ reason: declineReason }),
              });
            } else {
              console.log(`[Challenge] Accepting ${c.challenger?.name} (${c.speed}, ${c.rated ? 'rated' : 'casual'})`);
              await apiFetch(`/api/challenge/${c.id}/accept`, { method: 'POST' });
            }
          } else if (ev.type === 'challengeDeclined' || ev.type === 'challengeCanceled') {
            const c = ev.challenge;
            if (ev.type === 'challengeDeclined') {
              const reason = c?.declineReasonKey || c?.declineReason || 'no reason';
              const targetId = c?.destUser?.id?.toLowerCase();
              if (targetId) {
                if (reason === 'nobot' || reason === 'casual' || reason === 'onlybot') {
                  permanentSkip.add(targetId);
                } else {
                  // Skip bots that decline Blitz/timeControl/generic for 45 min so we never burn Lichess quota
                  recentlyChallenged.set(targetId, Date.now() + 45 * 60 * 1000);
                }
              }
              console.log(
                `[Matchmake] ${c?.destUser?.name || 'Opponent'} declined (${reason})`
              );
            }
            pendingOutgoingChallenge = false;
          } else if (ev.type === 'gameStart') {
            const gameId = ev.game?.gameId || ev.game?.id;
            if (gameId) playGame(gameId);
          }
        },
        streamAc.signal,
        45_000
      );
    } catch (err) {
      streamAc.abort();
      console.error('[Event Stream] Disconnected:', err.message, '— reconnecting in 5s...');
    }
    await new Promise((r) => setTimeout(r, 5000));
  }
}

if (CMD_UPGRADE) {
  upgradeToBot().catch((err) => {
    console.error(err);
    process.exit(1);
  });
} else {
  runBot().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
