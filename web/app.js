import { Board } from '../src/board.js';
import {
  EMPTY, WHITE, BLACK, PAWN, KNIGHT, BISHOP, ROOK, QUEEN,
  PIECE_CHARS, START_FEN,
  moveFrom, moveTo, moveCaptured, movePromo, moveToUci,
} from '../src/constants.js';
import { PIECE_SVGS } from './pieces.js';

// State
const board = new Board(START_FEN);
let startFen = START_FEN;
let moveHistory = []; // [{ uci, san, from, to }]
let selectedSq = -1;
let legalFromSelected = [];
let flipped = false;
let mode = 'white'; // 'white' | 'black' | 'pvp' | 'eve'
let pendingPromo = null;
let searchId = 0;
let isSearching = false;
let isAnalyzing = false;
let coachEnabled = true;
let liveLines = []; // Latest MultiPV suggestions for current position
let hoveredRank = null;
let eveTimer = null;
let activeStream = null; // Live Server-Sent Events stream from Rust Ketmon 2.0 server

// DOM elements
const boardEl = document.getElementById('chessboard');
const boardArrowsEl = document.getElementById('boardArrows');
const depthPill = document.getElementById('depthPill');
const statusPill = document.getElementById('statusPill');
const evalBarEl = document.querySelector('.eval-bar');
const evalFillWhite = document.getElementById('evalFillWhite');
const evalLabel = document.getElementById('evalLabel');
const thinkingBadge = document.getElementById('thinkingBadge');
const statEval = document.getElementById('statEval');
const statDepth = document.getElementById('statDepth');
const statNodes = document.getElementById('statNodes');
const statNps = document.getElementById('statNps');
const suggestionsListEl = document.getElementById('suggestionsList');
const coachDot = document.getElementById('coachDot');
const coachMeta = document.getElementById('coachMeta');
const coachChips = document.getElementById('coachChips');
const btnToggleCoach = document.getElementById('btnToggleCoach');
const moveListEl = document.getElementById('moveList');
const fenInput = document.getElementById('fenInput');
const modeSelect = document.getElementById('modeSelect');
const strengthSelect = document.getElementById('strengthSelect');
const promoOverlay = document.getElementById('promoOverlay');
const promoChoices = document.getElementById('promoChoices');
const topPlayerName = document.getElementById('topPlayerName');
const bottomPlayerName = document.getElementById('bottomPlayerName');
const topCaptured = document.getElementById('topCaptured');
const bottomCaptured = document.getElementById('bottomCaptured');

function bumpSearchId() {
  return ++searchId;
}

function stopEngine() {
  bumpSearchId();
  if (eveTimer) {
    clearTimeout(eveTimer);
    eveTimer = null;
  }
  if (activeStream) {
    activeStream.close();
    activeStream = null;
  }
  isSearching = false;
  isAnalyzing = false;
  thinkingBadge.classList.add('hidden');
  coachDot.classList.remove('live');
}

function openEngineStream(params, myId) {
  const qs = new URLSearchParams(params);
  const es = new EventSource(`/api/stream?${qs.toString()}`);
  activeStream = es;
  es.onmessage = (event) => {
    if (myId !== searchId) {
      es.close();
      return;
    }
    try {
      const msg = JSON.parse(event.data);
      msg.searchId = myId;
      handleEngineMessage(msg);
      if (msg.type === 'bestmove' || msg.type === 'analysis_done') {
        es.close();
        if (activeStream === es) activeStream = null;
      }
    } catch {
      // ignore malformed event
    }
  };
  es.onerror = () => {
    es.close();
    if (activeStream === es) activeStream = null;
  };
}

function getSearchOptions() {
  const [kind, valStr] = strengthSelect.value.split(':');
  const val = parseInt(valStr, 10);
  if (kind === 'depth') return { depth: val };
  return { movetime: val };
}

function isEngineTurn() {
  if (board.getGameStatus().over) return false;
  if (mode === 'eve') return true;
  if (mode === 'white' && board.side === BLACK) return true;
  if (mode === 'black' && board.side === WHITE) return true;
  return false;
}

function isHumanTurn() {
  if (board.getGameStatus().over) return false;
  if (mode === 'pvp') return true;
  if (mode === 'white' && board.side === WHITE) return true;
  if (mode === 'black' && board.side === BLACK) return true;
  return false;
}

function renderEmptyCoachSlots(firstLabel = 'Analyzing...') {
  coachChips.innerHTML = `
    <div class="coach-slot-empty">${firstLabel}</div>
    <div class="coach-slot-empty">—</div>
    <div class="coach-slot-empty">—</div>
  `;
}

function renderEmptySuggestionRows(firstText = 'Waiting for search...') {
  suggestionsListEl.innerHTML = `
    <div class="suggestion-row placeholder"><span class="sug-rank">#1</span><span class="sug-score">—</span><span class="sug-pv">${firstText}</span></div>
    <div class="suggestion-row placeholder"><span class="sug-rank">#2</span><span class="sug-score">—</span><span class="sug-pv">—</span></div>
    <div class="suggestion-row placeholder"><span class="sug-rank">#3</span><span class="sug-score">—</span><span class="sug-pv">—</span></div>
  `;
}

function requestEngineMove() {
  if (board.getGameStatus().over) return;
  stopEngine();
  liveLines = [];
  renderArrows();

  const myId = bumpSearchId();
  isSearching = true;
  thinkingBadge.textContent = 'Thinking';
  thinkingBadge.classList.remove('hidden');
  coachMeta.textContent = 'Engine thinking...';
  renderEmptyCoachSlots('Engine thinking...');

  const opts = getSearchOptions();
  const params = {
    mode: 'search',
    fen: startFen,
    moves: moveHistory.map((m) => m.uci).join(' '),
  };
  if (opts.depth != null) params.depth = String(opts.depth);
  else params.movetime = String(opts.movetime || 1000);
  openEngineStream(params, myId);
}

function startBackgroundAnalysis() {
  if (!coachEnabled || !isHumanTurn() || board.getGameStatus().over) {
    liveLines = [];
    renderArrows();
    if (!coachEnabled) {
      coachDot.classList.remove('live');
      coachMeta.textContent = 'Paused';
      renderEmptyCoachSlots('Suggestions off');
    } else if (board.getGameStatus().over) {
      coachDot.classList.remove('live');
      coachMeta.textContent = 'Game over';
      renderEmptyCoachSlots('Game finished');
    }
    return;
  }

  stopEngine();
  liveLines = [];
  hoveredRank = null;
  renderArrows();

  const myId = bumpSearchId();
  isAnalyzing = true;
  coachDot.classList.add('live');
  coachMeta.textContent = 'Depth 1...';
  renderEmptyCoachSlots('Analyzing...');
  thinkingBadge.textContent = 'Analyzing';
  thinkingBadge.classList.remove('hidden');

  openEngineStream(
    {
      mode: 'analyze',
      fen: startFen,
      moves: moveHistory.map((m) => m.uci).join(' '),
      multipv: '3',
    },
    myId
  );
}

function formatScore(scoreWhite, isMate, mateWhite) {
  if (isMate && mateWhite != null) {
    return `${mateWhite > 0 ? 'W' : 'B'} M${Math.abs(mateWhite)}`;
  }
  if (Math.abs(scoreWhite) < 5) return '0.00';
  const side = scoreWhite > 0 ? 'W' : 'B';
  return `${side} +${(Math.abs(scoreWhite) / 100).toFixed(2)}`;
}

// Color code from the side-to-move's perspective:
// green = clearly good for side to move, neutral = roughly equal, red = unfavorable for side to move
function scoreClassForMover(scoreSide, isMate) {
  if (isMate) return scoreSide > 0 ? 'pos' : 'neg';
  if (scoreSide >= 35) return 'pos';
  if (scoreSide <= -35) return 'neg';
  return 'even';
}

function updateEvalBar(scoreWhite, isMate, mateWhite) {
  let pct = 50;
  if (isMate && mateWhite != null) {
    pct = mateWhite > 0 ? 98 : 2;
  } else {
    pct = 50 + 50 * (2 / (1 + Math.exp(-0.004 * scoreWhite)) - 1);
    pct = Math.max(3, Math.min(97, pct));
  }
  evalBarEl.classList.toggle('flipped', flipped);
  evalFillWhite.style.height = `${pct.toFixed(1)}%`;
  const formatted = formatScore(scoreWhite, isMate, mateWhite);
  evalLabel.textContent = formatted;
  statEval.textContent = formatted;
}

function formatCompact(n) {
  if (n >= 1e6) return (n / 1e6).toFixed(2) + 'M';
  if (n >= 1e3) return (n / 1e3).toFixed(1) + 'k';
  return String(n);
}

function sqToSvgCenter(sq) {
  const rank = sq >> 4;
  const file = sq & 7;
  const viewF = flipped ? 7 - file : file;
  const viewR = flipped ? rank : 7 - rank;
  return {
    x: viewF * 100 + 50,
    y: viewR * 100 + 50,
  };
}

function renderArrows() {
  boardArrowsEl.innerHTML = '';
  if (!coachEnabled || liveLines.length === 0 || !isHumanTurn()) return;

  // Draw secondary arrows first so #1 arrow is always cleanly on top
  const ordered = [...liveLines].reverse();
  const styles = {
    1: { color: '#34d399', opacity: 0.85, width: 17 },
    2: { color: '#38bdf8', opacity: 0.5, width: 13 },
    3: { color: '#a78bfa', opacity: 0.36, width: 11 },
  };

  const defs = document.createElementNS('http://www.w3.org/2000/svg', 'defs');
  for (const [rank, st] of Object.entries(styles)) {
    const marker = document.createElementNS('http://www.w3.org/2000/svg', 'marker');
    marker.setAttribute('id', `arrowhead-${rank}`);
    marker.setAttribute('markerWidth', '4');
    marker.setAttribute('markerHeight', '4');
    marker.setAttribute('refX', '2.4');
    marker.setAttribute('refY', '2');
    marker.setAttribute('orient', 'auto');
    const poly = document.createElementNS('http://www.w3.org/2000/svg', 'polygon');
    poly.setAttribute('points', '0 0.3, 3.6 2, 0 3.7');
    poly.setAttribute('fill', st.color);
    marker.appendChild(poly);
    defs.appendChild(marker);
  }
  boardArrowsEl.appendChild(defs);

  for (const line of ordered) {
    const st = styles[line.rank] || styles[3];
    const fromPt = sqToSvgCenter(line.from);
    const toPt = sqToSvgCenter(line.to);
    const dx = toPt.x - fromPt.x;
    const dy = toPt.y - fromPt.y;
    const dist = Math.hypot(dx, dy);
    if (dist < 1) continue;

    // Pull start slightly forward and stop before tip so arrowhead lands neatly in square center
    const ux = dx / dist;
    const uy = dy / dist;
    const x1 = fromPt.x + ux * 16;
    const y1 = fromPt.y + uy * 16;
    const x2 = toPt.x - ux * 20;
    const y2 = toPt.y - uy * 20;

    const isFocused = hoveredRank === line.rank;
    const opacity = hoveredRank == null ? st.opacity : isFocused ? 0.96 : 0.16;

    const g = document.createElementNS('http://www.w3.org/2000/svg', 'g');
    g.setAttribute('opacity', String(opacity));

    const path = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    path.setAttribute('x1', x1.toFixed(1));
    path.setAttribute('y1', y1.toFixed(1));
    path.setAttribute('x2', x2.toFixed(1));
    path.setAttribute('y2', y2.toFixed(1));
    path.setAttribute('stroke', st.color);
    path.setAttribute('stroke-width', String(isFocused ? st.width + 3 : st.width));
    path.setAttribute('stroke-linecap', 'round');
    path.setAttribute('marker-end', `url(#arrowhead-${line.rank})`);

    g.appendChild(path);
    boardArrowsEl.appendChild(g);
  }
}

function playSuggestedUci(uci) {
  if (!isHumanTurn() || isSearching) return;
  const m = board.parseUciMove(uci);
  if (m) commitMove(m, true);
}

function renderSuggestions(lines, depth, seldepth, nps) {
  liveLines = lines;
  coachMeta.textContent = `Depth ${depth}/${seldepth} · ${formatCompact(nps)}/s`;
  depthPill.textContent = `DEPTH ${depth}/${seldepth}`;

  // Always render exactly 3 fixed-width chips in the locked 3-column grid
  coachChips.innerHTML = '';
  for (let i = 0; i < 3; i++) {
    const line = lines[i];
    if (!line) {
      const empty = document.createElement('div');
      empty.className = 'coach-slot-empty';
      empty.textContent = '—';
      coachChips.appendChild(empty);
      continue;
    }
    const scoreStr = formatScore(line.scoreWhite, line.isMate, line.mateWhite);
    const scoreCls = scoreClassForMover(line.scoreSide, line.isMate);
    const chip = document.createElement('button');
    chip.className = `coach-chip rank-${line.rank}`;
    chip.title = `Click to play ${line.san} — PV: ${line.pvSan.join(' ')}`;
    chip.innerHTML = `
      <span class="chip-left">
        <span class="chip-rank">#${line.rank}</span>
        <span class="chip-move">${line.san}</span>
      </span>
      <span class="chip-score ${scoreCls}">${scoreStr}</span>
    `;
    chip.addEventListener('mouseenter', () => {
      hoveredRank = line.rank;
      renderArrows();
    });
    chip.addEventListener('mouseleave', () => {
      hoveredRank = null;
      renderArrows();
    });
    chip.addEventListener('click', () => playSuggestedUci(line.uci));
    coachChips.appendChild(chip);
  }

  // Always render exactly 3 fixed-height rows in the sidebar
  suggestionsListEl.innerHTML = '';
  for (let i = 0; i < 3; i++) {
    const line = lines[i];
    if (!line) {
      const emptyRow = document.createElement('div');
      emptyRow.className = 'suggestion-row placeholder';
      emptyRow.innerHTML = `<span class="sug-rank">#${i + 1}</span><span class="sug-score">—</span><span class="sug-pv">—</span>`;
      suggestionsListEl.appendChild(emptyRow);
      continue;
    }
    const scoreStr = formatScore(line.scoreWhite, line.isMate, line.mateWhite);
    const scoreCls = scoreClassForMover(line.scoreSide, line.isMate);
    const rest = line.pvSan.slice(1).join(' ');
    const row = document.createElement('div');
    row.className = `suggestion-row rank-${line.rank}`;
    row.title = `Click to play ${line.san}`;
    row.innerHTML = `
      <span class="sug-rank">#${line.rank}</span>
      <span class="sug-score ${scoreCls}">${scoreStr}</span>
      <span class="sug-pv"><strong>${line.san}</strong>${rest ? ' ' + rest : ''}</span>
    `;
    row.addEventListener('mouseenter', () => {
      hoveredRank = line.rank;
      renderArrows();
    });
    row.addEventListener('mouseleave', () => {
      hoveredRank = null;
      renderArrows();
    });
    row.addEventListener('click', () => playSuggestedUci(line.uci));
    suggestionsListEl.appendChild(row);
  }

  renderArrows();
}

function handleEngineMessage(msg) {
  if (msg.type === 'ready') return;
  if (msg.searchId !== searchId) return;

  if (msg.type === 'info') {
    updateEvalBar(msg.scoreWhite, msg.isMate, msg.mateWhite);
    statDepth.textContent = `${msg.depth}/${msg.seldepth}`;
    depthPill.textContent = `DEPTH ${msg.depth}/${msg.seldepth}`;
    statNodes.textContent = formatCompact(msg.nodes);
    statNps.textContent = `${formatCompact(msg.nps)}/s`;
    coachMeta.textContent = `Engine Depth ${msg.depth}/${msg.seldepth}`;

    const scoreStr = formatScore(msg.scoreWhite, msg.isMate, msg.mateWhite);
    const sideSign = board.side === WHITE ? 1 : -1;
    const scoreCls = scoreClassForMover(msg.scoreWhite * sideSign, msg.isMate);
    const pvArr = msg.pvSan && msg.pvSan.length ? msg.pvSan : msg.pv;
    const first = pvArr[0] || '';
    const rest = pvArr.slice(1).join(' ');
    suggestionsListEl.innerHTML = `
      <div class="suggestion-row rank-1 placeholder"><span class="sug-rank">PV</span><span class="sug-score ${scoreCls}">${scoreStr}</span><span class="sug-pv"><strong>${first}</strong>${rest ? ' ' + rest : ''}</span></div>
      <div class="suggestion-row placeholder"><span class="sug-rank">#2</span><span class="sug-score">—</span><span class="sug-pv">Engine calculating move...</span></div>
      <div class="suggestion-row placeholder"><span class="sug-rank">#3</span><span class="sug-score">—</span><span class="sug-pv">—</span></div>
    `;
    return;
  }

  if (msg.type === 'analysis') {
    updateEvalBar(msg.scoreWhite, msg.isMate, msg.mateWhite);
    statDepth.textContent = `${msg.depth}/${msg.seldepth}`;
    statNodes.textContent = formatCompact(msg.nodes);
    statNps.textContent = `${formatCompact(msg.nps)}/s`;
    renderSuggestions(msg.lines, msg.depth, msg.seldepth, msg.nps);
    return;
  }

  if (msg.type === 'analysis_done') {
    isAnalyzing = false;
    coachDot.classList.remove('live');
    thinkingBadge.classList.add('hidden');
    return;
  }

  if (msg.type === 'bestmove') {
    isSearching = false;
    thinkingBadge.classList.add('hidden');

    if (msg.bestMoveUci && msg.bestMoveUci !== '0000') {
      const m = board.parseUciMove(msg.bestMoveUci);
      if (m) {
        commitMove(m, false);
        if (mode === 'eve' && !board.getGameStatus().over) {
          eveTimer = setTimeout(() => requestEngineMove(), 180);
        } else if (isHumanTurn()) {
          startBackgroundAnalysis();
        }
      }
    }
    return;
  }

  if (msg.type === 'error') {
    isSearching = false;
    isAnalyzing = false;
    coachDot.classList.remove('live');
    thinkingBadge.classList.add('hidden');
    coachChips.innerHTML = `<span class="coach-placeholder">Error: ${msg.message}</span>`;
  }
}

function commitMove(move, triggerEngine = true) {
  const san = board.moveToSan(move);
  if (!board.makeMove(move)) return false;

  moveHistory.push({
    uci: moveToUci(move),
    san,
    from: moveFrom(move),
    to: moveTo(move),
  });

  selectedSq = -1;
  legalFromSelected = [];
  liveLines = [];
  renderAll();

  if (triggerEngine) {
    if (isEngineTurn()) {
      requestEngineMove();
    } else if (isHumanTurn()) {
      startBackgroundAnalysis();
    } else {
      stopEngine();
    }
  }
  return true;
}

function tryUserMove(fromSq, toSq) {
  if (!isHumanTurn() || isSearching) return false;
  const legal = board.generateLegalMoves();
  const matching = legal.filter((m) => moveFrom(m) === fromSq && moveTo(m) === toSq);
  if (matching.length === 0) return false;

  if (matching.length > 1 && movePromo(matching[0]) !== 0) {
    openPromoModal(matching);
    return true;
  }
  return commitMove(matching[0], true);
}

function openPromoModal(moves) {
  pendingPromo = moves;
  const isWhite = board.side === WHITE;
  const order = [QUEEN, ROOK, BISHOP, KNIGHT];
  promoChoices.innerHTML = '';
  for (const pt of order) {
    const m = moves.find((mv) => movePromo(mv) === pt);
    if (!m) continue;
    const ch = PIECE_CHARS[(isWhite ? WHITE : BLACK) | pt];
    const btn = document.createElement('button');
    btn.className = 'promo-btn';
    btn.innerHTML = PIECE_SVGS[ch];
    btn.onclick = () => {
      promoOverlay.classList.add('hidden');
      pendingPromo = null;
      commitMove(m, true);
    };
    promoChoices.appendChild(btn);
  }
  promoOverlay.classList.remove('hidden');
}

function selectSquare(sq) {
  const piece = board.squares[sq];
  if (selectedSq !== -1 && sq !== selectedSq) {
    if (tryUserMove(selectedSq, sq)) return;
  }

  if (piece !== EMPTY && (piece & 8) === board.side && isHumanTurn() && !isSearching) {
    if (selectedSq === sq) {
      selectedSq = -1;
      legalFromSelected = [];
    } else {
      selectedSq = sq;
      legalFromSelected = board.generateLegalMoves().filter((m) => moveFrom(m) === sq);
    }
  } else {
    selectedSq = -1;
    legalFromSelected = [];
  }
  renderBoard();
}

function renderBoard() {
  boardEl.innerHTML = '';
  const lastMove = moveHistory.length ? moveHistory[moveHistory.length - 1] : null;
  const inCheck = board.inCheck();
  const checkedKingSq = inCheck ? board.kingSq[board.side >> 3] : -1;

  const legalTargets = new Map();
  for (const m of legalFromSelected) {
    legalTargets.set(moveTo(m), moveCaptured(m) !== 0);
  }

  for (let viewR = 0; viewR < 8; viewR++) {
    for (let viewF = 0; viewF < 8; viewF++) {
      const rank = flipped ? viewR : 7 - viewR;
      const file = flipped ? 7 - viewF : viewF;
      const sq = (rank << 4) | file;
      const isLight = (rank + file) % 2 === 1;

      const sqEl = document.createElement('div');
      sqEl.className = `square ${isLight ? 'light' : 'dark'}`;
      sqEl.dataset.sq = String(sq);

      if (lastMove && (lastMove.from === sq || lastMove.to === sq)) {
        sqEl.classList.add('last-move');
      }
      if (sq === selectedSq) {
        sqEl.classList.add('selected');
      }
      if (sq === checkedKingSq) {
        sqEl.classList.add('in-check');
      }
      if (legalTargets.has(sq)) {
        sqEl.classList.add(legalTargets.get(sq) ? 'legal-capture' : 'legal-quiet');
      }

      if (viewF === 0) {
        const rCoord = document.createElement('span');
        rCoord.className = 'coord coord-rank';
        rCoord.textContent = String(rank + 1);
        sqEl.appendChild(rCoord);
      }
      if (viewR === 7) {
        const fCoord = document.createElement('span');
        fCoord.className = 'coord coord-file';
        fCoord.textContent = String.fromCharCode(97 + file);
        sqEl.appendChild(fCoord);
      }

      const piece = board.squares[sq];
      if (piece !== EMPTY) {
        const ch = PIECE_CHARS[piece];
        const pEl = document.createElement('div');
        pEl.className = 'piece';
        pEl.innerHTML = PIECE_SVGS[ch];

        const canDrag = (piece & 8) === board.side && isHumanTurn() && !isSearching;
        pEl.draggable = canDrag;
        if (canDrag) {
          pEl.addEventListener('dragstart', (e) => {
            selectedSq = sq;
            legalFromSelected = board.generateLegalMoves().filter((m) => moveFrom(m) === sq);
            e.dataTransfer.setData('text/plain', String(sq));
            e.dataTransfer.effectAllowed = 'move';
            highlightDragTargets();
          });
          pEl.addEventListener('dragend', () => {
            selectedSq = -1;
            legalFromSelected = [];
            renderBoard();
          });
        }
        sqEl.appendChild(pEl);
      }

      sqEl.addEventListener('click', () => selectSquare(sq));
      sqEl.addEventListener('dragover', (e) => {
        e.preventDefault();
        sqEl.classList.add('drag-over');
      });
      sqEl.addEventListener('dragleave', () => {
        sqEl.classList.remove('drag-over');
      });
      sqEl.addEventListener('drop', (e) => {
        e.preventDefault();
        sqEl.classList.remove('drag-over');
        const fromSq = parseInt(e.dataTransfer.getData('text/plain'), 10);
        if (!Number.isNaN(fromSq) && fromSq !== sq) {
          tryUserMove(fromSq, sq);
        }
      });

      boardEl.appendChild(sqEl);
    }
  }
  renderArrows();
}

function highlightDragTargets() {
  const targets = new Map();
  for (const m of legalFromSelected) {
    targets.set(moveTo(m), moveCaptured(m) !== 0);
  }
  for (const sqEl of boardEl.children) {
    const sq = parseInt(sqEl.dataset.sq, 10);
    sqEl.classList.toggle('selected', sq === selectedSq);
    sqEl.classList.remove('legal-quiet', 'legal-capture');
    if (targets.has(sq)) {
      sqEl.classList.add(targets.get(sq) ? 'legal-capture' : 'legal-quiet');
    }
  }
}

function renderMoveHistory() {
  moveListEl.innerHTML = '';
  for (let i = 0; i < moveHistory.length; i += 2) {
    const row = document.createElement('div');
    row.className = 'move-row';
    const num = Math.floor(i / 2) + 1;
    const w = moveHistory[i];
    const b = moveHistory[i + 1];

    row.innerHTML = `
      <span class="move-num">${num}.</span>
      <span class="move-cell ${i === moveHistory.length - 1 ? 'latest' : ''}">${w ? w.san : ''}</span>
      <span class="move-cell ${i + 1 === moveHistory.length - 1 ? 'latest' : ''}">${b ? b.san : ''}</span>
    `;
    moveListEl.appendChild(row);
  }
  moveListEl.scrollTop = moveListEl.scrollHeight;
}

function renderStatusAndPlayers() {
  const status = board.getGameStatus();
  statusPill.classList.remove('check', 'gameover');

  if (status.over) {
    statusPill.classList.add('gameover');
    if (status.reason === 'checkmate') {
      const winnerLabel = status.winner === 'white' ? 'White wins' : 'Black wins';
      statusPill.textContent = `Checkmate — ${winnerLabel} (${status.result})`;
    } else {
      statusPill.textContent = `Draw — ${status.reason} (${status.result})`;
    }
  } else {
    const sideText = board.side === WHITE ? 'White to move' : 'Black to move';
    if (board.inCheck()) {
      statusPill.classList.add('check');
      statusPill.textContent = `${sideText} · Check!`;
    } else {
      statusPill.textContent = sideText;
    }
  }

  const whiteLabel = mode === 'white' ? 'You (White)' : mode === 'pvp' ? 'White' : 'Ketmon (White)';
  const blackLabel = mode === 'black' ? 'You (Black)' : mode === 'pvp' ? 'Black' : 'Ketmon (Black)';
  topPlayerName.textContent = flipped ? whiteLabel : blackLabel;
  bottomPlayerName.textContent = flipped ? blackLabel : whiteLabel;

  const startCounts = { [PAWN]: 8, [KNIGHT]: 2, [BISHOP]: 2, [ROOK]: 2, [QUEEN]: 1 };
  const curW = { 1: 0, 2: 0, 3: 0, 4: 0, 5: 0 };
  const curB = { 1: 0, 2: 0, 3: 0, 4: 0, 5: 0 };
  const vals = { 1: 1, 2: 3, 3: 3, 4: 5, 5: 9 };
  const symW = { 5: '♕', 4: '♖', 3: '♗', 2: '♘', 1: '♙' };
  const symB = { 5: '♛', 4: '♜', 3: '♝', 2: '♞', 1: '♟' };

  let matW = 0;
  let matB = 0;
  for (let i = 0; i < board.pieceCount[0]; i++) {
    const t = board.squares[board.pieceList[0][i]] & 7;
    if (curW[t] !== undefined) { curW[t]++; matW += vals[t]; }
  }
  for (let i = 0; i < board.pieceCount[1]; i++) {
    const t = board.squares[board.pieceList[1][i]] & 7;
    if (curB[t] !== undefined) { curB[t]++; matB += vals[t]; }
  }

  let capByWhite = '';
  let capByBlack = '';
  for (const t of [QUEEN, ROOK, BISHOP, KNIGHT, PAWN]) {
    capByWhite += symB[t].repeat(Math.max(0, startCounts[t] - curB[t]));
    capByBlack += symW[t].repeat(Math.max(0, startCounts[t] - curW[t]));
  }
  const diff = matW - matB;
  const whiteHtml = capByWhite + (diff > 0 ? `<span class="mat-badge">+${diff}</span>` : '');
  const blackHtml = capByBlack + (diff < 0 ? `<span class="mat-badge">+${-diff}</span>` : '');

  topCaptured.innerHTML = flipped ? whiteHtml : blackHtml;
  bottomCaptured.innerHTML = flipped ? blackHtml : whiteHtml;

  fenInput.value = board.toFen();
}

function renderAll() {
  evalBarEl.classList.toggle('flipped', flipped);
  renderBoard();
  renderMoveHistory();
  renderStatusAndPlayers();
}

function startNewGame(fen = START_FEN) {
  stopEngine();
  startFen = fen;
  board.loadFen(fen);
  moveHistory = [];
  selectedSq = -1;
  legalFromSelected = [];
  liveLines = [];
  promoOverlay.classList.add('hidden');
  fetch('/api/newgame', { method: 'POST' }).catch(() => {});

  updateEvalBar(0, false, null);
  depthPill.textContent = 'DEPTH —';
  statDepth.textContent = '—';
  statNodes.textContent = '—';
  statNps.textContent = '—';
  renderEmptySuggestionRows();

  renderAll();
  if (isEngineTurn()) {
    requestEngineMove();
  } else {
    startBackgroundAnalysis();
  }
}

function undoMove() {
  stopEngine();
  if (moveHistory.length === 0) return;
  const pliesToUndo = (mode === 'white' || mode === 'black') && isHumanTurn() && moveHistory.length >= 2 ? 2 : 1;
  for (let i = 0; i < pliesToUndo && moveHistory.length > 0; i++) {
    board.unmakeMove();
    moveHistory.pop();
  }
  selectedSq = -1;
  legalFromSelected = [];
  liveLines = [];
  renderAll();
  if (isHumanTurn()) startBackgroundAnalysis();
}

// Event Listeners
document.getElementById('btnNewGame').addEventListener('click', () => startNewGame(START_FEN));
document.getElementById('btnUndo').addEventListener('click', undoMove);
document.getElementById('btnFlip').addEventListener('click', () => {
  flipped = !flipped;
  renderAll();
});
document.getElementById('btnMoveNow').addEventListener('click', () => {
  if (!board.getGameStatus().over) requestEngineMove();
});

btnToggleCoach.addEventListener('click', () => {
  coachEnabled = !coachEnabled;
  btnToggleCoach.textContent = coachEnabled ? 'Arrows: ON' : 'Arrows: OFF';
  btnToggleCoach.classList.toggle('active', coachEnabled);
  if (coachEnabled) {
    if (isHumanTurn() && !isSearching) startBackgroundAnalysis();
  } else {
    if (isAnalyzing) stopEngine();
    liveLines = [];
    renderArrows();
    coachMeta.textContent = 'Paused';
    renderEmptyCoachSlots('Suggestions off');
  }
});

modeSelect.addEventListener('change', () => {
  mode = modeSelect.value;
  if (mode === 'black') flipped = true;
  else if (mode === 'white') flipped = false;
  stopEngine();
  liveLines = [];
  renderAll();
  if (isEngineTurn()) requestEngineMove();
  else startBackgroundAnalysis();
});

document.getElementById('btnLoadFen').addEventListener('click', () => {
  const f = fenInput.value.trim();
  if (!f) return;
  try {
    new Board(f);
    startNewGame(f);
  } catch (err) {
    alert(`Invalid FEN: ${err.message}`);
  }
});

document.querySelectorAll('[data-fen]').forEach((btn) => {
  btn.addEventListener('click', () => {
    startNewGame(btn.dataset.fen);
  });
});

document.getElementById('btnCopyPgn').addEventListener('click', async () => {
  const parts = [];
  for (let i = 0; i < moveHistory.length; i += 2) {
    const n = Math.floor(i / 2) + 1;
    parts.push(`${n}. ${moveHistory[i].san}${moveHistory[i + 1] ? ' ' + moveHistory[i + 1].san : ''}`);
  }
  try {
    await navigator.clipboard.writeText(parts.join(' '));
  } catch {
    // ignore clipboard permission errors
  }
});

// Initialize & start live background suggestions right away
renderAll();
startBackgroundAnalysis();
