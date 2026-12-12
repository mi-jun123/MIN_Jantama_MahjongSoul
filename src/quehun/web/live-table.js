// Table recognition is opt-in and independent of the hand loop. Never draw a
// full tab to the output canvas. Copy only the two public areas of the table.
function tableImage(frame, [x, y, width, height, rowOnly]) {
  if (rowOnly) return null;
  const aspect = 16 / 9;
  const w = Math.min(width, height * aspect);
  const h = w / aspect;
  const left = x + (width - w) / 2;
  const top = y + (height - h) / 2;
  const masked = document.createElement('canvas');
  masked.width = 1440;
  masked.height = 810;
  const ctx = masked.getContext('2d', {alpha: false});
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, 1440, 810);
  // Round the central boundaries inward. The narrower strip above the
  // central rectangle captures only the opposite player's third river row.
  const regions = [[0, 0, 288, 162], [360, 146, 720, 518], [504, 88, 432, 58]];
  for (const [dx, dy, dw, dh] of regions) {
    ctx.drawImage(frame, left + dx * w / 1440, top + dy * h / 810,
      dw * w / 1440, dh * h / 810, dx, dy, dw, dh);
  }
  return new Promise(resolve => masked.toBlob(resolve, 'image/jpeg', 0.94));
}

async function post(kind, body, controller) {
  const timeout = setTimeout(() => controller.abort(), 1800);
  try {
    const response = await fetch('/api/live/' + kind, {
      method: 'POST', cache: 'no-store', credentials: 'omit', body,
      signal: controller.signal,
      headers: {'Content-Type': kind === 'table' ? 'image/jpeg' : 'application/json'},
    });
    if (!response.ok) throw Error('无法分析桌面');
    return await response.json();
  } finally {
    clearTimeout(timeout);
  }
}

export function createTable({publish, onTable}) {
  let enabled = false, manual = false, context = null;
  let frameRequest = null, decisionRequest = null;
  let nextRead = 0, validUntil = 0, tableMs = null;
  let lastHand = '', sampledAt = -Infinity;
  let base = null, previous = null, signature = '', note = '', used = false;
  let lockedHand = '', correctedHand = '', pending = 0;
  let detectedMelds = null, pendingMelds = '';

  const handKey = hand => [...hand].sort().join(',');

  function combined() {
    // The hand band and table mask are read independently. Never append to
    // melds in an existing result, or count a just-called group twice.
    return detectedMelds ? {...context, melds: detectedMelds} : context;
  }

  function notify() {
    const message = detectedMelds && !context && tableMs !== null
      ? '已识别本人副露，宝牌与牌河未确认。' : note;
    onTable({enabled, manual, context: combined(), note: message, used, tableMs});
  }

  function clearDecision() {
    clearTimeout(pending);
    decisionRequest?.abort();
    decisionRequest = null;
    signature = '';
    used = false;
  }

  function clearMelds() {
    detectedMelds = null;
    pendingMelds = '';
  }

  // This must run on the original /frame result before any kuikae result
  // replaces it. A live reading needs two consecutive matching observations.
  function readMelds(state, tiles, single = false) {
    if (!enabled) return false;
    let key = '';
    const length = state.hand?.length;
    const shortHand = state.status === 'waiting' ? [1, 4, 7, 10] : [2, 5, 8, 11];
    if (['ready', 'complete', 'waiting'].includes(state.status) && shortHand.includes(length)
        && Array.isArray(tiles) && tiles.length >= 3 && tiles.length <= 4 * Math.floor((14 - length) / 3)
        && tiles.every(t => typeof t === 'string' && /^(?:[1-9][mps]|5[mps]r|[ESWNPFC])$/.test(t))) {
      key = state.hand.join(',') + '|' + handKey(tiles);
    }
    const confirmed = Boolean(key && (single || key === pendingMelds));
    pendingMelds = key;
    if (confirmed !== Boolean(detectedMelds)) {
      clearDecision();
      detectedMelds = confirmed ? tiles : null;
      notify();
    }
    return Boolean(key && !confirmed);
  }

  function reset(temporary = false) {
    frameRequest?.abort();
    frameRequest = null;
    clearDecision();
    clearMelds();
    base = previous = null;
    if (!temporary) lockedHand = correctedHand = '';
    if (!temporary || !manual) {
      context = null;
      manual = false;
    }
    lastHand = '';
    sampledAt = -Infinity;
    nextRead = validUntil = 0;
    tableMs = null;
    note = '';
    notify();
  }

  // Drop every automatic observation and pending request, but losing a frame
  // cannot revoke riichi or undo an explicit correction for this same hand.
  function obscured() {
    reset(true);
  }

  function fallback() {
    if (!base) return;
    if (lockedHand && base.status === 'ready') {
      publish({...base, status: 'checking', candidates: [], selfBlocked: true,
        context_used: false, message: '本人立直状态待核对，暂停切牌建议。', note: ''});
    } else publish(base);
  }

  function handOnly() {
    clearDecision();
    fallback();
  }

  async function rank() {
    const effective = combined();
    if (!base || !effective) return;
    const locked = effective.riichi?.[0];
    if (locked) lockedHand = handKey(base.hand);
    if (!locked && lockedHand && base.status === 'ready') {
      // A missing marker on a later frame is not evidence that riichi ended.
      context = null;
      clearMelds();
      note = '立直标记暂未确认，可手动校正。';
      handOnly();
      return;
    }
    const body = JSON.stringify({hand: base.hand, previous: previous || undefined, context: effective});
    if (signature === body) return;
    clearDecision();
    signature = body;
    const request = decisionRequest = new AbortController();
    if (locked) {
      publish({...base, status: 'checking', candidates: [], message: '本人已立直，暂停常规舍牌建议。'});
    } else {
      // A slow optional request must not block hand-only advice. The base
      // recommendation already includes any current kuikae restrictions.
      pending = setTimeout(() => {
        if (request === decisionRequest) fallback();
      }, 120);
    }
    try {
      const state = await post('hand', body, request);
      if (request !== decisionRequest) return;
      used = Boolean(state.context_used);
      if (!used) {
        context = null;
        clearMelds();
        manual = manual && Boolean(lockedHand);
        signature = '';
        note = '桌况未通过核对，本次未计入。';
      }
      if (lockedHand && state.status === 'ready') fallback();
      else publish({...state, added: base.added, ms: base.ms});
    } catch {
      if (request !== decisionRequest) return;
      context = null;
      clearMelds();
      manual = manual && Boolean(lockedHand);
      note = '桌况核对失败，已清除桌况。';
      handOnly();
    } finally {
      if (request === decisionRequest) {
        clearTimeout(pending);
        decisionRequest = null;
      }
      notify();
    }
  }

  function observe(state, prior, confirmedWaiting = false) {
    if (state.status !== 'ready' && state.status !== 'complete') {
      if (state.status === 'error') obscured();
      if (confirmedWaiting) {
        lockedHand = '';
        if (manual) reset();
      }
      if (base) {
        clearDecision();
        base = previous = null;
        notify();
      }
      publish(state);
      return;
    }
    const key = handKey(state.hand);
    if (manual && correctedHand !== key) reset();
    if (lockedHand !== key) lockedHand = '';
    base = state;
    previous = prior;
    if (combined()) rank();
    else if (enabled && frameRequest && !lockedHand) {
      // The hand and table are read concurrently. Allow a short time for the
      // first table result before displaying an otherwise unrestricted move.
      clearTimeout(pending);
      const request = frameRequest;
      pending = setTimeout(() => {
        if (request === frameRequest && base === state) fallback();
      }, 120);
    } else fallback();
  }

  function enable(active, input = null) {
    enabled = active;
    frameRequest?.abort();
    frameRequest = null;
    manual = Boolean(input);
    correctedHand = input ? handKey(base.hand) : '';
    if (!active) lockedHand = '';
    clearMelds();
    context = input;
    nextRead = validUntil = 0;
    tableMs = null;
    note = '';
    if (manual) {
      clearDecision();
      rank();
    } else handOnly();
    notify();
  }

  function apply(contextInput, expected) {
    if (!base || base.hand.join(',') !== expected) return false;
    enable(false, contextInput);
    return true;
  }

  async function inspect(frame, bounds) {
    if (!enabled) return;
    const now = performance.now();
    if (validUntil && now >= validUntil) {
      context = null;
      tableMs = null;
      validUntil = 0;
      note = '桌况已过期，等待重新识别。';
      handOnly();
      if (detectedMelds) rank();
      notify();
    }
    if (frameRequest || now < nextRead) return;
    sampledAt = now;
    nextRead = now + 1200;
    const request = frameRequest = new AbortController();
    try {
      const jpeg = await tableImage(frame, bounds);
      if (request !== frameRequest) return;
      if (jpeg) {
        const data = await post('table', jpeg, request);
        if (request !== frameRequest) return;
        if (performance.now() - now >= 2200) throw Error('桌况已过期');
        context = data.context;
        tableMs = data.ms;
        note = data.note || '';
        validUntil = now + 2200;
      } else {
        context = null;
        tableMs = null;
        note = '手牌窄图缺少桌面，请导入整张截图或手动补录。';
      }
    } catch {
      if (request !== frameRequest) return;
      context = null;
      tableMs = null;
      note = '本机桌面识别暂不可用，已清除宝牌、牌河与立直标记。';
    }
    if (request !== frameRequest) return;
    frameRequest = null;
    if (combined()) rank();
    else handOnly();
    notify();
  }

  function needsFrame(key) {
    if (lastHand === key) return false;
    // A hand change usually triggered a read in the video loop already.
    // A changed recognition without a large pixel change must also invalidate
    // the previous table, even during the normal 1.2 second polling interval.
    const refresh = enabled && (Boolean(lastHand) || performance.now() - sampledAt > 300);
    if (refresh) obscured();
    lastHand = key;
    return refresh;
  }

  return {reset, obscured, observe, enable, apply, inspect, needsFrame, readMelds};
}
