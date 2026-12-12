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

  function notify() {
    onTable({enabled, manual, context, note, used, tableMs});
  }

  function clearDecision() {
    decisionRequest?.abort();
    decisionRequest = null;
    signature = '';
    used = false;
  }

  function reset() {
    frameRequest?.abort();
    frameRequest = null;
    clearDecision();
    base = previous = context = null;
    lastHand = '';
    sampledAt = -Infinity;
    manual = false;
    nextRead = validUntil = 0;
    tableMs = null;
    note = '';
    notify();
  }

  function handOnly() {
    clearDecision();
    if (base) publish(base);
  }

  async function rank() {
    if (!base || !context) return;
    const body = JSON.stringify({hand: base.hand, previous: previous || undefined, context});
    if (signature === body) return;
    clearDecision();
    signature = body;
    const request = decisionRequest = new AbortController();
    const locked = context.riichi?.[0];
    let fallback;
    if (locked) {
      publish({...base, status: 'checking', candidates: [], message: '本人已立直，暂停常规舍牌建议。'});
    } else {
      // A slow optional request must not block hand-only advice. The base
      // recommendation already includes any current kuikae restrictions.
      fallback = setTimeout(() => {
        if (request === decisionRequest) publish(base);
      }, 120);
    }
    try {
      const state = await post('hand', body, request);
      if (request !== decisionRequest) return;
      used = Boolean(state.context_used);
      if (!used) {
        context = null;
        manual = false;
        signature = '';
        note = '桌况未通过核对，本次未计入。';
      }
      publish({...state, added: base.added, ms: base.ms});
    } catch {
      if (request !== decisionRequest) return;
      context = null;
      manual = false;
      note = '桌况核对失败，已清除桌况。';
      handOnly();
    } finally {
      clearTimeout(fallback);
      if (request === decisionRequest) decisionRequest = null;
      notify();
    }
  }

  function observe(state, prior) {
    if (state.status !== 'ready' && state.status !== 'complete') {
      if (state.status === 'error') reset();
      if (base) {
        clearDecision();
        base = previous = null;
        if (manual) {
          manual = false;
          context = null;
          note = '';
        }
        notify();
      }
      publish(state);
      return;
    }
    base = state;
    previous = prior;
    if (context) rank();
    else publish(state);
  }

  function enable(active, input = null) {
    enabled = active;
    frameRequest?.abort();
    frameRequest = null;
    manual = Boolean(input);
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
      note = '本机桌面识别暂不可用，已清除桌况。';
    }
    if (request !== frameRequest) return;
    frameRequest = null;
    if (context) rank();
    else handOnly();
    notify();
  }

  function needsFrame(key) {
    if (lastHand === key) return false;
    // A hand change usually triggered a read in the video loop already.
    // A changed recognition without a large pixel change must also invalidate
    // the previous table, even during the normal 1.2 second polling interval.
    const refresh = enabled && (Boolean(lastHand) || performance.now() - sampledAt > 300);
    if (refresh) reset();
    lastHand = key;
    return refresh;
  }

  return {reset, observe, enable, apply, inspect, needsFrame};
}
