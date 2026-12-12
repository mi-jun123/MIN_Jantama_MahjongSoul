import { jpeg as encodeJpeg } from './live-jpeg.js';
import { createRiverTracker } from './live-river.js';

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
  return encodeJpeg(masked);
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
  let riverSlots = null;
  const tracker = createRiverTracker();
  let offer = null, refreshOffer = false;
  let frameRequest = null, decisionRequest = null;
  let nextRead = 0, validUntil = 0, tableMs = null;
  let lastHand = '', lastPrompt = '', waiting = false, sampledAt = -Infinity;
  let base = null, previous = null, signature = '', note = '', used = false;
  let lockedHand = '', correctedHand = '', pending = 0;
  let waitingKey = '', lockedWait = '';
  let detectedMelds = null, pendingMelds = '';
  let lastDisplay = '', displayingFacts = false, swapTimer = 0, swapUntil = 0;

  const handKey = hand => [...hand].sort().join(',');

  function combined() {
    // The hand band and table mask are read independently. Never append to
    // melds in an existing result, or count a just-called group twice.
    return detectedMelds ? {...context, melds: detectedMelds} : context;
  }

  function modelContext(effective) {
    // Preserve holes in a partially recognized river. A correction supplies
    // its own river without positions and must never inherit the old slots.
    return effective && !manual && context && riverSlots
      ? {...effective, river_slots: riverSlots} : effective || undefined;
  }

  function publishDiscard(state, effective) {
    const evidence = state.status === 'ready' && !state.prompts?.includes('win') ? {
      kind: 'discard', hand: state.hand, context: modelContext(effective),
      previous: previous || undefined, drawn: state.added || undefined,
      available: (state.prompts || []).filter(p => p === 'riichi'),
    } : null;
    publish(state, evidence);
  }

  function notify() {
    clearTimeout(swapTimer);
    swapTimer = 0;
    const message = detectedMelds && !context && tableMs !== null
      ? '已识别本人副露，宝牌与牌河未确认。' : note;
    const data = {enabled, manual, context: combined(), note: message, used, tableMs, offer,
      ownLocked: Boolean(lockedWait && waitingKey === lockedWait)};
    // An unchanged read with slightly different timing must not repaint the
    // facts or change their status. Still clear the time when a read fails.
    const key = JSON.stringify({...data, tableMs: Number.isFinite(tableMs)});
    if (lastDisplay === key) return;
    lastDisplay = key;
    displayingFacts = Boolean(enabled && !used && data.context);
    onTable(data);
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

  function reset(temporary = false, replacing = false) {
    tracker.reset();
    riverSlots = null;
    refreshOffer = false;
    frameRequest?.abort();
    frameRequest = null;
    clearDecision();
    clearMelds();
    base = previous = null;
    offer = null;
    waitingKey = '';
    if (!temporary) lockedWait = lockedHand = correctedHand = '';
    if (!temporary || !manual) {
      context = null;
      manual = false;
    }
    lastHand = lastPrompt = '';
    waiting = false;
    sampledAt = -Infinity;
    nextRead = validUntil = 0;
    tableMs = null;
    note = '';
    if (replacing && displayingFacts) {
      // Both decisions and evidence were discarded above. Only defer the
      // visible clear of unscored facts while the new mask is in flight.
      // Rapid changes cannot restart the deadline indefinitely.
      if (!swapTimer) {
        swapUntil = performance.now() + 140;
        swapTimer = setTimeout(notify, 140);
      }
    } else notify();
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
    } else publishDiscard(base, null);
  }

  function handOnly() {
    clearDecision();
    fallback();
  }

  // A river alone cannot establish a response window. A confirmed button
  // must coincide with a marked discard or one verified new river slot.
  async function respond(effective) {
    const available = base.prompts.filter(p => p === 'chi' || p === 'pon');
    if (!enabled || !offer || !available.length || base.prompts.includes('win') ||
        (available.includes('chi') && offer.seat !== 3) ||
        effective.riichi?.[0] || lockedWait || effective.rivers?.[offer.seat]?.at(-1) !== offer.tile) {
      handOnly();
      return;
    }
    const entry = {hand: base.hand, offered: offer.tile, seat: offer.seat,
      in_river: true, available, context: effective};
    const body = JSON.stringify(entry);
    const key = JSON.stringify([body, riverSlots]);
    if (key === signature) return;
    clearDecision();
    signature = key;
    const request = decisionRequest = new AbortController();
    fallback();
    try {
      const {advice} = await post('call', body, request);
      if (request !== decisionRequest) return;
      used = Boolean(advice && advice.action !== 'check');
      if (advice) publish({...base, call_advice: advice}, used
        ? {...entry, kind: 'call', context: modelContext(effective)} : null);
    } catch {
      if (request === decisionRequest) handOnly();
    } finally {
      if (request === decisionRequest) decisionRequest = null;
      notify();
    }
  }

  async function rank() {
    const effective = combined();
    if (!base || !effective) return;
    if (base.status === 'waiting') return respond(effective);
    const locked = effective.riichi?.[0];
    if (locked) lockedHand = handKey(base.hand);
    if (!locked && lockedHand && base.status === 'ready') {
      // A missing marker on a later frame is not evidence that riichi ended.
      context = null;
      clearMelds();
      note = '立直标记暂未确认，可手动校正。';
      handOnly();
      notify();
      return;
    }
    const body = JSON.stringify({hand: base.hand, previous: previous || undefined, context: effective});
    const key = JSON.stringify([body, riverSlots, base.prompts, base.added]);
    if (signature === key) return;
    clearDecision();
    signature = key;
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
      const decision = {...state, added: base.added, ms: base.ms, prompts: base.prompts};
      if (lockedHand && state.status === 'ready') fallback();
      else if (used) publishDiscard(decision, effective);
      else publish(decision);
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

  // The table and the second matching hand frame can arrive in either order.
  // Keep only the key of the 13 concealed tiles, never the river or markers.
  function rememberRiichi() {
    if (enabled && waitingKey && context?.riichi?.[0]) lockedWait = waitingKey;
  }

  function observe(state, prior, confirmedWaiting = false) {
    waitingKey = '';
    if (state.status !== 'ready' && state.status !== 'complete') {
      if (state.status === 'error') obscured();
      if (confirmedWaiting) {
        lockedHand = '';
        if (manual) reset();
        if (enabled && state.hand.length === 13) waitingKey = handKey(state.hand);
        if (waitingKey !== lockedWait) lockedWait = '';
        rememberRiichi();
        if (enabled && state.prompts?.some(p => p === 'chi' || p === 'pon')) {
          base = state;
          previous = null;
          if (combined()) rank();
          else handOnly();
          return;
        }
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
    if (swapTimer) notify(); // No old table may accompany an actionable hand.
    if (manual && correctedHand !== key) reset();
    // added is the verified multiset difference from the previous stable
    // wait. Sorting keeps a red five distinct from its ordinary counterpart.
    if (enabled && lockedWait && state.hand.length === 14 &&
        state.hand.some((_, i) => handKey(state.hand.filter((_, n) => i !== n)) === lockedWait)) {
      lockedHand = key;
    } else if (lockedHand !== key) {
      lockedHand = lockedWait = '';
    }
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
    tracker.reset();
    riverSlots = null;
    refreshOffer = false;
    offer = null;
    frameRequest?.abort();
    frameRequest = null;
    manual = Boolean(input);
    correctedHand = input ? handKey(base.hand) : '';
    waitingKey = lockedWait = '';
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
    // In picture-in-picture the opener's timer can be throttled. The active
    // sampler also enforces the deadline while a replacement is in flight.
    if (swapTimer && now >= swapUntil) notify();
    if (validUntil && now >= validUntil) {
      tracker.reset();
      riverSlots = null;
      context = null;
      offer = null;
      tableMs = null;
      validUntil = 0;
      note = '桌况已过期，等待重新识别。';
      handOnly();
      if (detectedMelds) rank();
      notify();
    }
    if (frameRequest || now < nextRead) return;
    sampledAt = now;
    nextRead = now + (waiting ? 480 : 1200);
    const request = frameRequest = new AbortController();
    try {
      const jpeg = await tableImage(frame, bounds);
      if (request !== frameRequest) return;
      if (jpeg) {
        const data = await post('table', jpeg, request);
        if (request !== frameRequest) return;
        if (performance.now() - now >= 2200) throw Error('桌况已过期');
        context = data.context;
        riverSlots = context && data.river_slots || null;
        const prompts = lastPrompt ? lastPrompt.split(',') : [];
        const inferred = tracker.observe(context && {...context, river_slots: data.river_slots},
          now, prompts);
        const marked = data.offer || data.glow;
        const candidate = marked || inferred;
        // Never break a tie between incompatible cues, even for a legal pon.
        const conflict = marked && inferred &&
          (marked.seat !== inferred.seat || marked.tile !== inferred.tile);
        offer = !conflict && candidate && [1, 2, 3].includes(candidate.seat) &&
          context?.rivers?.[candidate.seat]?.at(-1) === candidate.tile ? candidate : null;
        rememberRiichi();
        tableMs = data.ms;
        note = data.note || '';
        validUntil = now + 2200;
      } else {
        tracker.reset();
        riverSlots = null;
        context = null;
        offer = null;
        tableMs = null;
        note = '手牌窄图缺少桌面，请导入整张截图或手动补录。';
      }
    } catch {
      if (request !== frameRequest) return;
      tracker.reset();
      riverSlots = null;
      context = null;
      offer = null;
      tableMs = null;
      note = '本机桌面识别暂不可用，已清除宝牌、牌河与立直标记。';
    }
    if (request !== frameRequest) return;
    frameRequest = null;
    if (combined()) rank();
    else handOnly();
    notify();
  }

  function invalidateOffer() {
    refreshOffer = true;
    offer = null;
    frameRequest?.abort();
    frameRequest = null;
    clearDecision();
  }

  function needsFrame(key, prompt, isWaiting) {
    if (lastHand === key && lastPrompt === prompt && !refreshOffer) return false;
    // The first observation can share the video loop's initial mask. Every
    // changed hand needs its own mask, even during the normal polling interval.
    const refresh = enabled && (refreshOffer || Boolean(lastHand) || performance.now() - sampledAt > 300);
    if (refresh && lastHand === key) {
      // Preserve the last readable river across a button change on the
      // same hand. Discard its old action and require a fresh table mask.
      invalidateOffer();
      nextRead = 0;
      if (base?.status === 'waiting') base = null;
    } else if (refresh) reset(true, true);
    refreshOffer = false;
    waiting = isWaiting;
    lastPrompt = prompt;
    if (waiting) nextRead = Math.min(nextRead, sampledAt + 480);
    lastHand = key;
    return refresh;
  }

  return {reset, obscured, observe, enable, apply, inspect, needsFrame, readMelds, invalidateOffer,
    get enabled() { return enabled; }};
}
