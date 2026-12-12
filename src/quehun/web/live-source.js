// The stream stays in this browser. Only the selected band goes to loopback.
// Every switch invalidates in-flight responses, even if an old fetch finishes later.
import { createTable } from './live-table.js';
import { jpeg } from './live-jpeg.js';

const initial = {
  source: 'idle', sharing: false, status: 'idle', hand: [], candidates: [], note: '', ms: null,
  message: '先打开网页版雀魂，再共享它的标签页。支持默认牌面和猫咪牌面。',
};
// Poll only the frame counter between arrivals. At 12 fps, checking twice per
// frame keeps scheduling jitter below ~40 ms even with an inactive opener.
const samplePeriod = 40;
const recheckPeriod = 1500;
const staleAfter = 2200;
const loading = '正在识别手牌…';

const thumbWidth = 384, thumbHeight = 48;

function changedPixel(a, b, i, j) {
  const r = a[i], g = a[i + 1], blue = a[i + 2];
  const r0 = b[j], g0 = b[j + 1], blue0 = b[j + 2];
  if (Math.max(r + g + blue, r0 + g0 + blue0) < 390) return false;
  return Math.abs(r - r0) + Math.abs(g - g0) + Math.abs(blue - blue0) >= 120;
}

function tileBottom(pixels, x) {
  // The lifted tile's top can lie above this thumbnail. Its lower edge stays
  // fully visible and gives the same displacement even during the animation.
  for (let y = thumbHeight - 1; y >= 0; y--) {
    const i = (y * thumbWidth + x) * 4;
    if (Math.min(pixels[i], pixels[i + 1], pixels[i + 2]) >= 150) return y;
  }
  return -1;
}

function shiftedDifference(current, baseline, x, shift) {
  let difference = 0;
  for (let y = Math.max(0, shift); y < thumbHeight + Math.min(0, shift); y++) {
    const i = (y * thumbWidth + x) * 4;
    if (changedPixel(current, baseline, i, i - shift * thumbWidth * 4)) difference++;
  }
  return difference;
}

// A hovered tile moves vertically. Validate that the light face still exists
// and that reversing this small displacement aligns its ink as well.
function looksLifted(current, baseline, columns) {
  let moved = 0, changes = 0, residual = 0;
  for (let x = 0; x < thumbWidth; x++) {
    if (columns[x] < 2) continue;
    const a = tileBottom(current, x), b = tileBottom(baseline, x);
    if (a < 0 && b < 0) continue; // Border between two faces.
    const shift = a - b;
    if (a < 0 || b < 0 || Math.abs(shift) > 14) return false;
    changes += columns[x];
    if (!shift) {
      residual += columns[x];
      continue;
    }
    if (++moved > 48) return false;
    // Downsampling can round the edge and the glyph in opposite directions.
    residual += Math.min(...[shift - 1, shift, shift + 1].map(offset =>
      shiftedDifference(current, baseline, x, offset)
    ));
  }
  return moved >= 5 && residual < changes * 0.45;
}

// Only a tall run of neutral paper belongs to an upright tile. Blinking
// network bars, the countdown, felt effects and coloured tile backs can all
// change inside the preview without changing the hand. Use both frames so
// a disappearing tile (including the drawn tile) is detected immediately.
function paperBounds(pixels) {
  const top = new Uint8Array(thumbWidth).fill(thumbHeight);
  const bottom = new Uint8Array(thumbWidth);
  const count = new Uint8Array(thumbWidth);
  for (let i = 0; i < pixels.length; i += 4) {
    const r = pixels[i], g = pixels[i + 1], b = pixels[i + 2];
    const low = Math.min(r, g, b);
    if (low < 148 || Math.max(r, g, b) - low > 52) continue;
    const x = (i / 4) % thumbWidth, y = Math.floor(i / (4 * thumbWidth));
    if (!count[x]++) top[x] = y;
    bottom[x] = y;
  }
  for (let x = 0; x < thumbWidth; x++) {
    if (count[x] < 10 || bottom[x] - top[x] < 23) top[x] = thumbHeight;
  }
  return {top, bottom};
}

// Local patches catch a single changed glyph among thirteen identical tiles.
function handChange(current, baseline) {
  if (!baseline) return 'change';
  const patches = new Uint16Array(thumbWidth / 16);
  const columns = new Uint8Array(thumbWidth);
  let before, after, outside = 0;
  for (let i = 0; i < current.length; i += 4) {
    if (!changedPixel(current, baseline, i, i)) continue;
    before ??= paperBounds(baseline);
    after ??= paperBounds(current);
    const x = (i / 4) % thumbWidth;
    const y = Math.floor(i / (4 * thumbWidth));
    if ((y < before.top[x] || y > before.bottom[x]) &&
        (y < after.top[x] || y > after.bottom[x])) {
      outside++;
      continue;
    }
    columns[x]++;
    patches[x >> 4]++;
  }
  // A weak signal still requests a re-read. It cannot clear the panel or
  // cancel a pending decision on its own.
  if (!patches.some(count => count >= 12)) return outside >= 12 ? 'review' : 'same';
  return looksLifted(current, baseline, columns) ? 'lift' : 'change';
}

function contentBounds(frame, w, h, probe) {
  // Ignore large black bars when a game is letterboxed in a non-16:9 tab.
  // Never assume that a dark area of the actual game is padding.
  if (h < w * 0.25) return [0, 0, w, h, true];
  const expected = 16 / 9;
  const rh = Math.round(w / expected);
  const rw = Math.round(h * expected);
  if (Math.abs(w / h - expected) < 0.04) return [0, 0, w, h, false];
  const horizontal = h > rh;
  const pad = Math.floor(((horizontal ? h - rh : w - rw)) / 2);
  if (pad < 3) return [0, 0, w, h, false];
  const context = probe.getContext('2d', {willReadFrequently: true});
  const dark = (x, y, width, height) => {
    context.drawImage(frame, x, y, width, height, 0, 0, 24, 12);
    const pixels = context.getImageData(0, 0, 24, 12).data;
    let black = 0;
    for (let i = 0; i < pixels.length; i += 4) {
      if (Math.max(pixels[i], pixels[i+1], pixels[i+2]) < 26) black++;
    }
    return black >= 265;
  };
  const margin = Math.floor(pad * 0.8);
  if (horizontal && dark(0, 0, w, margin) && dark(0, h - margin, w, margin)) {
    return [0, pad, w, rh, false];
  }
  if (!horizontal && dark(0, 0, margin, h) && dark(w - margin, 0, margin, h)) {
    return [pad, 0, rw, h, false];
  }
  return [0, 0, w, h, false];
}

// An extra tile is a visual observation. It is never proof of the particular
// game event that produced it. Compare multisets so red fives and duplicate
// tiles survive re-sorting. Do not assume that the rightmost tile was drawn.
function addedTile(before, after) {
  if (!before || after.length !== before.length + 1) return null;
  const remaining = [...after];
  for (const tile of before) {
    const index = remaining.indexOf(tile);
    if (index < 0) return null;
    remaining.splice(index, 1);
  }
  return remaining[0];
}

export function createSource({canvas, onState, onTable = () => {}}) {
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  const probe = document.createElement('canvas');
  probe.width = 24;
  probe.height = 12;
  const thumb = document.createElement('canvas');
  thumb.width = thumbWidth;
  thumb.height = thumbHeight;
  const pixels = thumb.getContext('2d', {alpha: false, willReadFrequently: true});
  // Monitor the action buttons inside the existing selected hand strip.
  // A prompt can appear while all thirteen upright tiles remain unchanged.
  const buttons = document.createElement('canvas');
  buttons.width = 88;
  buttons.height = 12;
  const buttonPixels = buttons.getContext('2d', {willReadFrequently: true});
  let lastButtons = null, lastPrompt = '';
  let stream = null, still = null, timer = null;
  let epoch = 0, controller = null, previous = '', paused = false;
  let top = 0.72, bottom = 1, source = 'idle', lastTime = -1, lastFrame = 0;
  let baseline = null, revision = 0, frame = 0, sent = 0, busy = false;
  let recheckAt = 0, expiresAt = 0, retryAt = 0, lastReview = 0;
  let waitingHand = null, decisionHand = '', extra = null, callResult = null, callPrior = null;
  let historyUntil = 0;
  function clearHistory() {
    waitingHand = null;
    decisionHand = '';
    extra = null;
    callResult = null;
    callPrior = null;
    historyUntil = 0;
  }
  let lastKey = '', display = initial;
  const publish = (update, evidence = null) => {
    const state = {...initial, source, sharing: !!stream, ...update};
    // Avoid replacing focusable tiles or repeating screen reader announcements.
    const key = JSON.stringify([{...state, ms: null}, evidence]);
    if (key !== lastKey) {
      lastKey = key;
      display = state;
      onState(state, evidence);
    }
  };
  const table = createTable({publish, onTable});
  const emit = table.observe;

  function cancelSample() {
    if (timer) timer.owner.clearTimeout(timer.id);
    timer = null;
  }

  function invalidate(sameView = false) {
    epoch++;
    table.reset(sameView);
    // A cancelled edit cannot undo an already confirmed call. Retain only
    // the restricted result for this exact ordered hand until its original
    // deadline. Never infer a draw or a new call across a capture pause.
    if (sameView && callPrior && callResult && historyUntil > performance.now()) {
      waitingHand = extra = null;
    } else clearHistory();
    cancelSample();
    controller?.abort();
    baseline = null;
    lastButtons = null;
    lastPrompt = '';
    revision = frame = sent = recheckAt = expiresAt = retryAt = lastReview = 0;
    busy = false;
    previous = '';
    lastTime = -1;
    lastFrame = performance.now();
  }

  function release() {
    invalidate();
    for (const track of stream?.getTracks() ?? []) track.stop();
    stream = null;
    video.pause();
    video.srcObject = null;
    still?.close();
    still = null;
    paused = false;
    canvas.width = 0;
    canvas.height = 0;
    source = 'idle';
  }

  function stop() {
    release();
    emit({status: 'idle', message: '共享已停止。重新选择雀魂标签页后开始识别。'});
  }

  function draw(frame, w, h) {
    const bounds = contentBounds(frame, w, h, probe);
    const [x, y, width, height, rowOnly] = bounds;
    const from = rowOnly ? 0 : top, to = rowOnly ? 1 : bottom;
    const start = y + Math.round(height * from);
    const size = y + Math.round(height * to) - start;
    const scale = Math.min(1, (stream ? 1440 : 1920) / width, 1080 / size);
    const targetWidth = Math.round(width * scale), targetHeight = Math.round(size * scale);
    if (canvas.width !== targetWidth) canvas.width = targetWidth;
    if (canvas.height !== targetHeight) canvas.height = targetHeight;
    canvas.getContext('2d', {alpha: false}).drawImage(frame, x, start, width, size,
      0, 0, targetWidth, targetHeight);
    // Default band is 72–100%. Watch the bottom 15% of the full board,
    // or all of a manually narrowed strip. The recognizer sees the full band.
    if (!stream) {
      table.inspect(frame, bounds);
      return;
    }
    const tail = rowOnly ? 0 : Math.max(0, targetHeight - Math.round(height * scale * 0.15));
    pixels.drawImage(canvas, 0, tail, targetWidth, targetHeight - tail, 0, 0, thumb.width, thumb.height);
    let buttonChange = false;
    if (!rowOnly && from <= 0.72 && to >= 0.82) {
      const startY = (0.72 - from) / (to - from) * targetHeight;
      buttonPixels.drawImage(canvas, targetWidth * 0.30, startY,
        targetWidth * 0.46, targetHeight * 0.10 / (to - from), 0, 0, buttons.width, buttons.height);
      const strip = buttonPixels.getImageData(0, 0, buttons.width, buttons.height).data;
      if (lastButtons) {
        let changes = 0;
        for (let i = 0; i < strip.length; i += 4) {
          if (changedPixel(strip, lastButtons, i, i) && ++changes >= 48) {
            buttonChange = true;
            break;
          }
        }
      }
      lastButtons = strip;
    }
    return {snapshot: pixels.getImageData(0, 0, thumb.width, thumb.height).data, bounds, buttonChange};
  }

  async function call(kind, body, token, hand = []) {
    if (token !== epoch) return null;
    const captured = revision;
    const abort = new AbortController();
    controller = abort;
    const deadline = setTimeout(() => abort.abort(), 4200);
    try {
      const response = await fetch('/api/live/' + kind, {
        method: 'POST', body, signal: abort.signal, cache: 'no-store', credentials: 'omit',
        headers: {'Content-Type': kind === 'hand' ? 'application/json' : body.type},
      });
      if (token !== epoch || captured !== revision) return null;
      const result = await response.json();
      if (!response.ok) {
        throw new Error(typeof result.detail === 'string' ? result.detail : '请检查手牌张数与牌名。');
      }
      return result;
    } catch (error) {
      if (token === epoch && captured === revision) {
        previous = '';
        clearHistory();
        retryAt = performance.now() + 900;
        expiresAt = 0;
        const message = error instanceof TypeError || error.name === 'AbortError'
          ? '本机识别服务未响应，请检查启动窗口。' : error.message;
        emit({status: 'error', message, hand});
      }
      return null;
    } finally {
      clearTimeout(deadline);
      if (controller === abort) controller = null;
    }
  }

  async function acceptLive(state, melds, token, captured) {
    const now = performance.now();
    recheckAt = now + recheckPeriod;
    expiresAt = 0;
    // A short animation may briefly hide the hand. Keep the last trusted
    // observation through one missed recheck, never through an extended gap.
    if (historyUntil && now >= historyUntil) {
      previous = '';
      clearHistory();
    }
    if (!['ready', 'complete', 'waiting'].includes(state.status)) {
      table.readMelds(state);
      previous = '';
      lastPrompt = '';
      if (state.status !== 'checking') clearHistory();
      else if (historyUntil) recheckAt = now + 200;
      emit(state);
      return;
    }
    const key = state.hand.join(',');
    const prompt = (state.prompts || []).join(',');
    // Re-read the highlighted discard for a new prompt even if the hand is unchanged.
    if (table.needsFrame(key, prompt, state.status === 'waiting')) {
      table.inspect(video, contentBounds(video, video.videoWidth, video.videoHeight, probe));
    }
    const confirmed = previous === key;
    previous = key;
    const confirmedPrompt = confirmed && prompt === lastPrompt;
    lastPrompt = prompt;
    if (prompt && !confirmedPrompt) recheckAt = 0;
    if (state.status === 'waiting' && (table.enabled || prompt)) {
      recheckAt = Math.min(recheckAt, now + (prompt ? 105 : 420));
    }
    if (!confirmedPrompt && !state.prompts?.includes('win')) state = {...state, prompts: undefined};
    const confirmingMelds = table.readMelds(state, melds);
    if (!confirmed || confirmingMelds) recheckAt = 0;
    if (state.status === 'waiting') {
      // Hide advice immediately, but one missed face cannot end kuikae.
      // Only a second identical frame establishes the next turn.
      waitingHand = null;
      if (confirmed) {
        clearHistory();
        waitingHand = state.hand;
        historyUntil = now + 2 * recheckPeriod;
      }
      emit({...state, confirmed}, null, confirmed);
      return;
    }
    if (!confirmed) {
      emit({status: 'checking', hand: state.hand, message: '手牌有变化，正在核对下一帧…'});
      return;
    }
    if (decisionHand !== key) {
      const before = waitingHand;
      callResult = null;
      callPrior = null;
      if (before && before.length === state.hand.length + 2) {
        // Never paint the unrestricted /frame result while kuikae is being
        // checked. A stale response must not establish the new decision.
        const body = JSON.stringify({hand: state.hand, previous: before});
        const checked = await call('hand', body, token, state.hand);
        if (!checked || token !== epoch || captured !== revision) return;
        callResult = checked;
        callPrior = before;
      }
      extra = addedTile(before, state.hand);
      waitingHand = null;
      decisionHand = key;
    }
    // Repeated reads of the same ordered hand (including a hover) must reuse
    // the restricted candidate list until the next turn or source reset.
    const result = callResult ? {...callResult, prompts: state.prompts} : state;
    historyUntil = performance.now() + 2 * recheckPeriod;
    expiresAt = performance.now() + staleAfter;
    emit({...result, added: extra, ms: state.ms}, callPrior);
  }

  // Keep only one request in flight. The canvas always contains the newest frame.
  async function analyze(token) {
    if (token !== epoch || busy || paused) return;
    if (stream && (sent === frame || performance.now() < Math.max(recheckAt, retryAt))) return;
    busy = true;
    sent = frame;
    const captured = revision;
    try {
      const data = await jpeg(canvas, () => {
        if (token !== epoch || captured !== revision) return false;
        // The preview can advance during encoding. Count a retried frame
        // only once towards the two independent observations.
        sent = frame;
      });
      if (token !== epoch || captured !== revision) return;
      if (!data) throw new Error();
      const response = await call('frame', data, token);
      if (!response || token !== epoch || captured !== revision) return;
      const {detected_melds: melds, ...state} = response;
      if (stream) await acceptLive(state, melds, token, captured);
      else {
        table.readMelds(state, melds, true);
        emit(state, null, state.status === 'waiting');
      }
    } catch {
      if (token === epoch) {
        previous = '';
        clearHistory();
        expiresAt = 0;
        retryAt = performance.now() + 900;
        emit({status: 'error', message: '无法读取当前画面，请检查标签页或更换截图。'});
      }
    } finally {
      if (token === epoch) {
        busy = false;
        // A different or confirming frame may already be in the canvas.
        if (stream && frame !== sent) analyze(token);
      }
    }
  }

  function schedule(token, delay) {
    cancelSample();
    const owner = canvas.ownerDocument.defaultView;
    timer = {owner, id: owner.setTimeout(() => sample(token), delay)};
  }

  function sample(token) {
    if (token !== epoch || paused || !stream) return;
    const started = performance.now();
    try {
      const track = stream.getVideoTracks()[0];
      if (track.readyState === 'ended') return stop();
      const stamp = video.getVideoPlaybackQuality?.().totalVideoFrames || video.currentTime;
      if (expiresAt && started >= expiresAt) {
        previous = '';
        table.obscured();
        clearHistory();
        expiresAt = 0;
        emit({status: 'checking', message: '画面未更新，暂停建议。'});
      }
      if (track.muted || video.readyState < 2 || stamp === lastTime) {
        if (track.muted || started - lastFrame > staleAfter) {
          if (baseline) {
            baseline = null;
            table.obscured();
            clearHistory();
            revision++;
            sent = frame;
            previous = '';
            expiresAt = 0;
          }
          emit({status: 'checking', message: '共享画面暂停，等待新画面。'});
        }
        return;
      }
      lastTime = stamp;
      lastFrame = started;
      const {snapshot, bounds, buttonChange} = draw(video, video.videoWidth, video.videoHeight);
      frame++;
      if (buttonChange) {
        recheckAt = 0;
        // Invalidate a pending reaction before the network reply can repaint
        // a previous call. Do not blank the hand or the table while checking.
        if (display.status === 'waiting' && display.prompts?.length) {
          revision++;
          lastPrompt = '';
          table.invalidateOffer();
          emit({...display, call_advice: undefined, prompts: undefined});
        }
      }
      const change = handChange(snapshot, baseline);
      if (change !== 'same') {
        baseline = snapshot;
        if (change !== 'review' || started - lastReview >= 260) {
          recheckAt = 0;
          lastReview = started;
        }
      }
      // A lift triggers a prompt recheck without suppressing the already
      // confirmed hand. Any changed recognition still needs two matching frames.
      if (change === 'change') {
        revision++;
        previous = '';
        expiresAt = 0;
        // Remove an actionable discard immediately. A waiting hand has
        // no such action to revoke. Only a new recognised hand invalidates
        // the separate table reading (see needsFrame), not every pixel.
        if (started >= retryAt && (display.status !== 'waiting' || display.prompts?.length)) {
          emit({status: 'checking', message: loading, hand: display.hand});
        }
      }
      table.inspect(video, bounds);
      analyze(token);
    } catch {
      previous = '';
      clearHistory();
      revision++;
      sent = frame;
      emit({status: 'error', message: '无法读取共享画面，请检查标签页。'});
    } finally {
      if (token === epoch && stream && !paused) {
        schedule(token, Math.max(0, samplePeriod - (performance.now() - started)));
      }
    }
  }

  // Closing a Picture-in-Picture window cancels timers owned by that window.
  // Transfer the next sample to whichever document displays the sidebar.
  function relocate() {
    if (stream && !paused) schedule(epoch, 0);
  }

  async function start() {
    release();
    const token = epoch;
    const media = canvas.ownerDocument.defaultView.navigator.mediaDevices;
    if (!media?.getDisplayMedia) {
      emit({status: 'error', message: '请用桌面 Chrome 或 Edge 打开本机侧栏，也可导入截图。'});
      return;
    }
    source = 'live';
    emit({status: 'connecting', message: '请选择已经打开雀魂的浏览器标签页。'});
    try {
      const selected = await media.getDisplayMedia({
        audio: false, video: {displaySurface: 'browser', frameRate: {ideal: 12, max: 15}},
        selfBrowserSurface: 'exclude', surfaceSwitching: 'exclude', monitorTypeSurfaces: 'exclude',
      });
      if (token !== epoch) {
        selected.getTracks().forEach(t => t.stop());
        return;
      }
      stream = selected;
      const track = selected.getVideoTracks()[0];
      const surface = track.getSettings().displaySurface;
      if (surface && surface !== 'browser') {
        release();
        emit({status: 'error', message: '为避免共享其他窗口，请只选择雀魂所在的浏览器标签页。'});
        return;
      }
      track.addEventListener('ended', () => { if (selected === stream) stop(); });
      track.addEventListener('mute', () => {
        if (selected === stream && !paused) {
          invalidate(true);
          emit({status: 'checking', message: '共享画面暂停，等待新画面。'});
          sample(epoch);
        }
      });
      video.srcObject = stream;
      emit({status: 'connecting', message: loading});
      await video.play();
      if (token === epoch) sample(token);
    } catch (error) {
      if (token !== epoch) return;
      release();
      const canceled = ['NotAllowedError', 'AbortError'].includes(error.name);
      emit({status: 'error', message: canceled
        ? '没有获得共享画面。请点共享按钮，再选择雀魂标签页。'
        : '共享没有启动，请在原网页重新点共享，或导入截图。'});
    }
  }

  async function image(file) {
    if (!file) return;
    release();
    source = 'image';
    const token = epoch;
    emit({status: 'connecting', message: loading});
    try {
      const picture = await createImageBitmap(file);
      if (token !== epoch) { picture.close(); return; }
      still = picture;
      draw(still, still.width, still.height);
      await analyze(token);
    } catch {
      if (token === epoch) emit({status: 'error', message: '无法打开这张图片，请选择一张牌桌截图。'});
    }
  }

  function pause() {
    if (!stream) return;
    invalidate(true);
    paused = true;
  }

  async function manual(hand) {
    invalidate();
    paused = true;
    source = 'manual';
    const token = epoch;
    emit({status: 'checking', message: '正在核对手牌…', hand});
    const state = await call('hand', JSON.stringify({hand}), token, hand);
    if (state && token === epoch) emit(state);
  }

  function resume() {
    if (!stream) return;
    invalidate(source === 'live');
    paused = false;
    source = 'live';
    emit({status: 'checking', message: loading});
    sample(epoch);
  }

  function setBand(from, to) {
    if (!(0 <= from && to <= 1 && to - from >= 0.049)) return;
    top = from;
    bottom = to;
    if (paused || (!stream && !still)) return;
    invalidate(true);
    emit({status: 'checking', message: loading});
    if (stream) sample(epoch);
    else {
      draw(still, still.width, still.height);
      analyze(epoch);
    }
  }

  function setTable(enabled) {
    lastButtons = null;
    lastPrompt = '';
    table.enable(enabled);
    if (enabled && stream) recheckAt = 0;
    if (enabled && still && source === 'image') {
      table.inspect(still, contentBounds(still, still.width, still.height, probe));
      analyze(epoch);
    }
  }

  window.addEventListener('pagehide', release);
  queueMicrotask(() => { if (!epoch) emit({}); });
  return {start, stop, image, manual, pause, resume, setBand, relocate, setTable, applyTable: table.apply};
}
