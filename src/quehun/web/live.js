import { setupTiles, tile, tileName } from './tiles.js';
import { createSource } from './live-source.js';
import { createLiveEngine } from './live-engine.js';
import { createCallEditor, describeCall } from './live-calls.js';
import { createPlanner, describePlan, callFaces, showPlanFaces } from './live-plan.js';

const panel = document.getElementById('live-panel');
const get = id => panel.querySelector('#' + id);
const input = get('hand-input');
const intro = get('message').textContent;
const honors = 'ESWNPFC';
const names = {
  idle: '等待共享牌桌', connecting: '选择雀魂标签页', checking: '正在识别手牌',
  waiting: '等待出牌时机', complete: '已成和牌形', error: '请检查手牌',
};
let current = {source: 'idle', status: 'idle', hand: [], candidates: [], sharing: false};
let editing = false;
let draft = [];
let selected = -1;
let paintedChoices = '';
let pipWindow;
const seats = ['本人', '下家', '对家', '上家'];
let table = {enabled: false, manual: false, used: false, context: null, note: ''};
let tableHand = '';
let modelReady = null, lastObservation = null;

setupTiles();
// The tile symbols must travel with the sidebar into the floating document.
panel.prepend(document.querySelector('.symbols'));
const planner = createPlanner(renderGuidance);
const callEditor = createCallEditor({
  get, decode, encode, winds: correctedWinds, refresh: renderGuidance,
  finish: () => { hideTableEditor(); revealResult(); },
});

function revealResult() {
  if (panel.ownerDocument.defaultView.scrollY > 0) panel.scrollIntoView({block: 'start'});
}

function showText(id, text) {
  const node = get(id);
  const value = text || '';
  if (node.textContent !== value) {
    if (node.firstChild?.nodeType === Node.TEXT_NODE) node.firstChild.data = value;
    else node.textContent = value;
  }
  if (node.hidden !== !value) node.hidden = !value;
}

function showHand(hand, suggested = -1) {
  const row = get('hand');
  const signature = JSON.stringify([hand, suggested, selected, editing]);
  if (row.dataset.hand === signature) return;
  row.dataset.hand = signature;
  // A changed recommendation should move only the highlight, not reload
  // every tile in the floating document.
  while (row.childElementCount > hand.length) row.lastElementChild.remove();
  hand.forEach((code, index) => {
    let button = row.children[index];
    if (!button) {
      button = row.ownerDocument.createElement('button');
      button.type = 'button';
      button.addEventListener('click', () => {
        if (!editing) beginEdit(index);
        else {
          selected = selected === index ? -1 : index;
          updateDraft();
          button.focus({preventScroll: true});
        }
      });
      row.append(button);
    }
    if (button.dataset.code !== code) {
      button.dataset.code = code;
      button.innerHTML = tile(code);
    }
    button.classList.toggle('suggested', index === suggested);
    if (editing) button.setAttribute('aria-pressed', String(index === selected));
    else button.removeAttribute('aria-pressed');
    const label = `第 ${index + 1} 张 ${tileName(code)}${index === suggested ? '，建议打出' : ''}`;
    if (button.getAttribute('aria-label') !== label) button.setAttribute('aria-label', label);
  });
  get('empty-hand').hidden = editing || hand.length > 0;
  row.hidden = !editing && !hand.length;
  showText('hand-count', hand.length || editing ? `${hand.length} 张` : '');
  get('edit').querySelector('span').textContent = hand.length ? '校正手牌' : '手动录入';
}

function improvements(node, candidate) {
  const key = JSON.stringify(candidate.improvements);
  if (node.dataset.improvements === key) return;
  node.dataset.improvements = key;
  node.innerHTML = candidate.improvements.map(item =>
    `<span>${tile(item.tile)}<small>×${Number(item.count)}</small></span>`
  ).join('');
  if (!candidate.improvements.length) node.textContent = '直接进张均已见到。';
}

function renderChoices(candidates) {
  const signature = JSON.stringify(candidates);
  if (signature === paintedChoices) return;
  paintedChoices = signature;
  const [best, ...others] = candidates;
  const choices = get('choices'), alternatives = get('alternatives'), first = get('improvements');
  if (choices.hidden !== !best) choices.hidden = !best;
  if (!best) {
    alternatives.replaceChildren();
    first.open = false;
    return;
  }
  const text = (node, value) => { if (node.textContent !== value) node.textContent = value; };
  text(first.querySelector('summary'), `进张明细 · ${best.improvements.length} 种`);
  improvements(first.querySelector('.tiles'), best);

  // Preserve expansion, focus and SVGs when a fresh table mask changes only
  // the number of unseen tiles. A different candidate gets its own row.
  const previous = new Map([...alternatives.children].map(node => [node.dataset.code, node]));
  others.forEach((candidate, i) => {
    let details = previous.get(candidate.tile);
    if (!details) {
      details = alternatives.ownerDocument.createElement('details');
      details.dataset.code = candidate.tile;
      details.innerHTML = `<summary><span>备选</span>${tile(candidate.tile)}<b></b><span></span></summary>
        <div class="tiles"></div><p></p>`;
      text(details.querySelector('b'), tileName(candidate.tile));
    }
    previous.delete(candidate.tile);
    const stage = candidate.shanten === 0 ? '听牌' : `${candidate.shanten} 向听`;
    text(details.querySelector('summary span:last-child'), `${stage} · 进张 ${candidate.ukeire} 张`);
    improvements(details.querySelector('.tiles'), candidate);
    text(details.querySelector('p'), candidate.reason);
    const at = alternatives.children[i];
    if (at !== details) alternatives.insertBefore(details, at || null);
  });
  for (const node of previous.values()) node.remove();
}

function render(state) {
  current = state;
  const {source, sharing, status, hand, candidates, note} = state;
  const live = sharing && source === 'live';
  const manual = source === 'manual';
  const connecting = status === 'connecting';
  const win = state.prompts?.includes('win');
  const best = !editing && !win && status === 'ready' && candidates[0];
  const modes = {idle: '未共享', image: '截图', manual: '手动', live: '直播中'};
  panel.dataset.mode = editing ? 'edit' : source;
  panel.dataset.status = editing ? 'edit' : status;
  showText('source-label', editing ? '校正中' : connecting ? '连接中' : modes[source]);
  get('share').hidden = sharing;
  get('share').disabled = connecting || editing;
  get('stop').hidden = !sharing;
  get('upload').disabled = connecting || editing;
  get('upload').title = sharing ? '导入截图将停止当前共享' : '选择本机牌桌截图';
  get('resume').hidden = !sharing || live || editing;
  get('edit').hidden = editing;
  get('edit').disabled = connecting;
  get('edit-actions').hidden = get('editor').hidden = !editing;
  get('answer').hidden = !best;
  if (best) {
    if (get('best-tile').dataset.code !== best.tile) {
      get('best-tile').dataset.code = best.tile;
      get('best-tile').innerHTML = tile(best.tile);
    }
    showText('best', '建议打 ' + tileName(best.tile));
    const delta = live && state.added ? ` · 新增${tileName(state.added)}` : '';
    showText('stats', `从左数第 ${best.index + 1} 张${delta}`);
  } else if (get('best-tile').firstChild) {
    get('best-tile').replaceChildren();
    delete get('best-tile').dataset.code;
    showText('best', '');
    showText('stats', '');
  }
  showText('reason', best && best.reason);
  const reach = best && state.riichi_advice;
  const recommendation = {riichi: '建议立直', hold: '暂缓立直', check: '核对立直'};
  const conditional = state.prompts?.includes('riichi') ? '' : '（以游戏按钮为准）';
  const detail = reach && (reach.action === 'riichi' ? '先核对振听和对手立直。'
    : reach.reason.replace('仅在游戏允许立直时参考。', ''));
  showText('riichi-hint', reach && (state.declaring
    ? '若已点立直，请按上方建议选择宣言牌。'
    : recommendation[reach.action] + conditional + ' · ' + detail));
  showText('note', !editing && (status !== 'complete' || state.context_used || note?.includes('食替')) && note);
  renderChoices(best ? candidates : []);
  if (!editing) showHand(hand, best ? best.index : -1);

  const preview = (sharing || source === 'image') && get('preview').width;
  get('preview').hidden = !preview;
  get('no-preview').hidden = preview;
  get('band-settings').hidden = editing || !preview || manual;
  if (source === 'idle' || connecting) hideTableEditor();
  renderTable(table);
}

function renderGuidance() {
  const {source, status, sharing, prompts, message, call_limits: limits} = current;
  const response = callEditor.result || current.call_advice;
  const locked = table.ownLocked || table.context?.riichi?.[0];
  const plan = planner.update(current, table, !editing && !response);
  const best = !get('answer').hidden;
  let title = names[status], hint = message || (status === 'idle' ? intro : ''), faces = null;
  if (status === 'connecting' && (sharing || source === 'image')) title = '正在读取画面';
  if (status === 'checking' && message?.includes('本人已立直')) title = '本人已立直';
  if (current.selfBlocked) title = '请核对立直';
  if (editing) {
    title = '手动校正';
    hint = sharing ? '自动分析已暂停，确认后需手动恢复直播。' : '只录入手中的牌，不含已固定的面子。';
  } else if (prompts?.includes('win')) {
    title = '优先核对和牌';
    hint = '画面中有和牌提示，请先看游戏允许的和牌动作。';
  } else if (best) {
    title = hint = '';
    if (limits?.length) hint = '食替禁打 ' + limits.map(tileName).join('、');
    if (sharing && source === 'manual') hint = '自动分析已暂停。';
  } else if (status === 'waiting' && locked) {
    title = '本人已立直';
    hint = '保留听牌，留意和牌提示。';
  } else if (status === 'waiting' && response) {
    [title, hint] = describeCall(response);
    faces = callFaces(response);
    if (callEditor.result) hint = '手动核对 · ' + hint;
  } else if (plan) {
    [title, hint, faces] = describePlan(plan, prompts);
  } else if (status === 'waiting' && prompts?.some(p => p === 'chi' || p === 'pon')) {
    title = '正在核对来牌';
    hint = table.enabled ? '自动比对按钮和最新舍牌。' : '开启桌面分析后可核对舍牌来源。';
  }
  showText('headline', title);
  showText('message', hint);
  showPlanFaces(get('plan-faces'), hint?.length <= 34 && title?.length <= 12 ? faces : null);
  renderModel(plan);
}

const engine = createLiveEngine({render});
function renderModel(plan) {
  const section = get('model-section');
  if (section.hidden !== editing) section.hidden = editing;
  if (editing) return;
  const {inference, call_advice: call, status, prompts} = current;
  let key = 'idle', label = '就绪', note = '本机推理 · 开启桌面分析可补充局况';
  if (!engine.enabled) {
    key = 'off'; label = '仅规则'; note = '已关闭模型，使用本机规则建议。';
  } else if (callEditor.result) {
    key = 'rules'; label = '规则核对'; note = '手动校正来牌使用规则判断。';
  } else if (inference?.engine === 'mortal') {
    key = 'mortal';
    const actions = {chi: '模型吃牌', pon: '模型碰牌', pass: '模型过牌'};
    label = actions[call?.action] || (current.riichi_advice?.action === 'riichi' &&
      (current.declaring || prompts?.includes('riichi')) ? '模型立直' : '模型舍牌');
    note = inference.note;
  } else if (inference || status === 'ready' || call) {
    key = 'rules'; label = '规则建议'; note = inference?.note || '当前局面未进入模型。';
  } else if (modelReady === false) {
    key = 'rules'; label = '规则建议'; note = '模型暂不可用，使用本机规则。';
  } else if (modelReady === null) {
    label = '加载中'; note = '本机推理，未就绪时使用规则。';
  } else if (plan && plan.status !== 'locked') {
    label = '规则预判'; note = '确认来牌和按钮后再核对吃碰。';
  } else if (table.enabled) {
    note = '本机推理 · 仅使用已识别的牌桌信息';
  }
  if (section.dataset.engine !== key) section.dataset.engine = key;
  showText('model-state', label);
  showText('model-note', note);
  showText('model-ms', key === 'mortal' && Math.round(inference.ms) + ' ms');
}

async function warmup() {
  try {
    const response = await fetch('/api/live/mortal', {cache: 'no-store', credentials: 'omit'});
    modelReady = response.ok && (await response.json()).available === true;
  } catch {
    modelReady = false;
  }
  renderGuidance();
}

function observe(state, evidence) {
  lastObservation = {state, evidence};
  if (!editing) engine.accept(state, evidence);
}

const source = createSource({canvas: get('preview'), onState: observe, onTable: renderTable});
render(current);
warmup();
get('model-auto').addEventListener('change', event => {
  engine.enable(event.target.checked);
  if (engine.enabled && modelReady === false) warmup();
  renderGuidance();
});
get('share').addEventListener('click', () => source.start());
get('stop').addEventListener('click', () => {
  editing = false;
  selected = -1;
  source.stop();
});
get('resume').addEventListener('click', () => source.resume());
get('upload').addEventListener('click', () => get('image-file').click());
get('image-file').addEventListener('change', event => {
  const file = event.target.files[0];
  if (file) source.image(file);
  event.target.value = '';
});

const topBand = get('band-top');
const bottomBand = get('band-bottom');
function setBand(changed) {
  if (changed === topBand) topBand.value = Math.min(+topBand.value, +bottomBand.value - 5);
  else bottomBand.value = Math.max(+bottomBand.value, +topBand.value + 5);
  for (const control of [topBand, bottomBand]) control.nextElementSibling.value = control.value + '%';
  source.setBand(topBand.value / 100, bottomBand.value / 100);
}
for (const control of [topBand, bottomBand]) control.addEventListener('input', () => setBand(control));
get('reset-band').addEventListener('click', () => {
  topBand.value = 72;
  bottomBand.value = 100;
  setBand();
});

// Compact notation follows the hand's actual order, including the drawn tile.
function decode(text) {
  const normalized = text.toLowerCase().replace(/\s/g, '');
  if (!normalized) return [];
  if (!/^(?:[0-9]+[mps]|[1-7]+z)+$/.test(normalized)) {
    throw Error('每组数字后加 m、p、s 或 z，字牌限 1–7。');
  }
  const tiles = [];
  for (const [, digits, suit] of normalized.matchAll(/(\d+)([mpsz])/g)) {
    for (const digit of digits) {
      if (suit === 'z') tiles.push(honors[Number(digit) - 1]);
      else tiles.push(digit === '0' ? `5${suit}r` : digit + suit);
    }
  }
  return tiles;
}

function encode(hand) {
  const runs = [];
  for (const code of hand) {
    const honor = honors.indexOf(code);
    const suit = honor === -1 ? code[1] : 'z';
    const digit = honor !== -1 ? String(honor + 1) : code.endsWith('r') ? '0' : code[0];
    if (runs.at(-1)?.suit === suit) runs.at(-1).digits += digit;
    else runs.push({suit, digits: digit});
  }
  return runs.map(run => run.digits + run.suit).join('');
}

function canApplyTable() {
  return !editing && (['ready', 'complete'].includes(current.status) ||
    (current.status === 'checking' && (current.selfBlocked || current.message?.includes('本人已立直'))));
}

// Polling returns fresh objects even when only the processing time changed.
// Keep the original SVGs mounted across identical reads and extra kan dora.
function showIndicators(codes) {
  const row = get('indicators');
  if (!codes) {
    if (row.firstChild) row.replaceChildren();
    return;
  }
  const label = codes.length ? '指示牌 ' : '指示牌未确认';
  if (!row.firstChild) row.append(label);
  else if (row.firstChild.data !== label) row.firstChild.data = label;
  while (row.childElementCount > codes.length) row.lastElementChild.remove();
  codes.forEach((code, i) => {
    const slot = row.children[i];
    if (slot?.dataset.code === code) return;
    if (slot) slot.outerHTML = tile(code);
    else row.insertAdjacentHTML('beforeend', tile(code));
    row.children[i].dataset.code = code;
  });
}

function renderTable(data) {
  table = data;
  callEditor.update(current, data, editing);
  renderGuidance();
  const {enabled, manual, context, note, tableMs} = data;
  const used = Boolean(data.used && (current.context_used && current.status !== 'checking' ||
    current.call_advice || context?.riichi?.[0]));
  const times = [];
  if (Number.isFinite(current.ms)) times.push(`手牌 ${Math.round(current.ms)} ms`);
  if (enabled && Number.isFinite(tableMs)) times.push(`桌面 ${Math.round(tableMs)} ms`);
  showText('duration', !editing && times.join(' · '));
  const section = get('table-section');
  if (section.hidden !== editing) section.hidden = editing;
  if (section.dataset.used !== String(used)) section.dataset.used = String(used);
  if (get('table-auto').checked !== enabled) get('table-auto').checked = enabled;
  if (get('clear-table').hidden !== !manual) get('clear-table').hidden = !manual;
  const edit = get('edit-table');
  const canCorrect = !get('judge-call').hidden;
  const disabled = !canApplyTable() && !context && !canCorrect;
  if (edit.disabled !== disabled) edit.disabled = disabled;
  const title = disabled ? '请先录入或识别出牌手牌' : '查看或校正当前桌况';
  if (edit.title !== title) edit.title = title;
  showText('edit-table', context || canCorrect ? '查看校正' : '手动补录');
  let label = '仅手牌';
  if (enabled) label = ['image', 'live'].includes(current.source) ? '识别中' : '待共享';
  if (context) label = used ? '已计入' : current.status === 'waiting' ? '已读取' : '待核对';
  if (note && !context) label = '仅手牌';
  if (manual) label = used ? '手动已计入' : '手动校正';
  showText('table-state', label);
  const round = context?.round_wind && tileName(context.round_wind);
  const winds = [context?.kyoku ? (round || '') + context.kyoku + '局' : round && round + '场',
    context?.seat_wind && '自风' + tileName(context.seat_wind),
    context?.remaining != null && '余' + context.remaining,
    context?.scores && '本人' + context.scores[0]].filter(Boolean);
  const reminder = winds.length && note === '只计入认出的河牌，立直请核对。'
    ? (winds.length > 2 ? '' : '请核对牌河与立直。') : note;
  showText('table-hint', [...winds, reminder].filter(Boolean).join(' · '));
  if (get('table-privacy').hidden !== manual) get('table-privacy').hidden = manual;
  if (get('table-facts').hidden !== !context) get('table-facts').hidden = !context;
  showIndicators(context ? context.indicators || [] : null);
  showText('meld-count', context?.melds?.length ? `本人副露 ${context.melds.length} 张` : '');
  if (context) {
    const count = (context.rivers || []).reduce((sum, river) => sum + river.length, 0);
    showText('river-count', `已读河牌 ${count} 张`);
    const threats = seats.filter((_, i) => context.riichi?.[i]);
    showText('riichi-seats', threats.length ? threats.join('、') + '立直' : '');
  } else {
    showText('river-count', '');
    showText('riichi-seats', '');
  }
  if (!get('table-editor').hidden) {
    const valid = canApplyTable() && current.hand.join(',') === tableHand;
    if (get('apply-table').disabled !== !valid) get('apply-table').disabled = !valid;
    if (!valid) showText('table-error', current.status === 'waiting'
      ? '等候中可查看桌况，轮到出牌时请重新打开校正。'
      : '当前手牌不可用或已变化，请重新打开校正。');
  }
}

for (const field of ['round-wind', 'seat-wind']) {
  const select = get(field);
  select.add(new Option('未知', ''));
  for (const code of 'ESWN') select.add(new Option(tileName(code), code));
}

function correctedWinds() {
  const round = get('round-wind').value, seat = get('seat-wind').value;
  return {...(round && {round_wind: round}), ...(seat && {seat_wind: seat})};
}

seats.forEach((seat, i) => {
  get('rivers').insertAdjacentHTML('beforeend', `<div class="river">
    <label>${seat}牌河<input id="river-${i}" type="text" maxlength="320"></label>
    <label><input id="riichi-${i}" type="checkbox" aria-label="${seat}立直">立直</label>
  </div>`);
});
for (const field of get('table-editor').querySelectorAll('input[type=text]')) {
  field.autocomplete = 'off';
  field.spellcheck = false;
  field.autocapitalize = 'off';
}

function hideTableEditor() {
  if (get('table-editor').hidden) return;
  if (!get('call-editor').hidden) callEditor.clear();
  get('table-editor').reset();
  get('table-editor').hidden = true;
  get('edit-table').setAttribute('aria-expanded', 'false');
  showText('table-error', '');
}

get('table-auto').addEventListener('change', event => {
  hideTableEditor();
  source.setTable(event.target.checked);
});
get('clear-table').addEventListener('click', () => {
  hideTableEditor();
  source.setTable(false);
});
get('edit-table').addEventListener('click', () => {
  if (!get('table-editor').hidden) return hideTableEditor();
  tableHand = current.hand.join(',');
  const data = table.context || {};
  get('indicator-input').value = encode(data.indicators || []);
  get('meld-input').value = encode(data.melds || []);
  get('round-wind').value = data.round_wind || '';
  get('seat-wind').value = data.seat_wind || '';
  get('kyoku').value = data.kyoku ?? '';
  get('remaining').value = data.remaining ?? '';
  get('scores').value = data.scores?.join(' ') || '';
  seats.forEach((_, i) => {
    get(`river-${i}`).value = encode(data.rivers?.[i] || []);
    get(`riichi-${i}`).checked = Boolean(data.riichi?.[i]);
  });
  get('table-editor').hidden = false;
  get('edit-table').setAttribute('aria-expanded', 'true');
  renderTable(table);
});
get('cancel-table').addEventListener('click', () => {
  hideTableEditor();
  revealResult();
});
get('table-editor').addEventListener('submit', event => {
  event.preventDefault();
  try {
    const indicators = decode(get('indicator-input').value);
    const melds = decode(get('meld-input').value);
    const rivers = seats.map((_, i) => decode(get(`river-${i}`).value));
    const riichi = seats.map((_, i) => get(`riichi-${i}`).checked);
    const winds = correctedWinds();
    const board = {};
    for (const field of ['kyoku', 'remaining']) {
      if (get(field).value) board[field] = get(field).valueAsNumber;
    }
    const points = get('scores').value.trim();
    if (points) {
      const scores = points.split(/[\s，,]+/);
      if (scores.length !== 4 || scores.some(s => !/^-?\d+$/.test(s) || +s % 100 || Math.abs(+s) > 1e6)) {
        throw Error('请填入四个整百点数，用空格分隔，未知时留空。');
      }
      board.scores = scores.map(Number);
    }
    if (indicators.length > 5) throw Error('宝牌指示牌最多 5 张。');
    if (melds.length > 16) throw Error('本人副露最多 16 张。');
    if (rivers.some(row => row.length > 136)) throw Error('河牌过多，请检查牌谱。');
    if (!indicators.length && !melds.length && !rivers.some(row => row.length) &&
        !riichi.some(Boolean) && !Object.keys(winds).length && !Object.keys(board).length) {
      throw Error('请至少填写一项桌况。');
    }
    if (!source.applyTable({indicators, melds, rivers, riichi, ...winds, ...board}, tableHand)) {
      throw Error('手牌已变化，请重新打开校正。');
    }
    hideTableEditor();
    revealResult();
  } catch (error) {
    showText('table-error', error.message);
  }
});

function validate(hand) {
  if (hand.length > 14) return '手牌最多 14 张，点上方的牌可替换或删除。';
  const counts = new Map();
  for (const code of hand) {
    const count = (counts.get(code) || 0) + 1;
    const limit = code.endsWith('r') ? 1 : code.startsWith('5') ? 3 : 4;
    if (count > limit) {
      return `${tileName(code)}最多 ${limit} 张。` + (limit < 4 ? '每种花色各有一张赤五。' : '');
    }
    counts.set(code, count);
  }
  return '';
}

function updateDraft(writeInput = true) {
  if (writeInput) input.value = encode(draft);
  showHand(draft);
  showText('edit-error', validate(draft));
  get('remove-tile').disabled = get('clear-hand').disabled = !input.value;
  get('remove-tile').textContent = selected < 0 ? '撤回' : '删除';
  showText('edit-hint', selected < 0
    ? '点下方牌面添加，点上方手牌选中替换。'
    : `已选第 ${selected + 1} 张，点下方牌面替换。`);
}

function beginEdit(index = -1) {
  hideTableEditor();
  draft = [...current.hand];
  selected = index;
  editing = true;
  engine.cancel();
  if (current.sharing && current.source === 'live') source.pause();
  render(current);
  updateDraft();
}

function readInput() {
  try {
    const next = decode(input.value);
    // An erroneous read can contain an extra tile. Keep it editable so the
    // player can delete that tile without having to re-enter the whole hand.
    if (next.length > 14 && next.length > draft.length) throw Error('手牌最多 14 张。');
    draft = next;
    return true;
  } catch (error) {
    showText('edit-error', error.message);
    get('remove-tile').disabled = get('clear-hand').disabled = false;
    return false;
  }
}

get('edit').addEventListener('click', () => beginEdit());
get('cancel-edit').addEventListener('click', () => {
  editing = false;
  selected = -1;
  if (current.sharing && current.source === 'live') source.resume();
  else if (lastObservation) engine.accept(lastObservation.state, lastObservation.evidence);
  render(current);
  revealResult();
});
input.addEventListener('input', () => {
  selected = -1;
  if (readInput()) updateDraft(false);
});
get('clear-hand').addEventListener('click', () => {
  draft = [];
  selected = -1;
  updateDraft();
});
get('remove-tile').addEventListener('click', () => {
  if (readInput()) draft.splice(selected, 1);
  selected = -1;
  updateDraft();
});
get('editor').addEventListener('submit', event => {
  event.preventDefault();
  if (!readInput()) return;
  const issue = validate(draft);
  if (issue || draft.length % 3 === 0) {
    showText('edit-error', issue || '舍牌时手牌应有 14、11、8、5 或 2 张。等摸牌时可少一张。');
    return;
  }
  editing = false;
  selected = -1;
  source.manual([...draft]);
  revealResult();
});

function appendOption(code) {
  const button = document.createElement('button');
  button.type = 'button';
  button.dataset.tile = code;
  button.setAttribute('aria-label', tileName(code));
  button.innerHTML = tile(code);
  button.addEventListener('click', () => {
    if (!readInput()) return;
    const next = [...draft];
    if (selected >= 0) next[selected] = code;
    else next.push(code);
    const issue = validate(next);
    if (issue) {
      showText('edit-error', issue);
      return;
    }
    draft = next;
    selected = -1;
    updateDraft();
  });
  get('palette').append(button);
}

for (const suit of 'mps') {
  for (let value = 1; value <= 9; value++) appendOption(value + suit);
  appendOption(`5${suit}r`);
}
for (const code of honors) appendOption(code);

// Preserve the same DOM and capture session when entering/leaving Document PiP.
const detached = document.getElementById('detached');
function dock() {
  if (!pipWindow) return;
  document.body.prepend(panel);
  callEditor.relocate();
  source.relocate();
  detached.hidden = true;
  get('pin').querySelector('span').textContent = '置顶';
  get('pin').title = '让侧栏始终显示在桌面前方';
  pipWindow = null;
}

get('pin').addEventListener('click', async () => {
  if (pipWindow) {
    pipWindow.close();
    return;
  }
  try {
    pipWindow = await window.documentPictureInPicture.requestWindow({width: 408, height: 760});
    pipWindow.addEventListener('pagehide', dock, {once: true});
    // The local stylesheet has already loaded. Copy the rules synchronously
    // so a new floating window never shows an unstyled, full-size canvas.
    const sheet = document.querySelector('link[rel="stylesheet"]').sheet;
    const css = pipWindow.document.createElement('style');
    css.textContent = Array.from(sheet.cssRules, rule => rule.cssText).join('\n');
    pipWindow.document.head.append(css);
    pipWindow.document.documentElement.lang = 'zh-CN';
    pipWindow.document.body.className = 'floating';
    pipWindow.document.body.append(panel);
    source.relocate();
    detached.hidden = false;
    get('pin').querySelector('span').textContent = '移回网页';
    get('pin').title = '将侧栏移回原网页';
    showText('pin-hint', '');
  } catch {
    pipWindow?.close();
    showText('pin-hint', '无法开启置顶。可将此标签页拖到独立窗口，缩窄后与雀魂并排。');
  }
});
document.getElementById('restore').addEventListener('click', () => pipWindow?.close());
