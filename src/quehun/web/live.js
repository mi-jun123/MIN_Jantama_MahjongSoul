import { setupTiles, tile, tileName } from './tiles.js';
import { createSource } from './live-source.js';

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

setupTiles();
// The tile symbols must travel with the sidebar into the floating document.
panel.prepend(document.querySelector('.symbols'));

function showText(id, text) {
  const node = get(id);
  const value = text || '';
  if (node.textContent !== value) node.textContent = value;
  node.hidden = !value;
}

function showHand(hand, suggested = -1) {
  const row = get('hand');
  const signature = JSON.stringify([hand, suggested, selected, editing]);
  if (row.dataset.hand === signature) return;
  row.dataset.hand = signature;
  row.replaceChildren();
  hand.forEach((code, index) => {
    const button = row.ownerDocument.createElement('button');
    button.type = 'button';
    button.classList.toggle('suggested', index === suggested);
    if (editing) button.setAttribute('aria-pressed', String(index === selected));
    button.setAttribute('aria-label', `第 ${index + 1} 张 ${tileName(code)}${index === suggested ? '，建议打出' : ''}`);
    button.innerHTML = tile(code);
    button.addEventListener('click', () => {
      if (!editing) beginEdit(index);
      else {
        selected = selected === index ? -1 : index;
        updateDraft();
        row.children[index]?.focus({preventScroll: true});
      }
    });
    row.append(button);
  });
  get('empty-hand').hidden = editing || hand.length > 0;
  row.hidden = !editing && !hand.length;
  showText('hand-count', hand.length || editing ? `${hand.length} 张` : '');
  get('edit').querySelector('span').textContent = hand.length ? '校正手牌' : '手动录入';
}

function improvements(node, candidate) {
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
  get('choices').hidden = !best;
  const alternatives = get('alternatives');
  alternatives.replaceChildren();
  if (!best) return;
  const first = get('improvements');
  first.querySelector('summary').textContent = `进张明细 · ${best.improvements.length} 种`;
  improvements(first.querySelector('.tiles'), best);
  for (const candidate of others) {
    const details = alternatives.ownerDocument.createElement('details');
    details.innerHTML = `<summary><span>备选</span>${tile(candidate.tile)}<b></b><span></span></summary>
      <div class="tiles"></div><p></p>`;
    const stage = candidate.shanten === 0 ? '听牌' : `${candidate.shanten} 向听`;
    details.querySelector('b').textContent = tileName(candidate.tile);
    details.querySelector('summary span:last-child').textContent = `${stage} · 进张 ${candidate.ukeire} 张`;
    improvements(details.querySelector('.tiles'), candidate);
    details.querySelector('p').textContent = candidate.reason;
    alternatives.append(details);
  }
}

function render(state) {
  current = state;
  const {source, sharing, status, hand, candidates, message, note, ms} = state;
  const live = sharing && source === 'live';
  const manual = source === 'manual';
  const connecting = status === 'connecting';
  const best = !editing && status === 'ready' && candidates[0];
  const modes = {idle: '未共享', image: '截图', manual: '手动', live: '直播中'};
  panel.dataset.mode = editing ? 'edit' : source;
  panel.dataset.status = editing ? 'edit' : status;
  showText('source-label', editing ? '校正中' : connecting ? '连接中' : modes[source]);
  get('share').hidden = sharing || editing;
  get('share').disabled = connecting;
  get('stop').hidden = !sharing;
  get('upload').hidden = editing;
  get('upload').disabled = connecting;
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
  } else {
    get('best-tile').replaceChildren();
    delete get('best-tile').dataset.code;
    showText('best', '');
    showText('stats', '');
  }
  const title = connecting && (sharing || source === 'image') ? '正在读取画面' : names[status];
  showText('headline', editing ? '手动校正' : best ? '' : title || '等待手牌');
  const prompt = sharing ? '自动分析已暂停，确认后需手动恢复直播。' : '只录入手中的牌，不含已固定的面子。';
  const restriction = state.call_limits?.length
    ? '食替禁打 ' + state.call_limits.map(tileName).join('、') : '';
  const alert = sharing && manual ? '自动分析已暂停。' : restriction;
  const hint = message || (status === 'idle' ? intro : '');
  showText('message', editing ? prompt : best ? alert : hint);
  showText('reason', best && best.reason);
  showText('note', !editing && (status !== 'complete' || note?.includes('食替')) && note);
  renderChoices(best ? candidates : []);
  if (!editing) showHand(hand, best ? best.index : -1);

  const preview = (sharing || source === 'image') && get('preview').width;
  get('preview').hidden = !preview;
  get('no-preview').hidden = preview;
  get('band-settings').hidden = editing || !preview || manual;
  showText('duration', !editing && Number.isFinite(ms) ? `本机分析 ${Math.round(ms)} ms` : '');
}

const source = createSource({canvas: get('preview'), onState: render});
render(current);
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
  draft = [...current.hand];
  selected = index;
  editing = true;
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
  render(current);
  if (current.sharing && current.source === 'live') source.resume();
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
  panel.scrollIntoView({block: 'start'});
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
    const css = document.querySelector('link[rel="stylesheet"]').cloneNode();
    css.href = document.querySelector('link[rel="stylesheet"]').href;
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
