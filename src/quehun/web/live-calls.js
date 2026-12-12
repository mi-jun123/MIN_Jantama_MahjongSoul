// An explicit, local correction for ambiguous buttons or a missed river tile.
// The user selects the *offered tile*, never an action in the game.
import {tile, tileName} from './tiles.js';

const seats = ['本人', '下家', '对家', '上家'];

export function describeCall(advice) {
  const {seat, offered, action, reason, consumed, discard} = advice;
  const source = seats[seat] + tileName(offered);
  if (action === 'check') return ['先核对 · ' + source, reason];
  if (action === 'pass') return ['建议过 · ' + source, reason];
  const name = action === 'chi' ? '吃' : '碰';
  const material = action === 'chi' ? '用' + consumed.map(tileName).join('、') + '。' : '';
  return ['建议' + name + ' ' + tileName(offered) + '，再打' + tileName(discard),
    seats[seat] + '来牌。' + material + reason];
}

function possibleTiles(hand, seat, allowed) {
  const base = hand.map(t => t.slice(0, 2));
  const choices = [];
  function offer(code) {
    const count = base.filter(t => t === code).length;
    if (count >= 4) return;
    const n = Number(code[0]);
    const chi = seat === 3 && n && [[-2, -1], [-1, 1], [1, 2]].some(([a, b]) =>
      base.includes((n + a) + code[1]) && base.includes((n + b) + code[1]));
    if (!(chi && allowed.includes('chi')) && !(count >= 2 && allowed.includes('pon'))) return;
    if (n !== 5 || hand.filter(t => t === code).length < 3) choices.push(code);
    if (n === 5 && !hand.includes(code + 'r')) choices.push(code + 'r');
  }
  for (const suit of 'mps') for (let n = 1; n <= 9; n++) offer(n + suit);
  for (const honor of 'ESWNPFC') offer(honor);
  return choices;
}

export function createCallEditor({get, decode, encode, winds, refresh, finish}) {
  const button = get('judge-call'), editor = get('call-editor'), choices = get('call-options');
  const selector = get('call-seat'), feedback = get('call-feedback');
  let current, table, key = '', identity = '', active, result = null, expiry = null;
  function buttons() {
    const seen = current?.prompts?.filter(p => p === 'chi' || p === 'pon');
    return seen?.length ? seen : ['chi', 'pon'];
  }

  function relocate() {
    // Closing a Document PiP window cancels its pending timeout callbacks.
    if (active || expiry) {
      clear();
      refresh();
    }
  }
  function clear() {
    active?.abort();
    active = null;
    if (expiry) expiry.owner.clearTimeout(expiry.id);
    expiry = null;
    result = null;
    if (!editor.hidden) editor.hidden = true;
    if (button.textContent !== '校正来牌') button.textContent = '校正来牌';
    if (button.getAttribute('aria-expanded') !== 'false') button.setAttribute('aria-expanded', 'false');
  }

  function update(state, facts, editing) {
    const previous = buttons().join(',');
    const allowed = !editing && state.status === 'waiting' && state.hand.length >= 4 &&
      !state.prompts?.includes('win') && !facts.context?.riichi?.[0] && !state.selfBlocked && !facts.ownLocked;
    const hand = allowed ? JSON.stringify([state.source, state.hand, facts.enabled]) : '';
    const next = allowed ? JSON.stringify([hand, state.prompts, facts.context, facts.offer,
      state.call_advice]) : '';
    current = state;
    table = facts;
    if (identity !== hand || !allowed || (key !== next && result)) {
      clear();
    } else if (key !== next && active) {
      // Keep the palette and text entry in place across river updates. Only
      // the evaluation based on a previous mask is invalid.
      active.abort();
      active = null;
      feedback.textContent = '桌况已更新，请重新点选来牌。';
    }
    identity = hand;
    key = next;
    if (button.hidden === allowed) button.hidden = !allowed;
    if (!editor.hidden && previous !== buttons().join(',')) redraw();
  }

  async function choose(offered) {
    const seat = Number(selector.value);
    const context = {...table.context};
    delete context.round_wind;
    delete context.seat_wind;
    Object.assign(context, winds());
    try {
      if (current.hand.length < 13) context.melds = decode(get('call-melds').value);
    } catch (error) {
      feedback.textContent = error.message;
      return;
    }
    // If the user selects the last captured discard, count it exactly once.
    const in_river = context.rivers?.[seat]?.at(-1) === offered;
    active?.abort();
    const request = active = new AbortController();
    const owner = editor.ownerDocument.defaultView;
    const timeout = owner.setTimeout(() => request.abort(), 1600);
    feedback.textContent = '正在核对吃碰和食替…';
    try {
      const response = await fetch('/api/live/call', {
        method: 'POST', signal: request.signal, credentials: 'omit', cache: 'no-store',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify({hand: current.hand, offered, seat, context, in_river, available: buttons()}),
      });
      const {advice, detail} = await response.json();
      if (request !== active || request.signal.aborted) return;
      if (!response.ok || !advice) {
        feedback.textContent = typeof detail === 'string' ? detail : '未找到可用的吃碰组合，请核对牌面。';
        return;
      }
      clear();
      result = advice;
      button.textContent = '重选来牌';
      if (current.source === 'live') {
        expiry = {owner, id: owner.setTimeout(() => { clear(); refresh(); }, 3800)};
      }
      refresh();
      finish();
    } catch {
      if (request === active) feedback.textContent = '本机鸣牌分析暂不可用。';
    } finally {
      owner.clearTimeout(timeout);
      if (request === active) active = null;
    }
  }

  function redraw() {
    active?.abort();
    active = null;
    const tiles = possibleTiles(current.hand, Number(selector.value), buttons());
    for (const existing of [...choices.children]) {
      if (!tiles.includes(existing.dataset.tile)) existing.remove();
    }
    tiles.forEach((code, i) => {
      const at = choices.children[i];
      if (at?.dataset.tile === code) return;
      const option = choices.ownerDocument.createElement('button');
      option.type = 'button';
      option.dataset.tile = code;
      option.setAttribute('aria-label', tileName(code));
      option.innerHTML = tile(code);
      option.addEventListener('click', () => choose(code));
      choices.insertBefore(option, at || null);
    });
    feedback.textContent = choices.childElementCount
      ? '仅核对这次来牌。能和牌时请优先核对和牌。'
      : '从这家打出的牌中，没有能吃碰的组合。';
  }

  button.addEventListener('click', () => {
    const opening = editor.hidden;
    clear();
    refresh();
    if (!opening || !key) return;
    button.textContent = '收起校正';
    button.setAttribute('aria-expanded', 'true');
    editor.hidden = false;
    get('call-sets').hidden = current.hand.length === 13;
    get('call-melds').value = encode(table.context?.melds || []);
    selector.value = String(table.offer?.seat || 3);
    redraw();
  });
  selector.addEventListener('change', redraw);
  get('call-melds').addEventListener('input', redraw);
  return {update, clear, relocate, get result() { return result; }};
}
