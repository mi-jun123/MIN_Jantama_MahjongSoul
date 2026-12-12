// Plan future reactions once for a stable observation. A prediction never
// authorises an immediate call. Only the live response path can do that.
import {tile, tileName} from './tiles.js';

function describeOptions(items) {
  const groups = [], faces = [];
  for (const [kind, label] of [['pon', '碰'], ['chi', '吃上家']]) {
    const byTile = new Map();
    for (const item of items.filter(o => o.action === kind)) {
      // Collapse ordinary/red fives only when both lead to the same play.
      const normal = item.offered.slice(0, 2);
      if (item.offered.endsWith('r') && byTile.get(normal) === item.discard) continue;
      byTile.set(item.offered, item.discard);
    }
    if (!byTile.size) continue;
    faces.push([kind === 'chi' ? '吃' : '碰', ...byTile.keys()]);
    groups.push(label + ' ' + [...byTile.keys()].map(tileName).join('、'));
  }
  const choices = groups.join('　');
  const follow = new Set(items.map(o => o.discard));
  const common = follow.size === 1 && choices.length <= 14;
  if (items.length === 1) return [choices + ' → 打' + tileName(items[0].discard), callFaces(items[0])];
  if (common) faces.push(['→ 打', items[0].discard]);
  return [common ? choices + ' → 打' + tileName(items[0].discard) : choices, faces];
}

export function callFaces(advice) {
  if (!['chi', 'pon'].includes(advice?.action)) return null;
  return [['用', ...advice.consumed], [advice.action === 'chi' ? '吃' : '碰', advice.offered],
    ['→ 打', advice.discard]];
}

export function showPlanFaces(row, groups) {
  const signature = groups ? JSON.stringify(groups) : '';
  if ((row.dataset.faces || '') === signature) return;
  row.dataset.faces = signature;
  row.hidden = !groups || groups.flat().length > 9;
  if (row.hidden) {
    row.replaceChildren();
    return;
  }
  row.innerHTML = groups.map(([label, ...tiles]) =>
    '<b>' + label + '</b>' + tiles.map(tile).join('')).join('');
}

export function describePlan(plan, prompts = []) {
  if (!plan) return null;
  if (plan.status === 'locked') return ['本人已立直', '保留听牌，留意和牌提示。'];
  if (plan.status === 'check') return ['吃碰预判待核对', '请核对本人副露和可见牌。'];
  const buttons = prompts.filter(p => p === 'chi' || p === 'pon');
  const options = plan.options.filter(o => !buttons.length || buttons.includes(o.kind));
  if (!options.length) return buttons.length
    ? ['正在核对来牌', '按钮与已读牌面不一致，先核对和牌提示。']
    : ['等待摸牌', '按已读手牌，暂无可吃碰的组合。'];
  const playable = options.filter(o => o.action === o.kind);
  const title = buttons.length ? '来牌待确认 · 吃碰预判' : '吃碰预判';
  if (playable.length) return [title, ...describeOptions(playable)];
  if (options.some(o => o.action === 'check')) return ['先核对和牌', '有可能和牌的来牌，暂缓吃碰。'];
  return [title, buttons.length ? '若不能和牌，倾向过。' : '暂时不吃碰，等下一张。'];
}

export function createPlanner(onResult) {
  let key = '', identity = '', request = null, result = null;
  let grace = 0, retry = 0;
  function clearGrace() {
    clearTimeout(grace);
    grace = 0;
  }

  async function load(body, attempt = 0) {
    const active = request = new AbortController();
    const expected = key;
    const timeout = setTimeout(() => active.abort(), 1600);
    let retryable = true;
    try {
      const response = await fetch('/api/live/plan', {
        method: 'POST', credentials: 'omit', cache: 'no-store', body, signal: active.signal,
        headers: {'Content-Type': 'application/json'},
      });
      if (!response.ok) {
        retryable = response.status >= 500;
        throw Error();
      }
      const {status, options} = await response.json();
      if (active !== request) return;
      if (active.signal.aborted || !Array.isArray(options)) throw Error();
      clearGrace();
      result = {status, options};
      onResult();
    } catch {
      // A missed precomputation must not interrupt direct call analysis.
      if (active !== request) return;
      if (retryable && attempt < 2) {
        retry = setTimeout(() => {
          if (expected === key && !request) load(body, attempt + 1);
        }, attempt ? 950 : 300);
      }
      if (result) {
        clearGrace();
        result = null;
        onResult();
      }
    } finally {
      clearTimeout(timeout);
      if (active === request) request = null;
    }
  }

  function update(state, table, active) {
    const allowed = active && state.status === 'waiting' && state.hand.length >= 4 &&
      (state.source !== 'live' || state.confirmed) && !state.prompts?.includes('win') &&
      !table.ownLocked && !table.context?.riichi?.[0];
    const context = table.enabled ? table.context : null;
    const body = allowed ? JSON.stringify({hand: state.hand, context: context || undefined}) : '';
    const next = body ? state.source + '|' + body : '';
    const hand = body && JSON.stringify([state.source, state.hand, table.enabled, state.prompts,
      context?.melds, context?.riichi, context?.indicators, context?.seat_wind, context?.round_wind]);
    if (next !== key) {
      clearTimeout(retry);
      // Coalesce only a passive forecast while the river count changes.
      // A real response, different hand, new threat or prompt clears at once.
      if (result && hand === identity && !state.prompts?.length) {
        if (!grace) grace = setTimeout(() => {
          grace = 0;
          result = null;
          onResult();
        }, 85);
      } else {
        clearGrace();
        result = null;
      }
      identity = hand;
      key = next;
      request?.abort();
      request = null;
      if (body) load(body);
    }
    return result;
  }
  return {update};
}
