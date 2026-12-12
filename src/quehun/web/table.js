import {setupTiles, tile, tileName} from './tiles.js';

const byId = id => document.getElementById(id);
const escape = s => String(s ?? '').replace(/[&<>"']/g, c => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
})[c]);
const fmt = n => n.toLocaleString('en-US');
const signed = n => (n > 0 ? '+' : '') + fmt(n);
const names = ['自己', '下家', '对家', '上家'];
const ranks = ['一', '二', '三', '四'];
const marks = ['①', '②', '③', '④'];
const gameKey = 'min.active-game.v1';
const guideKey = 'min.advice.v1';
const optionsKey = 'min.options.v1';
const storage = {
  get(key) {
    try { return JSON.parse(sessionStorage.getItem(key)); }
    catch { return null; }
  },
  set(key, value) {
    try { sessionStorage.setItem(key, JSON.stringify(value)); } catch { /* Storage disabled. */ }
  }
};
let game;
let busy = false;
let showing = storage.get(guideKey) !== false;
let touchChoice = null;
let onFailure = null;
let lastTap = 0;

const sorted = () => game.players.slice().sort((a, b) =>
  b.score - a.score || a.start_seat - b.start_seat);
const getAction = index => game.actions.find(a => a.index === index);
const suggested = action => showing && action && action.index === game.advice?.index;
const seatClass = player => `s${player.seat}${player.seat === game.dealer ? ' dealer' : ''}`;

function openSettings() {
  const config = storage.get(optionsKey);
  const form = byId('settings-form');
  form.elements.rank.value = game?.rank ?? config?.rank ?? '雀杰';
  form.elements.seat.value = game?.seat ?? config?.seat ?? 0;
  form.elements.stars.value = game?.stars ?? config?.stars ?? 1;
  form.elements.engine.value = game?.engine_mode ?? config?.engine ?? 'auto';
  byId('abandon').hidden = !game || game.phase === 'game_end';
  byId('settings').showModal();
}

function showMessage(text, retry) {
  onFailure = retry;
  const root = byId('message');
  root.querySelector('span').textContent = text;
  byId('retry').hidden = !retry;
  root.hidden = false;
}

function melds(player) {
  return player.melds.map(m => {
    const closed = m.type === 'ankan';
    const tiles = m.tiles.map((t, i) => tile(closed && (i === 0 || i === 3) ? null : t));
    return `<div class="meld" title="${closed ? '暗杠' : '副露'}">${tiles.join('')}</div>`;
  }).join('');
}

function wall(player) {
  const backs = tile(null).repeat(player.count);
  return `<div role="group" class="wall ${seatClass(player)}" aria-label="${names[player.seat]}暗牌 ${player.count} 张">
    <div class="backs">${backs}</div>${melds(player)}
  </div>`;
}

function river(player, before) {
  const discards = player.river;
  const rows = [];
  for (let i = 0; i < discards.length; i += 6) {
    const line = discards.slice(i, i + 6).map((d, j) => {
      const last = game.last_discard?.seat === player.seat && i + j === discards.length - 1;
      const fresh = before && i + j >= before.river.length;
      const cls = [
        d.called && 'called', d.riichi && 'sideways', last && 'calling', fresh && 'fresh'
      ].filter(Boolean);
      return `<div class="drop ${cls.join(' ')}" data-tile="${escape(d.tile)}">${tile(d.tile)}</div>`;
    }).join('');
    rows.push(`<div class="river-row">${line}</div>`);
  }
  return `<div role="group" class="river ${seatClass(player)} rows-${rows.length}" aria-label="${names[player.seat]}牌河">
    ${rows.join('')}
  </div>`;
}

function compass() {
  const panels = game.players.map(p => `
    <div class="score-face ${seatClass(p)}${p.riichi ? ' ready' : ''}">
      <b>${escape(p.wind)}</b><span>${fmt(p.score)}</span>
    </div>`).join('');
  return `<div class="compass">
    ${panels}
    <div class="dial">
      <strong>${escape(game.round)}</strong>
      <span>余 <b>${fmt(game.remaining)}</b> 张</span>
    </div>
  </div>`;
}

function renderBoard(previous) {
  const dora = game.dora.map(tile).join('') + tile(null).repeat(Math.max(0, 5 - game.dora.length));
  byId('game-board').innerHTML = `
    <div class="dora"><span>宝牌指示</span><div>${dora}</div></div>
    <div class="counters">
      <span title="本场"><i class="stick honba"></i>本场<b>${game.honba}</b></span>
      <span title="立直棒"><i class="stick"></i>供托<b>${game.kyotaku}</b></span>
    </div>
    ${game.players.slice(1).map(wall).join('')}
    <div class="field">
      ${compass()}
      ${game.players.map(p => river(p, previous?.players[p.seat])).join('')}
    </div>`;
}

function handButton(code, slot) {
  const action = game.actions.find(a => a.type === 'dahai' && a.slot === slot);
  const drawn = game.drawn && slot === game.hand.length - 1;
  const label = action?.label ?? tileName(code);
  const cls = ['slot', drawn && 'drawn', suggested(action) && 'suggested'].filter(Boolean);
  return `<button type="button" class="${cls.join(' ')}" data-tile="${escape(code)}"
    aria-label="${escape(label)}${drawn ? '（摸入）' : ''}"
    ${action ? `data-play="${action.index}"` : 'disabled'}>
    ${tile(code)}
  </button>`;
}

function callButton(action) {
  const cls = ['call', action.type, suggested(action) && 'suggested'].filter(Boolean);
  const tiles = action.type === 'chi' || action.type === 'pon'
    ? `<span class="consumed">${action.consumed.map(tile).join('')}</span>` : '';
  const label = tiles ? action.label.split(' ')[0] : action.label;
  return `<button class="${cls.join(' ')}" type="button" data-play="${action.index}"
    aria-label="${escape(action.label)}">${escape(label)}${tiles}</button>`;
}

function turnLabel() {
  if (game.declaring) return '选择立直宣言牌';
  if (game.last_discard) {
    const {seat, tile: code} = game.last_discard;
    return `${names[seat]}打出 ${tile(code)}`;
  }
  if (game.actions.some(a => a.type === 'dahai')) return '请选择舍牌';
  return '请选择操作';
}

function distinctCalls() {
  // RiichiEnv can list several physically distinct but equivalent calls.
  // Keep red fives separate and retain the ID of the actual recommendation.
  const byChoice = new Map();
  for (const a of game.actions) {
    if (a.type === 'dahai') continue;
    const key = [a.type, a.tile, ...a.consumed.slice().sort()].join('/');
    if (!byChoice.has(key) || suggested(a)) byChoice.set(key, a);
  }
  return [...byChoice.values()];
}

function renderControls() {
  touchChoice = null;
  markMatching(null);
  const calls = distinctCalls();
  byId('controls').innerHTML = `
    ${game.phase === 'playing' ? `
      <div class="action-strip${calls.length > 2 ? ' many' : ''}${calls.length > 4 ? ' dense' : ''}">
        <div id="turn" role="status">${turnLabel()}</div>
        <button type="button" id="confirm-tile" hidden></button>
        ${calls.map(callButton).join('')}
      </div>` : ''}
    <div class="hand" role="group" aria-label="我的手牌">
      ${game.hand.map(handButton).join('')}
      ${melds(game.players[0])}
    </div>`;
}

function showScores() {
  const tenpai = showing ? game.advice?.tenpai : null;
  const table = sorted().map((p, rank) => {
    const me = p.seat === 0;
    const diff = p.score - game.players[0].score;
    const delta = me ? '—' : signed(diff);
    const prob = tenpai?.[p.seat - 1];
    let predictor = '—';
    if (!me && prob != null) {
      predictor = prob < .01 ? '&lt;1%' : prob > .99 ? '&gt;99%' : `${Math.round(prob * 100)}%`;
    }
    const flag = p.riichi ? '<i class="riichi">立直</i>' : predictor;
    return `<tr class="${me ? 'me' : ''}">
      <th scope="row"><span>${rank + 1}</span>${names[p.seat]}</th>
      <td>${fmt(p.score)}</td><td>${delta}</td><td>${flag}</td>
    </tr>`;
  }).join('');
  byId('scores').innerHTML = `
    <h2>实时顺位</h2>
    <table>
      <thead><tr><th>顺位</th><th>点数</th><th title="各家点数减去你的点数">点差</th><th>${tenpai ? '估听' : '状态'}</th></tr></thead>
      <tbody>${table}</tbody>
    </table>
    ${tenpai ? '<small>估听为模型预测的听牌概率</small>' : ''}`;
}

function renderSource() {
  const a = showing && game.advice;
  byId('source').innerHTML = `
    <div><span>${a ? '建议引擎' : '对练引擎'}</span><b>${escape(a?.source || game.engine)}</b>
      ${a?.ms != null ? `<span>${a.ms} ms</span>` : ''}
    </div>
    ${game.notice ? `<p>${escape(game.notice)}</p>` : ''}`;
}

function shanten(n) {
  if (n == null) return '';
  if (n < 0) return '和牌形';
  return n === 0 ? '听牌' : `${n} 向听`;
}

function recommendation(a) {
  const primary = getAction(a.index);
  const detail = a.candidates.find(c => c.index === a.index);
  const alternatives = a.candidates.filter(c => c.index !== a.index).map(c => {
    const act = getAction(c.index);
    const metric = c.shanten == null ? '' : `
      <span>${shanten(c.shanten)}</span><span>进张 <b>${c.ukeire}</b></span>`;
    return `<li data-candidate="${act.index}">
      ${act.tile ? tile(act.tile) : ''}<strong>${escape(act.label)}</strong>${metric}
      ${c.risk && c.risk !== '未见立直' ? `<small>${escape(c.risk)}</small>` : ''}
    </li>`;
  }).join('');
  const choice = primary.tile || game.last_discard?.tile;
  const icon = choice ? tile(choice) :
    `<span class="action-icon" aria-hidden="true">${escape(primary.label[0])}</span>`;
  return `
    <div class="best" data-candidate="${primary.index}">
      <div class="recommended-tile">${icon}</div>
      <div>
        <h3>${escape(primary.label)}</h3>
        ${detail?.shanten != null ? `<div class="numbers">
          <span>${shanten(detail.shanten)}</span>
          <span>进张 <b>${detail.ukeire}</b></span>
        </div>` : ''}
      </div>
    </div>
    <p class="reason">${escape(a.reason)}</p>
    ${a.yakuman ? `<div class="yakuman">役满机会　${escape(a.yakuman)}</div>` : ''}
    ${alternatives ? `<div class="other"><h4>其他选择</h4><ul>${alternatives}</ul></div>` : ''}`;
}

function renderAdvice() {
  byId('toggle').setAttribute('aria-checked', String(showing));
  let content = '';
  if (game.phase !== 'playing') {
    content = `<p class="quiet">${game.phase === 'game_end' ? '本场已结束' : '本局已结算'}</p>`;
  } else if (!showing || !game.advice) {
    content = `<p class="quiet">${showing ? '当前没有可用建议' : '独立练习中，建议已隐藏'}</p>`;
  } else content = recommendation(game.advice);
  byId('advice').innerHTML = content;
  showScores();
  renderSource();
}

function renderResult() {
  if (!game.result) {
    byId('result').replaceChildren();
    return;
  }
  const ended = game.phase === 'game_end';
  const rows = sorted().map((p, rank) => {
    const delta = game.result.deltas[p.seat];
    return `<li class="${p.seat ? '' : 'me'}">
      <span>${marks[rank]}　${names[p.seat]}</span>
      <span class="${delta < 0 ? 'loss' : 'gain'}">${signed(delta)}</span>
      <strong>${fmt(p.score)}</strong>
    </li>`;
  }).join('');
  byId('result').innerHTML = `<section class="summary" aria-label="结算">
    <span>${escape(game.round)} · ${game.honba} 本场 · ${ended ? '终场' : '本局结算'}</span>
    <h2>${escape(game.result.title)}</h2>
    <ul>${rows}</ul>
    ${game.pt != null ? `<p>预计段位分变化 <strong>${signed(game.pt)} PT</strong></p>` : ''}
    <button type="button" class="primary" id="continue">${ended ? '再来一场' : '下一局'}</button>
  </section>`;
  byId('continue').addEventListener('click', ended ? openSettings : () => update('next'));
}

function render(next) {
  const previous = game?.phase === 'playing' && game.id === next.id ? game : null;
  game = next;
  storage.set(gameKey, game.id);
  storage.set(optionsKey, {rank: game.rank, stars: game.stars, seat: game.seat, engine: game.engine_mode});
  byId('mode').innerHTML = `<span>四人南 · 金之间</span>${escape(game.rank)}${ranks[game.stars - 1]}`;
  renderBoard(previous);
  renderControls();
  renderAdvice();
  renderResult();
}

class GameError extends Error {
  constructor(status, text) {
    super(text);
    this.status = status;
  }
}

async function request(path, body) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 30000);
  try {
    const response = await fetch('/api/games' + path, {
      signal: controller.signal,
      cache: 'no-store',
      ...(body ? {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(body)
      } : {})
    });
    const data = await response.json();
    if (!response.ok) {
      const detail = typeof data.detail === 'string' ? data.detail : '无法处理这个动作，请重新同步。';
      throw new GameError(response.status, detail);
    }
    return data;
  } finally {
    clearTimeout(timeout);
  }
}

async function loadLatest(id, create) {
  if (id) {
    try { return await request('/' + encodeURIComponent(id)); }
    catch (e) {
      if (e.status !== 404) throw e;
      showMessage('之前的对局已过期，已重新开局。');
    }
  }
  return request('', create || storage.get(optionsKey) || {stars: 1, engine: 'auto'});
}

async function update(command, payload) {
  if (busy) return;
  busy = true;
  const screen = byId('felt');
  const loader = byId('loading');
  const fromKeyboard = document.activeElement.closest('[data-play], #continue')?.matches(':focus-visible');
  screen.setAttribute('aria-busy', 'true');
  byId('message').hidden = true;
  byId('new').disabled = true;
  byId('controls').inert = true;
  loader.querySelector('span').textContent = game ? '对局进行中…' : '正在开局…';
  const wait = setTimeout(() => { loader.hidden = false; }, 400);
  try {
    if (command === 'new') {
      render(await loadLatest(null, payload));
    } else if (command === 'sync') {
      render(await loadLatest(game?.id || storage.get(gameKey)));
    } else {
      const path = `/${encodeURIComponent(game.id)}/${command}`;
      try {
        render(await request(path, {version: game.version, ...payload}));
      } catch (e) {
        if (e.status !== 409 && e.status !== 404) throw e;
        showMessage('对局进度已更新，请重新选择。');
        render(await loadLatest(game.id));
      }
    }
  } catch (e) {
    const msg = e instanceof GameError ? e.message : '连接中断，请检查本地服务后重新同步。';
    showMessage(msg, () => update('sync'));
    if (!game) loader.querySelector('span').textContent = '等待连接';
    console.warn('对局同步失败', e);
  } finally {
    clearTimeout(wait);
    loader.hidden = Boolean(game);
    screen.setAttribute('aria-busy', 'false');
    byId('new').disabled = false;
    byId('controls').inert = false;
    busy = false;
    if (fromKeyboard) document.querySelector('#continue, [data-play]')?.focus();
  }
}

function chooseTile(index) {
  touchChoice = index;
  document.querySelectorAll('.slot').forEach(el => {
    el.classList.toggle('chosen', el.dataset.play === String(index));
  });
  const button = byId('confirm-tile');
  button.textContent = index == null ? '' : '确认' + getAction(index).label;
  button.hidden = index == null;
  byId('turn').hidden = index != null;
}

function markMatching(button) {
  const code = button?.dataset.tile.slice(0, 2);
  document.querySelectorAll('.drop').forEach(el => {
    el.classList.toggle('matches', el.dataset.tile.slice(0, 2) === code);
  });
}

function bind() {
  const controls = byId('controls');
  for (const event of ['pointerover', 'focusin']) {
    controls.addEventListener(event, e => markMatching(e.target.closest('.slot')));
  }
  for (const event of ['pointerout', 'focusout']) {
    controls.addEventListener(event, e => {
      if (!e.target.closest('.slot')?.contains(e.relatedTarget)) markMatching(null);
    });
  }
  byId('controls').addEventListener('click', e => {
    if (busy || !game) return;
    const button = e.target.closest('[data-play], #confirm-tile');
    if (!button) return;
    const index = button.id === 'confirm-tile' ? touchChoice : Number(button.dataset.play);
    if (index == null || !getAction(index)) return;
    if (button.classList.contains('slot') && e.pointerType === 'touch' && index !== touchChoice) {
      chooseTile(index);
      return;
    }
    // A very quick double click must not discard from the next hand state.
    const now = performance.now();
    if (e.detail > 1 && now - lastTap < 350) return;
    lastTap = now;
    update('play', {index});
  });
  byId('controls').addEventListener('keydown', e => {
    const keys = { ArrowLeft: -1, ArrowRight: 1 };
    if (e.key === 'Escape' && touchChoice != null) {
      chooseTile(null);
      return;
    }
    if (e.repeat && (e.key === 'Enter' || e.key === ' ')) {
      e.preventDefault();
      return;
    }
    if (!(e.key in keys)) return;
    const active = [...byId('controls').querySelectorAll('[data-play]')];
    const next = active.indexOf(e.target) + keys[e.key];
    if (active[next]) {
      e.preventDefault();
      active[next].focus();
    }
  });
  byId('advice').addEventListener('pointerover', e => {
    const item = e.target.closest('[data-candidate]');
    if (!item) return;
    document.querySelectorAll('[data-play]').forEach(el => {
      el.classList.toggle('preview', el.dataset.play === item.dataset.candidate);
    });
  });
  byId('advice').addEventListener('pointerout', e => {
    if (!e.target.closest('[data-candidate]')?.contains(e.relatedTarget)) {
      document.querySelectorAll('.preview').forEach(el => el.classList.remove('preview'));
    }
  });
  byId('toggle').addEventListener('click', () => {
    showing = !showing;
    storage.set(guideKey, showing);
    if (game) {
      renderAdvice();
      renderControls();
    }
  });
  byId('guide-button').addEventListener('click', () => byId('guide').showModal());
  byId('new').addEventListener('click', openSettings);
  document.querySelectorAll('[data-close]').forEach(b => b.addEventListener('click', () => b.closest('dialog').close()));
  byId('settings-form').addEventListener('submit', e => {
    e.preventDefault();
    const data = new FormData(e.target);
    byId('settings').close();
    update('new', {
      rank: data.get('rank'), stars: Number(data.get('stars')),
      engine: data.get('engine'), seat: Number(data.get('seat'))
    });
  });
  byId('retry').addEventListener('click', () => onFailure?.());
  byId('dismiss').addEventListener('click', () => { byId('message').hidden = true; });
}

setupTiles();
bind();
update('sync');
