// One decision at a time. The rules state always remains available unchanged.
const grace = 90, deadline = 1400;
const face = tile => tile.slice(0, 2);
const rules = note => ({engine: 'rules', note, ms: 0});

function eligible(state, evidence) {
  if (!evidence || state.selfBlocked || state.prompts?.includes('win') ||
      evidence.available?.includes('win') || evidence.context?.riichi?.[0] ||
      !Array.isArray(evidence.hand) || evidence.hand.length !== state.hand?.length ||
      !evidence.hand.every((tile, i) => tile === state.hand[i])) return false;
  if (evidence.kind === 'discard') return state.status === 'ready' && state.candidates?.length > 0;
  const call = state.call_advice;
  return evidence.kind === 'call' && state.status === 'waiting' && call && call.action !== 'check' &&
    call.offered === evidence.offered && call.seat === evidence.seat && [1, 2, 3].includes(call.seat) &&
    evidence.available?.some(action => ['chi', 'pon'].includes(action) &&
      (!state.prompts || state.prompts.includes(action)));
}

function legalCall(advice, state, evidence) {
  if (!advice || advice.offered !== evidence.offered || advice.seat !== evidence.seat) return false;
  const {action, consumed, offered, discard} = advice;
  if (action === 'pass' || action === 'check') return true;
  if (!['chi', 'pon'].includes(action) || !evidence.available.includes(action) ||
      (state.prompts && !state.prompts.includes(action)) ||
      !Array.isArray(consumed) || consumed.length !== 2) return false;
  // Remove exact physical copies first. Kuikae ignores the colour of a five.
  const rest = [...state.hand];
  for (const tile of consumed) {
    const i = rest.indexOf(tile);
    if (i < 0) return false;
    rest.splice(i, 1);
  }
  if (!rest.includes(discard) || face(discard) === face(offered)) return false;
  if (action === 'pon') return consumed.every(t => face(t) === face(offered));
  if (advice.seat !== 3 || !consumed.every(t => t[1] === offered[1])) return false;
  const [a, b, c] = [...consumed, offered].map(t => Number(t[0])).sort((x, y) => x - y);
  if (b !== a + 1 || c !== b + 1) return false;
  // If the two consumed tiles were adjacent, neither outside end is legal.
  const other = Number(offered[0]) === a ? c + 1 : a - 1;
  return discard[1] !== offered[1] || Number(offered[0]) === b || Number(discard[0]) !== other;
}

function modelPatch(data, state, evidence) {
  const {engine, note, ms} = data;
  if (typeof note !== 'string' || !Number.isFinite(ms) || ms < 0) return null;
  const patch = {inference: {engine, note, ms}};
  if (engine === 'rules') return patch;
  if (engine !== 'mortal') return null;
  if (evidence.kind === 'call') {
    if (!legalCall(data.advice, state, evidence)) return null;
    return {...patch, call_advice: data.advice};
  }
  const list = data.candidates;
  if (!Array.isArray(list) || !list.length || list.length > 3 ||
      new Set(list.map(c => c?.tile)).size !== list.length || !list.every(c =>
    Number.isInteger(c?.index) && typeof c.tile === 'string' && state.hand[c.index] === c.tile &&
    typeof c.reason === 'string' &&
    !state.call_limits?.some(t => face(t) === face(c.tile)) && Array.isArray(c.improvements) &&
    c.improvements.every(i => typeof i?.tile === 'string' && Number.isInteger(i.count) &&
      i.count > 0 && i.count <= 4))) return null;
  patch.candidates = list;
  if (!('riichi_advice' in data) && state.riichi_advice?.discard !== list[0].tile) {
    patch.riichi_advice = undefined;
  } else if ('riichi_advice' in data) {
    const reach = data.riichi_advice;
    if (reach !== null && (!['riichi', 'hold', 'check'].includes(reach?.action) ||
        reach.discard !== list[0].tile || typeof reach.reason !== 'string')) return null;
    patch.riichi_advice = reach;
  }
  return patch;
}

export function createLiveEngine({render}) {
  let enabled = true, current = null, last = '', displayed = '';

  function show(state, key = '') {
    const signature = JSON.stringify({...state, ms: null});
    if (signature === last) return;
    last = signature;
    displayed = state.status === 'ready' || state.call_advice ? key || 'rules' : '';
    render(state);
  }

  function paint(job, patch) {
    job.patch = patch;
    show({...job.state, ...patch}, job.key);
  }

  function stop(job, abort = true) {
    if (!job?.controller) return;
    clearTimeout(job.delay);
    clearTimeout(job.timeout);
    if (abort) job.controller.abort();
    job.controller = null;
  }

  function expire(job) {
    if (job !== current || !job.controller) return;
    stop(job);
    paint(job, {inference: rules('Mortal 响应超时')});
  }

  async function evaluate(job, body) {
    job.controller = new AbortController();
    const start = performance.now();
    job.delay = setTimeout(() => {
      if (job !== current || !job.controller) return;
      if (performance.now() - start >= deadline) return expire(job);
      paint(job, {inference: rules('等待 Mortal')});
    }, grace);
    job.timeout = setTimeout(() => expire(job), deadline);
    let patch;
    try {
      const response = await fetch('/api/live/mortal', {
        method: 'POST', credentials: 'omit', cache: 'no-store', body,
        signal: job.controller.signal, headers: {'Content-Type': 'application/json'},
      });
      if (!response.ok) throw Error();
      const data = await response.json();
      if (job !== current || !job.controller) return;
      patch = modelPatch(data, job.state, job.evidence) ||
        {inference: rules('Mortal 建议未通过核对')};
    } catch {
      patch = {inference: rules('Mortal 暂不可用')};
    }
    if (job !== current || !job.controller) return;
    // A background opener may run its timeout late while PiP is visible.
    if (performance.now() - start >= deadline) return expire(job);
    stop(job, false);
    paint(job, patch);
  }

  function accept(state, evidence = null) {
    const body = eligible(state, evidence) ? JSON.stringify(evidence) : '';
    const key = body && JSON.stringify([state.source, state.sharing, state.prompts, state.call_limits, body]);
    if (key && current?.key === key && current.enabled === enabled) {
      current.state = state;
      if (current.patch) paint(current, current.patch);
      return;
    }
    // In the declaration step the riichi button disappears while the same
    // fourteen tiles remain. Keep the checked tenpai discard only when every
    // other piece of evidence (including the source and table) is identical.
    const declaration = key && enabled && current?.enabled &&
      current.patch?.inference?.engine === 'mortal' &&
      current.patch.riichi_advice?.action === 'riichi' &&
      current.evidence?.available?.includes('riichi') && !evidence.available?.length &&
      !state.prompts?.length && current.key === JSON.stringify([
        state.source, state.sharing, current.state.prompts, state.call_limits,
        JSON.stringify({...evidence, available: current.evidence.available}),
      ]) ? current.patch : null;
    stop(current);
    const job = current = {state, evidence, key, enabled};
    if (!key) return paint(job, {inference: undefined});
    if (!enabled) return paint(job, {inference: rules('已关闭 Mortal')});
    if (declaration) return paint(job, {...declaration, declaring: true});
    if (displayed && displayed !== key) {
      show({...state, status: 'checking', candidates: [], riichi_advice: undefined,
        call_advice: undefined, message: '正在核对建议…', inference: undefined});
    }
    evaluate(job, body);
  }

  function enable(value) {
    if (enabled === value) return;
    enabled = value;
    if (current) accept(current.state, current.evidence);
  }

  function cancel() {
    stop(current);
    current = null;
    last = displayed = '';
  }

  return {accept, enable, get enabled() { return enabled; }, cancel};
}
