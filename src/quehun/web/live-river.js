// Times are monotonic milliseconds. A normal mask is read every 1.2 s.
// A button may precede a readable discard by one mask, or trail it by a
// 420 ms hand scan and a confirmation frame. Repaints never extend a claim.
const maxGap = 2200, buttonLead = 1600, buttonLag = 750, lifetime = 2200;
const isTile = t => typeof t === 'string' && /^(?:[1-9][mps]|5[mps]r|[ESWNPFC])$/.test(t);

function snapshot(context) {
  const {rivers, indicators = [], river_slots: slots} = context || {};
  if (!Array.isArray(rivers) || rivers.length !== 4 ||
      !Array.isArray(indicators) || !indicators.every(isTile) ||
      (slots != null && (!Array.isArray(slots) || slots.length !== 4))) return null;
  const rows = [];
  for (let seat = 0; seat < 4; seat++) {
    const row = rivers[seat], indices = slots?.[seat];
    if (!Array.isArray(row) || !row.every(isTile)) return null;
    if (slots && (!Array.isArray(indices) || indices.length !== row.length ||
        indices.some((n, i) => !Number.isInteger(n) || n < 0 || n >= 18 ||
          (i > 0 && n <= indices[i - 1])))) return null;
    // Copy values. The caller may reuse arrays between frames.
    rows.push(row.map((tile, i) => ({tile, position: indices?.[i] ?? i})));
  }
  return {rows, key: JSON.stringify(rows), table: JSON.stringify([indicators, Boolean(slots)])};
}

function oneAppend(before, after) {
  let added = null;
  for (let seat = 0; seat < 4; seat++) {
    const row = before.rows[seat], next = after.rows[seat];
    if (row.some(({tile, position}, i) =>
      next[i]?.tile !== tile || next[i].position !== position)) return null;
    if (row.length === next.length) continue;
    const last = next.at(-1);
    if (added || next.length !== row.length + 1 ||
        last.position !== (row.at(-1)?.position ?? -1) + 1) return null;
    added = {seat, tile: last.tile};
  }
  return added;
}

export function createRiverTracker() {
  let board, lastTime, button, buttonAt, event, blocked;
  let lastSeen;

  function reset() {
    board = event = null;
    lastTime = buttonAt = -Infinity;
    button = '';
    blocked = false;
    lastSeen = Array.from({length: 4}, () => []);
  }
  reset();

  function observe(context, now, prompts = []) {
    const next = snapshot(context);
    if (!next || !Number.isFinite(now) || !Array.isArray(prompts) ||
        prompts.includes('win') || context.riichi?.[0]) {
      reset();
      return null;
    }
    const mask = ['chi', 'pon'].filter(p => prompts.includes(p)).join(',');
    if (now < lastTime || now - lastTime > maxGap || next.table !== board?.table) reset();
    const before = board;
    board = next;
    lastTime = now;
    // A clipped river may be stable for several frames. Remember the cells
    // already occupied so restoring its old tail cannot look like a new turn.
    const fresh = next.rows.map((row, seat) => {
      if (!row.length) return false;
      const end = row.at(-1).position;
      const prior = lastSeen[seat][end] ?? -Infinity;
      for (let i = 0; i <= end; i++) lastSeen[seat][i] = now;
      return now - prior >= maxGap;
    });
    if (mask !== button) {
      if (button) {
        event = null;
        // Do not transfer one prompt's discard to a different action mask.
        blocked = Boolean(mask);
      }
      button = mask;
      buttonAt = now;
    }
    if (!before) return null;
    if (blocked) {
      if (!mask && before.key === next.key) blocked = false;
      return null;
    }
    if (event && now - event.at >= lifetime) {
      if (event.shown && mask) blocked = true;
      event = null;
    }
    if (blocked) return null;

    if (before.key !== next.key) {
      // A glow can temporarily hide the very tile just seen. While hidden
      // return nothing. An exact restoration keeps the original timestamp.
      const sameEvent = event && mask && (next.key === event.old || next.key === event.new);
      if (!sameEvent) {
        const added = oneAppend(before, next);
        if (!added || !fresh[added.seat] || event?.shown || (mask && added.seat === 0)) {
          // A missing old face cannot become a fresh append on recovery.
          event = null;
          blocked = true;
          return null;
        }
        event = added.seat ? {added, at: now, old: before.key, new: next.key} : null;
      }
    }
    if (!mask || !event || next.key !== event.new ||
        event.at - buttonAt > buttonLead || buttonAt - event.at > buttonLag ||
        (mask.includes('chi') && event.added.seat !== 3)) return null;
    event.shown = true;
    return {...event.added};
  }

  return {reset, observe};
}
