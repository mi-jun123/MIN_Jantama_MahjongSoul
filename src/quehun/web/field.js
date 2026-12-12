/* Manual results only. No game state, account information or remote calls. */
const recordsKey = 'min.field.v1';
const optionsKey = 'min.field.options.v1';
const byId = id => document.getElementById(id);
const form = byId('field-form');
const dialog = byId('delete-dialog');
const categories = ['rank', 'stars', 'room', 'length'];
const columns = ['date', ...categories, 'place', 'score', 'pt'];
const digits = '零一二三四';
let records = [];
let deleting = null;
let writing = false;

function today() {
  const d = new Date();
  return [d.getFullYear(), d.getMonth() + 1, d.getDate()].map(v => String(v).padStart(2, '0')).join('-');
}

function feedback(text, error = false) {
  const info = byId('feedback');
  info.classList.toggle('error', error);
  info.textContent = text;
}

function validChoice(key, value) {
  return [...byId(key).options].some(option => !option.disabled && option.value === String(value));
}

function validRecord(row) {
  if (!row || typeof row.id !== 'string' || !row.id || !/^\d{4}-\d{2}-\d{2}$/.test(row.date)) return false;
  const date = new Date(row.date + 'T00:00:00Z');
  return Number.isFinite(date.valueOf()) && date.toISOString().slice(0, 10) === row.date &&
    Number.isInteger(row.stars) && Number.isInteger(row.place) &&
    [...categories, 'place'].every(key => validChoice(key, row[key])) &&
    Number.isSafeInteger(row.score) && (row.pt === null || Number.isSafeInteger(row.pt));
}

function readRecords() {
  const result = JSON.parse(localStorage.getItem(recordsKey) ?? '[]');
  if (!Array.isArray(result) || !result.every(validRecord) ||
      new Set(result.map(r => r.id)).size !== result.length) {
    throw new Error('Record format mismatch');
  }
  return result;
}

function restoreOptions() {
  byId('date').value = byId('date').max = today();
  try {
    const last = JSON.parse(localStorage.getItem(optionsKey));
    for (const key of categories) {
      if (last && validChoice(key, last[key])) byId(key).value = last[key];
    }
  } catch { /* Preferences are optional. Existing scores are checked separately. */ }
}

function groupLabel(row) {
  return `${row.rank}${digits[row.stars]}星 · ${row.room} · ${row.length}`;
}

function cell(tr, text, className) {
  const td = tr.insertCell();
  td.textContent = text;
  if (className) td.className = className;
  return td;
}

function groupCell(tr, row) {
  const td = tr.insertCell();
  const label = document.createElement('span');
  label.className = 'profile';
  label.textContent = `${row.rank}${digits[row.stars]}星`;
  const room = document.createElement('span');
  room.className = 'room-label';
  room.textContent = `${row.room} · ${row.length}`;
  td.append(label, ' ', room);
}

function points(tr, pt, average = false) {
  if (pt === null) {
    cell(tr, '—', 'unknown').title = '未知';
    return;
  }
  const prefix = pt > 0 ? '+' : '';
  const tone = pt > 0 ? 'positive' : pt < 0 ? 'negative' : '';
  cell(tr, prefix + (average ? pt.toFixed(1) : pt), tone);
}

function confirmDelete(row) {
  deleting = row.id;
  byId('delete-detail').textContent =
    `${row.date} · ${groupLabel(row)} · ${digits[row.place]}位 · ${row.score} 点`;
  dialog.showModal();
}

function render() {
  const history = byId('history').tBodies[0];
  const summary = byId('groups').tBodies[0];
  history.replaceChildren();
  summary.replaceChildren();
  const groups = new Map();
  for (const row of records) {
    const label = groupLabel(row);
    if (!groups.has(label)) groups.set(label, {row, n: 0, fourth: 0, sum: 0, known: 0});
    const stats = groups.get(label);
    stats.n++;
    if (row.place === 4) stats.fourth++;
    if (row.pt !== null) {
      stats.known++;
      stats.sum += row.pt;
    }
    const tr = history.insertRow();
    cell(tr, row.date);
    groupCell(tr, row);
    cell(tr, digits[row.place] + '位');
    cell(tr, row.score.toLocaleString('en-US'));
    points(tr, row.pt);
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.textContent = '删除';
    remove.addEventListener('click', () => confirmDelete(row));
    tr.insertCell().append(remove);
  }
  for (const stats of groups.values()) {
    const tr = summary.insertRow();
    groupCell(tr, stats.row);
    cell(tr, stats.n);
    cell(tr, (100 * stats.fourth / stats.n).toFixed(1) + '%');
    points(tr, stats.known ? stats.sum / stats.known : null, true);
    cell(tr, stats.known);
  }
  byId('no-groups').hidden = byId('no-history').hidden = Boolean(records.length);
  byId('valid-note').hidden = !records.length;
  byId('count').textContent = `共 ${records.length} 场`;
  byId('export').disabled = !records.length;
}

function load() {
  try {
    records = readRecords();
    render();
  } catch {
    feedback('无法读取本地记录，已保留原数据。请检查浏览器的存储权限和数据格式。', true);
  }
}

function change(edit) {
  if (writing) return false;
  writing = true;
  byId('save').disabled = byId('confirm-delete').disabled = true;
  try {
    // Read the latest list from disk and finish the save before a reload.
    const next = edit(readRecords());
    localStorage.setItem(recordsKey, JSON.stringify(next));
    records = next;
    render();
    return true;
  } catch {
    feedback('未能写入，请检查本地存储权限、剩余空间和数据格式。原记录未被覆盖。', true);
    return false;
  } finally {
    writing = false;
    byId('save').disabled = byId('confirm-delete').disabled = false;
  }
}

form.addEventListener('submit', event => {
  event.preventDefault();
  const data = new FormData(form);
  const row = {
    id: crypto.randomUUID(),
    date: data.get('date'),
    rank: data.get('rank'),
    stars: Number(data.get('stars')),
    room: data.get('room'),
    length: data.get('length'),
    place: Number(data.get('place')),
    score: Number(data.get('score')),
    pt: data.get('pt') === '' ? null : Number(data.get('pt')),
  };
  if (!validRecord(row) || row.date > today()) {
    feedback('请检查日期、段位和顺位。点数与 PT 请填写整数。', true);
    return;
  }
  if (!change(list => [row, ...list].sort((a, b) => b.date.localeCompare(a.date)))) return;

  // A second click cannot submit the same result. Separate games with identical results remain valid.
  for (const key of ['place', 'score', 'pt']) byId(key).value = '';
  feedback('已保存在当前浏览器。');
  try {
    const preferences = Object.fromEntries(categories.map(key => [key, row[key]]));
    localStorage.setItem(optionsKey, JSON.stringify(preferences));
  } catch {
    feedback('已保存记录。未能记住上次选择，请检查本地存储空间。');
  }
});

byId('cancel-delete').addEventListener('click', () => dialog.close());
byId('confirm-delete').addEventListener('click', () => {
  const id = deleting;
  const saved = change(list => list.filter(row => row.id !== id));
  dialog.close();
  if (saved) feedback('已删除这场记录。');
});

byId('export').addEventListener('click', () => {
  if (!records.length) return;
  // Dates, enum labels and integer fields are validated, no free text is exported.
  const rows = records.map(row => columns.map(key => row[key] ?? '').join(','));
  rows.unshift('日期,段位,星级,房间,场长,顺位,终局点数,实际PT变化');
  const csv = new Blob(['\uFEFF', rows.join('\r\n'), '\r\n'], {type: 'text/csv;charset=utf-8'});
  const link = document.createElement('a');
  link.href = URL.createObjectURL(csv);
  link.download = `雀魂实战记录-${today()}.csv`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
});

window.addEventListener('storage', event => {
  if (!event.key || event.key === recordsKey) load();
});
byId('date').addEventListener('focus', () => { byId('date').max = today(); });
restoreOptions();
load();
