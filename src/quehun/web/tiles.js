/* Original vector tile illustrations, all drawn on a 60 x 82 face. */
const blue = '#19375b';
const black = '#15283a';
const green = '#127057';
const red = '#bd3329';
const gilt = '#e8b85b';
const white = '#fffcdf';

function path(d, color, weight = 4) {
  return `<path d="${d}" fill="none" stroke="${color}" stroke-width="${weight}"
    stroke-linecap="round" stroke-linejoin="round" />`;
}

function disk(cx, cy, r, fill) {
  return `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${fill}"/>`;
}

function motif(count, geometry) {
  return Array.from({length: count}, (_, i) => `<g transform="rotate(${i * 360 / count})">${geometry}</g>`).join('');
}

function pip(x, y, r, color) {
  const rings = disk(0, 0, 10, color) +
    `<circle r="6.8" fill="none" stroke="${white}" stroke-width="1.35"/>` +
    motif(6, disk(0, 3.5, 1.2, white));
  return `<g transform="translate(${x} ${y}) scale(${r / 10})">${rings}</g>`;
}

function pin(n, aka) {
  if (n === 1) {
    return `<g transform="translate(30 41)">
      ${disk(0, 0, 26, blue)}${disk(0, 0, 23.8, white)}${disk(0, 0, 22, green)}
      ${motif(16, `<ellipse cy="-17.4" rx="2.25" ry="4" fill="${white}" />`)}
      ${disk(0, 0, 13, white)}${pip(0, 0, 11.6, red)}
    </g>`;
  }
  if (n === 2) return pip(30, 23, 15, green) + pip(30, 59, 15, blue);
  if (n === 3) return pip(16, 17, 11, blue) + pip(30, 41, 11, red) + pip(44, 65, 11, green);
  if (n === 4 || n === 5) {
    const a = aka ? red : green;
    const b = aka ? red : blue;
    const s = n === 4 ? 11.5 : 10.2;
    const y = n === 4 ? 24 : 19;
    return pip(17, y, s, a) + pip(43, y, s, b) +
      pip(17, 82 - y, s, b) + pip(43, 82 - y, s, a) + (n === 5 ? pip(30, 41, 10.5, red) : '');
  }
  const row = (y, c, r) => pip(18, y, r, c) + pip(42, y, r, c);
  if (n === 6) return row(16, green, 10.25) + row(42, red, 10.25) + row(65, red, 10.25);
  if (n === 7) {
    return pip(12, 13, 7.8, green) + pip(30, 22, 7.8, green) + pip(48, 31, 7.8, green)
      + row(49, red, 8.9) + row(69, red, 8.9);
  }
  if (n === 8) return [13, 32, 51, 70].map(y => row(y, blue, 8.6)).join('');
  return [green, red, blue].map((c, i) =>
    [12, 30, 48].map(x => pip(x, 19 + 22 * i, 8.2, c)).join('')
  ).join('');
}

function bamboo(x, y, color, height = 22, angle = 0) {
  return `<g transform="translate(${x} ${y}) rotate(${angle}) scale(${height / 24})" fill="${color}">
    <rect x="-4.4" y="-10" width="8.8" height="20" rx="2"/>
    ${[-10, 0, 10].map(c => `<rect x="-6" y="${c - 2}" width="12" height="4" rx="1.7"/>`).join('')}
    ${path('M-1.5 -7V-3M-1.5 3V7', white, 1.4)}
  </g>`;
}

function sou(n, aka) {
  if (n === 1) { // Crane, red crown and pine.
    return `<path fill="${green}" d="M8 40 Q24 23 45 38 Q48 52 34 53 L19 72 L23 54 5 66 13 49 3 51Z"/>
      <path fill="${blue}" d="M9 40Q24 32 39 43L15 55 22 44 5 55Z"/>
      ${path('M15 69 L31 53 M22 72 L36 53 M30 71 L40 54', green, 3)}
      ${path('M36 48 Q52 45 41 32 C17 14 38 6 44 15', green, 6.3)}
      ${path('M33 15 Q38 9 44 14', red, 6)}
      ${path('M28 12L24 7 M26 18L17 18', red, 3.6)}
      <path d="M43 15L56 20 42 21Z" fill="${blue}"/>
      ${disk(39, 17, 4.3, green)}${disk(40, 16, 1.7, white)}
      ${path('M15 39L25 36 M28 43L14 50 M30 48L22 57', white, 1.6)}`;
  }
  if (n === 2) return bamboo(30, 22, green, 32) + bamboo(30, 60, green, 32);
  if (n === 3) return bamboo(30, 23, green, 32) + bamboo(17, 58, green, 32) + bamboo(43, 58, green, 32);
  const pair = (y, c, h = 26) => bamboo(16, y, c, h) + bamboo(44, y, c, h);
  const triple = (y, mid = green) => bamboo(12, y, green, 20) + bamboo(30, y, mid, 20) + bamboo(48, y, green, 20);
  if (n === 4) return pair(23, green, 31) + pair(59, green, 31);
  if (n === 5) return pair(20, aka ? red : green) + bamboo(30, 41, red, 24) + pair(62, aka ? red : green);
  if (n === 6) return [17, 41, 65].map(y => pair(y, green, 21)).join('');
  if (n === 7) return bamboo(30, 17, red, 21) + triple(41) + triple(65);
  if (n === 8) {
    return [1, -1].map(sign =>
      bamboo(9, 41 + sign * 14, green, 20, sign * 11) +
      bamboo(23, 41 + sign * 21, blue, 20, -sign * 11) +
      bamboo(37, 41 + sign * 21, blue, 20, sign * 11) +
      bamboo(51, 41 + sign * 14, green, 20, -sign * 11)
    ).join('');
  }
  return triple(17, red) + triple(41, red) + triple(65, red);
}

const han = [
  '',
  'M12 22L49 19',
  'M19 12L40 10M10 31L50 28',
  'M17 9L41 7 M20 20L39 18 M10 33L50 30',
  'M12 10L13 34M12 11L48 8L47 33M14 32L46 30M25 12Q26 24 18 26M35 11V20Q35 25 43 23',
  'M15 9L45 7M27 9L22 32M17 20L40 18L38 30M9 34L50 31',
  'M27 7L33 13M10 18L49 15M22 23Q18 30 12 34M36 23L46 32',
  'M10 22L49 14M25 6V27Q25 37 44 31L46 25',
  'M21 11Q19 23 8 32M31 8L43 28L51 32',
  'M11 17L38 12L35 26Q34 35 48 30L50 25M24 6Q24 27 10 35',
];

const bottomMan = 'M9 44L51 42M21 40L22 46M39 39L38 46 M16 50L17 62 M16 50L45 48L44 61L17 62M17 56L44 54 M30 50L30 72 M11 66L11 77 M11 66L50 64L48 77L44 75 M20 73L39 70M39 69L42 73';

const characters = {
  E: [black, 'M7 20L53 17 M13 28L14 49 M13 28L47 26L46 47L14 49M14 39L46 36 M30 8L30 73 M27 48Q19 60 5 66 M33 49L47 62L55 64'],
  S: [black, 'M7 20L53 17 M30 8L28 30 M9 32L10 71 M9 32L51 29L50 73L43 70 M19 37L23 44 M40 36L35 43 M18 47L42 45 M17 57L42 54M30 48V68'],
  W: [black, 'M6 16L54 14 M9 31L10 68M9 31L51 28L50 67M10 65L50 63M24 17L23 37Q22 48 15 54 M36 16V43Q36 51 46 47'],
  N: [black, 'M5 33L20 30 M22 12V70 M5 59L21 49 M51 25L35 40 M35 11V59Q35 71 52 65L54 54'],
  C: [red, 'M10 24L11 53 M10 24L50 21L49 50L11 52M30 8L30 74'],
  F: [green, 'M12 12L25 10Q22 24 6 32M9 18L16 23 M31 9Q38 23 54 29 M43 10L38 15M50 16L44 21M18 28L39 27M8 37L24 35L23 45L12 46L10 55L24 54L22 70L15 68 M31 44Q36 41 35 34L44 33V40Q44 44 51 41 M31 50L48 48Q45 62 28 71 M33 53Q39 65 53 68'],
};

function glyph(code) {
  if (code === 'P') {
    return `<g fill="none" stroke="${blue}">
      <rect x="8" y="10" width="44" height="62" rx="2.5" stroke-width="3.6"/>
      <rect x="12.4" y="14.4" width="35.2" height="53.2" stroke-width="1.4"/>
      <path d="M8 10L17 19M52 10L43 19M8 72L17 63M52 72L43 63" stroke-width="2.3"/>
    </g>`;
  }
  if (code in characters) {
    const [color, d] = characters[code];
    return path(d, color, code === 'F' ? 3.9 : code === 'C' ? 5.7 : 4.8);
  }
  const n = Number(code[0]);
  const aka = code.endsWith('r');
  let body;
  if (code[1] === 'p') body = pin(n, aka);
  else if (code[1] === 's') body = sou(n, aka);
  else body = path(han[n], aka ? red : black, 4.4) + path(bottomMan, red, 3.25);
  return body + (aka ? disk(53, 6, 4, gilt) + disk(53, 6, 2.5, red) : '');
}

const suits = { m: '万', p: '筒', s: '索' };
const honors = { E: '东', S: '南', W: '西', N: '北', P: '白', F: '发', C: '中' };
const codes = [
  ...Object.keys(suits).flatMap(s => Array.from({ length: 9 }, (_, i) => (i + 1) + s)),
  ...Object.keys(honors), '5mr', '5pr', '5sr'
];

export function tileName(code) {
  if (!codes.includes(code)) return '暗牌';
  if (code in honors) return honors[code];
  const number = '零一二三四五六七八九'[code[0]];
  return (code.endsWith('r') ? '赤' : '') + number + suits[code[1]];
}

export function setupTiles() {
  document.body.insertAdjacentHTML('afterbegin',
    `<svg width="0" height="0" class="symbols" aria-hidden="true"><defs>
      ${codes.map(code => `<symbol viewBox="0 0 60 82" id="pai-${code}">${glyph(code)}</symbol>`).join('')}
    </defs></svg>`);
}

export function tile(code) {
  if (!codes.includes(code)) return '<span class="pai back" aria-hidden="true"></span>';
  const name = tileName(code);
  return `<span class="pai" title="${name}" aria-label="${name}" role="img">
    <svg viewBox="0 0 60 82" aria-hidden="true"><use href="#pai-${code}"/></svg>
  </span>`;
}
