'use strict';

const $ = selector => document.querySelector(selector);
const svg = (tag, attrs, text) => {
  const element = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [name, value] of Object.entries(attrs)) element.setAttribute(name, value);
  if (text !== undefined) element.textContent = text;
  return element;
};

function syncReadingPath() {
  const reading = readingPath();
  document.documentElement.dataset.reading = reading;
  history.replaceState({...history.state, reading}, '');
  for (const a of document.querySelectorAll('.reading a')) {
    if (a.hash === '#' + reading) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  }
}
syncReadingPath();
window.addEventListener('hashchange', syncReadingPath);

function paperExamples() {
  const root = $('#examples');
  const pairs = [...root.querySelectorAll('.sample')];
  let current = 0;
  let requested = 0;
  async function select(delta) {
    requested = (requested + delta + pairs.length) % pairs.length;
    const index = requested;
    // Keep both old images on screen until both replacements are ready.
    const ready = [...pairs[index].children].map(image => {
      image.loading = 'eager';
      return image.decode();
    });
    try {
      await Promise.all(ready);
    } catch (error) {
      console.error(error);
      return;
    }
    if (requested !== index) return;
    pairs[current].hidden = true;
    pairs[index].hidden = false;
    current = index;
    $('.sample-number').textContent = (current + 1) + ' / ' + pairs.length;
  }
  $('#examples .previous').addEventListener('click', () => select(-1));
  $('#examples .next').addEventListener('click', () => select(1));
  window.autoPlay(root, () => select(1), {control: $('#examples .player'), delay: 4200});
}

function bindChoice(attr, change) {
  const buttons = [...document.querySelectorAll('[data-' + attr + ']')];
  for (const button of buttons) {
    button.addEventListener('click', () => {
      buttons.forEach(b => b.setAttribute('aria-pressed', b === button));
      change(button.dataset[attr]);
    });
  }
}

// Each consecutive group of four real blocks occupies a 2x2 area.
// Show that area as one patch so the opening diagram fits at phone sizes.
function overview(centers) {
  const order = centers.filter((_, i) => i % 4 === 0).map(
    ([x, y]) => [Math.floor(x / 16), Math.floor(y / 16)]
  );
  compareOrders(order);
  const path = $('#path');
  const strips = $('#strips');
  const matrix = $('#tile-mask');
  const points = order.map(([x, y]) => [x * 80 + 40, y * 80 + 40].join(',')).join(' ');
  for (let i = 1; i < 4; i++) {
    const p = i * 80;
    path.append(svg('path', {d: 'M' + p + ' 0v320 M0 ' + p + 'h320', class: 'seam'}));
  }
  for (const cls of ['halo', 'curve']) {
    path.append(svg('polyline', {points, class: cls, fill: 'none'}));
  }
  const [sx, sy] = order[0];
  path.append(svg('circle', {cx: sx * 80 + 40, cy: sy * 80 + 40, r: 6, class: 'start'}));
  const [ex, ey] = order.at(-1);
  path.append(svg('path', {
    d: 'M' + (ex * 80 + 32) + ' ' + (ey * 80 + 46) + 'l8 -9 8 9',
    class: 'end', fill: 'none'
  }));

  // Use the same view of the painting in both panels. Keep the eye clear
  // of the grid lines and map each cell to the matching background offset.
  const scale = 1.08;
  const origin = [1, .4];
  const image = $('.photo img');
  image.style.transformOrigin = origin.map(v => 100 * v + '%').join(' ');
  image.style.transform = 'scale(' + scale + ')';
  const offset = (cell, axis) =>
    100 * (cell + origin[axis] * (scale - 1) * 4) / (scale * 4 - 1) + '%';
  let strip;
  order.forEach(([x, y], i) => {
    if (i % 4 === 0) {
      strip = document.createElement('button');
      strip.type = 'button';
      strip.setAttribute('aria-label', 'Tile ' + (i / 4 + 1));
      strips.append(strip);
    }
    const patch = document.createElement('span');
    patch.style.backgroundSize = (400 * scale) + '% ' + (400 * scale) + '%';
    patch.style.backgroundPosition = [x, y].map(offset).join(' ');
    strip.append(patch);
  });
  for (let i = 0; i < 4; i++) {
    matrix.append(svg('rect', {x: i * 80, y: i * 80, width: 80, height: 80, fill: 'var(--blue)'}));
  }
  for (let i = 1; i < 16; i++) {
    const p = i * 20;
    matrix.append(svg('path', {d: 'M' + p + ' 0v320 M0 ' + p + 'h320', class: 'matrix-grid'}));
  }

  // All three views index the same four tiles. Keep the sequence fixed.
  let pinned = null, current = null;
  const groups = [...strips.children].map((button, i) => {
    const region = svg('g', {class: 'region'});
    for (const [x, y] of order.slice(i * 4, i * 4 + 4)) {
      region.append(svg('rect', {x: x * 80, y: y * 80, width: 80, height: 80}));
    }
    path.append(region);
    const square = matrix.querySelectorAll('rect')[i];
    for (const target of [region, button, square]) {
      target.addEventListener('pointermove', e => {
        if (e.pointerType === 'mouse') highlight(i);
      });
      target.addEventListener('pointerleave', () => highlight(pinned ?? current));
      target.addEventListener('click', () => {
        current = null;
        pinned = pinned === i ? null : i;
        highlight(pinned);
      });
    }
    button.addEventListener('focus', () => highlight(i));
    button.addEventListener('blur', () => highlight(pinned));
    return {region, button, square};
  });
  function highlight(index) {
    groups.forEach(({region, button, square}, i) => {
      const muted = index !== null && i !== index;
      region.classList.toggle('muted', muted);
      button.classList.toggle('muted', muted);
      square.classList.toggle('muted', muted);
      button.setAttribute('aria-pressed', pinned === i);
    });
  }
  $('#overview').addEventListener('keydown', event => {
    if (event.key === 'Escape') {
      player.pause();
      current = pinned = null;
      highlight(null);
    }
  });
  highlight(null);
  const player = window.autoPlay($('#overview'), () => {
    current = current === null ? 0 : current === 3 ? null : current + 1;
    highlight(current);
  }, {
    control: $('#overview .player'), delay: 1350,
    onPlay() {
      current = pinned = null;
      highlight(null);
    }
  });
}

// Attention entries are directed and include self. A shared side between
// adjacent image patches counts once, even when attention is reciprocal.
function compareOrders(order) {
  const cells = Array.from({length: 16}, (_, i) => i);
  const hilbert = [];
  order.forEach(([x, y], i) => { hilbert[y * 4 + x] = Math.floor(i / 4); });
  const sides = [];
  for (const i of cells) {
    if (i % 4 !== 3) sides.push([i, i + 1]);
    if (i < 12) sides.push([i, i + 4]);
  }
  const x = i => 20 + (i % 4) * 40;
  const y = i => 20 + Math.floor(i / 4) * 40;
  function plot(selector, tiles) {
    const root = $(selector);
    const kept = sides.filter(([a, b]) => tiles[a] === tiles[b]);
    const entries = cells.reduce((sum, i) => sum + tiles.filter(t => t === tiles[i]).length, 0);
    for (const [i, j] of kept) {
      root.append(svg('line', {x1: x(i), y1: y(i), x2: x(j), y2: y(j)}));
    }
    for (const i of cells) root.append(svg('circle', {cx: x(i), cy: y(i), r: 6.5}));
    root.setAttribute('aria-label', kept.length + ' of ' + sides.length +
      ' side-adjacent pairs connected using ' + entries + ' attention entries');
    root.nextElementSibling.innerHTML = '<b>' + kept.length + ' / ' + sides.length +
      '</b> local links<span>' + entries + ' scores</span>';
  }
  plot('#full-links', cells.map(() => 0));
  plot('#row-links', cells.map(i => Math.floor(i / 4)));
  plot('#hilbert-links', hilbert);
}

// Indices refer to blocks in the actual packed sequence, including wrapped tiles.
function diagram({centers, phases}) {
  const points = centers.map(pt => pt.map(v => (v + 0.5) * 5));
  overview(centers);
  const mask = $('#mask');
  const blocks = $('#blocks');
  const position = ([x, y]) => Math.floor(y / 40) * 8 + Math.floor(x / 40);
  const raster = points.map(position);
  let query = 14, phase = 0, mode = 'bridge';

  const buttons = Array.from({length: 64}, (_, cell) => {
    const index = raster.indexOf(cell);
    const button = document.createElement('button');
    button.type = 'button';
    button.addEventListener('click', () => select(index));
    button.addEventListener('keydown', event => {
      const delta = {ArrowLeft: -1, ArrowRight: 1, ArrowUp: -8, ArrowDown: 8}[event.key];
      if (!delta) return;
      event.preventDefault();
      const next = (cell + delta + 64) % 64;
      select(raster.indexOf(next));
      buttons[next].focus();
    });
    blocks.append(button);
    return button;
  });
  function select(index) {
    query = index;
    draw();
  }
  const arrows = svg('svg', {viewBox: '0 0 320 320', 'aria-hidden': true});
  blocks.append(arrows);
  function drawBridges(neighbors) {
    arrows.replaceChildren();
    const [x, y] = points[query];
    for (const key of neighbors) {
      const [u, v] = points[key];
      const angle = Math.atan2(v - y, u - x) * 180 / Math.PI;
      const transform = 'translate(' + (x + u) / 2 + ' ' + (y + v) / 2 + ') rotate(' + angle + ')';
      const d = 'M-9 0H9 M-5-4L-9 0L-5 4 M5-4L9 0L5 4';
      arrows.append(svg('path', {transform, d}), svg('path', {transform, d, class: 'core'}));
    }
  }
  const square = (x, y, width, fill) => svg('rect', {x, y, width, height: width, fill});
  function draw() {
    const {labels, edges} = phases[phase];
    const full = mode === 'full';
    const links = mode === 'bridge' ? edges : [];
    const tile = labels[query];
    const inTile = i => full || labels[i] === tile;
    const neighbors = links.flatMap(([a, b]) => a === query ? [b] : b === query ? [a] : []);
    const keys = labels.filter((_, i) => inTile(i)).length;
    const count = keys * 64 + links.length * 2;

    for (let i = 0; i < 64; i++) {
      const b = buttons[raster[i]];
      const state = i === query ? 'query' : inTile(i) ? 'key' : neighbors.includes(i) ? 'bridge' : 'skipped';
      b.className = state;
      b.setAttribute('aria-pressed', i === query);
      b.setAttribute('aria-label', 'Block ' + (i + 1) + ', ' + state);
      b.tabIndex = i === query ? 0 : -1;
    }
    drawBridges(neighbors);
    // Compress each run of equal tile labels into one square/rectangle.
    // A wrapped tile occupies all four corners of the matrix.
    const runs = [];
    labels.forEach((label, i) => {
      if (!runs.length || (!full && label !== labels[i - 1])) runs.push({i, n: 0, label});
      runs.at(-1).n++;
    });
    mask.replaceChildren();
    for (const row of runs) {
      for (const col of runs) {
        if (row.label !== col.label) continue;
        mask.append(svg('rect', {
          x: col.i * 5, y: row.i * 5, width: col.n * 5, height: row.n * 5,
          fill: inTile(row.i) ? 'var(--key)' : 'var(--other)'
        }));
      }
    }
    for (const [a, b] of links) {
      mask.append(square(a * 5, b * 5, 5, 'var(--bridge)'), square(b * 5, a * 5, 5, 'var(--bridge)'));
    }
    mask.append(svg('rect', {x: 0, y: query * 5, width: 320, height: 5, fill: 'var(--guide)'}));
    for (let i = 0; i < 64; i++) {
      if (inTile(i)) mask.append(square(i * 5, query * 5, 5, 'var(--blue)'));
    }
    for (const key of neighbors) {
      mask.append(square(key * 5 - 1.5, query * 5 - 1.5, 8, 'var(--bridge)'));
      mask.lastChild.setAttribute('stroke', 'white');
    }
    mask.setAttribute('aria-label', 'Block ' + (query + 1) + ' attends to ' +
      (keys + neighbors.length) + ' blocks. ' + count + ' of 4096 image block pairs are computed.');
    const skipped = ((1 - count / 4096) * 100).toFixed(1);
    const extra = neighbors.length ? ' + <b class="orange">' + neighbors.length +
      (neighbors.length === 1 ? ' bridge' : ' bridges') + '</b>' : '';
    $('#explanation').innerHTML = '<span><b class="blue">' + keys + ' blocks</b>' + extra +
      '</span><span><b>' + skipped + '%</b> of pairs skipped</span>';
    document.querySelectorAll('[data-mode]').forEach(b => b.setAttribute('aria-pressed', b.dataset.mode === mode));
    document.querySelectorAll('[data-layer]').forEach(b => {
      b.disabled = full;
      b.setAttribute('aria-pressed', Number(b.dataset.layer) === phase);
    });
  }

  bindChoice('mode', value => { mode = value; draw(); });
  bindChoice('layer', value => { phase = Number(value); draw(); });
  draw();
  window.autoPlay($('.explorer'), () => {
    if (mode === 'bridge') phase = (phase + 1) % phases.length;
    mode = mode === 'tile' ? 'bridge' : 'tile';
    draw();
  }, {control: $('.explorer .player'), delay: () => mode === 'bridge' ? 1900 : 1450});
}

const names = ['Full FLUX', '4 tiles / K1', '16 tiles / K3', 'CLEAR', 'SpargeAttn'];
const ratio = (full, value) => (full / value).toFixed(2) + '×';

// The gallery, scatter plot and tables share one key for the five methods.
function marker(i) {
  const path = ['M-7-1.6H-1.6V-7H1.6V-1.6H7V1.6H1.6V7H-1.6V1.6H-7Z',
    'M-6 0a6 6 0 1 0 12 0a6 6 0 1 0-12 0', 'M-5.5-5.5h11v11h-11Z',
    'M0-7L7 5H-7Z', 'M0-7L7 0L0 7L-7 0Z'];
  return svg('path', {d: path[i], class: 'mark'});
}

function methodIcon(i, leader = false) {
  const icon = svg('svg', {viewBox: '-8 -8 16 16', 'aria-hidden': 'true'});
  if (leader) icon.append(svg('circle', {r: 9, class: 'frontier-ring'}));
  icon.append(marker(i));
  return icon;
}

// Compare the reported measurements before rounding. Row zero is Full FLUX,
// the timing reference, and has no paired fidelity measurement.
function paretoFrontier(rows, metric, direction) {
  const frontier = new Set();
  for (let i = 1; i < rows.length; i++) {
    const time = rows[i][7];
    const quality = direction * rows[i][metric];
    const dominated = rows.some((other, j) =>
      j > 0 && other[7] <= time && direction * other[metric] >= quality &&
      (other[7] < time || direction * other[metric] > quality));
    if (!dominated) frontier.add(i);
  }
  return frontier;
}

function tradeoffs(rows, res, metric, frontier) {
  const plot = $('#tradeoffs .plot > svg');
  const detail = $('#tradeoffs .point-detail');
  detail.hidden = true;
  const wide = res === '2048';
  const [title, scale, precision, digits] = {
    4: ['LPIPS', [.65, .55, .45, .35], 2, 4],
    0: ['FID', wide ? [58, 56, 54, 52] : [55, 53, 51, 49], 0, 2],
    3: ['CLIP', [.245, .251, .257, .263], 3, 4]
  }[metric];
  const width = plot.clientWidth;
  const small = width < 475;
  const left = small ? 44 : 54;
  const right = width - (small ? 17 : 23);
  const bottom = 227;
  const start = wide ? 1.4 : 1.02, span = wide ? .5 : .16;
  const x = gain => left + (right - left) * (gain - start) / span;
  const y = v => bottom - 196 * (v - scale[0]) / (scale.at(-1) - scale[0]);
  const ticks = small ? 2 : wide ? 5 : 4;
  plot.replaceChildren();
  plot.setAttribute('viewBox', '0 0 ' + width + ' 262');
  const leaders = [...frontier].map(i => names[i]).join(' and ');
  plot.setAttribute('aria-label', title + ' versus denoising speedup. Faster and better is up and right. ' +
    'On the Pareto frontier at ' + res + '², ' + leaders + '.');
  for (let i = 0; i <= ticks; i++) {
    const gain = start + span * i / ticks;
    plot.append(svg('text', {x: x(gain), y: 251, 'text-anchor': 'middle'}, gain.toFixed(wide && !small ? 1 : 2) + '×'));
  }
  for (const v of scale) {
    const cy = y(v);
    plot.append(svg('line', {x1: left, x2: right, y1: cy, y2: cy}),
      svg('text', {x: left - 9, y: cy + 4, 'text-anchor': 'end'}, v.toFixed(precision)));
  }
  if (frontier.size > 1) {
    const points = [...frontier].sort((a, b) => rows[b][7] - rows[a][7])
      .map(i => x(rows[0][7] / rows[i][7]) + ',' + y(rows[i][metric]));
    plot.append(svg('polyline', {points: points.join(' '), class: 'frontier-link'}));
  }
  const labels = ['', '4 tiles', '16 tiles', 'CLEAR', 'SpargeAttn'];
  rows.forEach((row, i) => {
    if (!i) return;
    const gain = rows[0][7] / row[7];
    const cx = x(gain), cy = y(row[metric]);
    const leader = frontier.has(i);
    const value = title + ' ' + row[metric].toFixed(digits);
    const readout = value + ' · ' + gain.toFixed(2) + '× · ' + row[7].toFixed(2) + ' s';
    const point = svg('g', {
      'data-method': i, transform: 'translate(' + cx + ' ' + cy + ')',
      role: 'img', tabindex: 0,
      'aria-label': (i < 3 ? 'HilbertA ' : '') + names[i] + ', ' + readout +
        (leader ? ', Pareto frontier' : '')
    });
    // Keep text clear of nearby points and inside the plot at both resolutions.
    const below = i === (!wide && metric === 0 ? 1 : 2) || (i === 3 && !wide) || (i === 4 && wide && metric !== 4);
    const label = svg('text', {y: below ? 26 : -17, 'text-anchor': 'middle'}, labels[i]);
    point.append(svg('circle', {r: 16, fill: 'transparent', class: 'hit'}));
    if (leader) point.append(svg('circle', {r: 10, class: 'frontier-ring'}));
    point.append(marker(i), label);
    plot.append(point);
    const half = label.getBBox().width / 2;
    const center = Math.max(left + half - 5, Math.min(width - half - 5, cx));
    label.setAttribute('x', center - cx);
    function show() {
      detail.textContent = labels[i] + ' · ' + readout;
      detail.hidden = false;
    }
    const hide = () => { detail.hidden = true; };
    point.addEventListener('pointerenter', e => { if (e.pointerType === 'mouse') show(); });
    point.addEventListener('pointerleave', e => { if (e.pointerType === 'mouse') hide(); });
    point.addEventListener('focus', show);
    point.addEventListener('click', () => { point.focus({preventScroll: true}); show(); });
    point.addEventListener('blur', hide);
    point.addEventListener('keydown', e => { if (e.key === 'Escape') hide(); });
  });
}

function results(data) {
  let resolution = '2048', measure = 4, frontier;
  const drawPlot = () => tradeoffs(data.quality[resolution], resolution, measure, frontier);
  const compact = matchMedia('(max-width: 900px)');
  const metrics = [
    ['Time ↓', 7, 2, -1], ['Speedup ↑', 7, 2, -1], ['LPIPS ↓', 4, 4, -1],
    ['PSNR ↑', 5, 2, 1], ['SSIM ↑', 6, 4, 1], ['FID ↓', 0, 2, -1],
    ['KID ×10³ ↓', 1, 2, -1], ['CLIP ↑', 3, 4, 1]
  ];
  const table = $('#quality');
  function render() {
    const rows = data.quality[resolution];
    const source = resolution === '2048'
      ? 'HilbertA timings predate 2048² fine-tuning.'
      : 'We timed paired Triton with merged LoRA and evaluated images from Flex64.';
    $('#metric-note').textContent = '2,048 COCO prompts · H100 · batch 1 · ' + source;
    const narrow = compact.matches;
    const direction = metrics.find(([, index]) => index === measure)[3];
    frontier = paretoFrontier(rows, measure, direction);
    drawPlot();
    const best = metrics.map(([, i, , dir]) => Math.max(...rows.slice(1).map(r => dir * r[i])));
    table.tHead.replaceChildren();
    table.tBodies[0].replaceChildren();
    const head = table.tHead.insertRow();
    const header = (tr, text) => {
      const th = document.createElement('th');
      th.scope = tr === head ? 'col' : 'row';
      th.textContent = text;
      tr.append(th);
      return th;
    };
    function method(tr, i) {
      const short = ['Full', '4 tiles', '16 tiles', 'CLEAR', 'Sparge'];
      const label = narrow ? short[i] : (i === 1 || i === 2 ? 'HilbertA ' : '') + names[i];
      const th = header(tr, label);
      th.title = data.names[i];
      th.dataset.method = i;
      if (frontier.has(i)) {
        th.classList.add('on-frontier');
        th.title += ' · Pareto frontier';
        th.setAttribute('aria-label', th.title);
      }
      if (narrow && i !== 3) {
        const sub = document.createElement('span');
        sub.textContent = ['FLUX', 'K1', 'K3', '', 'Attn'][i];
        th.append(sub);
      }
      th.prepend(methodIcon(i, frontier.has(i)));
    }
    function metric(tr, j) {
      const th = header(tr, metrics[j][0]);
      if (j === 1 || metrics[j][1] === measure) th.classList.add('plot-axis');
      if (narrow && j === 1) th.textContent = 'Gain ↑';
      if (narrow && j === 6) th.innerHTML = 'KID ↓<span>×10³</span>';
    }
    function cell(tr, i, j) {
      const row = rows[i];
      const [, idx, digits, dir] = metrics[j];
      const td = tr.insertCell();
      td.dataset.method = i;
      if (frontier.has(i)) td.classList.add('on-frontier');
      let value = row[idx] === null ? '—' : row[idx].toFixed(digits);
      if (j === 0) value += ' s';
      if (j === 1) value = ratio(rows[0][7], row[7]);
      if (idx === 1) value = (1000 * row[1]).toFixed(2);
      td.textContent = value;
      if (idx === 1) {
        const sd = document.createElement('span');
        sd.textContent = ' ± ' + (1000 * row[2]).toFixed(2);
        td.append(sd);
      }
      if (i && dir * row[idx] === best[j]) td.classList.add('best');
    }
    header(head, narrow ? 'Metric' : 'Method');
    if (narrow) {
      rows.forEach((_, i) => method(head, i));
      metrics.forEach((_, j) => {
        const tr = table.tBodies[0].insertRow();
        metric(tr, j);
        rows.forEach((_, i) => cell(tr, i, j));
      });
    } else {
      metrics.forEach((_, j) => metric(head, j));
      rows.forEach((_, i) => {
        const tr = table.tBodies[0].insertRow();
        method(tr, i);
        metrics.forEach((_, j) => cell(tr, i, j));
      });
    }
  }

  const area = $('#results');
  let focus = '';
  function emphasize(id) {
    if (id === focus) return;
    focus = id;
    area.querySelectorAll('[data-method]').forEach(el =>
      el.classList.toggle('dim', !!id && el.dataset.method !== id));
  }
  area.addEventListener('pointerover', e => {
    if (e.pointerType !== 'mouse') return;
    const id = e.target.closest('[data-method]')?.dataset.method;
    emphasize(id && id !== '0' ? id : '');
  });
  area.addEventListener('pointerleave', () => emphasize(''));
  compact.addEventListener('change', render);
  bindChoice('measure', value => { measure = Number(value); render(); });
  bindChoice('resolution', value => { resolution = value; render(); });
  render();
  new ResizeObserver(drawPlot).observe($('#tradeoffs .plot'));
}

function chart(id, rows, ticks) {
  const root = $(id);
  const xs = [56, 203, 350];
  const y = v => 193 - (v - 1) * 161 / (ticks.at(-1) - 1);
  const label = (x, y, text, cls) => svg('text', {x, y, class: cls}, text);
  const desc = [];
  for (const tick of ticks) {
    root.append(svg('line', {x1: 35, x2: 373, y1: y(tick), y2: y(tick),
      class: tick === 1 ? 'reference' : 'rule'}));
    root.append(label(27, y(tick) + 4, tick + '×', 'axis'));
  }
  [1024, 2048, 4096].forEach((res, i) => root.append(label(xs[i], 225, res + '²', 'resolution')));
  for (const method of [1, 2]) {
    const pts = rows[method].map((v, i) => [xs[i], y(rows[0][i] / v)]);
    const series = svg('g', {class: method === 1 ? 'four' : 'sixteen'});
    series.append(svg('polyline', {points: pts.map(p => p.join(',')).join(' '), fill: 'none'}));
    pts.forEach(([x, cy], i) => {
      const gain = ratio(rows[0][i], rows[method][i]);
      const bottom = method === 1 && cy < 162;
      const value = label(x, cy + (bottom ? 22 : -13), gain, 'value');
      // Offset overlapping 1024² labels.
      if (i === 0) {
        value.setAttribute('x', x + 4);
        value.setAttribute('y', method === 1 ? cy - 18 : cy - 38);
      }
      series.append(svg('circle', {cx: x, cy, r: 4.5}), value);
      desc.push(names[method] + ' at ' + (1024 << i) + ': ' + gain);
    });
    root.append(series);
  }
  root.setAttribute('aria-label', 'Speedups over Full FLUX. ' + desc.join('. '));
}

function scaling(data) {
  chart('#kernel', data.kernel_ms, [1, 4, 8, 12, 16]);
  chart('#denoiser', data.denoiser_ms, [1, 2, 3, 4]);
  const table = $('#latencies');
  for (const [name, rows] of [['Kernel / layer', data.kernel_ms], ['Forward', data.denoiser_ms]]) {
    const group = table.createTBody();
    group.insertRow().innerHTML = '<th scope="col">' + name +
      '</th><th scope="col">1024²</th><th scope="col">2048²</th><th scope="col">4096²</th>';
    rows.forEach((row, i) => {
      const tr = group.insertRow();
      tr.innerHTML = '<th scope="row" data-method="' + i + '">' + names[i] + '</th>';
      row.forEach(ms => tr.insertCell().textContent = ms === null ? 'OOM' : ms.toFixed(3));
    });
  }
}

$('#copy').addEventListener('click', async event => {
  const button = event.currentTarget.querySelector('span');
  try {
    await navigator.clipboard.writeText($('#citation code').textContent);
    button.textContent = 'Copied';
  } catch {
    window.getSelection().selectAllChildren($('#citation code'));
    button.textContent = 'Text selected';
  }
});

async function loadData(name) {
  const response = await fetch('data/' + name + '.json');
  if (!response.ok) throw new Error('Could not load ' + name);
  return response.json();
}
function unavailable(err) {
  $('#load-error').hidden = false;
  console.error(err);
}
Promise.all([loadData('demo'), $('.photo img').decode()]).then(([demo]) => {
  diagram(demo);
  window.initMotion(demo);
  window.initOpening(demo);
  paperExamples();
  // Direct links can land before the interactive figures reserve their space.
  const target = document.getElementById(location.hash.slice(1));
  if (target && target !== $('#main') && !target.matches('dialog')) target.scrollIntoView();
}).catch(unavailable);
loadData('results').then(data => { results(data); scaling(data); }).catch(unavailable);
