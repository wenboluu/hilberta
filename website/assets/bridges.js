'use strict';

// Inspect the same block throughout. The first layer's four square tiles
// separate slightly so readers can see which way each attention link runs.
(() => {
  const patterns = [
    ['base', 'No bridge', 'Within the image, the blue block reads only its own tile.'],
    ['dir1', 'Directed K1', 'The blue block and its right neighbor choose each other. Below them, the arrow only points up.'],
    ['rec1', 'Reciprocal K1', 'Add the missing reverse arrow. Both neighbors can now exchange information with the blue block.'],
    ['rewire', 'Rewired', 'Keep both two-way links. Move their endpoints along the cut, away from the blue block.']
  ];

  function macaw({grid, phases}) {
    const map = $('#ablation svg');
    const phase = phases[0];
    const block = grid[3][3];
    const coords = [];
    const size = 44, gap = 48;
    const origin = k => size * k + (k >= 4 ? gap : 0);
    const rect = (x, y, style) => svg('rect', {x, y, width: size, height: size, class: style});
    for (const row of [0, 4]) {
      for (const col of [0, 4]) {
        const tile = svg('svg', {
          x: origin(col), y: origin(row), width: size * 4, height: size * 4,
          viewBox: [col, row, 4, 4].join(' '), overflow: 'hidden'
        });
        tile.append(svg('image', {href: 'assets/macaw.webp', width: 8, height: 8}));
        map.append(tile);
      }
    }
    grid.forEach((row, y) => row.forEach((id, x) => {
      coords[id] = [origin(x), origin(y)];
      map.append(rect(...coords[id], id === block ? 'chosen' : 'cell'));
    }));
    const overlay = svg('g', {});
    map.append(overlay);

    function link(other, out, incoming) {
      const [x, y] = coords[block], [u, v] = coords[other];
      const dx = u - x, dy = v - y;
      const distance = Math.hypot(dx, dy);
      const inset = (size / 2 - 4) * distance / Math.max(Math.abs(dx), Math.abs(dy));
      const half = distance / 2 - inset;
      const angle = Math.atan2(dy, dx) * 180 / Math.PI;
      const transform = 'translate(' + (x + u + size) / 2 + ' ' + (y + v + size) / 2 + ') rotate(' + angle + ')';
      const tip = direction => 'M' + direction * (half - 10) + ' -9L' + direction * half +
        ' 0L' + direction * (half - 10) + ' 9';
      const d = 'M-' + half + ' 0H' + half + (out ? tip(1) : '') + (incoming ? tip(-1) : '');
      overlay.append(rect(u, v, 'endpoint'), svg('path', {transform, d}), svg('path', {transform, d, class: 'shaft'}));
    }

    return (id, name, description) => {
      overlay.replaceChildren();
      // Directed K1 can include a mutual choice and a one-way choice at once.
      const links = phase[id];
      const outgoing = new Set(links.filter(([q]) => q === block).map(([, k]) => k));
      const incoming = new Set(links.filter(([, k]) => k === block).map(([q]) => q));
      for (const other of new Set([...outgoing, ...incoming])) {
        link(other, outgoing.has(other), incoming.has(other));
      }
      map.setAttribute('aria-label', name + '. ' + description);
    };
  }

  function heading(row, label) {
    const th = document.createElement('th');
    th.scope = 'row';
    th.append(label);
    row.append(th);
  }

  function metrics(runs) {
    for (const [key, label, decimals, direction] of [
      ['lpips', 'LPIPS ↓', 4, -1], ['psnr', 'PSNR ↑', 2, 1], ['ssim', 'SSIM ↑', 4, 1],
      ['fid', 'FID ↓', 2, -1], ['kid', 'KID ×10³ ↓', 2, -1], ['clip', 'CLIP ↑', 4, 1]
    ]) {
      const row = $('#bridge-quality tbody').insertRow();
      heading(row, label);
      const values = patterns.map(([id]) => runs[id][key]);
      const best = Math.max(...values.map(v => direction * v));
      for (const v of values) {
        const cell = row.insertCell();
        cell.textContent = (key === 'kid' ? v * 1000 : v).toFixed(decimals);
        if (direction * v === best) cell.className = 'best';
      }
    }
    for (const [id, label] of patterns) {
      if (id === 'rec1') continue;
      const row = $('#bridge-pairs tbody').insertRow();
      const run = runs[id];
      heading(row, label);
      row.insertCell().textContent = run.delta_lpips.toFixed(4);
      row.insertCell().textContent = run.ci95.map(v => v.toFixed(4)).join('–');
      row.insertCell().textContent = (100 * run.win_rate).toFixed(1) + '%';
    }
  }

  function compare([{runs}, demo]) {
    const draw = macaw(demo);
    const table = $('#ablation figure tbody');
    let active;
    function select(index) {
      active = index;
      draw(...patterns[index]);
      $('#ablation .bridge-action').textContent = patterns[index][2];
      buttons.forEach((button, i) => button.setAttribute('aria-pressed', i === index));
    }
    const buttons = patterns.map(([id, name], i) => {
      const row = table.insertRow();
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = name;
      button.addEventListener('click', () => select(i));
      heading(row, button);
      row.insertCell().textContent = id === 'base' ? '0%' : '+' + runs[id].extra_pct.toFixed(2) + '%';
      row.insertCell().textContent = runs[id].lpips.toFixed(4);
      return button;
    });
    select(matchMedia('(prefers-reduced-motion: reduce)').matches ? 2 : 0);
    metrics(runs);
    window.autoPlay($('#ablation figure'), () => select((active + 1) % patterns.length), {
      control: $('#ablation .player'), delay: () => active === 0 ? 1800 : 3000
    });
  }

  Promise.all([loadData('ablation'), loadData('bridge-demo')]).then(compare).catch(err => {
    $('#ablation figure').hidden = true;
    $('#ablation details').hidden = true;
    console.error(err);
  });
})();
