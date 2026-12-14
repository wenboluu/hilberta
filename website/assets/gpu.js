'use strict';

(() => {
  // Schematic of an HBM stack and one enlarged streaming multiprocessor.
  function packageView(root) {
    const k = window.HilbertIso;
    const plan = (x, y, w, d, r = 0) => ({x, y, w, d, r});
    const base = plan(0, 0, 440, 170, 7);
    const p = k.fitProjection(k.boxCorners(base, -9, 36), 640, 310,
      {pad: 13, azimuth: 69, elevation: 34});
    const item = (rect, z, h, name = '', inside = '') =>
      k.solidSvg(k.slabOf(rect, z, h, p, 4, h > 3 ? 1.1 : 0), {className: name, inner: inside});
    const pad = (rect, z, name = 'trace') =>
      '<path class="' + name + '" d="' + k.planOutline(rect, z, p, 3) + '"/>';
    const many = (n, fn) => Array.from({length: n}, (_, i) => fn(i)).join('');
    const rim = (rect, z, w = 3) => pad(k.insetPlan(rect, w), z, 'rim');
    const foil = (x, y, w, d, z, name) => pad(plan(x, y, w, d, .35), z, name);
    const parts = [];
    function component(x, y, content) {
      parts.push([k.depthOf([x,y,0], p), content]);
    }

    // Substrate, laminated edge and interposer.
    const bed = plan(31, 21, 378, 128, 5);
    const chassis = [
      item(base, -9, 3, 'underlay'), item(base, -6, 6, 'substrate', rim(base, 0, 3.5)),
      item(bed, 0, 4, 'interposer', rim(bed, 4)),
      many(2, edge => many(30, i => foil(49 + 11.6 * i, edge ? 154 : 6, 6.5, 10, 0, 'contact'))),
      many(2, edge => many(4, i => {
        const x = edge ? 416 : 10, y = 26 + i * 33;
        return item(plan(x, y, 14, 17, 1), 0, 3, 'capacitor',
          foil(x, y, 14, 4, 3, 'contact') + foil(x, y + 13, 14, 4, 3, 'contact'));
      })),
      many(4, i => {
        const y = 51 + i * 22;
        return many(4, j => foil(188, y + j * 3.2, 68, 1.8, 4, 'bus'));
      })
    ];

    // Sixteen illustrative consecutive vector addresses on the memory lid.
    const hbm = plan(46, 36, 142, 98, 3);
    const layers = many(5, i =>
      item(hbm, 4 + 5 * i, 1.6, 'separator') + item(hbm, 5.6 + 5 * i, 3.4, 'die'));
    const lid = rim(hbm, 32) + many(16, i =>
      foil(54 + i * 8, 45, 6.2, 80, 32, 'memory-slot'));
    component(117, 85, layers + item(hbm, 29, 3, 'lid', lid));

    const chip = plan(241, 33, 155, 104, 3);
    const die = item(chip, 4, 8, 'die', rim(chip, 12) +
      many(4, i => many(5, j => foil(282, 47 + i * 22 + j * 3.2, 22, 1.8, 12, 'wire'))));
    const banks = many(4, i => {
      const bank = plan(249, 43 + i * 22, 34, 19, 1);
      const contacts = many(10, j => foil(bank.x + 2 + 3.1 * j, bank.y + 2.5, 1.95, 14, 17, 'register'));
      return item(bank, 12, 5, 'bank', contacts);
    });
    const units = many(4, row => many(4, col => {
      const unit = plan(303 + col * 21.5, 43 + row * 22, 19, 19, 1);
      const grid = many(4, v => many(4, u => foil(unit.x + 2 + 4 * u, unit.y + 2 + 4 * v,
        3.15, 3.15, 16, 'cell')));
      return item(unit, 12, 4, 'unit', grid);
    }));
    component(319, 85, die + banks + units);

    for (const x of [198, 220]) {
      for (const y of [30, 127]) {
        component(x, y, item(plan(x, y, 11, 13, 1), 4, 3, 'capacitor',
          foil(x, y, 11, 3, 7, 'contact') + foil(x, y + 10, 11, 3, 7, 'contact')));
      }
    }
    const device = root.querySelector('#device');
    device.innerHTML = chassis.join('') + parts.sort((a, b) => a[0] - b[0]).map(row => row[1]).join('');
    // Move a short pulse along the actual projected bus and register traces.
    for (let i = 0; i < 4; i++) {
      for (const [stage, x, end, z] of [['sram', 188, 241, 5], ['compute', 283, 303, 12]]) {
        const at = u => k.iso([u, 56 + 22 * i, z], p).join(' ');
        device.append(svg('path', {class: 'pulse ' + stage, pathLength: 100,
          d: 'M' + at(x) + 'L' + at(end)}));
      }
    }
    return device;
  }

  function coalescing(root) {
    const diagram = root.querySelector('svg');
    const controls = [...root.querySelectorAll('.switch button')];
    let packed = false;
    const lanes = Array.from({length: 8}, (_, i) => i);
    diagram.append(svg('text', {x: 3, y: 18}, '8 threads'),
      svg('text', {x: 557, y: 18, 'text-anchor': 'end'}, '4 bytes each'));
    function draw() {
      const group = svg('g', {});
      // Same eight active lanes. Each group of eight words is an aligned sector.
      const address = t => packed ? 24 + t : 8 * t;
      const center = word => 70 * Math.floor(word / 8) + 10.5 + 7 * (word % 8);
      const words = lanes.map(address);
      const sectors = new Set(words.map(word => Math.floor(word / 8)));
      for (const i of lanes) {
        const sector = svg('g', {class: sectors.has(i) ? 'sector touched' : 'sector'});
        sector.append(svg('rect', {x: i * 70 + 3, y: 112, width: 64, height: 36, rx: 3}));
        for (const j of lanes) {
          const word = i * 8 + j;
          sector.append(svg('rect', {x: center(word) - 2.7, y: 117, width: 5.4, height: 26,
            class: words.includes(word) ? 'used' : 'idle'}));
        }
        group.append(sector);
      }
      for (const i of lanes) {
        const x = i * 70 + 35, u = center(words[i]);
        const d = `M${x} 41 C${x} 77 ${u} 73 ${u} 112`;
        group.append(svg('path', {d, class: 'route'}),
          svg('path', {d, class: 'transfer', pathLength: 100}),
          svg('circle', {cx: x, cy: 41, r: 6}));
      }
      const label = sectors.size + (packed ? ' sector' : ' sectors') + ' · ' + sectors.size * 32 + ' bytes covered';
      $('#sector-count').innerHTML = '<strong>' + label + '</strong><span>32 bytes used (' + 100 / sectors.size + '%)</span>';
      diagram.setAttribute('aria-label', (packed ? 'Contiguous' : 'Scattered') +
        ' reads. Eight threads use 32 bytes. ' + label + '.');
      controls.forEach((button, i) => button.setAttribute('aria-pressed', i === Number(packed)));
      diagram.querySelector('g')?.remove();
      diagram.append(group);
    }
    controls.forEach((button, i) => button.addEventListener('click', () => {
      packed = !!i;
      draw();
    }));
    draw();
    window.autoPlay(root, () => {
      packed = !packed;
      draw();
    }, {control: root.querySelector('.player'), delay: 2600});
  }

  window.prepareGpu = (panel, raster, packed) => {
    const root = panel.querySelector('#gpu-demo');
    const layouts = [...root.querySelectorAll('.gpu-heading button')];
    const stages = [...root.querySelectorAll('.gpu-stages button')];
    const fields = raster.map(() => document.createElement('span'));
    let order = 0, step = 0, selected, device, slots;
    const captions = [
      'Read the four pairs of vectors from the memory stack on the left.',
      'Stage the vectors in shared memory beside the compute units.',
      'The compute units on the right reuse those vectors for all four queries.'
    ];
    function display() {
      if (!device) return;
      const ids = order ? packed : raster;
      const active = ids.map(i => selected.includes(i));
      const n = active.filter((lit, i) => lit && !active[i - 1]).length;
      const ranges = n === 1 ? '1 contiguous range' : n + ' separate ranges';
      fields.forEach((field, i) => {
        field.textContent = ids[i] + 1;
        field.classList.toggle('chosen', active[i]);
        slots[i].classList.toggle('chosen', active[i]);
      });
      layouts.forEach((button, i) => button.setAttribute('aria-pressed', i === order));
      stages.forEach((button, i) => button.setAttribute('aria-pressed', i === step));
      $('#ranges').textContent = ranges;
      $('#gpu-step').textContent = captions[step];
      device.dataset.stage = ['hbm', 'sram', 'compute'][step];
      device.setAttribute('aria-label', 'GPU cutaway. ' + ranges + '. ' + captions[step]);
    }
    function mount() {
      if (device) return;
      coalescing(panel.querySelector('#coalescing'));
      device = packageView(root);
      slots = device.querySelectorAll('.memory-slot');
      root.querySelector('.gpu-addresses').append(...fields);
      layouts.forEach((b, i) => b.addEventListener('click', () => {
        order = i;
        step = 0;
        display();
      }));
      stages.forEach((b, i) => b.addEventListener('click', () => { step = i; display(); }));
      display();
      window.autoPlay(root, () => {
        step = (step + 1) % stages.length;
        if (step === 0) order = 1 - order;
        display();
      }, {control: root.querySelector('.player'), delay: 2200});
    }
    panel.addEventListener('reveal', mount);
    return ids => {
      selected = ids;
      step = 0;
      display();
    };
  };
})();
