(() => {
  'use strict';

  // Deinterleave the even and odd bits of an 8 × 8 Morton index.
  function morton(i) {
    const component = v => (v & 1) | ((v >> 1) & 2) | ((v >> 2) & 4);
    return [component(i), component(i >> 1)];
  }

  function curves(root, positions) {
    const length = 16;
    let start = 8;
    root.innerHTML = `
      <div class="curve-plots"></div>
      <div class="motion-controls">
        <span class="motion-play"></span>
        <div class="interval">
          <input type="range" min="0" max="${positions.length - length}" step="1"
                 aria-label="First block in the highlighted interval">
        </div>
        <span class="interval-label"></span>
      </div>`;
    const input = root.querySelector('input');
    const label = root.querySelector('.interval-label');
    const plots = root.querySelector('.curve-plots');

    function plot(name, order) {
      const panel = document.createElement('div');
      const title = document.createElement('h3');
      title.textContent = name;
      const graph = svg('svg', {viewBox: '0 0 256 256', role: 'img'});
      const cells = order.map(([x, y]) => svg('rect', {
        x: 32 * x + 1, y: 32 * y + 1, width: 30, height: 30, rx: 1
      }));
      const points = order.map(([x, y]) => [32 * x + 16, 32 * y + 16]);
      const trace = svg('polyline', {class: 'interval-trace'});
      const first = svg('circle', {r: 5, class: 'interval-start'});
      graph.append(...cells, svg('polyline', {points: points.join(' ')}), trace, first);
      panel.append(graph, title);
      plots.append(panel);

      return () => {
        cells.forEach((cell, i) => cell.classList.toggle('lit', i >= start && i < start + length));
        trace.setAttribute('points', points.slice(start, start + length).join(' '));
        first.setAttribute('cx', points[start][0]);
        first.setAttribute('cy', points[start][1]);
        graph.setAttribute('aria-label', name + ' path, ' + input.getAttribute('aria-valuetext'));
      };
    }
    const draw = [
      plot('Serpentine', positions.map((_, i) => {
        const row = Math.floor(i / 8);
        return [row % 2 ? 7 - (i % 8) : i % 8, row];
      })),
      plot('Morton', positions.map((_, i) => morton(i))),
      plot('Hilbert', positions)
    ];
    function select(index) {
      start = index;
      input.value = start;
      label.textContent = 'Blocks ' + (start + 1) + '–' + (start + length);
      input.setAttribute('aria-valuetext', label.textContent + ' of ' + positions.length);
      draw.forEach(render => render());
    }
    input.addEventListener('input', () => select(input.valueAsNumber));
    select(start);
    window.autoPlay(root, () => select(start + length + 4 > positions.length ? 0 : start + 4), {
      control: root.querySelector('.motion-play'), delay: 1250
    });
  }

  function propagation(root, positions, phases) {
    // The identity of each block stays fixed while phase labels change.
    const raster = positions.map(([x, y]) => y * 8 + x);
    const index = raster.map((_, cell) => raster.indexOf(cell));
    // The same source as in the bridge example. Its lower neighbor is
    // reachable in layer three but never shares a tile with the source.
    const origin = index[3 * 8 + 2];
    // Start near the macaw's eye. The article link replays the boundary example.
    let source = index[1 * 8 + 4];
    let layer = 0;
    root.innerHTML = `
      <div class="sequence">
        <div class="sequence-label"><span>Hilbert order</span><span></span></div>
        <svg viewBox="0 0 640 22" role="img"></svg>
      </div>
      <div class="reach-pair">
        <div>
          <h3>Direct attention</h3>
          <div class="reach-map" role="group" aria-label="Select a source block"></div>
          <div class="reach-count"></div>
        </div>
        <div>
          <h3>Across layers</h3>
          <div class="reach-map" role="group" aria-label="Select a source to trace through layers"></div>
          <div class="reach-count"></div>
        </div>
      </div>
      <div class="reach-key">
        <span>Source</span><span>Newly reached</span><span>Reached earlier</span>
      </div>
      <div class="motion-controls">
        <span class="motion-play"></span>
        <span>Layer</span>
        <div class="switch" role="group" aria-label="Propagation layer"></div>
      </div>`;
    const strip = root.querySelector('.sequence svg');
    const shift = root.querySelector('.sequence-label span:last-child');
    const slots = positions.map((_, i) => svg('rect', {x: 10 * i, y: 2, width: 9, height: 18}));
    const dot = svg('circle', {cy: 11, r: 4});
    const cuts = svg('path', {});
    strip.append(...slots, cuts, dot);
    function drawStrip(labels, direct) {
      const offset = phases[layer].offset / 64;
      const label = 'Shift by ' + offset + ' blocks';
      shift.textContent = offset ? label : 'No shift';
      strip.setAttribute('aria-label', 'Hilbert order, ' + shift.textContent +
        '. The highlighted tile contains block ' + (source + 1) + '.');
      slots.forEach((slot, i) => slot.classList.toggle('lit', direct.has(i)));
      cuts.setAttribute('d', labels.map((tile, i) =>
        i && tile !== labels[i - 1] ? 'M' + (10 * i - .5) + ' 0v22' : ''
      ).join(''));
      dot.setAttribute('cx', 10 * source + 4.5);
    }
    const controls = root.querySelector('.switch');
    const layerButtons = phases.map((_, i) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = i + 1;
      button.addEventListener('click', () => draw(i));
      controls.append(button);
      return button;
    });

    const maps = [...root.querySelectorAll('.reach-map')].map(grid => {
      const cells = index.map((block, cell) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.addEventListener('click', () => {
          source = block;
          draw(layer);
        });
        button.addEventListener('keydown', event => {
          const step = {ArrowUp: -8, ArrowDown: 8, ArrowLeft: -1, ArrowRight: 1}[event.key];
          if (!step) return;
          event.preventDefault();
          const next = (cell + step + 64) % 64;
          source = index[next];
          draw(layer);
          cells[next].focus();
        });
        grid.append(button);
        return button;
      });

      return (labels, previous, reached) => {
        cells.forEach((button, cell) => {
          const block = index[cell];
          const active = block === source;
          button.tabIndex = active ? 0 : -1;
          button.setAttribute('aria-pressed', active);
          const status = reached.has(block)
            ? previous.has(block) ? 'reached earlier' : 'newly reached'
            : 'outside the current reach';
          button.setAttribute('aria-label', 'Row ' + (1 + Math.floor(cell / 8)) +
            ', column ' + (1 + cell % 8) + ', ' + (active ? 'source' : status));
          button.classList.toggle('lit', reached.has(block));
          button.classList.toggle('prior', previous.has(block));
          // Draw each interior tile boundary once in the original spatial grid.
          const cut = other => labels[block] !== labels[index[other]];
          button.classList.toggle('right-cut', cell % 8 !== 7 && cut(cell + 1));
          button.classList.toggle('bottom-cut', cell < 56 && cut(cell + 8));
        });
        grid.nextElementSibling.textContent = reached.size + ' of 64 blocks';
      };
    });

    function draw(current) {
      layer = current;
      layerButtons.forEach((b, i) => b.setAttribute('aria-pressed', i === layer));
      const {labels} = phases[layer];
      const direct = new Set(labels.flatMap((tile, i) => tile === labels[source] ? [i] : []));
      drawStrip(labels, direct);
      // Forward reachability from a single source. Each next tile can receive
      // information if any of its blocks was reachable at the previous layer.
      let reached = new Set([source]), previous;
      for (let i = 0; i <= layer; i++) {
        const phase = phases[i].labels;
        previous = reached;
        const touched = new Set([...previous].map(block => phase[block]));
        reached = new Set(phase.flatMap((tile, i) => touched.has(tile) ? [i] : []));
      }
      maps[0](labels, previous, direct);
      maps[1](labels, previous, reached);
    }
    draw(0);
    const player = window.autoPlay(root, () => draw((layer + 1) % phases.length), {
      control: root.querySelector('.motion-play'), delay: () => layer === phases.length - 1 ? 2050 : 1550
    });
    $('#trace-origin').addEventListener('click', () => {
      player.pause();
      source = origin;
      draw(2);
    });
  }

  window.initMotion = ({centers, phases}) => {
    const positions = centers.map(point => point.map(v => Math.floor(v / 8)));
    curves($('#curves'), positions);
    propagation($('#reach'), positions, phases);
  };
})();
