'use strict';

(() => {
  const cells = Array.from({length: 16}, (_, i) => i);
  const row = i => Math.floor(i / 4);
  const col = i => i % 4;
  const quadrant = i => Math.floor(row(i) / 2) * 2 + Math.floor(col(i) / 2);
  const number = n => n.toLocaleString('en-US');
  const macaw = () => {
    const image = $('.photo img').cloneNode(false);
    image.alt = '';
    image.style.transformOrigin = '100% 40%';
    image.style.transform = 'scale(1.08)';
    return image;
  };

  function gridImage(parent) {
    parent.classList.add('opening-image');
    parent.append(macaw());
    return cells.map(i => {
      const patch = document.createElement('span');
      patch.className = 'opening-patch';
      parent.append(patch);
      return patch;
    });
  }

  // The parent player supplies all timers and controls visibility and motion.
  function sequence(root, choices, render, delay, first = 0) {
    let index = first;
    const choose = i => {
      index = i;
      choices.forEach((button, j) => button.setAttribute('aria-pressed', i === j));
      render(i);
    };
    choices.forEach((button, i) => button.addEventListener('click', () => choose(i)));
    choose(first);
    window.autoPlay(root, () => choose((index + 1) % choices.length), {
      delay: () => Array.isArray(delay) ? delay[index] : delay,
      control: root.querySelector('.opening-player')
    });
  }

  function beak(root) {
    const picture = root.querySelector('.beak-portrait');
    gridImage(picture);
    const zoom = root.querySelector('.beak-zoom');
    // Two viewports into the same illustration.
    sequence(root, [...root.querySelectorAll('.switch button')], i => {
      zoom.classList.toggle('mismatch', i === 1);
      zoom.setAttribute('aria-label', i ? 'Illustration with the lower edge shifted to the right.'
        : 'Illustration with one continuous edge across the patches.');
    }, [1100, 1450]);
  }

  function growth(root) {
    const sizes = [512, 1024, 2048, 4096];
    const field = (cls, label, gain) => `
      <div class="growth-panel">
        <div class="growth-field" aria-hidden="true"><div class="${cls}"></div></div>
        <h3><span class="growth-values"></span> ${label}</h3>
        <span class="growth-gain">${gain}× per doubling</span>
      </div>`;
    root.innerHTML = `
      <div class="growth-grid">
        ${field('growth-image', 'tokens', 4)}
        ${field('growth-area', 'scores', 16)}
      </div>
      <div class="opening-toolbar">
        <div class="switch" role="group" aria-label="Square image resolution">
          ${sizes.map(side => '<button type="button">' + side + '²</button>').join('')}
        </div>
        <span class="opening-player"></span>
      </div>`;
    root.querySelector('.growth-image').append(macaw());
    const grid = root.querySelector('.growth-grid');
    const values = root.querySelectorAll('.growth-values');
    const compact = new Intl.NumberFormat('en-US', {notation: 'compact', maximumSignificantDigits: 3});
    sequence(root, [...root.querySelectorAll('.switch button')], i => {
      // One fixed scale throughout. Each matrix side is the token count.
      const fraction = sizes[i] / sizes.at(-1);
      const count = (sizes[i] / 16) ** 2;
      grid.style.setProperty('--image-width', 100 * fraction + '%');
      grid.style.setProperty('--matrix-width', 100 * fraction ** 2 + '%');
      values[0].textContent = number(count);
      values[1].textContent = compact.format(count ** 2);
      values[1].title = number(count ** 2);
    }, [1250, 1350, 1350, 1950]);
  }

  function neighbors(root) {
    root.innerHTML = `
      <div class="beak-pair">
        <div>
          <div class="beak-image" role="img"></div>
          <div class="beak-link"></div>
        </div>
        <div>
          <svg viewBox="0 0 320 320" class="beak-matrix" role="img"></svg>
          <div class="beak-count"></div>
        </div>
      </div>
      <div class="opening-toolbar">
        <div class="switch" role="group" aria-label="Attention grouping">
          <button type="button">Full</button>
          <button type="button">By row</button>
          <button type="button">2 × 2 tiles</button>
        </div>
        <span class="opening-player"></span>
      </div>`;
    const query = 3, key = 7; // Raster IDs 4 and 8, counting from one.
    const picture = root.querySelector('.beak-image');
    const patches = gridImage(picture);
    for (const i of [query, key]) {
      const marker = document.createElement('b');
      marker.textContent = i + 1;
      patches[i].append(marker);
    }
    const mask = root.querySelector('.beak-matrix');
    const x = i => i * 20 + 10;
    const entries = cells.map(q => cells.map(k => {
      const rect = svg('rect', {x: k * 20, y: q * 20, width: 20, height: 20});
      mask.append(rect);
      return rect;
    }));
    for (const [n, a, b] of [[query, -14, x(query)], [key, x(key), -14]]) {
      mask.append(svg('text', {x: a, y: b, 'text-anchor': 'middle', dy: '.35em'}, n + 1));
    }
    const focus = svg('g', {transform: 'translate(' + x(key) + ' ' + x(query) + ')'});
    focus.append(svg('path', {}));
    mask.append(focus);
    const link = svg('svg', {viewBox: '0 0 320 320', 'aria-hidden': 'true'});
    link.append(svg('path', {d: 'M280 40V120'}), svg('circle', {cx: 280, cy: 40, r: 4}),
      svg('circle', {cx: 280, cy: 120, r: 4}));
    picture.append(link);
    const groups = [() => 0, row, quadrant];
    sequence(root, [...root.querySelectorAll('.switch button')], i => {
      const group = groups[i];
      const sees = group(query) === group(key);
      root.classList.toggle('beak-cut', !sees);
      focus.firstChild.setAttribute('d', sees ? 'M-5 0l3.5 3.5 6.5-7' : 'M-4-4l8 8M-4 4l8-8');
      let scores = 0;
      for (const q of cells) {
        patches[q].classList.toggle('outside', group(q) !== group(query));
        for (const k of cells) {
          const allowed = group(q) === group(k);
          if (allowed) scores++;
          entries[q][k].setAttribute('fill',
            allowed ? q === query ? 'var(--blue)' : 'var(--key)' : 'var(--light)');
        }
      }
      const text = sees ? 'Patch 4 sees patch 8' : 'Patch 4 loses patch 8';
      picture.setAttribute('aria-label', 'Patches on a macaw’s beak. ' + text + '.');
      mask.setAttribute('aria-label', 'Raster attention mask. ' + text +
        '. Computing ' + scores + ' of 256 attention scores.');
      root.querySelector('.beak-link').textContent = text;
      root.querySelector('.beak-count').textContent = number(scores) + ' attention scores';
    }, [1500, 1850, 1850]);
  }

  function memory(root, centers) {
    root.innerHTML = `
      <div class="address-pair">
        <div class="address-image" role="group" aria-label="Select a 2 by 2 window"></div>
        <div class="address-strips"></div>
      </div>
      <div class="opening-toolbar"><span class="opening-player"></span></div>`;
    const image = root.querySelector('.address-image');
    const patches = gridImage(image);
    const addresses = root.querySelector('.address-strips');
    // Use exactly the same 4 × 4 macaw crop as the overview.
    addresses.style.setProperty('--address-image', 'url("' + image.firstChild.src + '")');
    const windows = ['Upper left', 'Upper right', 'Lower left', 'Lower right'].map((name, i) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.style.left = (i % 2) * 50 + '%';
      button.style.top = Math.floor(i / 2) * 50 + '%';
      button.setAttribute('aria-label', name + ' window');
      image.append(button);
      return button;
    });
    const hilbert = centers.filter((_, i) => i % 4 === 0)
      .map(([x, y]) => Math.floor(y / 16) * 4 + Math.floor(x / 16));
    function strip(name, order) {
      const line = document.createElement('div');
      line.innerHTML = '<div class="address-title"><strong>' + name +
        '</strong><span></span></div><div class="address-row"></div>';
      addresses.append(line);
      const labels = line.querySelector('.address-row');
      const pieces = order.map(id => {
        const piece = document.createElement('span');
        // In the opening illustration each patch shows 1/4 of an image
        // zoomed by 1.08 about (100%,40%).
        const x = (col(id) + .32) / 3.32;
        const y = (row(id) + .128) / 3.32;
        piece.style.backgroundPosition = (x * 100) + '% ' + (y * 100) + '%';
        piece.innerHTML = '<b>' + (id + 1) + '</b>';
        labels.append(piece);
        return piece;
      });
      return active => {
        const selected = order.map(id => quadrant(id) === active);
        let runs = 0;
        pieces.forEach((piece, i) => {
          const start = selected[i] && !selected[i - 1];
          if (start) runs++;
          piece.classList.toggle('address-selected', selected[i]);
          piece.classList.toggle('address-first', start);
          piece.classList.toggle('address-last', selected[i] && !selected[i + 1]);
        });
        line.querySelector('.address-title span').textContent = runs + (runs === 1 ? ' segment' : ' segments');
      };
    }
    const rasterStrip = strip('Row-major', cells);
    const curveStrip = strip('Hilbert', hilbert);
    const gpu = window.prepareGpu($('#gpu'), cells, hilbert);
    sequence(root, windows, i => {
      patches.forEach((patch, id) => {
        const selected = quadrant(id) === i;
        patch.classList.toggle('outside', !selected);
        patch.innerHTML = selected ? '<b>' + (id + 1) + '</b>' : '';
      });
      rasterStrip(i);
      curveStrip(i);
      gpu(cells.filter(id => quadrant(id) === i));
    }, 1900, 1);
  }

  function offsets(demo) {
    for (const [i, phase] of demo.phases.entries()) {
      // A quarter-tile shift advances four rows or four 8 × 8 blocks.
      const rowTile = svg('svg', {viewBox: '0 0 64 64', 'aria-hidden': true});
      rowTile.append(svg('rect', {x: 0, y: i * 4, width: 64, height: 16}));
      $('#row-phases').append(rowTile);
      const curveTile = svg('svg', {viewBox: '0 0 64 64', 'aria-hidden': true});
      demo.centers.forEach(([x, y], j) => {
        if (phase.labels[j] === 0) {
          curveTile.append(svg('rect', {x: x - 3.5, y: y - 3.5, width: 8, height: 8}));
        }
      });
      $('#curve-phases').append(curveTile);
    }
  }

  function sidePanels() {
    const links = [...document.querySelectorAll('.aside-link')];
    function sync() {
      for (const link of links) {
        const panel = document.getElementById(link.getAttribute('aria-controls'));
        if (panel.open && location.hash !== '#' + panel.id) panel.close();
      }
      const link = links.find(el => el.getAttribute('aria-controls') === location.hash.slice(1));
      if (link) {
        const panel = document.getElementById(link.getAttribute('aria-controls'));
        if (panel.open) return;
        if (!history.state?.fromArticle) link.scrollIntoView({block: 'center'});
        panel.showModal();
        panel.scrollTop = 0;
        panel.dispatchEvent(new Event('reveal'));
      }
      document.dispatchEvent(new Event('panelchange'));
    }
    for (const link of links) {
      const panel = document.getElementById(link.getAttribute('aria-controls'));
      link.addEventListener('click', () => {
        history.pushState({reading: 'story', fromArticle: true}, '', '#' + panel.id);
        sync();
      });
      const dismiss = () => {
        if (history.state?.fromArticle) {
          history.back();
        } else {
          history.replaceState({reading: 'story'}, '', '#' + link.id);
          sync();
        }
        link.focus({preventScroll: true});
      };
      panel.querySelector('.aside-head button').addEventListener('click', dismiss);
      panel.addEventListener('cancel', event => {
        event.preventDefault();
        dismiss();
      });
      panel.addEventListener('click', event => {
        if (event.target === panel && event.clientX < panel.getBoundingClientRect().left) dismiss();
      });
    }
    window.addEventListener('hashchange', sync);
    sync();
  }

  window.initOpening = demo => {
    beak($('#beak-demo'));
    growth($('#growth'));
    neighbors($('#neighbors'));
    memory($('#memory'), demo.centers);
    offsets(demo);
    sidePanels();
  };
})();
