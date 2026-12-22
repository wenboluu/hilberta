'use strict';

(() => {
  const root = $('#gallery');
  const grid = $('#gallery .gallery-grid');
  const frames = [...grid.querySelectorAll('.sample-zoom')];
  const pickers = [...grid.querySelectorAll('select')];
  const zoom = $('#gallery .zoom-toggle');
  const status = $('#gallery [role=status]');
  const labels = {
    full: ['Full FLUX', 'Full FLUX'],
    rec1: ['4 tiles · Reciprocal K1', '4T / K1'],
    rec3: ['16 tiles · Reciprocal K3', '16T / K3'],
    clear: ['CLEAR', 'CLEAR'],
    sparge: ['SpargeAttn', 'Sparge'],
    base: ['4 tiles · No bridge', '4T / None'],
    dir1: ['4 tiles · Directed K1', '4T / Dir.'],
    rewire: ['4 tiles · Rewired', '4T / Rewire'],
    transfer4: ['4 tiles · 1K adapter', '4T / 1K'],
    transfer16: ['16 tiles · 1K adapter', '16T / 1K']
  };

  // Use one zoom origin for all images. Retain it across method switches
  // so a detail in the new image stays under the same point.
  let magnified = false, x = .5, y = .5;
  function magnify(active, u = .5, v = .5) {
    magnified = active;
    x = Math.max(0, Math.min(u, 1));
    y = Math.max(0, Math.min(v, 1));
    grid.style.setProperty('--focus', 100 * x + '% ' + 100 * y + '%');
    grid.classList.toggle('magnified', active);
    for (const button of [zoom, ...frames]) button.setAttribute('aria-pressed', active);
    zoom.querySelector('span').textContent = active ? 'Reset zoom' : 'Zoom together';
  }
  zoom.addEventListener('click', () => magnify(!magnified));
  root.addEventListener('keydown', e => {
    if (e.key === 'Escape') magnify(false);
    if (!magnified || !e.target.matches('.sample-zoom, .zoom-toggle')) return;
    const step = {ArrowLeft: [-.08, 0], ArrowRight: [.08, 0], ArrowUp: [0, -.08], ArrowDown: [0, .08]}[e.key];
    if (step) {
      e.preventDefault();
      magnify(true, x + step[0], y + step[1]);
    }
  });
  for (const frame of frames) {
    frame.setAttribute('aria-describedby', 'zoom-help');
    function point(event) {
      const bounds = frame.getBoundingClientRect();
      magnify(true, (event.clientX - bounds.left) / bounds.width, (event.clientY - bounds.top) / bounds.height);
    }
    frame.addEventListener('click', e => {
      if (magnified || !e.detail) magnify(!magnified);
      else point(e);
    });
    frame.addEventListener('pointermove', e => {
      if (magnified && e.pointerType === 'mouse') point(e);
    });
  }

  async function gallery({items}) {
    // Lead with the bridge over water, preserving the ten original prompts.
    let current = Math.min(4, items.length - 1), size = '1024', revision = 0;
    const selected = {'1024': ['rewire', 'rec1'], '2048': ['rec1', 'rec3']};
    const small = matchMedia('(max-width: 650px)');
    function menu() {
      const options = Object.keys(items[current].files[size]).filter(name => name !== 'full');
      pickers.forEach((picker, i) => {
        picker.replaceChildren();
        for (const name of options) {
          const [label, short] = labels[name];
          const item = new Option(small.matches ? short : label, name);
          item.setAttribute('aria-label', label);
          picker.append(item);
        }
        picker.value = selected[size][i];
        picker.title = labels[picker.value][0];
      });
    }
    small.addEventListener('change', menu);

    async function render() {
      const request = ++revision;
      const sample = items[current];
      const methods = ['full', ...selected[size]];
      const files = sample.files[size];
      $('#gallery .transfer-info').hidden = !methods.some(name => name.startsWith('transfer'));
      $('#gallery .gallery-nav p').textContent = '“' + sample.prompt.trim() + '”';
      $('#gallery .sample-index').textContent = (current + 1) + ' / ' + items.length + ' · Seed ' + sample.seed;
      status.hidden = true;
      grid.setAttribute('aria-busy', 'true');
      // Retain unchanged panels. Never pair a newly selected label with an
      // old image, including when rapid navigation finishes out of order.
      const images = methods.map((name, i) => {
        const old = frames[i].firstElementChild;
        if (old && old.getAttribute('src') === files[name]) return old;
        frames[i].replaceChildren();
        const image = new Image();
        image.alt = labels[name][0] + ' at ' + size + '². ' + sample.prompt.trim();
        image.src = files[name];
        return image;
      });
      try {
        await Promise.all(images.map(img => img.decode()));
        if (request !== revision) return;
        images.forEach((img, i) => {
          if (!img.parentNode) frames[i].append(img);
          frames[i].setAttribute('aria-label', 'Zoom ' + img.alt);
        });
      } catch (err) {
        if (request !== revision) return;
        status.textContent = 'This comparison could not load. Select another prompt or method.';
        status.hidden = false;
        console.error(err);
      } finally {
        if (request === revision) grid.setAttribute('aria-busy', 'false');
      }
    }

    pickers.forEach((picker, i) => picker.addEventListener('change', () => {
      const choices = selected[size];
      if (picker.value === choices[1 - i]) choices[1 - i] = choices[i];
      choices[i] = picker.value;
      menu();
      render();
    }));
    root.querySelectorAll('.gallery-nav button').forEach((button, i) => button.addEventListener('click', () => {
      current = (current + (i ? 1 : -1) + items.length) % items.length;
      magnify(false);
      render();
    }));
    root.querySelectorAll('[data-gallery-size]').forEach(button => button.addEventListener('click', () => {
      size = button.dataset.gallerySize;
      root.querySelectorAll('[data-gallery-size]').forEach(b => b.setAttribute('aria-pressed', b === button));
      menu();
      render();
    }));
    menu();
    magnify(false);
    await render();
  }

  // Fetch only the visible comparison, even on the short reading path.
  const lazy = new IntersectionObserver(entries => {
    if (entries.some(entry => entry.isIntersecting)) {
      lazy.disconnect();
      loadData('gallery').then(gallery).catch(err => {
        root.hidden = true;
        $('nav a[href="#gallery"]').hidden = true;
        console.error(err);
      });
    }
  }, {rootMargin: '350px'});
  lazy.observe(root);
})();
