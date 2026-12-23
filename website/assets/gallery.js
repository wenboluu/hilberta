'use strict';

(() => {
  const root = $('#gallery');
  const grid = $('#gallery .gallery-grid');
  const buttons = [...grid.querySelectorAll('.sample-zoom')];
  const zoom = $('#gallery .zoom-toggle');
  const status = $('#gallery [role=status]');
  let magnified, x = .5, y = .5;

  function magnify(active, u = .5, v = .5) {
    x = Math.max(0, Math.min(u, 1));
    y = Math.max(0, Math.min(v, 1));
    grid.style.setProperty('--focus', 100 * x + '% ' + 100 * y + '%');
    if (magnified === active) return;
    magnified = active;
    grid.classList.toggle('magnified', active);
    for (const button of [zoom, ...buttons]) button.setAttribute('aria-pressed', active);
    zoom.querySelector('span').textContent = active ? 'Reset zoom' : 'Zoom together';
  }
  zoom.addEventListener('click', () => magnify(!magnified));
  const info = root.querySelector('.sample-info');
  info.addEventListener('click', () => {
    const note = $('#sample-selection');
    note.hidden = !note.hidden;
    info.setAttribute('aria-expanded', !note.hidden);
  });
  root.addEventListener('keydown', e => {
    if (e.key === 'Escape') magnify(false);
    if (!magnified || !e.target.matches('.sample-zoom, .zoom-toggle')) return;
    const step = {ArrowLeft: [-.08, 0], ArrowRight: [.08, 0], ArrowUp: [0, -.08], ArrowDown: [0, .08]}[e.key];
    if (step) {
      e.preventDefault();
      magnify(true, x + step[0], y + step[1]);
    }
  });
  for (const button of buttons) {
    const frame = button.querySelector('.sample-frame');
    button.setAttribute('aria-describedby', 'gallery-caption zoom-help');
    let origin, dragged = false;
    function point(event) {
      const bounds = frame.getBoundingClientRect();
      magnify(true, (event.clientX - bounds.left) / bounds.width, (event.clientY - bounds.top) / bounds.height);
    }
    button.addEventListener('click', e => {
      if (dragged && e.detail) return;
      if (magnified || !e.detail || e.target !== frame) magnify(!magnified);
      else point(e);
    });
    button.addEventListener('pointerdown', e => {
      dragged = false;
      if (e.target === frame && magnified && e.pointerType !== 'mouse') {
        origin = [e.clientX, e.clientY];
        frame.setPointerCapture(e.pointerId);
      }
    });
    frame.addEventListener('lostpointercapture', () => { origin = null; });
    frame.addEventListener('pointermove', e => {
      if (!magnified) return;
      if (origin && Math.hypot(e.clientX - origin[0], e.clientY - origin[1]) > 5) dragged = true;
      if (e.pointerType === 'mouse' || (origin && dragged)) point(e);
    });
  }

  function gallery({items, openingId}) {
    const params = new URLSearchParams(location.search);
    const sizes = [...root.querySelectorAll('[data-gallery-size]')];
    const start = Number(params.get('sample')) - 1;
    let current = items[start] ? start : Math.max(0, items.findIndex(item => item.id === openingId));
    let size = (sizes.find(b => b.dataset.gallerySize === params.get('size')) ||
      sizes.find(b => b.getAttribute('aria-pressed') === 'true')).dataset.gallerySize;
    let revision = 0;
    const methods = ['full', 'rec1', 'rec3', 'clear', 'sparge'];
    for (const button of buttons) {
      const label = button.lastElementChild;
      const method = methods.indexOf(button.dataset.sample);
      label.className = 'sample-label';
      if (method !== -1) {
        button.dataset.method = method;
        label.prepend(methodIcon(method));
      }
      const score = document.createElement('span');
      score.className = 'sample-score';
      button.append(score);
    }
    const strips = [...root.querySelectorAll('.prompt-strip')];
    const studies = root.querySelector('.study-links');
    const jumps = [...studies.querySelectorAll('a')];
    const thumbnails = items.map((sample, i) => {
      const strip = strips.find(el => el.dataset.set === (sample.selection || 'original'));
      const button = document.createElement('button');
      button.type = 'button';
      button.title = sample.prompt.trim();
      button.setAttribute('aria-label', button.title);
      const img = new Image();
      img.alt = '';
      img.fetchPriority = 'low';
      img.decoding = 'async';
      button.append(img);
      button.addEventListener('click', () => select(i));
      strip.append(button);
      return button;
    });
    // Keep existing sample links stable even when the highlights appear first.
    const order = strips.flatMap(strip => [...strip.children].map(button => thumbnails.indexOf(button)));
    function select(index) {
      if (current === index) return;
      current = index;
      magnify(false);
      render();
    }
    async function render() {
      const request = ++revision;
      const sample = items[current];
      const files = sample.files[size];
      sizes.forEach(b => b.setAttribute('aria-pressed', b.dataset.gallerySize === size));
      const hasControls = !!(files.base || files.transfer4);
      studies.hidden = hasControls;
      grid.querySelectorAll('[data-at]').forEach(group => {
        group.hidden = !hasControls || group.dataset.at !== size;
      });
      $('#gallery .gallery-nav p').textContent = '“' + sample.prompt.trim() + '”';
      const link = $('#gallery .sample-index');
      link.textContent = (order.indexOf(current) + 1) + ' / ' + items.length + ' · Seed ' + sample.seed;
      link.href = '?sample=' + (current + 1) + '&size=' + size + '#gallery';
      status.hidden = true;
      grid.setAttribute('aria-busy', 'true');
      // Clear the previous prompt before loading. A late response must never
      // mix images from two prompts or two resolutions.
      const jobs = buttons.map(async button => {
        const frame = button.querySelector('.sample-frame');
        frame.replaceChildren();
        const key = button.dataset.sample;
        const src = files[key];
        const score = button.querySelector('.sample-score');
        const distance = sample.lpips?.[size]?.[key];
        score.hidden = key !== 'full' && distance == null;
        if (!score.hidden) score.textContent = key === 'full' ? 'Reference' : 'LPIPS ↓ ' + distance.toFixed(3);
        if (!src) return;
        const img = new Image();
        img.alt = '';
        img.src = src;
        await img.decode();
        if (request === revision) frame.append(img);
      });
      thumbnails.forEach((button, i) => {
        button.setAttribute('aria-pressed', i === current);
        const img = button.firstElementChild;
        const src = items[i].thumbs[size];
        if (img.getAttribute('src') !== src) img.src = src;
      });
      const loaded = await Promise.allSettled(jobs);
      if (request !== revision) return;
      if (loaded.some(r => r.status === 'rejected')) {
        status.textContent = 'Some images could not load. Try another prompt or resolution.';
        status.hidden = false;
      }
      grid.setAttribute('aria-busy', 'false');
    }

    root.querySelectorAll('.gallery-nav button').forEach((button, i) => button.addEventListener('click', () => {
      select(order[(order.indexOf(current) + (i ? 1 : -1) + order.length) % order.length]);
    }));
    jumps.forEach(link => link.addEventListener('click', event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      const target = new URL(link.href).searchParams;
      size = target.get('size');
      select(Number(target.get('sample')) - 1);
      thumbnails[current].focus({preventScroll: true});
      root.scrollIntoView({block: 'start'});
    }));
    function changeSize(button) {
      if (size === button.dataset.gallerySize) return;
      size = button.dataset.gallerySize;
      render();
    }
    sizes.forEach(button => button.addEventListener('click', () => changeSize(button)));
    root.querySelector('.compare-bridges').addEventListener('click', () => {
      const button = sizes.find(b => b.dataset.gallerySize === '1024');
      changeSize(button);
      grid.querySelector('[data-sample="base"]').focus({preventScroll: true});
      grid.scrollIntoView({block: 'nearest'});
    });
    magnify(false);
    render();
  }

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
