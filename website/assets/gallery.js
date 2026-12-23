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

  function gallery({items}) {
    // Open on the bridge over water, keeping the ten original captions in order.
    let current = Math.min(4, items.length - 1), size = '1024', revision = 0;
    async function render() {
      const request = ++revision;
      const sample = items[current];
      const files = sample.files[size];
      grid.querySelectorAll('[data-at]').forEach(group => { group.hidden = group.dataset.at !== size; });
      $('#gallery .gallery-nav p').textContent = '“' + sample.prompt.trim() + '”';
      $('#gallery .sample-index').textContent = (current + 1) + ' / ' + items.length + ' · Seed ' + sample.seed;
      status.hidden = true;
      grid.setAttribute('aria-busy', 'true');
      // Clear the previous prompt before loading. A late response must never
      // mix images from two prompts or two resolutions.
      const jobs = buttons.map(async button => {
        const frame = button.querySelector('.sample-frame');
        frame.replaceChildren();
        const src = files[button.dataset.sample];
        if (!src) return;
        const img = new Image();
        img.alt = '';
        img.src = src;
        await img.decode();
        if (request === revision) frame.append(img);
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
      current = (current + (i ? 1 : -1) + items.length) % items.length;
      magnify(false);
      render();
    }));
    const sizes = root.querySelectorAll('[data-gallery-size]');
    sizes.forEach(button => button.addEventListener('click', () => {
      if (size === button.dataset.gallerySize) return;
      size = button.dataset.gallerySize;
      sizes.forEach(b => b.setAttribute('aria-pressed', b === button));
      render();
    }));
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
