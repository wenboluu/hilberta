'use strict';

// Timers only run while the figure is on screen. Each figure owns its play
// state, so exploring one diagram never stalls the next one in the article.
(() => {
  const reduce = matchMedia('(prefers-reduced-motion: reduce)');
  const players = new Map();
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      const player = players.get(entry.target);
      const before = player.visible;
      player.visible = entry.isIntersecting && entry.intersectionRatio >= .3;
      if (player.visible && !before && !document.hidden) player.enter();
      player.schedule();
    }
  }, {threshold: [0, .3]});

  function reschedule() {
    for (const player of players.values()) player.schedule();
  }
  document.addEventListener('visibilitychange', reschedule);
  document.addEventListener('panelchange', reschedule);
  window.addEventListener('pageshow', reschedule);
  reduce.addEventListener('change', () => {
    if (reduce.matches) players.forEach(player => player.pause());
  });

  // Figures with a before/after comparison can hold the result a little longer.
  window.autoPlay = (root, next, {control, delay = 1800, onPlay, onEnter}) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'playback';
    control.append(button);
    let playing = !reduce.matches;
    let timer;
    const player = {
      visible: false,
      enter() {
        if (playing && onEnter) onEnter();
      },
      pause() {
        if (playing) setPlaying(false);
      },
      schedule() {
        clearTimeout(timer);
        const panel = document.querySelector('dialog[open]');
        if (panel && !panel.contains(root)) return;
        if (playing && !document.hidden && player.visible) {
          timer = setTimeout(() => {
            if (document.hidden || !playing || !player.visible) return;
            next();
            player.schedule();
          }, typeof delay === 'function' ? delay() : delay);
        }
      }
    };
    function setPlaying(value) {
      playing = value;
      const name = root.getAttribute('aria-label') || 'diagram';
      button.title = (playing ? 'Pause ' : 'Play ') + name;
      button.setAttribute('aria-label', button.title);
      root.dataset.playing = String(playing);
      player.schedule();
    }
    function takeControl(event) {
      if (button.contains(event.target)) return;
      // A swipe over a grid should scroll the article without pausing it.
      if (event.type === 'pointerdown' && !event.target.matches('input')) return;
      if (event.type === 'keydown' && event.key === 'Tab') return;
      if (event.type === 'focusin' && !event.target.matches(':focus-visible')) return;
      if (event.target.closest('button, input, .region, #tile-mask rect')) player.pause();
    }
    for (const event of ['pointerdown', 'click', 'input', 'keydown', 'focusin']) {
      root.addEventListener(event, takeControl, true);
    }
    button.addEventListener('click', () => {
      if (!playing && onPlay) onPlay();
      setPlaying(!playing);
    });
    setPlaying(playing);
    players.set(root, player);
    observer.observe(root);
    return player;
  };
})();
