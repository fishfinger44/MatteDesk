// MatteDesk – Copyright (C) 2026 Lech Gruszewski
// SPDX-License-Identifier: GPL-3.0-or-later
// static/icon_hint.js – ONE hover tip for the whole program (user decisions 2026-12-05): every title="…" shows in the
// same dark tip instead of the browser's own framed tooltip, above every palette. The icon-only left tool bar shows the
// short name ("Correction − L") at once, to the right of the button; everything else shows its title after a short
// delay, under the element (above when there is no room). The element keeps its title (i18n, tests): it is parked in
// data-md-title while the pointer is over it; a title the code sets meanwhile wins.
(() => {
  const BAR = '#toolsSidebar .tool-btn';
  const DELAY = 350;
  let tip = null;
  let cur = null;
  let timer = 0;
  // a title set while the pointer is over the element (static/tips.js re-applies its tips on every panel change, state
  // texts like "Trwa: …") would bring the browser's own tooltip back next to ours: park it and show it in the tip
  let lastText = '';
  // with the element's own title gone the browser would show the nearest ANCESTOR's title instead – park those too
  let parked = [];
  const watch = new MutationObserver(() => {
    if (!cur || !cur.hasAttribute('title')) return;
    const v = cur.getAttribute('title'); cur.dataset.mdTitle = v; cur.removeAttribute('title');
    if (!cur.matches(BAR) && v && v !== lastText && tip && tip.style.display === 'block') { lastText = v; tip.textContent = v; place(cur, false); }
  });
  function el() {
    if (!tip) { tip = document.createElement('div'); tip.className = 'md-tip'; tip.setAttribute('role', 'tooltip'); document.body.appendChild(tip); }
    return tip;
  }
  function hide() {
    clearTimeout(timer);
    watch.disconnect();
    if (tip) tip.style.display = 'none';
    if (cur && cur.dataset.mdTitle !== undefined) {
      if (!cur.hasAttribute('title')) cur.setAttribute('title', cur.dataset.mdTitle);
      delete cur.dataset.mdTitle;
    }
    parked.forEach(([n, v]) => { if (!n.hasAttribute('title')) n.setAttribute('title', v); });
    parked = [];
    cur = null;
  }
  function place(target, bar) {
    const t = el(); const r = target.getBoundingClientRect();
    const W = window.innerWidth; const H = window.innerHeight;
    let x; let y;
    if (bar) { x = r.right + 10; y = r.top + r.height / 2 - t.offsetHeight / 2; }
    else {
      x = r.left; y = r.bottom + 6;
      if (y + t.offsetHeight > H - 6) y = r.top - t.offsetHeight - 6;
    }
    x = Math.max(6, Math.min(x, W - t.offsetWidth - 6));
    y = Math.max(6, Math.min(y, H - t.offsetHeight - 6));
    t.style.left = `${x}px`; t.style.top = `${y}px`;
  }
  function show(target) {
    const bar = target.matches(BAR);
    const lab = bar && target.querySelector('.tool-label');
    const text = ((lab && lab.textContent) || target.getAttribute('title') || '').trim().replace(/[ \t]+/g, ' ');
    if (!text) return;
    cur = target;
    target.dataset.mdTitle = target.getAttribute('title') || '';
    target.removeAttribute('title');
    lastText = text;
    for (let a = target.parentElement; a; a = a.parentElement) {
      if (a.hasAttribute('title')) { parked.push([a, a.getAttribute('title')]); a.removeAttribute('title'); }
    }
    watch.observe(target, { attributes: true, attributeFilter: ['title'] });
    const go = () => {
      if (cur !== target) return;
      const t = el();
      t.classList.toggle('md-tip-short', !!bar);
      t.textContent = text;
      t.style.display = 'block';
      place(target, bar);
    };
    if (bar) go(); else timer = setTimeout(go, DELAY);
  }
  function hostOf(node) {
    const t = node && node.closest && node.closest(`${BAR}, [title]`);
    if (!t || t.tagName === 'OPTION' || t.tagName === 'SELECT' || t.closest('svg')) return null;
    return t;
  }
  document.addEventListener('mouseover', (e) => {
    const t = hostOf(e.target);
    if (t === cur) return;
    hide();
    if (t) show(t);
  });
  document.addEventListener('mouseout', (e) => { if (cur && !cur.contains(e.relatedTarget)) hide(); });
  document.addEventListener('mousedown', hide, true);
  document.addEventListener('keydown', hide, true);
  window.addEventListener('blur', hide);
  window.addEventListener('scroll', hide, true);
})();
