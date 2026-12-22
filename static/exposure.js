// MatteDesk – Copyright (C) 2026 Lech Gruszewski
// SPDX-License-Identifier: GPL-3.0-or-later
// EV + gamma next to the plate pair (user decision 2026-12-21, engine/exposure.py): as the Nuke viewer, but „Zastosuj”
// makes it the picture SAM 3.1 and the edge engines get. Moving a slider only changes the view: the shown frame comes
// straight from the EXR (GET /api/frame/{f}?ev=&gamma=), nothing is stored and no result goes stale. „Zastosuj” saves
// it in the project, marks the masks ↻ and renders the proxies again in the background, from the current frame on.
(function () {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const V = () => window.viewer;
  const groupOf = (p) => (/^(bg|depth)/.test(p || '') ? null : /^backlit/.test(p || '') ? 'backlit' : 'beauty');
  const same = (a, b) => !!a && !!b && a.ev === b.ev && a.gamma === b.gamma;
  const NEUTRAL = { ev: 0, gamma: 1 };
  let saved = null;                 // GET /api/project/exposure; null = no project
  let group = 'beauty';
  let want = null, busy = false;    // the slider value waiting for its picture (one request at a time, the newest wins)

  const cur = () => (saved && saved[group]) || NEUTRAL;
  const read = () => ({ ev: parseFloat($('expEv').value) || 0, gamma: parseFloat($('expGamma').value) || 1 });

  window.UI.infoText('exposure', { title: 'Ekspozycja: EV i gamma', html: `Rozjaśnia albo ściemnia obraz jak podgląd w Nuke'u.
    <b>EV</b> działa przed obcięciem bieli: na minusie wracają szczegóły ze świateł. <b>Gamma</b> podnosi albo obniża cienie.<br><br>
    Ruszanie suwakiem zmienia tylko podgląd. <b>„Zastosuj”</b> daje ten sam obraz modelom SAM 3.1 i silnikom krawędzi; maski
    policzone wcześniej dostają ↻, a stare wyniki zostają.<br><br>
    Jedno ustawienie mają beauty i clear plate, osobne ma backlit (działa na obiekty z wyborem Backlit). Eksport się nie zmienia.` });

  const api = (m, u, b) => window.MD.api(m, u, b);

  // ------------------------------------------------------------------ the picture of a slider step
  function show(v) {
    want = v;
    if (!busy) step();
  }
  function step() {
    const viewer = V(), v = want;
    if (!viewer || !v) return;
    want = null;
    const plate = viewer.activePlate || 'beauty', f = viewer.currentFrame, gen = viewer.projectGen || 0;
    if (same(v, cur())) { clearLive(); return; }
    busy = true;
    const im = new Image();
    im.crossOrigin = 'anonymous';
    const done = () => { busy = false; if (want) step(); };
    im.onerror = done;
    im.onload = () => {
      const now = read();
      if (gen === (viewer.projectGen || 0) && plate === (viewer.activePlate || 'beauty') && !same(now, cur())) {
        const old = viewer.liveExposure && viewer.frameKey(plate, f);
        viewer.liveExposure = { ...v, group };
        if (old) viewer.frameCache.delete(old);          // a drag must not push the real proxies out of the cache
        viewer.frameCache.set(viewer.frameKey(plate, f), im);
        if (f === viewer.currentFrame) {
          if (viewer.compare.mode !== 'none') viewer.loadCompareRef(f);
          viewer.render();
        }
      }
      done();
    };
    im.src = `/api/frame/${f}?plate=${encodeURIComponent(plate)}&ev=${v.ev}&gamma=${v.gamma}`;
  }
  function clearLive() {
    const viewer = V();
    if (!viewer || !viewer.liveExposure) return;
    viewer.liveExposure = null;
    viewer.goToFrame(viewer.currentFrame);
  }

  // ------------------------------------------------------------------ the row
  function render() {
    const box = $('exposureCtl');
    if (!box) return;
    const viewer = V();
    group = groupOf(viewer && viewer.activePlate);
    const on = !!(saved && saved.available && group);
    box.hidden = !on;
    if (!on) { group = 'beauty'; return; }
    const v = read(), pending = !same(v, cur());
    const prof = !!(viewer && viewer.profileView);
    for (const id of ['expEv', 'expGamma']) $(id).disabled = prof;
    box.classList.toggle('exp-set', !same(cur(), NEUTRAL));
    box.classList.toggle('exp-pending', pending);
    $('expApply').disabled = !pending;
    $('expApply').classList.toggle('md-next', pending);
    $('expReset').disabled = same(v, NEUTRAL);
    $('expMenu').textContent = `EV ${v.ev.toFixed(1)} · γ ${v.gamma.toFixed(2)}`;
    box.title = prof ? 'Wyłącz podgląd przez profil koloru, żeby zmieniać EV i gammę' : '';
  }
  function set(id, x) { $(id).value = x; }   // slider_num.js / range_fill.js follow the value by themselves
  function toSaved() { set('expEv', cur().ev); set('expGamma', cur().gamma); want = null; clearLive(); render(); }

  async function load() {
    try { saved = await api('GET', '/api/project/exposure'); } catch (e) { saved = null; }
    const viewer = V();
    if (viewer) viewer.liveExposure = null;
    group = groupOf(viewer && viewer.activePlate) || 'beauty';
    want = null;
    if ($('expEv')) { set('expEv', cur().ev); set('expGamma', cur().gamma); }
    render(); fit();
  }

  async function apply(refresh = true) {
    const viewer = V(), v = read(), g = group;
    $('expApply').disabled = true;
    try {
      const r = await api('PUT', '/api/project/exposure', { plate: g, ev: v.ev, gamma: v.gamma });
      saved = r;
      viewer.liveExposure = null;
      const names = [...(viewer.plateSelect ? viewer.plateSelect.options : [])].map((o) => o.value);
      for (const p of names.length ? names : ['beauty']) viewer.bumpPlate(p);
      viewer.goToFrame(viewer.currentFrame);
      const plate = groupOf(viewer.activePlate) === g ? viewer.activePlate || 'beauty' : g;
      api('POST', `/api/project/proxy_background?plate=${encodeURIComponent(plate)}&frame=${viewer.currentFrame}`).catch(() => {});
      const stale = r.stale_objects || [];
      window.UI.toast(stale.length ? `Ekspozycja dla modeli zapisana – do przeliczenia: ${stale.join(', ')}` : 'Ekspozycja dla modeli zapisana', 6000);
      if (window.MD.loadStages) window.MD.loadStages().catch(() => {});
      if (refresh && window.MD.refreshList) Promise.resolve(window.MD.refreshList()).catch(() => {});
    } catch (e) { render(); if (!refresh) throw e; window.UI.toast(`Ekspozycja: ${e.message}`, 6000); return; }
    render();
  }

  // ------------------------------------------------------------------ sliders moved, not applied, and a model is started
  // (user decision 2026-12-21): the models would get the saved picture, not the one on the view. Asked in ONE place –
  // UI.api, before the request – for every call below, whatever stage or button it comes from.
  const MODEL_CALL = new RegExp('^/api/(queue/run|object/[^/]+/(points/\\d+|correct/\\d+|compute_all|run|detect|core_fix|finalize|ltx'
    + '|videomama|experiment|stage_preview/\\d+|band/propose|zones/propose|zones/[^/]+/(apply|preview/\\d+)))(\\?|$)');
  const pending = () => !!(saved && $('exposureCtl') && !$('exposureCtl').hidden && !same(read(), cur()));
  const text = (v) => `EV ${v.ev.toFixed(1)} · γ ${v.gamma.toFixed(2)}`;
  let asking = null;
  async function beforeModels(url) {
    if (!MODEL_CALL.test(url) || !pending()) return;
    if (!asking) asking = ask().finally(() => { asking = null; });      // two calls at once = one question
    await asking;
  }
  async function ask() {
    const now = text(read()), old = text(cur());
    const r = await window.UI.dialog({ title: 'Suwaki EV / γ nie są zastosowane', tone: 'warn',
      html: `<p>Obraz na podglądzie jest inny niż ten, który dostaną modele (${group === 'backlit' ? 'Backlit' : 'Beauty'}).</p>
        <p>Suwaki: <b>${now}</b><br>Zapisane: <b>${old}</b></p>`,
      ok: 'Zastosuj suwaki i policz', okTitle: 'Jak „Zastosuj”: maski policzone wcześniej na innym obrazie dostają ↻ (Enter)',
      alt: 'Policz na zapisanych', altTitle: 'Suwaki wracają do zapisanych wartości', cancel: 'Anuluj' });
    if (r === true) await apply(false);        // the running click reloads the object itself when it is done
    else if (r === 'alt') toSaved();
    else { const e = new Error('nic nie policzono – suwaki EV / γ czekają na „Zastosuj”'); e.cancelled = true; throw e; }
  }

  // a narrow window: the sliders move under one button instead of pushing the comparison out of the row
  let fitting = false;
  function fit() {
    const box = $('exposureCtl'), bar = $('compareBar'), inner = $('compareInner'), right = $('compareRight');
    if (!box || !bar || !inner || box.hidden || fitting) return;
    fitting = true;
    box.classList.remove('exp-compact');
    const pill = $('shotInfoPill');
    const need = inner.offsetWidth + (right ? right.offsetWidth : 0) + (pill ? pill.offsetWidth : 0) + 60;
    const compact = need > bar.clientWidth;
    box.classList.toggle('exp-compact', compact);
    if (!compact) box.classList.remove('open');
    if (V() && V().alignCompareBar) V().alignCompareBar();
    fitting = false;
  }
  function placeMenu() {
    const r = $('expMenu').getBoundingClientRect(), b = $('expBody');
    b.style.left = `${Math.max(8, Math.min(r.left, window.innerWidth - 380))}px`;
    b.style.top = `${r.bottom + 4}px`;
  }

  window.addEventListener('DOMContentLoaded', () => {
    if (!$('exposureCtl')) return;
    $('expInfo').innerHTML = window.UI.infoBtn('exposure', 'Co robią EV i gamma');
    for (const id of ['expEv', 'expGamma']) {
      $(id).addEventListener('input', () => { render(); show(read()); });
      $(id).addEventListener('dblclick', () => { $(id).value = id === 'expEv' ? 0 : 1; $(id).dispatchEvent(new Event('input', { bubbles: true })); $(id).dispatchEvent(new Event('change', { bubbles: true })); });
    }
    $('expReset').addEventListener('click', () => { set('expEv', 0); set('expGamma', 1); render(); show(read()); });
    $('expApply').addEventListener('click', () => apply());
    $('expMenu').addEventListener('click', () => { $('exposureCtl').classList.toggle('open'); placeMenu(); });
    document.addEventListener('mousedown', (e) => { if (!e.target.closest('#exposureCtl, .md-info-pop')) $('exposureCtl').classList.remove('open'); });
    window.addEventListener('md-project', load);
    window.addEventListener('md-plate', () => {
      const g = groupOf(V() && V().activePlate);
      if (g && g !== group) { group = g; toSaved(); } else render();
    });
    window.addEventListener('md-profile-view', () => { if (V().profileView) toSaved(); else render(); });
    window.addEventListener('resize', fit);
    if (V() && V().projectLoaded) load();
  });

  window.MD_EXPOSURE = { load, pending, beforeModels };
})();
