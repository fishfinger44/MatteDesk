// MatteDesk – Copyright (C) 2026 Lech Gruszewski
// SPDX-License-Identifier: GPL-3.0-or-later
// „Rdzeń z” / „Krawędź z” next to the object (user decision 2026-12-21, engine/picture.py): the plate its models look
// at, the beauty or the backlit, one choice for the core (SAM 3.1) and one for the edge (MatAnyone2, VideoMaMa,
// ViTMatte). One switch: it shows the choice of the phase you are in, and the view follows it, so you see what the model
// gets. Only when the shot has a usable backlit. The object tools work on that plate as they do on the beauty
// (objects.js setAuxMode asks isPicture()); any other plate still only shows itself.
(function () {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const V = () => window.viewer;
  const LABEL = { beauty: 'Beauty', backlit: 'Backlit' };
  const FIELD = { core: 'core_from', edge: 'edge_from' };
  let info = null, infoFor = '';     // GET /api/object/{o}/picture of the object shown
  let shown = null;                  // the backlit plate this module put on the view (null = the view is the user's)
  let last = '';                     // object + phase + plate the view was last set for
  let queued = false, busy = false;

  window.UI.infoText('picture', { title: 'Z czego liczyć: Beauty czy Backlit', html: `Z którego plate'u modele wycinają <b>ten obiekt</b>.
    Są dwa osobne wybory: <b>Rdzeń z</b> (faza Zaznacz, SAM 3.1) i <b>Krawędź z</b> (faza Krawędź: MatAnyone2, VideoMaMa, ViTMatte).<br><br>
    <b>Backlit</b> pomaga, gdy obiekt stoi na tle jasnej ściany i w beauty jego brzeg jest przepalony. <b>Beauty</b> jest lepsze tam, gdzie
    za obiektem jest inny obiekt, a na backlicie ich sylwetki się zlewają.<br><br>
    Podgląd przełącza się razem z wyborem, z własnym EV i gammą. Zmiana niczego nie kasuje: wyniki z drugiego plate'u dostają ↻.
    CoTracker3, LTX-2.5 i eksport zawsze używają beauty.` });

  const S = () => window.MD.S;
  const objNow = () => (S().objects || []).find((o) => o.name === S().obj) || null;
  /** "core" | "edge" of the stage, null = it always reads the beauty (LTX-2.5, Final Touch, export). */
  function phaseOf(n) {
    const { ST, STAGES } = window.MD, st = STAGES[n];
    if (!st) return null;
    if (st.phase === 'select') return 'core';
    return [ST.MATANYONE, ST.VIDEOMAMA, ST.VITMATTE].includes(st.n) ? 'edge' : null;
  }
  const phase = () => (document.body.classList.contains('mode-clean') ? null : phaseOf(S().stage));
  const inPlates = () => S().stage === window.MD.ST.PLATES || document.body.classList.contains('mode-clean');
  const source = (o, ph) => (o && ph && o[FIELD[ph]] === 'backlit' ? 'backlit' : 'beauty');
  /** The plate key the models of the shown object and phase get. */
  function plateNow() {
    const ph = phase();
    return source(objNow(), ph) === 'backlit' && info && infoFor === S().obj && info.plate ? info.plate : 'beauty';
  }
  const isPicture = (plate) => plate === 'beauty' || (!inPlates() && !!S().obj && plate === plateNow());

  async function loadInfo() {
    const n = S().obj;
    if (!n || busy) return;
    busy = true;
    try { const d = await window.MD.api('GET', `/api/object/${n}/picture`); info = d; infoFor = n; }
    catch (e) { info = null; infoFor = n; }
    busy = false;
    render(); follow();
    if (S().obj !== n) loadInfo();
  }

  function render() {
    const box = $('picSrc');
    if (!box) return;
    const o = objNow(), ph = phase();
    const src = source(o, ph);
    const on = !!(o && ph && !(ph === 'core' && o.kind === 'group') && infoFor === o.name && info && (info.available || src === 'backlit'));
    box.hidden = !on;
    if (!on) return;
    $('picSrcLab').textContent = ph === 'core' ? 'Rdzeń z:' : 'Krawędź z:';
    box.classList.toggle('pic-backlit', src === 'backlit');
    box.querySelectorAll('button[data-src]').forEach((b) => {
      b.classList.toggle('active', b.dataset.src === src);
      b.disabled = b.dataset.src === 'backlit' && !info.available;
    });
    // the core on disk may come from the other plate than the edge – say it where the edge is chosen
    const has = $('picSrcHas');
    has.hidden = !(ph === 'edge' && info.core_has === 'backlit');
    has.textContent = 'rdzeń: Backlit';
  }

  /** The view shows the picture of the models: on a new object / phase / choice, never over the plate the user picked. */
  function follow() {
    const v = V();
    if (!v || !v.projectLoaded) return;
    if (inPlates()) { last = ''; return; }
    if (S().auxMode || (S().obj && infoFor !== S().obj)) return;
    const want = plateNow(), key = `${S().obj || ''}|${phase() || ''}|${want}`;
    if (key === last) return;
    last = key;
    if (want !== 'beauty') { shown = want; if (v.activePlate !== want) v.setActivePlate(want); }
    else if (shown) { const was = shown; shown = null; if (v.activePlate === was) v.setActivePlate('beauty'); }
  }

  /** Called by objects.js whenever the stage bar is drawn (object, stage, results); joined into one pass. */
  function update() {
    if (queued) return;
    queued = true;
    setTimeout(() => {
      queued = false;
      if (S().obj && infoFor !== S().obj) { loadInfo(); return; }
      render(); follow();
    }, 0);
  }

  async function choose(src) {
    const o = objNow(), ph = phase();
    if (!o || !ph || source(o, ph) === src) return;
    const old = o[FIELD[ph]];
    o[FIELD[ph]] = src; last = '';      // the switch and the view at once, the answer (and its warning) follows
    render(); follow();
    try {
      const d = await window.MD.api('PUT', `/api/object/${o.name}/picture`, { phase: ph, source: src, frame: V().currentFrame });
      if (S().obj === o.name) { info = d; infoFor = o.name; render(); }
      window.UI.toast(d.warning ? `Obrys „${o.name}” słabo widać na backlicie w tej klatce – sprawdź, czy ten obiekt na nim jest`
        : ph === 'core' ? `Rdzeń „${o.name}” liczony z: ${LABEL[src]}` : `Krawędź „${o.name}” liczona z: ${LABEL[src]}`, d.warning ? 9000 : 5000);
      await window.MD.refreshList(o.name);
    } catch (e) { o[FIELD[ph]] = old; last = ''; render(); follow(); window.UI.toast(`Nie zmieniono: ${e.message}`, 7000); }
  }

  // „＋ Nowy obiekt”: the core's plate chosen before SAM 3.1 looks for the object (user 2026-12-21); no backlit = no row
  const hasBacklit = () => { const v = V(); return !!(v && v.plateSelect && [...v.plateSelect.options].some((o) => o.value === 'backlit' || o.value === 'backlit_align')); };
  const newObjectHtml = () => (!hasBacklit() ? '' : `<div class="md-field pic-new"><span>Rdzeń z</span><div class="seg seg-cmp">
      <button type="button" class="active" data-src="beauty" title="SAM 3.1 szuka obiektu na beauty">Beauty</button>
      <button type="button" data-src="backlit" title="SAM 3.1 szuka obiektu na backlicie (sylwetka na jasnej ścianie)">Backlit</button></div></div>`);
  function wireNewObject(box) {
    const bs = box.querySelectorAll('.pic-new button');
    bs.forEach((b) => b.addEventListener('click', () => bs.forEach((x) => x.classList.toggle('active', x === b))));
  }
  const newObjectSource = (box) => { const b = box.querySelector('.pic-new button.active'); return b ? b.dataset.src : 'beauty'; };

  function mount() {
    const bar = $('stageObjectBox');
    if (!bar || $('picSrc')) return;
    const box = document.createElement('div');
    box.id = 'picSrc'; box.className = 'pic-src'; box.hidden = true;
    box.innerHTML = `<span class="pic-lab" id="picSrcLab">Rdzeń z:</span><div class="seg seg-cmp">
      <button type="button" data-src="beauty" title="Modele patrzą na beauty">Beauty</button>
      <button type="button" data-src="backlit" title="Modele patrzą na backlit (sylwetka na jasnej ścianie)">Backlit</button></div>
      ${window.UI.infoBtn('picture', 'Co zmienia ten wybór')}<span class="pic-has" id="picSrcHas" title="Z tego plate'u policzony jest obecny rdzeń" hidden></span>`;
    bar.appendChild(box);
    box.querySelectorAll('button[data-src]').forEach((b) => b.addEventListener('click', () => choose(b.dataset.src)));
  }

  window.addEventListener('DOMContentLoaded', () => {
    mount();
    window.addEventListener('md-project', () => { info = null; infoFor = ''; shown = null; last = ''; update(); });
    window.addEventListener('md-plates-updated', () => { infoFor = ''; update(); });
  });
  window.MD_PICTURE = { newObjectHtml, wireNewObject, newObjectSource, update, isPicture, plateNow, refresh: () => { infoFor = ''; update(); } };
})();
