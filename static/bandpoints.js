// MatteDesk – Copyright (C) 2026 Lech Gruszewski
// SPDX-License-Identifier: GPL-3.0-or-later
// static/bandpoints.js – band control points of a STAGE band (one band system, user decision 2026-10-22; the pattern is
// the stage-5 whole-outline zone in static/zones.js): today stage 4 VideoMaMa (later MatAnyone2 / LTX-2.5). The band
// lies along the stage's base mask; the sliders of the stage palette size it, the points shape it: yellow whisker =
// band into the background, blue = into the object; a drag = a key in this frame; 0 / 0 = a gap. Tools on the left
// rail (objects.js S.tool band_add / band_remove), keys = triangles on the timeline, 🔑✕ / Delete / Ctrl+Z work on
// them, preview = dashed band edges + thin dashes where the feathers end (GET …/stage_band/{stage}/{f}/lines).
// API: GET / PUT / DELETE /api/object/{o}/stage_band/{stage}/…, POST …/copy (from a zone or another stage).
// Owner „c3d” (P14, 2026-11-10): the band of the Cleanup 3D key patch (static/cleanup3d.js, C5 „Wtopienie łaty”) – the same
// editor on /api/cleanup3d/band/…; outer side only (no blue whisker), tools on the C5 palette (MD_CLEANUP3D.bandTool).
// Owner „c1” (2026-11-11): the band of Cleanup step C1 „Inpaint” (static/cleanup.js, „Pas na zewnątrz” = grow_px) – the
// cleaned thing's own band on /api/cleanup/band/…; a key has one whisker (yellow out / blue in), tools on the left rail
// (static/cleanup.js cuBandTools, MD_CLEANUP.bandTool).
// The points are the shared object band by default (2026-10-22, engine/objband.py): the same endpoints edit it; a
// detached stage („odłącz”) keeps its own copy, PUT …/mode, POST /api/object/{o}/band/from („ustaw jako wspólny”).
(function () {
  const $ = (id) => document.getElementById(id);
  const V = () => window.viewer;
  let H = null;
  const S = () => H.S;
  const obj = () => H.S.obj;
  const B = { data: {}, lines: {}, lastLines: {}, busy: {}, drag: null, live: null, undo: [], tracking: false, keep: null,
              keyset: null, keyBusy: null };
  // the band being edited: a stage (3 MatAnyone2 / 4 VideoMaMa / 7 LTX-2.5) or, in stage 5, the active whole-outline zone
  // („zone:<id>” – one editor for every band, user decision 2026-10-24; the server's stage_band endpoints take both)
  const c3dOn = () => !!(window.MD_CLEANUP3D && window.MD_CLEANUP3D.bandOwner && window.MD_CLEANUP3D.bandOwner());
  const c1On = () => !!(window.MD_CLEANUP && window.MD_CLEANUP.bandOwner && window.MD_CLEANUP.bandOwner());
  const STAGE_OF = () => (!H ? null : c1On() ? 'c1' : c3dOn() ? 'c3d' : S().stage === H.ST.VIDEOMAMA ? 'videomama' : S().stage === H.ST.MATANYONE ? 'matanyone'
    : S().stage === H.ST.LTX ? 'ltx' : S().stage === H.ST.VITMATTE && H.zoneBand ? H.zoneBand() : null);
  const isZone = () => (STAGE_OF() || '').startsWith('zone:');
  const isC1 = () => STAGE_OF() === 'c1';     // the Cleanup C1 band: the cleaned thing's own
  const isC3d = () => STAGE_OF() === 'c3d' || isC1();   // a Cleanup patch band, not an object band
  const outOnly = () => isC3d() && !isC1();   // no blue whisker; C1 has it since 2026-12-23 (the patch cut into the object there)
  const PFX = () => (isZone() ? 'z4' : isC1() ? 'cu' : isC3d() ? 'c3' : ({ matanyone: 'ep', videomama: 'vm', ltx: 'lx' }[STAGE_OF()] || 'vm'));   // palette ids: epBandInfo …
  const on = () => !!(H && STAGE_OF() && (isC3d() || (obj() && !S().auxMode)));
  const base = () => (isC1() ? '/api/cleanup/band' : isC3d() ? '/api/cleanup3d/band' : `/api/object/${obj()}/stage_band/${STAGE_OF()}`);
  const who = () => (isC1() ? `cu:${window.MD_CLEANUP.target}` : obj());   // C1: the cleaned thing, not the cut-out selection
  // held frames (static/held.js): every copy of a picture shows and edits the band of one frame – the group's key, else its first
  const at = (f) => (window.MD_HELD && !isC3d() ? window.MD_HELD.key(f, (x) => (B.keyset && B.keyset.k === owner() && B.keyset.keys.includes(x)) || hasSliderKey(x), true) : f);
  const key = (f) => `${who()}|${STAGE_OF()}|${at(f)}`;
  // the band preview checkbox of the stage hides the band points with it (user report 2026-10-24); same sources as the palettes
  const ls = (k, d) => { try { const v = localStorage.getItem(k); return v == null ? d : v === '1'; } catch (e) { return d; } };
  const pvShown = () => {
    const s = STAGE_OF();
    if (s === 'c3d') return true;   // the owner is active only while the C5 live blend preview is shown
    if (s === 'c1') return window.MD_CLEANUP.bandPv();
    if (s === 'matanyone') return S().edgePv == null ? true : !!S().edgePv;
    if (s === 'videomama') return ls('md_vmm_band', true);
    if (s === 'ltx') return ls('md_ltx_band', true);
    if (isZone()) return (() => { try { return localStorage.getItem('md_zone_bandpv') !== '0'; } catch (e) { return true; } })();
    return true;
  };
  const tr = (t) => (window.mdT ? window.mdT(t) : t);
  const MIN_WHISKER_SCREEN = 14;

  const st = (f) => B.data[key(f)] || null;
  const pts = (f) => ((st(f) || {}).points || []);
  // the band keys = a property of the band, not of the frame (user report 2026-10-26: the triangles hid while scrubbing –
  // they came from the current frame, empty until it loaded and without the points occluded there): read from the
  // stored band points (GET …/params), the current frame's points only until that answer arrives
  const owner = () => `${who()}|${STAGE_OF()}`;
  async function loadKeyset() {
    const k = owner();
    if (B.keyBusy === k || !on()) return;
    B.keyBusy = k;
    try {
      const d = await H.api('GET', `${base()}/params`);
      if (k === owner()) {
        B.keyset = { k, keys: [...new Set((d.band_points || []).flatMap((p) => Object.keys(p.keys || {}).map(Number)))].sort((a, b) => a - b) };
        renderLane(); info(); V().render();
      }
    } catch (e) { /* no band (yet): the frame's points stand in */ }
    finally { if (B.keyBusy === k) B.keyBusy = null; }
  }
  const pointKeys = () => {
    if (B.keyset && B.keyset.k === owner()) return B.keyset.keys;
    loadKeyset();
    const s = st(V().currentFrame); return s ? [...new Set(s.points.flatMap((p) => p.keys || []))].sort((a, b) => a - b) : [];
  };
  // ---- slider keys (user decision 2026-11-15): the band's sliders keyed per frame, owned by the band's palette
  // (`setSliderKeys(stage, {keys, set, del, restore, label})` – today the C1 band); ONE lane, ONE 🔑✕ / PPM / Ctrl+Z with the
  // point keys. keyedAt = the arithmetic of engine/bandsys.keyed_at (linear between keys, held outside them).
  const SK = {};
  const sk = () => (on() ? SK[STAGE_OF()] || null : null);
  const sliderKeys = () => { const o = sk(); return o ? o.keys() || {} : {}; };
  function keyedAt(keys, f, base) {
    const fs = Object.keys(keys || {}).map(Number).sort((a, b) => a - b);
    const val = (x, n) => (keys[String(x)][n] != null ? +keys[String(x)][n] : +base[n]);
    const out = {};
    for (const n of Object.keys(base)) {
      if (!fs.length) out[n] = +base[n];
      else if (f <= fs[0]) out[n] = val(fs[0], n);
      else if (f >= fs[fs.length - 1]) out[n] = val(fs[fs.length - 1], n);
      else { const i = fs.findIndex((x) => x >= f); const a = fs[i - 1], b = fs[i]; out[n] = val(a, n) + (f - a) / (b - a) * (val(b, n) - val(a, n)); }
    }
    return out;
  }
  async function setSliderKey(f, field, value) {   // a slider change of the owner = a key of frame f (undo: the whole key set)
    f = at(f);
    const o = sk(); if (!o) return null;
    const prev = JSON.parse(JSON.stringify(sliderKeys()));
    B.undo.push({ f, what: `klucz pasa F${f}`, restore: () => o.restore(prev) }); if (B.undo.length > 50) B.undo.shift();
    const r = await o.set(f, field, value);
    renderLane(); info();
    return r;
  }
  const allKeys = () => [...new Set([...pointKeys(), ...Object.keys(sliderKeys()).map(Number)])].sort((a, b) => a - b);

  async function load(f) {
    const k = key(f);
    if (B.busy[k] || !on()) return;
    B.busy[k] = true;
    try {
      const d = await H.api('GET', `${base()}/${at(f)}`);
      B.data[k] = d;
      if (d.tracking) { B.tracking = true; setTimeout(() => { delete B.data[key(V().currentFrame)]; load(V().currentFrame); }, 2000); }
      else if (B.tracking) { B.tracking = false; dirtyLines(); }
      info(); renderLane(); V().render();
    } catch (e) {
      // no core in this frame: asked again on the next draw; a refusal (409: the stage reads no points in this mode –
      // stage 3 adaptive) is kept per frame, every render asked again before (50 requests in 50 ms, 2026-10-24)
      if (e.status === 409) B.data[k] = { frame: f, points: [], defaults: {}, refused: e.message };
    }
    finally { delete B.busy[k]; }
  }
  // the last lines drawn per frame stay (lastLines): they are shown dimmed until the new ones arrive, so a slider
  // release / point edit never blanks the band (user report 2026-11-11, C1: the band vanished after a slider change)
  function dirty() { B.data = B.keep ? { [B.keep.k]: B.keep.d } : {}; B.keyset = null; dirtyLines(); B.live = null; }
  // B.gen: an answer asked before the band changed is dropped (user 2026-11-23: „czasami nie odświeża” – a request in
  // flight during an edit stored the OLD lines under the same key after the clear)
  function dirtyLines() { B.lines = {}; B.gen = (B.gen || 0) + 1; }
  // preview lines of the band: the palette's slider values (live while dragging = the whiskers scale, lines after release)
  async function loadLines(f, params, prefetch) {
    const q = Object.entries(params || {}).map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join('&');
    const k = `${key(f)}|${q}`;
    if (B.lines[k] || B.busy[k]) return B.lines[k] || null;
    if (Object.keys(B.lines).length > 240) B.lines = {};
    B.busy[k] = true;
    const url = `${base()}/${f}/lines?${q}`;
    const gen = B.gen || 0;
    let L = null, err = null;
    try { L = await H.api('GET', url); } catch (e) { err = e; }
    // not busy BEFORE the redraw (2026-11-23, „czasami nie odświeża”): a live drawLines skips asking while this frame
    // has a request in flight – redrawing with the flag still set dropped the newest slider values until a mouse move
    delete B.busy[k];
    const v = V();
    if (gen !== (B.gen || 0)) { if (v) v.render(); return null; }   // the band changed meanwhile: dropped, asked again
    if (err) {   // the reason stays with the frame (lineNote) until the band changes – not „ładuję…” for ever (2026-10-24)
      if (!prefetch) { B.lines[k] = { band_contours: [], error: err.message || String(err) }; if (v) v.render(); }
    } else {
      B.lines[k] = L;
      // a prefetch of the frame now shown redraws too: a slider dragged meanwhile waited for it
      if (v && (!prefetch || v.currentFrame === f)) v.render();
      // the mask 1+2 of this frame was the quick stand-in (the exact one is computed in the background, 2026-10-24):
      // shown now; asked again ONCE, when the cheap status says the exact mask is ready (no re-asking every few seconds)
      if (L && L.approx) watchMask12(() => { for (const kk of Object.keys(B.lines)) if (B.lines[kk] && B.lines[kk].approx) delete B.lines[kk]; if (V()) V().render(); });
    }
    // the neighbours in the background (user report 2026-10-22: the band showed late after a frame step): the next
    // step finds its lines here / in the server cache – one at a time, only while the frame stays put and not playing
    if (!prefetch && !isC3d()) {
      for (const g of [f + 1, f - 1]) {
        const v = V();
        if (!v || v.currentFrame !== f || v.isPlaying || g < v.firstFrame || g > v.lastFrame || !on()) break;
        await loadLines(g, params, true);
      }
    }
    return null;
  }
  // a band edit: Ctrl+Z restores the points as they were (the stage settings carry band_points + reference)
  async function snap(f, what) {   // the points as they are now (GET …/params), for Ctrl+Z
    let prev = { band_points: [], band_ref_out: null, band_ref_in: null };
    try { const d = await H.api('GET', `${base()}/params`); prev = { band_points: d.band_points || [], band_ref_out: d.band_ref_out ?? null, band_ref_in: d.band_ref_in ?? null }; }
    catch (e) { /* no band yet (px mode off): nothing to restore */ }
    B.undo.push({ stage: STAGE_OF(), url: base(), f, what, prev });
    // a zone band edit goes on the zone's own undo stack too (drawing and band edits in one order, Ctrl+Z in stage 5)
    if (isZone() && window.MD_ZONES && window.MD_ZONES.pushBandUndo) window.MD_ZONES.pushBandUndo();
  }
  async function save(f, body, what, del) {
    await snap(f, what);
    try {
      let r = null;
      if (del != null) await H.api('DELETE', `${base()}${del === '' || del[0] === '?' ? '' : '/'}${del}`);
      else r = await H.api('PUT', `${base()}/${at(f)}`, body);
      // the PUT answers with the band of this frame: kept through the dirty() of the stage reload, so the same state is
      // not asked again (2026-10-23, ~2 s with 24 points)
      B.keep = r && r.band ? { k: key(f), d: r.band } : null;
      dirty();
      if (B.keep && B.keep.d.tracking && !B.tracking) { B.tracking = true; setTimeout(() => { delete B.data[key(V().currentFrame)]; load(V().currentFrame); }, 2000); }
      try { await reloadStage(); } finally { B.keep = null; }
      renderMode();
      H.status(`Pas ${STAGE_OF()} F${f}: ${what}`, 'ok');
    } catch (e) { B.undo.pop(); dirty(); H.toast(`Punkt pasa: ${e.message || e}`, 6000); }
    renderLane(); V().render();
  }
  async function reloadStage() {   // the stage palette reads its settings again (objects.js loadVmm via the reload hook)
    if (isC1()) { if (window.MD_CLEANUP.reloadBand) await window.MD_CLEANUP.reloadBand(); return; }
    if (isC3d()) { if (window.MD_CLEANUP3D.reloadBand) await window.MD_CLEANUP3D.reloadBand(); return; }
    if (isZone()) {   // stage 5: the zone list again, AND the palettes of stages 3 / 4 / 7 – „odłącz” / „ustaw jako wspólny” / a
      // band edit of a zone changes the band they show (user report 2026-10-24: stage 3 kept the old sliders)
      if (window.MD_ZONES && window.MD_ZONES.reloadBand) await window.MD_ZONES.reloadBand();
      if (H.reloadBandPalettes) await H.reloadBandPalettes({ zones: false });
      return;
    }
    if (H.reloadStageBand) await H.reloadStageBand();
  }
  async function undo() {
    const u = B.undo[B.undo.length - 1];
    if (!u) { H.status('Nic do cofnięcia w tym etapie', 'warn'); return true; }
    B.undo.pop();
    try {
      if (u.restore) { await u.restore(); renderLane(); info(); V().render(); H.status(`Cofnięto: ${u.what}`, 'ok'); return true; }
      await H.api('PUT', `${u.url}/params`, u.prev);
      dirty(); await reloadStage(); renderLane(); V().render();
      H.status(`Cofnięto: ${u.what} (F${u.f})`, 'ok');
    } catch (e) { H.status(`Cofanie pasa: ${e.message}`, 'err'); }
    return true;
  }
  const hasSliderKey = (f) => !!sliderKeys()[String(f)];
  const hasKeyAt = (x) => { const f = at(x); return hasSliderKey(f) || pts(f).some((p) => (p.keys || []).includes(f)); };
  async function deleteKeyAt(f, opts) {   // the band keys of frame f: the points' keys AND the slider key (one band, one delete)
    f = at(f);
    const ids = pts(f).filter((p) => (p.keys || []).includes(f)).map((p) => p.id);
    const slider = hasSliderKey(f);
    if (!ids.length && !slider) { H.toast(`F${f}: brak kluczy pasa`); return false; }
    const gone = pts(f).filter((p) => (p.keys || []).length === 1 && p.keys[0] === f).map((p) => p.id);
    const what = [slider ? `suwaki (${sk().label || 'pas'})` : '', ids.length ? `punkty ${ids.join(', ')}` : ''].filter(Boolean).join(' + ');
    const msg = `Usunąć klucz pasa w klatce ${f} (${what})?` + (gone.length ? `\nPunkty bez innych kluczy znikną: ${gone.join(', ')}` : '');
    // opts.confirm false: the caller already asked (Cleanup's „co usunąć?” window – no second question)
    if (!(opts && opts.confirm === false) && !(await V().uiConfirm(msg, { ok: 'Usuń', tone: 'error' }))) return false;
    if (slider) {
      const o = sk(); const prev = JSON.parse(JSON.stringify(sliderKeys()));
      B.undo.push({ f, what: `klucz suwaków pasa F${f}`, restore: () => o.restore(prev) });
      await o.del(f);
    }
    if (ids.length) await save(f, null, `klucze pasa usunięte (${ids.join(', ')})`, `?frame=${f}`);
    renderLane(); info();
    return true;
  }
  // key copy / paste (objects.js keyMenu / Ctrl+C / Ctrl+V, 2026-11-24): the whiskers (out / in / tilt) of the points
  // keyed in frame f; pasted as keys of the same points in another frame at the position CoTracker3 tracks there (a
  // position from another frame would pin the point where the object was)
  function copyKeyAt(f) {
    f = at(f);
    const ks = pts(f).filter((p) => p.key || (p.keys || []).includes(f));
    if (!ks.length) return null;
    return { kind: 'band', owner: owner(), label: `klucz pasa (${ks.length} pkt: ${ks.map((p) => p.id).join(', ')})`, merge: false,
             data: ks.map((p) => ({ id: p.id, out: p.out, in: p.in, ang: p.ang || 0 })) };
  }
  async function pasteKeyAt(f, clip) {
    f = at(f);
    const here = new Set(pts(f).map((p) => p.id));
    const go = clip.data.filter((d) => here.size === 0 || here.has(d.id));
    if (!go.length) { H.status('Nie wklejono: punktów pasa z kopii już nie ma', 'warn'); return false; }
    await snap(f, `klucz pasa wklejony z F${clip.from}`);
    let n = 0;
    try {
      for (const d of go) { await H.api('PUT', `${base()}/${f}`, d); n++; }
      H.status(`Pas ${STAGE_OF()} F${f}: wklejono klucz z F${clip.from} (${n} pkt – wąsy z kopii, położenie ze śledzenia). Ctrl+Z cofa`, 'ok');
    } catch (e) { H.toast(`Wklejanie klucza pasa: ${e.message || e}${n ? ` (wklejono ${n} z ${go.length} – Ctrl+Z cofa)` : ''}`, 6000); if (!n) B.undo.pop(); }
    dirty(); await reloadStage(); renderLane(); info(); V().render();
    return n > 0;
  }
  async function copyFrom(source, label) {
    await snap(V().currentFrame, `punkty pasa skopiowane z ${label}`);
    try {
      const d = await H.api('POST', `${base()}/copy`, { source });
      dirty(); await reloadStage(); renderLane(); renderMode(); V().render();
      H.status(`Skopiowano ${d.points} pkt pasa z ${label} (klucze: ${d.keys.map((k) => 'F' + k).join(' ')})`, 'ok');
    } catch (e) { B.undo.pop(); H.toast(`Kopiowanie pasa: ${e.message || e}`, 6000); }
  }

  // ---- shared object band (user decision 2026-10-22): the badge „pas obiektu (wspólny)” + „odłącz” / „wróć do wspólnego” /
  // „ustaw jako wspólny”; „Kopiuj punkty pasa z …” only for a detached band. `bkey` = a stage or "zone:<id>".
  async function renderModeInto(el, bkey, copyEls, after) {
    if (!el || !H || !obj()) return;
    let d;
    try { d = await H.api('GET', `/api/object/${obj()}/band`); } catch (e) { el.innerHTML = ''; return; }
    const me = (d.owners || []).find((o) => o.key === bkey) || { mode: 'shared', points: d.points };
    const own = me.mode === 'own';
    const keys = (d.keys || []).map((k) => 'F' + k).join(' ');
    const pk = (n) => tr(n === 1 ? 'punkt' : 'pkt');
    const idle = me.active === false   // the stage does not read points in its current mode
      ? ` <span class="muted" title="Wynik LTX-2.5 „surowy” nie ma pasa – model sam decyduje, co wycina; punkty pasa działają w wyniku „pas”">· ${tr('nieużywany w tym trybie')}</span>` : '';
    el.innerHTML = own
      ? `<span class="muted" title="Ten etap ma własną kopię pasa – suwaków i punktów; zmiany wspólnego pasa obiektu go nie dotyczą">✂ ${tr('własny pas')} · ${me.points} ${pk(me.points)}</span>${idle}
         <button type="button" class="btn btn-ghost btn-xs" data-bm="shared" title="Wróć do wspólnego pasa obiektu – ten etap znów czyta wspólne suwaki i punkty; własne punkty tego etapu zostaną usunięte">🔗 ${tr('wróć do wspólnego')}</button>
         ${me.points ? `<button type="button" class="btn btn-ghost btn-xs" data-bm="from" title="Punkty tego etapu stają się wspólnym pasem obiektu – zmienią się wszystkie etapy na wspólnym pasie (↻)">⇧ ${tr('ustaw jako wspólny')}</button>` : ''}`
      : `<span class="muted" title="Jeden pas dla wszystkich silników krawędzi – te same suwaki (pas, wcięcie, wtopienia) i punkty; zmiana suwaka lub punktu = ↻ we wszystkich etapach na wspólnym pasie">🔗 ${tr('pas obiektu (wspólny)')} · ${d.points} ${pk(d.points)}${keys ? ` · ${tr('klucze')} ${keys}` : ''}</span>${idle}
         <button type="button" class="btn btn-ghost btn-xs" data-bm="own" title="Odłącz → własny pas: ten etap dostaje kopię suwaków i punktów i dalej zmiany wspólnego pasa go nie dotyczą">⛓ ${tr('odłącz')}</button>`;
    // „Wcięcie: cały rdzeń” (user decision 2026-10-29): the band covers the whole core – the model replaces it everywhere,
    // „Wtopienie wcięcia” keeps that much core around the middle of each part (0 = nothing of the core is left)
    const whole = !!me.whole_core;
    el.insertAdjacentHTML('beforeend', `<label class="chk band-whole" title="Pas obejmuje CAŁY rdzeń: model (MatAnyone2 / VideoMaMa / ViTMatte / LTX-2.5) zastępuje rdzeń wszędzie, także jasne prześwity między włosami, które SAM 3.1 zalał. Wewnętrzną krawędzią pasa jest wtedy środek maski – „Wtopienie wcięcia” mówi, ile rdzenia zostaje wtopione w wynik modelu wokół środka (0 = nic, decyduje model); niebieski wąs punktu pasa zmienia to wtopienie lokalnie. Dobre dla włosów jako osobnego obiektu. ${own ? 'Ten etap (własny pas).' : 'Wspólny pas – zmiana = ↻ we wszystkich etapach na wspólnym pasie.'}"><input type="checkbox" data-bwhole="1"${whole ? ' checked' : ''} title="Wcięcie: cały rdzeń (wł. / wył.)"> ${tr('Wcięcie: cały rdzeń')}</label>`);
    // „Popraw clear plate'em” (user decision 2026-12-14): one switch per stage, only with a clear plate loaded
    if (d.clear_plate) {
      const st = bkey.startsWith('zone:') ? 'vitmatte' : bkey;
      const tip = 'Porównuje krawędź gotowego wyniku z clear plate\'em: miękki brzeg, który model uciął, wraca, a piksele równe clear plate\'owi znikają. Działa w pasie krawędzi i tylko tam, gdzie obiekt jest jaśniejszy od tła – na jasnym tle zostaje wynik modelu. Liczy się bez modelu jako osobna wersja; odznaczenie wraca do wyniku modelu. Następne liczenia tego etapu poprawią się same.';
      el.insertAdjacentHTML('beforeend', `<div class="band-clearfix"><label class="chk"><input type="checkbox" data-bclear="1"${(d.clear_fix || {})[st] ? ' checked' : ''} title="Popraw clear plate'em (wł. / wył.)"> ${tr("Popraw clear plate'em")}</label>${window.UI ? window.UI.infoBtn('band-clearfix', "Popraw clear plate'em") : ''}</div>`);
      if (window.UI) window.UI.infoText('band-clearfix', { title: "Popraw clear plate'em", html: tip });
      el.querySelector('[data-bclear]').addEventListener('change', (e) => setClearFix(bkey, e.target, after));
    }
    const pal = el.closest('.pts-palette, .zone-palette, .zp-body') || document;
    pal.querySelectorAll('.band-in-row').forEach((r) => {
      r.classList.toggle('whole-off', whole);
      r.querySelectorAll('input').forEach((i) => { i.disabled = whole; });
    });
    // one feather with „cały rdzeń” (user decision 2026-10-29): the outer edge feather only acts on the outer band, so it
    // is shown only while „Pas na zewnątrz” > 0
    if (pal.dataset) pal.dataset.whole = whole ? '1' : '';
    const outIn = pal.querySelector('.band-out-row input[type=range]');
    const outfVis = () => pal.querySelectorAll('.band-outf-row').forEach((r) => {
      r.style.display = pal.dataset && pal.dataset.whole && outIn && +outIn.value <= 0 ? 'none' : '';
    });
    outfVis();
    if (outIn && !outIn.dataset.wholeWired) { outIn.dataset.wholeWired = '1'; outIn.addEventListener('input', outfVis); }
    renderSeed(document.getElementById(el.id.replace(/BandMode$/, 'BandSeed')), bkey, own, after);
    for (const c of copyEls || []) if (c) c.style.display = own ? '' : 'none';
    el.querySelectorAll('[data-bm]').forEach((b) => b.addEventListener('click', () => setMode(bkey, b.dataset.bm, after)));
    el.querySelector('[data-bwhole]').addEventListener('change', (e) => setWhole(bkey, e.target.checked, after));
  }
  async function setClearFix(bkey, box, after) {
    const on = box.checked; box.disabled = true;
    try {
      const r = await H.api('PUT', `/api/object/${obj()}/clear_fix`, { stage: bkey, on });
      H.clearOverlays(); dirty(); await reloadStage(); if (H.loadRuns) await H.loadRuns().catch(() => {});
      V().render();
      H.status(!r.runs.length ? (on ? 'Popraw clear plate\'em: zadziała przy następnym liczeniu tego etapu' : 'Popraw clear plate\'em: wyłączone')
        : on ? `Krawędź poprawiona clear plate'em (${r.runs.join(', ')})` : `Wynik modelu bez poprawki (${r.runs.join(', ')})`, 'ok');
    } catch (e) { box.checked = !on; H.toast(`${e.message || e}`, 6000); }
    box.disabled = false;
    if (after) after(); else renderMode();
  }
  async function setWhole(bkey, on, after) {
    try {
      await H.api('PUT', `/api/object/${obj()}/band_whole`, { stage: bkey, on });
      dirty(); await reloadStage(); renderLane(); V().render();
      H.status(on ? 'Wcięcie: cały rdzeń – model zastępuje rdzeń w całym obiekcie; „Wtopienie wcięcia” = ile rdzenia zostaje wokół środka (↻)'
                  : 'Wcięcie: z suwaka „Wcięcie w rdzeń” (↻)', 'ok');
    } catch (e) { H.toast(`Wcięcie: cały rdzeń – ${e.message || e}`, 6000); }
    if (after) after(); else renderMode();
  }
  // „Zaproponuj pas” (Sapiens2-seg-0.4B, 2026-10-22), under „👁 podgląd pasa” of the stage palette: always shown,
  // greyed out with a Doctor hint until the model is downloaded (info.band_seed; user decision 2026-10-23)
  const SEED_ICON = '<svg class="bs-ico" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="6" r="2.6" fill="currentColor"/>'
    + '<path d="M8.2 20.5v-6.2c0-2.4 1.7-4.2 3.8-4.2s3.8 1.8 3.8 4.2v6.2z" fill="currentColor"/>'
    + '<path d="M12 1.2c3 0 5.4 2.3 5.4 5.1 0 1.3-.5 2.4-1.3 3.3 1.9 1.1 3.1 3.1 3.1 5.5v6.4M12 1.2c-3 0-5.4 2.3-5.4 5.1 0 1.3.5 2.4 1.3 3.3-1.9 1.1-3.1 3.1-3.1 5.5v6.4" fill="none" stroke="currentColor" stroke-width="1.3" stroke-dasharray="2.2 1.8" opacity=".85"/></svg>';
  function renderSeed(el, bkey, own, after) {
    if (!el) return;
    const ready = !!(S().info && S().info.band_seed);
    el.innerHTML = `<button type="button" class="btn band-seed-btn" data-bseed="1"${ready ? '' : ' disabled'} title="${ready
      ? 'Sapiens2 rozpoznaje części ciała w tej klatce i ustawia punkty pasa: włosy szeroko, ubranie wąsko, skóra cienko (zawsze co najmniej tyle, ile automat mierzy na rozmyciu). Tylko ludzie. Jeden klucz w tej klatce, dalej punkty śledzi CoTracker3; poprawiasz wąsami. Ctrl+Z cofa.'
      : 'Brak modelu Sapiens2-seg-0.4B – Doktor → Zainstaluj Sapiens2'}">${SEED_ICON}<span>${tr('Zaproponuj pas (Sapiens2)')}</span></button>`
      + (ready ? '' : `<div class="band-seed-hint">${tr('Brak modelu Sapiens2-seg-0.4B – zainstaluj go w')} <a href="#" data-bdoc="1">🩺 ${tr('Doktorze')}</a> (${tr('Zainstaluj Sapiens2')}, 1,63 GB).</div>`);
    const b = el.querySelector('[data-bseed]');
    if (ready) b.addEventListener('click', () => proposeBand(bkey, own, after));
    const doc = el.querySelector('[data-bdoc]');
    if (doc) doc.addEventListener('click', (e) => { e.preventDefault(); const d = document.getElementById('openDoctorBtn'); if (d) d.click(); });
  }
  async function proposeBand(bkey, own, after) {
    const f = V().currentFrame;
    // Ctrl+Z: the band as it was (shared: the object band; a detached stage: its own params; a detached zone: no undo)
    const url = !own ? `/api/object/${obj()}/band` : (bkey.startsWith('zone:') ? null : `/api/object/${obj()}/stage_band/${bkey}`);
    let prev = null;
    if (url) { try { prev = await H.api('GET', `${url}/params`); } catch (e) { prev = null; } }
    const go = async (replace) => H.api('POST', `/api/object/${obj()}/band/propose`, { frame: f, stage: bkey, replace });
    H.status('Sapiens2: rozpoznaję części ciała…', 'info');
    try {
      let d;
      try { d = await go(false); } catch (e) {
        if (e.status !== 409 || !/zastąpić/.test(e.message || '')) throw e;
        if (!(await V().uiConfirm(`${e.message}`, { ok: 'Zastąp', tone: 'error' }))) return;
        d = await go(true);
      }
      if (prev) B.undo.push({ stage: STAGE_OF(), url, f, what: 'propozycja pasa (Sapiens2)',
                              prev: { band_points: prev.band_points || [], band_ref_out: prev.band_ref_out ?? null, band_ref_in: prev.band_ref_in ?? null } });
      dirty(); await reloadStage(); renderLane(); V().render();
      const sh = d.edge_share || {};
      H.status(`Pas z Sapiens2: ${d.points} pkt w F${f} (włosy ${Math.round((sh.hair || 0) * 100)} %, ubranie ${Math.round((sh.cloth || 0) * 100)} %, skóra ${Math.round((sh.skin || 0) * 100)} % obrysu)`, 'ok');
    } catch (e) { H.toast(`Propozycja pasa: ${e.message || e}`, 7000); }
    if (after) after(); else renderMode();
  }
  async function setMode(bkey, what, after) {
    try {
      if (what === 'shared') {
        if (!(await V().uiConfirm('Wrócić do wspólnego pasa obiektu? Własne punkty tego etapu zostaną usunięte.', { ok: 'Wróć', tone: 'error' }))) return;
        await H.api('PUT', `/api/object/${obj()}/stage_band/${bkey}/mode`, { mode: 'shared' });
      } else if (what === 'own') {
        await H.api('PUT', `/api/object/${obj()}/stage_band/${bkey}/mode`, { mode: 'own' });
      } else {
        if (!(await V().uiConfirm('Ustawić punkty tego etapu jako wspólny pas obiektu? Zmienią się wszystkie etapy na wspólnym pasie (↻).', { ok: 'Ustaw' }))) return;
        await H.api('POST', `/api/object/${obj()}/band/from`, { source: bkey });
      }
      B.undo = [];   // the snapshots belonged to the other band
      dirty(); await reloadStage(); renderLane(); V().render();
      H.status({ shared: 'Etap czyta wspólny pas obiektu', own: 'Etap odłączony – własny pas (kopia wspólnego)', from: 'Punkty etapu = wspólny pas obiektu' }[what], 'ok');
    } catch (e) { H.toast(`Pas obiektu: ${e.message || e}`, 6000); }
    if (after) after(); else renderMode();
  }
  function renderMode() {
    if (!on() || isC3d()) return;   // the Cleanup patch band has no shared / own mode
    const p = PFX(); const src = $(`${p}BandSrc`);
    renderModeInto($(`${p}BandMode`), STAGE_OF(), [src && src.closest('label'), $(`${p}BandCopy`)]);
  }

  // ---- geometry / drawing (as static/zones.js)
  function plateScale() { const img = V().getCurrentImage(); const ps = H.plateSize && H.plateSize(); return img && ps ? img.width / ps[0] : 1; }
  function geom(p) {
    if (!p.visible || p.sx == null) return null;
    const d = B.drag && B.drag.p.id === p.id ? B.drag : null;
    const g = { sx: p.sx, sy: p.sy, nx: p.nx, ny: p.ny, tx: p.tx == null ? -p.ny : p.tx, ty: p.ty == null ? p.nx : p.ty,
                out: p.out, in: p.in, ang: p.ang || 0 };
    if (B.live) { g.out *= B.live.out; g.in *= B.live.in; }
    if (d && d.kind === 'move') { g.sx = d.x; g.sy = d.y; }
    if (d && d.kind === 'out') { g.out = d.val; g.ang = d.ang; if (d.sym) g.in = d.val; else if (isC1()) g.in = 0; }
    if (d && d.kind === 'in') { g.in = d.val; g.ang = d.ang; if (d.sym) g.out = d.val; else if (isC1()) g.out = 0; }
    return g;
  }
  // the whisker pair's direction: the outline's normal turned by `ang` degrees toward the contour's tangent (2026-10-26);
  // the yellow whisker always stays outside, the blue one inside – the pair only turns round the point, never swaps
  const wdir = (g) => { const a = (g.ang || 0) * Math.PI / 180; const c = Math.cos(a), s = Math.sin(a);
                        return [g.nx * c + g.tx * s, g.ny * c + g.ty * s]; };
  function ends(g) {
    const m = MIN_WHISKER_SCREEN / (V().zoom * plateScale());
    const lo = Math.max(g.out, m), li = Math.max(g.in, m); const [dx, dy] = wdir(g);
    return { o: [g.sx + dx * lo, g.sy + dy * lo], i: [g.sx - dx * li, g.sy - dy * li] };
  }
  function hit(f, p) {
    const s = st(f); if (!s || !pvShown()) return null;
    const tol = 9 / (V().zoom * plateScale());
    const near = (q) => Math.hypot(q[0] - p[0], q[1] - p[1]) <= tol;
    for (const pt of s.points) {
      const g = geom(pt); if (!g) continue;
      const e = ends(g);
      if (near(e.o)) return { kind: 'out', p: pt };
      if (near(e.i) && !outOnly()) return { kind: 'in', p: pt };
      if (near([g.sx, g.sy])) return { kind: 'move', p: pt };
    }
    // the whisker line itself (2026-10-26): grabbing anywhere along it moves the point, like grabbing the point
    for (const pt of s.points) {
      const g = geom(pt); if (!g) continue;
      const e = ends(g);
      const ax = outOnly() ? g.sx : e.i[0], ay = outOnly() ? g.sy : e.i[1], bx = e.o[0], by = e.o[1];
      const l2 = (bx - ax) ** 2 + (by - ay) ** 2; if (l2 <= 0) continue;
      const t = Math.max(0, Math.min(1, ((p[0] - ax) * (bx - ax) + (p[1] - ay) * (by - ay)) / l2));
      if (Math.hypot(p[0] - (ax + t * (bx - ax)), p[1] - (ay + t * (by - ay))) <= tol) return { kind: 'move', p: pt };
    }
    return null;
  }
  const poly = (ctx, k, cnt) => { ctx.beginPath(); cnt.forEach((q, i) => (i ? ctx.lineTo(q[0] * k, q[1] * k) : ctx.moveTo(q[0] * k, q[1] * k))); ctx.closePath(); };
  // the band preview lines (the stage palette calls it when „👁 podgląd pasa” is on)
  // opts.live (a palette slider is held): one lines request of this frame at a time (the latest values are asked once
  // it returns), and with band points the last lines of this frame stay, dimmed – the browser's live band ignores points
  function drawLines(ctx, img, f, params, opts = {}) {
    if (!on()) return false;
    const k = img.width / ((H.plateSize && H.plateSize()[0]) || img.width);
    const q = Object.entries(params || {}).map(([kk, v]) => `${kk}=${encodeURIComponent(v)}`).join('&');
    let L = B.lines[`${key(f)}|${q}`];
    if (L && L.error) return false;   // the server refused: nothing to draw, lineNote(f, params) says why
    if (!L) {
      const pre = `${key(f)}|`;
      if (!(opts.live && Object.keys(B.busy).some((b) => b.startsWith(pre)))) loadLines(f, params);
      L = B.lastLines[key(f)];   // the previous lines of this frame, dimmed, until the asked ones arrive
      if (!L || L.error) return false;
      strokeLines(ctx, k, L, { alpha: 0.5 });
      return true;
    }
    B.lastLines[key(f)] = L;
    strokeLines(ctx, k, L, {});
    return true;
  }
  // ONE drawing of a band preview (stages 3 / 4 / 5 / 7, 2026-10-24): `L` = a lines dict of the server (band_contours /
  // inset_feather_contours / feather_contours in plate px, engine/bandsys.preview_lines), `k` = plate -> image scale:
  // dashed band edges + thin dashes where the feathers end, no fill (user decision 2026-10-21); also any other canvas
  // (Cleanup's frame mask preview, 2026-11-11): `opts.px` = one screen px in that canvas' units (default 1 / viewer zoom)
  function strokeLines(ctx, k, L, opts = {}) {
    const u = opts.px != null ? +opts.px : 1 / V().zoom;
    ctx.save();
    if (opts.alpha != null) ctx.globalAlpha = opts.alpha;
    try {
      ctx.strokeStyle = 'rgba(255,212,0,0.95)'; ctx.lineWidth = 1.6 * u; ctx.setLineDash([6 * u, 4 * u]);
      for (const c of L.band_contours || []) { poly(ctx, k, c); ctx.stroke(); }
      ctx.strokeStyle = 'rgba(255,212,0,0.8)'; ctx.lineWidth = 0.8 * u; ctx.setLineDash([3 * u, 3 * u]);
      for (const c of [...(L.inset_feather_contours || []), ...(L.feather_contours || [])]) { poly(ctx, k, c); ctx.stroke(); }
    } finally { ctx.restore(); }
  }
  // the exact mask 1+2 of the work area is computed once in the background (pipeline.mask12_warm); the previews shown
  // on the stand-in mask register here and are refreshed once, when GET …/mask12_status says ready (one poll, 5 s)
  const W = { timer: null, cbs: [], obj: null };
  function watchMask12(cb) {
    if (!obj()) return;
    if (W.obj !== obj()) { W.cbs = []; W.obj = obj(); }
    if (cb && !W.cbs.includes(cb)) W.cbs.push(cb);
    if (W.timer) return;
    const tick = async () => {
      W.timer = null;
      if (!obj()) { W.cbs = []; return; }
      let st = null;
      try { st = await H.api('GET', `/api/object/${obj()}/mask12_status`); } catch (e) { st = null; }
      if (st && st.ready) { const cbs = W.cbs; W.cbs = []; cbs.forEach((c) => { try { c(); } catch (e) { /* a stale view */ } }); return; }
      if (st && !st.running && !st.ready) { W.cbs = []; return; }   // nothing is being computed (an error was logged): stop
      W.timer = setTimeout(tick, 5000);
    };
    W.timer = setTimeout(tick, 5000);
  }
  // why drawLines(f, params) drew nothing: the server's refusal of the lines ('' = still loading)
  function lineNote(f, params) {
    const q = Object.entries(params || {}).map(([kk, v]) => `${kk}=${encodeURIComponent(v)}`).join('&');
    const L = B.lines[`${key(f)}|${q}`];
    if (L && L.error) return `Podgląd pasa F${f}: ${L.error}`;
    return L && L.approx ? `Podgląd pasa F${f}: przybliżony – liczę dokładną rdzeń + poprawki obszaru roboczego (raz, w tle)…` : '';
  }
  function draw(ctx, img, k, f) {
    if (!on() || !pvShown()) return;
    const s = st(f);
    if (!s) { load(f); return; }
    const v = V(); const lw = 2 / v.zoom; const r = 5 / v.zoom; const h = 4 / v.zoom;
    ctx.save();
    try {
      for (const p of s.points) {
        const g = geom(p);
        if (!g) {
          if (p.x != null) { ctx.strokeStyle = 'rgba(190,190,190,0.8)'; ctx.lineWidth = lw; ctx.beginPath(); ctx.arc(p.x * k, p.y * k, r, 0, 2 * Math.PI); ctx.stroke(); }
          continue;
        }
        const e = ends(g);
        for (const [end, col] of outOnly() ? [[e.o, '#ffd400']] : [[e.o, '#ffd400'], [e.i, '#4da3ff']]) {
          ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = lw;
          ctx.beginPath(); ctx.moveTo(g.sx * k, g.sy * k); ctx.lineTo(end[0] * k, end[1] * k); ctx.stroke();
          ctx.fillRect(end[0] * k - h, end[1] * k - h, 2 * h, 2 * h);
        }
        ctx.beginPath(); ctx.arc(g.sx * k, g.sy * k, r, 0, 2 * Math.PI);
        ctx.fillStyle = p.key ? '#ffffff' : '#ff6fb5'; ctx.fill();
        ctx.strokeStyle = '#111'; ctx.lineWidth = 1 / v.zoom; ctx.stroke();
      }
    } finally { ctx.restore(); }
  }
  // the palette sliders are being dragged: the whiskers scale by slider now / slider saved (as the stage-5 zone)
  function setLive(out0, in0, outNow, inNow) {
    B.live = (pts(V().currentFrame).length && out0 > 0 && in0 >= 0) ? { out: outNow / (out0 || 1), in: in0 > 0 ? inNow / in0 : 1 } : null;
    V().render();
  }

  // ---- tools (left rail) and pointer
  const tool = () => {
    if (!on()) return null;
    const t = isC1() ? window.MD_CLEANUP.bandTool() : isC3d() ? (window.MD_CLEANUP3D.bandTool ? window.MD_CLEANUP3D.bandTool() : null) : S().tool;
    return ['band_add', 'band_remove'].includes(t) ? t : null;
  };
  // a band-point tool picked while the stage's band preview is off switches the preview on (user request 2026-10-24)
  function onTool() {
    if (tool() && !pvShown()) {
      const cb = $(isZone() ? 'zpBandPv' : { matanyone: 'ePv', videomama: 'vmPvBand', ltx: 'lxPvBand', c1: 'cuBandPv' }[STAGE_OF()]);
      if (cb && !cb.checked) { cb.checked = true; cb.dispatchEvent(new Event('change', { bubbles: true })); }
    }
    // the one cursor rule (objects.js toolCursor; 2026-12-05): a working band tool = crosshair, else whatever the rail says
    V().canvas.style.cursor = tool() ? 'crosshair' : (window.MD && window.MD.toolCursor ? window.MD.toolCursor() : ''); info(); V().render(); }
  function wire(cv) {
    cv.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 || (window.mdAltHeld ? window.mdAltHeld(e) : e.altKey) || !on()) return;
      const f = V().currentFrame; const p = H.canvasToPlate(e); if (!p) return;
      const ht = hit(f, p); const t = tool();
      if (t === 'band_remove') {
        if (!ht) return;
        e.preventDefault(); e.stopPropagation(); e.mdHandled = true;
        save(f, null, `punkt ${ht.p.id} usunięty`, ht.p.id); return;
      }
      if (!ht && t !== 'band_add') return;
      e.preventDefault(); e.stopPropagation(); e.mdHandled = true;
      if (!ht) { save(f, { x: p[0], y: p[1] }, 'nowy punkt'); return; }
      try { cv.setPointerCapture(e.pointerId); } catch (er) { /* not capturable */ }
      B.drag = { ...ht, pid: e.pointerId, f, x0: p[0], y0: p[1], x: p[0], y: p[1], val: ht.kind === 'out' ? ht.p.out : ht.kind === 'in' ? ht.p.in : 0, ang: ht.p.ang || 0 };
    }, true);
    cv.addEventListener('pointermove', (e) => {
      const d = B.drag; if (!d || e.pointerId !== d.pid) return;
      const p = H.canvasToPlate(e); if (!p) return;
      if (d.kind === 'move') { d.x = d.p.sx + (p[0] - d.x0); d.y = d.p.sy + (p[1] - d.y0); }
      else {
        // polar drag (2026-10-26): the end follows the cursor – distance = the whisker's length, direction = the tilt of the
        // whole pair round the point (the other whisker stays collinear); within 4° of the normal it snaps back to 0
        d.sym = !!e.shiftKey && !isC1(); const sg = d.kind === 'out' ? 1 : -1;
        const vx = sg * (p[0] - d.p.sx), vy = sg * (p[1] - d.p.sy);
        const tx = d.p.tx == null ? -d.p.ny : d.p.tx, ty = d.p.ty == null ? d.p.nx : d.p.ty;
        let a = Math.atan2(vx * tx + vy * ty, vx * d.p.nx + vy * d.p.ny) * 180 / Math.PI;
        // C1: the whisker turns all round – pointed into the object it cuts the patch there (2026-11-15); stages ±80°
        const lim = isC1() ? 180 : 80;
        a = Math.max(-lim, Math.min(lim, a)); if (Math.abs(a) < 4) a = 0;
        d.ang = Math.round(a * 10) / 10;
        d.val = Math.max(0, Math.round(Math.hypot(vx, vy)));
      }
      V().render();
    }, true);
    const up = (e) => {
      const d = B.drag; if (!d || e.pointerId !== d.pid) return;
      B.drag = null;
      if (d.kind === 'move') {
        if (Math.hypot(d.x - d.x0, d.y - d.y0) < 1) { V().render(); return; }
        save(d.f, { id: d.p.id, x: d.x, y: d.y }, `punkt ${d.p.id} przesunięty (klucz)`);
      } else {
        const side = d.kind === 'out' ? 'na zewnątrz' : 'do środka';
        const an = d.ang ? `, kąt ${d.ang}°` : '';
        if (d.sym) save(d.f, { id: d.p.id, out: d.val, in: d.val, ang: d.ang }, `${d.p.id}: oba wąsy ${d.val} px (symetrycznie${an}, klucz)`);
        else save(d.f, { id: d.p.id, [d.kind]: d.val, ang: d.ang }, `${d.p.id}: ${tr(side)} ${d.val} px${an} (klucz)`);
      }
    };
    cv.addEventListener('pointerup', up, true);
    cv.addEventListener('pointercancel', up, true);
    cv.addEventListener('contextmenu', async (e) => {
      if (!on()) return;
      const f = V().currentFrame; const p = H.canvasToPlate(e); const ht = p ? hit(f, p) : null; if (!ht) return;
      e.preventDefault(); e.stopPropagation();
      save(f, null, `punkt ${ht.p.id} usunięty`, ht.p.id);
    }, true);
  }

  // ---- timeline: triangles of the band keys
  function laneEl() {
    let lane = $('timelineStageBand'); if (lane) return lane;
    const keys = $('timelineKeys'); if (!keys) return null;
    lane = H.el('<div class="timeline-zones" id="timelineStageBand" title="Klucze pasa etapu (trójkąty): punkty pasa i – w C1 – suwaki pasa; klik = skok, PPM = usuń klucze pasa tej klatki"></div>');
    keys.parentNode.insertBefore(lane, keys);
    return lane;
  }
  function renderLane() {
    const lane = laneEl(); const v = V(); if (!lane || !v) return;
    lane.innerHTML = '';
    const ks = on() ? allKeys() : [];
    lane.style.display = ks.length ? 'block' : 'none';
    const range = Math.max(1, v.lastFrame - v.firstFrame);
    for (const { f, of } of window.MD_HELD && !isC3d() ? window.MD_HELD.marks(ks) : ks.map((x) => ({ f: x, of: x }))) {
      const m = document.createElement('div');
      m.className = `band-key ${f === v.currentFrame ? 'cur' : ''}`;
      m.style.left = `${100 * (f - v.firstFrame) / range}%`;
      const sv = sliderKeys()[String(of)]; const hp = pointKeys().includes(of);
      if (sv && !hp) m.classList.add('slider');
      m.title = `Klucz pasa F${f}${sv ? ` · suwaki: ${Object.entries(sv).map(([n, x]) => `${(sk().names || {})[n] || n} ${x}`).join(', ')}` : ''}${hp ? ' · punkty pasa' : ''} · klik = skok · ${isC3d() ? 'PPM = usuń klucz pasa' : 'PPM = kopiuj / wklej / usuń · Ctrl+C / Ctrl+V'}`;
      m.addEventListener('click', (e) => { e.stopPropagation(); v.goToFrame(f); });
      m.addEventListener('contextmenu', (e) => { e.preventDefault(); e.stopPropagation(); if (H.keyMenu && !isC3d()) H.keyMenu(m, f, () => deleteKeyAt(f), 'band'); else { v.goToFrame(f); deleteKeyAt(f); } });
      if (!isC3d() && H.clipFrame && f === H.clipFrame() && H.S.keyClip.kind === 'band' && H.S.keyClip.owner === owner()) m.classList.add('clip-src');
      lane.appendChild(m);
    }
    // the band keys of a frame arrive asynchronously (load): 🔑✕ / Delete must follow them (user report 2026-10-26: the key of
    // F40 could not be deleted – the button was computed before the points were loaded and stayed disabled)
    if (H && H.updateDelKey) H.updateDelKey();
  }
  function info() {
    const el = $(`${PFX()}BandInfo`); if (!el || !on()) return;
    const f = V().currentFrame; const n = pts(f).length;
    if (isC3d()) {
      if (B.tracking) { el.textContent = '⏳ śledzę punkty (CoTracker3) – na razie położenie z najbliższego klucza'; return; }
      el.textContent = tool() === 'band_add' ? (isC1() ? 'klik przy obrysie obiektu = nowy punkt; żółty wąs = łata dalej na zewnątrz, niebieski = łata wcięta w obiekt (Esc = koniec)' : 'klik przy krawędzi łaty = nowy punkt; żółty wąs = jak daleko łata sięga (Esc = koniec)')
        : tool() === 'band_remove' ? 'klik na punkt = usuń punkt (Esc = koniec)'
          : (n ? `${n} ${tr(n === 1 ? 'punkt' : 'pkt')} · klucze: ${allKeys().map((k) => 'F' + k).join(' ')} · PPM na punkcie = usuń`
            : isC1() ? 'brak punktów – pas o stałej szerokości z suwaka „Pas na zewnątrz”' : 'brak punktów – łata sięga na zewnątrz o „Wtopienie” wszędzie');
      const c = $(`${PFX()}BandClear`); if (c) { c.style.display = n ? '' : 'none'; c.disabled = !hasKeyAt(f); }
      return;
    }
    // edge palettes (user request 2026-12-06): no per-frame text and no button appearing / vanishing – the palette kept
    // changing its height while scrubbing; the points / keys are on the timeline (triangles), the tools say how to use them
    el.textContent = ''; el.hidden = true;
    const clr = $(`${PFX()}BandClear`);
    if (clr) { clr.style.display = ''; clr.disabled = !hasKeyAt(f); }
  }
  function onFrame() { if (on()) { if (!st(V().currentFrame)) load(V().currentFrame); renderLane(); info(); } else renderLane(); }
  function reset() { B.data = {}; B.keyset = null; B.lines = {}; B.lastLines = {}; B.undo = []; B.live = null; B.drag = null; renderLane(); }

  // „⇪ Export” of a band palette (user request 2026-11-23, like Final Touch): the band of the current stage over the
  // work area as a Nuke Roto (clipboard / .nk) or After Effects masks (.jsx) – api/band_export.py
  // + the C1 „Pas łaty” of Cleanup (api/inpaint_band.py, the cleaned thing's own band)
  const EXPORTABLE = (s) => !!s && (['matanyone', 'videomama', 'ltx', 'c1'].includes(s) || s.startsWith('zone:'));
  function exportMenu(btn) {
    const stage = STAGE_OF();
    const c1 = stage === 'c1';
    const off = !EXPORTABLE(stage) ? 'eksport pasa: tylko silniki krawędzi obiektu i pas łaty C1' : (!c1 && !obj()) ? 'brak wybranego obiektu' : '';
    const get = (fmt, what = 'band') => () => H.api('POST', c1 ? `/api/cleanup/band/export?fmt=${fmt}&what=${what}`
      : `/api/object/${encodeURIComponent(obj())}/stage_band/${encodeURIComponent(stage)}/export?fmt=${fmt}&what=${what}`);
    // + the band's tracker (2026-11-23): the band points (CoTracker3) + the mask centre – Nuke Tracker4 / After Effects nulls
    const trk = { what: c1 ? 'Tracker pasa łaty' : `Tracker pasa (${stage || '–'})`, aeAs: 'nulle (punkty pasa + środek maski)',
                  get: get('nk', 'tracker'), getAe: get('jsx', 'tracker') };
    window.UI.exportMenu(btn, { what: c1 ? 'Pas łaty' : `Pas (${stage || '–'})`, off, status: (t, k) => H.status(t, k), get: get('nk'), getAe: get('jsx'),
                                more: [trk] });
  }
  document.addEventListener('click', (e) => {
    const b = e.target && e.target.closest && e.target.closest('[data-bandexp]');
    if (b && H) { e.preventDefault(); exportMenu(b); }
  });
  function init(hooks) {
    H = hooks;
    wire(V().canvas);
    window.addEventListener('md-frame', onFrame);
    window.MD_BANDPTS.ready = true;
  }

  // ---- ONE band palette (user decision 2026-10-24): every band stage (3 / 4 / 7; the stage-5 zone keeps its own
  // rows with the same ranges) shows the same four sliders in the same order, range and wording; a stage keeps only
  // its element ids and its model name. `slider(kind, model)` = the attribute strings for the stage's own <input id=…>
  const SLIDER_ORDER = ['out', 'in', 'feather', 'outFeather'];
  const SLIDERS = {
    out: [120, 400, 'Pas na zewnątrz', (m) => `Jak daleko poza krawędź maski bazowej sięga pas (zewnętrzna przerywana linia), w którym ${m} decyduje o alfie (kosmyki, rozmycie). Punkty pasa kształtują go wzdłuż obrysu, suwak skaluje cały pas – tak samo we wszystkich silnikach krawędzi. Suwak 0–120 px, w polu do 400`],
    in: [40, 200, 'Wcięcie w rdzeń', (m) => `Ile px w głąb maski bazowej oddajemy ${m} (wewnętrzna przerywana linia pasa); dalej w środku alfa = 1. Punkty pasa kształtują je wzdłuż obrysu – tak samo we wszystkich silnikach krawędzi. Suwak 0–40 px, w polu do 200`],
    feather: [40, 200, 'Wtopienie wcięcia', (m) => `Na ilu px od wewnętrznej krawędzi pasa rdzeń przechodzi w wynik ${m} (cieńsza przerywana linia); nie nachodzi na wtopienie krawędzi zewnętrznej. 0 = twarde przejście`],
    outFeather: [80, 200, 'Wtopienie krawędzi zewn.', (m) => `Na ilu px od ZEWNĘTRZNEJ krawędzi pasa wynik ${m} przechodzi w rdzeń (zwykle czerń) – cieńsza przerywana linia. Nie nachodzi na wtopienie wcięcia. 0 = twarde cięcie`],
  };
  function slider(kind, model) {
    const [smax, nmax, label, tip] = SLIDERS[kind];
    const rt = `${label} (px) – podgląd na żywo, zapis po puszczeniu`;
    const nt = `${label} (px) – wpisz i Enter`;
    return { label, title: tip(model),
             range: `type="range" min="0" max="${smax}" step="1" title="${rt}"`,
             num: `type="number" min="0" max="${nmax}" step="1" class="form-input edge-num" title="${nt}"` };
  }
  const setSliderKeys = (stage, o) => { SK[stage] = o; };
  window.MD_BANDPTS = { init, draw, drawLines, strokeLines, lineNote, onTool, toolOn: () => !!tool(), slider, SLIDER_ORDER, pointsAt: (f) => pts(f), watchMask12, onFrame, reset, dirty, undo, hasKeyAt, deleteKeyAt, copyFrom, copyKeyAt, pasteKeyAt, keyKinds: () => (isC3d() ? [] : ['band']), ownerOf: () => owner(), setLive,
                        keyedAt, setSliderKeys, setSliderKey, hasSliderKey,
                        renderLane, info, stage: STAGE_OF, renderMode, renderModeInto, exportMenu, ready: false };
})();
