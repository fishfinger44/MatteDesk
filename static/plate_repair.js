// MatteDesk – Copyright (C) 2026 Lech Gruszewski
// SPDX-License-Identifier: GPL-3.0-or-later
// static/plate_repair.js – UI v4 (docs/PLAN_UI_PROSTY.md section 2): „Naprawa plate'u” under each plate of the project
// dialog (#plateRepair-beauty | cleanplate | backlit | depth). One repair chain per plate on the server
// (engine/plate_chain.py, api/plate_chain.py): QA → `_fix` after the user's decisions → deflicker / denoise → align
// (clear plate only; backlit is never aligned) / camera 2D / proxy (beauty) / depth (DepthCrafter, only when no map).
// QA flags stop the chain at „czeka na decyzje QA” – „Przejrzyj →” opens the „Plate'y” view (static/stage0.js).
// Choices go to project.json (`plate_repair`); for a new project they are kept here and saved once it is open, then
// the chain starts in the background (one job with the progress window and „Przerwij” – the dialog can be closed).
(function () {
  const $ = (id) => document.getElementById(id);
  const V = () => window.viewer;
  const esc = (t) => window.UI.esc(t);
  const api = (m, u, b) => window.UI.api(m, u, b);
  const KINDS = ['beauty', 'cleanplate', 'backlit', 'depth'];
  const INPUT = { beauty: 'inputBeautyPlate', cleanplate: 'inputCleanPlate', backlit: 'inputBacklitPlate', depth: 'inputDepthPlate' };
  // keep in step with engine/plate_chain.DEFAULTS (tests/test_plate_chain.py::test_js_defaults_match_engine)
  const DEFAULTS = {
    beauty: { qa: true, proxy: true, deflicker: false, camera: false },
    cleanplate: { qa: true, denoise: false, deflicker: false, align: true },
    backlit: { qa: true, denoise: false, deflicker: false },
    depth: { compute: false },
  };
  // a project not open yet (the „Nowy…” dialog) starts with QA off – engine/plate_chain.NEW_PROJECT (user 2026-12-08)
  const NEW_PROJECT = { beauty: { qa: false }, cleanplate: { qa: false }, backlit: { qa: false } };
  // „🔧 Napraw” per plate (user 2026-12-14): repair is OFF by default – first look at the plate on its proxy, then repair
  // (here or later in the 🔧 Naprawa tab). Off = every repair step off; proxy / colour profile are not repair and stay.
  // A new project with a plate switched on opens in the 🔧 Naprawa view, otherwise in Cut-out with „＋ Nowy obiekt”.
  const REPAIR_OPTS = ['qa', 'denoise', 'deflicker', 'align', 'camera'];
  const want = {};       // kind -> true: „🔧 Napraw” switched on in the dialog (a project that is not open yet)
  let goRepair = null;   // the plate to open in the 🔧 Naprawa view once the new project is open
  const repairOff = (o) => { const r = { ...o }; REPAIR_OPTS.forEach((x) => { if (x in r) r[x] = false; }); return r; };
  const newOpts = (k) => {
    const o = { ...DEFAULTS[k], ...(NEW_PROJECT[k] || {}), ...(pending[k] || {}) };
    return k === 'depth' || want[k] ? o : repairOff(o);
  };
  const anyRepair = (o) => REPAIR_OPTS.some((x) => o && o[x]);
  function repairOn(k) {
    if (k === 'depth') return true;
    if (isOpenProject()) return !!(chain && chain.plates[k] && anyRepair(chain.plates[k].options));
    return !!want[k];
  }
  const OPT = {
    qa: ['Kontrola klatek', 'QA → _fix'],
    proxy: ['Proxy 1920 px', 'podgląd'],
    denoise: ['Odszumianie', ''],
    deflicker: ['Deflicker', ''],
    camera: ['Kamera 2D / stabilizacja', ''],
    align: ['Wyrównanie do beauty', 'mierzone po naprawie'],
    compute: ['Policz, jeśli puste', 'DepthCrafter, opcjonalny'],
  };
  const STEP_OF = { qa: ['qa', 'fix'], proxy: ['proxy'], denoise: ['clean'], deflicker: ['clean'], camera: ['camera'], align: ['align'], compute: ['depth'] };
  const STATE_TXT = { absent: '', off: 'nic nie wybrano', todo: 'do zrobienia', waiting: 'czeka na decyzje QA', blocked: 'brak modelu',
    review: 'do przejrzenia', done: 'gotowe', error: 'błąd' };

  let chain = null;      // GET /api/plate/chain (the dialog shows the open project)
  const pending = {};    // kind -> options (a project that is not open yet)
  let pendingDenoise = null;   // beauty „Odszumianie” = the plate-to-mask denoise (auto | on | off) of a new project
  let commit = null;     // choices to save once the project from the dialog is open (+ start the chain)
  let lastSig = '';

  // ---- (i) texts: the long descriptions of stage 0, unchanged in meaning
  function registerInfo() {
    const I = window.UI.infoText;
    I('pr.beauty', { title: "Naprawa plate'u – Beauty (X1)", html: `Z beauty wycinamy, więc naprawa idzie <b>raz, na początku</b>, a naprawiony plate jest używany wszędzie (zasada matte systemu).<br><br>
      <b>Kontrola klatek</b> sprawdza każdą klatkę: brak pliku / błąd odczytu / NaN, skok ekspozycji, skok obrazu (uszkodzona albo przesunięta klatka), duplikat. Oflagowane klatki wymagają <b>Twojej decyzji</b> (średnia sąsiadów / przepływ / wzmocnienie / zostaw) – łańcuch staje na „czeka na decyzje QA”, nic nie zgaduje. Po decyzjach zapis naprawionego plate'u <code>_fix</code> obok oryginału (oryginał nietknięty, project.json wskazuje wersję _fix).<br><br>
      <b>Odszumianie</b> = plate do maskowania (wejście SAM 3.1 / MatAnyone2) – modele dostają odszumiony obraz, RGB w eksporcie zawsze z oryginału. Zmiana = obiekty z rdzeniem do przeliczenia.<br>
      <b>Deflicker</b> = mapy jasności + Group do Nuke'a; plate do maskowania używa ich automatycznie.<br>
      <b>Kamera 2D</b> = ruch kamery (stabilizacja) – nieruchome tło przy QA mattów i strefach; opcjonalna.<br>
      <b>Proxy 1920 px</b> = szybki podgląd; brakujące klatki liczą się na żywo (wolniej).<br>
      <b>Profil koloru</b> = krzywa lin ↔ log plate'u (tylko krzywa, bez gamutu) dla trybu Log MergeMatte i eksportu .nk; auto = propozycja z typu źródła / colorspace manifestu / nagłówka EXR. Zapis w project.json, nie w manifeście.` });
    I('pr.cleanplate', { title: "Naprawa plate'u – Clear plate", html: `Z clear plate'u nic nie wycinamy – służy jako miarka krawędzi. Kolejność: kontrola klatek → <code>_fix</code> → odszumianie / deflicker → <b>wyrównanie do beauty</b>, mierzone na naprawionym plate'cie.<br><br>
      Motion control potrafi nie trzymać ruchu między przejazdami: pomiar tylko na statycznych obszarach (obiekty z rdzeniem są wykluczone), model od przesunięcia do dopasowania lokalnego (siatka → STMap w Nuke). Łańcuch tylko <b>mierzy</b> – zapis wyrównanej sekwencji <code>_align</code> to Twoja decyzja w widoku „Plate'y” (porównanie A/B, wipe, różnica, mapa reszty).<br><br>
      <b>Odszumianie</b> zapisuje pełne klatki EXR obok oryginału (<code>_deflicker_dn</code>) – przed startem zapytam o zgodę. <b>Deflicker</b> sam = mapy jasności + Group do Nuke'a (bez zapisu klatek).` });
    I('pr.backlit', { title: "Naprawa plate'u – Backlit (X2)", html: `Backlit to <b>ten sam przebieg kamery motion control</b> co beauty – z założenia 1:1, różnice to szum światła, nie przesunięcie. Dlatego <b>bez wyrównania</b> (decyzja użytkownika 2026-11-03 / 2026-11-10); pomiar tylko jawnym „zmierz mimo to” w widoku „Plate'y”.<br><br>
      Kontrola klatek → <code>_fix</code> → odszumianie / deflicker. Odszumianie zapisuje pełne klatki EXR obok oryginału – przed startem zapytam o zgodę.` });
    I('pr.depth', { title: 'Głębia', html: `Mapa głębi podpowiada kolejność obiektów (kto jest z przodu) i pomaga przy Czyszczeniu 3D. <b>Opcjonalna.</b><br><br>
      Masz gotową mapę – wskaż ją w polu wyżej i nic nie trzeba liczyć. Pole puste + „Policz, jeśli puste” = DepthCrafter w ComfyUI (po deflickerze beauty). Bez modelu opcja jest wyłączona – <b>Doktor → Zainstaluj DepthCrafter</b> (węzły ComfyUI-DepthCrafter-Nodes; model pobiera się sam przy pierwszym użyciu).` });
  }

  // ---- which project the dialog shows
  const norm = (p) => String(p || '').trim().replace(/\\/g, '/').replace(/\/+$/, '').replace(/\/matte_desk$/i, '').toLowerCase();
  function isOpenProject() {
    const v = V(); if (!v || !v.projectLoaded) return false;
    const w = $('workDirInput');
    return !!w && norm(w.value) === norm(v.currentWorkDir);
  }
  const plateValue = (k) => { const i = $(INPUT[k]); return i ? i.value.trim() : ''; };
  const dialogOpen = () => { const m = $('openProjectModal'); return !!m && m.style.display !== 'none' && m.getClientRects().length > 0; };   // offsetParent is null for the fixed backdrop
  function optsOf(k) {
    if (isOpenProject() && chain && chain.plates[k]) return chain.plates[k].options;
    return newOpts(k);
  }

  async function refresh() {
    if (isOpenProject()) {
      try { chain = await api('GET', '/api/plate/chain'); } catch (e) { chain = null; }
    } else chain = null;
    renderAll(true);
  }

  function stepPill(st) {
    if (!st || st.state === 'off') return '';
    const icon = { done: '✓', todo: '…', wait: '⏸', blocked: '🔒', review: '👁' }[st.state] || '';
    return `<span class="pr-step pr-step-${esc(st.state)}" title="${esc(st.label)}${st.note ? ` – ${esc(st.note)}` : ''}">${icon}${st.note ? ` ${esc(st.note)}` : ''}</span>`;
  }

  function optRow(k, o, on, steps, extra = '') {
    const [lab, hint] = OPT[o];
    const st = (STEP_OF[o] || []).map((id) => steps[id]).filter(Boolean);
    const shown = st.find((s) => s.state === 'wait') || st.find((s) => s.state !== 'done' && s.state !== 'off') || st[st.length - 1];
    const dis = o === 'compute' && steps.depth && steps.depth.state === 'blocked';
    return `<div class="pr-row"><label class="pr-opt" title="${esc(hint || lab)}"><input type="checkbox" data-k="${k}" data-o="${o}" ${on ? 'checked' : ''} ${dis ? 'disabled' : ''}> ${esc(lab)}${hint ? ` <span class="muted">(<span>${esc(hint)}</span>)</span>` : ''}</label>${extra}${on || o === 'compute' ? stepPill(shown) : ''}</div>`;
  }

  function render(k) {
    const box = $(`plateRepair-${k}`); if (!box) return;
    const val = plateValue(k);
    const show = k === 'depth' ? !!plateValue('beauty') : !!val;
    if (!show) { box.innerHTML = ''; box.style.display = 'none'; return; }
    box.style.display = '';
    const open = isOpenProject();
    const c = open && chain ? chain.plates[k] : null;
    const opts = optsOf(k);
    const steps = {}; ((c && c.steps) || []).forEach((s) => { steps[s.id] = s; });
    let state = c ? c.state : '';
    if (c && c.error) state = 'error';
    let rows = '';
    const on = repairOn(k);
    if (k !== 'depth' && !on) {
      rows = `<div class="pr-row pr-note">Wyłączona – najpierw obejrzyj plate na proxy po otwarciu projektu. Naprawę włączysz tu albo później w zakładce <b>🔧 Naprawa</b>.</div>`;
      if (k === 'beauty') rows += optRow(k, 'proxy', opts.proxy, steps) + profileRow(open) + window.MD_HELD.row(open);
    } else if (k === 'depth') {
      if (val) rows = `<div class="pr-row"><span class="pr-step pr-step-done">✓ gotowa mapa – używana, nic do liczenia</span></div>`;
      else {
        rows = optRow(k, 'compute', opts.compute, steps);
        if (steps.depth && steps.depth.state === 'blocked') rows += `<div class="pr-note">🔒 ${esc(steps.depth.note)} <button type="button" class="btn btn-ghost btn-xs pr-doctor">Doktor</button></div>`;
      }
    } else {
      rows += optRow(k, 'qa', opts.qa, steps);
      if (k === 'beauty') rows += denoiseRow(open);
      else rows += optRow(k, 'denoise', opts.denoise, steps);
      rows += optRow(k, 'deflicker', opts.deflicker, steps);
      if (k === 'cleanplate') rows += optRow(k, 'align', opts.align, steps);
      if (k === 'backlit') rows += `<div class="pr-row pr-note" title="Backlit = ten sam przebieg kamery co beauty – 1:1, bez wyrównania (pomiar tylko jawnym „zmierz mimo to” w widoku Plate'y)">↔ bez wyrównania – 1:1 z beauty</div>`;
      if (k === 'beauty') {
        rows += optRow(k, 'camera', opts.camera, steps);
        rows += optRow(k, 'proxy', opts.proxy, steps);
        rows += profileRow(open) + window.MD_HELD.row(open);
      }
    }
    const waitQa = steps.fix && steps.fix.state === 'wait';
    const canRun = open && c && c.state === 'todo' && !(chain && chain.running);
    const canReview = open && (k !== 'depth') && !!c && (steps.qa && steps.qa.state === 'done' || steps.align && ['review', 'done'].includes(steps.align.state));
    box.innerHTML = `<div class="pr-box" data-k="${k}">
      <div class="pr-head"><span class="pr-title">${k === 'depth' ? 'Głębia' : "Naprawa plate'u"}</span>${window.UI.infoBtn(`pr.${k}`, 'Co robi naprawa tego plate\'u')}
        ${k === 'depth' ? '' : `<button type="button" class="btn btn-xs pr-toggle ${on ? 'btn-primary' : 'btn-secondary'}" aria-pressed="${on}" title="${on ? 'Wyłącz naprawę tego plate\'u (kontrola klatek, odszumianie, deflicker, wyrównanie)' : 'Włącz naprawę tego plate\'u – nowy projekt otworzy się wtedy w zakładce 🔧 Naprawa'}">🔧 Napraw${on ? ' ✓' : ''}</button>`}
        ${state ? `<span class="pr-state pr-state-${esc(state)}">${esc(chain && chain.running && state === 'todo' ? 'liczy się…' : STATE_TXT[state] || state)}</span>` : (open ? '' : '<span class="pr-state pr-state-new" title="Wybory zapiszą się w project.json po „Otwórz projekt”; naprawa ruszy w tle">po otwarciu projektu</span>')}</div>
      <div class="pr-rows">${rows}</div>
      ${c && c.error ? `<div class="pr-err">⚠ ${esc(c.error)}</div>` : ''}
      ${waitQa ? `<div class="pr-note pr-wait">⏸ Łańcuch czeka na Twoje decyzje dla oflagowanych klatek – nic nie zgaduje.</div>` : ''}
      ${(canRun || canReview || waitQa) ? `<div class="pr-actions">
        ${canRun ? `<button type="button" class="btn btn-primary btn-sm pr-run" title="Uruchom naprawę tego plate'u w tle (okno postępu z „Przerwij”; okno projektu możesz zamknąć)">▶ Napraw</button>` : ''}
        ${(canReview || waitQa) ? `<button type="button" class="btn btn-secondary btn-sm pr-review" title="Widok „Plate'y” na głównym podglądzie: wykres QA i oflagowane klatki${k === 'cleanplate' ? ', porównanie z beauty, mapa reszty, zapis _align' : ''}">Przejrzyj →</button>` : ''}
      </div>` : ''}
    </div>`;
    wireBox(box, k);
  }

  // beauty „Odszumianie” = the project's plate-to-mask denoise (SPEC 4b): models get it, RGB stays the original
  function denoiseRow(open) {
    const d = open && chain ? chain.mask_plate_denoise : null;
    const val = d ? d.setting : (pendingDenoise || 'auto');
    const autoTxt = d ? `auto (→ ${d.auto_resolves_to === 'on' ? 'wł.' : 'wył.'})` : 'auto';
    const dis = d && !d.global_enabled;
    return `<div class="pr-row"><label class="pr-opt" title="Plate do maskowania (wejście SAM 3.1 / MatAnyone2): odszumiony obraz dla modeli, RGB w eksporcie zawsze z oryginału">Odszumianie <span class="muted">(plate do maskowania)</span>
      <select class="input-sm pr-denoise" ${dis ? 'disabled' : ''}><option value="auto">${esc(autoTxt)}</option><option value="on">wł.</option><option value="off">wył.</option></select></label>
      ${d ? `<span class="pr-step pr-step-done" title="${esc(d.reason || '')}">teraz: ${d.effective ? 'wł.' : 'wył.'}</span>` : ''}</div>`.replace(`<option value="${val}">`, `<option value="${val}" selected>`);
  }

  // colour profile of the plate (project.json color_profile); only for an open project (the proposal needs the plate)
  let profile = null;
  function profileRow(open) {
    if (!open) return `<div class="pr-row"><span class="pr-opt">Profil koloru</span><span class="muted">auto – propozycja po otwarciu projektu</span></div>`;
    if (!profile) return `<div class="pr-row"><span class="pr-opt">Profil koloru</span><span class="muted">…</span></div>`;
    return `<div class="pr-row"><label class="pr-opt" title="Krzywa lin ↔ log plate'u (MergeMatte „z profilu plate'u”, eksport .nk); auto = propozycja">Profil koloru
      <select class="input-sm pr-profile">${profile.options.map((o) => `<option value="${esc(o.id)}" ${o.id === profile.setting ? 'selected' : ''} title="${esc(o.note || '')}">${esc(o.label)}</option>`).join('')}</select></label>
      <span class="muted" title="${esc(profile.effective.reason || '')}">teraz: ${esc(profile.effective.label)}</span></div>`;
  }
  async function loadProfile() {
    if (!isOpenProject()) { profile = null; return; }
    try { profile = await api('GET', '/api/project/color_profile'); } catch (e) { profile = null; }
    render('beauty');
  }

  function wireBox(box, k) {
    const tg = box.querySelector('.pr-toggle');
    if (tg) tg.addEventListener('click', () => toggleRepair(k));
    box.querySelectorAll('input[data-o]').forEach((cb) => cb.addEventListener('change', () => setOpt(k, cb.dataset.o, cb.checked)));
    const dn = box.querySelector('.pr-denoise');
    if (dn) dn.addEventListener('change', () => setDenoise(dn.value));
    const pf = box.querySelector('.pr-profile');
    if (pf) pf.addEventListener('change', async () => {
      pf.disabled = true;
      try {
        profile = await api('PUT', '/api/project/color_profile', { color_profile: pf.value });
        window.dispatchEvent(new CustomEvent('md-color-profile', { detail: profile }));
        window.UI.toast(`Profil koloru plate'u: ${profile.effective.label}`, 4000);
      } catch (e) { window.UI.toast(`Profil koloru: ${e.message}`, 6000); }
      render('beauty');
    });
    if (k === 'beauty') window.MD_HELD.wireRow(box, isOpenProject());
    const run = box.querySelector('.pr-run');
    if (run) run.addEventListener('click', () => runChain([k]));
    const rv = box.querySelector('.pr-review');
    if (rv) rv.addEventListener('click', () => review(k));
    const doc = box.querySelector('.pr-doctor');
    if (doc) doc.addEventListener('click', () => { const b = $('openDoctorBtn'); if (b) b.click(); });
  }

  // the switch: a new project keeps it here (QA on, clear plate also aligned – the defaults of a repair); an open project
  // writes the options at once (off = every repair step off)
  async function toggleRepair(k) {
    const on = !repairOn(k);
    if (!isOpenProject()) {
      want[k] = on;
      if (on) pending[k] = { ...(pending[k] || {}), qa: true };
      render(k); updateOk();
      return;
    }
    const cur = (chain && chain.plates[k] && chain.plates[k].options) || DEFAULTS[k];
    const opts = on ? { qa: true, ...(k === 'cleanplate' ? { align: true } : {}) } : repairOff(Object.fromEntries(REPAIR_OPTS.filter((x) => x in cur).map((x) => [x, true])));
    try { chain = await api('PUT', '/api/plate/chain/options', { plate: k, options: opts }); } catch (e) { window.UI.toast(`Naprawa plate'u: ${e.message}`, 6000); }
    render(k);
  }
  // the dialog's button says where a new project lands (🔧 Naprawa when a plate has „🔧 Napraw” on, else Cut-out)
  function updateOk() {
    const ok = $('confirmOpenProjectBtn'); const v = V();
    if (!ok || !v || v.projectDialogMode !== 'new' || isOpenProject()) return;
    const t = KINDS.some((k) => k !== 'depth' && want[k] && plateValue(k)) ? 'Utwórz projekt → 🔧 Naprawa' : 'Utwórz projekt → ✂ Wycinanie';
    if (ok.textContent !== t) ok.textContent = t;
  }

  async function setOpt(k, o, on) {
    if (isOpenProject()) {
      try { chain = await api('PUT', '/api/plate/chain/options', { plate: k, options: { [o]: on } }); } catch (e) { window.UI.toast(`Naprawa plate'u: ${e.message}`, 6000); }
    } else pending[k] = { ...(pending[k] || {}), [o]: on };
    render(k);
  }
  async function setDenoise(v) {
    if (!isOpenProject()) { pendingDenoise = v; return; }
    try {
      const r = await api('PUT', '/api/project/mask_plate_denoise', { setting: v });
      window.UI.toast(`Odszumianie plate'u do maskowania: ${r.effective ? 'wł.' : 'wył.'}` +
        (r.stale_objects && r.stale_objects.length ? ` – do przeliczenia: ${r.stale_objects.join(', ')}` : ''), 6000);
      if (window.MD && window.MD.loadStages) window.MD.loadStages().catch(() => {});
    } catch (e) { window.UI.toast(`Odszumianie: ${e.message}`, 6000); }
    refresh();
  }

  function review(k) {
    const m = $('openProjectModal'); if (m) m.style.display = 'none';
    if (window.MD && window.MD.openPlatesView) window.MD.openPlatesView(k);
  }

  // one job „Naprawa plate'ów” (progress window with „Przerwij” – static/jobs.js); the dialog can be closed meanwhile
  async function runChain(plates) {
    let cur = chain;
    if (!cur) { try { cur = await api('GET', '/api/plate/chain'); } catch (e) { window.UI.toast(`Naprawa plate'ów: ${e.message}`, 6000); return; } }
    const st = cur.plates || {};
    const exr = (plates || KINDS).filter((k) => st[k] && st[k].writes_exr && st[k].state === 'todo');
    let confirm = false;
    if (exr.length) {
      confirm = await window.UI.dialog({ title: 'Zapisać pełne klatki EXR?', tone: 'info', ok: 'Zapisz i napraw', cancel: 'Anuluj',
        html: `Odszumianie (${exr.map(esc).join(', ')}) przebudowuje piksele – zapisze pełne klatki OpenEXR obok oryginału (folder <code>&lt;plate&gt;_deflicker_dn</code>, kodowanie jak źródło). Oryginał zostaje nietknięty.` });
      if (!confirm) return;
    }
    if (chain) chain.running = true;
    renderAll(true);
    api('POST', '/api/plate/chain/run', { plates: plates || null, confirm_exr: confirm })
      .then((r) => {
        const bad = Object.entries(r.results || {}).filter(([, x]) => x.state === 'error').map(([n, x]) => `${n}: ${x.error}`);
        const wait = Object.entries(r.plates || {}).filter(([, x]) => x.state === 'waiting').map(([n]) => n);
        window.UI.toast(bad.length ? `Naprawa plate'ów – błąd: ${bad.join(' · ')}` : wait.length ? `Naprawa plate'ów: czeka na decyzje QA (${wait.join(', ')}) – „Przejrzyj →”` : 'Naprawa plate\'ów: gotowe', 9000);
      })
      .catch((e) => window.UI.toast(`Naprawa plate'ów: ${e.message}`, 8000))
      .finally(async () => {
        await refresh();
        if (V() && V().projectLoaded) { try { await V().loadCurrentProject(); } catch (e) { /* project reload is best-effort */ } }
        window.dispatchEvent(new CustomEvent('md-plates-updated'));
      });
  }

  function renderAll(force) {
    const sig = KINDS.map(plateValue).join('|') + '|' + (isOpenProject() ? 'o' : 'n');
    if (!force && sig === lastSig) return;
    lastSig = sig;
    KINDS.forEach(render);
  }

  // ---- a new project: the dialog's choices are saved once it is open, then the chain starts (fresh project only)
  function snapshotCommit() {
    if (isOpenProject()) { commit = null; return; }
    const opts = {};
    KINDS.forEach((k) => { opts[k] = newOpts(k); });
    commit = { work: norm(($('workDirInput') || {}).value), opts, denoise: pendingDenoise, at: Date.now() };
    goRepair = KINDS.find((k) => k !== 'depth' && want[k] && plateValue(k)) || null;
    commit.repair = !!goRepair; held = null; released = false;
    const work = commit.work;
    window.MD_HELD.dialogCommit(() => norm((V() || {}).currentWorkDir) === work);
  }
  // A new project without repair (user request 2026-12-15): the first frame is rendered on demand, then „＋ Nowy obiekt”,
  // then SAM 3.1 on it – only after that the rest of the proxies, in the background (POST /api/project/proxy_background:
  // no job, nothing locked), and the depth map if chosen. `held` = waits for releaseProxies() (static/objects.js: the
  // palette closed / SAM 3.1 done; static/project_menu.js: no palette opened).
  let held = null, released = false;
  function releaseProxies() {
    released = true;
    if (!held) return;
    const h = held; held = null;
    if (norm((V() || {}).currentWorkDir) !== h.work) return;   // another project meanwhile
    if (h.proxy) api('POST', '/api/project/proxy_background?plate=beauty').catch((e) => window.UI.toast(`Proxy w tle: ${e.message}`, 6000));
    if (h.rest.length) runChain(h.rest);
  }
  async function applyCommit() {
    const c = commit; if (!c) return;
    const v = V();
    if (!v || norm(v.currentWorkDir) !== c.work || Date.now() - c.at > 10 * 60 * 1000) { commit = null; return; }
    commit = null;
    for (const k of KINDS) {
      try { await api('PUT', '/api/plate/chain/options', { plate: k, options: c.opts[k] }); } catch (e) { /* refused option: keep defaults */ }
    }
    if (c.denoise) { try { await api('PUT', '/api/project/mask_plate_denoise', { setting: c.denoise }); } catch (e) { /* global switch off */ } }
    Object.keys(pending).forEach((k) => delete pending[k]); pendingDenoise = null;
    try { chain = await api('GET', '/api/plate/chain'); } catch (e) { return; }
    let info = null;
    try { info = await api('GET', '/api/project/stages'); } catch (e) { info = null; }
    // only a fresh project (no objects yet) starts by itself; an existing one waits for „▶ Napraw”
    if (!info || info.objects !== 0) return;
    const todo = KINDS.filter((k) => chain.plates[k] && chain.plates[k].state === 'todo');
    if (!todo.length) return;
    if (c.repair) { runChain(null); return; }
    const proxy = todo.includes('beauty') && chain.plates.beauty.next === 'proxy';
    held = { work: c.work, proxy, rest: todo.filter((k) => !(proxy && k === 'beauty')) };
    if (released) releaseProxies();
  }

  function wire() {
    registerInfo();
    KINDS.forEach((k) => {
      const i = $(INPUT[k]); if (!i) return;
      ['input', 'change'].forEach((ev) => i.addEventListener(ev, () => renderAll(false)));
    });
    const w = $('workDirInput');
    if (w) ['input', 'change'].forEach((ev) => w.addEventListener(ev, () => { setTimeout(refresh, 300); }));
    const ok = $('confirmOpenProjectBtn');
    if (ok) ok.addEventListener('click', snapshotCommit, true);   // capture: before app.js opens the project
    // fields filled by app.js (manifest found, „Plate'y…”) fire no events: watch them while the dialog is open
    let wasOpen = false;
    setInterval(() => {
      const on = dialogOpen();
      if (on && !wasOpen) {
        if (!isOpenProject()) KINDS.forEach((k) => { delete want[k]; });   // every new dialog starts with repair off
        window.MD_HELD.dialogOpened();
        refresh(); loadProfile();
      }
      wasOpen = on;
      if (on) { renderAll(false); updateOk(); }
    }, 700);
    setInterval(() => { if (dialogOpen() && chain && chain.running) refresh(); }, 2500);
    window.addEventListener('md-project', () => { applyCommit().finally(() => { refresh(); loadProfile(); }); });
    window.addEventListener('md-held', () => { if (dialogOpen() && isOpenProject()) render('beauty'); });
    window.addEventListener('matte-job-finished', () => { if (dialogOpen()) refresh(); });
    window.addEventListener('md-plates-updated', () => { if (dialogOpen()) refresh(); });
  }

  // takeGoRepair(): the plate whose „🔧 Napraw” was on when the new project was created (once; static/project_menu.js)
  window.MD_PLATE_REPAIR = { refresh, run: runChain, releaseProxies, status: () => chain, DEFAULTS,
    takeGoRepair: () => { const k = goRepair; goRepair = null; return k; } };
  window.addEventListener('DOMContentLoaded', wire);
})();
