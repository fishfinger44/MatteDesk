// MatteDesk – Copyright (C) 2026 Lech Gruszewski
// SPDX-License-Identifier: GPL-3.0-or-later
// static/objects.js – stage bar + object stages (layout of the user decision 2026-10-15): 1 SAM3 → 2 CoTracker (brush
// corrections, static/brush.js) → 3 MatAnyone → 4 VideoMaMa (2026-10-16) → 5 ViTMatte (static/zones.js) → 6 Eksperymenty
// → 7 LTX Alpha-Gen (2026-10-16, out of the experiments' edge modes) → 8 Final Touch (2026-10-22, hand corrections,
// static/finaltouch.js) → 9 Eksport; keys lane on
// the timeline, overlays of the view tabs (Rdzeń / Alpha / Comp) on the main canvas. Stage 0 (Plate'y) lives in stage0.js.
// Stage numbers are never written by hand: STAGES (order = number) and ST.<key> – reorder STAGES to reorder the bar.
// Rules: only the tools of the current stage are visible; any earlier stage can be reopened; a later stage opens only
// when the backend (engine/stages.py, `steps`) says it is not locked. Stage 1: the points of a frame ARE its key.
(function () {
  // ------------------------------------------------------------------------------------------------ stages model
  // key = name in code (ST.key), id = engine/stages.py step id; desc = what it does / what it is best for (panel top)
  const STAGES = [
    { key: 'PLATES', id: 'plates', phase: null, label: "Plate'y", hint: "Plate'y ujęcia, zgodność clear plate / backlit z beauty, czyszczenie, kamera, głębia" },
    { key: 'SAM3', id: 'sam3', phase: 'select', label: 'SAM 3.1', hint: 'Wskaż obiekt (punkty / prompt), „▶▶ Przelicz nieaktualne” = maska w każdej klatce; poprawiaj klucze SAM 3.1 i przeliczaj',
      desc: '<b>Co robi:</b> SAM 3.1 znajduje obiekt z punktów / promptu w klatkach kluczowych i propaguje maskę (rdzeń, ostra krawędź) na całe ujęcie; kadry pod obiekt liczą się same. <b>Najlepsze do:</b> wyznaczenia CO jest obiektem – sylwetka, części, zasłonięcia. Złą klatkę poprawiasz tu kluczem SAM 3.1 (punkty, Korekta + / −, pędzel klucza).' },
    { key: 'BRUSH', id: 'cotracker', phase: 'select', label: 'CoTracker3', hint: 'Pędzel poprawek maski (dodaj / usuń) w klatkach kluczowych, propagowany punktami CoTracker3',
      desc: '<b>Co robi:</b> poprawki maski pędzlem (dodaj / usuń) w kilku klatkach – CoTracker3 przenosi je punktami na resztę ujęcia (bez SAM 3.1). Rdzeń + poprawki = rdzeń SAM 3.1 ± poprawki. <b>Najlepsze do:</b> stałych błędów SAM 3.1, których kluczami nie da się dobić (cienki fragment, dziura, wyciek na tło), na obiektach, które się przesuwają / odkształcają. Etap opcjonalny; zmiany SAM 3.1 = powrót do „Rdzeń”.' },
    { key: 'MATANYONE', id: 'matanyone', phase: 'edge', label: 'MatAnyone2', hint: 'Miękka krawędź MatAnyone2 z rdzenia + poprawek (bez stref ViTMatte)',
      desc: '<b>Co robi:</b> MatAnyone2 liczy miękką krawędź alfy w paśmie wokół rdzenia + poprawek (rdzeń SAM 3.1 + poprawki pędzlem), w czasie, bez stref ViTMatte – to wersja bazowa. Obiekt połączony z częściami (warstwy) liczy się raz jako całość ze szwem; części dostają swój udział w eksporcie. <b>Najlepsze do:</b> naturalnej krawędzi postaci i obiektów (rozmycie ruchu, nieostrość, miękkie kontury); MatAnyone2 nie dodaje ani nie usuwa większych fragmentów – tylko krawędź.' },
    { key: 'VIDEOMAMA', id: 'videomama', phase: 'edge', label: 'VideoMaMa', hint: 'VideoMaMa: kosmyki włosów i detal krawędzi z rdzenia + poprawek, nałożone na bazę (rdzeń + poprawki albo wynik MatAnyone2)',
      desc: '<b>Co robi:</b> model VideoMaMa (na priorze Stable Video Diffusion) liczy alfę całego obiektu z obrazu i rdzenia + poprawek, w paczkach klatek z przenikaniem. Wynik nakłada się na bazę: rdzeń + poprawki (domyślnie – VideoMaMa robi wtedy całą krawędź) albo wynik MatAnyone2 (twarda krawędź MatAnyone2 zostaje w pasie ochrony); dalej niż „zasięg” od krawędzi bazy nic nie dochodzi (wysepki w tle odcięte). Suwaki działają na żywo w podglądzie, bez liczenia modelu; „👁 Podgląd klatek” i „▶ Policz” biorą ich bieżące wartości. <b>Najlepsze do:</b> włosów, kosmyków, futra – pojedyncze odstające włosy, których MatAnyone2 nie rozdziela. Wynik może być bazą ViTMatte i źródłem eksportu.' },
    { key: 'VITMATTE', id: 'vitmatte', phase: 'edge', label: 'ViTMatte', hint: 'Strefy ViTMatte (malowany pas / cały obrys) na wyniku MatAnyone2',
      desc: '<b>Co robi:</b> ViTMatte liczy półprzezroczystą alfę tylko w strefie – pasie wokół całego obrysu, który jedzie za obiektem; grubość pasa ustawiasz punktami pasa (wąsy: na zewnątrz / do środka, 0 = przerwa, np. skóra); wynik nakłada się na bazę do wyboru: wersję MatAnyone2 albo rdzeń + poprawki (wtedy działa zaraz po nich). Grupę (obiekt + części) liczy obiekt główny jako całość ze szwem. Porównanie A / B / różnica – niżej. <b>Najlepsze do:</b> włosów, futra, kosmyków, dymu, włókien – detali, których MatAnyone2 nie rozdziela od tła. <b>Silnik</b> (strzałka ▾ przy etapie, gdy zainstalowane są oba): ViTMatte – tylko niekomercyjnie; BiRefNet_HR-matting / Lucida – wagi MIT, także komercyjnie.' },
    { key: 'EXPERIMENTS', id: 'final', phase: 'edge', label: 'Eksperymenty', hint: 'Tryby krawędzi, strefy progowe, poprawka krawędzi, wersje, QA, mapa migotania',
      desc: '<b>Co robi:</b> najpierw wybierasz <b>maskę bazową</b> (wynik MatAnyone2 / ViTMatte / LTX-2.5, rdzeń + poprawki albo dowolna wersja); QA i propozycje poprawki krawędzi liczą się na niej, a „Przelicz z tej bazy” robi z niej nową wersję (silnik krawędzi MatAnyone2 / backlit / twarda, strefy progowe „Zaawansowane”, opcjonalnie poprawka krawędzi bazy) z zapisanym pochodzeniem. <b>Najlepsze do:</b> eksperymentów – np. wynik ViTMatte jeszcze raz przez MatAnyone2, backlit, obiekty sztywne, garbage matte progiem.' },
    { key: 'LTX', id: 'ltx', phase: 'edge', label: 'LTX-2.5', hint: 'LTX-2.5 Alpha-Gen: generatywna alfa z samego obrazu, prowadzona rdzeniem + poprawkami (inne obiekty zamalowane)',
      desc: '<b>Co robi:</b> model LTX-2.5 (22B) z IC-LoRA Alpha-Gen sam generuje alfę z kadru obrazu – bez maski i promptu; model sam wybiera pierwszy plan, a rdzeń + poprawki przycina wynik do regionu obiektu („Izoluj” zamalowuje inne obiekty stojące OBOK). Paczki 8k+1 klatek z przenikaniem. <b>Najlepsze do:</b> półprzezroczystych i cienkich rzeczy – włosy pod światło, dym, tkaniny, rozmycie ruchu – gdy MatAnyone2 / ViTMatte gubią detal. Generatywny: sprawdź wynik (A / B z wersją MatAnyone2). Wymaga modeli LTX-2.5 (~40 GB, Doktor).' },
    { key: 'FINAL_TOUCH', id: 'final_touch', phase: 'fix', label: 'Final Touch', hint: 'Ręczne poprawki alfy pędzlem, klatka po klatce, na wybranej wersji – przed eksportem',
      desc: '<b>Co robi:</b> ręczne, poklatkowe poprawki alfy pędzlem bitmapowym (Dodaj = biel, Usuń = czerń, Zmaż = powrót do bazy; miękkość wg twardości) na <b>bazie</b> – dowolnej policzonej wersji (domyślnie wynik ostatniego etapu). Korekty są warstwą obiektu: zmiana bazy w każdej chwili, korekty zostają. Eksport domyślnie bierze bazę + korekty. Bez śledzenia – każda klatka osobno. <b>Najlepsze do:</b> ostatnich poprawek, które dziś robisz poza programem – pojedyncze złe klatki, palce, kosmyki, dziury, wycieki.' },
    { key: 'ROTO', id: 'roto', phase: 'fix', label: 'Roto (beta)', hint: 'Gotowa maska zamieniona na krzywe Béziera – poprawki w kilku klatkach kluczowych',
      desc: '<b>Co robi:</b> zamienia gotową maskę na kształty z krzywych: mało punktów, te same przez całe ujęcie. Ruch bierze z maski, a Ty poprawiasz kształt tylko w klatkach kluczowych – między nimi poprawka przechodzi płynnie. <b>Najlepsze do:</b> krawędzi, która pełza albo miga, i do poprawek przez wiele klatek bez malowania każdej z nich. Etap opcjonalny; miękkie krawędzie i włosy zostają z maski tam, gdzie nic nie poprawiasz.' },
    { key: 'EXPORT', id: 'export', phase: 'export', label: 'Eksport', hint: 'Maski do Nuke’a (EXR / PNG / multi-EXR) z wybranego źródła, biblioteka, kolejka',
      desc: '<b>Co robi:</b> zapisuje SAMĄ alfę (nigdy RGB) pełnych klatek do Nuke’a z wybranego źródła: rdzeń + poprawki, MatAnyone2, VideoMaMa, ViTMatte, wersja z listy, LTX-2.5 albo Final Touch (baza + ręczne korekty – domyślne, gdy obiekt ma korekty); każda maska cała, dokładnie jak w podglądzie; grupa 🔗 = jedna warstwa (wynik całości, Final Touch albo złożenie członków); eksport = wybrany obiekt albo grupa (grupa: opcjonalnie + osobno jej włączeni członkowie). <b>Dostępny</b> od razu po rdzeniu.' },
  ];
  STAGES.forEach((s, i) => { s.n = i; s.d = i; });
  const ST = Object.fromEntries(STAGES.map((s) => [s.key, s.n]));   // ST.SAM3, ST.BRUSH, … – never literal numbers
  // a stage named in UI text (user decision 2026-12-05: no stage numbers in the UI) – engine / tab name
  const STN_NAME = { PLATES: "Plate'y", SAM3: '„Rdzeń”', BRUSH: '„Poprawki rdzenia”', MATANYONE: 'MatAnyone2', VIDEOMAMA: 'VideoMaMa',
    VITMATTE: 'ViTMatte', EXPERIMENTS: 'Eksperymenty', LTX: 'LTX-2.5', FINAL_TOUCH: 'Final Touch', ROTO: 'Roto', EXPORT: '„Eksport”' };
  const STN = (n) => { const s = STAGES.find((x) => x.n === n); return s ? STN_NAME[s.key] || s.label : String(n); };
  window.MD_STN = STN;
  const S = {
    objects: [], obj: null, stage: ST.SAM3, info: null, view: 'none',
    overlay: {}, compCache: {}, preview: {}, points: {}, ptsUndo: {}, ptsRedo: {}, pointsBusy: {}, pointsDirty: {}, pointsFailed: {}, ptsObj: null, ptsStash: {},
    tool: 'none', radius: 12, strokes: {}, poly: null, polys: {}, drawing: null, keys: [], qa: null, crops: null,
    bg: 0, pickColor: '#00b140', auxMode: false, lastObjStage: ST.SAM3, clickStart: null,
    penSeen: false, penPressure: false, penGamma: 1.0, hover: null, resizing: null,
  };
  const $ = (id) => document.getElementById(id);
  const el = (html) => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstChild; };
  const V = () => window.viewer;
  const esc = (t) => String(t ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

  const api = window.UI.api;
  const toast = (t, ms) => window.UI.toast(t, ms);
  function status(t, kind) {
    const box = $(S.stage === ST.SAM3 ? 'st1Status2' : `st${S.stage}Status`);   // st1Status = the object line
    if (box) { box.textContent = t; box.className = `stage-status ${kind || ''}`; }
  }

  // stage bar states (user request 2026-10-16: computed / not computed / needs updating must be obvious at a glance)
  const ICON = { done: '✔', stale: '↻', todo: '○', locked: '○', info: '·' };
  const STATE_WORD = { done: 'policzone', stale: 'do przeliczenia', todo: 'jeszcze nie policzone', locked: 'niedostępne' };
  const PANES = {};        // n -> { el, show(), hide() }
  // fine-grained stage (detect / crops / core / cotracker / matanyone / vitmatte / final / export) or a bar step (sam3 …)
  const stageState = (id) => (S.info && ((S.info.stages || []).find((s) => s.id === id) || (S.info.steps || []).find((s) => s.id === id)))
    || { state: 'locked', why: '' };
  const stepState = (st) => (S.info && (S.info.steps || []).find((s) => s.id === st.id)) || { state: 'locked', why: '' };
  const stageOfId = (id) => {   // bar stage showing the fine-grained stage `id` (e.g. "core" -> SAM3)
    const step = S.info && (S.info.steps || []).find((s) => s.id === id || s.stage === id);
    return STAGES.find((x) => x.id === (step ? step.id : id)) || STAGES[ST.SAM3];
  };
  // stages with the left draw tools; stage 5 only while zones.js allows drawing a zone area (off since 2026-10-21)
  const drawStage = () => [ST.SAM3, ST.BRUSH, ST.EXPERIMENTS, ST.FINAL_TOUCH].includes(S.stage)
    || (S.stage === ST.VITMATTE && !!(window.MD_ZONES && window.MD_ZONES.drawTools));
  // stage 5 without the drawing tools: the rail holds the band point tools (user decision 2026-10-22)
  const BAND_STAGES = () => [ST.MATANYONE, ST.VIDEOMAMA, ST.LTX];   // stage bands with points (static/bandpoints.js)
  const bandStage = () => (S.stage === ST.VITMATTE && !!(window.MD_ZONES && window.MD_ZONES.ready && !window.MD_ZONES.drawTools))
    || (BAND_STAGES().includes(S.stage) && !!(window.MD_BANDPTS && window.MD_BANDPTS.ready));   // one band system (2026-10-22)
  const bandMod = () => (BAND_STAGES().includes(S.stage) ? window.MD_BANDPTS : window.MD_ZONES);
  const versionStage = () => [ST.MATANYONE, ST.VIDEOMAMA, ST.VITMATTE, ST.EXPERIMENTS, ST.LTX].includes(S.stage);    // stages showing versions (B, viewRun)

  // stage 5 engine (user decision 2026-10-21): ViTMatte by default; BiRefNet when only it is installed; an arrow menu
  // in the stage bar when both are (GET stages: edge_engines / edge_engine, PUT /api/object/{o}/edge_engine)
  const EDGE_ENGINE_LABEL = { vitmatte: 'ViTMatte', birefnet: 'BiRefNet' };
  const edgeEngine = () => (S.info && S.info.edge_engine) || 'vitmatte';
  const bothEdgeEngines = () => !!(S.info && S.info.edge_engines && S.info.edge_engines.vitmatte && S.info.edge_engines.birefnet);
  const stageLabel = (st) => (st.n === ST.VITMATTE && S.obj ? EDGE_ENGINE_LABEL[edgeEngine()] : st.label);
  // tab names of the Zaznacz phase say WHAT the step does (user 2026-12-05: model names mean nothing to a newcomer);
  // the model's full name stays as a small grey suffix. Edge engines keep their names (they are the choice itself).
  const TAB_NAME = { SAM3: 'Rdzeń', BRUSH: 'Poprawki rdzenia' };
  const tabLabel = (st) => TAB_NAME[st.key] || stageLabel(st);
  function openEdgeEngineMenu(anchor) {
    document.querySelectorAll('.stage-engine-menu').forEach((m) => m.remove());
    const cur = edgeEngine();
    const menu = el(`<div class="stage-engine-menu">
      ${[['vitmatte', 'ViTMatte', 'tylko niekomercyjnie'], ['birefnet', 'BiRefNet', 'wagi MIT, komercyjnie']].map(([k, l, lic]) =>
        `<button type="button" data-e="${k}" class="${k === cur ? 'active' : ''}">${k === cur ? '✔ ' : ''}${l} <span class="muted">– ${lic}</span></button>`).join('')}
    </div>`);
    const r = anchor.getBoundingClientRect();
    menu.style.left = `${Math.round(r.left)}px`;
    menu.style.top = `${Math.round(r.bottom + 4)}px`;
    document.body.appendChild(menu);
    const close = (e) => { if (!menu.contains(e.target)) { menu.remove(); document.removeEventListener('mousedown', close, true); } };
    setTimeout(() => document.addEventListener('mousedown', close, true), 0);
    menu.querySelectorAll('button').forEach((b) => b.addEventListener('click', async () => {
      menu.remove(); document.removeEventListener('mousedown', close, true);
      if (b.dataset.e === cur) return;
      try {
        const d = await api('PUT', `/api/object/${S.obj}/edge_engine`, { engine: b.dataset.e });
        S.vmPick = null;   // the viewer follows the new stage engine (HUD ⇄ picks the other one)
        toast(`Silnik stref ViTMatte: ${EDGE_ENGINE_LABEL[d.edge_engine]}${d.zones_changed.length ? ` – strefy do przeliczenia: ${d.zones_changed.join(', ')}` : ''}`, 5000);
        await loadStages();
        if (window.MD_ZONES && window.MD_ZONES.ready) await window.MD_ZONES.reload();
      } catch (e) { toast(`Nie udało się zmienić silnika: ${e.message || e}`, 6000); }
    }));
  }

  // ------------------------------------------------------------------------------------------------ phases (UI v4)
  // The bar shows 4 phases (docs/PLAN_UI_PROSTY.md p. 3, user decision 2026-12-04); under it #stageTabs = the stages of
  // the current phase (one stage → no tab row). STAGES order / ST.* / NEEDS / stage_runs / the model gate stay as they
  // were – a phase is only a view of its stages (field `phase`). PLATES has no phase (entry = MD.openPlatesView()).
  const PHASES = [
    { id: 'select', label: 'Zaznacz', title: 'Co jest obiektem: maska SAM 3.1 + poprawki pędzlem (CoTracker3) = rdzeń + poprawki' },
    { id: 'edge', label: 'Krawędź', alt: true, title: 'Miękka krawędź na rdzeniu + poprawkach: MatAnyone2, VideoMaMa, ViTMatte, LTX-2.5 (silniki do wyboru)' },
    { id: 'fix', label: 'Poprawki', title: 'Final Touch – ręczne poprawki alfy klatka po klatce; Roto – maska jako krzywe, poprawiane w klatkach kluczowych' },
    { id: 'export', label: 'Eksport', title: 'Sama alfa do Nuke’a z wybranego źródła' },
  ];
  PHASES.forEach((p, i) => { p.d = i + 1; });
  // Eksperymenty: switched off by `feature_experiments` (default false, GET /api/version → features.experiments); its code
  // stays and versions made earlier stay usable as export sources / bases
  const expOn = () => !!(S.features && S.features.experiments === true);
  // texts that name the Eksperymenty stage: only while it is visible (versions made there stay listed / usable)
  const expRef = () => (expOn() ? `` : '');
  const orFinal = () => (expOn() ? ` albo „Przelicz finalnie”` : '');
  const stageHidden = (n) => n === ST.PLATES || (n === ST.EXPERIMENTS && !expOn());
  const phaseOf = (n) => PHASES.find((p) => p.id === (STAGES[n] || {}).phase) || null;
  const phaseStages = (p) => STAGES.filter((st) => st.phase === p.id && !stageHidden(st.n));
  const curIsGroup = () => !!(S.obj && isGroup(objByName(S.obj)));
  // the stage really shown for a wish: a hidden stage (Eksperymenty off) → Zaznacz; a group → no stages 1 + 2 (409)
  function usableStage(n) {
    if (n === ST.PLATES) return n;
    if (stageHidden(n)) n = ST.SAM3;
    if (curIsGroup() && STAGES[n].phase === 'select') n = ST.MATANYONE;
    return n;
  }
  // the next stage the „Dalej” buttons lead to (hidden stages skipped)
  function nextVisible(n) {
    for (let k = n + 1; k < STAGES.length; k++) if (!stageHidden(k)) return STAGES[k];
    return null;
  }
  const GROUP_WHY = 'Grupa = złożenie członków („Do grupy z:”) – nie ma własnych etapów SAM 3.1 / CoTracker3; zaznaczenie i poprawki pędzlem robi się na członkach.';
  // one stage's state in the bar / tabs: {state, why, model}
  function barState(st) {
    if (!S.obj) return st.n === ST.SAM3 ? { state: 'todo', why: 'Dodaj albo wybierz obiekt' } : { state: 'locked', why: 'Najpierw dodaj / wybierz obiekt' };
    if (curIsGroup() && st.phase === 'select') return { state: 'locked', why: GROUP_WHY, group: true };
    const x = stepState(st);
    let state = x.state, why = x.why || st.hint;
    if (x.scope === 'range' && state === 'done') state = 'done range';
    const pb = window.MD.plateBlock && window.MD.plateBlock();   // Z26: plate QA undecided -> object stages locked
    if (pb && state !== 'done' && state !== 'done range') return { state: 'locked', why: pb };
    return { state, why, model: !!x.models_missing, install: x.models_missing ? x.install : null };
  }
  // phase state = the worst of its stages (✔ / ↻ / ○); locked stages do not count; in a phase of alternative engines
  // (Krawędź) a stage never run does not count once another one has a result
  function phaseState(p) {
    const xs = phaseStages(p).map((st) => ({ st, ...barState(st) }));
    const open = xs.filter((x) => x.state !== 'locked');
    if (!open.length) return { state: 'locked', why: (xs[0] && xs[0].why) || '', group: xs.some((x) => x.group), model: xs.length === 1 && xs[0].model,
                               install: xs.length === 1 ? xs[0].install : null, installLabel: xs.length === 1 ? stageLabel(xs[0].st) : '' };
    const base = (s) => s.split(' ')[0];
    let use = open;
    if (p.alt && open.some((x) => base(x.state) !== 'todo')) use = open.filter((x) => base(x.state) !== 'todo');
    const worst = ['stale', 'todo', 'done'].find((k) => use.some((x) => base(x.state) === k)) || 'todo';
    const st = worst === 'done' && use.some((x) => x.state === 'done range') ? 'done range' : worst;
    return { state: st, why: (use.find((x) => base(x.state) === worst) || {}).why || '' };
  }
  // the stage a click on a phase opens: the one last shown in it, else its first open stage
  function phaseEntry(p) {
    const xs = phaseStages(p);
    const last = S.phaseStage && S.phaseStage[p.id];
    if (last != null && xs.some((st) => st.n === last) && barState(STAGES[last]).state !== 'locked') return last;
    const open = xs.find((st) => barState(st).state !== 'locked');
    return (open || xs[0] || STAGES[ST.SAM3]).n;
  }
  function stateTitle(state, why) {
    const w = STATE_WORD[state.split(' ')[0]];
    return (w ? `${window.mdT(w)}${state === 'done range' ? ' (część ujęcia)' : ''} – ` : '') + (why || '');
  }

  function renderStageBar() {
    if (window.MD_PICTURE) window.MD_PICTURE.update();   // „Rdzeń z” / „Krawędź z” of this object and phase
    const list = $('stageList'); if (!list) return;
    list.innerHTML = '';
    const auxWhy = 'Narzędzia obiektów działają na beauty – przełącz plate na beauty';
    const curPhase = S.stage === ST.PLATES ? null : phaseOf(S.stage);
    for (const p of PHASES) {
      const x = phaseState(p);
      const disabled = S.auxMode || x.state === 'locked';
      const infoKey = !S.auxMode && x.state === 'locked' && (x.group || x.model) ? `md-phase-${p.id}` : null;
      if (infoKey) window.UI.infoText(infoKey, { title: `${p.d} · ${p.label}`, html: esc(x.why) });
      const li = el(`<li class="stage-item phase-item ${x.state} ${curPhase === p ? 'current' : ''} ${disabled ? 'disabled' : ''} ${x.install && !S.auxMode ? 'no-model' : ''}" data-phase="${p.id}"
        title="${esc(S.auxMode ? auxWhy : `${p.title}\n${stateTitle(x.state, x.why)}`)}">
        <span class="stage-n">${p.d}</span><span class="stage-ic">${x.state === 'done range' ? '◐' : (ICON[x.state] || '')}</span><span class="stage-label">${esc(p.label)}</span>${infoKey ? window.UI.infoBtn(infoKey, 'Dlaczego niedostępne') : ''}</li>`);
      li.addEventListener('click', (e) => {
        if (e.target.closest('[data-info]')) return;   // the (i) opens its popup (ui.js)
        if (!disabled) setStage(phaseEntry(p));
        else if (!S.auxMode && x.install && window.viewer && window.viewer.offerStageInstall) window.viewer.offerStageInstall(x.install, x.installLabel || p.label);   // no model: what to download (2026-12-06)
        else toast(S.auxMode ? auxWhy : x.why);
      });
      list.appendChild(li);
    }
    renderStageTabs(curPhase);
    const hint = $('stageHint');
    if (hint) {
      const cur = STAGES[S.stage];
      let t = cur.hint;
      if (S.stage !== ST.PLATES && S.info) {
        const x = stepState(cur);
        const nx = S.info.next ? stageOfId(S.info.next) : null;
        if (x.state === 'done' && nx && nx.n !== S.stage && !stageHidden(nx.n)) t = `✔ gotowe · następny krok: ${(phaseOf(nx.n) || {}).label || ''} → ${nx.label}`;
        else if (x.state === 'stale') t = `↻ ${x.why}`;
        else if ((x.state === 'todo' || x.state === 'done') && x.why) t = x.why;
      }
      hint.textContent = t;
    }
    // "Dalej" buttons of the panes (hidden stages skipped)
    for (const st of STAGES) {
      const b = $(`st${st.n}Next`); if (!b) continue;
      const nx = nextVisible(st.n);
      if (!nx || st.n === ST.PLATES) { if (st.n !== ST.PLATES) b.style.display = 'none'; else stage0Next(b); continue; }
      const ns = barState(nx);
      b.disabled = S.auxMode || ns.state === 'locked';
      const ph = phaseOf(nx.n);
      // into another phase: the phase only („Dalej → 3. Poprawki”, user 2026-12-14) – „Poprawki: Final Touch” was not
      // translated (no catalog entry for the glued pair) and the phase is what the bar shows
      b.textContent = ph && ph !== phaseOf(st.n) ? `Dalej → ${ph.d}. ${ph.label}` : `Dalej → ${tabLabel(nx)}`;
      b.title = b.disabled ? (ns.why || 'najpierw ten etap') : `Przejdź do: ${nx.label} – ${nx.hint}`;
    }
  }
  // stage 0 (Plate'y view) „Dalej” = back to the cut-out on Zaznacz
  function stage0Next(b) {
    const pb = window.MD.plateBlock && window.MD.plateBlock();
    b.disabled = S.auxMode || !!pb;
    b.textContent = `Dalej → 1. ${PHASES[0].label}`;
    b.title = b.disabled ? (pb || 'najpierw plate beauty') : 'Wróć do wycinania: faza 1 · Zaznacz (SAM 3.1)';
  }
  // the tabs of the current phase's stages under the bar; a phase with one stage has no tab row
  function renderStageTabs(p) {
    const box = $('stageTabs'); if (!box) return;
    box.innerHTML = '';
    const xs = p ? phaseStages(p) : [];
    box.classList.toggle('empty', xs.length < 2);
    if (xs.length < 2) return;
    // the tabs sit in a group tied to their phase (user 2026-12-05: show that both belong to „Zaznacz”)
    const grp = el(`<div class="phase-tabs" data-phase="${p.id}" title="${esc(p.title)}"></div>`);
    box.appendChild(grp);
    for (const st of xs) {
      const x = barState(st);
      const disabled = S.auxMode || x.state === 'locked';
      const edgeMenu = st.n === ST.VITMATTE && S.obj && bothEdgeEngines();
      const infoKey = x.state === 'locked' && x.model ? `md-stage-model-${st.id}` : null;
      if (infoKey) window.UI.infoText(infoKey, { title: `${stageLabel(st)} – brak modelu`, html: esc(x.why || 'Brak modelu – Doktor → Zainstaluj') });
      const tab = el(`<div role="tab" tabindex="0" class="stage-tab ${x.state} ${S.stage === st.n ? 'current' : ''} ${disabled ? 'disabled' : ''} ${infoKey ? 'no-model' : ''}" data-n="${st.n}"
        title="${esc(S.auxMode ? 'Narzędzia obiektów działają na beauty – przełącz plate na beauty' : stateTitle(x.state, x.why))}">
        <span class="stage-ic">${x.state === 'done range' ? '◐' : (ICON[x.state] || '')}</span><span class="stage-label">${esc(tabLabel(st))}</span>${edgeMenu ? '<span class="stage-menu" title="Silnik etapu: ViTMatte (tylko niekomercyjnie) albo BiRefNet (wagi MIT, komercyjnie)">▼</span>' : ''}${infoKey ? window.UI.infoBtn(infoKey, 'Brak modelu') : ''}</div>`);
      tab.addEventListener('click', (e) => {
        if (e.target.closest('[data-info]')) return;
        if (!disabled) setStage(st.n);
        else if (!S.auxMode && x.install && window.viewer && window.viewer.offerStageInstall) window.viewer.offerStageInstall(x.install, stageLabel(st));   // no model: what to download (2026-12-06)
        else toast(tab.title);
      });
      tab.addEventListener('keydown', (e) => { if ((e.key === 'Enter' || e.key === ' ') && e.target === tab) { e.preventDefault(); tab.click(); } });
      if (edgeMenu) tab.querySelector('.stage-menu').addEventListener('click', (e) => { e.stopPropagation(); openEdgeEngineMenu(tab); });
      grp.appendChild(tab);
    }
    requestAnimationFrame(placeStageTabs);
    if (!tabsWatch && window.ResizeObserver) {
      tabsWatch = new ResizeObserver(placeStageTabs);
      for (const id of ['stageObjectBox', 'stageList', 'stageBar']) if ($(id)) tabsWatch.observe($(id));
    }
  }
  // the tab row starts under its phase (the bar wraps it into a second row, css/v4_a3_cutout.css). The phases move after
  // the bar is drawn: „Krawędź z: Beauty | Backlit” (picture.js) comes and goes a moment later, a long object name, the
  // window width – so the row follows every size change of the bar (user report 2026-12-28: Edge → Fixes with a backlit)
  let tabsWatch = null;
  function placeStageTabs() {
    const box = $('stageTabs'), grp = box && box.querySelector('.phase-tabs');
    const li = grp && document.querySelector(`#stageList .phase-item[data-phase="${grp.dataset.phase}"]`);
    if (!li) return;
    const x = li.getBoundingClientRect().left - box.getBoundingClientRect().left;
    const at = Math.max(8, Math.min(x, box.clientWidth - grp.offsetWidth - 16));   // a narrow window: never cut at the right edge
    box.style.paddingLeft = `${at}px`;
    grp.style.setProperty('--phase-dx', `${Math.max(0, x - at)}px`);   // the connector still hangs from the phase
  }

  // default view of a stage before the user picks a tab
  const STAGE_VIEW = {};   // UI v5 (2026-12-05): no view per stage – Plate / Alpha / Comp stays what the user picked
  function setStage(n, opts = {}) {
    if (!STAGES[n]) return;
    if (S.auxMode && n !== ST.PLATES) n = ST.PLATES;
    n = usableStage(n);   // UI v4: hidden Eksperymenty / a group's stages 1 + 2 never open
    const prevStage = S.stage;
    S.stage = n;
    // the version shown belongs to the stage it was picked / entered in: drop it NOW – it used to stay until the new
    // stage's versions loaded (mountCmp), so the tabs below still saw it and kept Alpha on in an uncomputed stage
    // (user report 2026-10-26: VideoMaMa → ViTMatte quickly); the new stage's A comes back through showRun
    if (n !== prevStage && S.viewRun) { S.viewRun = null; S.cmpMode = null; S.cmpDiff = null; }
    if (n !== ST.PLATES) { S.lastObjStage = n; (S.phaseStage = S.phaseStage || {})[STAGES[n].phase] = n; }
    // the stage a group was last shown on (user report 2026-10-30: back from a member – which opens on its source's
    // stage – the group stayed on the member's stage)
    if (n !== ST.PLATES && S.obj && isGroup(objByName(S.obj))) (S.groupStage = S.groupStage || {})[S.obj] = n;
    if (CLICK_TOOLS[S.tool] && CLICK_TOOLS[S.tool] !== n) S.tool = 'none';
    if (S.tool === 'brush_erase' && n !== ST.BRUSH && n !== ST.FINAL_TOUCH) S.tool = 'none';
    if (ROTO_TOOLS.includes(S.tool) && n !== ST.ROTO) S.tool = 'none';
    if (n === ST.ROTO && prevStage !== n) S.rotoTool = 'rt_edit';
    if (String(S.tool).startsWith('band_') && ![ST.VITMATTE, ...BAND_STAGES()].includes(n)) S.tool = 'none';
    updateRunPairs();
    for (const [k, p] of Object.entries(PANES)) {
      const on = +k === n;
      p.el.style.display = on ? '' : 'none';
      if (on && p.show) p.show();
    }
    $('stagePanelEmpty').style.display = V() && V().projectLoaded ? 'none' : '';
    renderSegsLane();
    if (drawStage()) loadStageRadius();
    updateDrawTools();
    if (!opts.keepView) {   // the tab the user picked (Plate / Core / Alpha / Comp) rules in every stage (user decision
      // 2026-10-22); the stage default only before any pick, or when the picked view has nothing to show here
      const def = STAGE_VIEW[STAGES[n].key] || 'none';
      const want = S.userView || def;
      setView(viewAllowed(want) ? want : (viewAllowed(def) ? def : 'none'), false, false);
    }
    renderStageBar();
    if (n !== prevStage) {   // the shared object band (2026-10-22): an edit made in another stage shows here
      if (window.MD_BANDPTS && window.MD_BANDPTS.ready && BAND_STAGES().includes(n)) { window.MD_BANDPTS.dirty(); window.MD_BANDPTS.renderMode(); }
      if (n === ST.VITMATTE && prevStage != null) loadZones();
    }
    mountCmp(n !== prevStage);   // the version comparison of stages 3–7: the stage's newest version in A on entering
    updateViewTabs();   // Alpha / Comp availability depends on the stage (its own mask, 2026-10-22)
    renderPointsPalette();
    renderEdgePalette();
    renderLtxPalette();
    renderVmmPalette();
    window.dispatchEvent(new CustomEvent('md-stage', { detail: { stage: n } }));   // stage0.js: its floating palette
    renderExpPalette();
    if (window.MD_ZONES && window.MD_ZONES.ready) window.MD_ZONES.onStage();
    if (window.MD_BRUSH && window.MD_BRUSH.ready) window.MD_BRUSH.onStage();
    if (window.MD_FT && window.MD_FT.ready) window.MD_FT.onStage();
    if (window.MD_ROTO && window.MD_ROTO.ready) window.MD_ROTO.onStage();
    V() && V().render();
  }

  // ------------------------------------------------------------------------------------------------ view tabs
  function viewAllowed(v) {
    if (v === 'none') return true;
    if (S.auxMode || !S.obj || !S.info) return false;
    const has = S.info.has || {};
    const coreOk = !!has.core || ['done', 'stale'].includes(stageState('core').state);
    if (v === 'core') return coreOk;
    // stages with their own mask show it in Alpha / Comp: stages 1 / 2 / Final Touch the core / mask 1+2 (their result);
    // the edge stages only once they have a result of their own – a version or a „👁 Podgląd klatek” preview (user rule
    // 2026-10-26, „Alpha / Comp tylko gdy wynik istnieje”: an uncomputed LTX-2.5 stage showed the SAM 3.1 core as its cut-out)
    const sr = S.info.stage_runs || {};
    if (coreOk && [ST.SAM3, ST.BRUSH, ST.FINAL_TOUCH, ST.EXPORT].includes(S.stage)) return true;   // Export: its source
    if (S.stage === ST.ROTO) return !!(window.MD_ROTO && window.MD_ROTO.ready && window.MD_ROTO.has());
    const own = { [ST.MATANYONE]: () => sr.matanyone, [ST.VIDEOMAMA]: () => sr.videomama, [ST.LTX]: () => sr.ltx,
                  [ST.VITMATTE]: () => vmRunFor(vmEngine()) }[S.stage];
    if (own) {
      const st = spvStage(), pv = spvOf(st);
      return !!(own() || (pv && (pv.frames || []).length && spvWanted(st)) || S.viewRun);
    }
    // a stage result that is not the active version (LTX, stage 6) or a version picked for viewing also has an alpha
    return !!has.final || ['done', 'stale'].includes(stageState('final').state) || !!S.viewRun || !!sr.ltx;
  }
  function updateViewTabs() {
    document.querySelectorAll('#viewModeTabs .tab-btn').forEach((b) => {
      const ok = viewAllowed(b.dataset.view);
      b.disabled = !ok;
      b.classList.toggle('disabled', !ok);
      if (!ok && b.dataset.view !== 'none') b.title = S.auxMode ? 'Widoki wyniku tylko na beauty' : (!S.obj ? 'Wybierz obiekt' :
        ([ST.MATANYONE, ST.VIDEOMAMA, ST.VITMATTE, ST.LTX].includes(S.stage)
            ? `${STAGE_NAME()[S.stage] || ''} jeszcze niepoliczony – Alpha / Comp pokażą jego wynik (albo „👁 Podgląd klatek”)`
          : `Brak wyniku z krawędzią – „▶ Przelicz MatAnyone2”${orFinal()}`));
      else if (ok && b.dataset.view !== 'none') {
        const stale = b.dataset.view === 'core' ? stageState('core').state !== 'done' : stageState('final').state !== 'done';
        b.title = stale ? 'Wynik nieaktualny (klucze / ustawienia zmienione po liczeniu) – do przeliczenia' : '';
        b.classList.toggle('stale', stale);
      }
    });
    if (!viewAllowed(S.view)) setView('none', false, false);
  }
  // remember = the layer the user chose (tabs, V, stage change) – kept when switching objects (bug 2026-10-15: switching
  // the object reset the view to Plate, the mask "vanished"); automatic fallbacks (no result yet) do not overwrite it
  // the view the user picked on top, again (after a computation made it available); the stage default before any pick
  function restoreUserView() { setView(S.userView || S.view, true, false); }
  // Plate / Alpha / Comp clicked (or V): the last click wins, so a cut-out „Na tle” / wipe that covers the view goes off
  // (user report 2026-12-21: Alpha was lit and the cut-out over green stayed on). The background stays picked on the right.
  const viewCovered = () => !!(V() && V().compareCoversView && V().compareCoversView());
  function pickView(v, render = true) {
    setView(v, false);
    if (viewCovered()) V().setCompare('none');
    else if (render && V()) V().render();
  }
  const markViewTabs = () => document.querySelectorAll('#viewModeTabs .tab-btn')
    .forEach((b) => b.classList.toggle('active', b.dataset.view === S.view && !viewCovered()));   // lit = what is on the screen
  window.addEventListener('md-compare', markViewTabs);
  function setView(v, render = true, remember = true) {
    // Cleanup mode (static/cleanup.js) shows the plate: the cutting view (Alpha / Comp / core) stays remembered in
    // S.userView and comes back with „✂ Wycinanie” (user 2026-11-10: the Alpha view stayed on after the switch)
    if (document.body.classList.contains('mode-clean')) { v = 'none'; remember = false; }
    S.view = viewAllowed(v) ? v : 'none';
    if (remember && S.view === v) S.userView = v;
    markViewTabs();
    if (V()) { preloadOverlays(V().currentFrame, 0); renderLoadBar(); }   // Z20: the bar / sweep follow the layer of the view
    if (render && V()) V().render();
  }

  // ------------------------------------------------------------------------------------------------ overlays
  // Z20: S.overlay = key -> Image | 'missing'. After a recompute the frame's overlays are only marked STALE (shown until
  // the new image arrives: S.overlayNext holds the replacement load); 'missing' entries are dropped so they are asked again.
  const OVERLAY_LIMIT = 600;    // proxy-size mask PNGs kept in memory (a whole shot of a few layers)
  const SWEEP_PAR = 4;          // background sweep: at most 4 overlay requests in flight
  // derived overlay canvases (tint / black-white / band edges …): the newest COMP_KEEP are kept. The old form put the new
  // entry first and kept the 12 OLDEST, so the overlays of the frame on screen were dropped and recomputed (a CPU
  // pixel loop, ~25 ms each) on every render – stage 4 drew in ~46 ms per render (measured 2026-10-23)
  const COMP_KEEP = 16;
  function putComp(ck, c) {
    delete S.compCache[ck];
    S.compCache = { ...Object.fromEntries(Object.entries(S.compCache).slice(-(COMP_KEEP - 1))), [ck]: c };
  }
  function clearOverlays() { S.overlay = {}; S.compCache = {}; S.overlayNext = {}; renderLoadBar(); }
  function invalidateFrame(f) { for (const x of window.MD_HELD ? window.MD_HELD.frames(f) : [f]) dropFrame(x); }   // every copy of a held picture
  function dropFrame(f) {
    for (const k of Object.keys(S.overlay)) {
      if (!k.endsWith(`_${f}`)) continue;
      const im = S.overlay[k];
      if (im && im !== 'missing' && im.complete && im.naturalWidth > 0) im.mdStale = true; else delete S.overlay[k];
    }
    for (const k of Object.keys(S.overlayNext || {})) if (k.endsWith(`_${f}`)) delete S.overlayNext[k];
    for (const k of Object.keys(S.compCache)) if (k.includes(`_${f}_`)) delete S.compCache[k];
    renderLoadBar();
  }
  // front objects (smaller depth_order) without a core: nothing was subtracted from this object there (2026-10-23)
  function frontMissingText(d) {
    return (d.front_missing || []).map((m) => `\n⚠ ${m.message}`).join('');
  }
  function frontMissingKind(d) { return (d.front_missing || []).length ? 'warn' : 'ok'; }
  function invalidateIntervals(ivs) {   // [[a, b], …] from run / rerun_from: only the recomputed frames (Z20)
    for (const iv of ivs || []) { const [a, b] = iv; for (let f = a; f <= b; f++) invalidateFrame(f); }
  }
  const keyOf = (f) => { const x = kp(f); return S.keys.find((k) => k.frame === x); };   // held frames: the key of the group
  function startOverlay(key, url, replace) {
    const im = new Image();
    const gen = S.projectGen || 0;   // an overlay of the previous project (same object name) must not land in this one
    const done = () => { S.loading = Math.max(0, (S.loading || 0) - 1); sweepTick(); renderLoadBar(); V().render(); };
    im.onload = () => {
      if (gen !== (S.projectGen || 0)) { done(); return; }
      if (replace) { S.overlay[key] = im; delete S.overlayNext[key]; const f = key.slice(key.lastIndexOf('_') + 1); for (const k of Object.keys(S.compCache)) if (k.includes(`_${f}_`)) delete S.compCache[k]; }
      done();
    };
    im.onerror = () => { if (gen !== (S.projectGen || 0)) { done(); return; } S.overlay[key] = 'missing'; if (replace) delete S.overlayNext[key]; done(); };
    S.loading = (S.loading || 0) + 1;
    im.src = `${url}${url.includes('?') ? '&' : '?'}t=${Date.now()}`;
    return im;
  }
  function evictOverlays() {
    const ks = Object.keys(S.overlay).filter((k) => !k.includes('_tile_'));
    if (ks.length <= OVERLAY_LIMIT) return;
    const cur = `_${V() ? V().currentFrame : -1}`;
    for (const k of ks.slice(0, ks.length - OVERLAY_LIMIT)) if (!k.endsWith(cur)) delete S.overlay[k];
  }
  // Image (complete) | 'missing' | null (loading); a stale image is returned while its replacement loads
  function loadOverlay(key, url) {
    const cur = S.overlay[key];
    if (cur === 'missing') return 'missing';
    if (cur && !cur.mdStale) return cur.complete && cur.naturalWidth > 0 ? cur : null;
    S.overlayNext = S.overlayNext || {};
    if (cur) { if (!S.overlayNext[key]) S.overlayNext[key] = startOverlay(key, url, true); return cur; }
    S.overlay[key] = startOverlay(key, url, false);
    evictOverlays();
    return null;
  }

  // Final Touch: every stroke bumps the frame's revision = a new overlay key; until the new image arrives the previous
  // one of that frame stays on screen (no black frame between strokes, user report 2026-10-24). Returns Image | 'missing' | null.
  function ftLoad(ref, f) {   // -> { img, key } of the image really shown (its own key: the tint / comp caches are keyed by it) | 'missing' | null
    const al = loadOverlay(ref.key, ref.url);
    S.ftLast = S.ftLast || {};
    const lk = `${S.obj}_${f}`;
    if (al && al !== 'missing') return (S.ftLast[lk] = { img: al, key: ref.key });
    return al === 'missing' ? al : (S.ftLast[lk] || null);
  }
  // Live server previews (edge band, VideoMaMa, LTX, motion blur) take seconds per frame and the browser runs 6 requests
  // at a time, so scrubbing queued a request for every frame passed and the frame you stop on waited behind them – the
  // preview "disappeared" (bug 2026-10-17). A frame is requested only once the playhead rests on it (~0.2 s).
  function settledOverlay(key, url, f) {
    const now = performance.now();
    if (S.pvFrame !== f) { S.pvFrame = f; S.pvFrameT = now; }
    if (S.overlay[key] === undefined && now - S.pvFrameT < 200) {
      clearTimeout(S.pvSettleT); S.pvSettleT = setTimeout(() => V().render(), 220);
      return null;
    }
    return loadOverlay(key, url);
  }
  // A band preview still loading: the last band of the same layer and settings stays on screen, dimmed (not for alpha
  // previews – an alpha of another frame would sit in the wrong place). Returns true when something was drawn.
  function drawBand(ctx, img, layer, q, ov, key) {
    S.pvLast = S.pvLast || {};
    if (ov && ov !== 'missing') {
      const c = bandEdges(ov, key);
      if (!c) return false;
      ctx.drawImage(c, 0, 0, img.width, img.height);
      S.pvLast[layer] = { obj: S.obj, q, c };
      return true;
    }
    const l = S.pvLast[layer];
    if (!ov && l && l.obj === S.obj && (l.q === q || S.pvDrag === layer)) {   // a slider held: the last lines of the layer
      ctx.save(); ctx.globalAlpha = 0.45; ctx.drawImage(l.c, 0, 0, img.width, img.height); ctx.restore();
      return true;
    }
    return false;
  }

  // Stage 3 local correction: a click changes ONLY the hole (+) / leak (−) under it; the key is saved at once.
  async function correctAt(f, p, mode) {
    if (S.corrBusy) { toast('Poprzednia korekta jeszcze się liczy – chwila'); return; }
    S.corrBusy = true; S.corrMark = { f, p, mode }; V().render();
    status(mode === 'add' ? `Korekta F${f}: dodaję brakujący fragment…` : `Korekta F${f}: usuwam wyciek…`);
    try {
      const d = await api('POST', `/api/object/${S.obj}/correct/${kp(f)}`, { mode, point: p });
      if (!d.changed_px) { status(d.detail, 'warn'); toast(d.detail, 5000); }
      else {
        invalidateFrame(f);
        status(`Klucz F${f} (korekta): ${mode === 'add' ? 'dodano' : 'usunięto'} ${d.changed_px} px (SAM 3.1 ${d.seconds}s), reszta maski bez zmian. ` +
               'Ctrl+Z cofa. Potem „▶▶ Przelicz nieaktualne”.', 'ok');
        await loadKeys();
      }
      await loadStages();
    } catch (e) {
      const m = `Korekta F${f} NIE zapisana: ${e.message}`; status(m, 'err'); toast(m, 6000);
    } finally { S.corrBusy = false; S.corrMark = null; V().render(); }
  }

  // „🧹 Wyczyść pędzel” in SAM 3.1 (user request 2026-12-06): the strokes not saved yet + the key's brush strokes go, the
  // SAM 3.1 selection (points / corrections) of a key frame stays (POST keys/{f}/strip_brush, Ctrl+Z undoes)
  async function stripBrush(f) {
    clearTimeout(S.brushTimer); S.brushPending = null;
    const pending = (S.strokes[f] || []).length + (S.polys[f] || []).length;
    S.strokes[f] = []; S.polys[f] = []; S.poly = null;
    if (!S.obj) return;
    const d = await api('POST', `/api/object/${S.obj}/keys/${kp(f)}/strip_brush`);
    const msg = { selection: `F${f}: pędzel usunięty – został klucz SAM 3.1 (${d.kind === 'correction' ? 'korekta' : 'punkty'}). Ctrl+Z cofa. Potem „▶▶ Przelicz nieaktualne”.`,
                  none: `F${f}: pędzel usunięty – klucz był zrobiony samym pędzlem, więc znika (klatka liczy się z SAM 3.1). Ctrl+Z cofa.`,
                  unchanged: pending ? `F${f}: usunięto niezapisane kreski – klucz tej klatki nie ma pędzla.` : `F${f}: ta klatka nie ma kresek pędzla.`,
                  unknown: `F${f}: historia nie sięga już stanu sprzed pędzla – nic nie zmieniono (usuń klucz 🔑✕ i zaznacz punktami od nowa).` }[d.state];
    status(msg, d.state === 'unknown' ? 'warn' : 'ok'); toast(msg, 5000);
    if (d.state === 'selection' || d.state === 'none') { invalidateFrame(f); await loadKeys(); await loadStages(); }
    V().render();
  }
  // Stage 3 brush / polygon: the key is saved automatically (no "Zapisz klucz" needed)
  function scheduleBrushKey(f) {
    clearTimeout(S.brushTimer);
    S.brushPending = f;
    S.brushTimer = setTimeout(() => saveBrushKey(f).catch(() => {}), 600);
    status(`Klatka ${f}: poprawka pędzlem – zapisuję klucz…`);
  }
  async function saveBrushKey(f) {
    clearTimeout(S.brushTimer); S.brushPending = null;
    const strokes = S.strokes[f] || [], polyObjs = S.polys[f] || [], polys = polyObjs.map((q) => ({ mode: q.mode, p: q.p }));
    if (!strokes.length && !polys.length) return;
    S.strokes[f] = []; S.polys[f] = [];
    try {
      const d = await api('POST', `/api/object/${S.obj}/keys/${kp(f)}`, { source: 'core', strokes, polygons: polys });
      invalidateFrame(f);
      status(`Klucz F${f} zapisany (${d.key.kind}) – poprawka na obecnej masce. Ctrl+Z cofa. Potem „▶▶ Przelicz nieaktualne”.`, 'ok');
      await loadKeys(); await loadStages();
    } catch (e) {
      S.strokes[f] = strokes.concat(S.strokes[f] || []); S.polys[f] = polyObjs.concat(S.polys[f] || []);
      const m = `Poprawka F${f} NIE zapisana jako klucz: ${e.message}`; status(m, 'err'); toast(m, 6000);
      throw e;
    } finally { V().render(); }
  }
  // stage Eksport: the alpha overlay is the matte as exported (objects in front subtracted, parts split) – plan step 7
  const exportCtx = () => (S.stage === ST.EXPORT && !S.viewRun ? '&export=1' : '');
  // the core layer of frame f: stage 2 shows the mask 1+2 (core_fix, „Zastosuj poprawki”) when it exists; elsewhere a
  // key frame shows its key (the result IS the key there), other frames the SAM3 core
  // the Core layer: SAM 3.1 shows its core / key; every later stage core + fixes once „Zastosuj poprawki” made it (UI v5)
  const coreKind = (f) => (S.stage !== ST.SAM3 && S.info && S.info.has && S.info.has.core_fix ? 'core_fix' : (keyOf(f) ? 'key' : 'core'));
  const KEY_VIEWS = ['key', 'preview', 'delta_add', 'delta_remove'];   // pictures of a key: read from the key's frame
  const overlayKey = (kind, f) => {
    const ver = kind === 'alpha' && S.viewRun ? S.viewRun : '';     // Z2: preview of another version (A/B, key B)
    const ex = kind === 'alpha' ? exportCtx() : '';
    return `${S.obj}_${kind}${ver ? '@' + ver : ''}${ex ? '#x' : ''}${grpTok()}_${KEY_VIEWS.includes(kind) ? kp(f) : f}`;
  };
  const overlayUrl = (kind, f) => {
    const ver = kind === 'alpha' && S.viewRun ? S.viewRun : '';
    const ex = kind === 'alpha' ? exportCtx() : '';
    const t = grpTok();
    return `/api/object/${S.obj}/frame/${KEY_VIEWS.includes(kind) ? kp(f) : f}?view=${kind}${ver ? '&v=' + ver : ''}${ex}${t ? '&g=' + encodeURIComponent(t) : ''}`;
  };
  // the selected group's core layer = its composition: seam / „Do grupy z:” / members change it, so they are part of the
  // overlay key (user report 2026-10-29: the seam slider changed nothing – the cached composition stayed on screen)
  function grpTok() {
    const o = objByName(S.obj); if (!isGroup(o)) return '';
    const ms = ((o.group_info || {}).members || []).map((m) => `${m.member}:${m.source}:${m.run || ''}:${m.on === false ? 0 : 1}:${m.seam_own ? m.seam_px : ''}`).join(',');
    return `~s${seamOf(S.obj)}h${hashStr(ms)}`;
  }
  const hashStr = (s) => { let h = 0; for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) | 0; return (h >>> 0).toString(36); };
  function overlayFor(kind, f) {
    // kind: core | alpha | key | preview | zone_* … Returns Image (complete), 'missing', or null (loading)
    return loadOverlay(overlayKey(kind, f), overlayUrl(kind, f));
  }
  // ---- Z20: overlays ahead of the playhead + background sweep of the whole shot + load bar over the timeline
  // the core layer is drawn in the Rdzeń view AND on the plate in stages SAM 3.1 / CoTracker3 (user decision 2026-10-26:
  // the selected object shows its mask in every frame like the other objects; 👁 in the Objects palette hides it)
  // Cleanup mode shows the plate: stages SAM 3.1 / brush draw their core with the view „none”, which put the SAM 3.1
  // mask over the plate after a page reload in Cleanup (user report 2026-11-11)
  // UI v5 view layers (user decisions 2026-12-05): the view = Plate / Alpha / Comp; on Plate the selected object has two
  // layers with their own opacity (0 = off, remembered in the browser): Core = core + fixes, Edge = the full alpha of the
  // current mask (matteFor; the Select phase: the mask chosen in the Objects palette). Core is filled while no Edge is
  // shown and an outline over a shown Edge. Alpha / Comp show the current mask itself, the layers are off there.
  const plateLayers = () => S.view === 'none' && !document.body.classList.contains('mode-clean');
  S.layers = (() => {
    const d = { core: 45, edge: 60, coreLast: 45, edgeLast: 60 };
    try { return { ...d, ...(JSON.parse(localStorage.getItem('md_layers') || '{}') || {}) }; } catch (e) { return d; }
  })();
  const saveLayers = () => { try { localStorage.setItem('md_layers', JSON.stringify(S.layers)); } catch (e) { /* private mode */ } };
  const LAYER_ON = 35;   // opacity a layer is switched to automatically (new object: Core; a new result: Edge – user 2026-12-08)
  const setLayer = (l, v) => { S.layers[l] = v; if (v > 0) S.layers[`${l}Last`] = v; saveLayers(); S._ovsUiLayer = undefined; };
  const coreView = () => plateLayers() && S.layers.core > 0;
  // Alpha / Comp in a stage with its own mask = exactly the mask of the stage (matteFor; user report 2026-10-22)
  const stageMaskView = () => !!(S.obj && !S.auxMode && !S.viewRun && (S.view === 'alpha' || S.view === 'comp')
    && [ST.SAM3, ST.BRUSH, ST.MATANYONE, ST.VIDEOMAMA, ST.VITMATTE, ST.LTX, ST.FINAL_TOUCH, ST.ROTO, ST.EXPORT].includes(S.stage));
  function neededLayer() {   // the overlay layer the current view draws (null = none)
    if (!S.obj || S.auxMode) return null;
    if (S.view === 'alpha' || S.view === 'comp') return 'alpha';
    if (coreView()) return 'core';
    return null;
  }
  // {key, url} of the image drawOverlay draws for the selected object in frame f (null = nothing to load ahead): the
  // preload, the background sweep, the load bar and Play wait for THAT image. Alpha / Comp in a stage draw the stage's
  // mask (matteFor), not the active alpha – the preload fetched the active alpha while each played frame fetched its
  // stage mask on the spot, so Play stuttered (user report 2026-10-26). Live previews (stage preview, VideoMaMa /
  // LTX-2.5 sliders, Final Touch, zone preview) are made per frame on request and are not loaded ahead.
  function neededSrc(f) {
    if (!neededLayer()) return null;
    const ov = (kind) => ({ key: overlayKey(kind, f), url: overlayUrl(kind, f) });
    const sw = selGroup();
    const whole = (src, v = '') => ({ key: wholeKey(sw, f, src, v, S.obj), url: wholeUrl(sw, f, src, v, S.obj) });
    if (stageMaskView()) {
      const has12 = S.info && S.info.has && S.info.has.core_fix;
      if (S.stage === ST.EXPORT) return null;   // the chosen export source, made per frame (matteFor)
      if (S.stage === ST.SAM3) return sw ? whole('core') : ov(keyOf(f) ? 'key' : 'core');
      if (S.stage === ST.BRUSH) return sw ? whole(has12 ? 'core_fix' : 'core') : ov(coreKind(f));
      if (S.stage === ST.FINAL_TOUCH || S.stage === ST.ROTO) return null;
      const st = spvStage(), pv = spvOf(st);
      if (pv && (pv.frames || []).includes(f) && spvWanted(st)) return null;
      if ((S.stage === ST.VIDEOMAMA && S.vmm && S.vmm.run && $('vmBase')) || (S.stage === ST.LTX && S.ltx && S.ltx.run)) return null;
      if (S.stage === ST.VITMATTE && window.MD_ZONES && window.MD_ZONES.previewMatte) return null;
      const run = stageAlphaRun();
      if (run === '') return sw ? whole(has12 ? 'core_fix' : 'core') : ov(has12 ? 'core_fix' : (keyOf(f) ? 'key' : 'core'));
      if (run) return { key: `${S.obj}_alpha@${run}_${f}`, url: `/api/object/${S.obj}/frame/${f}?view=alpha&v=${encodeURIComponent(run)}` };
      return ov('alpha');
    }
    if (sw && (coreView() || S.view === 'alpha')) {
      const src = selWholeSrc();
      return whole(src, src === 'alpha' && S.viewRun ? S.viewRun : '');
    }
    return ov(coreView() ? coreKind(f) : 'alpha');
  }
  function overlayState(f) {   // 'ready' | 'loading' | 'missing' | 'none' (no overlay needed in this frame)
    const src = neededSrc(f); if (!src) return 'none';
    const cur = S.overlay[src.key];
    if (cur === 'missing') return 'missing';
    if (cur && cur.complete && cur.naturalWidth > 0 && !cur.mdStale) return 'ready';
    return 'loading';
  }
  function ensureOverlay(f) { const src = neededSrc(f); if (src) loadOverlay(src.key, src.url); }
  function preloadOverlays(center, dir) {   // same range as the plate preload (±6, ±15 when playing, forward only while playing)
    const v = V(); if (!v || (!neededLayer() && !otherObjs().length)) return;
    const range = v.isPlaying ? 15 : 6;
    ensureOthers(center);
    for (let o = 1; o <= range; o++) {
      if (center + o <= v.lastFrame) { ensureOverlay(center + o); ensureOthers(center + o); }
      if (center - o >= v.firstFrame && !(v.isPlaying && dir > 0)) { ensureOverlay(center - o); ensureOthers(center - o); }
    }
    sweepTick();
  }
  function sweepTick() {   // whole shot in the background, SWEEP_PAR requests at a time; stops by itself when the view / object changes
    const v = V(); if (!v || !S.obj || !neededLayer() || !v.projectLoaded) return;
    if (document.body.classList.contains('job-busy')) return;   // a running job may be rewriting these masks
    let inflight = S.loading || 0;
    const cur = v.currentFrame;
    for (let o = 0; o <= v.lastFrame - v.firstFrame && inflight < SWEEP_PAR; o++) {   // outward from the playhead
      for (const f of (o ? [cur + o, cur - o] : [cur])) {
        if (f < v.firstFrame || f > v.lastFrame || inflight >= SWEEP_PAR) continue;
        const src = neededSrc(f); if (!src) continue;
        const cur_ = S.overlay[src.key];
        if (cur_ && (!cur_.mdStale || (S.overlayNext && S.overlayNext[src.key]))) continue;   // loaded / loading / missing / replacing
        loadOverlay(src.key, src.url); inflight++;
      }
    }
  }
  function frameReady(f) {   // Play (Z20): wait for the plate AND the overlay of the view (like Nuke); missing = nothing to wait for
    const v = V(); if (!v || !v.hasFrame(f)) { ensureOverlay(f); return false; }
    const st = overlayState(f);
    if (st === 'loading') { ensureOverlay(f); return false; }
    return true;
  }
  function renderLoadBar() {
    const c = $('timelineLoad'); if (!c || S._lbRaf) return;
    S._lbRaf = requestAnimationFrame(() => { S._lbRaf = 0; drawLoadBar(c); });
  }
  function drawLoadBar(c) {
    const v = V(); if (!v) return;
    const show = !!(v.projectLoaded && S.obj && !S.auxMode);
    c.style.display = show ? '' : 'none';
    if (!show) return;
    const W = (c.parentNode && c.parentNode.clientWidth) || c.width || 300;
    if (c.width !== W) c.width = W;
    const g = c.getContext('2d'); if (!g) return;
    g.clearRect(0, 0, c.width, c.height);
    const n = v.lastFrame - v.firstFrame + 1; if (n <= 0) return;
    let ready = 0, missing = 0;
    const cw = c.width / n;
    for (let i = 0; i < n; i++) {
      const f = v.firstFrame + i;
      const st = overlayState(f);
      let col = '#ef4444';                                    // red = not loaded yet
      if (st === 'missing') { col = '#55555b'; missing++; }   // grey = no result in this frame
      else if (v.hasFrame(f) && (st === 'ready' || st === 'none')) { col = '#22c55e'; ready++; }
      g.fillStyle = col; g.fillRect(Math.floor(i * cw), 0, Math.max(1, Math.ceil(cw)), c.height);
    }
    const layer = neededLayer();
    c.title = `Wczytane ${ready} / ${n} klatek (plate${layer ? ` + nakładka „${{ core: 'Rdzeń', alpha: 'Alpha', key: 'Klucz' }[layer]}”` : ''})` +
      `${missing ? ` · ${missing} bez wyniku (szare)` : ''} · czerwone = jeszcze nie wczytane; Play czeka na gotową klatkę`;
  }
  // Z8 / plan step 7: full-resolution crop of a mask (core | alpha | key | zone_alpha) for one tile chunk {x, y, w, h} of
  // the plate tile region – GET /api/object/{o}/frame/{f}/tile. Same cache / invalidation as overlayFor (key ends with _f).
  const TILE_OVERLAYS_MAX = 24;
  function overlayTile(kind, f, c) {
    const ver = kind === 'alpha' && S.viewRun ? S.viewRun : '';
    const ex = kind === 'alpha' ? exportCtx() : '';
    const key = `${S.obj}_${kind}${ver ? '@' + ver : ''}${ex ? '#x' : ''}${grpTok()}_tile_${c.x}_${c.y}_${c.w}_${c.h}_${f}`;
    if (!S.overlay[key]) {
      const tiles = Object.keys(S.overlay).filter((k) => k.includes('_tile_'));
      for (const k of tiles.slice(0, Math.max(0, tiles.length + 1 - TILE_OVERLAYS_MAX))) delete S.overlay[k];
    }
    return loadOverlay(key, `/api/object/${S.obj}/frame/${f}/tile?view=${kind}&x=${c.x}&y=${c.y}&w=${c.w}&h=${c.h}${ver ? '&v=' + ver : ''}${ex}${grpTok() ? '&g=' + encodeURIComponent(grpTok()) : ''}`);
  }
  // tiles of a mask for the active plate-tile region: the list of {chunk, img} when EVERY chunk is loaded, else null
  // (the proxy overlay is drawn meanwhile; the loads are started here)
  function tileOverlays(kind, f) {
    const v = V(); const reg = v && v.tileRegion ? v.tileRegion() : null;
    if (!reg) return null;
    const out = [];
    for (const c of reg.chunks) {
      const t = overlayTile(kind, f, c);
      if (!t || t === 'missing') return null;
      out.push({ c, img: t });
    }
    return { reg, tiles: out };
  }
  // comp background (user decision 2026-10-22): the target background BG when the project has one, else green; V cycles
  const GREEN = '#00b140';
  const BG_LABEL = { bg: 'BG (tło docelowe)', [GREEN]: 'zielone', '#000000': 'czarne', '#ffffff': 'białe', '#767676': 'szare 18 %', checker: 'szachownica' };
  const hasBgPlate = () => !!(V() && V()._bgPattern);
  // the Comp view's background = the compare bar's choice (user decision 2026-10-30, one background everywhere): a colour /
  // checker picked as the compare reference wins; otherwise the BG plate when the shot has one; otherwise the compare
  // bar's colour / checker. The MergeMatte preview (static/mergematte.js) gets the same spec.
  function compBgName() {
    const c = V() && V().compare; if (!c) return GREEN;
    const own = c.bg.checker ? 'checker' : c.bg.color;
    return c.ref === '__color' ? own : hasBgPlate() ? 'bg' : own;
  }
  const BG_CYCLE = [GREEN, '#000000', '#ffffff', '#767676', 'checker'];
  function nextCompBg() {   // V: the next colour / checker of the compare bar (the same background as its picker)
    const v = V(), c = v.compare.bg;
    const cur = c.checker ? 'checker' : String(c.color).toLowerCase();
    const n = BG_CYCLE[(BG_CYCLE.indexOf(cur) + 1) % BG_CYCLE.length];
    if (n === 'checker') c.checker = true; else { c.checker = false; c.color = n; }
    try { localStorage.setItem('md_cmp_bg', JSON.stringify(c)); } catch (e) { /* no storage */ }
    if (v.syncCompareUi) v.syncCompareUi();
    return (BG_LABEL[n] || n) + (compBgName() === 'bg' ? ' (teraz widać BG plate – kolor jako tło wybierz w porównaniu)' : '');
  }
  // the comp background as the MergeMatte preview names it ("#rrggbb" | "checker" | "bg")
  const compBgSpec = () => compBgName();
  // stage Final Touch, palette „MergeMatte” on: its preview over the Comp view too, not only over „Na tle” (user report
  // 2026-10-30: sliders changed nothing in Comp) – static/mergematte.js decides whether it applies
  const mmOver = (ctx, img) => { if (window.MD_MM && window.MD_MM.ready) window.MD_MM.drawOver(ctx, img, compBgSpec()); };
  const mmNoMatte = (f, m) => { if (window.MD_MM && window.MD_MM.ready) window.MD_MM.noMatte(f, m === 'loading'); };
  function compCanvas(img, ov, key, f) {
    let bg = compBgName(), bgImg = null;
    if (bg === 'bg') {   // the BG frame of this frame; green until it arrives (or when it cannot be read)
      const v = V();
      bgImg = v.getImage('bg', f, false);
      if (!bgImg) {
        if (!(v.frameErrors && v.frameErrors.has(v.frameKey('bg', f, false)))) v.loadFrame(f, () => { if (v.currentFrame === f) v.render(); }, 'bg', false);
        bg = GREEN;
      }
    }
    const ck = `${key}_${bgImg ? 'bg' : bg}`;
    if (S.compCache[ck]) return S.compCache[ck];
    const c = document.createElement('canvas'); c.width = img.width; c.height = img.height;
    const g = c.getContext('2d');
    if (bgImg) g.drawImage(bgImg, 0, 0, c.width, c.height);
    else if (bg === 'checker') { for (let y = 0; y < c.height; y += 16) for (let x = 0; x < c.width; x += 16) { g.fillStyle = ((x + y) / 16) % 2 ? '#999' : '#666'; g.fillRect(x, y, 16, 16); } }
    else { g.fillStyle = bg; g.fillRect(0, 0, c.width, c.height); }
    const gc = window.mdGpu && mdGpu.comp(img, ov, c, c.width, c.height);   // same pixels on the GPU, else the loop below
    if (gc) { putComp(ck, gc); return gc; }
    const b = g.getImageData(0, 0, c.width, c.height);
    const t = document.createElement('canvas'); t.width = img.width; t.height = img.height;
    const tg = t.getContext('2d'); tg.drawImage(img, 0, 0); const p = tg.getImageData(0, 0, t.width, t.height);
    tg.clearRect(0, 0, t.width, t.height); tg.drawImage(ov, 0, 0, t.width, t.height); const a = tg.getImageData(0, 0, t.width, t.height);
    window.mdLinComp(p.data, a.data, b.data);   // linear-light over, the same as the GPU shader (gpu_overlay.js)
    g.putImageData(b, 0, 0);
    putComp(ck, c);
    return c;
  }
  // ---- overlay look per layer (core / alpha / key): colour, opacity, fill or outline; kept in localStorage
  const OVS_DEFAULT = { core: { c: '#50a0ff', o: 45, line: false }, alpha: { c: '#50ff78', o: 45, line: false }, key: { c: '#ff78ff', o: 45, line: false } };
  S.ovs = (() => {
    let saved = {};
    try { saved = JSON.parse(localStorage.getItem('md_overlay_style') || '{}') || {}; } catch (e) { saved = {}; }
    const out = {};
    for (const k of Object.keys(OVS_DEFAULT)) out[k] = { ...OVS_DEFAULT[k], ...(saved[k] || {}) };
    return out;
  })();
  const hexRgb = (h) => { const n = parseInt(String(h).replace('#', ''), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; };
  // the Edge layer: '' = it has something to show here, else why not (the slider's tooltip)
  function edgeReason() {
    if (!S.obj || S.auxMode) return 'Wybierz obiekt';
    if (S.stage === ST.SAM3 || S.stage === ST.BRUSH) return chosenRun() ? '' : 'Obiekt nie ma jeszcze krawędzi – w palecie Obiekty wybrana maska to rdzeń + poprawki';
    if (S.stage === ST.ROTO) return viewAllowed('alpha') ? '' : 'Maska nie jest jeszcze zamieniona na krzywe';
    if (S.stage === ST.FINAL_TOUCH || S.stage === ST.EXPORT) return viewAllowed('alpha') ? '' : 'Brak wyniku do pokazania';
    return viewAllowed('alpha') ? '' : `${STAGE_NAME()[S.stage] || ''} jeszcze niepoliczony – „▶ Policz” albo „👁 Podgląd klatek”`;
  }
  function syncOverlayStyleUi() {
    const box = $('overlayStyle'); if (!box) return;
    if ($('layCore')) {
      const on = plateLayers() && !!S.obj && !S.auxMode;
      // Core = opacity only: never locked while an object is selected – the SAM 3.1 keys are drawn on this layer before any
      // core exists, and a remembered 0 with a locked slider hid them for good (user report 2026-12-08)
      const cOk = on, eWhy = on ? edgeReason() : '';
      // Edge turns on at 35 % when the object's current stage gets something to show – a frame preview or a whole result
      // computed now (user 2026-12-08); not on switching objects / stages (the key changes, nothing is forced)
      const ek = `${S.obj}|${S.stage}`;
      if (on && S._edgeWas && S._edgeWas.k === ek && S._edgeWas.why && !eWhy) setLayer('edge', LAYER_ON);
      S._edgeWas = on ? { k: ek, why: eWhy } : null;
      const uk = `${on}|${cOk}|${eWhy}|${S.layers.core}|${S.layers.edge}|${S.obj}`;
      if (uk === S._ovsUiLayer) return;
      S._ovsUiLayer = uk;
      const off = !on ? (S.view === 'none' ? (S.obj ? 'Widoki wyniku tylko na beauty' : 'Wybierz obiekt') : 'Warstwy działają na widoku Plate (Alpha / Comp pokazują samą maskę)') : '';
      const set = (l, ok, why, tip) => {
        const r = $(l === 'core' ? 'layCore' : 'layEdge'), btn = $(l === 'core' ? 'layCoreBtn' : 'layEdgeBtn'), val = $(l === 'core' ? 'layCoreVal' : 'layEdgeVal');
        r.disabled = !ok; btn.disabled = !ok; r.value = S.layers[l]; val.textContent = `${S.layers[l]}%`;
        btn.classList.toggle('on', ok && S.layers[l] > 0); btn.classList.toggle('disabled', !ok);
        btn.title = ok ? `${tip} Klik = wł. / wył.` : (off || why);
        r.title = ok ? `Krycie warstwy ${l === 'core' ? 'Core' : 'Edge'}` : (off || why);
      };
      set('core', cOk, 'Rdzeń jeszcze nie policzony – „▶▶ Przelicz nieaktualne”', 'Core – rdzeń + poprawki wybranego obiektu (obrys, gdy widać Edge).');
      set('edge', on && !eWhy, eWhy, 'Edge – pełna alfa maski bieżącej.');
      box.classList.toggle('disabled', !on);
    }
  }
  // a colour picker dragged: many `input` events – the view redrawn at most once per screen frame (user report 2026-10-29)
  let liveRaf = 0;
  const liveRender = () => { if (!liveRaf) liveRaf = requestAnimationFrame(() => { liveRaf = 0; if (V()) V().render(); }); };
  function wireOverlayStyle() {
    if (!$('overlayStyle')) return;
    if ($('layCore')) {
      for (const l of ['core', 'edge']) {
        const r = $(l === 'core' ? 'layCore' : 'layEdge');
        r.addEventListener('input', (e) => {
          S.layers[l] = +e.target.value; if (S.layers[l] > 0) S.layers[`${l}Last`] = S.layers[l];
          saveLayers(); S._ovsUiLayer = undefined; syncOverlayStyleUi(); liveRender();
        });
        $(l === 'core' ? 'layCoreBtn' : 'layEdgeBtn').addEventListener('click', () => {
          S.layers[l] = S.layers[l] > 0 ? 0 : (S.layers[`${l}Last`] || 50);
          saveLayers(); S._ovsUiLayer = undefined; syncOverlayStyleUi(); if (V()) { preloadOverlays(V().currentFrame, 0); V().render(); }
        });
      }
    }
  }
  // mask -> coloured canvas (full alpha; opacity is applied when drawing). line = outline 2 px (inner + outer edge pixel)
  function tintCanvas(ov, rgb, key, line = false) {
    const ck = `tint_${key}_${rgb.join()}_${line ? 'l' : 'f'}`;
    if (S.compCache[ck]) return S.compCache[ck];
    const gc = window.mdGpu && (line ? mdGpu.line(ov, rgb) : mdGpu.tint(ov, rgb));   // same pixels on the GPU, else the loop below
    if (gc) { putComp(ck, gc); return gc; }
    const c = document.createElement('canvas'); c.width = ov.naturalWidth || ov.width; c.height = ov.naturalHeight || ov.height;
    const g = c.getContext('2d'); g.drawImage(ov, 0, 0);
    const d = g.getImageData(0, 0, c.width, c.height); const p = d.data; const W = c.width, H = c.height;
    if (line) {
      const m = new Uint8Array(W * H);
      for (let i = 0, j = 0; i < p.length; i += 4, j++) m[j] = p[i] > 127 ? 1 : 0;
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const j = y * W + x, v = m[j];
        const edge = (x > 0 && m[j - 1] !== v) || (x < W - 1 && m[j + 1] !== v) || (y > 0 && m[j - W] !== v) || (y < H - 1 && m[j + W] !== v);
        const i = j * 4; p[i] = rgb[0]; p[i + 1] = rgb[1]; p[i + 2] = rgb[2]; p[i + 3] = edge ? 255 : 0;
      }
    } else {
      for (let i = 0; i < p.length; i += 4) { const a = p[i]; p[i] = rgb[0]; p[i + 1] = rgb[1]; p[i + 2] = rgb[2]; p[i + 3] = a; }
    }
    g.putImageData(d, 0, 0);
    putComp(ck, c);
    return c;
  }
  // the Alpha view = the alpha channel itself, black / white (user decision 2026-10-22), opaque, no overlay colour
  function bwCanvas(ov, key) {
    const ck = `bw_${key}`;
    if (S.compCache[ck]) return S.compCache[ck];
    const gc = window.mdGpu && mdGpu.bw(ov);
    if (gc) { putComp(ck, gc); return gc; }
    const c = document.createElement('canvas'); c.width = ov.naturalWidth || ov.width; c.height = ov.naturalHeight || ov.height;
    const g = c.getContext('2d'); g.drawImage(ov, 0, 0);
    const d = g.getImageData(0, 0, c.width, c.height); const p = d.data;
    for (let i = 0; i < p.length; i += 4) { const a = p[i] * p[i + 3] / 255; p[i] = p[i + 1] = p[i + 2] = a; p[i + 3] = 255; }
    g.putImageData(d, 0, 0);
    putComp(ck, c);
    return c;
  }
  const alphaBw = () => S.view === 'alpha' && !!S.obj && !S.auxMode;
  // core / alpha of the selected object = its own colour (palette row); the key layer keeps its own (pink)
  const layerColor = (layer) => (S.obj && (layer === 'core' || layer === 'alpha') ? objColor(S.obj) : S.ovs[layer].c);
  // brush strokes as ONE flat layer: drawn opaque on a scratch canvas with the view's transform, then laid over the view
  // once with `alpha` – overlapping strokes no longer add up to a darker, "more opaque" look (user report 2026-10-30)
  function flatDraw(ctx, alpha, fn) {
    const c = ctx.canvas;
    const off = S.flatCanvas || (S.flatCanvas = document.createElement('canvas'));
    if (off.width !== c.width || off.height !== c.height) { off.width = c.width; off.height = c.height; }
    const g = off.getContext('2d');
    g.setTransform(1, 0, 0, 1, 0, 0); g.globalCompositeOperation = 'source-over'; g.clearRect(0, 0, off.width, off.height);
    g.setTransform(ctx.getTransform());
    fn(g);
    ctx.save(); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.globalAlpha = alpha; ctx.drawImage(off, 0, 0); ctx.restore();
  }
  function strokeOnto(g, st, k) {   // one brush stroke (fillStyle / strokeStyle set by the caller)
    if (st.p.some((q) => q.length >= 3)) { drawVarStroke(g, st.p, k, st.radius_px); return; }   // Z23: radius per point (pen)
    g.lineWidth = 2 * st.radius_px * k; g.lineCap = 'round'; g.lineJoin = 'round';
    g.beginPath(); st.p.forEach((q, i) => (i ? g.lineTo(q[0] * k, q[1] * k) : g.moveTo(q[0] * k, q[1] * k)));
    if (st.p.length === 1) g.lineTo(st.p[0][0] * k + 0.01, st.p[0][1] * k);
    g.stroke();
  }
  function drawTinted(ctx, ov, layer, cacheKey, w, h, x = 0, y = 0) {
    if (layer === 'alpha' && alphaBw()) { ctx.drawImage(bwCanvas(ov, cacheKey), x, y, w, h); return; }
    const lay = (layer === 'core' || layer === 'edge') && plateLayers();   // UI v5 layers: own opacity, Core outline over Edge
    const st = lay ? { o: S.layers[layer], line: layer === 'core' && !!S._coreLine } : S.ovs[layer];
    const col = layerColor(layer === 'edge' ? 'alpha' : layer);
    const prev = ctx.globalAlpha;
    ctx.globalAlpha = st.line ? Math.max(st.o, 60) / 100 : st.o / 100;   // an outline below 60 % is hard to see
    try { ctx.drawImage(tintCanvas(ov, hexRgb(col), cacheKey, st.line), x, y, w, h); } finally { ctx.globalAlpha = prev; }
  }
  // Z8: the mask layer at plate resolution on the plate-tile chunks (when all are loaded), else the proxy overlay `ov`
  function drawLayer(ctx, kind, ov, layer, f, img) {
    const T = S.view !== 'comp' ? tileOverlays(kind, f) : null;
    if (T) {
      const kp = T.reg.kp;
      for (const { c, img: t } of T.tiles) drawTinted(ctx, t, layer, `${S.obj}_${kind}${grpTok()}_tile_${c.x}_${c.y}_${c.w}_${c.h}_${f}`, c.w / kp, c.h / kp, c.x / kp, c.y / kp);
      return;
    }
    if (ov) drawTinted(ctx, ov, layer, `${S.obj}_${kind}${S.viewRun && kind === 'alpha' ? '@' + S.viewRun : ''}${grpTok()}_${f}`, img.width, img.height);
  }
  // ---- other computed objects as extra overlay layers (user idea 2026-10-15): own colour, opacity, on/off per object;
  // alpha of the active version, else the core. Kept in localStorage per object name; drawn under the selected object.
  // away from the selected object's defaults (core blue, alpha green, key pink – OVS_DEFAULT)
  const OTHER_COLORS = ['#ffb020', '#ff4040', '#ffe14d', '#3ee0ff', '#b18cff', '#ffffff', '#c08040', '#4dffb5'];
  function othersCfg() {
    if (!S.othersCfg) {
      let saved = {};
      try { saved = JSON.parse(localStorage.getItem('md_other_layers') || '{}') || {}; } catch (e) { saved = {}; }
      S.othersCfg = { on: saved.on !== false, open: saved.open !== false, per: saved.per || {}, pos: saved.pos || null, fold: saved.fold || {},
        pinned: saved.pinned !== false };   // UI v4: pinned to the right edge of the viewer by default (not over the image)
    }
    return S.othersCfg;
  }
  function saveOthersCfg() { try { localStorage.setItem('md_other_layers', JSON.stringify(S.othersCfg)); } catch (e) { /* storage blocked */ } }
  const otherKind = (o) => (o.has && o.has.final ? 'alpha' : 'core');
  function otherObjs() {   // computed objects other than the selected one, depth order (a group = its members, drawn as themselves)
    // Cleanup (2026-11-15): there is no selected cut-out object – the one picked in Wycinanie is an object like the
    // others (it showed „brak wyniku” without its eye / opacity)
    return (S.objects || []).filter((o) => (o.name !== S.obj || isCleanMode()) && !isGroup(o) && o.has && (o.has.final || o.has.core));
  }
  // a selected group shows only its own overlay (the composition), not its members (user request 2026-10-29)
  function inSelGroup(name) {
    const sel = objByName(S.obj);
    return isGroup(sel) && ((sel.group_info || {}).members || []).some((m) => m.member === name);
  }
  const drawnOthers = () => otherObjs().filter((o) => !inSelGroup(o.name));
  // a new object / group gets a colour no other one has (user request 2026-10-29): an unused one of OTHER_COLORS picked
  // at random, then a random hue as far as possible from the hues in use
  function freshColor(used) {
    const free = OTHER_COLORS.filter((c) => !used.has(c) && !Object.values(OVS_DEFAULT).some((d) => d.c === c));
    if (free.length) return free[Math.floor(Math.random() * free.length)];
    const hue = (c) => { const [r, g, b] = hexRgb(c).map((x) => x / 255), mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn;
      if (!d) return -1; const h = mx === r ? ((g - b) / d) % 6 : mx === g ? (b - r) / d + 2 : (r - g) / d + 4; return (h * 60 + 360) % 360; };
    const hs = [...used].map(hue).filter((h) => h >= 0);
    let best = Math.random() * 360, bestD = -1;
    for (let i = 0; i < 36; i++) {
      const h = Math.random() * 360, dd = hs.length ? Math.min(...hs.map((x) => Math.min(Math.abs(x - h), 360 - Math.abs(x - h)))) : 180;
      if (dd > bestD) { bestD = dd; best = h; }
    }
    const f = (n) => { const k = (n + best / 30) % 12, a = 0.85 * Math.min(0.55, 1 - 0.55); return Math.round(255 * (0.55 - a * Math.max(-1, Math.min(k - 3, 9 - k, 1)))).toString(16).padStart(2, '0'); };
    return `#${f(0)}${f(8)}${f(4)}`;
  }
  function otherStyle(o) {
    const cfg = othersCfg();
    if (!cfg.per[o.name]) {
      const used = new Set(Object.values(cfg.per).map((x) => x.c));
      cfg.per[o.name] = { c: freshColor(used), o: 40, vis: true };
      saveOthersCfg();   // the colour stays the same when the selection changes
    }
    return cfg.per[o.name];
  }
  // the selected object / group is drawn in ITS colour (the one of its palette row), not one colour for every object
  const objColor = (name) => otherStyle(objByName(name) || { name }).c;
  // UI v5: the cut-out shows the other objects only on Plate (Cleanup keeps its own look of them)
  const othersVisibleIn = () => (isCleanMode() ? S.view === 'none' : plateLayers());
  // the mask chosen for an object in the Objects palette („Do grupy z:” / its own mask): token for the cache key
  function chosenTok(o) {
    const mi = o && (o.group ? memberInfo(o) : o.mask_info);
    return mi ? `${mi.source || ''}~${mi.run || ''}${mi.own === false ? '~d' : ''}` : 'x';
  }
  function otherOverlay(o, f) {
    if (!isCleanMode()) {   // the cut-out: the chosen mask (GET …/frame?view=chosen), drawn as an outline
      const t = chosenTok(o);
      return loadOverlay(`${o.name}_chosen_${t}_${f}`, `/api/object/${encodeURIComponent(o.name)}/frame/${f}?view=chosen&c=${encodeURIComponent(t)}`);
    }
    const kind = otherKind(o);   // same cache key / URL as overlayFor() when that object is selected (no version / export)
    return loadOverlay(`${o.name}_${kind}_${f}`, `/api/object/${encodeURIComponent(o.name)}/frame/${f}?view=${kind}`);
  }
  // the selected object's run of its chosen mask when that is NOT core + fixes (the Edge layer of the Select phase)
  function chosenRun() {
    const o = objByName(S.obj); if (!o) return '';
    const mi = o.group ? memberInfo(o) : o.mask_info;
    if (!mi || !mi.run || mi.run === 'core' || mi.source === 'core') return '';
    return mi.run;
  }
  function chosenMatte(f) {
    if (!chosenRun()) return null;
    const o = objByName(S.obj), t = chosenTok(o), key = `${S.obj}_chosen_${t}_${f}`;
    const ov = loadOverlay(key, `/api/object/${encodeURIComponent(S.obj)}/frame/${f}?view=chosen&c=${encodeURIComponent(t)}`);
    if (ov && ov !== 'missing') return { img: ov, key, kind: 'alpha' };
    return ov === 'missing' ? null : 'loading';
  }
  // the Edge layer = the full alpha of the current mask (a stage showing only the core has no edge)
  function edgeLayerMatte(f) {
    if (!S.obj || S.auxMode) return null;
    if (S.stage === ST.SAM3 || S.stage === ST.BRUSH || S.stage === ST.PLATES) return chosenMatte(f);
    const m = matteFor(f);
    if (!m || m === 'loading') return m;
    return m.kind === 'alpha' ? m : null;
  }
  // Groups (PLAN_GROUP_COMPOSE, user decisions 2026-10-29): a group is its own entry of the palette (kind "group",
  // `group_info` = members, „Do grupy z:”, seam, whole results); members compute on their own and are drawn as
  // themselves. Selecting the group opens its stages (the whole recompute, band, Final Touch) like an object.
  const objByName = (n) => (S.objects || []).find((x) => x.name === n);
  const isGroup = (o) => !!(o && o.kind === 'group');
  const selGroup = () => null;   // no whole drawn for the selected object: it shows its own layers (a group: its own)
  function seamOf(p) {
    const v = (objByName(p) || {}).seam_px;
    return v === undefined || v === null || !Number.isFinite(+v) ? 4 : Math.max(0, Math.min(40, Math.round(+v)));
  }
  // the composition of a group (members' „Do grupy z:” alphas + seams) – GET /api/group/{g}/frame/{f}
  const wholeKey = (p, f) => `${p}_grp_s${seamOf(p)}_${f}`;
  const wholeUrl = (p, f) => `/api/group/${encodeURIComponent(p)}/frame/${f}?s=${seamOf(p)}`;
  const wholeOverlay = (p, f) => loadOverlay(wholeKey(p, f), wholeUrl(p, f));
  // the whole of the selected group in the current view: core view = the core (stage 2: the mask 1+2), alpha = the version shown
  const selWholeSrc = () => (coreView() ? (S.stage === ST.BRUSH && S.info && S.info.has && S.info.has.core_fix ? 'core_fix' : 'core') : 'alpha');
  function ensureOthers(f) {
    const cfg = othersCfg(); if (!cfg.on || !othersVisibleIn()) return;
    for (const o of drawnOthers()) if (otherStyle(o).vis) otherOverlay(o, f);
  }
  function drawOthers(ctx, img, f, clip = null) {
    const cfg = othersCfg(); if (!cfg.on || !othersVisibleIn()) return;
    if (!isCleanMode()) {   // UI v5: a thin outline of each chosen mask, never over the selected object (`clip`)
      const list = drawnOthers().filter((o) => otherStyle(o).vis).map((o) => [o, otherOverlay(o, f)]).filter(([, ov]) => ov && ov !== 'missing');
      if (!list.length) return;
      const W = list[0][1].naturalWidth || list[0][1].width, Hh = list[0][1].naturalHeight || list[0][1].height;
      const off = S.othersCanvas || (S.othersCanvas = document.createElement('canvas'));
      if (off.width !== W || off.height !== Hh) { off.width = W; off.height = Hh; }
      const g = off.getContext('2d'); g.globalCompositeOperation = 'source-over'; g.clearRect(0, 0, W, Hh);
      for (const [o, ov] of list.slice().reverse()) g.drawImage(tintCanvas(ov, hexRgb(otherStyle(o).c), `${o.name}_chosen_${chosenTok(o)}_${f}`, true), 0, 0, W, Hh);
      if (clip) { g.globalCompositeOperation = 'destination-out'; g.drawImage(clip, 0, 0, W, Hh); g.globalCompositeOperation = 'source-over'; }
      const pa = ctx.globalAlpha; ctx.globalAlpha = 0.9;
      try { ctx.drawImage(off, 0, 0, img.width, img.height); } finally { ctx.globalAlpha = pa; }
      return;
    }
    for (const o of drawnOthers().slice().reverse()) {   // farthest first, the one closest to the camera on top
      const st = otherStyle(o); if (!st.vis || st.o <= 0) continue;
      const ov = otherOverlay(o, f); if (!ov || ov === 'missing') continue;
      const pa = ctx.globalAlpha; ctx.globalAlpha = st.o / 100;
      try { ctx.drawImage(tintCanvas(ov, hexRgb(st.c), `${o.name}_${otherKind(o)}_${f}`, false), 0, 0, img.width, img.height); }
      finally { ctx.globalAlpha = pa; }
    }
  }
  async function refreshOthersHas() {   // `has` of the other objects may have changed (computed while selected)
    try {
      const d = await api('GET', '/api/objects');
      const by = Object.fromEntries(d.objects.map((o) => [o.name, o]));
      for (const o of S.objects || []) if (by[o.name]) o.has = by[o.name].has;
    } catch (e) { /* keep the old state */ }
    renderOthersPanel();
  }
  // floating palette (user request 2026-10-15): dragged by its header (⠿), position kept in md_other_layers, always inside the view
  // Floating palette over the view: dragged by its header (`head` selector), kept inside the view (also after a resize),
  // double click on the header = back to its CSS corner. pos = {get(), set(pos|null)} (the caller stores it).
  function placeFloating(box, w, p) {
    if (!p || box.style.display === 'none' || box.classList.contains('ol-pinned')) return;   // a pinned palette is not moved
    const maxX = Math.max(0, w.clientWidth - box.offsetWidth), maxY = Math.max(0, w.clientHeight - box.offsetHeight);
    box.style.left = `${Math.min(Math.max(0, p.x), maxX)}px`; box.style.top = `${Math.min(Math.max(0, p.y), maxY)}px`;
    box.style.right = 'auto'; box.style.bottom = 'auto';   // a palette anchored at the bottom (mb-palette) kept its CSS bottom and stretched
  }
  function makeFloating(box, w, head, pos) {
    for (const ev of ['mousedown', 'wheel', 'dblclick', 'contextmenu']) box.addEventListener(ev, (e) => e.stopPropagation());
    box.addEventListener('mousedown', (e) => {
      if (e.button !== 0 || !e.target.closest(head) || e.target.closest('input, button, label') || box.classList.contains('ol-pinned')) return;
      e.preventDefault();
      const b = box.getBoundingClientRect(), wr = w.getBoundingClientRect();
      const dx = e.clientX - b.left, dy = e.clientY - b.top;
      box.classList.add('dragging');
      let moved = false;   // a plain click on the head (no drag) saved {0,0} – the palette jumped to the corner on reload
      const move = (ev) => { moved = true; placeFloating(box, w, { x: ev.clientX - wr.left - dx, y: ev.clientY - wr.top - dy }); };
      const up = () => {
        document.removeEventListener('mousemove', move); document.removeEventListener('mouseup', up);
        box.classList.remove('dragging');
        if (moved) pos.set({ x: parseFloat(box.style.left) || 0, y: parseFloat(box.style.top) || 0 });
      };
      document.addEventListener('mousemove', move); document.addEventListener('mouseup', up);
    });
    box.addEventListener('dblclick', (e) => {
      if (!e.target.closest(head) || e.target.closest('input, button, label')) return;
      pos.set(null); box.style.left = ''; box.style.top = ''; box.style.right = ''; box.style.bottom = '';
    });
    if (window.ResizeObserver) new ResizeObserver(() => placeFloating(box, w, pos.get())).observe(w);
    if (window.MD_FOLD) window.MD_FOLD.attach(box, head);   // collapse ▾ – one script for every floating palette (static/palette_fold.js)
  }
  const othersPos = { get: () => othersCfg().pos, set: (p) => { othersCfg().pos = p; saveOthersCfg(); } };
  function placeOthersPanel(box, w) { placeFloating(box, w, othersCfg().pos); }
  // UI v4 (docs/PLAN_UI_PROSTY.md p. 4): the Objects palette pinned = a column at the right edge of the viewer, beside the
  // canvas (#viewportArea gets .ol-dock, the canvas wrapper shrinks – its ResizeObserver refits the image); 📌 unpins it
  // back into a floating palette over the image (position kept in md_other_layers like before)
  function dockOthersPanel(box) {
    const area = $('viewportArea'), w = $('canvasWrapper'); if (!area || !w) return;
    const pin = othersCfg().pinned !== false && box.style.display !== 'none';
    box.classList.toggle('ol-pinned', pin);
    area.classList.toggle('ol-dock', pin);
    if (pin) {
      if (box.parentNode !== area) area.appendChild(box);
      box.style.left = ''; box.style.top = ''; box.style.right = ''; box.style.bottom = '';
    } else if (box.parentNode !== w) w.appendChild(box);
  }
  // Layers panel (user request 2026-10-15, "like Photoshop"): ALL objects in depth order (top = closest to the camera),
  // the selected one highlighted, groups 🔗 with their members under them. Click = select; drag onto a group row = into
  // the group, onto the middle of an object = a new group, onto the upper / lower edge = depth order; eye / colour /
  // opacity = the mask of the other computed objects drawn under the selected one.
  function seamRow(g) {   // under the last member of a group: the seam of its composition (↻ on its whole recompute)
    const sv = seamOf(g);
    return `<div class="ol-seam" data-p="${esc(g)}" title="Szew grupy „${esc(g)}”: szczelina między maskami członków do ~2 × tej wartości jest zalewana w złożeniu grupy (zewnętrzny obrys bez zmian). Zmiana = ↻ na przeliczeniu całości">
        <span class="ol-seam-l">⟷ szew</span><input type="range" class="ol-seam-r" min="0" max="40" step="1" value="${sv}"><span class="ol-seam-v">${sv} px</span></div>`;
  }
  const SRC_LABEL = { core: 'Rdzeń + poprawki', matanyone: 'MatAnyone2', videomama: 'VideoMaMa', vitmatte: 'ViTMatte', ltx: 'LTX-2.5', version: 'wersja', final_touch: 'Final Touch', roto: 'Roto' };
  function memberInfo(o) {   // this member's entry in its group's payload (what it brings, what it can pick)
    const g = objByName(o.group); const gi = g && g.group_info;
    return gi ? (gi.members || []).find((m) => m.member === o.name) || null : null;
  }
  // stage 5 named after the engine of the member's result (BiRefNet / ViTMatte, server field `engine`)
  function srcLabel(mi, source) {
    const a = (mi.available || []).find((x) => x.source === source);
    return source === 'vitmatte' && a && a.engine ? EDGE_ENGINE_LABEL[a.engine] || a.engine : SRC_LABEL[source] || source;
  }
  function srcSelect(o) {   // „Do grupy z:” – only the results computed for this object; ↻ = stale; no result = the reason
    const mi = memberInfo(o); if (!mi) return '';
    const opts = (mi.available || []).map((a) => `<option value="${a.source}" ${a.source === mi.source ? 'selected' : ''}>${srcLabel(mi, a.source)}${a.valid ? '' : ' ↻'}</option>`);
    if (!(mi.available || []).some((a) => a.source === mi.source)) opts.unshift(`<option value="${esc(mi.source)}" selected>${srcLabel(mi, mi.source)}${mi.run ? ` ${esc(mi.run)}` : ' – brak'}</option>`);
    const tip = mi.why ? `${mi.why}` : `Do złożenia grupy „${o.group}” idzie ${srcLabel(mi, mi.source)}${mi.run && mi.run !== 'core' ? ` (${mi.run})` : ''}`;
    return `<select class="ol-src ${mi.run ? (mi.valid ? '' : 'stale') : 'missing'}" title="Do grupy z: ${esc(tip)}">${opts.join('')}</select>`;
  }
  // the mask of an object OUTSIDE a group (user 2026-11-15): the same picker as „Do grupy z:” (o.mask_info from GET
  // /api/objects) – the default when it joins a group and in Cleanup (removed / protected); not picked yet = the
  // active version / mask 1+2 as before
  function soloSelect(o) {
    const mi = o.mask_info; if (!mi || isGroup(o) || o.group) return '';   // also in Cleanup: the ONE place to pick it
    const opts = (mi.available || []).map((a) => `<option value="${a.source}" ${mi.own && a.source === mi.source ? 'selected' : ''}>${srcLabel(mi, a.source)}${a.valid ? '' : ' ↻'}</option>`);
    if (!mi.own) opts.unshift('<option value="" selected>domyślna (aktywna / rdzeń + poprawki)</option>');
    else if (!(mi.available || []).some((a) => a.source === mi.source)) opts.unshift(`<option value="${esc(mi.source)}" selected>${srcLabel(mi, mi.source)}${mi.run ? ` ${esc(mi.run)}` : ' – brak'}</option>`);
    const tip = mi.own ? (mi.why || `Maska obiektu: ${srcLabel(mi, mi.source)}${mi.run && mi.run !== 'core' ? ` (${mi.run})` : ''}`) : 'jeszcze nie wybrana – aktywna wersja albo rdzeń + poprawki';
    return `<select class="ol-src ${mi.own && !mi.run ? 'missing' : mi.own && !mi.valid ? 'stale' : ''}" title="Maska obiektu (domyślnie w grupie i w Czyszczeniu): ${esc(tip)}">${opts.join('')}</select>`;
  }
  // Cleanup mode (static/cleanup.js): 🧹 at the one thing being cleaned – a group or an object outside any group
  const isCleanMode = () => !!(window.MD_CLEANUP && window.MD_CLEANUP.mode === 'clean');
  function cleanMark(o) {
    const c = window.MD_CLEANUP;
    return isCleanMode() && o && c.target === o.name
      ? '<span class="ol-clean" title="Czyszczenie usuwa tę grupę (klik innego wiersza = zmień)">🧹</span>' : '';   // a group row (2026-11-15: icon only)
  }
  // a group folded in the palette (▸): its members and seam hidden (user request 2026-10-29), kept in md_other_layers
  const grpFolded = (g) => !!(othersCfg().fold || {})[g];
  // a member's own seam reach (user decision 2026-10-29: hair small, a dress large) next to „Do grupy z:” – dimmed while
  // it follows the group's seam; double click = back to the group's seam
  function memberSeam(o) {
    const mi = memberInfo(o); if (!mi) return '';
    const v = mi.seam_px != null ? mi.seam_px : seamOf(o.group);
    return `<span class="ol-mseam${mi.seam_own ? '' : ' inherit'}" title="Zasięg szwu ${esc(o.name)}: ${v} px${mi.seam_own ? '' : ' (jak szew grupy)'} – szczelina między nim a innym członkiem jest zalewana do ~(jego zasięg + zasięg sąsiada) px; mały dla włosów (prześwity przy twarzy zostają), duży dla sukni (zamyka szczelinę na styku). Dwuklik = jak szew grupy. Zmiana = ↻ na przeliczeniu całości"><input type="range" class="ol-mseam-r" min="0" max="40" step="1" value="${v}" title="Zasięg szwu ${esc(o.name)} (px)"><b>${v}</b></span>`;
  }
  // depth order of the palette with every group's members right under it (a member at another depth stays in its group)
  function paletteOrder(all) {
    const out = [], seen = new Set();
    for (const o of all) {
      if (seen.has(o.name) || (o.group && objByName(o.group))) continue;
      out.push(o); seen.add(o.name);
      if (isGroup(o) && !grpFolded(o.name)) for (const m of ((o.group_info || {}).members || [])) { const mo = objByName(m.member); if (mo) { out.push(mo); seen.add(mo.name); } }
    }
    return out;
  }
  function renderOthersPanel() {
    const w = $('canvasWrapper'); if (!w) return;
    let box = $('otherLayers');
    const all = S.objects || [];
    if (!all.length || !(V() && V().projectLoaded)) { if (box) { box.style.display = 'none'; dockOthersPanel(box); } return; }
    if (!box) {
      box = el(`<div class="other-layers" id="otherLayers"></div>`);
      w.appendChild(box);
      makeFloating(box, w, '.ol-head', othersPos);
    }
    box.style.display = '';
    box.classList.add('ol-cut');   // UI v5: one layout in both modes (no opacity, no depth numbers)
    const cfg = othersCfg();
    dockOthersPanel(box);
    const computed = new Set(otherObjs().map((o) => o.name));
    box.innerHTML = `<div class="ol-head" title="${cfg.pinned !== false ? 'Paleta przypięta do prawej krawędzi podglądu (📌 = odepnij)' : 'Przeciągnij, żeby przesunąć paletę (dwuklik = z powrotem w rogu)'}">
        <span class="ol-grip">⠿</span>
        <span class="ol-title">Obiekty (${all.filter((o) => !isGroup(o)).length})</span>
        <label class="ol-all" title="Pokaż maski innych policzonych obiektów (pod maską wybranego obiektu; w widoku Comp ukryte)">
          <input type="checkbox" id="olAll" ${cfg.on ? 'checked' : ''} title="Włącz / wyłącz maski innych obiektów na podglądzie"> maski innych</label>
        ${isCleanMode() ? '' /* Cleanup (user 2026-11-15): new objects / groups are made in Wycinanie */ : `<button type="button" class="ol-btn" id="olNew" title="Nowy obiekt">＋</button>
        <button type="button" class="ol-btn" id="olNewGrp" title="Nowa grupa – potem przeciągnij do niej obiekty (albo przeciągnij obiekt na środek innego)">🔗</button>`}
        <button type="button" class="ol-btn ol-pin ${cfg.pinned !== false ? 'active' : ''}" id="olPin" title="${cfg.pinned !== false ? 'Odepnij – pływająca paleta nad obrazem (przeciągnij za ⠿)' : 'Przypnij do prawej krawędzi podglądu – nie zasłania obrazu'}">📌</button>
      </div>` + paletteOrder(all).map((o) => {
        // Cleanup mode: the highlight follows what is cleaned (static/cleanup.js), not the cutting selection
        const cleanTgt = isCleanMode() ? (window.MD_CLEANUP.target || null) : undefined;
        const cur = cleanTgt === undefined ? o.name === S.obj : false;
        const cuOn = cleanTgt !== undefined && cleanTgt === o.name ? 'cu-on' : '';
        // a member of a group: switched on / off in the group's composition for now (user decision 2026-10-29); the
        // export takes the selected object / group (stage Eksport), not checkboxes
        const mOn = o.group ? (memberInfo(o) || {}).on !== false : true;
        const exp = o.group && !isGroup(o)
          ? `<input type="checkbox" class="ol-on" ${mOn ? 'checked' : ''} title="${mOn ? 'W złożeniu grupy' : 'Wyłączony z grupy'} „${esc(o.group)}” – odznacz, żeby na chwilę wyjąć obiekt z alphy grupy (i jej podglądu); zostaje członkiem">`
          : '<span></span>';
        if (isGroup(o)) {   // the group entry: its stages open on click; seam under its last member; 🗑 = ungroup
          const gi = o.group_info || {}, n = (gi.members || []).length;
          // the group's mask (user request 2026-11-30): its members' composition + seams, or a result computed on the
          // whole group – offered only when one exists; it is what exports take for the group
          const wr = gi.whole_results || [], sr = gi.stage_runs || {};
          const GM = { matanyone: 'MatAnyone2', videomama: 'VideoMaMa', vitmatte: edgeResultLabel(), ltx: 'LTX-2.5', final_touch: 'Final Touch' };
          // the group's OUTPUT (user decision 2026-12-06): what the export and Cleanup take; the stages always show their own
          // result (or their base while not computed), never this pick
          const whole = wr.length ? `<select class="ol-gmask" title="Wyjście grupy „${esc(o.name)}”: ta maska idzie do eksportu i do Czyszczenia – suma członków ze szwami albo wynik policzony na całej grupie. Etapy (Krawędź, Poprawki) zawsze pokazują swój własny wynik">`
            + `<option value=""${gi.mask ? '' : ' selected'}>wyjście: wg eksportu</option>`
            + `<option value="core"${gi.mask === 'core' ? ' selected' : ''}>wyjście: suma członków + szwy</option>`
            + wr.map((k) => `<option value="${esc(k)}"${gi.mask === k ? ' selected' : ''}>wyjście: ${esc(GM[k] || k)}${sr[k] ? ` · ${esc(sr[k])}` : ''}</option>`).join('')
            + '</select>' : '';
          const fold = grpFolded(o.name);
          return `<div class="ol-row grp grp-head ${cur ? 'cur' : ''} ${cuOn}" data-o="${esc(o.name)}" data-group="1" title="Grupa „${esc(o.name)}”: klik = jej etapy (przeliczenie całości, pas, Final Touch) · przeciągnij obiekt na ten wiersz = dodaj do grupy">
            <button type="button" class="ol-gfold" title="${fold ? 'Rozwiń grupę (pokaż członków)' : 'Zwiń grupę (ukryj członków)'}">${fold ? '▸' : '▾'}</button>${exp}<input type="color" class="ol-color" value="${otherStyle(o).c}" title="Kolor nakładki grupy „${esc(o.name)}” (gdy grupa jest wybrana)"><span class="ol-name">${cleanMark(o)}🔗 ${esc(o.name)}</span><span class="ol-status">członkowie: ${n}${whole ? ' ' : ''}${whole}</span>
            <button type="button" class="ol-del" title="Rozgrupuj „${esc(o.name)}” (członkowie zostają z wynikami; folder grupy z wynikiem całości – usunięty z dysku na stałe, z ostrzeżeniem)">🗑</button></div>` + (n && !fold ? '' : seamRow(o.name));
        }
        const g = o.group || null;
        const has = computed.has(o.name);
        const st = has ? otherStyle(o) : null;
        const inherit = false, selIn = false;
        // computed from the backlit („Rdzeń z” / „Krawędź z”, static/picture.js); the mask itself is named by the picker
        const bl = [o.core_from === 'backlit' ? 'rdzeń' : '', o.edge_from === 'backlit' ? 'krawędź' : ''].filter(Boolean).join(' + ');
        const kind = bl ? ` <span class="ol-bl" title="Z backlitu: ${bl}">BL</span>` : '';
        // UI v5 (2026-12-05): the cut-out lists names without depth numbers (the row order is the depth), members indented
        const name = `<span class="ol-name" title="${esc(o.name)} – głębia ${o.depth_order} (0 = najbliżej kamery)">${esc(o.name)}${kind}</span>`;   // the cleaned object: 🧹 on the left (2026-11-15)
        const offRow = has && !cur && !selIn && (!(st.vis && cfg.on) || inSelGroup(o.name));
        const own = has && !cur && !inherit && !selIn;   // its own eye / colour / opacity
        // UI v5: the cut-out draws the other objects as outlines – no opacity per object (Cleanup keeps it)
        const tail = '';   // UI v5: the other objects are outlines – no opacity per object (both modes)
        const eye = own
          ? `<button type="button" class="ol-eye" title="Pokaż / ukryj maskę obiektu ${esc(o.name)}${g ? ' z częściami' : ''}">${st.vis ? '👁' : '◌'}</button><input type="color" class="ol-color" value="${st.c}" title="Kolor maski ${esc(o.name)}${g ? ' i jego części' : ''}">`
          : cur ? `<button type="button" class="ol-eye ol-eye-sel" title="Pokaż / ukryj maskę wybranego obiektu na podglądzie (narzędzia – punkty, pędzel, strefy – zostają)">${S.hideSel ? '◌' : '👁'}</button>` +
            `<input type="color" class="ol-color ol-color-sel" value="${otherStyle(o).c}" title="Kolor nakładki ${esc(o.name)} (wybrany obiekt też jest rysowany w swoim kolorze)">`
          : `<span class="ol-eye ol-eye-off" title="${inherit ? `Kolor jak „${esc(g)}”` : 'Brak wyniku – nie ma czego pokazać'}"></span>` +
            (inherit && has && !selIn ? `<span class="ol-swatch" style="background:${st.c}" title="Kolor jak „${esc(g)}”"></span>` : '<span></span>');
        // group look (user request 2026-10-23): the main object left, its parts indented under it with a guide line
        const gcls = g ? 'grp grp-part' : '';
        const gi = g ? (objByName(g) || {}).group_info : null;
        const lastOf = !!(gi && (gi.members || []).slice(-1)[0] && gi.members.slice(-1)[0].member === o.name);
        const solo = !g && soloSelect(o) ? 'solo' : '';   // its mask picker takes a grid column (2026-11-15)
        return `<div class="ol-row ${cur ? 'cur' : ''} ${cuOn} ${gcls} ${solo} ${offRow ? 'off' : ''} ${mOn ? '' : 'grp-off'}" data-o="${esc(o.name)}" draggable="true"
            title="Klik = wybierz obiekt · przeciągnij na środek innego = nowa grupa z nim, na wiersz grupy 🔗 = do grupy${g ? ', poza listę = odłącz z grupy' : ''} · na górną / dolną krawędź = kolejność głębi (0 = najbliżej kamery)">
          ${cuOn ? '<span class="ol-drag ol-clean-ico" title="Czyszczenie usuwa ten obiekt (klik innego wiersza = zmień)">🧹</span>' : '<span class="ol-drag">⋮⋮</span>'}${exp}${eye}${name}${g ? srcSelect(o) + memberSeam(o) : soloSelect(o)}${tail}<button type="button" class="ol-del" title="Usuń obiekt ${esc(o.name)} (z potwierdzeniem)">🗑</button>
        </div>` + (lastOf ? seamRow(g) : '');
      }).join('');
    // the head is re-rendered: the shared collapse ▾ again (old md_other_layers `open: false` = folded until toggled)
    if (window.MD_FOLD) window.MD_FOLD.attach(box, '.ol-head', 'otherLayers', { initial: cfg.open === false, onChange: () => placeOthersPanel(box, w) });
    placeOthersPanel(box, w);
    const redraw = () => { saveOthersCfg(); V() && V().render(); };
    $('olAll').addEventListener('change', (e) => { cfg.on = e.target.checked; renderOthersPanel(); redraw(); });
    $('olPin').addEventListener('click', () => { cfg.pinned = cfg.pinned === false; saveOthersCfg(); renderOthersPanel(); });
    if ($('olNew')) $('olNew').addEventListener('click', () => newObjectDialog());
    if ($('olNewGrp')) $('olNewGrp').addEventListener('click', async () => {
      const name = await groupNameDialog(S.obj && !isGroup(objByName(S.obj)) && !(objByName(S.obj) || {}).group ? `${S.obj}_grp` : 'grupa');
      if (name) await makeGroup(name, S.obj && !isGroup(objByName(S.obj)) && !(objByName(S.obj) || {}).group ? [S.obj] : []);
    });
    box.querySelectorAll('.ol-on').forEach((cb) => {
      cb.addEventListener('mousedown', (e) => e.stopPropagation());
      cb.addEventListener('click', (e) => e.stopPropagation());
      cb.addEventListener('change', () => run('olOn', async () => {
        const n = cb.closest('.ol-row').dataset.o, o = objByName(n);
        await api('PUT', `/api/group/${encodeURIComponent(o.group)}/members/${encodeURIComponent(n)}/on`, { on: cb.checked });
        await refreshList(S.obj);   // the group's payload (members on) is in its overlay key: the composition reloads
        status(`„${n}” ${cb.checked ? 'z powrotem w' : 'wyłączony z'} grupy „${o.group}” – alpha grupy bez / z nim; przeliczenie całości (jeśli jest) ↻`, 'ok');
        if (V()) { preloadOverlays(V().currentFrame, 0); V().render(); }
      }));
    });
    box.querySelectorAll('.ol-gmask').forEach((sel) => {   // the group's mask (2026-11-30)
      sel.addEventListener('mousedown', (e) => e.stopPropagation());
      sel.addEventListener('click', (e) => e.stopPropagation());
      sel.addEventListener('change', () => run('olGmask', async () => {
        const g = sel.closest('.ol-row').dataset.o;
        await api('PUT', `/api/group/${encodeURIComponent(g)}`, { mask: sel.value });
        await refreshList(S.obj);
        if (S.obj === g) renderExportSource();
        status(`Grupa „${g}”: ${sel.value ? sel.options[sel.selectedIndex].text : 'wyjście wg źródła eksportu'} – tę maskę biorą eksport i Czyszczenie (etapy pokazują swoje wyniki)`, 'ok');
      }));
    });
    box.querySelectorAll('.ol-src').forEach((sel) => {
      sel.addEventListener('mousedown', (e) => e.stopPropagation());
      sel.addEventListener('click', (e) => e.stopPropagation());
      sel.addEventListener('change', () => run('olSrc', async () => {
        const n = sel.closest('.ol-row').dataset.o, o = objByName(n);
        if (!o.group) {   // an object outside a group: its own mask (2026-11-15)
          if (!sel.value) return;
          await api('PUT', `/api/object/${encodeURIComponent(n)}/mask_source`, { source: sel.value });
          await refreshList(S.obj);
          status(`„${n}”: maska ${srcLabel(o.mask_info || {}, sel.value)} – domyślnie w grupie i w Czyszczeniu`, 'ok');
          if (window.MD_CLEANUP && window.MD_CLEANUP.reload) window.MD_CLEANUP.reload();
          return;
        }
        await api('PUT', `/api/group/${encodeURIComponent(o.group)}/members/${encodeURIComponent(n)}/source`, { source: sel.value });
        await refreshList(S.obj);
        status(`„${n}” do grupy „${o.group}” z: ${memberInfo(o) ? srcLabel(memberInfo(o), sel.value) : SRC_LABEL[sel.value] || sel.value} – przeliczenie całości grupy (jeśli jest) ↻`, 'ok');
        // the member and the stage of its new source come up, so the preview shows the mask the group takes
        // the group itself selected: it stays selected, its composition reloads (the member's source is in the overlay
        // key, grpTok) – user request 2026-10-29
        if (S.obj === o.group) { if (V()) preloadOverlays(V().currentFrame, 0); }
        else if (n !== S.obj) await selectObject(n);   // the stage stays (UI v5, no jump to the source's stage)
        if (V()) V().render();
      }));
    });
    box.querySelectorAll('.ol-row[data-group]').forEach((row) => {
      const g = row.dataset.o;
      row.addEventListener('click', (e) => { if (!e.target.closest('input, button, select')) selectObject(g); });
      row.querySelector('.ol-del').addEventListener('click', (e) => { e.stopPropagation(); ungroupDialog(g); });
      row.querySelector('.ol-gfold').addEventListener('click', (e) => {
        e.stopPropagation(); cfg.fold = cfg.fold || {}; cfg.fold[g] = !cfg.fold[g]; saveOthersCfg(); renderOthersPanel();
      });
      const gc = row.querySelector('.ol-color');
      gc.addEventListener('click', (e) => e.stopPropagation());
      gc.addEventListener('input', (e) => { otherStyle(objByName(g)).c = e.target.value; liveRender(); });
      gc.addEventListener('change', redraw);
      const nm = row.querySelector('.ol-name');   // double click = rename, like an object (user request 2026-10-29)
      nm.title = 'Dwuklik: zmień nazwę grupy';
      nm.addEventListener('dblclick', (e) => { e.stopPropagation(); renameInline(nm, g); });
    });
    box.querySelectorAll('.ol-row:not([data-group])').forEach((row) => {
      const o = all.find((x) => x.name === row.dataset.o);
      const selEye = row.querySelector('button.ol-eye-sel');   // the selected object's own mask on / off (user request 2026-10-17)
      if (selEye) selEye.addEventListener('click', (e) => { e.stopPropagation(); S.hideSel = !S.hideSel; renderOthersPanel(); V() && V().render(); });
      const selCol = row.querySelector('.ol-color-sel');
      if (selCol) {
        selCol.addEventListener('click', (e) => e.stopPropagation());
        selCol.addEventListener('input', (e) => { otherStyle(o).c = e.target.value; liveRender(); });
        selCol.addEventListener('change', redraw);
      }
      const eye = row.querySelector('button.ol-eye:not(.ol-eye-sel)');
      if (eye) {
        const st = otherStyle(o);
        eye.addEventListener('click', (e) => { e.stopPropagation(); st.vis = !st.vis; renderOthersPanel(); redraw(); });
        row.querySelector('.ol-color').addEventListener('input', (e) => { st.c = e.target.value; liveRender(); });
        row.querySelector('.ol-color').addEventListener('change', redraw);
        const op = row.querySelector('.ol-op');
        if (op) op.addEventListener('input', (e) => { st.o = +e.target.value; row.querySelector('.ol-val').textContent = `${st.o}%`; redraw(); });
      }
      row.querySelector('.ol-del').addEventListener('click', (e) => { e.stopPropagation(); deleteObjectDialog(o.name); });
      // controls inside the row must not start a drag of the row (slider, colour)
      row.addEventListener('mousedown', (e) => { row.draggable = !e.target.closest('input, button, select'); });
      row.addEventListener('click', (e) => { if (!e.target.closest('input, button, select')) selectObject(o.name); });
      const nm = row.querySelector('.ol-name');
      if (nm) { nm.title = 'Dwuklik: zmień nazwę obiektu'; nm.addEventListener('dblclick', (e) => { e.stopPropagation(); renameInline(nm, o.name); }); }
    });
    box.querySelectorAll('.ol-mseam').forEach((w) => {
      const r = w.querySelector('.ol-mseam-r'), lab = w.querySelector('b');
      const n = w.closest('.ol-row').dataset.o, o = objByName(n);
      for (const ev of ['mousedown', 'click', 'dblclick']) w.addEventListener(ev, (e) => e.stopPropagation());
      r.addEventListener('input', () => { lab.textContent = r.value; });
      const save = (v) => run('olMSeam', async () => {
        await api('PUT', `/api/group/${encodeURIComponent(o.group)}/members/${encodeURIComponent(n)}/seam`, { seam_px: v });
        await refreshList(S.obj);   // the group's payload is in its overlay key: the composition reloads
        status(`Szew „${n}” w grupie „${o.group}”: ${v == null ? 'jak szew grupy' : v + ' px'} – złożenie grupy; przeliczenie całości (jeśli jest) ↻`, 'ok');
        if (V()) { preloadOverlays(V().currentFrame, 0); V().render(); }
      });
      r.addEventListener('change', () => save(+r.value));
      w.addEventListener('dblclick', () => save(null));
    });
    box.querySelectorAll('.ol-seam').forEach((row) => {
      const p = row.dataset.p, r = row.querySelector('.ol-seam-r'), lab = row.querySelector('.ol-seam-v');
      row.addEventListener('mousedown', (e) => e.stopPropagation());
      r.addEventListener('input', () => { lab.textContent = `${r.value} px`; });
      r.addEventListener('change', async () => {
        const v = +r.value;
        try {
          await api('PUT', `/api/group/${encodeURIComponent(p)}`, { seam_px: v });
          const po = objByName(p); if (po) po.seam_px = v;
          status(`Szew grupy „${p}”: ${v} px – złożenie grupy; przeliczenie całości (jeśli jest) ↻`, 'ok');
        } catch (er) { status(`Szew NIE zapisany: ${er.message}`, 'err'); r.value = seamOf(p); lab.textContent = `${seamOf(p)} px`; }
        if (V()) { preloadOverlays(V().currentFrame, 0); V().render(); }
      });
    });
    wireObjDrag(box, '.ol-row', 'o');
  }
  function note(t) {
    const n = $('canvasNote'); if (!n) return;
    n.style.display = t ? '' : 'none'; n.textContent = t || '';
    if (t) {   // always below the HUD row, also when it wraps (long „Maska: …”) – they overlapped (2026-10-17)
      const hud = $('canvasHud'), w = $('canvasWrapper');
      if (hud && w) n.style.top = `${Math.max(14, hud.getBoundingClientRect().bottom - w.getBoundingClientRect().top + 8)}px`;
    }
  }

  function plateSize() { const p = V() && V().projectData; return p ? [p.plate_w, p.plate_h] : null; }

  function drawOverlay() {
    const v = V(); if (!v) return;
    syncOverlayStyleUi();
    let img = v.getCurrentImage && v.getCurrentImage(); if (!img) { note(''); return; }
    if (S.view === 'comp' && S.obj && !S.auxMode && (v.activePlate || 'beauty') !== 'beauty') {   // RGB of the cut-out always from beauty
      const bf = v.currentFrame, bi = v.getImage('beauty', bf, false);
      if (!bi) { v.loadFrame(bf, () => { if (v.currentFrame === bf) v.render(); }, 'beauty', false); note('Wczytuję beauty…'); return; }
      img = bi;
    }
    const ps = plateSize(); if (!ps) return;
    const k = img.width / ps[0];
    const ctx = v.ctx;
    const f = v.currentFrame;
    ctx.save();
    try {
      ctx.translate(v.panX, v.panY); ctx.scale(v.zoom, v.zoom);
      let noteTxt = '';
      if (S.obj && !S.auxMode && S.holdC) {   // Z9: C held = the plate alone (stages 3–5)
        note('C: sam plate (bez nakładki)'); ctx.restore(); return;
      }
      // 🔧 Naprawa (the plates view, user 2026-12-14): the plate alone – damaged frames / alignment are judged on the
      // image, no object mask over it (the view's own drawings – exclusion box, residual map – are stage0.js hooks)
      if (S.stage === ST.PLATES && !cleanMode()) { note(''); ctx.restore(); return; }   // Cleanup entered straight from here draws its band points
      // cut-out on a comp background: the mask layers are skipped (they would tint the comp), the tools are still drawn –
      // brush strokes, polygons, zones, points, brush cursor (user report 2026-10-16: painting showed nothing in „Na tle”)
      updateMaskHud(f);   // „Maska: …” – also in the comp-background view
      if (cleanMode()) {   // Cleanup (user 2026-11-15: a stage's mask / version A of the cut-out showed over the patch):
        // only the other objects' masks (palette „maski innych”) and the C1 band points – nothing of the cut-out stages
        if (!(v.compareCoversView && v.compareCoversView())) drawOthers(ctx, img, f);
        if (window.MD_BANDPTS && window.MD_BANDPTS.ready) window.MD_BANDPTS.draw(ctx, img, k, f);
        note('');
        return;
      }
      const covers = !!(v.compareCoversView && v.compareCoversView());
      if (!covers) {
      if (alphaBw()) { ctx.fillStyle = '#000'; ctx.fillRect(0, 0, img.width, img.height); }   // black where there is no alpha
      // UI v5: on Plate the Edge layer (full alpha of the current mask) of the selected object; its mask (Edge, else the
      // core) clips the other objects' outlines
      const em = S.obj && !S.auxMode && plateLayers() && !S.hideSel ? edgeLayerMatte(f) : null;
      const emOk = !!(em && em !== 'loading');
      if (!alphaBw() && !S.auxMode) {
        let clip = emOk ? em.img : null;
        if (!clip && S.obj && plateLayers()) { const cm = overlayFor(coreKind(f), f); if (cm && cm !== 'missing') clip = cm; }
        drawOthers(ctx, img, f, clip);   // other computed objects, under the selected one
      }
      S._coreLine = emOk && S.layers.edge > 0;
      if (emOk && S.layers.edge > 0) drawTinted(ctx, em.img, 'edge', `edge_${em.key}`, img.width, img.height);
      // Alpha / Comp in a stage with its own mask = exactly the mask of the stage, the one „Maska: …” names (matteFor –
      // SAM 3.1 core, mask 1+2, the stage's version; user report 2026-10-22: stage SAM 3.1 showed the active soft alpha)
      const stageMask = stageMaskView();
      const sw = S.obj && !S.auxMode && (coreView() || (S.view === 'alpha' && !stageMask)) ? selGroup() : null;
      if (S.hideSel && S.obj && !S.auxMode) {   // 👁 off in the Objects palette: no mask of the selected object
        noteTxt = noteTxt || 'Maska wybranego obiektu ukryta – 👁 w palecie Obiekty';
      } else if (stageMask) {
        const m = matteFor(f);
        if (!m) noteTxt = S.matteNote || `Brak maski etapu w klatce ${f}`;
        if (S.view === 'comp' && (!m || m === 'loading')) mmNoMatte(f, m);   // the MergeMatte palette says why it shows nothing
        if (m && m !== 'loading') {
          if (S.view === 'comp') { ctx.drawImage(compCanvas(img, m.img, `stg_${m.key}`, f), 0, 0); mmOver(ctx, img); }
          else drawTinted(ctx, m.img, 'alpha', `stg_${m.key}`, img.width, img.height);
        }
      } else if (sw) {   // linked objects: one layer (whole + filled seam) in the selected layer's colour
        const src = selWholeSrc(), vr = src === 'alpha' && S.viewRun ? S.viewRun : '';
        const ov = wholeOverlay(sw, f, src, vr, S.obj);
        if (ov === 'missing') noteTxt = `Brak masek „${sw}” i jego części w klatce ${f}` + (src === 'alpha' ? '' : ` (${src === 'core' ? 'rdzeń' : 'rdzeń + poprawki'})`);
        else if (ov) drawTinted(ctx, ov, coreView() ? 'core' : 'alpha', wholeKey(sw, f, src, vr, S.obj), img.width, img.height);
        if (!noteTxt) noteTxt = `Grupa „${sw}” – całość ze szwem: ${src === 'core' ? 'rdzeń SAM 3.1' : src === 'core_fix' ? 'rdzeń + poprawki' : (vr ? `wersja ${vr} (${S.obj})` : 'aktywne wersje')}`;
      } else if (S.obj && !S.auxMode) {
        if (S.view === 'comp' || S.view === 'alpha') {
          const ov = overlayFor('alpha', f);
          if (ov === 'missing') noteTxt = `Brak wyniku w klatce ${f} – „▶ Przelicz MatAnyone2”${orFinal()}`;
          else if (ov) { const vk = S.viewRun ? '@' + S.viewRun : ''; if (S.view === 'comp') { ctx.drawImage(compCanvas(img, ov, `${S.obj}${vk}${exportCtx() ? '#x' : ''}_${f}`, f), 0, 0); mmOver(ctx, img); } else drawLayer(ctx, 'alpha', ov, 'alpha', f, img); }
        } else if (coreView()) {
          const kf = keyOf(f);   // in a key frame the result IS the key – show it, not the old core
          const ck = coreKind(f);  // stage 2: the mask 1+2 when „Zastosuj poprawki” made it
          // Final Touch: the core overlay shows base + this frame's hand corrections, like Alpha / Comp (user report 2026-10-24)
          const ftRef = null;   // UI v5: Final Touch = the Edge layer / Alpha / Comp (live strokes); Core = core + fixes
          const ftOv = ftRef ? ftLoad(ftRef, f) : null;
          if (ftOv && ftOv !== 'missing') drawTinted(ctx, ftOv.img, 'core', `core_${ftOv.key}`, img.width, img.height);
          // stage 2: core + this frame's brush fix drawn in the browser at once (brush.js liveMatte, as Final Touch)
          const b2 = !ftRef && S.stage === ST.BRUSH && window.MD_BRUSH && window.MD_BRUSH.ready ? window.MD_BRUSH.liveMatte(f) : null;
          if (b2) drawTinted(ctx, b2.img, 'core', `core_${b2.key}`, img.width, img.height);
          const ov = (ftOv && ftOv !== 'missing') || b2 ? null : overlayFor(ck, f);
          if (ov === 'missing') noteTxt = ck === 'core_fix' ? `Brak rdzenia + poprawek w klatce ${f} – „▶▶ Zastosuj poprawki”`
            : `Brak rdzenia w klatce ${f} – „▶▶ Przelicz nieaktualne”`;
          else if (ov) drawLayer(ctx, ck, ov, 'core', f, img);
          if (ck === 'core_fix' && !noteTxt && stageState('cotracker').state !== 'done') noteTxt = 'Rdzeń + poprawki nieaktualna (poprawki zmienione) – „▶▶ Zastosuj poprawki”';
          if (S.stage === ST.SAM3 && kf && kf.kind === 'correction') {
            for (const [kind, rgb] of [['delta_add', [60, 255, 90]], ['delta_remove', [255, 60, 80]]]) {
              const d = overlayFor(kind, f);
              if (d && d !== 'missing') { const pa = ctx.globalAlpha; ctx.globalAlpha = 0.85; ctx.drawImage(tintCanvas(d, rgb, `${S.obj}_${kind}_${f}`, true), 0, 0, img.width, img.height); ctx.globalAlpha = pa; }
            }
          }
        }
      }
      { const t = drawEdgePreview(ctx, img, f); if (t) noteTxt = noteTxt || t; }   // stage 3 / 5: edge band before computing
      { const t = drawLtxPreview(ctx, img, f); if (t) noteTxt = noteTxt || t; }    // stage LTX: band / re-limited result
      { const t = drawVmmPreview(ctx, img, f); if (t) noteTxt = noteTxt || t; }    // stage VideoMaMa: band / recomposed result
      { const t = drawStagePreview(ctx, img, f); if (t) noteTxt = t; }               // stages 3 / 4 / 5: preview of a few frames
      { const t = drawStageResultTint(ctx, img, f); if (t) noteTxt = noteTxt || t; }  // stages 3 / 4 / 7: „👁 alfa” elsewhere
      if (S.obj && !S.auxMode && S.cmpDiff) {   // comparison |A − B| (every view: the view tab is the user's, 2026-10-26)
        const c = S.cmpDiff;
        const d = loadOverlay(`${S.obj}_adiff@${c.a}~${c.b}_${f}`, `/api/object/${S.obj}/frame/${f}?view=alpha_diff&v=${c.a}&v2=${c.b}`);
        if (d && d !== 'missing') { const pa = ctx.globalAlpha; ctx.globalAlpha = 0.9; ctx.drawImage(tintCanvas(d, [255, 40, 40], `${S.obj}_adiff@${c.a}~${c.b}_${f}`), 0, 0, img.width, img.height); ctx.globalAlpha = pa; }
        noteTxt = noteTxt || `Różnica |A − B| ×3 (czerwone): ${c.a} − ${c.b}`;
      }
      if (S.obj && !S.auxMode && S.onion && (S.view === 'core' || S.view === 'alpha' || S.view === 'comp')) {   // Z9: onion skin ±1
        const kind = S.view === 'core' ? null : 'alpha';
        for (const [df, rgb] of [[-1, [255, 70, 70]], [1, [70, 140, 255]]]) {
          const g = f + df; if (g < v.firstFrame || g > v.lastFrame) continue;
          const kd = kind || coreKind(g);
          const ov = overlayFor(kd, g);
          if (ov && ov !== 'missing') { const pa = ctx.globalAlpha; ctx.globalAlpha = 0.9; ctx.drawImage(tintCanvas(ov, rgb, `${S.obj}_${kd}${kd === 'alpha' && S.viewRun ? '@' + S.viewRun : ''}_${g}`, true), 0, 0, img.width, img.height); ctx.globalAlpha = pa; }
        }
        noteTxt = noteTxt || `Onion skin: czerwony = F${f - 1}, niebieski = F${f + 1} (O wyłącza)`;
      }
      if (S.obj && !S.auxMode && S.flicker && versionStage()) {   // Z9: flicker map of the version (M)
        const fm = loadOverlay(`${S.obj}_flicker@${S.viewRun || S.activeRun || 'cur'}_all`, `/api/object/${S.obj}/frame/${f}?view=flicker${S.viewRun ? '&v=' + S.viewRun : ''}`);
        if (fm === 'missing') noteTxt = 'Brak mapy migotania – „Przelicz finalnie”';
        else if (fm) { const pa = ctx.globalAlpha; ctx.globalAlpha = 0.85; ctx.drawImage(fm, 0, 0, img.width, img.height); ctx.globalAlpha = pa; noteTxt = noteTxt || 'Mapa migotania wersji (INFERNO: jaśniej = krawędź bardziej migocze; M wyłącza)'; }
      }
      drawCandidates(ctx, img, k, f);   // Z10
      } else {   // cut-out on a background: the edge bands stay visible over it (user report 2026-10-17), no tinted alpha
        { const t = drawEdgePreview(ctx, img, f); if (t) noteTxt = noteTxt || t; }
        { const t = drawLtxPreview(ctx, img, f, true); if (t) noteTxt = noteTxt || t; }
        { const t = drawVmmPreview(ctx, img, f, true); if (t) noteTxt = noteTxt || t; }
        if (S.obj && !S.auxMode && S.flicker && versionStage()) {   // the flicker map, when ticked in this view
          const fm = loadOverlay(`${S.obj}_flicker@${S.viewRun || S.activeRun || 'cur'}_all`, `/api/object/${S.obj}/frame/${f}?view=flicker${S.viewRun ? '&v=' + S.viewRun : ''}`);
          if (fm && fm !== 'missing') { const pa = ctx.globalAlpha; ctx.globalAlpha = 0.85; ctx.drawImage(fm, 0, 0, img.width, img.height); ctx.globalAlpha = pa; }
        }
      }   // !covers
      if (window.MD_ZONES && window.MD_ZONES.ready) window.MD_ZONES.draw(ctx, img, k, f);   // zone keys / region / preview overlays
      if (window.MD_BANDPTS && window.MD_BANDPTS.ready) window.MD_BANDPTS.draw(ctx, img, k, f);   // stage band points
      if (window.MD_BRUSH && window.MD_BRUSH.ready) window.MD_BRUSH.draw(ctx, img, k, f);   // stage 2: brush corrections
      if (window.MD_FT && window.MD_FT.ready) window.MD_FT.draw(ctx, img, k, f);   // stage Final Touch: saved strokes
      if (window.MD_ROTO && window.MD_ROTO.ready) window.MD_ROTO.draw(f);   // stage Roto: the curves on their own canvas
      if (S.obj && !S.auxMode && S.stage === ST.EXPERIMENTS && S.zonePreview && S.zonePreview.f === f) {
        // stage Eksperymenty threshold-zone preview ("Podgląd (ta klatka)"): what the zone adds (green) / removes (red) on the core
        for (const [kind, rgb] of [['zone_add', [60, 255, 90]], ['zone_remove', [255, 60, 80]]]) {
          const d = overlayFor(kind, f);
          if (d && d !== 'missing') { const pa = ctx.globalAlpha; ctx.globalAlpha = 0.85; ctx.drawImage(tintCanvas(d, rgb, `${S.obj}_${kind}_${f}`, true), 0, 0, img.width, img.height); ctx.globalAlpha = pa; }
        }
      }
      if (!noteTxt && S.obj && versionStage() && S.viewRun) {
        const c = cmpStage() ? cmpCur() : null, w = c && (S.viewRun === c.a ? 'A' : S.viewRun === c.b ? 'B' : '');
        noteTxt = w ? `Oglądasz ${w}: ${S.viewRun} (aktywna ★: ${S.activeRun || '–'}) – ${w} drugi raz kończy porównanie`
          : `Wersja ${S.viewRun} (aktywna: ${S.activeRun || '–'}) – B wraca do aktywnej`;
      }
      note(noteTxt);
      const showEdge = !!(S.obj && !S.auxMode && S.stage === ST.EXPERIMENTS && S.edgeFix && !S.edgeFix.dismissed && expPvGet('edge', true));
      const lg = edgeLegendEl(); if (lg) lg.style.display = showEdge ? '' : 'none';
      if (showEdge) {
        const ep = edgePiecesFor(f);   // Z27 pkt 1: pieces of the proposed edge correction (red = halo, blue = cut)
        if (ep) {
          ctx.lineCap = 'round';
          for (const pc of ep) {
            const off = S.edgeFix.skip.has(pc.id);   // unchecked: stays visible (grey, dashed) so a click can re-check it
            const hot = S.edgeFix.hover === pc.id;
            ctx.lineWidth = (hot ? 5 : 3) / v.zoom;
            ctx.setLineDash(off ? [6 / v.zoom, 5 / v.zoom] : []);
            ctx.strokeStyle = off ? 'rgba(148,163,184,0.75)' : (pc.kind === 'halo' ? 'rgba(255,60,60,0.9)' : 'rgba(60,140,255,0.9)');
            ctx.beginPath(); pc.pts.forEach((q, i) => i ? ctx.lineTo(q[0] * k, q[1] * k) : ctx.moveTo(q[0] * k, q[1] * k)); ctx.stroke();
          }
          ctx.setLineDash([]);
        }
      }
      if (S.crops && S.stage === ST.SAM3 && S.showCrops) {
        ctx.lineWidth = 1 / v.zoom; ctx.strokeStyle = '#ffcc33';
        for (const s of S.crops) if (s.first <= f && f <= s.last) ctx.strokeRect(s.crop[0] * k, s.crop[1] * k, s.crop[2] * k, s.crop[3] * k);
      }
      // Final Touch with the GPU preview on screen: the alpha itself shows the strokes, no coloured paths over it
      const ftGpu = S.stage === ST.FINAL_TOUCH && window.MD_FT && window.MD_FT.ready && window.MD_FT.gpuLive && window.MD_FT.gpuLive(f);
      // one flat layer per colour (user report 2026-10-30: overlapping strokes looked darker, as if more opaque)
      const pendSt = ftGpu ? [] : (S.strokes[f] || []).concat(S.drawing && S.drawing.f === f ? [S.drawing] : []);
      for (const [mode, col, a] of [['add', '#50ff78', 0.6], ['remove', '#ff3c5a', 0.6], ['erase', '#cbd5e1', 0.55]]) {
        const sts = pendSt.filter((st) => st.mode === mode);
        if (sts.length) flatDraw(ctx, a, (g) => { g.fillStyle = g.strokeStyle = col; for (const st of sts) strokeOnto(g, st, k); });
      }
      for (const pg of (S.polys[f] || []).concat(S.poly && S.poly.f === f ? [S.poly] : [])) {
        ctx.strokeStyle = pg.mode === 'add' ? '#50ff78' : '#ff3c5a'; ctx.lineWidth = 1.5 / v.zoom;
        ctx.beginPath(); pg.p.forEach((q, i) => i ? ctx.lineTo(q[0] * k, q[1] * k) : ctx.moveTo(q[0] * k, q[1] * k));
        if (pg.closed) ctx.closePath(); ctx.stroke();
      }
      if (drawStage() && ['brush_add', 'brush_remove', 'brush_erase'].includes(S.tool)) {
        const c = S.resizing ? S.resizing.p : S.hover;   // Z23: brush reach before clicking / while resizing
        if (c) {
          ctx.save(); ctx.lineWidth = 1.5 / v.zoom; ctx.strokeStyle = S.tool === 'brush_add' ? '#50ff78' : S.tool === 'brush_erase' ? '#c4c4c8' : '#ff3c5a';
          // a pen stroke: the circle = the radius of the current pressure (as the stroke paints), else the brush size
          const lp = S.drawing && S.drawing.pen && !S.resizing ? S.drawing.p[S.drawing.p.length - 1] : null;
          const rr = lp && lp.length >= 3 ? lp[2] : S.radius;
          ctx.beginPath(); ctx.arc(c[0] * k, c[1] * k, rr * k, 0, 2 * Math.PI); ctx.stroke();
          if (S.resizing) { ctx.fillStyle = '#fff'; ctx.font = `${13 / v.zoom}px "IBM Plex Sans", sans-serif`; ctx.textAlign = 'center'; ctx.fillText(`${S.radius} px`, c[0] * k, c[1] * k); }
          ctx.restore();
        }
      }
      if (S.corrMark && S.corrMark.f === f) {
        const c = S.corrMark, r = 9 / v.zoom;
        ctx.save(); ctx.setLineDash([4 / v.zoom, 3 / v.zoom]); ctx.lineWidth = 2 / v.zoom;
        ctx.strokeStyle = c.mode === 'add' ? '#3cff5a' : '#ff3c50';
        ctx.beginPath(); ctx.arc(c.p[0] * k, c.p[1] * k, r, 0, 7); ctx.stroke(); ctx.restore();
      }
      if (S.stage === ST.SAM3) {
        const pf = kp(f), pts = S.points[pf] || [];
        pts.forEach((p, i) => {
          const x = p[0] * k, y = p[1] * k, r = 5 / v.zoom;
          const unsaved = (S.pointsDirty[pf] || S.pointsFailed[pf]) && !S.pointsBusy[pf];
          ctx.beginPath(); ctx.arc(x, y, r, 0, 7);
          ctx.fillStyle = unsaved ? '#f0703a' : (p[2] > 0 ? '#22dd55' : '#ff3355'); ctx.fill();
          ctx.lineWidth = 1.5 / v.zoom; ctx.strokeStyle = '#fff'; ctx.stroke();
          if (unsaved) { ctx.save(); ctx.setLineDash([3 / v.zoom, 3 / v.zoom]); ctx.strokeStyle = '#f0703a'; ctx.beginPath(); ctx.arc(x, y, r * 2, 0, 7); ctx.stroke(); ctx.restore(); }
          ctx.fillStyle = '#fff'; ctx.font = `${10 / v.zoom}px "IBM Plex Sans", sans-serif`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
          ctx.fillText(p[2] > 0 ? '+' : '−', x, y);
        });
      }
    } finally {
      ctx.restore();
    }
    if (window.MD_ZONES && window.MD_ZONES.ready) window.MD_ZONES.drawLoupe(ctx, img, k);   // screen space
  }

  // ------------------------------------------------------------------------------------------------ loading
  let stagesLast = null;        // an older, slower answer must not replace a newer one: its caller waits for the newer
  function loadStages() { const p = readStages(() => stagesLast !== p); stagesLast = p; return p; }
  async function readStages(superseded) {
    // the same object keeps its info while asking again (2026-10-21: null in between made the stage-5 zone form read
    // the stage engine as ViTMatte and move a BiRefNet zone to ViTMatte base)
    const o = S.obj;
    if (S.infoObj !== o) S.info = null;
    let info = null;
    if (o) { try { info = await api('GET', `/api/object/${o}/stages`); } catch (e) { info = null; } }
    else await null;            // no object: superseded() reads the promise loadStages() is only now getting
    if (superseded()) return stagesLast;
    if (S.obj === o) { S.info = info; S.infoObj = o; }
    renderStageBar(); updateViewTabs(); updateStageButtons(); renderSegsLane(); renderPointsPalette(); renderStageInfo(); renderExportSource(); renderEdgePalette(); renderLtxPalette(); renderVmmPalette(); renderExpPalette();
    renderCmp();   // the version list's "in use" reasons read stage_runs
    if (window.MD_BRUSH && window.MD_BRUSH.ready) window.MD_BRUSH.onStages();
    if (window.MD_FT && window.MD_FT.ready) window.MD_FT.onStages();
    if (window.MD_ROTO && window.MD_ROTO.ready) window.MD_ROTO.onStages();
    updateDelKeyBtn();   // every stage module calls loadStages after a key change
    if (window.MD_ZONES && window.MD_ZONES.ready && window.MD_ZONES.onStages) window.MD_ZONES.onStages();
    loadStagePreviews();
    window.dispatchEvent(new CustomEvent('md-object-stages', { detail: { name: S.obj, info: S.info } }));   // static/life.js
  }
  // matte of the selected object in frame f for the comp-background comparison (app.js bgComp): the final alpha, else
  // the key / core. { img, key, kind } | 'loading' | null (no object / no mask in this frame)
  // the stage's own result for the comparison „Na tle” (user report 2026-10-16: the cut-out always showed the active
  // version, whatever stage was picked): SAM3 = the SAM3 core / key, CoTracker = the mask 1+2, MatAnyone / ViTMatte / LTX
  // = that stage's version (else the mask the stage starts from), other stages = the viewed / active alpha as before
  // stage 5 with two engines (user request 2026-10-22): the mask of the engine picked in the HUD (default = the stage
  // engine) – its latest version on the current ViTMatte base; '' = not computed with that engine yet
  const vmEngine = () => S.vmPick || (S.info && S.info.edge_engine) || 'vitmatte';
  function vmRunFor(eng) {
    const b = (S.info && S.info.vitmatte_base) || 'matanyone';
    const sr = (S.info && S.info.stage_runs) || {};
    const mine = (S.runs || []).filter((r) => r.stage === 'vitmatte' && (r.edge_engine || 'vitmatte') === eng && (!r.base || r.base === b));
    const cur = sr[`vitmatte@${b}`] || (b === 'matanyone' ? sr.vitmatte : '');
    if (cur && mine.some((r) => r.run === cur)) return cur;
    mine.sort((x, y) => String(y.created_at || '').localeCompare(String(x.created_at || '')));
    return mine.length ? mine[0].run : '';
  }
  function stageAlphaRun() {
    const sr = (S.info && S.info.stage_runs) || {};
    if (S.stage === ST.MATANYONE) return sr.matanyone || '';
    if (S.stage === ST.VITMATTE) {   // no ViTMatte version yet: its base (MatAnyone of stage 3, or the mask 1+2 = '')
      const b = (S.info && S.info.vitmatte_base) || 'matanyone';
      return vmRunFor(vmEngine()) || (b === 'matanyone' ? sr.matanyone || '' : b === 'videomama' ? sr.videomama || '' : '');
    }
    if (S.stage === ST.LTX) return sr.ltx || '';
    if (S.stage === ST.VIDEOMAMA) return sr.videomama || '';
    return null;   // not a stage with its own version
  }
  // „Maska: …” next to the HUD mode (user request 2026-10-17): which mask the preview shows right now – the stage's
  // version with its frames, the mask 1+2 / SAM3 core, or a stage preview – and when the version misses this frame
  const STAGE_NAME = () => ({ [ST.MATANYONE]: 'MatAnyone2', [ST.VIDEOMAMA]: 'VideoMaMa', [ST.VITMATTE]: 'ViTMatte', [ST.LTX]: 'LTX-2.5' });
  function updateMaskHud(f) {
    const el = $('hudMask');
    if (!el) return;
    let txt = '', warn = false;
    if (S.obj && !S.auxMode && V() && V().projectLoaded && S.viewRun && (S.view === 'alpha' || S.view === 'comp')) {
      txt = `Maska: wersja ${S.viewRun} (wybrana z listy wersji)`;
    } else if (S.obj && !S.auxMode && V() && V().projectLoaded) {
      const has12 = S.info && S.info.has && S.info.has.core_fix;
      const st = spvStage(); const m = spvOf(st);
      const run = stageAlphaRun();
      if (m && (m.frames || []).includes(f) && spvWanted(st)) {
        txt = `Maska: podgląd ${spvLabel(st)} F${m.frames[0]}–${m.frames[m.frames.length - 1]} (nie wynik etapu)${m.stale ? ' · nieaktualny' : ''}`;
        warn = !!m.stale;
      } else if (S.stage === ST.SAM3) txt = 'Maska: rdzeń SAM 3.1';
      else if (S.stage === ST.BRUSH) txt = has12 ? 'Maska: rdzeń + poprawki (rdzeń + poprawki)' : 'Maska: rdzeń SAM 3.1';
      else if (S.stage === ST.FINAL_TOUCH) {
        const ref = window.MD_FT && window.MD_FT.ready ? window.MD_FT.matteRef(f) : null;
        const n = window.MD_FT && window.MD_FT.ready && window.MD_FT.hasKeyAt(f);
        txt = ref ? `Maska: Final Touch – baza ${ref.run === 'core' ? 'rdzeń + poprawki' : ref.run}${n ? ' + korekty tej klatki' : ' (bez korekt w tej klatce)'}` : 'Maska: brak bazy Final Touch';
        warn = !ref;
      }
      else if (S.stage === ST.ROTO) txt = window.MD_ROTO && window.MD_ROTO.ready ? window.MD_ROTO.hud(f) : '';
      else if (run === '') txt = `Maska: ${has12 ? 'rdzeń + poprawki' : 'rdzeń SAM 3.1'} – ${(S.stage === ST.VITMATTE ? EDGE_ENGINE_LABEL[vmEngine()] : STAGE_NAME()[S.stage]) || 'etap'} jeszcze niepoliczony`;
      else if (run) {
        const r = (S.runs || []).find((x) => x.run === run);
        const cov = r && r.coverage ? r.coverage : null;
        const covTxt = cov ? cov.map(([a, b]) => (a === b ? `F${a}` : `F${a}–${b}`)).join(', ') : '';
        const inCov = !cov || cov.some(([a, b]) => f >= a && f <= b);
        const who = S.stage === ST.VITMATTE && r && r.stage !== 'vitmatte' ? `baza ${EDGE_ENGINE_LABEL[vmEngine()] || 'ViTMatte'}: ${r.stage === 'videomama' ? 'VideoMaMa' : 'MatAnyone2'} (${EDGE_ENGINE_LABEL[vmEngine()] || 'ViTMatte'} jeszcze niepoliczony)`
          : S.stage === ST.VITMATTE ? (EDGE_ENGINE_LABEL[vmEngine()] || 'ViTMatte') : (STAGE_NAME()[S.stage] || 'wersja');
        // one placeholder per side of „·”: i18n patterns treat spaces next to a placeholder as optional, so
        // „{0} {1}” split „ViTMatte” after its first letter (user screenshots: „V iTMatte v007”, 2026-10-22)
        const miss = inCov ? '' : ` – ${window.mdT ? window.mdT(`BRAK w F${f}`) : `BRAK w F${f}`}`;
        txt = `Maska: ${who} · ${run + (covTxt ? ` (${covTxt})` : '') + miss}`;
        warn = !inCov;
      } else if (S.viewRun || S.activeRun) txt = `Maska: wersja ${S.viewRun || S.activeRun}`;
    }
    el.style.display = txt ? '' : 'none';
    el.textContent = txt;
    el.classList.toggle('warn', warn);
    const alt = $('hudMaskAlt');
    if (alt) {   // stage 5 with both engines: the other engine's mask, one click away (user request 2026-10-22)
      const on = !!txt && S.stage === ST.VITMATTE && !S.viewRun && bothEdgeEngines();
      alt.style.display = on ? '' : 'none';
      if (on) {
        const other = vmEngine() === 'birefnet' ? 'vitmatte' : 'birefnet';
        const run = vmRunFor(other);
        const pv = S.spv && S.spv[spvKey('vitmatte', other)];   // the other engine's preview counts too (2026-10-22)
        const pvTxt = pv && (pv.frames || []).length ? `(podgląd F${pv.frames[0]}–${pv.frames[pv.frames.length - 1]}${pv.stale ? ', nieaktualny' : ''})` : '';
        alt.textContent = `⇄ ${EDGE_ENGINE_LABEL[other]} ${run || pvTxt || '(niepoliczony)'}`;
        alt.disabled = !run && !pv;
        alt.dataset.eng = other;
      }
    }
  }
  // Alpha / Comp in the Export stage = the mask of the chosen export source (user request 2026-10-30): Final Touch (base
  // + corrections), the mask 1+2, a stage result or a version from the list. The export writes exactly this
  // matte (nothing is subtracted, user decision 2026-12-21).
  function exportMatte(f, coreMatte, has12) {
    const src = $('e6Source') ? $('e6Source').value : 'active';
    const runs = (S.info && S.info.stage_runs) || {};
    if (src === 'core') return coreMatte(has12 ? 'core_fix' : 'core');
    if (src === 'final_touch') {
      const ref = window.MD_FT && window.MD_FT.ready ? window.MD_FT.matteRef(f) : null;
      if (!ref) { S.matteNote = 'Final Touch bez bazy – wybierz bazę w etapie Final Touch'; return null; }
      const al = ftLoad(ref, f);
      if (al && al !== 'missing') { S.matteNote = ''; return { img: al.img, key: al.key, kind: 'alpha', run: `eksport: Final Touch (${ref.run})` }; }
      if (!al) return 'loading';
      S.matteNote = `Baza Final Touch (${ref.run}) nie obejmuje klatki ${f}`;
      return null;
    }
    if (src === 'roto') {   // with the corrections not written yet – the export writes them first
      const m = window.MD_ROTO && window.MD_ROTO.ready ? window.MD_ROTO.matte(f) : null;
      return m && m !== 'loading' ? { ...m, run: 'eksport: Roto' } : m;
    }
    const vr = src === 'version' ? ($('e6Run') && $('e6Run').value) : src === 'active' ? runs.active : runs[src];
    if (!vr) { S.matteNote = 'Wybrane źródło eksportu nie ma wyniku'; return null; }
    const key = `${S.obj}_alpha@${vr}_${f}`;
    const al = loadOverlay(key, `/api/object/${S.obj}/frame/${f}?view=alpha&v=${encodeURIComponent(vr)}`);
    if (al && al !== 'missing') { S.matteNote = ''; return { img: al, key, kind: 'alpha', run: `eksport: wersja ${vr}` }; }
    if (!al) return 'loading';
    S.matteNote = `Wersja ${vr} nie obejmuje klatki ${f}`;
    return null;
  }
  function matteFor(f) {
    if (!S.obj) return null;
    const coreMatte = (kind) => {
      const ov = overlayFor(kind, f);
      if (ov && ov !== 'missing') return { img: ov, key: overlayKey(kind, f), kind };
      return ov === 'missing' ? null : 'loading';
    };
    // a group (parent + parts joined with the seam): the cut-out of the whole, like the core view's layer (user report
    // 2026-10-16: stage SAM3 showed only the selected object)
    const sw = selGroup();
    const wholeMatte = (src) => {
      const ov = wholeOverlay(sw, f, src, '', S.obj);
      if (ov && ov !== 'missing') return { img: ov, key: wholeKey(sw, f, src, '', S.obj), kind: src, group: sw };
      return ov === 'missing' ? null : 'loading';
    };
    const has12 = S.info && S.info.has && S.info.has.core_fix;
    if (S.stage === ST.SAM3) return sw ? wholeMatte('core') : coreMatte(keyOf(f) ? 'key' : 'core');
    if (S.stage === ST.BRUSH) {
      const lm = !sw && window.MD_BRUSH && window.MD_BRUSH.ready ? window.MD_BRUSH.liveMatte(f) : null;   // live brush fix
      if (lm) { S.matteNote = ''; return lm; }
      return sw ? wholeMatte(has12 ? 'core_fix' : 'core') : coreMatte(coreKind(f));
    }
    if (S.stage === ST.FINAL_TOUCH) {   // base + hand corrections of this frame (= the export source „Final Touch”)
      const ref = window.MD_FT && window.MD_FT.ready ? window.MD_FT.matteRef(f) : null;
      if (!ref) return coreMatte(has12 ? 'core_fix' : 'core');
      const al = ftLoad(ref, f);
      const gpu = window.MD_FT.liveMatte ? window.MD_FT.liveMatte(f, ref, al) : null;   // the strokes drawn in the browser (ft_gpu.js) until the server's image has them
      if (gpu) { S.matteNote = ''; return gpu; }
      if (al && al !== 'missing') { S.matteNote = ''; return { img: al.img, key: al.key, kind: 'alpha', run: `Final Touch (${ref.run})` }; }
      if (!al) return 'loading';
      S.matteNote = `Baza Final Touch (${ref.run}) nie obejmuje klatki ${f} – wybierz inną bazę albo przejdź do policzonych klatek`;
      return null;
    }
    if (S.stage === ST.ROTO) return window.MD_ROTO && window.MD_ROTO.ready ? window.MD_ROTO.matte(f) : null;
    if (S.stage === ST.EXPORT) return exportMatte(f, coreMatte, has12);
    if (S.viewRun) {   // a version picked for viewing (comparison A / B, list of versions) wins over the stage's own result
      // and its previews (user report 2026-10-26: stage 3 kept showing A after switching to B)
      const vr = S.viewRun, key = `${S.obj}_alpha@${vr}_${f}`;
      const al = loadOverlay(key, `/api/object/${S.obj}/frame/${f}?view=alpha&v=${encodeURIComponent(vr)}`);
      if (al && al !== 'missing') { S.matteNote = ''; return { img: al, key, kind: 'alpha', run: vr }; }
      if (!al) return 'loading';
      S.matteNote = `Wersja ${vr} nie obejmuje klatki ${f}`;
      return null;
    }
    const run = stageAlphaRun();
    const withZonePv = (m) => {   // user report 2026-10-16: „Przelicz klatkę” changed nothing on the cut-out
      const pm = S.stage === ST.VITMATTE && m && m !== 'loading' && window.MD_ZONES && window.MD_ZONES.previewMatte
        ? window.MD_ZONES.previewMatte(f) : null;
      if (!pm) return m;
      const key = `${m.key}|${pm.key}`;
      const ck = `zpvcut_${key}`;
      if (!S.compCache[ck]) {
        const W = pm.canvas.width, Hh = pm.canvas.height;
        const c = document.createElement('canvas'); c.width = W; c.height = Hh; const g = c.getContext('2d');
        g.drawImage(m.img, 0, 0, W, Hh); const bd = g.getImageData(0, 0, W, Hh);
        g.clearRect(0, 0, W, Hh); g.drawImage(pm.area, 0, 0, W, Hh); const ad = g.getImageData(0, 0, W, Hh).data;
        const zd = pm.canvas.getContext('2d').getImageData(0, 0, W, Hh).data; const p = bd.data;
        const wd = pm.weight ? (() => { g.clearRect(0, 0, W, Hh); g.drawImage(pm.weight, 0, 0, W, Hh); return g.getImageData(0, 0, W, Hh).data; })() : null;
        for (let i = 0; i < p.length; i += 4) {
          if (wd) { const w = wd[i] / 255; if (w > 0) p[i] = p[i + 1] = p[i + 2] = Math.round(w * zd[i] + (1 - w) * p[i]); }   // feather (2026-10-17)
          else if (ad[i] > 64) { p[i] = p[i + 1] = p[i + 2] = zd[i]; }
          p[i + 3] = 255;
        }
        g.putImageData(bd, 0, 0);
        putComp(ck, c);
      }
      return { img: S.compCache[ck], key, kind: 'alpha', run: `${m.run || 'baza'} + podgląd strefy F${f}` };
    };
    {   // „👁 Podgląd klatek” of this stage covers the frame (and the stage has no current result): the cut-out shows it
        // (user report 2026-10-17: the MatAnyone preview was computed but the cut-out still showed the SAM3 core)
      const st = spvStage(); const pv = spvOf(st);
      if (pv && (pv.frames || []).includes(f) && spvWanted(st)) {
        const key = `${S.obj}_spv_${spvKey(st)}_${pv.created_at}_${f}`;
        const al = settledOverlay(key, `/api/object/${S.obj}/stage_preview/${st}/${f}?c=${encodeURIComponent(pv.created_at)}${spvEngQ(st)}`, f);
        if (al && al !== 'missing') return { img: al, key, kind: 'alpha', run: `podgląd ${spvLabel(st)} F${pv.frames[0]}–${pv.frames[pv.frames.length - 1]}` };
        if (!al) return 'loading';
      }
    }
    {   // stages 4 / 7 with a computed version: the live result (current sliders) is the cut-out, like the zone preview of
        // stage 5 – the green tint of it is gone in Alpha / Comp (user report 2026-10-26)
      let live = null, lk = '';
      if (S.stage === ST.VIDEOMAMA && S.vmm && S.vmm.run && $('vmBase')) {
        const q = vmmQuery(S.vmmPv || vmmPvParams()); lk = `${S.obj}_vmma_${S.vmm.run}_${q}_${f}`;
        live = settledOverlay(lk, `/api/object/${S.obj}/videomama_preview/${f}?what=alpha&${q}`, f);
      } else if (S.stage === ST.LTX && S.ltx && S.ltx.run) {
        const q = ltxQuery(S.ltxPv || ltxPvParams()); lk = `${S.obj}_ltxa_${S.ltx.run}_${q}_${f}`;
        live = settledOverlay(lk, `/api/object/${S.obj}/ltx_preview/${f}?what=alpha&${q}`, f);
      }
      if (live && live !== 'missing') return { img: live, key: lk, kind: 'alpha', run: `${S.stage === ST.LTX ? S.ltx.run : S.vmm.run} · bieżące suwaki` };
      if (lk && !live) return 'loading';
    }
    if (run === '') return withZonePv(sw ? wholeMatte(has12 ? 'core_fix' : 'core') : coreMatte(has12 ? 'core_fix' : (keyOf(f) ? 'key' : 'core')));
    if (run) {
      const key = `${S.obj}_alpha@${run}_${f}`;
      const al = loadOverlay(key, `/api/object/${S.obj}/frame/${f}?view=alpha&v=${encodeURIComponent(run)}`);
      if (al && al !== 'missing') { S.matteNote = ''; return withZonePv({ img: al, key, kind: 'alpha', run }); }
      if (!al) return 'loading';
      // bug 2026-10-17: the stage's version does not cover this frame – say so (it showed the bare background)
      const r = (S.runs || []).find((x) => x.run === run);
      const cov = r && r.coverage ? r.coverage.map(([a, b]) => (a === b ? `F${a}` : `F${a}–${b}`)).join(', ') : '';
      S.matteNote = `Wersja ${run}${cov ? ` obejmuje ${cov}` : ''} – klatka ${f} jest poza wynikiem tego etapu (policz etap na tym zakresie albo przejdź do policzonych klatek)`;
      return null;
    }
    const al = overlayFor('alpha', f);
    if (al && al !== 'missing') return { img: al, key: overlayKey('alpha', f), kind: 'alpha' };
    if (!al) return 'loading';
    return coreMatte(keyOf(f) ? 'key' : 'core');
  }
  if (window.MD_SLIDER_UNDO) window.MD_SLIDER_UNDO.ctx = () => `${S.obj || ''}|${S.stage}` + (S.stage === ST.ROTO && window.MD_ROTO && window.MD_ROTO.ready ? `|${window.MD_ROTO.state.sel}` : '');   // slider history per object + stage (Roto: + shape)
  window.MD_OBJ = { get name() { return S.obj; }, reload: () => loadStages().then(() => renderKeysLane()), matteFor,
                    get matteNote() { return S.matteNote || ''; }, maskHidden: () => selMaskHidden(),
                    stagePreview: (stage, btn) => stagePreview(stage, btn), updateRunPairs: () => updateRunPairs() };   // static/life.js, app.js
  // „👁 Podgląd klatek” / „▶ Policz” of the edge stages (user request 2026-12-06): one look everywhere (.md-run-pair) and
  // the next step lit like a stage lamp – no current result: the preview first; a current preview (settings unchanged
  // since): the whole run; a current result: nothing lit. LTX-2.5 has no preview: its run is lit until computed.
  const RUN_PAIRS = () => [[ST.MATANYONE, 'matanyone', 'epStagePv', 'epCompute'], [ST.VIDEOMAMA, 'videomama', 'vmStagePv', 'vmRun'],
                           [ST.VITMATTE, 'vitmatte', 'zpStagePv', 'zpApply'], [ST.LTX, 'ltx', null, 'lx6Run']];
  function runNext(stage, key, hasPv) {
    if (!S.obj || S.stage !== stage) return null;
    const state = (stageState(key) || {}).state;
    if (state === 'done' || state === 'locked') return null;
    const pv = hasPv ? spvOf(key) : null;
    return !hasPv || (pv && !pv.stale) ? 'go' : 'pv';
  }
  function updateRunPairs() {
    for (const [stage, key, pvId, goId] of RUN_PAIRS()) {
      const next = runNext(stage, key, !!pvId);
      const pv = pvId && $(pvId), go = $(goId);
      if (pv) pv.classList.toggle('md-next', next === 'pv');
      if (go) go.classList.toggle('md-next', next === 'go');
    }
  }
  function updateStageButtons() {
    const st = (id) => stageState(id).state;
    const set = (id, state, primaryWhen) => { const b = $(id); if (!b) return; b.disabled = !S.obj || state === 'locked'; b.classList.toggle('btn-primary', !!primaryWhen); b.classList.toggle('btn-secondary', !primaryWhen); };
    set('st2Crops', st('crops'), false);
    set('st4Final', st('final'), st('final') !== 'done');
    set('lx6Run', st('ltx'), false);   // emphasis: updateRunPairs
    set('vmRun', st('videomama'), false);
    {   // a stage that already has a result: „Policz ponownie” – a new version replaces the stage result (the old one stays
        // on the version list) – user request 2026-10-17
      const sr = (S.info && S.info.stage_runs) || {};
      for (const [id, k, first] of [['vmRun', 'videomama', '▶ Policz VideoMaMa'],
                                     ['lx6Run', 'ltx', '▶ Policz LTX-2.5']]) {
        const b = $(id); if (!b) continue;
        if (b.dataset.t0 == null) { b.dataset.t0 = b.title; b.dataset.l0 = b.textContent; }
        const prev = sr[k];
        b.textContent = prev ? '▶ Policz ponownie' : (b.dataset.l0 || first);
        b.title = prev ? `Policz od nowa – nowa wersja zastąpi wersję ${prev} (${prev} zostaje na liście wersji, można do niego wrócić)` : b.dataset.t0;
      }
    }
    const ex = $('st5Export');
    if (ex) {   // the export = the selected object / group (user decision 2026-10-29)
      ex.disabled = !S.obj || st('export') === 'locked';
      ex.classList.toggle('md-next', !ex.disabled && st('export') !== 'done');   // lit like the other stages' run (2026-12-06)
      ex.textContent = S.obj ? `⇪ Eksport: ${S.obj}` : '⇪ Eksport';
      ex.title = ex.disabled ? (stageState('export').why || 'Wybierz obiekt albo grupę (najpierw „Rdzeń”)') : `Eksport maski „${S.obj}” z wybranego źródła – cała, dokładnie jak w podglądzie`;
    }
    const gm = $('e5MembersL'); if (gm) gm.style.display = isGroup(objByName(S.obj)) ? '' : 'none';
    updateRunPairs();
  }

  // New object (user request 2026-10-15): a dialog in the middle of the window – name (required) + prompt (optional, EN).
  // Name rule = engine/objects.py _NAME. Enter = add, Esc / click outside = cancel; server errors stay in the dialog.
  const OBJ_NAME_RE = /^[A-Za-z0-9_\-]{1,64}$/;
  // rename in place (double-click on the name in the Objects palette, user request 2026-10-16)
  function renameInline(span, old) {
    if (span.querySelector('input')) return;
    const inp = document.createElement('input');
    inp.className = 'form-input ol-rename'; inp.value = old; inp.maxLength = 64;
    inp.title = 'Enter = zapisz, Esc = anuluj (litery bez polskich znaków, cyfry, _ i -)';
    const keep = span.innerHTML; span.innerHTML = ''; span.appendChild(inp);
    const row = span.closest('.ol-row'); if (row) row.draggable = false;
    inp.focus(); inp.select();
    let done = false;
    const finish = async (save) => {
      if (done) return; done = true;
      document.removeEventListener('keydown', onKey, true);
      const n = inp.value.trim();
      if (!save || !n || n === old) { span.innerHTML = keep; if (row) row.draggable = true; return; }
      if (!OBJ_NAME_RE.test(n)) { status('Nazwa: tylko litery bez polskich znaków, cyfry, _ i - (bez spacji)', 'err'); span.innerHTML = keep; return; }
      if ((S.objects || []).some((o) => o.name === n)) { status(`Obiekt „${n}” już istnieje`, 'err'); span.innerHTML = keep; return; }
      try {
        await api('PUT', `/api/object/${encodeURIComponent(old)}/rename`, { new_name: n });
      } catch (er) { status(`Nie zmieniono nazwy: ${er.message}`, 'err'); span.innerHTML = keep; return; }
      const cfg = othersCfg();   // the overlay colour / fold state go with the new name
      if (cfg.per[old]) { cfg.per[n] = cfg.per[old]; delete cfg.per[old]; }
      if (cfg.fold && old in cfg.fold) { cfg.fold[n] = cfg.fold[old]; delete cfg.fold[old]; }
      saveOthersCfg();
      await refreshList(S.obj === old ? n : S.obj);
      status(`Zmieniono nazwę: „${old}” → „${n}” (wyeksportowane pliki zostają pod starą nazwą)`, 'ok');
    };
    // capture phase on the document (like the "New object" dialog): the viewer's shortcuts must not see the typing
    const onKey = (e) => {
      if (document.activeElement !== inp) return;
      e.stopPropagation();
      if (e.key === 'Enter') { e.preventDefault(); finish(true); } else if (e.key === 'Escape') { e.preventDefault(); finish(false); }
    };
    document.addEventListener('keydown', onKey, true);
    inp.addEventListener('mousedown', (e) => e.stopPropagation());
    inp.addEventListener('click', (e) => e.stopPropagation());
    inp.addEventListener('blur', () => finish(true));
  }

  // „＋ Nowy obiekt” = a floating palette over the frame (user request 2026-12-15: the window hid what is to be cut out) –
  // drag it by its head, the frame stays visible and can be zoomed / scrubbed meanwhile. Every way out of it releases the
  // background proxies of a new project (static/plate_repair.js releaseProxies): with a prompt only after SAM 3.1 is done.
  // It always opens in the middle of the window (user 2026-12-15); dragged away it stays there until it closes.
  function centredPos(box, w) {
    let own;   // undefined = the middle, null = double click (back in the corner), {x, y} = dragged
    return {
      get: () => {
        if (own !== undefined) return own;
        const wr = w.getBoundingClientRect();
        return { x: (window.innerWidth - box.offsetWidth) / 2 - wr.left, y: (window.innerHeight - box.offsetHeight) / 2 - wr.top };
      },
      set: (p) => { own = p; },
    };
  }
  const releaseProxies = () => { if (window.MD_PLATE_REPAIR && window.MD_PLATE_REPAIR.releaseProxies) window.MD_PLATE_REPAIR.releaseProxies(); };
  function closeNewObject() {
    const box = $('newObjPalette'); if (!box) return;
    box.remove(); renderPointsPalette();
  }
  function newObjectDialog() {
    if ($('newObjName')) { $('newObjName').focus(); return; }
    if (!(V() && V().projectLoaded)) { toast('Najpierw otwórz projekt (📁 Projekt)'); return; }
    const w = $('canvasWrapper'); if (!w) return;
    const box = el(`<div class="pts-palette new-obj-palette" id="newObjPalette">
        <div class="pp-head" title="Przeciągnij, żeby przesunąć paletę (dwuklik = z powrotem w rogu)"><span class="ol-grip">⠿</span> ＋ Nowy obiekt</div>
        <label class="md-field">Nazwa <span class="muted">(litery bez polskich znaków, cyfry, _ i -)</span>
          <input id="newObjName" class="form-input" placeholder="np. osoba" maxlength="64" autocomplete="off" title="Nazwa obiektu = nazwa folderu i plików masek"></label>
        <label class="md-field">Prompt SAM 3.1 <span class="muted">(opcjonalnie, EN – krótka fraza rzeczownikowa)</span>
          <input id="newObjPrompt" class="form-input" placeholder="np. felt puppet with antennae" autocomplete="off" title="Z promptem SAM 3.1 od razu szuka obiektu w tej klatce; bez promptu zaznacz go potem punktami. Kilka sztuk: nazwa:liczba, np. ice blocks:6"></label>
        ${window.MD_PICTURE ? window.MD_PICTURE.newObjectHtml() : ''}
        <div class="muted pp-hint">💡 Wycinaj od pierwszego planu (najbliżej kamery) w stronę tła – gotowe maski z przodu pomagają obiektom za nimi.</div>
        <div class="md-modal-err" id="newObjErr"></div>
        <div class="pp-btns"><button type="button" class="btn btn-secondary btn-sm" id="newObjCancel" title="Zamknij bez dodawania (Esc)">Anuluj</button>
          <button type="button" class="btn btn-primary btn-sm" id="newObjOk" title="Dodaj obiekt i przejdź do „Rdzeń” (Enter)">Dodaj obiekt</button></div>
      </div>`);
    w.appendChild(box);
    const pos = centredPos(box, w);
    makeFloating(box, w, '.pp-head', pos);
    const fold = box.querySelector('.md-fold'); if (fold) fold.remove();   // it closes by itself – nothing to fold
    box.classList.remove('md-folded');
    renderPointsPalette();   // its „first object” card would lie under this palette
    placeFloating(box, w, pos.get());
    const nameIn = $('newObjName'), ok = $('newObjOk'), err = $('newObjErr');
    if (window.MD_PICTURE) window.MD_PICTURE.wireNewObject(box);
    let adding = false;
    const valid = () => {
      const n = nameIn.value.trim();
      const msg = !n ? '' : !OBJ_NAME_RE.test(n) ? 'Nazwa: tylko litery bez polskich znaków, cyfry, _ i - (bez spacji)'
        : (S.objects || []).some((o) => o.name === n) ? `Obiekt „${n}” już istnieje` : '';
      err.textContent = msg; ok.disabled = adding || !n || !!msg;
      return !ok.disabled;
    };
    const cancel = () => { if (adding) return; closeNewObject(); releaseProxies(); };
    const add = async () => {
      if (!valid()) return;
      const name = nameIn.value.trim();
      let prompt = $('newObjPrompt').value.trim();
      const src = window.MD_PICTURE ? window.MD_PICTURE.newObjectSource(box) : 'beauty';
      adding = true; ok.disabled = true;
      try { await api('POST', '/api/object', { name, prompts: prompt ? [prompt] : [] }); }
      catch (e) { adding = false; valid(); err.textContent = `Nie dodano: ${e.message}`; return; }
      if (src === 'backlit') {   // before SAM 3.1 looks for it; refused = the object stays on Beauty and nothing is computed yet
        try { await api('PUT', `/api/object/${name}/picture`, { phase: 'core', source: src }); }
        catch (e) { prompt = ''; window.UI.toast(`Obiekt dodany, ale liczony z Beauty: ${e.message}`, 9000); }
      }
      closeNewObject();
      try { await objectAdded(name, prompt); } finally { releaseProxies(); }
    };
    box.addEventListener('input', valid);
    box.addEventListener('keydown', (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey || /^F\d{1,2}$/.test(e.key)) return;
      e.stopPropagation();
      if (e.key === 'Escape') { e.preventDefault(); cancel(); }
      else if (e.key === 'Enter' && e.target.id !== 'newObjCancel') { e.preventDefault(); add(); }
    });
    ok.addEventListener('click', add);
    $('newObjCancel').addEventListener('click', cancel);
    valid(); nameIn.focus();
  }
  async function objectAdded(name, prompt) {
    // added while another plate is on the view: back to the beauty first, else the object tools stay locked
    // (static/picture.js then shows the backlit when the core is taken from it)
    if (S.auxMode && V()) V().setActivePlate('beauty');
    setLayer('core', LAYER_ON);   // a new object always shows its Core layer (user 2026-12-08: a remembered 0 hid the keys)
    await refreshList(name);
    setStage(ST.SAM3);
    syncOverlayStyleUi();
    if (prompt && V()) {   // a prompt given: „▶ Update frame” runs by itself on the current frame (user 2026-12-08)
      if ($('st1Prompt') && !$('st1Prompt').value.trim()) $('st1Prompt').value = prompt;
      status(`Dodano obiekt „${name}” – SAM 3.1 liczy klatkę F${V().currentFrame} z promptu „${prompt}”…`, 'ok');
      await computePoints(V().currentFrame);
      return;
    }
    status(`Dodano obiekt „${name}”. Kliknij na obiekt na klatce (punkt +) albo „Wykryj kandydatów”.`, 'ok');
  }
  // Groups (PLAN_GROUP_COMPOSE): name dialog, create, join, detach / ungroup with the warning about the whole result
  function groupNameDialog(def) {
    if ($('grpNameIn')) return Promise.resolve(null);
    return window.UI.form({
      title: '🔗 Nowa grupa', ok: 'Utwórz grupę', okTitle: 'Utwórz grupę (Enter)', cancelTitle: 'Zamknij bez tworzenia grupy (Esc)', focus: 'grpNameIn', select: true,
      html: `<label class="md-field">Nazwa grupy <span class="muted">(litery bez polskich znaków, cyfry, _ i -)</span>
            <input id="grpNameIn" class="form-input" maxlength="64" autocomplete="off" value="${esc(def || '')}" title="Nazwa grupy = nazwa folderu i masek grupy"></label>
          <div class="muted md-modal-tip">Członkowie liczą swoje etapy sami; maska grupy = złożenie ich masek („Do grupy z:”) ze szwami. Grupę można też przeliczyć jako całość (jej etapy).</div>`,
      check: () => {
        const n = $('grpNameIn').value.trim();
        if (!n) return null;
        return !OBJ_NAME_RE.test(n) ? 'Nazwa: tylko litery bez polskich znaków, cyfry, _ i - (bez spacji)'
          : (S.objects || []).some((o) => o.name === n) ? `„${n}” już istnieje` : '';
      },
      submit: () => $('grpNameIn').value.trim(),
    });
  }
  const makeGroup = (name, members) => run('olGrp', async () => {
    await api('POST', '/api/groups', { name, members });
    await refreshList(S.obj);
    status(`Grupa „${name}”${members.length ? ` z: ${members.join(', ')}` : ' (pusta – przeciągnij do niej obiekty)'} – złożenie ze szwami, członkowie liczą się sami`, 'ok');
  });
  const joinGroup = (g, name) => run('olGrp', async () => {
    await api('POST', `/api/group/${encodeURIComponent(g)}/members`, { name });
    await refreshList(S.obj);
    status(`„${name}” w grupie „${g}” (Do grupy z: Core) – przeliczenie całości grupy (jeśli jest) ↻`, 'ok');
  });
  // the server answers 409 + needs_confirm when the group has a whole result: ask (it is deleted from disk for good,
  // user decision 2026-11-13 – the server's warning says so and how much it frees), then repeat with ?confirm=true
  async function withWholeWarning(title, url) {
    try { return await api('DELETE', url); }
    catch (e) {
      if (!(e.status === 409 && e.detail && e.detail.needs_confirm)) throw e;
      if (!(await V().uiConfirm(e.detail.warning, { title, ok: 'Usuń na stałe', tone: 'danger' }))) return null;
      return api('DELETE', `${url}${url.includes('?') ? '&' : '?'}confirm=true`);
    }
  }
  const detachMember = (g, name) => run('olGrp', async () => {
    const d = await withWholeWarning(`Odłączyć „${name}” od „${g}”?`, `/api/group/${encodeURIComponent(g)}/members/${encodeURIComponent(name)}`);
    if (!d) return;
    await refreshList(S.obj);
    status(`„${name}” odłączony od „${g}” – jego wyniki bez zmian${d.whole_deleted ? `; wynik całości grupy usunięty z dysku (zwolniono ${window.UI.bytes(d.freed_bytes)})` : ''}`, 'ok');
  });
  const ungroupDialog = (g) => run('olGrp', async () => {
    const o = objByName(g);
    if (!((o && o.group_info && o.group_info.whole_results || []).length) &&
        !(await V().uiConfirm(`Grupa „${g}” zniknie z palety, a jej folder zostanie usunięty z dysku na stałe; jej członkowie zostają z własnymi wynikami.`, { title: `Rozgrupować „${g}”?`, ok: 'Rozgrupuj' }))) return;
    const d = await withWholeWarning(`Rozgrupować „${g}”?`, `/api/group/${encodeURIComponent(g)}`);
    if (!d) return;
    await refreshList(S.obj === g ? undefined : S.obj);
    status(`Rozgrupowano „${g}” – folder grupy usunięty z dysku (zwolniono ${window.UI.bytes(d.freed_bytes)})`, 'ok');
  });
  // Delete an object (user request 2026-10-15): confirmation in the middle of the window with what goes; the exported
  // masks only when ticked. Both are deleted from disk for good (user decision 2026-11-13: no project trash).
  async function deleteObjectDialog(name) {
    if ($('delObjExports')) return;
    if (document.body.classList.contains('job-busy')) { toast('Trwa liczenie – usuwanie po jego zakończeniu'); return; }
    let info;
    try { info = await api('GET', `/api/object/${encodeURIComponent(name)}/delete_info`); }
    catch (e) { toast(`Nie można sprawdzić obiektu „${name}”: ${e.message}`, 6000); return; }
    const ex = info.exports || { files: 0, mb: 0, dirs: [] };
    window.UI.confirmDelete({   // UI.form with enter: false – Enter does NOT delete
      title: `🗑 Usunąć obiekt „${name}”?`, ok: 'Usuń obiekt na stałe', okTitle: 'Usuń obiekt z dysku na stałe',
      size: (+info.folder.mb || 0) * 1048576,
      what: `<ul class="md-modal-list">
          <li>Folder obiektu (klucze, strefy, rdzeń, wersje): <b>${info.folder.files} plików, ${info.folder.mb} MB</b></li>
          <li>Obiekty za nim, które używały go jako obiektu z przodu, dostaną status „do przeliczenia”.</li>
          ${info.parts && info.parts.length ? `<li>Części (${info.parts.map(esc).join(', ')}) staną się osobnymi obiektami.</li>` : ''}
        </ul>`,
      extra: `<label class="md-check ${ex.files ? '' : 'disabled'}" title="${ex.files ? esc(ex.dirs.join('\n')) : 'Obiekt nie ma wyeksportowanych masek'}">
          <input type="checkbox" id="delObjExports" ${ex.files ? '' : 'disabled'} title="Usuń też wyeksportowane maski obiektu – z dysku na stałe">
          <span>Usuń też wyeksportowane maski: <b>${ex.files} plików, ${ex.mb} MB</b> (też na stałe)</span></label>
        <div class="muted md-modal-tip">Bez zaznaczenia maski zostają na dysku (np. użyte już w Nuke'u).</div>`,
      submit: async () => {
        const withExports = $('delObjExports').checked;
        try {
          const d = await api('DELETE', `/api/object/${encodeURIComponent(name)}${withExports ? '?exports=1' : ''}`);
          toast(`Usunięto „${name}” z dysku${d.exports_deleted ? ` razem z maskami (${d.exports_deleted} plików)` : ''} – zwolniono ${window.UI.bytes(d.freed_bytes)}`, 6000);
        } catch (e) { throw new Error(`Nie usunięto: ${e.message}`); }
      },
    }).then(async (done) => { if (done) await refreshList(S.obj === name ? undefined : S.obj); });
  }
  // „▶▶ Przelicz nieaktualne” (user decision 2026-10-15): points -> keys, crops when needed, core on the whole shot; again after
  // adding / removing keys = only the changed intervals (server cache). The mask is then visible in every frame.
  async function computeAll() {
    if (!S.obj) return;
    await ensurePointsSaved();
    status(`Przelicz nieaktualne: kadry (gdy trzeba) + rdzeń SAM 3.1 – ${window.MD_WA && window.MD_WA.range ? `zakres pracy ${window.MD_WA.label()}` : 'całe ujęcie'}…`);
    const d = await api('POST', `/api/object/${S.obj}/compute_all`);
    if (d.crops_recomputed) { clearOverlays(); await loadCrops(); } else invalidateIntervals(d.recomputed);
    await loadStages(); restoreUserView();
    const fl = Object.entries(d.crop_flags || {});
    const where = d.whole_shot ? 'na całym ujęciu' : `w F${d.frames[0]}–${d.frames[1]} (zakres pracy F${d.work_area[0]}–${d.work_area[1]}, do najbliższych kluczy)`;
    status(`Maska policzona ${where}: przeliczono ${d.recomputed.length} przedz., z cache ${d.cached.length}` +
      (d.crops_recomputed ? ` · kadry od nowa (${d.crops_reason}, odcinków: ${d.crop_segments})` : '') +
      (fl.length ? `\nUwagi kadrowania: ${fl.map(([k, v]) => `${k}: ${v}`).join('; ')}` : '') +
      (d.uncertain.length ? `\nNiepewne klatki: ${d.uncertain.slice(0, 12).join(', ')}` : '') +
      (d.suggested_keys.length ? `\nSugerowane klucze: ${d.suggested_keys.slice(0, 8).join(', ')}` : '') +
      frontMissingText(d) +
      '\nObejrzyj klatki (←/→); złą klatkę popraw punktami (klucz) i „▶ Przelicz klatkę”, potem „▶▶ Przelicz nieaktualne”.', frontMissingKind(d));
    toast(`Maska ${d.whole_shot ? 'w każdej klatce' : `w F${d.frames[0]}–${d.frames[1]}`} gotowa${d.uncertain.length ? ` – niepewnych: ${d.uncertain.length}` : ''}` +
      ((d.front_missing || []).length ? ` · ⚠ obiekt z przodu bez rdzenia: ${d.front_missing.map((m) => m.object).join(', ')}` : ''), 5000);
    // the mask 1+2 after the core failed (2026-11-20): said aloud – stage 3 / the export will compute it again (slow)
    if (d.mask12_error) toast(`⚠ Rdzeń + poprawki nie zapisana po rdzeniu: ${d.mask12_error} – silniki krawędzi / eksport policzą ją od nowa (stabilizacja rdzenia)`, 9000);
    renderPointsPalette();
  }
  async function refreshList(select) {
    const d = await api('GET', '/api/objects');
    S.objects = d.objects;
    const sel = $('objSelect');
    // 2026-12-05 (user: a clean list): group = 🔗 name, its members indented under it with tree lines (├ / └), no numbers
    const lastOf = {}; d.objects.forEach((o) => { if (o.group) lastOf[o.group] = o.name; });
    sel.innerHTML = d.objects.length ? d.objects.map((o) => `<option value="${esc(o.name)}" title="${esc(isGroup(o) ? `Grupa „${o.name}”` : o.group ? `„${o.name}” – w grupie „${o.group}”` : `„${o.name}”`)}">${isGroup(o) ? `🔗 ${esc(o.name)}` : o.group ? ` ${lastOf[o.group] === o.name ? '└' : '├'} ${esc(o.name)}` : esc(o.name)}</option>`).join('')
                                     : '<option value="">— brak obiektów —</option>';
    if (select) sel.value = select;
    S.obj = sel.value || null;
    await loadObject();
  }
  function renderOrder() { renderOthersPanel(); }   // the list of objects lives in the layers panel (2026-10-15)
  // drag & drop of object rows (data-<key> = object name), PLAN_GROUP_COMPOSE: onto a group row 🔗 (or a member of it) =
  // into that group; onto the middle of a standalone object = a new group of both; a member dropped outside the rows =
  // detached (warning when the group has a whole result); onto the upper / lower edge of a row = depth order
  function wireObjDrag(box, rowSel, key) {
    let dragged = null;
    const byName = (n) => S.objects.find((o) => o.name === n);
    const zoneOf = (row, e) => {
      const r = row.getBoundingClientRect(), y = (e.clientY - r.top) / Math.max(1, r.height);
      return y < 0.28 ? 'before' : y > 0.72 ? 'after' : 'into';
    };
    // what dropping `src` into `dst` does: {join: group} | {make: [dst, src]} | null
    const intoAction = (src, dst) => {
      const s_ = byName(src), t = byName(dst);
      if (!s_ || !t || src === dst || isGroup(s_)) return null;
      const g = isGroup(t) ? t.name : t.group;
      if (g) return s_.group === g ? null : { join: g };
      if (s_.group) return null;            // a member: first out of its group
      return { make: [dst, src] };
    };
    const clearMarks = () => box.querySelectorAll(rowSel).forEach((r) => r.classList.remove('drop-before', 'drop-after', 'drop-into', 'drop-target'));
    const outOver = (e) => { e.preventDefault(); if (e.dataTransfer) e.dataTransfer.dropEffect = 'move'; };
    const outDrop = (e) => {
      e.preventDefault(); const src = dragged; dragged = null; clearMarks();
      const s_ = src && byName(src); if (s_ && s_.group) detachMember(s_.group, src);
    };
    const outOff = () => { document.removeEventListener('dragover', outOver); document.removeEventListener('drop', outDrop); box.classList.remove('dragging-part'); };
    if (!box.dataset.dragGuard) {   // a control in a row (slider, colour, select, checkbox) never drags the row – also one
      // that stops its own mousedown (the member seam slider dragged the whole layer, user report 2026-10-29)
      box.dataset.dragGuard = '1';
      box.addEventListener('mousedown', (e) => {
        const row = e.target.closest && e.target.closest(rowSel); if (!row || row.dataset.group) return;
        row.draggable = !e.target.closest('input, button, select, label, .ol-mseam');
      }, true);
    }
    box.querySelectorAll(rowSel).forEach((row) => {
      if (row.dataset.group) row.draggable = false;   // a group row is a drop target, not dragged
      row.addEventListener('dragstart', (e) => {   // safety: a drag that began on a control is not a row drag
        if (e.target !== row && e.target.closest && e.target.closest('input, button, select, .ol-mseam')) e.preventDefault();
      });
      row.addEventListener('dragstart', (e) => {
        dragged = row.dataset[key]; e.dataTransfer.effectAllowed = 'move'; try { e.dataTransfer.setData('text/plain', dragged); } catch (er) { /* old browsers */ }
        const s_ = byName(dragged);
        if (s_ && s_.group) {
          document.addEventListener('dragover', outOver); document.addEventListener('drop', outDrop); box.classList.add('dragging-part');
          status(`Upuść „${dragged}” poza warstwami, żeby odłączyć go od grupy „${s_.group}”`);
        }
      });
      row.addEventListener('dragend', () => { dragged = null; clearMarks(); outOff(); });
      row.addEventListener('dragover', (e) => {
        if (!dragged) return;
        e.stopPropagation();   // over a row: not "outside"
        if (dragged === row.dataset[key]) { e.preventDefault(); e.dataTransfer.dropEffect = 'none'; clearMarks(); return; }   // over itself: no-op
        e.preventDefault();
        let z = row.dataset.group ? 'into' : zoneOf(row, e);
        if (z === 'into' && !intoAction(dragged, row.dataset[key])) z = row.dataset.group ? '' : (e.clientY - row.getBoundingClientRect().top < row.offsetHeight / 2 ? 'before' : 'after');
        clearMarks(); if (z) row.classList.add(`drop-${z}`);
      });
      row.addEventListener('dragleave', () => row.classList.remove('drop-before', 'drop-after', 'drop-into'));
      row.addEventListener('drop', async (e) => {
        e.preventDefault(); e.stopPropagation();   // a row handles it (never the "outside = detach" drop)
        const z = row.classList.contains('drop-into') ? 'into' : row.classList.contains('drop-after') ? 'after' : row.classList.contains('drop-before') ? 'before' : '';
        const src = dragged, target = row.dataset[key]; dragged = null; clearMarks();
        if (!src || src === target || !z) return;
        if (z === 'into') {
          const act = intoAction(src, target); if (!act) return;
          if (act.join) { joinGroup(act.join, src); return; }
          const name = await groupNameDialog(`${target}_grp`);
          if (name) makeGroup(name, act.make);
          return;
        }
        const objs = S.objects.filter((o) => !isGroup(o));
        const names = objs.map((o) => o.name).filter((n) => n !== src);
        names.splice(names.indexOf(target) + (z === 'after' ? 1 : 0), 0, src);
        run('st1Order', async () => {
          const d = await api('PUT', '/api/objects/order', { names });
          await refreshList(S.obj);
          status(`Kolejność: ${names.join(' → ')}${d.to_recompute.length ? ` · do przeliczenia: ${d.to_recompute.join(', ')}` : ''}`, 'ok');
        });
      });
    });
  }
  // switch the object (top select or a click in the list of objects): same stage, same view layer when the object has it
  // (alpha -> core when it has only a core), else Plate – the chosen layer comes back on the next object that has it
  async function selectObject(name) {
    if (!name) return;
    // the Cleanup mode cleans what is picked in this (shared) palette – also a click on the already selected object
    window.dispatchEvent(new CustomEvent('md-object-pick', { detail: { name } }));
    // in Cleanup the click only picks what is cleaned: no object / stage loading, no stage palettes, no mask view
    // (user 2026-11-10: „po wybraniu warstwy niech już nie przerzuca interfejsu na etap maski”)
    if (document.body.classList.contains('mode-clean')) return;
    if (name === S.obj) return;
    const want = S.userView || S.view || 'none';
    S.obj = name; S.vmPick = null;   // the stage engine's mask again
    const sel = $('objSelect'); if (sel && sel.value !== name) sel.value = name;
    await loadObject();
    if (S.stage === ST.PLATES) return;
    const back = isGroup(objByName(name)) && S.groupStage ? S.groupStage[name] : null;   // a group: its own last stage
    const cur = STAGES[back != null ? back : S.stage];
    let n = back != null ? back : S.stage;
    // Z14: the stage shown must exist for this object – a locked one jumps to its next stage (GET /stages -> next)
    if (cur && stepState(cur).state === 'locked' && S.info && S.info.next) {
      const nx = stageOfId(S.info.next);
      if (nx && nx.n !== n) { toast(`${S.obj}: etap „${cur.label}” jeszcze zablokowany – przechodzę do ${nx.n}. ${nx.label}`); n = nx.n; }
    }
    // UI v5 (user 2026-12-05): a group member no longer jumps to the stage of its „Do grupy z:” mask (Core + fixes
    // opened Core fixes) – the stage stays the user's; the Edge layer shows the mask the group takes
    setStage(n, { keepView: true });
    // UI v5: the view stays the user's (the Edge layer on Plate shows the member's mask)
    const order = { comp: ['comp', 'alpha'], alpha: ['alpha'] }[want] || [];
    setView(order.find((v) => viewAllowed(v)) || 'none', true, false);
  }
  async function loadObject() {
    renderOrder();
    switchPointDrafts();
    clearOverlays(); S.preview = {}; S.points = pointDrafts(); S.strokes = window.MD_BRUSH && window.MD_BRUSH.ready ? window.MD_BRUSH.keepStrokes() : {}; S.polys = {}; S.poly = null; S.crops = null; S.keys = []; S.viewRun = null; S.runs = []; S.cmpDiff = null; S.cmpPicks = {}; S.edgePv = null; S.epvParams = null; S.pvLast = {};
    if (window.MD_ZONES && window.MD_ZONES.ready) window.MD_ZONES.reset();
    if (window.MD_BRUSH && window.MD_BRUSH.ready) window.MD_BRUSH.reset();
    if (window.MD_FT && window.MD_FT.ready) window.MD_FT.reset();
    if (window.MD_ROTO && window.MD_ROTO.ready) window.MD_ROTO.reset();
    S.exportSourceUser = false;
    fillObjectForm();
    if (S.obj) {
      await Promise.all([loadCrops().catch(() => {}), loadKeys().catch(() => {})]);   // what the panels below read
      await Promise.all([loadEdge(), loadZones(),
        window.MD_BRUSH && window.MD_BRUSH.ready ? window.MD_BRUSH.load() : null,
        window.MD_FT && window.MD_FT.ready ? window.MD_FT.load() : null,
        window.MD_ROTO && window.MD_ROTO.ready ? window.MD_ROTO.load() : null,
        loadQA()].map((p) => Promise.resolve(p).catch(() => {})));
    } else { renderKeysLane(); }
    await loadStages();
    // the versions too (2026-12-14): S.runs was emptied above and nothing reloaded it – after a job the object reloads
    // („matte-job-finished”), so the comparison list of the stage said „brak wersji” next to the version just computed
    if (S.obj) await loadRuns().catch(() => {});
    await refreshOthersHas();
    V() && V().render();
  }
  function fillObjectForm() {
    const me = S.objects.find((o) => o.name === S.obj);
    const box = $('st1ObjBox'); if (!box) return;
    box.style.display = me ? '' : 'none';
    if (!me) return;
    $('st1Name').textContent = me.name;
    $('st1Prompt').value = (me.detect && me.detect.prompts || [])[0] || '';
    $('st1Status').textContent = isGroup(me)
      ? `Grupa: rdzeń + poprawki = złożenie członków (${((me.group_info || {}).members || []).map((m) => m.member).join(', ')}) ze szwami – punkty, klucze i pędzel na członkach; tu przeliczenie całości (silniki krawędzi), pas i Final Touch`
      : me.tool && me.tool.status ? `Stan: ${me.tool.status}` : '';
  }

  async function loadCrops() {
    S.crops = null;
    try { const d = await api('GET', `/api/object/${S.obj}/crops`); if (d.exists) S.crops = d.segments; } catch (e) { /* none */ }
    renderCrops();
  }
  function renderCrops() {
    const box = $('st2List'); if (!box) return;
    if ($('st1CropsBox')) $('st1CropsBox').querySelector('summary').textContent = `Kadry SAM 3.1 (automatyczne)${S.crops ? ` – ${S.crops.length} odc.` : ''}`;
    if (!S.crops) { box.innerHTML = '<div class="muted">Jeszcze nie kadrowano.</div>'; return; }
    box.innerHTML = S.crops.map((s) => `<div class="row-item" data-f="${s.first}" title="Kliknij: skok do początku odcinka"><b>${esc(s.seg_id)}</b> F${s.first}–${s.last} · ${s.crop[2]} px · SAM ${(+s.scale_to_1008).toFixed(2)} px/px</div>`).join('');
    box.querySelectorAll('.row-item').forEach((r) => r.addEventListener('click', () => V().goToFrame(+r.dataset.f)));
  }

  async function loadKeys() {
    const d = await api('GET', `/api/object/${S.obj}/keys`);
    const drafts = pointDrafts();   // points not computed yet survive a reload of the keys (user report 2026-12-16)
    S.keys = d.keys;
    S.points = {};
    for (const k of d.keys) if ((k.positive || []).length || (k.negative || []).length)
      S.points[k.frame] = (k.positive || []).map((p) => [p[0], p[1], 1]).concat((k.negative || []).map((p) => [p[0], p[1], -1]));
    Object.assign(S.points, drafts);
    renderKeysLane(); renderKeyLists();
    sweepTick(); renderLoadBar();
  }
  function renderSegsLane() {   // Z2: crop segments + intervals to recompute (stages 2–4)
    const lane = $('timelineSegs'); const v = V(); if (!lane || !v) return;
    const on = S.obj && !S.auxMode && S.stage === ST.SAM3 && (S.crops || (S.info && (S.info.stale_intervals || []).length));
    lane.style.display = on ? 'block' : 'none';
    lane.innerHTML = '';
    if (!on) return;
    const n = Math.max(1, v.lastFrame - v.firstFrame + 1);
    const pos = (a, b) => `left:${100 * (a - v.firstFrame) / n}%;width:${100 * (b - a + 1) / n}%`;
    (S.crops || []).forEach((sg, i) => {
      const d = document.createElement('div'); d.className = `seg ${i % 2 ? 'b' : 'a'}`; d.style.cssText = pos(sg.first, sg.last);
      d.title = `${sg.seg_id}: F${sg.first}–${sg.last} (kadr ${sg.crop[2]} px)`;
      d.addEventListener('click', (e) => { e.stopPropagation(); v.goToFrame(sg.first); });
      lane.appendChild(d);
    });
    for (const [a, b] of (S.info && S.info.stale_intervals) || []) {
      const d = document.createElement('div'); d.className = 'stale'; d.style.cssText = pos(a, b); lane.appendChild(d);
    }
    const st = (S.info && S.info.stale_intervals) || [];
    lane.title = `Odcinki kadru: ${(S.crops || []).length}${st.length ? ` · do przeliczenia: ${st.map(([a, b]) => `F${a}–${b}`).join(', ')}` : ''}. Klik = skok`;
  }
  // Z6: one place for "Usuń klucz" (stage-3 button, playback bar 🔑✕, Del / Backspace, double-click on the marker)
  async function deleteKeyAt(f) {
    f = kp(f);
    if (!S.obj || S.auxMode) return false;
    const k = S.keys.find((x) => x.frame === f);
    if (S.pointsBusy[f]) { status(`F${f}: SAM 3.1 liczy tę klatkę – usuń klucz po zakończeniu`, 'warn'); return false; }
    if (!k && pointsPending(f)) {   // a mark of points not computed yet: nothing on the server, only drop it here
      const had = (S.points[f] || []).length > 0;
      if (had) rememberPoints(f);
      S.points[f] = []; markPoints(f);
      status(had ? `F${f}: usunięto nieprzeliczone punkty (Ctrl+Z cofa)` : `F${f}: usunięto pusty znacznik punktów`, 'ok');
      return true;
    }
    if (!k) { status(`Brak klucza w klatce ${f}`, 'warn'); return false; }
    if (k.author === 'user' && !(await V().uiConfirm(`Usunąć klucz użytkownika w klatce ${f}?\nCtrl+Z cofa.`, { ok: 'Usuń' }))) return false;
    await api('DELETE', `/api/object/${S.obj}/keys/${f}?confirm=true`);
    S.points[f] = []; delete S.pointsDirty[f]; delete S.pointsFailed[f]; invalidateFrame(f);
    delete S.ptsUndo[ptsHistKey(f)]; delete S.ptsRedo[ptsHistKey(f)];   // Ctrl+Z brings the key back, not an old point
    status(`Usunięto klucz ${f} (Ctrl+Z cofa)`, 'ok'); await loadKeys(); await loadStages(); V().render();
    return true;
  }
  // the key of the current stage in frame f (user report 2026-10-16: in stage ViTMatte 🔑✕ / Delete went for the SAM3 key):
  // ViTMatte = zone key (diamond), CoTracker = brush correction keys, else the SAM3 key
  const stageKeyMod = () => (S.stage === ST.VITMATTE && window.MD_ZONES && window.MD_ZONES.ready ? window.MD_ZONES
    : S.stage === ST.BRUSH && window.MD_BRUSH && window.MD_BRUSH.ready ? window.MD_BRUSH
      : BAND_STAGES().includes(S.stage) && window.MD_BANDPTS && window.MD_BANDPTS.ready ? window.MD_BANDPTS
      : S.stage === ST.FINAL_TOUCH && window.MD_FT && window.MD_FT.ready ? window.MD_FT
      : S.stage === ST.ROTO && window.MD_ROTO && window.MD_ROTO.ready ? window.MD_ROTO : null);
  function stageHasKey(f) { const m = stageKeyMod(); return m && m.hasKeyAt ? m.hasKeyAt(f) : !!keyOf(f) || pointsPending(kp(f)); }
  // Cleanup mode (user report 2026-11-11): 🔑✕ / Delete act on the MiniMax-H3 / Wan anchor of this frame – never on a
  // cut-out key of the selected object (it used to delete the SAM 3.1 key while the user worked on the anchors)
  const cleanMode = () => document.body.classList.contains('mode-clean');
  // Cleanup (user decision 2026-11-15): two kinds of keys on their own lanes – the anchors ★ (cleanup_anchors.js) and
  // the band keys ▲ (the sliders „Pas na zewnątrz” / „Wtopienie”, cleanup.js); 🔑✕ / Delete deletes the one in the
  // frame, both in the same frame = a window asks which (or both)
  function cleanKeyKinds(f) {
    const out = [];
    const B = window.MD_BANDPTS;   // the band keys (sliders + points) of the C1 band – the band system's own delete
    if (B && B.ready && B.stage() === 'c1' && B.hasKeyAt(f)) out.push({ id: 'band', label: 'Klucz pasa łaty (▲ – suwaki „Pas na zewnątrz” / „Wtopienie” i punkty pasa)', del: (asked) => B.deleteKeyAt(f, asked ? { confirm: false } : undefined) });
    if (window.MD_CU_ANCHORS && window.MD_CU_ANCHORS.hasAt(f)) out.push({ id: 'anchor', label: 'Kotwica wyglądu (★)', del: () => window.MD_CU_ANCHORS.deleteAt(f) });
    return out;
  }
  async function deleteCleanKey(f) {
    const kinds = cleanKeyKinds(f);
    if (!kinds.length) return null;
    if (kinds.length === 1) return kinds[0].del();
    const pick = await window.UI.form({ title: `F${f}: co usunąć?`, ok: 'Usuń', cancel: 'Anuluj', tone: 'warn',
      html: `<p>W tej klatce jest klucz pasa łaty i kotwica wyglądu.</p>${kinds.map((k, i) => `<label class="chk" style="display:block;margin:4px 0"><input type="radio" name="cuDelKind" value="${k.id}"${i === 0 ? ' checked' : ''}> ${esc(k.label)}</label>`).join('')}<label class="chk" style="display:block;margin:4px 0"><input type="radio" name="cuDelKind" value="both"> Oba</label>`,
      submit: (root) => (root.querySelector('input[name="cuDelKind"]:checked') || {}).value || null });
    if (!pick) return null;
    for (const k of kinds) if (pick === 'both' || pick === k.id) await k.del(true);   // the band key: no second question
    return true;
  }
  function deleteStageKey(f) {
    if (cleanMode()) return deleteCleanKey(f);
    const m = stageKeyMod();
    if ((m === window.MD_ZONES || m === window.MD_BANDPTS) && m) return m.deleteKeyAt(f);
    if (m === window.MD_BRUSH && m) return m.deleteKeysAt(f);
    if ((m === window.MD_FT || m === window.MD_ROTO) && m) return m.deleteKeysAt(f);
    return deleteKeyAt(f);
  }
  // ---- copy / paste of keys (user decision 2026-11-24): Ctrl+C = the key of the current stage in this frame, Ctrl+V =
  // paste it in the current frame (Shift+Ctrl+V = add to the key there, where a key can be merged); RMB on any key mark =
  // menu Kopiuj / Wklej / Usuń (RMB used to delete at once). A clip = {kind, obj, owner, from, label, merge, data} from the
  // stage module's copyKeyAt; the module's pasteKeyAt writes it with its own endpoints and its own Ctrl+Z.
  const sam3KeyMod = {
    copyKeyAt(f) {
      f = kp(f);
      const pts = (S.points[f] || []).map((p) => p.slice());
      if (!pts.length) {
        const k = S.keys.find((x) => x.frame === f);
        if (k) status(`F${f}: klucz SAM 3.1 bez punktów (${k.kind || 'maska'}) – kopiowane są tylko klucze z punktów`, 'warn');
        return null;
      }
      return { kind: 'sam3', owner: 'sam3', label: `punkty SAM 3.1 (${pts.length})`, merge: true, data: pts };
    },
    hasKeyAt: (f) => (S.points[kp(f)] || []).length > 0 || !!keyOf(f),
    async pasteKeyAt(f, clip, merge) {
      f = kp(f);
      rememberPoints(f);
      S.points[f] = (merge ? (S.points[f] || []) : []).concat(clip.data.map((p) => p.slice()));
      markPoints(f); computePoints(f);   // SAM 3.1 makes the key (the server's undo: Ctrl+Z)
      return true;
    },
  };
  const keyMod = () => (S.stage === ST.SAM3 ? sam3KeyMod : stageKeyMod());
  const KIND_NAME = { sam3: 'SAM 3.1', brush: 'poprawki rdzenia', zone: 'strefy', band: 'pasa', ft: 'Final Touch', roto: 'kształtu' };
  function copyStageKey(f, pref) {
    const m = keyMod();
    if (!S.obj || S.auxMode || cleanMode() || !m || !m.copyKeyAt) { status('W tym etapie nie ma kluczy do kopiowania', 'warn'); return false; }
    const c = m.copyKeyAt(f, pref);
    if (!c) { if (!m.hasKeyAt || !m.hasKeyAt(f)) status(`F${f}: brak klucza do skopiowania`, 'warn'); return false; }
    S.keyClip = { ...c, obj: S.obj, from: f };
    toast(`Skopiowano klucz F${f}: ${c.label} – Ctrl+V wkleja w bieżącej klatce`, 2500);
    status(`Klucz F${f} w schowku (${c.label})`, 'ok');
    renderKeysLane();
    return true;
  }
  // why the clip cannot go to frame f in this stage ('' = it can)
  function pasteBlock(f) {
    const c = S.keyClip; const m = keyMod();
    if (!c) return 'schowek kluczy pusty – najpierw Ctrl+C na kluczu';
    if (!m || !m.pasteKeyAt || cleanMode() || S.auxMode) return 'w tym etapie nie ma kluczy';
    if (c.obj !== S.obj) return `klucz skopiowany z obiektu „${c.obj}”`;
    const kinds = m === sam3KeyMod ? ['sam3'] : (m.keyKinds ? m.keyKinds() : []);
    if (!kinds.includes(c.kind)) return `w schowku klucz ${KIND_NAME[c.kind] || c.kind}, nie tego etapu`;
    if (m.ownerOf && c.owner !== m.ownerOf(c.kind)) return `w schowku klucz innej warstwy / strefy / pasa (${c.label})`;
    if (c.from === f) return `to ta sama klatka (F${f})`;
    return '';
  }
  async function pasteStageKey(f, merge) {
    const why = pasteBlock(f);
    if (why) { status(`Nie wklejono: ${why}`, 'warn'); toast(`Nie wklejono: ${why}`, 3500); return false; }
    const c = S.keyClip; const m = keyMod();
    merge = !!(merge && c.merge);
    if ((!merge || c.mergeLabel) && m.hasKeyAt && m.hasKeyAt(f)
        && !(await V().uiConfirm(`F${f} ma już klucz ${KIND_NAME[c.kind] || ''}.\nZastąpić go kluczem z F${c.from} (${c.label})?${c.merge && !c.mergeLabel ? '\nShift+Ctrl+V = dołącz zamiast zastąpić.' : ''}\nCtrl+Z cofa.`, { ok: 'Zastąp' }))) return false;
    const ok = await m.pasteKeyAt(f, c, merge);
    if (ok) {
      toast(`Wklejono klucz F${c.from} → F${f} (${c.label})${merge ? ' – dołączony' : ''}`, 2500);
      renderKeysLane(); loadStages().catch(() => {}); V().render();
    }
    return ok;
  }
  // RMB on a key mark (every key lane): Kopiuj / Wklej tutaj / Dołącz / Usuń; `del` = the lane's own delete of frame f
  function keyMenu(anchor, f, del, pref) {   // pref: which key kind this lane holds (stage 5: 'zone' / 'band')
    const m = keyMod(); const why = pasteBlock(f); const c = S.keyClip;
    const items = [
      { label: `⧉ Kopiuj klucz F${f}   Ctrl+C`, disabled: !m || !m.copyKeyAt, run: () => copyStageKey(f, pref) },
      { label: c ? `📋 Wklej tutaj klucz F${c.from}   Ctrl+V` : '📋 Wklej   Ctrl+V', title: why || `Zastępuje klucz F${f} kluczem z F${c && c.from}`, disabled: !!why, run: () => run('btnDelKey', () => pasteStageKey(f, false)) },
    ];
    if (c && c.merge) items.push({ label: c.mergeLabel || `＋ Dołącz klucz F${c.from}   Shift+Ctrl+V`, title: why || c.mergeTitle || `Dodaje ${c.label} do klucza F${f}`, disabled: !!why, run: () => run('btnDelKey', () => pasteStageKey(f, true)) });
    items.push({ label: `🗑 Usuń klucz F${f}   Del`, run: () => (del ? del() : run('btnDelKey', () => deleteStageKey(f))) });
    window.UI.menu(anchor, items);   // placed at the mark first: the frame jump redraws the lanes (the mark is replaced)
    if (V().currentFrame !== f) V().goToFrame(f);
  }
  // the clip's source frame on the lanes (dashed outline) – so it is clear what Ctrl+V pastes
  const clipFrame = () => (S.keyClip && S.keyClip.obj === S.obj ? S.keyClip.from : null);
  // 🔑✕ follows the keys of the current stage right after any change (user report 2026-10-22: a new brush / zone /
  // Final Touch key could not be deleted until the playhead moved – the lane was redrawn only on a frame change)
  function updateDelKeyBtn() {
    const bdk = $('btnDelKey'); const v = V(); if (!bdk || !v) return;
    const has = cleanMode() ? cleanKeyKinds(v.currentFrame).length > 0
      : !!(S.obj && !S.auxMode && stageHasKey(v.currentFrame));
    bdk.disabled = !has; bdk.classList.toggle('has-key', has);
  }
  function renderKeysLane() {
    renderSegsLane();
    if (window.MD_ZONES && window.MD_ZONES.ready) window.MD_ZONES.renderLane();
    if (window.MD_BANDPTS && window.MD_BANDPTS.ready) window.MD_BANDPTS.renderLane();
    if (window.MD_FT && window.MD_FT.ready) window.MD_FT.renderLane();
    if (window.MD_ROTO && window.MD_ROTO.ready) window.MD_ROTO.renderLane();
    const lane = $('timelineKeys'); const v = V(); if (!lane || !v) return;
    lane.innerHTML = '';
    const range = Math.max(1, v.lastFrame - v.firstFrame);
    for (const { f: at, of } of window.MD_HELD ? window.MD_HELD.marks(S.keys.map((x) => x.frame)) : S.keys.map((x) => ({ f: x.frame, of: x.frame }))) {
      const k = { ...S.keys.find((x) => x.frame === of), frame: at };       // a key is marked on every copy of its picture
      const m = document.createElement('div');
      const hid = window.MD_LIFE && !window.MD_LIFE.visible(k.frame);   // outside the object's life: not used
      m.className = `key-mark ${k.author} ${k.kind || ''} ${k.frame === v.currentFrame ? 'cur' : ''}${hid ? ' life-hidden' : ''}`;
      m.style.left = `${100 * (k.frame - v.firstFrame) / range}%`;
      m.title = `${hid ? 'POZA ZAKRESEM ŻYCIA (nieużywany) · ' : ''}Klucz F${k.frame} · ${k.author === 'user' ? 'użytkownik' : 'automatyczny'} · ${{ points: 'punkty', brush: 'pędzel', polygon: 'wielokąt', mask: 'maska', correction: 'korekta' }[k.kind] || k.kind || ''} · klik = skok · dwuklik = usuń klucz · PPM = kopiuj / wklej / usuń`;
      m.addEventListener('click', (e) => { e.stopPropagation(); v.goToFrame(k.frame); });
      m.addEventListener('dblclick', (e) => { e.stopPropagation(); e.preventDefault(); v.goToFrame(k.frame); run('btnDelKey', () => deleteKeyAt(k.frame)); });   // Z6
      if (S.stage === ST.SAM3) m.addEventListener('contextmenu', (e) => { e.preventDefault(); e.stopPropagation(); keyMenu(m, k.frame, () => run('btnDelKey', () => deleteKeyAt(k.frame))); });
      if (k.frame === clipFrame() && S.keyClip.kind === 'sam3') m.classList.add('clip-src');
      lane.appendChild(m);
    }
    updateDelKeyBtn();
    renderLoadBar();
    for (const f of pendingPointFrames()) {
      if (S.keys.some((k) => k.frame === f) && !S.pointsFailed[f]) continue;
      const m = document.createElement('div');
      m.className = `key-mark pending ${f === v.currentFrame ? 'cur' : ''}`;
      m.style.left = `${100 * (f - v.firstFrame) / range}%`;
      m.title = `F${f}: punkty jeszcze NIE są kluczem${S.pointsFailed[f] ? ` (${S.pointsFailed[f]})` : ''} · klik = skok · dwuklik = usuń`;
      const del = () => run('btnDelKey', () => deleteKeyAt(f));
      m.addEventListener('click', (e) => { e.stopPropagation(); v.goToFrame(f); });
      m.addEventListener('dblclick', (e) => { e.stopPropagation(); e.preventDefault(); v.goToFrame(f); del(); });
      if (S.stage === ST.SAM3) m.addEventListener('contextmenu', (e) => { e.preventDefault(); e.stopPropagation(); keyMenu(m, f, del); });
      lane.appendChild(m);
    }
    const badge = $('frameKeyBadge');
    if (badge) {
      const k = keyOf(v.currentFrame);
      const pts = S.points[kp(v.currentFrame)] || [];
      badge.style.display = k ? '' : 'none';
      if (k) badge.textContent = `🔑 ${k.kind === 'points' ? `punkty ${pts.filter((p) => p[2] > 0).length}+ / ${pts.filter((p) => p[2] < 0).length}−` : ({ brush: 'pędzel', polygon: 'wielokąt', correction: 'korekta', mask: k.author === 'auto' ? 'auto' : 'maska' }[k.kind] || k.kind)}`;
    }
  }
  function renderKeyLists() {
    const items = S.keys.map((k) => `<span class="key-chip ${k.author}" data-f="${k.frame}" title="skok do klatki">${k.frame}${k.kind === 'points' ? '•' : ''}${k.author === 'auto' ? 'a' : ''}</span>`).join(' ') || '<span class="muted">brak</span>';
    for (const id of ['st1Keys']) { const b = $(id); if (!b) continue; b.innerHTML = `Klucze: ${items}`; b.querySelectorAll('.key-chip').forEach((c) => c.addEventListener('click', () => V().goToFrame(+c.dataset.f))); }
    updatePointsBox();
  }
  function keyStep(dir) {
    const v = V(); if (!v || !S.keys.length) return;
    const fs = S.keys.map((k) => k.frame).sort((a, b) => a - b);
    const nx = dir > 0 ? fs.find((f) => f > v.currentFrame) : fs.slice().reverse().find((f) => f < v.currentFrame);
    if (nx !== undefined) v.goToFrame(nx); else toast(dir > 0 ? 'To ostatni klucz' : 'To pierwszy klucz');
  }

  // „Kopiuj punkty pasa z”: outline zones of stage 5 with points and the other stages' bands with points (2026-10-22)
  // the shared object band (2026-10-22) is one source; detached stages / zones with their own points are the others
  async function fillBandSources(pfx) {
    const sel = $(`${pfx}BandSrc`), btn = $(`${pfx}BandCopy`); if (!sel || !S.obj) return;
    const me = { ep: 'matanyone', vm: 'videomama', lx: 'ltx' }[pfx];
    const label = { matanyone: 'MatAnyone2', videomama: 'VideoMaMa', ltx: 'LTX-2.5' };
    const opts = [];
    try {
      const d = await api('GET', `/api/object/${S.obj}/band`);
      if (d.points) opts.push('<option value="band">pas obiektu (wspólny)</option>');
      for (const o of d.owners || []) {
        if (o.mode !== 'own' || o.key === me || !o.points) continue;
        opts.push(`<option value="${o.key}">${o.key.startsWith('zone:') ? `ViTMatte – strefa ${o.key.slice(5)}` : label[o.key]} – własny pas</option>`);
      }
    } catch (e) { /* no band */ }
    sel.innerHTML = opts.join('') || '<option value="">— brak punktów w innych silnikach —</option>';
    if (btn) btn.disabled = !opts.length;
    if (window.MD_BANDPTS && window.MD_BANDPTS.ready) window.MD_BANDPTS.renderMode();   // badge + copy row only when detached
  }

  async function loadEdge() {
    const d = await api('GET', `/api/object/${S.obj}/edge_modes`);
    $('st4Edge').innerHTML = d.modes.map((m) => `<option value="${m.mode}" ${m.enabled ? '' : 'disabled'} title="${esc(m.why || '')}">${esc(m.label)}${m.enabled ? '' : ' (niedostępne)'}</option>`).join('');
    $('st4Edge').value = d.current;
    $('st4EdgeWhy').textContent = d.reason || '';
    const o = S.objects.find((x) => x.name === S.obj) || {};
    // one band like the stage-5 zone (user decision 2026-10-24): the server's band (unset = the zone defaults), no automat
    const bp = d.band_px || [o.band_out_px ?? 0, o.band_in_px ?? 0];
    const bf = d.band_feather_px || [o.band_in_feather_px ?? 0, o.band_out_feather_px ?? 0];
    const eff = { band_out_px: bp[0], band_in_px: bp[1], band_in_feather_px: bf[0], band_out_feather_px: bf[1] };
    for (const [id, k] of [['o4Out', 'band_out_px'], ['o4In', 'band_in_px'], ['o4Feather', 'band_in_feather_px'], ['o4OutFeather', 'band_out_feather_px']]) { $(id).value = eff[k] ?? 0; $(`${id}V`).value = eff[k] ?? 0; }
    o.band_out_px = bp[0]; o.band_in_px = bp[1];   // the effective (shared) band: the whiskers' live scale (setLive) reads them
    S.epvParams = null;                             // the band preview asks with the palette as filled now, never a stale copy
    if (o.band_in_feather_px == null) { o.band_in_feather_px = bf[0]; o.band_out_feather_px = bf[1]; }
    fillBandSources('ep').catch(() => {});
    if (window.MD_BANDPTS && window.MD_BANDPTS.ready) { window.MD_BANDPTS.dirty(); window.MD_BANDPTS.onFrame(); }
    $('o4Smooth').value = o.temporal_smoothing || 'normal'; $('o4Lupa').value = o.thin_lens || 'auto';
    $('o4MaScale').value = o.ma_scale_mode || 'auto';
    $('o4MaScaleL').style.display = d.modes.some((m) => m.mode === 'matanyone' && m.enabled) ? '' : 'none';
    $('o4Backlit').checked = o.use_backlit !== false;
    $('o4BacklitL').style.display = d.modes.some((m) => m.mode === 'backlit') ? '' : 'none';
  }

  async function loadQA() {
    S.qa = null; S.edgeFix = null;
    const ebox = $('st4EdgeFix'); if (ebox) ebox.innerHTML = '';
    const tr = $('timelineTrack'); if (tr) tr.querySelectorAll('.qa-cell').forEach((x) => x.remove());
    const ban = $('st4Banner'); if (ban) ban.style.display = 'none';
    const sum = $('st4QA'); if (sum) sum.textContent = '';
    if (!S.obj) return;
    if (S.stage === ST.EXPERIMENTS && !S.exRun) {   // stage 5: QA of the chosen base only (user decision 2026-10-16)
      if (sum) sum.textContent = 'QA: wybierz maskę bazową w palecie „Eksperymenty” – QA i propozycje krawędzi policzą się na niej';
      return;
    }
    const qv = S.stage === ST.EXPERIMENTS && S.exRun ? `?v=${encodeURIComponent(S.exRun)}` : '';   // the chosen base (2026-10-16)
    let d; try { d = await api('GET', `/api/object/${S.obj}/qa${qv}`); } catch (e) { d = null; }
    if (!d || !d.colours) { if (sum) sum.textContent = S.stage === ST.EXPERIMENTS ? 'QA: wybierz maskę bazową w palecie „Eksperymenty” i „▶ Analizuj”' : 'QA: brak wyniku finalnego'; return; }   // {} = no version yet (Z17)
    S.qa = d;
    const v = V(); const n = Math.max(1, v.lastFrame - v.firstFrame + 1);
    const col = { green: 'rgba(34,197,94,0.55)', yellow: 'rgba(234,179,8,0.75)', red: 'rgba(239,68,68,0.85)' };
    for (const [f, c] of Object.entries(d.colours)) {
      const x = document.createElement('div'); x.className = 'qa-cell';
      x.style.cssText = `left:${100 * (f - v.firstFrame) / n}%;width:${100 / n}%;background:${col[c]};`;
      const fl = d.flags[f] || []; x.title = `F${f}: ${fl.map((q) => q[1]).join('; ') || 'OK'}`; tr && tr.appendChild(x);
    }
    if (d.banner && ban) { ban.textContent = d.banner; ban.style.display = 'block'; }
    const bad = Object.values(d.colours).filter((c) => c !== 'green').length;
    if (sum) sum.textContent = `QA: migotanie (mediana) ${d.flicker_median} ${d.flicker_median <= 0.004 ? '✓' : '✗ > 0.004'} · flagi: ${bad} kl.`;
    renderEdgeFix(d);
    loadRuns().catch(() => {});
  }
  // ---- Z2: versions runs/v### – preview without recomputing, set active, B = active <-> previous
  async function loadRuns() {
    const box = $('st4Runs'); if (!box || !S.obj) return;
    const d = await api('GET', `/api/object/${S.obj}/runs`);
    S.runs = d.runs; S.activeRun = d.active_run;
    if (S.viewRun && !d.runs.some((r) => r.run === S.viewRun)) S.viewRun = null;
    box.innerHTML = d.runs.length ? d.runs.slice().reverse().map((r) => `<div class="row-item run-row ${(S.viewRun || d.active_run) === r.run ? 'cur' : ''}" data-run="${r.run}" style="cursor:pointer" title="Klik = pokaż tę wersję (nic nie przelicza)">
      <span><b>${r.run}</b>${r.active ? ' ★' : ''} · ${esc(r.edge_mode || '')}${r.stage ? ` · ${esc(stageOfRun(r))}` : ''} · ${r.seconds ?? '?'} s · QA ${r.gate_ok == null ? '–' : (r.gate_ok ? 'OK' : 'flagi')} · migotanie ${r.flicker_median ?? '–'} · flagi ${r.n_flags}${r.edge_corrected ? ' · poprawka krawędzi' : ''}${r.motion_blur ? ` · motion blur ×${r.motion_blur.strength}, ${r.motion_blur.shutter_deg}° (z ${esc(r.motion_blur.base_run || '?')})` : ''}${r.base_run ? ` · z bazy ${esc(r.base_run)}${r.base_outdated ? ' <span class="warn" title="Ten etap ma już nowszy wynik">(baza nieaktualna)</span>' : ''}` : ''}</span>
      ${r.active ? '' : `<button class="btn btn-ghost btn-sm" data-act="${r.run}" title="Eksport i obiekty zależne użyją tej wersji">Ustaw jako aktywną</button>`}</div>${window.MD_ZONES && window.MD_ZONES.ready ? window.MD_ZONES.runDetailsHtml(r) : ''}`).join('') : 'brak wersji';
    box.querySelectorAll('.run-row').forEach((el) => el.addEventListener('click', (e) => {
      if (e.target.dataset.act || e.target.closest('.run-zones')) return;
      showRun(el.dataset.run === d.active_run ? null : el.dataset.run);
    }));
    box.querySelectorAll('button[data-act]').forEach((b) => b.addEventListener('click', () => run('st4Runs', async () => {
      const r = await api('PUT', `/api/object/${S.obj}/active_run`, { run: b.dataset.act });
      S.viewRun = null; clearOverlays(); await refreshList(S.obj); await loadStages();
      status(`Aktywna wersja: ${r.active_run}${r.dependents_to_recompute.length ? ` · do przeliczenia: ${r.dependents_to_recompute.join(', ')}` : ''}`, 'ok');
      loadQA();
    })));
    updateRunHud();
    renderCmp();   // stage-4 comparison lists follow the versions
  }
  function showRun(runName) {
    S.viewRun = runName;
    if (!runName) S.cmpMode = null;
    // the view stays what the user picked on top (Plate / Core / Alpha / Comp, user decision 2026-10-26): entering a stage
    // put its version A here and switched (and remembered) Alpha, so every stage after it opened in Alpha
    updateViewTabs(); restoreUserView();   // Alpha / Comp follow the version shown (a stage's A arrives after entering it)
    V().render();
    const box = $('st4Runs'); if (box) box.querySelectorAll('.run-row').forEach((el) => el.classList.toggle('cur', el.dataset.run === (runName || S.activeRun)));
  }
  function updateRunHud() { V().render(); }
  function toggleRunB() {
    if (!versionStage()) return;                    // the core has no versions
    if (cmpKey('b')) return;                         // stages with the version comparison: B = field B
    const runs = (S.runs || []).map((r) => r.run);
    if (runs.length < 2 || !S.activeRun) { toast('Jedna wersja – nie ma z czym porównać'); return; }
    const i = runs.indexOf(S.activeRun);
    const prev = runs[i > 0 ? i - 1 : runs.length - 1];
    showRun(S.viewRun ? null : prev);
    toast(`${S.activeRun} ↔ ${prev} · na ekranie: ${S.viewRun || S.activeRun}`);
  }
  // ---- Z27 pkt 1: edge correction proposal (no automatic second round)
  function edgePiecesFor(f) {
    const ef = S.edgeFix; if (!ef) return null;
    if (f in ef.cache) return ef.cache[f];
    ef.cache[f] = null;
    api('GET', `/api/object/${S.obj}/edge_pieces/${f}?v=${ef.run}`).then((d) => { ef.cache[f] = d.pieces || []; if (V().currentFrame === f) V().render(); }).catch(() => { ef.cache[f] = []; });
    return null;
  }
  function renderEdgeFix(d) {
    const box = $('st4EdgeFix'); if (!box) return;
    const e = (d && d.edge) || {};
    const activeRun = S.objects.find((o) => o.name === S.obj)?.tool?.active_run || null;
    if (!e.fix_available && e.fix_why && (e.pieces || []).length) {   // proposals measured, fix not for this version
      S.edgeFix = { run: d.run || activeRun, pieces: e.pieces, skip: new Set(), cache: {}, dismissed: false, available: false, why: e.fix_why };
      box.innerHTML = `<div class="sec-title">Krawędź – propozycje (${e.pieces.length})</div><div class="muted">Mediana ${e.before} px. ${esc(e.fix_why)}</div>`;
      return;   // (only backlit bases say why: their edge is not corrected)
    }
    if (!e.fix_available || !(e.pieces || []).length) {
      S.edgeFix = null;
      box.innerHTML = e.corrected ? `<div class="muted">Poprawka krawędzi zastosowana (z ${esc(e.base_run || '?')}): mediana ${e.before ?? '?'} → ${e.after} px</div>`
        : (e.pieces_to_fix === 0 ? '<div class="muted">Krawędź: brak odcinków do poprawy</div>' : '');
      return;
    }
    S.edgeFix = { run: d.run || activeRun, pieces: e.pieces, skip: new Set(), cache: {}, dismissed: false, available: true };
    if (!S.edgeFix.run) { S.edgeFix = null; box.innerHTML = ''; return; }
    const rows = e.pieces.map((p) => `<label class="chk edge-piece" data-first="${p.first}" title="F${p.first}–${p.last}, ${p.n_frames} kl.; klik na nazwę = skok do klatki">
      <input type="checkbox" data-piece="${esc(p.id)}" checked> <span style="color:${p.kind === 'halo' ? '#ff5050' : '#4c8cff'}">■</span>
      <a href="#" data-jump="${p.first}">${esc(p.id)}</a> F${p.first}–${p.last} · ${p.median_px > 0 ? '+' : ''}${p.median_px} px ${p.kind === 'halo' ? '(halo → zwęź)' : '(ucięcie → poszerz)'}</label>`).join('');
    box.innerHTML = `<div class="sec-title">Poprawka krawędzi</div>
      <div class="muted">${e.pieces.length} odcinków, mediana ${e.before} px. Czerwony = halo (zwęź), niebieski = ucięcie (poszerz). Odznacz odcinki na fałszywych krawędziach (wzór, tło o podobnej jasności).</div>
      <div class="edge-pieces" style="max-height:160px;overflow:auto">${rows}</div>
      <div class="row"><button class="btn btn-primary btn-sm" id="st4EdgeApply" title="Nowa wersja z poprawką zaznaczonych odcinków (aktywna wersja zostaje do porównania)">✔ Zastosuj poprawkę krawędzi</button>
      <button class="btn btn-ghost btn-sm" id="st4EdgeSkip" title="Zostaw wersję bez poprawki">Pomiń</button></div>`;
    box.querySelectorAll('input[data-piece]').forEach((c) => c.addEventListener('change', () => {
      if (c.checked) S.edgeFix.skip.delete(c.dataset.piece); else S.edgeFix.skip.add(c.dataset.piece);
      V().render();
    }));
    box.querySelectorAll('.edge-piece').forEach((row) => {   // hovering a row highlights its piece on the viewer
      const id = row.querySelector('input[data-piece]').dataset.piece;
      row.addEventListener('mouseenter', () => { if (S.edgeFix) { S.edgeFix.hover = id; V().render(); } });
      row.addEventListener('mouseleave', () => { if (S.edgeFix && S.edgeFix.hover === id) { S.edgeFix.hover = null; V().render(); } });
    });
    box.querySelectorAll('a[data-jump]').forEach((a) => a.addEventListener('click', (ev) => { ev.preventDefault(); V().goToFrame(+a.dataset.jump); }));
    $('st4EdgeSkip').addEventListener('click', () => { S.edgeFix.dismissed = true; box.innerHTML = '<div class="muted">Poprawka krawędzi pominięta (wersja bez zmian)</div>'; V().render(); });
    $('st4EdgeApply').addEventListener('click', () => run('st4EdgeApply', async () => {
      // 2026-10-16: the correction shifts the edge of THIS base and computes it with the palette's edge engine
      if (S.edgeFix && S.exRun !== S.edgeFix.run) S.exRun = S.edgeFix.run;
      await expCompute(true);
    }));
  }
  // legend of the edge pieces; built here too, so a cached old index.html without it still gets one
  function edgeLegendEl() {
    let lg = $('edgeLegend'); if (lg) return lg;
    const w = $('canvasWrapper'); if (!w) return null;
    lg = el(`<div class="edge-legend" id="edgeLegend" style="display:none">
      <span><i style="background:#ff3c3c"></i>halo → zwęź</span><span><i style="background:#3c8cff"></i>ucięcie → poszerz</span>
      <span><i class="off"></i>odznaczony</span><span class="muted">klik na odcinek = odznacz / zaznacz</span></div>`);
    w.appendChild(lg); return lg;
  }
  // piece of the current frame under the cursor (within 8 screen px), or null
  function edgePieceAt(e) {
    if (!(S.obj && !S.auxMode && S.stage === ST.EXPERIMENTS && S.edgeFix && !S.edgeFix.dismissed)) return null;
    const v = V(); const ep = S.edgeFix.cache[v.currentFrame]; if (!ep || !ep.length) return null;
    const img = v.getCurrentImage && v.getCurrentImage(); const ps = plateSize(); if (!img || !ps) return null;
    const k = img.width / ps[0]; const r = v.canvas.getBoundingClientRect();
    const x = (e.clientX - r.left - v.panX) / v.zoom / k, y = (e.clientY - r.top - v.panY) / v.zoom / k;
    const tol = 8 / (v.zoom * k);
    let best = null, bd = tol;
    for (const pc of ep) {
      const p = pc.pts;
      for (let i = 0; i < p.length; i++) {
        const a = p[i], b = p[Math.min(i + 1, p.length - 1)];
        const dx = b[0] - a[0], dy = b[1] - a[1], L = dx * dx + dy * dy;
        const t = L ? Math.max(0, Math.min(1, ((x - a[0]) * dx + (y - a[1]) * dy) / L)) : 0;
        const d = Math.hypot(x - a[0] - t * dx, y - a[1] - t * dy);
        if (d < bd) { bd = d; best = pc; }
      }
    }
    return best;
  }
  function toggleEdgePiece(pc) {
    const ef = S.edgeFix; const off = !ef.skip.has(pc.id);
    if (off) ef.skip.add(pc.id); else ef.skip.delete(pc.id);
    const c = document.querySelector(`#st4EdgeFix input[data-piece="${CSS.escape(pc.id)}"]`);
    if (c) {
      c.checked = !off;
      const row = c.closest('.edge-piece'); row.scrollIntoView({ block: 'nearest' });
      row.classList.add('flash'); setTimeout(() => row.classList.remove('flash'), 900);
    }
    status(`${pc.id}: ${off ? 'odznaczony (bez poprawki)' : 'zaznaczony'} · ${pc.kind === 'halo' ? 'halo → zwęź' : 'ucięcie → poszerz'}`, 'ok');
    V().render();
  }

  function nextFlag() {
    if (!S.qa) { toast('Brak QA – najpierw „Przelicz finalnie”'); return; }
    const v = V(); const fl = Object.entries(S.qa.colours).filter(([f, c]) => c !== 'green').map(([f]) => +f).sort((a, b) => a - b);
    const nx = fl.find((f) => f > v.currentFrame) ?? fl[0];
    if (nx !== undefined) { v.goToFrame(nx); status(`F${nx}: ${(S.qa.flags[nx] || []).map((q) => q[1]).join('; ')}`); } else toast('Brak flag – QA zielone');
  }

  async function loadZones() {   // the zone panel (static/zones.js, plan step 5) owns the list
    if (window.MD_ZONES && window.MD_ZONES.ready) await window.MD_ZONES.load();
  }

  // ------------------------------------------------------------------------------------------------ points (stage 1)
  function updatePointsBox() {   // UI v4: the points state lives on the palette only (ppInfo / ppCompute / ppClear)
    renderPointsPalette();
  }
  // Points (user request 2026-10-15): a click only places / removes a point; SAM3 runs on „▶ Przelicz klatkę” (palette, panel, Enter).
  // Points not computed yet are orange; before any computation of the object they are computed anyway (ensurePointsSaved).
  // Ctrl+Z on SAM 3.1 points (user 2026-12-09): one point at a time – a per-frame history of the points before every
  // click / Delete / „Wyczyść punkty” (the server's undo removed the whole key = every point at once)
  const ptsHistKey = (f) => `${S.obj}|${f}`;
  // held frames (static/held.js): one set of points / one key for every copy of a picture; kp(f) = the frame that holds it
  const kp = (f) => (window.MD_HELD ? window.MD_HELD.key(f, (x) => {
    if (S.pointsDirty[x] || S.pointsFailed[x] || S.pointsBusy[x]) return '~';      // points not computed yet = the newest
    const k = S.keys.find((y) => y.frame === x);
    return k ? k.t || true : (S.points[x] || []).length > 0;
  }) : f);
  function rememberPoints(f) {
    const k = ptsHistKey(f);
    (S.ptsUndo[k] = S.ptsUndo[k] || []).push((S.points[f] || []).map((p) => p.slice()));
    if (S.ptsUndo[k].length > 200) S.ptsUndo[k].shift();
    delete S.ptsRedo[k];
  }
  function undoPoints(f, redo) {   // f = kp(…)
    const k = ptsHistKey(f);
    const from = redo ? S.ptsRedo : S.ptsUndo, to = redo ? S.ptsUndo : S.ptsRedo;
    if (!(from[k] || []).length) return false;
    (to[k] = to[k] || []).push((S.points[f] || []).map((p) => p.slice()));
    S.points[f] = from[k].pop();
    markPoints(f);
    const n = S.points[f].length;
    status(redo ? `F${f}: ponowiono punkt (zostało ${n}) – „▶ Przelicz klatkę” zapisze klucz`
      : `F${f}: cofnięto punkt (zostało ${n}) – „▶ Przelicz klatkę” zapisze klucz`);
    return true;
  }
  // points not computed yet (drafts) belong to ONE object: kept over a reload of its keys, put aside when another object
  // is picked (user report 2026-12-16: only the „dirty” flags survived – empty marks nothing could delete, also on the
  // other object, where the flush after a job sent them as „no points” = its key in that frame deleted)
  const pointsPending = (f) => !!(S.pointsDirty[f] || S.pointsFailed[f]);
  function pointDrafts() {
    const out = {};
    for (const f of Object.keys(S.pointsDirty)) if (S.pointsDirty[f] && S.points[f]) out[f] = S.points[f];
    return out;
  }
  function switchPointDrafts() {
    if (S.ptsObj === S.obj) return;
    if (S.ptsObj) S.ptsStash[S.ptsObj] = pointDrafts();
    S.ptsObj = S.obj;
    S.points = { ...(S.ptsStash[S.obj] || {}) }; delete S.ptsStash[S.obj];
    S.pointsDirty = {}; S.pointsFailed = {}; S.pointsBusy = {};
    for (const f of Object.keys(S.points)) S.pointsDirty[f] = true;
  }
  function markPoints(f) {
    // no points and no key in this frame = nothing to compute, so no mark on the timeline either
    S.pointsDirty[f] = (S.points[f] || []).length > 0 || S.keys.some((k) => k.frame === f);
    if (!S.pointsDirty[f]) delete S.pointsFailed[f];
    updatePointsBox(); V().render(); renderKeysLane();
  }
  const promptField = () => { const e = $('st1Prompt'); return e ? e.value.trim() : null; };
  function computePoints(f) {   // -> the promise of the SAM 3.1 run (undefined = nothing to compute)
    f = kp(f);
    if (!S.obj) return;
    // recompute on demand: points, or the prompt alone (e.g. after „Wyczyść punkty” + a new prompt – bug 2026-10-15)
    if (!S.pointsDirty[f] && !S.pointsFailed[f]) S.pointsDirty[f] = !!(S.points[f] || []).length || !!promptField();
    if (!S.pointsDirty[f]) { status('Brak punktów i promptu – postaw punkt albo wpisz prompt', 'warn'); return; }
    delete S.pointsFailed[f];
    return flushPoints(f);
  }
  function clearPoints(f) {
    f = kp(f);
    if (!(S.points[f] || []).length) return;
    rememberPoints(f); S.points[f] = []; markPoints(f);
    if (S.pointsDirty[f]) status(`F${f}: punkty wyczyszczone – „▶ Przelicz klatkę” usunie klucz z punktów tej klatki`, 'warn');
    else status(`F${f}: punkty wyczyszczone (Ctrl+Z cofa)`, 'ok');
  }
  const ptsPos = {
    get: () => { try { return JSON.parse(localStorage.getItem('md_points_palette') || 'null'); } catch (e) { return null; } },
    set: (p) => { try { if (p) localStorage.setItem('md_points_palette', JSON.stringify(p)); else localStorage.removeItem('md_points_palette'); } catch (e) { /* storage blocked */ } },
  };
  // the how-to of the points and of the key correction (was in the stage-1 panel, UI v4: behind (i) on this palette)
  window.UI.infoText('md-sam3-howto', { title: 'Punkty SAM 3.1 – jak to działa', html: `<h4>Punkty → klucz klatki</h4><ul><li><b class="ok">Punkt + <kbd>G</kbd></b> dodaje to, co wskazujesz, <b class="err">Punkt − <kbd>R</kbd></b> odejmuje.</li><li><kbd>PPM</kbd> odwrotny znak · klik na punkt = usuń · <kbd>Alt</kbd> łapka · <kbd>Esc</kbd> wyłącza narzędzie.</li><li>Prompt (opcjonalny) mówi SAM 3.1, od czego zacząć maskę.</li><li>Kilka takich samych obiektów: dopisz liczbę, np. <code>ice blocks:6</code> = do 6 sztuk. Bez liczby SAM 3.1 bierze tylko jeden, najpewniejszy. Różne rzeczy rozdziel przecinkiem: <code>ice blocks:6, puppet</code>.</li><li>Sprawdź pisownię – przy literówce SAM 3.1 może zaznaczyć inny obiekt.</li><li><b>▶ Przelicz klatkę</b> <kbd>Enter</kbd> – maska tej klatki staje się kluczem (różowa nakładka). Pomarańczowe punkty = jeszcze nieprzeliczone.</li><li>Usunięcie klucza: <b>✕ Wyczyść punkty</b>, potem <b>▶ Przelicz klatkę</b>.</li></ul><h4>Zła klatka – korekta klucza</h4><ul><li><b class="ok">Korekta + <kbd>K</kbd></b> – klik w dziurę, <b class="err">Korekta − <kbd>L</kbd></b> – klik na wyciek. Reszta maski bez zmian.</li><li><b>Pędzel klucza ±</b> – domaluj / zmaż; od razu zapisuje klucz.</li><li>Na koniec <b>▶▶ Przelicz nieaktualne</b> – rdzeń w pozostałych klatkach.</li></ul><p class="md-info-note">Poprawki bez SAM 3.1 (pędzel śledzony CoTrackerem3): zakładka „Poprawki rdzenia”.</p>` });
  function buildPointsPalette() {   // once, at start (hidden): wire() attaches the prompt / detect handlers to its controls
    const w = $('canvasWrapper'); if (!w) return null;
    let box = $('pointsPalette');
    if (!box) {
      box = el(`<div class="pts-palette" id="pointsPalette" style="display:none">
        <div class="pp-head" title="Przeciągnij, żeby przesunąć paletę (dwuklik = z powrotem w rogu)"><span class="ol-grip">⠿</span> Punkty SAM 3.1${window.UI.infoBtn('md-sam3-howto', 'Punkty SAM 3.1 – jak to działa')}</div>
        <div class="pp-empty">
          <button type="button" class="btn btn-primary" id="ppFirstObj" title="Nazwij obiekt i (opcjonalnie) opisz go promptem – potem punkty / prompt w klatce i „▶ Przelicz klatkę”">＋ Dodaj pierwszy obiekt</button>
          <div class="muted">W ujęciu nie ma jeszcze obiektów. Dodaj obiekt, potem zaznacz go punktami albo opisz promptem i policz klatkę.</div>
        </div>
        <div class="pp-info" id="ppInfo"></div>
        <div class="pp-tools">
          <button type="button" class="tool-btn pp-tool" data-t="pt_add" title="Punkt + [G]: klik = DODAJ to, co wskazujesz (PPM = punkt −; Alt = łapka); klik na istniejący punkt = usuń. Kliknij ponownie, żeby wyłączyć"><span class="tool-icon">🎯+</span><span class="tool-label">Punkt + G</span></button>
          <button type="button" class="tool-btn pp-tool" data-t="pt_remove" title="Punkt − [R]: klik = ODEJMIJ to, co wskazujesz (PPM = punkt +; Alt = łapka); klik na istniejący punkt = usuń"><span class="tool-icon">🎯−</span><span class="tool-label">Punkt − R</span></button>
        </div>
        <input id="st1Prompt" class="form-input" placeholder="prompt EN (opcjonalnie), np. woman with long hair" autocomplete="off"
          title="Prompt = baza maski klatki; punkty + dodają, punkty − odejmują. Zapisywany w obiekcie (Enter / wyjście z pola). Kilka sztuk: nazwa:liczba, np. ice blocks:6">
        <!-- engine/invert.py (user 2026-12-21): select the background, the object = the rest; only here, the edge gets the inverted mask -->
        <label class="pp-invert" title="Zaznacz tło (np. białą ścianę na backlicie), a obiektem stanie się cała reszta kadru. Krawędź i eksport dostają odwróconą maskę">
          <input type="checkbox" id="ppInvert" title="Zaznacz tło (np. białą ścianę na backlicie), a obiektem stanie się cała reszta kadru. Krawędź i eksport dostają odwróconą maskę"> Odwróć maskę</label>
        <div class="pp-clear-row"><button type="button" class="btn btn-ghost btn-xs pp-clear" id="ppClear" title="Usuń wszystkie punkty tej klatki (klucz zniknie po „Przelicz klatkę”)">✕ Wyczyść punkty</button></div>
        <!-- frame / whole-shot run: the same pair as the edge stages (user request 2026-12-06), the next step lit -->
        <div class="pp-btns md-run-pair"><button type="button" class="btn btn-secondary btn-sm" id="ppCompute" title="Policz maskę tej klatki: prompt (baza) + punkty + (dodaj) − punkty − (odejmij); zapis jako klucz (Enter)">▶ Przelicz klatkę</button><button type="button" class="btn btn-secondary btn-sm" id="ppAll" title="Liczy tylko to, co nieaktualne po ostatnim przeliczeniu: odcinki ze zmienionymi kluczami (reszta z cache). Za pierwszym razem – całe ujęcie (kadry automatycznie, gdy trzeba + rdzeń SAM 3.1)">▶▶ Przelicz nieaktualne</button></div>
        <div class="pp-life pp-ext" id="ppExt"></div>
      </div>`);
      w.appendChild(box);
      makeFloating(box, w, '.pp-head', ptsPos);
      $('ppFirstObj').addEventListener('click', () => newObjectDialog());
      $('ppCompute').addEventListener('click', () => computePoints(V().currentFrame));
      $('ppClear').addEventListener('click', () => clearPoints(V().currentFrame));
      $('ppAll').addEventListener('click', () => run('ppAll', computeAll));
      $('ppInvert').addEventListener('change', async (e) => {
        const on = e.target.checked, n = S.obj;
        try {
          await api('PUT', `/api/object/${n}/settings`, { core_invert: on });
          await refreshList(n);      // masks are drawn again; the core and the edge after it get ↻
          status(on ? `Maska „${n}” odwrócona: obiektem jest wszystko poza zaznaczeniem` : `Maska „${n}” bez odwrócenia`, 'ok');
        } catch (er) { e.target.checked = !on; status(`Nie odwrócono: ${er.message}`, 'err'); }
      });
      $('ppExt').addEventListener('click', (e) => {
        const t = e.target.closest('[data-ext]'); if (!t || t.disabled) return;
        if (t.dataset.ext === 'load') coreImportDialog(); else coreImportRemove();
      });
      box.querySelectorAll('.pp-tool').forEach((b) => b.addEventListener('click', () => setTool(b.dataset.t)));
    }
    return box;
  }
  function renderPointsPalette() {
    const w = $('canvasWrapper'); const box = buildPointsPalette(); if (!w || !box) return;
    // no object yet (user request 2026-10-16): the palette shows only "Add first object" – the obvious first step
    const empty = S.stage === ST.SAM3 && !S.obj && !S.auxMode && !!(V() && V().projectLoaded);
    box.classList.toggle('empty', empty);
    if (empty) { box.style.display = $('newObjPalette') ? 'none' : ''; return; }
    const show = S.stage === ST.SAM3 && !!S.obj && !S.auxMode && !!(V() && V().projectLoaded);
    if (!show) { box.style.display = 'none'; return; }
    box.style.display = '';
    const f = kp(V().currentFrame); const pts = S.points[f] || [];
    const pos = pts.filter((p) => p[2] > 0).length, neg = pts.length - pos;
    const busy = S.pointsBusy[f], dirty = !!(S.pointsDirty[f] || S.pointsFailed[f]);
    const k = S.keys.find((x) => x.frame === f);
    $('ppInfo').innerHTML = `F${V().currentFrame}: <b>${pos}</b> + / <b>${neg}</b> −` +
      (busy ? ' · <span class="busy">⏳ SAM 3.1 liczy…</span>' : dirty ? ' · <span class="err">● nieprzeliczone</span>' : k ? ' · <span class="ok">🔑 klucz</span>' : '');
    // a prompt alone is enough (bug 2026-10-15: the prompt typed in the „Nowy obiekt” dialog is in the field but was not
    // "typed here", so the button stayed disabled until the user retyped it)
    const promptOnly = !pts.length && !!promptField() && !k;
    $('ppCompute').disabled = !!busy || (!dirty && !pts.length && !promptField());
    const frameNext = (dirty || promptOnly) && !busy;   // the lamp: this frame first, then the whole shot (updateRunPairs style)
    $('ppCompute').classList.toggle('md-next', frameNext && !$('ppCompute').disabled);
    $('ppClear').disabled = !pts.length || !!busy;
    box.querySelectorAll('.pp-tool').forEach((b) => b.classList.toggle('active', S.tool === b.dataset.t));
    const core = stageState('core').state, canAll = stageState('detect').state === 'done';
    const imp = S.info && S.info.core_import;   // the core = the user's external mask: SAM 3.1 would overwrite it
    for (const id of ['ppAll']) {
      const b = $(id); if (!b) continue;
      b.disabled = !canAll || !!imp || document.body.classList.contains('job-busy');
      b.classList.toggle('md-next', canAll && !imp && core !== 'done' && !frameNext && !b.disabled);
      b.textContent = '▶▶ Przelicz nieaktualne';
      if (imp) b.title = 'Rdzeń = wczytana maska zewnętrzna – SAM 3.1 by ją nadpisał. „↩ Wróć do SAM 3.1” poniżej, potem przelicz.';
    }
    const inv = !!(objByName(S.obj) || {}).core_invert;
    $('ppInvert').checked = inv; $('ppInvert').disabled = document.body.classList.contains('job-busy');
    renderExtMask(imp);
    placeFloating(box, w, ptsPos.get());
  }
  // External mask as the core (user request 2026-11-20, engine/core_import.py): instead of SAM 3.1 the user's own alpha
  // sequence (Nuke roto, another keyer) becomes the stage-1 core + crops + one key per crop segment. The core
  // stabilisation is computed later, on first use (stages 3 / 4 / 5 / 7, the export).
  function renderExtMask(imp) {
    const box = $('ppExt'); if (!box) return;
    const busy = document.body.classList.contains('job-busy') ? 'disabled' : '';
    const st = S.info && (S.info.steps || []).find((x) => x.id === 'sam3');
    const file = imp ? String(imp.pattern || imp.path || '').split('/').pop() : '';
    box.innerHTML = (imp ? '<div class="pp-sec-row"><span class="sec-title">Maska zewnętrzna</span></div>' : '') + (imp
      ? `<div class="muted" title="${esc(imp.pattern || imp.path || '')}">Rdzeń z pliku: <b>${esc(file)}</b>` +
        `${imp.offset ? ` · klatki przesunięte o ${imp.offset > 0 ? '+' : ''}${imp.offset}` : ''} · próg ${imp.threshold}` +
        `${st && st.state === 'stale' ? ` · <span class="warn">${esc(st.why || 'nieaktualny')}</span>` : ''}</div>
        <div class="row"><button class="btn btn-ghost btn-sm" data-ext="load" ${busy} title="Wczytaj maskę jeszcze raz (np. poprawioną w Nuke) – zastępuje rdzeń, kadry i klucze">⟳ Wczytaj ponownie</button>` +
        `<button class="btn btn-ghost btn-sm" data-ext="sam" ${busy} title="Usuń wczytany rdzeń z dysku (klucze zostają) – potem „▶▶ Przelicz nieaktualne” liczy SAM 3.1">↩ Wróć do SAM 3.1</button></div>`
      : `<div class="pp-sec-row"><span class="sec-title">Maska zewnętrzna</span><button class="btn btn-ghost btn-sm" data-ext="load" ${busy} title="Własna maska (sekwencja EXR / PNG / TIFF – kanał A albo R) jako rdzeń zamiast SAM 3.1: rdzeń, kadry i klucze z pliku. Stabilizacja rdzenia policzy się później (silniki krawędzi albo eksport).">📂 Wczytaj…</button></div>`);
  }
  function coreImportDialog() {
    if (!S.obj || $('extPath')) return;
    const LS = 'md_core_import_path';
    let last = ''; try { last = localStorage.getItem(LS) || ''; } catch (e) { /* storage blocked */ }
    const imp = S.info && S.info.core_import;
    const nk = (S.keys || []).length;
    const pr = window.UI.form({
      title: `📂 Maska zewnętrzna → rdzeń „${S.obj}”`, ok: 'Wczytaj', okTitle: 'Wczytaj maskę jako rdzeń (Enter)', cancelTitle: 'Zamknij (Esc)',
      focus: 'extPath', select: true, tone: 'warn',
      html: `<label class="md-field">Sekwencja maski <span class="muted">(folder, plik jednej klatki albo wzorzec ####, %04d)</span>
          <span style="display:flex;gap:4px"><input id="extPath" class="form-input" style="flex:1" autocomplete="off" value="${esc((imp && imp.path) || last)}" title="Folder z sekwencją albo dowolna klatka sekwencji (EXR / PNG / TIFF)">
          <button type="button" class="btn btn-ghost btn-sm" id="extPickFile" title="Wskaż dowolną klatkę sekwencji maski – sekwencja wykryje się sama">📂</button></span></label>
        <label class="md-field">Próg rdzenia <span class="muted">(alfa powyżej = rdzeń; miękka alfa zostaje jako start pasa)</span>
          <input id="extThr" class="form-input" type="number" min="0.01" max="0.99" step="0.05" value="${imp ? imp.threshold : 0.5}" title="Próg binarnego rdzenia 0,01–0,99"></label>
        <div class="muted md-modal-tip">Kanał: A (gdy niestały), inaczej R. Inna rozdzielczość o tych samych proporcjach jest skalowana do plate'u. Numery klatek: jak w ujęciu albo sekwencja tej samej długości od innego numeru (przesunięta).</div>
        <div class="muted md-modal-tip">⚠ Zastępuje rdzeń, kadry${nk ? ` i klucze tego obiektu (${nk} – klucze cofa Ctrl+Z)` : ''}; nowe klucze = maska na początku każdego odcinka kadru. Stabilizacja rdzenia nie liczy się teraz – policzą ją silniki krawędzi albo eksport (raz, potem z pamięci).</div>`,
      check: () => {
        if (!$('extPath').value.trim()) return null;
        const t = +$('extThr').value;
        return !(t >= 0.01 && t <= 0.99) ? 'Próg: 0,01–0,99' : '';
      },
      submit: () => ({ path: $('extPath').value.trim(), threshold: +$('extThr').value }),
    });
    // one picker for sequences (user 2026-12-08): click any frame of the sequence – the server finds the rest
    const pick = async () => {   // the form is in the DOM synchronously
      const r = await api('POST', '/api/dialog/pick_file', { title: 'Wskaż klatkę sekwencji maski' });
      const v = r.path;
      if (v && $('extPath')) { $('extPath').value = v; $('extPath').dispatchEvent(new Event('input', { bubbles: true })); }
    };
    if ($('extPickFile')) $('extPickFile').addEventListener('click', () => pick());
    pr.then((req) => {
      if (!req) return;
      try { localStorage.setItem(LS, req.path); } catch (e) { /* storage blocked */ }
      return run('ppAll', async () => {
        status(`Wczytuję maskę zewnętrzną do „${S.obj}”…`);
        const d = await api('POST', `/api/object/${S.obj}/core_import`, req);
        clearOverlays(); await loadCrops(); await loadKeys(); await loadStages(); restoreUserView();
        const emp = (d.empty || []).map(([x, y]) => (x === y ? `F${x}` : `F${x}–${y}`)).join(', ');
        status(`Rdzeń z maski zewnętrznej: F${d.frames[0]}–${d.frames[1]} (${d.visible} kl.), odcinków kadru ${d.segments}, kluczy ${d.keys.length}` +
          (d.offset ? `, klatki przesunięte o ${d.offset}` : '') + (emp ? `\nPusta maska w: ${emp}` : '') +
          '\nStabilizacja rdzenia policzy się w silnikach krawędzi albo w eksporcie.', emp ? 'warn' : 'ok');
        toast(`Maska zewnętrzna wczytana jako rdzeń (${d.visible} kl.)`, 4000);
      });
    });
  }
  async function coreImportRemove() {
    if (!S.obj) return;
    const ok = await window.UI.confirmDelete({ title: `↩ Wrócić do SAM 3.1 w „${S.obj}”?`, ok: 'Usuń wczytany rdzeń na stałe',
      what: 'Wczytany rdzeń (maska zewnętrzna) zostanie usunięty z dysku. Klucze zostają – „▶▶ Przelicz nieaktualne” policzy z nich rdzeń SAM 3.1. Plik maski na dysku nie jest ruszany.',
      submit: async () => api('DELETE', `/api/object/${S.obj}/core_import`) });
    if (!ok) return;
    clearOverlays(); await loadStages();
    toast(`Wczytany rdzeń usunięty (zwolniono ${window.UI.bytes(ok.freed_bytes)}) – „▶▶ Przelicz nieaktualne” = SAM 3.1`, 6000);
  }
  async function flushPoints(f) {
    if (!S.obj || S.pointsBusy[f]) return;
    if (!S.pointsDirty[f]) return;
    S.pointsDirty[f] = false; S.pointsBusy[f] = true; updatePointsBox();
    const ps = plateSize();
    const inside = (p) => !ps || (p[0] >= 0 && p[1] >= 0 && p[0] < ps[0] && p[1] < ps[1]);
    if (!(S.points[f] || []).every(inside)) {   // Z11: e.g. an old key with a point outside the plate – the server refuses it
      S.points[f] = (S.points[f] || []).filter(inside); toast('Punkt poza kadrem – pominięty');
    }
    const pts = S.points[f] || []; const obj = S.obj; const busyMap = S.pointsBusy;
    try {
      const d = await api('POST', `/api/object/${obj}/points/${f}`, {
        positive: pts.filter((p) => p[2] > 0).map((p) => [p[0], p[1]]), negative: pts.filter((p) => p[2] < 0).map((p) => [p[0], p[1]]),
        prompt: promptField() });   // the field as it is now (also saved as the object's prompt by the server)
      if (S.obj !== obj) return;   // another object picked meanwhile: its points are not these
      // the full-resolution tiles of the key too: zoomed in, the previous attempt's mask stayed on screen (user 2026-12-23)
      invalidateFrame(f);
      if (d.empty) {   // keep the points on screen so the user can add a better one; the key (if any) is gone
        status(d.detail, 'warn');
        const keep = S.points[f];
        await loadKeys(); S.points[f] = keep; renderKeysLane();
      } else {
        if (d.deleted) status(`Klucz F${f} usunięty (brak punktów). Ctrl+Z cofa.`);
        else if (d.kept) status(d.detail || `Klatka ${f}: zachowany klucz ${d.kept}`, 'warn');
        else if (d.replayed != null) status(`${d.detail} (SAM 3.1 ${d.seconds}s). Ctrl+Z cofa.`, d.skipped ? 'warn' : 'ok');
        else status(`Klucz F${f} zapisany (SAM 3.1 ${d.seconds}s) – ` + (d.mode === 'prompt+points'
          ? `prompt „${d.prompt}” + punkty: dodane ${d.plus_px} px, odjęte ${d.minus_px} px.`
          : d.mode === 'prompt' ? `z samego promptu „${d.prompt}” (bez punktów).` : 'z samych punktów (bez promptu).') + ' Zmiana punktów / promptu + „▶ Przelicz klatkę” = nowy klucz.', 'ok');
        if ((d.missed || []).length) status(`Klucz F${f} zapisany, ale ${d.missed.length} punkt(y) + SAM 3.1 nie objął – postaw punkt bliżej / wyraźniej na obiekcie albo użyj ⊕ / pędzla`, 'warn');
        await loadKeys();
      }
      await loadStages();
      delete S.pointsFailed[f];
    } catch (e) {
      // NOT saved: keep the frame pending (orange points + lane mark), retry after the running job / before computing
      if (S.obj !== obj) { (S.ptsStash[obj] = S.ptsStash[obj] || {})[f] = pts; toast(`Punkty F${f} NIE zapisane jako klucz: ${e.message}`, 7000); return; }
      if (!S.pointsDirty[f]) S.points[f] = pts;
      S.pointsDirty[f] = true; S.pointsFailed[f] = e.message;
      const busy = e.status === 409;
      const msg = busy ? `Punkty F${f} NIE są jeszcze kluczem – ${e.message}. Po zakończeniu liczenia kliknij „▶ Przelicz klatkę” (albo policzą się same przed liczeniem obiektu).`
                       : `Punkty F${f} NIE zapisane jako klucz: ${e.message}`;
      status(msg, 'err'); toast(msg, 7000);
    } finally {
      busyMap[f] = false; updatePointsBox(); V().render(); renderKeysLane();   // points added meanwhile wait for „Przelicz”
    }
  }
  // frames whose points are not (yet) a key on the server
  const pendingPointFrames = () => Object.keys(S.pointsDirty).filter((f) => S.pointsDirty[f] || S.pointsBusy[f]).map(Number).sort((a, b) => a - b);
  async function flushPendingPoints() {
    clearTimeout(S.ptsTimer);
    for (const f of pendingPointFrames()) {
      if (S.pointsBusy[f]) { for (let i = 0; i < 120 && S.pointsBusy[f]; i++) await new Promise((z) => setTimeout(z, 250)); continue; }
      delete S.pointsFailed[f];
      await flushPoints(f);
    }
  }
  // before any computation of the object: every point must already be a key (else the run ignores it)
  async function ensurePointsSaved() {
    if (S.brushPending != null) await saveBrushKey(S.brushPending);
    if (window.MD_ZONES && window.MD_ZONES.ready) await window.MD_ZONES.flush();
    if (window.MD_BRUSH && window.MD_BRUSH.ready) await window.MD_BRUSH.flush();
    await flushPendingPoints();
    const left = pendingPointFrames();
    if (left.length) throw new Error(`punkty w klatkach ${left.join(', ')} nie są zapisane jako klucze – nic nie liczę (${S.pointsFailed[left[0]] || 'zapis trwa'})`);
  }
  function canvasToPlate(e) {
    const v = V(); const r = v.canvas.getBoundingClientRect(); const img = v.getCurrentImage(); const ps = plateSize();
    if (!img || !ps) { toast('Klatka jeszcze się ładuje – kliknij ponownie'); return null; }
    const x = (e.clientX - r.left - v.panX) / v.zoom, y = (e.clientY - r.top - v.panY) / v.zoom;
    return [x * ps[0] / img.width, y * ps[1] / img.height];
  }
  function clampPlate(p) {   // brush / polygon points stay inside the plate (Z11)
    const ps = plateSize(); if (!p || !ps) return p;
    return [Math.min(Math.max(p[0], 0), ps[0] - 1), Math.min(Math.max(p[1], 0), ps[1] - 1)];
  }
  function hitPoint(e) {
    const v = V(); const img = v.getCurrentImage(); const ps = plateSize(); if (!img || !ps) return -1;
    const r = v.canvas.getBoundingClientRect(); const k = img.width / ps[0];
    const pts = S.points[kp(v.currentFrame)] || [];
    for (let i = pts.length - 1; i >= 0; i--) {
      const sx = v.panX + pts[i][0] * k * v.zoom + r.left, sy = v.panY + pts[i][1] * k * v.zoom + r.top;
      if (Math.hypot(sx - e.clientX, sy - e.clientY) <= 9) return i;
    }
    return -1;
  }

  // ------------------------------------------------------------------------------------------------ draw tools (left bar)
  const CLICK_TOOLS = { pt_add: ST.SAM3, pt_remove: ST.SAM3, corr_add: ST.SAM3, corr_remove: ST.SAM3 };   // tool -> stage
  const clickTool = () => CLICK_TOOLS[S.tool] === S.stage;
  // THE canvas cursor of the cut-out tools (user report 2026-12-05: a brush still showed the hand). The hand (CSS `grab`
  // of #mainCanvas) only when no tool is on; brushes (circle drawn around it), click tools and band-point tools = a
  // crosshair; a hovered SAM 3.1 candidate = pointer. Every module that changes a tool or hover calls applyCursor.
  const BRUSH_TOOLS = ['brush_add', 'brush_remove', 'brush_erase'];
  function toolCursor() {
    const bp = window.MD_BANDPTS;
    if (bp && bp.toolOn && bp.toolOn()) return 'crosshair';   // band points (stages 3 / 4 / 7, zone, Cleanup C1 / 3D)
    if (!S.obj || S.auxMode) return '';
    if (S.cands && S.stage === ST.SAM3 && S.cands.hover != null) return 'pointer';
    if (clickTool()) return 'crosshair';
    if (drawStage() && BRUSH_TOOLS.includes(S.tool)) return 'crosshair';
    if (ROTO_TOOLS.includes(S.tool)) return S.tool === 'rt_edit' ? 'default' : 'crosshair';
    // a band tool picked where it has nothing to act on (ViTMatte without a whole-outline zone): say so, no hand
    if (String(S.tool || '').startsWith('band_')) return bp && bp.toolOn ? 'not-allowed' : 'crosshair';
    return '';
  }
  function applyCursor() { const cv = V() && V().canvas; if (cv) cv.style.cursor = toolCursor(); }
  // ---- Z23: brush size (log slider 1–200 px of the plate, per stage in localStorage), pen pressure
  const R_MIN = 1, R_MAX = 200;
  const radiusKey = () => `md_brush_r_${STAGES[S.stage].id}`;
  function sliderToR(v) { return Math.max(R_MIN, Math.min(R_MAX, Math.round(Math.exp(Math.log(R_MIN) + (Math.log(R_MAX) - Math.log(R_MIN)) * v / 1000)))); }
  function rToSlider(r) { return Math.round(1000 * (Math.log(Math.max(R_MIN, r)) - Math.log(R_MIN)) / (Math.log(R_MAX) - Math.log(R_MIN))); }
  function setRadius(r, from) {
    S.radius = Math.max(R_MIN, Math.min(R_MAX, Math.round(r || 1)));
    try { localStorage.setItem(radiusKey(), String(S.radius)); } catch (e) { /* storage blocked */ }
    const bs = $('brushSize'), bn = $('brushSizeN');
    if (bs && from !== 'slider') bs.value = rToSlider(S.radius);
    if (bn && from !== 'field') bn.value = S.radius;
    V() && V().render();
  }
  function loadStageRadius() {
    try { const v = +localStorage.getItem(radiusKey()); if (v >= R_MIN && v <= R_MAX) S.radius = v; } catch (e) { /* storage blocked */ }
  }
  function penRadius(e) {   // light touch -> min 15 % of the size, gamma 1.0 by default
    const pr = e.pressure > 0 ? e.pressure : 0.5;
    return Math.max(0.15, Math.pow(pr, S.penGamma || 1.0)) * S.radius;
  }
  function drawVarStroke(ctx, pts, k, rDefault, outline = false) {   // same geometry as engine/keys.py:draw_variable_stroke; outline = stroke the reach instead of filling it
    const P = pts.map((q) => [q[0] * k, q[1] * k, (q.length >= 3 ? q[2] : rDefault) * k]);
    ctx.beginPath();
    for (const [x, y, r] of P) { ctx.moveTo(x + r, y); ctx.arc(x, y, r, 0, 2 * Math.PI); }
    for (let i = 0; i + 1 < P.length; i++) {
      const [x0, y0, r0] = P[i], [x1, y1, r1] = P[i + 1];
      const dx = x1 - x0, dy = y1 - y0, d = Math.hypot(dx, dy);
      if (d <= Math.abs(r1 - r0) + 1e-6) continue;
      const ux = dx / d, uy = dy / d, nx = -uy, ny = ux, sa = (r0 - r1) / d, ca = Math.sqrt(Math.max(0, 1 - sa * sa));
      const v = [1, -1].map((g) => [g * nx * ca + ux * sa, g * ny * ca + uy * sa]);
      ctx.moveTo(x0 + r0 * v[0][0], y0 + r0 * v[0][1]); ctx.lineTo(x1 + r1 * v[0][0], y1 + r1 * v[0][1]);
      ctx.lineTo(x1 + r1 * v[1][0], y1 + r1 * v[1][1]); ctx.lineTo(x0 + r0 * v[1][0], y0 + r0 * v[1][1]); ctx.closePath();
    }
    if (outline) ctx.stroke(); else ctx.fill('nonzero');
  }
  function setTool(t) {
    if (S.stage === ST.ROTO) { pickRotoTool(S.tool === t ? 'none' : t); return; }
    S.tool = S.tool === t ? 'none' : t;
    updateDrawTools();
  }
  // stage Roto (user decision 2026-12-28): the hand only moves the view, the curves have tools of their own; the arrow is on
  // when the stage opens, S.rotoTool = what the user picked in it
  const ROTO_TOOLS = ['rt_edit', 'rt_tangent', 'rt_add', 'rt_remove'];
  function pickRotoTool(t) { S.rotoTool = t; updateDrawTools(); if (V()) V().render(); }
  // one tool at a time (user report 2026-12-05): „Przesuń” (✋) is active only when no drawing / click tool is on
  function syncPanBtn() { const pb = $('toolSelectBtn'); if (pb) pb.classList.toggle('active', !S.tool || S.tool === 'none'); }
  function updateDrawTools() { updateDrawToolsInner(); syncPanBtn(); }
  function updateDrawToolsInner() {
    const box = $('drawTools'); const title = $('drawToolsTitle'); if (!box) return;
    const band = S.obj && !S.auxMode && bandStage();
    const roto = S.stage === ST.ROTO && window.MD_ROTO && window.MD_ROTO.ready && window.MD_ROTO.has();
    const show = S.obj && !S.auxMode && (drawStage() || band || roto);
    box.style.display = show ? '' : 'none'; title.style.display = show ? '' : 'none';
    renderPointsPalette();
    if (!show) { S.tool = 'none'; applyCursor(); return; }   // no tools here: no stale crosshair either
    if (roto) S.tool = S.rotoTool || 'rt_edit';
    applyCursor();
    const tb = (t, icon, label, title) => `<button class="tool-btn ${S.tool === t ? 'active' : ''}" data-t="${t}" title="${title}"><span class="tool-icon">${icon}</span><span class="tool-label">${label}</span></button>`;
    const wireTools = () => box.querySelectorAll('.tool-btn').forEach((b) => b.addEventListener('click', () => {
      if (b.dataset.t === 'clear') {
        const f = V().currentFrame;
        // Final Touch: the strokes are saved at once – „Wyczyść” removes this frame's corrections (user decision 2026-10-22)
        if (S.stage === ST.FINAL_TOUCH && window.MD_FT && window.MD_FT.ready) { run('btnDelKey', () => window.MD_FT.deleteKeysAt(f)); return; }
        if (S.stage === ST.BRUSH && window.MD_BRUSH && window.MD_BRUSH.ready) { run('btnDelKey', () => window.MD_BRUSH.deleteKeysAt(f)); return; }
        if (S.stage === ST.SAM3) { run('btnDelKey', () => stripBrush(f)); return; }
        S.strokes[f] = []; S.polys[f] = []; S.poly = null; V().render(); return;
      }
      setTool(b.dataset.t);
    }));
    if (roto) {
      const all = window.MD_ROTO.all;
      title.textContent = 'Krzywe';
      box.innerHTML = tb('rt_edit', '↖', 'Punkty S', 'Strzałka [S]: przesuwa punkty i styczne wybranego kształtu. Ramka po pustym miejscu = kilka punktów, Shift + klik = dołóż punkt, Shift + przeciągnięcie = sąsiednie idą za nim, ramka wokół zaznaczonych punktów = obrót i skala, Ctrl+A = wszystkie punkty, Ctrl + przeciągnięcie = cały kształt, Alt + styczna = załamanie. Klik na linię innego kształtu wybiera go')
        + tb('rt_tangent', '⌒', 'Styczne T', 'Styczne [T]: przeciągnij z punktu = dwie równe styczne (łuk). Klik na punkt = ostry narożnik bez stycznych; dwa takie obok siebie łączy prosta. Przeciągnij koniec stycznej = zmieniasz tylko ją (załamanie)')
        + tb('rt_add', '⊕', 'Dodaj punkt G', 'Dodaj punkt [G]: klik na linię wybranego kształtu. Punkt powstaje w każdej klatce, kształt się nie zmienia')
        + tb('rt_remove', '⊖', 'Usuń punkt R', 'Usuń punkt [R]: klik na punkt wybranego kształtu. Znika w każdej klatce, razem ze swoimi poprawkami. Ctrl+Z cofa')
        + `<button class="tool-btn rt-allframes ${all ? 'active' : ''}" id="rtAllFrames" title="${all ? 'Wiele klatek naraz: WŁĄCZONE [F]. Ruch punktu lub stycznej zmienia ten sam punkt w całym zakresie z palety, bez klucza. Kliknij, żeby wrócić do kluczy' : 'Wiele klatek naraz [F]: ruch punktu lub stycznej zmienia ten sam punkt w całym ujęciu albo w wybranym zakresie klatek, bez klucza. Teraz wyłączone: zmiana to klucz bieżącej klatki'}"><span class="tool-icon">⧉</span><span class="tool-label">Wiele klatek F</span></button>`;
      box.querySelectorAll('[data-t]').forEach((b) => b.addEventListener('click', () => pickRotoTool(b.dataset.t)));
      $('rtAllFrames').addEventListener('click', () => window.MD_ROTO.toggleAll());
      return;
    }
    if (band) {   // band control points of the whole-outline zone (static/zones.js); the palette removes a whole key frame
      title.textContent = 'Punkty pasa';
      if (!['band_add', 'band_remove'].includes(S.tool)) S.tool = 'none';
      box.innerHTML = tb('band_add', '⊕', 'Dodaj punkt G', 'Dodaj punkt pasa [G]: klik przy obrysie = nowy punkt (klucz tej klatki); wąsy: żółty = pas na zewnątrz, niebieski = do środka; przeciągnij koniec wąsa = grubość, punkt = położenie; 0 / 0 = przerwa. Esc = koniec')
        + tb('band_remove', '⊖', 'Usuń punkt R', 'Usuń punkt pasa [R]: klik na punkt = usuń go (wszystkie jego klucze; Ctrl+Z cofa). Klucze jednej klatki: „Usuń wszystkie punkty (ta klatka)” na palecie albo 🔑✕. Esc = koniec');
      wireTools();
      bandMod().onTool();
      return;
    }
    let tools;
    if (S.stage === ST.SAM3) {   // Punkt + / − are on the floating palette (user request 2026-10-15); here: corrections of a SAM3 key
      title.textContent = 'Korekta klucza SAM 3.1';
      tools = tb('corr_add', '⊕', 'Korekta + K', 'Korekta + [K]: klik w dziurę / pominięty fragment = SAM 3.1 dodaje tylko ten fragment (reszta maski bez zmian; PPM = odwrotnie). Zapis jako klucz SAM 3.1 tej klatki. Przeciąganie = przesuwanie obrazu') +
        tb('corr_remove', '⊖', 'Korekta − L', 'Korekta − [L]: klik na wyciek = SAM 3.1 usuwa tylko ten fragment (reszta maski bez zmian; PPM = odwrotnie). Zapis jako klucz SAM 3.1 tej klatki') +
        tb('brush_add', '🖌+', 'Klucz +', 'Pędzel klucza SAM 3.1 (dodaj): domalowana maska tej klatki staje się kluczem SAM 3.1 – potem „▶▶ Przelicz nieaktualne”. Poprawka bez SAM 3.1 (CoTracker3) = zakładka „Poprawki rdzenia”') +
        tb('brush_remove', '🖌−', 'Klucz −', 'Pędzel klucza SAM 3.1 (usuń): wymazana maska tej klatki staje się kluczem SAM 3.1');   // polygon removed from stage 1 (user request 2026-12-05: worked badly)
    } else if (S.stage === ST.BRUSH) {
      title.textContent = 'Pędzel poprawek (CoTracker3)';
      tools = tb('brush_add', '🖌+', 'Dodaj G', 'Dodaj do maski [G]: domaluj brakujący fragment obiektu (tylko piksele połączone z maską). Kreska = klucz poprawki tej klatki, CoTracker3 przenosi ją na inne klatki') +
        tb('brush_remove', '🖌−', 'Usuń R', 'Usuń z maski [R]: zamaluj wyciek na tło / fragment, który nie należy do obiektu. Kreska = klucz poprawki tej klatki') +
        tb('brush_erase', '🧽', 'Gumka E', 'Gumka [E]: wymazuje pędzel Dodaj / Usuń w tym miejscu tej klatki (maska wraca do SAM 3.1)');
    } else if (S.stage === ST.FINAL_TOUCH) {
      title.textContent = 'Pędzel korekt (Final Touch)';
      tools = tb('brush_add', '🖌+', 'Dodaj G', 'Dodaj [G]: maluje biel – alfa tej klatki → 1 (miękko wg twardości z panelu). Tylko ta klatka, bez śledzenia') +
        tb('brush_remove', '🖌−', 'Usuń R', 'Usuń [R]: maluje czerń – alfa tej klatki → 0') +
        tb('brush_erase', '🧽', 'Gumka E', 'Gumka [E]: wymazuje kreski Dodaj i Usuń w tym miejscu tej klatki – alfa wraca do bazy');
    } else {
      title.textContent = S.stage === ST.VITMATTE ? 'Obszar strefy ViTMatte' : 'Rysowanie (strefy progowe, lupa)';
      tools = `
      <button class="tool-btn ${S.tool === 'brush_add' ? 'active' : ''}" data-t="brush_add" title="Pędzel dodaj [G]; rozmiar [ ]"><span class="tool-icon">🖌+</span><span class="tool-label">Dodaj G</span></button>
      <button class="tool-btn ${S.tool === 'brush_remove' ? 'active' : ''}" data-t="brush_remove" title="Pędzel usuń [R]"><span class="tool-icon">🖌−</span><span class="tool-label">Usuń R</span></button>`;   // polygon tool removed everywhere (user request 2026-12-05)
    }
    // „🧹 Wyczyść pędzel” right under the brushes (user request 2026-12-06): this frame's hand-drawn strokes go – in SAM 3.1
    // the key's brush strokes (the SAM 3.1 selection of a key frame stays), in the other stages the frame's brush corrections
    const clearTip = {
      [ST.SAM3]: 'Wyczyść pędzel: usuwa ręczne kreski pędzla z tej klatki – także z jej klucza. Zostaje zaznaczenie SAM 3.1 (punkty, korekty ⊕ / ⊖); klucz zrobiony samym pędzlem znika. Ctrl+Z cofa',
      [ST.BRUSH]: 'Wyczyść pędzel: usuwa poprawki pędzla (Dodaj / Usuń / Gumka) z tej klatki – jej klucz poprawki znika, maska wraca do SAM 3.1. Ctrl+Z cofa',
      [ST.FINAL_TOUCH]: 'Wyczyść pędzel: usuwa wszystkie korekty pędzla tej klatki (klucz Final Touch) [Delete] – alfa wraca do bazy. Ctrl+Z cofa',
    }[S.stage] || 'Wyczyść pędzel: usuwa kreski tej klatki';
    box.innerHTML = tools + `
      <button class="tool-btn tool-clear" data-t="clear" title="${clearTip}"><span class="tool-icon">🧹</span><span class="tool-label">Wyczyść pędzel</span></button>
      <div class="tool-radius" title="Rozmiar pędzla (px plate'u): suwak, pole, [ ] albo Shift + przeciągnij w lewo / prawo na obrazie">
        <input type="range" id="brushSize" min="0" max="1000" value="${rToSlider(S.radius)}" style="width:100%">
        <input type="number" id="brushSizeN" min="1" max="200" value="${S.radius}" class="form-input" style="width:58px"> px</div>
      ${S.penSeen ? `<label class="chk" title="Piórko tabletu: siła nacisku zmienia grubość kreski (mysz – stały rozmiar)"><input type="checkbox" id="penPressure" ${S.penPressure ? 'checked' : ''}> Nacisk piórka</label>`
        : `<div class="pen-state muted" title="Przeglądarka nie dostała jeszcze zdarzenia piórka (pointerType = pen) – tylko mysz. Wacom: Wacom Tablet Properties → Pióro → Mapowanie → zaznacz „Użyj Windows Ink” (Use Windows Ink), potem odśwież stronę. Bez tego sterownik udaje mysz i nacisk nie dociera do przeglądarki.">✎ piórko: nie wykryto${S.penAsMouse ? ' (tablet jako mysz – włącz Windows Ink)' : ''}</div>`}`;
    wireTools();
    const bs = $('brushSize'), bn = $('brushSizeN'), pp = $('penPressure');
    if (bs) bs.addEventListener('input', () => setRadius(sliderToR(+bs.value), 'slider'));
    if (bn) bn.addEventListener('change', () => setRadius(+bn.value, 'field'));
    if (pp) pp.addEventListener('change', () => { S.penPressure = pp.checked; });
    if (window.MD_BRUSH && window.MD_BRUSH.ready) window.MD_BRUSH.onStage();   // stage-2 panel mirrors the active tool
    if (window.MD_FT && window.MD_FT.ready) window.MD_FT.onStage();
  }

  // ------------------------------------------------------------------------------------------------ panes
  const nextBtn = (n) => `<button class="btn btn-primary next-btn" id="st${n}Next" disabled>Dalej →</button>`;
  // what the stage does / what it is best for – at the top of every stage pane (user request 2026-10-15)
  // UI v4 (user decision 2026-12-04): the „Co robi / Najlepsze do” description of a stage is behind (i) next to its title
  // (UI.infoText registered once per stage from STAGES[].desc, text unchanged)
  const stageInfoKey = (key) => `md-stage-${STAGES[ST[key]].id}`;
  STAGES.forEach((st) => { if (st.desc) window.UI.infoText(`md-stage-${st.id}`, { title: st.label, html: st.desc }); });
  // (i) with its text registered on the spot – a long tooltip of the right panel / a palette (UI v4: > ~200 characters)
  const tipBtn = (key, title, html) => { window.UI.infoText(key, { title, html }); return window.UI.infoBtn(key, title); };
  const paneTitle = (key, sub) => `<div class="pane-title">${esc(STAGES[ST[key]].label)}${sub ? ` <span class="muted">(${sub})</span>` : ''}${window.UI.infoBtn(stageInfoKey(key), 'Co robi / najlepsze do')}</div>`;
  // ONE band palette (static/bandpoints.js slider, user decision 2026-10-24): the four band sliders of stages 3 / 4 / 7
  // share label, range and wording; a stage passes its element ids (kept: the wiring and the tests know them) and its model
  const bandRow = (kind, model, rangeId, numId, cls = '') => {
    const sl = window.MD_BANDPTS.slider(kind, model);
    // the inset row: off with „cały rdzeń”; the outer band / outer feather rows: the feather hidden there while the band is 0
    const c2 = [cls, { in: 'band-in-row', out: 'band-out-row', outFeather: 'band-outf-row' }[kind] || '',
      kind === 'feather' || kind === 'outFeather' ? 'band-feather-row' : ''].filter(Boolean).join(' ');
    return `<label class="edge-px${c2 ? ' ' + c2 : ''}" title="${sl.title}">${esc(sl.label)} <input id="${rangeId}" ${sl.range}><input id="${numId}" ${sl.num}> px</label>`;
  };
  // edge settings shared by stage MatAnyone and Eksperymenty: a floating palette over the view, left, like „Punkty SAM3”
  // (user request 2026-10-15), with a preview of the band before computing (GET edge_preview) that can be switched off
  function edgeSettingsHtml() {
    return `<div class="pts-palette edge-palette" id="edgePalette" style="display:none">
      <div class="pp-head" title="Przeciągnij, żeby przesunąć paletę (dwuklik = z powrotem w rogu)"><span class="ol-grip">⠿</span> Krawędź (MatAnyone2)</div>
      <div class="pp-chk"><label class="chk" title="Podgląd przed liczeniem: przerywane linie = krawędzie pasa, w którym MatAnyone2 decyduje o alfie (ten sam pas co w VideoMaMa / ViTMatte / LTX-2.5: suwaki + punkty pasa), cienkie przerywane = koniec wtopień; w środku zostaje rdzeń + poprawki. Wyłącz, gdy oglądasz policzony wynik"><input type="checkbox" id="ePv" title="Podgląd pasa krawędzi na obrazie (wł. / wył.)"> 👁 podgląd pasa</label>
        <label class="chk" hidden title="Zielona alfa etapu na obrazie (widok Plate): podgląd klatek etapu na jego klatkach, inaczej wynik etapu (albo wersja z porównania). Wyłącz, żeby widzieć same linie pasa i plate. W widokach Alpha / Comp zawsze widać samą maskę – bez zielonego nalotu."><input type="checkbox" id="ePvAlpha" title="Zielona alfa etapu na obrazie (wł. / wył.)"> 👁 alfa</label>${UI.infoBtn('md-band-ep', 'Pas – co widać na podglądzie')}</div>
      <div class="band-seed" id="epBandSeed"></div>
      <div class="muted pp-hint" id="ePvInfo" hidden></div>
      <div class="pp-sec edge-settings" id="edgeSettings">
      <div class="zp-sub band-exp-h" title="Pas krawędzi tego etapu: suwaki i punkty pasa">Pas ${UI.exportBtn({ bandexp: "1" }, "Pas tego etapu (krawędzie pasa + końce wtopień, wszystkie klatki obszaru roboczego) jako Roto w Nuke'u (schowek / plik .nk) albo maski w After Effects (skrypt .jsx)")}</div>
      ${bandRow('out', 'MatAnyone2', 'o4Out', 'o4OutV')}
      ${bandRow('in', 'MatAnyone2', 'o4In', 'o4InV')}
      ${bandRow('feather', 'MatAnyone2', 'o4Feather', 'o4FeatherV')}
      ${bandRow('outFeather', 'MatAnyone2', 'o4OutFeather', 'o4OutFeatherV')}
      </div>
      <details class="zp-adv md-adv" id="epAdv"><summary title="Ustawienia dla zaawansowanych: wspólny / własny pas, punkty pasa, ustawienia modelu. Działają też zwinięte – zwinięcie tylko je chowa">Zaawansowane</summary>
      <div class="pp-sec vm-band-pts"><div class="band-mode" id="epBandMode"></div><span class="muted pp-hint" id="epBandInfo"></span>
        <button type="button" class="btn btn-ghost btn-xs" id="epBandClear" title="Usuń wszystkie punkty bieżącej klatki kluczowej pasa (= usuń klatkę kluczową)">🗑 Usuń wszystkie punkty (ta klatka)</button>
        <label title="Punkty pasa z innego silnika (np. strefy „cały obrys” ViTMatte) zastępują punkty tego pasa – szerokości takie, jak tam widać">Kopiuj punkty pasa z <select id="epBandSrc" class="form-input" title="Skąd skopiować punkty pasa"></select></label>
        <button type="button" class="btn btn-secondary btn-xs" id="epBandCopy" title="Skopiuj punkty pasa (z kluczami) z wybranego miejsca">⇩ Kopiuj</button></div>
      <div class="row">
        <label title="Migotanie vs duchy przy ruchu">Wygładzanie<select id="o4Smooth" class="form-input"><option value="weak">słabe</option><option value="normal">normalne</option><option value="strong">mocne</option></select></label>
        <label title="Lupa na cienkich częściach (czułki, rogi, druty)">Lupa<select id="o4Lupa" class="form-input"><option value="auto">auto</option><option value="off">wył.</option><option value="box" disabled>ramka (zapisana wcześniej)</option></select></label>
      </div>
      <label id="o4MaScaleL" title="Rozdzielczość, w której liczy MatAnyone2">Skala MatAnyone2<select id="o4MaScale" class="form-input"><option value="auto">auto</option><option value="1.0">1.0</option><option value="0.75">0.75</option><option value="0.5">0.5</option><option value="0.35">0.35</option><option value="0.25">0.25</option></select><span class="muted pp-hint" id="o4MaScaleHint" style="display:block;font-size:10px">auto = skala, w której pełny przebieg mieści się w karcie, + próba 9 klatek</span></label>
      </details>
      <div class="pp-btns md-run-pair"><button type="button" class="btn btn-secondary btn-sm" id="epStagePv" title="Policz MatAnyone2 tylko na kilku klatkach wokół bieżącej (±4 kl.) – szybkie sprawdzenie ustawień przed długim liczeniem całości. To NIE jest wynik etapu: nic się nie zapisuje jako wersja i nic się nie odblokowuje. Modele czasowe dostają mniej kontekstu niż w pełnym przebiegu – krawędź może się trochę różnić">👁 Podgląd klatek</button><button type="button" class="btn btn-secondary btn-sm" id="epCompute" title="Policz z tymi ustawieniami (${STN(ST.MATANYONE)}: „▶ Przelicz MatAnyone2”${expOn() ? `, ${STN(ST.EXPERIMENTS)}: „✔ Przelicz finalnie”` : ''})">▶ Przelicz</button></div>
    </div>`;
  }
  // UI (user request 2026-12-06): the band description of the edge palettes behind (i), the band mode / points / model
  // settings under a collapsed „Zaawansowane” (open state per palette in this browser)
  for (const [key, id] of [['md-band-ep', 'ePvInfo'], ['md-band-vm', 'vmPvInfo'], ['md-band-lx', 'lxPvInfo']]) {
    window.UI.infoText(key, { title: 'Pas – co widać na podglądzie', html: () => ($(id) && $(id).innerHTML) || 'Pas pojawi się po wybraniu klatki z rdzeniem.' });
  }
  function wireAdv(root) {
    (root || document).querySelectorAll('details.md-adv').forEach((d) => {
      if (d.dataset.wired) return;
      d.dataset.wired = '1';
      try { d.open = localStorage.getItem(`md_adv_${d.id}`) === '1'; } catch (e) { /* storage blocked */ }
      d.addEventListener('toggle', () => { try { localStorage.setItem(`md_adv_${d.id}`, d.open ? '1' : '0'); } catch (e) { /* storage blocked */ } });
    });
  }
  const epPos = {
    get: () => { try { return JSON.parse(localStorage.getItem('md_edge_palette') || 'null'); } catch (e) { return null; } },
    set: (p) => { try { if (p) localStorage.setItem('md_edge_palette', JSON.stringify(p)); else localStorage.removeItem('md_edge_palette'); } catch (e) { /* storage blocked */ } },
  };
  const edgeStage = () => S.stage === ST.MATANYONE;   // stage 5 has its own palette „Eksperymenty” (2026-10-16)
  const edgePvGet = (k, d) => { try { const v = localStorage.getItem(`md_edge_${k}`); return v == null ? d : v === '1'; } catch (e) { return d; } };
  const edgePvSet = (k, on) => { try { localStorage.setItem(`md_edge_${k}`, on ? '1' : '0'); } catch (e) { /* storage blocked */ } };
  // ---- „👁 alfa” of stages 3 / 4 / 5 / 7 = one switch with one meaning (user request 2026-10-26, as „👁 alfa strefy” of
  // stage 5): in the Plate view the stage's current alpha in green – the frame preview of the stage on its frames, the
  // live result with the palette's sliders (4 / 7), else the stage result (or the version picked for comparison);
  // off = only the band lines and the tools. Alpha / Comp show the matte itself, never a tint over it (matteFor)
  function stageAlphaOn(st) {
    if (st) return false;   // UI v5 (2026-12-05): the stage alpha is the Edge layer (header slider), no green tint here
    if (st === 'matanyone') return edgePvGet('alpha', true);
    if (st === 'videomama') return vmmPvGet('alpha', true);
    if (st === 'ltx') return ltxPvGet('alpha', true);
    if (st === 'vitmatte') return !(window.MD_ZONES && window.MD_ZONES.ready && !window.MD_ZONES.alphaPvOn);
    return true;
  }
  const tintView = () => S.view !== 'alpha' && S.view !== 'comp';   // views where a stage alpha is a green tint
  // stages 3 / 4 / 7 in the Plate view, frame without a stage preview / live result: the stage result (or the picked
  // version) in green, as stage 5 does it in static/zones.js (hook stageRunAlpha)
  function drawStageResultTint(ctx, img, f) {
    const st = ({ [ST.MATANYONE]: 'matanyone', [ST.VIDEOMAMA]: 'videomama', [ST.LTX]: 'ltx', [ST.EXPERIMENTS]: 'experiments' })[S.stage];
    if (!st || (st === 'experiments' && !S.viewRun) || !S.obj || S.auxMode || !tintView() || selMaskHidden() || !stageAlphaOn(st)) return '';
    if (!S.viewRun) {
      const pv = spvOf(st);
      if (pv && (pv.frames || []).includes(f) && spvWanted(st)) return '';         // drawStagePreview draws it
      if (st === 'videomama' && S.vmm && S.vmm.run) return '';                      // the live result (drawVmmPreview)
      if (st === 'ltx' && S.ltx && S.ltx.run) return '';                            // the live result (drawLtxPreview)
    }
    const r = S.viewRun || stageAlphaRun(); if (!r) return '';
    const key = `${S.obj}_alpha@${r}_${f}`;
    const al = loadOverlay(key, `/api/object/${S.obj}/frame/${f}?view=alpha&v=${encodeURIComponent(r)}`);
    if (!al || al === 'missing') return '';
    const pa = ctx.globalAlpha; ctx.globalAlpha = 0.6;
    ctx.drawImage(tintCanvas(al, [60, 255, 90], `${S.obj}_srt_${r}_${f}`), 0, 0, img.width, img.height); ctx.globalAlpha = pa;
    return S.viewRun ? '' : `Wynik etapu: ${r} (zielone)`;   // a picked version: the comparison note („Oglądasz A …”) says it
  }
  // preview params: the slider values (also while dragging, before they are saved); debounced so a drag is one request
  // px mode (2026-10-16): once the object has band_out_px / band_in_px or a px slider moved; else its old ×scale / shift
  function edgePvParams() {
    return { px: true, o: Math.max(0, +$('o4OutV').value || 0), i: Math.max(0, +$('o4InV').value || 0) };
  }
  function renderEdgePalette() {
    const box = $('edgePalette'); const w = $('canvasWrapper'); if (!box || !w) return;
    const show = edgeStage() && !!S.obj && !S.auxMode && !!(V() && V().projectLoaded);
    box.style.display = show ? '' : 'none';
    if (!show) return;
    if (S.edgePv == null) S.edgePv = stageState('matanyone').state !== 'done';   // on until a MatAnyone result exists
    $('ePv').checked = !!S.edgePv;
    $('ePvAlpha').checked = edgePvGet('alpha', true);
    const b = $('epCompute');
    const maPrev = S.info && S.info.stage_runs && S.info.stage_runs.matanyone;
    b.textContent = S.stage === ST.MATANYONE ? (maPrev ? '▶ Policz ponownie' : '▶ Przelicz MatAnyone2') : '✔ Przelicz finalnie';
    if (S.stage === ST.MATANYONE && maPrev) b.title = `Policz MatAnyone2 od nowa – nowa wersja zastąpi wersję ${maPrev} (zostaje na liście wersji)`;
    const src = S.stage === ST.MATANYONE ? { disabled: !S.obj || stageState('matanyone').state === 'locked' } : $('st4Final');
    b.disabled = !src || src.disabled || document.body.classList.contains('job-busy');
    if (S.stage === ST.MATANYONE) $('o4MaScaleL').style.display = '';   // stage 3 always runs MatAnyone
    if (!S.edgePv) $('ePvInfo').textContent = 'Podgląd wyłączony – widać policzony wynik';
    placeFloating(box, w, epPos.get());
  }
  // a server band PNG (255 kept / 128 band / 0 outside) as its dashed band edges – one band system (2026-10-22): a band
  // preview is never a fill (the old yellow / blue fill came back in stages 3 / 4 / 7, user report 2026-10-23)
  function bandEdges(ov, key) {
    const ck = `epv_${key}`;
    if (S.compCache[ck]) return S.compCache[ck];
    const c = window.MD_ZONES && window.MD_ZONES.bandPngEdges ? window.MD_ZONES.bandPngEdges(ov) : null;
    if (!c) return null;
    putComp(ck, c);
    return c;
  }
  // ---- stage preview (user request 2026-10-17): stages 3 MatAnyone / 4 VideoMaMa / 5 ViTMatte on a few frames around
  // the current one before the long run (engine/stage_preview.py). Never a stage result: drawn green only on the frames
  // of the window and only in its stage, dimmed when the settings changed, hidden once the stage itself is computed.
  const SPV_LABEL = { matanyone: 'MatAnyone2', videomama: 'VideoMaMa', vitmatte: 'ViTMatte' };
  const spvStage = () => ({ [ST.MATANYONE]: 'matanyone', [ST.VIDEOMAMA]: 'videomama', [ST.VITMATTE]: 'vitmatte' })[S.stage];
  // stage 5 keeps one preview per engine (2026-10-22): S.spv key = "vitmatte@<engine>", the engine picked in the HUD
  const spvKey = (st, eng) => (st === 'vitmatte' ? `vitmatte@${eng || vmEngine()}` : st);
  const spvEngQ = (st, eng) => (st === 'vitmatte' ? `&engine=${eng || vmEngine()}` : '');
  const spvLabel = (st, eng) => (st === 'vitmatte' ? EDGE_ENGINE_LABEL[eng || vmEngine()] : SPV_LABEL[st]);
  const spvOf = (st) => (st && S.spv ? S.spv[spvKey(st)] : null);
  // the preview of a stage shows while the stage has no result to show instead – stage 5: no version of the picked
  // engine – or when it is NEWER than that result (user report 2026-10-25: after a ViTMatte setting + „👁 Podgląd
  // klatek” the alpha kept showing v004, so the change looked like it did nothing)
  const spvWanted = (st) => {
    const sr = (S.info && S.info.stage_runs) || {};
    const done = st === 'vitmatte' ? !!vmRunFor(vmEngine()) : !!(stageState(st) && stageState(st).state === 'done');
    if (!done) return true;
    const run = st === 'vitmatte' ? vmRunFor(vmEngine()) : sr[st];
    const r = run && (S.runs || []).find((x) => x.run === run);
    const pv = spvOf(st);
    return !!(pv && r && r.created_at && pv.created_at && String(pv.created_at) > String(r.created_at));   // ISO seconds
  };
  async function loadStagePreviews() {
    const obj = S.obj; S.spv = {};
    if (!obj) return;
    const slots = ['matanyone', 'videomama', ['vitmatte', 'vitmatte'], ['vitmatte', 'birefnet']];
    for (const s of slots) {
      const st = Array.isArray(s) ? s[0] : s, eng = Array.isArray(s) ? s[1] : null;
      try { const d = await api('GET', `/api/object/${obj}/stage_preview/${st}${eng ? `?engine=${eng}` : ''}`); if (S.obj === obj && d.exists) S.spv[spvKey(st, eng)] = d; } catch (e) { /* none */ }
    }
    if (S.obj === obj) { updateViewTabs(); restoreUserView(); updateRunPairs(); }   // a preview unlocks Alpha / Comp of its stage
    if (S.obj === obj && V()) V().render();
  }
  async function stagePreview(stage, btnId) {
    if (!S.obj) return;
    const f = V().currentFrame;
    await run(btnId, async () => {
      const eng = stage === 'vitmatte' ? edgeEngine() : null;   // the stage engine (the zones' model), not the HUD pick
      status(`Podgląd ${spvLabel(stage, eng)}: liczę kilka klatek wokół F${f}…`);
      const d = await api('POST', `/api/object/${S.obj}/stage_preview/${f}?stage=${stage}`);
      S.spv = { ...(S.spv || {}), [spvKey(stage, d.engine || eng)]: d };
      if (stage === 'vitmatte') S.vmPick = null;   // show what was just computed
      updateRunPairs();   // preview done: the whole run is the next step
      updateViewTabs(); restoreUserView();
      const cmpWasOn = !!(S.viewRun || S.cmpDiff);
      if (cmpWasOn) cmpOff();   // a picked version would hide the new preview (user request 2026-10-26)
      status(`Podgląd ${spvLabel(stage, d.engine || eng)}: F${d.frames[0]}–${d.frames[d.frames.length - 1]} (${d.seconds} s) – zielone na obrazie. ` +
        'To nie jest wynik etapu: nic nie zostało zapisane jako wersja i nic się nie odblokowało.' +
        (cmpWasOn ? ' Porównanie wersji wyłączone.' : ''), 'ok');
      V().render();
    });
  }
  // 👁 of the selected object off in the Objects palette = NO mask of it in any stage (user report 2026-10-22: the green
  // preview of a few frames / of a result kept covering the image) – only the tools (band lines, points, strokes) stay
  const selMaskHidden = () => !!(S.hideSel && S.obj && !S.auxMode);
  function drawStagePreview(ctx, img, f) {
    const st = spvStage(); const m = spvOf(st);
    if (!m || !S.obj || S.auxMode || !(m.frames || []).includes(f)) return '';
    if (!spvWanted(st) || S.viewRun) return '';   // the stage result is there, or a version is picked – show it, not the preview
    if (selMaskHidden()) return 'Maska wybranego obiektu ukryta – 👁 w palecie Obiekty';
    // the Alpha view is black / white only (user rule 2026-10-22) and Comp is the cut-out on its background: in both the
    // preview IS the matte (matteFor shows it), never a green tint over it (user report 2026-10-26: Comp kept the tint);
    // the note still says it is a preview
    const bw = alphaBw() || S.view === 'comp';
    // the stage's own „👁 alfa” switch hides the green tint too (user report 2026-10-22: „zone alpha” off, still green)
    const alphaOff = !stageAlphaOn(st);
    // on Plate the preview IS the Edge layer (matteFor returns it, drawn with the Edge slider's opacity): no extra
    // fixed-opacity tint over it (user report 2026-12-07: Core / Edge at 0, the green preview still covered the image)
    const layerTint = plateLayers();
    if (!bw && !alphaOff && !layerTint) {
      const key = `${S.obj}_spv_${spvKey(st)}_${m.created_at}_${f}`;
      const al = settledOverlay(key, `/api/object/${S.obj}/stage_preview/${st}/${f}?c=${encodeURIComponent(m.created_at)}${spvEngQ(st)}`, f);
      if (al && al !== 'missing') {
        ctx.save(); ctx.globalAlpha = m.stale ? 0.35 : 0.75;
        ctx.drawImage(tintCanvas(al, [60, 255, 90], key), 0, 0, img.width, img.height); ctx.restore();
      }
    }
    return `Podgląd ${spvLabel(st)} F${m.frames[0]}–${m.frames[m.frames.length - 1]}${bw || alphaOff || (layerTint && !(S.layers.edge > 0)) ? '' : (layerTint ? ' (warstwa Edge)' : ' (zielone)')} – nie jest wynikiem etapu` +
      (m.stale ? ' · NIEAKTUALNY: zmieniono ustawienia – „👁 Podgląd klatek” jeszcze raz' : '');
  }
  function drawEdgePreview(ctx, img, f) {
    if (!((S.edgePv || S.pvDrag === 'edge') && edgeStage() && S.obj && !S.auxMode)) return '';
    const dragging = S.pvDrag === 'edge';
    const p = dragging ? edgePvParams() : (S.epvParams || edgePvParams());
    const q = `band_out_px=${p.o}&band_in_px=${p.i}`;
    // instant band edges from the mask 1+2 in the browser (fixed px, no adaptive widening, dashed lines – no fill):
    // while the slider is dragged until the server's exact lines are loaded (user reports 2026-10-17 / 2026-10-23)
    const live = () => {
      if (!(window.MD_ZONES && window.MD_ZONES.liveBand)) return null;
      const kind = S.info && S.info.has && S.info.has.core_fix ? 'core_fix' : 'core';
      const m = overlayFor(kind, f);
      return m && m !== 'missing' ? window.MD_ZONES.liveBand(m, `${S.obj}_${kind}_${f}`, p.i, p.o) : null;
    };
    // one band system (2026-10-22): dashed band edges + thin feather-end lines, no fill – in the px mode and in the
    // automatic (adaptive) mode too (user report 2026-10-22: stage 3 still showed the old filled preview at 0 / 0);
    // the adaptive band comes from the saved settings (no reach / inset in the request)
    const lp = { feather_px: +$('o4FeatherV').value || 0, outer_feather_px: +$('o4OutFeatherV').value || 0,
                 reach_px: p.o, inset_px: p.i };
    if (dragging) {   // a slider held (user report 2026-10-23: the old filled band came back while dragging)
      if (!(window.MD_BANDPTS && window.MD_BANDPTS.ready && window.MD_BANDPTS.drawLines(ctx, img, f, lp, { live: true }))) {
        const c = live(); if (c) ctx.drawImage(c, 0, 0, img.width, img.height);
      }
    } else {
      if (window.MD_BANDPTS && window.MD_BANDPTS.ready) {
        // while the lines load nothing is drawn (user report 2026-10-22: the old filled band flashed on every stage
        // change before the lines replaced it)
        if (!window.MD_BANDPTS.drawLines(ctx, img, f, lp)) return window.MD_BANDPTS.lineNote(f, lp) || `Podgląd pasa krawędzi F${f}: ładuję linie pasa…`;
        const ap = window.MD_BANDPTS.lineNote(f, lp); if (ap) return ap;   // drawn, but on the stand-in mask
      } else {   // no band-points module (older page): the filled preview as before
        const key = `${S.obj}_epv_${q}_${f}`;
        const ov = settledOverlay(key, `/api/object/${S.obj}/edge_preview/${f}?${q}`, f);
        if (ov === 'missing') return `Podgląd krawędzi F${f}: brak rdzenia / kadru w tej klatce`;
        if (ov) drawBand(ctx, img, 'edge', q, ov, key);
        else { const c = live(); if (c) ctx.drawImage(c, 0, 0, img.width, img.height); }
      }
    }
    const info = $('ePvInfo');
    const desc = `na zewnątrz ${p.o} px, w rdzeń ${p.i} px (punkty pasa kształtują go wzdłuż obrysu)`;
    if (info) info.textContent = `F${f}: ${desc} – przerywane = krawędzie pasa (między nimi decyduje MatAnyone2), cienkie = koniec wtopień`;
    return '';   // no banner: the lines say it (one band system, 2026-10-22)
  }
  // ---- palette „Eksperymenty” (user request 2026-10-16): first the BASE version (MatAnyone / ViTMatte / LTX / mask 1+2 /
  // any version), then QA and the edge-correction proposals are computed on it (measured once, into that version);
  // threshold sliders recount the proposals live from the saved measurements; previews can be switched off
  function expPaletteHtml() {
    return `<div class="pts-palette exp-palette" id="expPalette" style="display:none">
      <div class="pp-head" title="Przeciągnij, żeby przesunąć paletę (dwuklik = z powrotem w rogu)"><span class="ol-grip">⠿</span> Eksperymenty – baza i QA</div>
      <label class="exp-base" title="Wersja, którą analizujemy: QA (migotanie, flagi) i propozycje poprawki krawędzi liczą się na niej (raz, potem z pamięci)">Maska bazowa<select id="exBase" class="form-input" title="Wersja, na której liczymy QA i propozycje krawędzi"></select></label>
      <div class="muted pp-hint" id="exInfo">Wybierz maskę bazową – QA i propozycje krawędzi policzą się na niej.</div>
      <div class="pp-chk"><label class="chk" title="Odcinki krawędzi do poprawy na obrazie (czerwony = halo → zwęź, niebieski = ucięcie → poszerz)"><input type="checkbox" id="exPvEdge" title="Propozycje poprawki krawędzi na obrazie (wł. / wył.)"> 👁 propozycje krawędzi</label>
        <label class="chk" title="Mapa migotania analizowanej wersji (jaśniej = krawędź bardziej migocze); to samo co klawisz M"><input type="checkbox" id="exPvFlick" title="Mapa migotania (wł. / wył.)"> 👁 migotanie</label></div>
      <div class="pp-sec">
        <label class="edge-px" title="Odcinek (~64 px obrysu) jest do poprawy, gdy jego krawędź odstaje od krawędzi na plate'cie o więcej niż tyle px (mediana). Mniej = więcej propozycji">Próg odchyłki <input id="exThrS" type="range" min="0.2" max="3" step="0.1" title="Próg odchyłki krawędzi (px)"><input id="exThr" type="number" min="0.05" step="0.05" class="form-input edge-num" title="Próg odchyłki (px)"> px</label>
        <label class="edge-px" title="… przez co najmniej tyle kolejnych klatek (po wygładzeniu ±4). Mniej = więcej krótkich propozycji">Min. klatek <input id="exMinS" type="range" min="1" max="20" step="1" title="Minimalna liczba kolejnych klatek"><input id="exMin" type="number" min="1" step="1" class="form-input edge-num" title="Minimalna liczba kolejnych klatek"> kl.</label>
        <div class="muted pp-hint" id="exCount"></div>
      </div>
      <div class="pp-sec">
        <label title="Czym liczona jest krawędź nowej wersji z maski bazy: MatAnyone2 (miękka krawędź), backlit (gdy jest plate backlit) albo bez krawędzi (twarda maska bazy po strefach / poprawce)">Silnik krawędzi<select id="exMode" class="form-input" title="Silnik krawędzi nowej wersji"><option value="matanyone">MatAnyone2</option><option value="backlit">backlit</option><option value="core">bez krawędzi (twarda)</option></select></label>
        <label class="chk" title="Najpierw przesuń krawędź BAZY w zaznaczonych odcinkach (lista w panelu po prawej), potem licz silnikiem"><input type="checkbox" id="exWithFix" title="Z poprawką krawędzi bazy (zaznaczone odcinki)"> z poprawką krawędzi bazy</label>
      </div>
      <div class="pp-btns"><button type="button" class="btn btn-secondary btn-sm" id="exAnalyze" title="Policz QA i propozycje krawędzi na wybranej wersji (pomiar raz, potem tylko progi)">▶ Analizuj</button>
        <button type="button" class="btn btn-primary btn-sm" id="exCompute" title="Nowa wersja z maski bazy: strefy progowe → (poprawka krawędzi) → silnik krawędzi → QA; pochodzenie zapisane w wersji">▶ Przelicz z tej bazy</button></div>
    </div>`;
  }
  const expPos = {
    get: () => { try { return JSON.parse(localStorage.getItem('md_exp_palette') || 'null'); } catch (e) { return null; } },
    set: (p) => { try { if (p) localStorage.setItem('md_exp_palette', JSON.stringify(p)); else localStorage.removeItem('md_exp_palette'); } catch (e) { /* storage blocked */ } },
  };
  const expPvGet = (k, d) => { try { const v = localStorage.getItem(`md_exp_${k}`); return v == null ? d : v === '1'; } catch (e) { return d; } };
  const expPvSet = (k, on) => { try { localStorage.setItem(`md_exp_${k}`, on ? '1' : '0'); } catch (e) { /* storage blocked */ } };
  // ---- one mask-source chooser for every stage (user request 2026-10-21: the base mask is picked the same way everywhere –
  // same order, names, version id and greyed-out state). A stage takes masks only from earlier stages, so each picker
  // passes its `keys`: VideoMaMa core / matanyone; ViTMatte core / matanyone / videomama; LTX core / matanyone / vitmatte
  // (+ Eksperymenty versions); Eksperymenty and Eksport everything. value 'stage' = option value is the stage key,
  // 'run' = the version id (Eksperymenty). avail(k) overrides "has a result" (Eksport: current results only);
  // keep = a saved value that stays selectable even without a result (its state is told next to the picker).
  // the base „mask 1+2” of a group = the composition of its members (one base of the group, user decision 2026-10-29):
  // every base / source picker and its caption names the group instead of stages 1 + 2
  const coreLabel = () => (isGroup(objByName(S.obj)) ? `🔗 ${S.obj} – złożenie grupy` : 'Rdzeń + poprawki');
  // engine of the stage 5 RESULT (its run.json edge_engine; a run computed with BiRefNet stays BiRefNet after an engine
  // switch), else the stage's current engine – the name of the stage 5 base / source in every picker (user report 2026-10-30)
  function edgeResultLabel() {
    const sr = (S.info && S.info.stage_runs) || {};
    const vb = (S.info && S.info.vitmatte_base) || 'matanyone';
    const run = sr[`vitmatte@${vb}`] || sr.vitmatte;
    const r = run && (S.runs || []).find((x) => x.run === run);
    return EDGE_ENGINE_LABEL[(r && r.edge_engine) || edgeEngine()] || 'ViTMatte';
  }
  function maskSources() {
    const sr = (S.info && S.info.stage_runs) || {};
    const vb = (S.info && S.info.vitmatte_base) || 'matanyone';
    return [
      { k: 'core', label: coreLabel(), run: sr.core_base || '', todo: `najpierw rdzeń + poprawki` },
      { k: 'matanyone', label: 'MatAnyone2', run: sr.matanyone || '', todo: `najpierw ${STN(ST.MATANYONE)} („▶ Przelicz MatAnyone2”)` },
      { k: 'videomama', label: 'VideoMaMa', run: sr.videomama || '', todo: `najpierw ${STN(ST.VIDEOMAMA)} („▶ Policz VideoMaMa”)` },
      { k: 'vitmatte', label: edgeResultLabel(), run: sr[`vitmatte@${vb}`] || sr.vitmatte || '', todo: `najpierw ${STN(ST.VITMATTE)} („Zastosuj na ujęcie”)` },
      { k: 'ltx', label: 'LTX-2.5', run: sr.ltx || '', todo: `najpierw LTX-2.5` },
    ];
  }
  const T = (t) => (window.mdT ? window.mdT(t) : t);
  function fillMaskSelect(sel, keys, { value = 'stage', versions = false, placeholder = '', extra = '', avail = null, keep = null } = {}) {
    if (!sel) return;
    const mm = (S.info && S.info.models_missing) || {};
    const cur = keep != null ? keep : sel.value;
    let html = placeholder ? `<option value="">${esc(placeholder)}</option>` : '';
    for (const m of maskSources().filter((x) => keys.includes(x.k))) {
      // Eksperymenty: the computed mask 1+2 is pickable before it exists as a version (made on pick, POST core_base)
      const coreLazy = value === 'run' && m.k === 'core' && !m.run && !avail && stageState('core').state === 'done';
      const has = avail ? avail(m.k) : (m.k === 'core' && value === 'stage') || !!m.run || coreLazy;
      const v = value === 'run' ? (m.run || (coreLazy ? 'core_base' : '')) : m.k;
      const off = !has || !v;
      const dis = off && !(v && v === cur);
      html += `<option value="${esc(v || `none:${m.k}`)}"${dis ? ' disabled' : ''}${off ? ` title="${esc(mm[m.k] || m.todo)}"` : ''}>`
        + `${esc(T(m.label))}${m.run ? ` · ${esc(m.run)}` : ''}${off ? ` ${esc(T(m.run ? '– nieaktualny' : '– brak wyniku'))}` : ''}</option>`;   // one text node: translated here (i18n.js cannot match the joined parts)
    }
    if (versions) {
      const listed = new Set(value === 'run' ? maskSources().filter((x) => keys.includes(x.k)).map((x) => x.run) : []);
      const rs = (S.runs || []).filter((r) => (versions === 'all' || r.stage === 'experiment') && !listed.has(r.run)).slice().reverse();
      if (rs.length) {
        html += `<optgroup label="${esc(versions === 'all' ? 'Wszystkie wersje' : `Eksperymenty${expRef()}`)}">`
          + rs.map((r) => `<option value="${esc(r.run)}">${esc(runLabel(r))}</option>`).join('') + '</optgroup>';
      }
    }
    html += extra;
    if (sel.dataset.html !== html) { sel.innerHTML = html; sel.dataset.html = html; }
    if ([...sel.options].some((o) => o.value === cur && !o.disabled)) sel.value = cur;
  }
  const e6Pos = {
    get: () => { try { return JSON.parse(localStorage.getItem('md_e6_palette') || 'null'); } catch (e) { return null; } },
    set: (p) => { try { if (p) localStorage.setItem('md_e6_palette', JSON.stringify(p)); else localStorage.removeItem('md_e6_palette'); } catch (e) { /* storage blocked */ } },
  };
  function renderE6Palette() {
    const box = $('e6Palette'); const w = $('canvasWrapper'); if (!box || !w) return;
    const show = S.stage === ST.EXPORT && !!S.obj && !S.auxMode && !!(V() && V().projectLoaded);
    box.style.display = show ? '' : 'none';
    if (show) placeFloating(box, w, e6Pos.get());
  }
  function renderExpPalette() {
    renderE6Palette();   // the Export palette shows / hides with the same calls (stage change, object, project)
    const box = $('expPalette'); const w = $('canvasWrapper'); if (!box || !w) return;
    const show = S.stage === ST.EXPERIMENTS && !!S.obj && !S.auxMode && !!(V() && V().projectLoaded);
    box.style.display = show ? '' : 'none';
    if (!show) return;
    const sel = $('exBase');
    if (document.activeElement !== sel) {   // stage 6 may start from anything: every stage result, then every version
      fillMaskSelect(sel, ['core', 'matanyone', 'videomama', 'vitmatte', 'ltx'], { value: 'run', versions: 'all', placeholder: '— wybierz —', keep: S.exRun || '' });
      if (sel.value !== (S.exRun || '')) sel.value = '';
    }
    $('exPvEdge').checked = expPvGet('edge', true);
    $('exPvFlick').checked = !!S.flicker;
    if (document.activeElement !== $('exThr')) { $('exThr').value = S.exThr ?? 0.5; $('exThrS').value = S.exThr ?? 0.5; }
    if (document.activeElement !== $('exMin')) { $('exMin').value = S.exMin ?? 5; $('exMinS').value = S.exMin ?? 5; }
    $('exAnalyze').disabled = !S.exRun || document.body.classList.contains('job-busy');
    const canFix = !!(S.edgeFix && S.edgeFix.run === S.exRun && S.edgeFix.pieces.length);
    $('exWithFix').disabled = !canFix; if (!canFix) $('exWithFix').checked = false;
    $('exCompute').disabled = !S.exRun || document.body.classList.contains('job-busy');
    const bl = $('exMode').querySelector('option[value="backlit"]'); if (bl) bl.disabled = !(V() && V().manifest && V().manifest.plates && V().manifest.plates.backlit);
    placeFloating(box, w, expPos.get());
  }
  async function expCompute(withFix) {   // „▶ Przelicz z tej bazy” (replaces „Przelicz finalnie”, user decision 2026-10-16)
    if (!S.exRun) return;
    const fix = withFix && S.edgeFix && S.edgeFix.run === S.exRun ? S.edgeFix.pieces.map((q) => q.id).filter((id) => !S.edgeFix.skip.has(id)) : [];
    if (withFix && !fix.length) { status('Wszystkie odcinki odznaczone – nic do poprawy', 'warn'); return; }
    status(`Nowa wersja z bazy ${S.exRun} (${$('exMode').selectedOptions[0].textContent}${fix.length ? `, poprawka ${fix.length} odcinków` : ''})…`);
    const d = await api('POST', `/api/object/${S.obj}/experiment`, { base: S.exRun, mode: $('exMode').value, fix });
    clearOverlays(); await refreshList(S.obj); await loadStages(); await loadRuns().catch(() => {});
    S.exRun = d.run; showRun(null);   // the new version is active; it becomes the analysed base
    await loadQA(); renderExpPalette();
    status(`Wersja ${d.run} z bazy ${d.base}: QA ${d.gate_ok ? 'OK' : 'flagi'} · migotanie ${d.flicker_median} · krawędź do poprawy ${d.pieces_to_fix ?? 0}${d.dependents_to_recompute && d.dependents_to_recompute.length ? ` · do przeliczenia: ${d.dependents_to_recompute.join(', ')}` : ''}`, 'ok');
  }
  async function expAnalyze() {
    if (!S.exRun) return;
    const d = await api('POST', `/api/object/${S.obj}/analyze`, { run: S.exRun, thr_px: +($('exThr').value) || 0.5, min_frames: Math.max(1, Math.round(+$('exMin').value || 5)) });
    S.exThr = d.edge && d.edge.thr_px; S.exMin = d.edge && d.edge.min_frames;
    clearOverlays(); await loadQA(); renderExpPalette(); V().render();
    const e = d.edge || {};
    $('exInfo').textContent = `${d.run}: QA ${d.gate_ok ? 'OK' : 'flagi'} · migotanie ${d.flicker_median ?? '–'} · krawędź mediana ${e.before ?? '?'} px · do poprawy ${e.pieces_to_fix ?? 0}${d.fix_why ? ` · ${d.fix_why}` : ''}`;
    status(`Analiza ${d.run}: ${e.pieces_to_fix ?? 0} odcinków krawędzi do poprawy`, 'ok');
  }
  // ---- palette „LTX” (user request 2026-10-16): the stage settings over the view, left, like the other stages; the
  // region sliders in px with a live band preview and – when an LTX version exists – its raw matte re-limited live
  function ltxPaletteHtml() {
    return `<div class="pts-palette ltx-palette" id="ltxPalette" style="display:none">
      <div class="pp-head" title="Przeciągnij, żeby przesunąć paletę (dwuklik = z powrotem w rogu)"><span class="ol-grip">⠿</span> LTX-2.5 Alpha-Gen</div>
      <label title="Maska, która przycina i kieruje LTX-2.5: rdzeń + poprawki (SAM 3.1 + poprawki; grupa = całość ze szwem) albo wynik MatAnyone2 / ViTMatte (alfa > 0,5)">Maska<select id="lx6Mask" class="form-input" title="Z której maski korzysta LTX-2.5">
        <option value="core">Rdzeń + poprawki</option><option value="matanyone">MatAnyone2</option><option value="vitmatte">ViTMatte</option></select></label>
      <div class="pp-chk"><label class="chk" title="Przerywane linie = krawędzie obszaru, w którym zostaje alfa LTX-2.5 (maska + pas na zewnątrz; w środku wymuszone 1 przy „+ wnętrze” / „pas”), cienkie = koniec wtopień"><input type="checkbox" id="lxPvBand" title="Podgląd pasa LTX-2.5 (wł. / wył.)"> 👁 podgląd pasa</label>
        <label class="chk" hidden title="Zielona alfa etapu na obrazie (widok Plate): podgląd klatek etapu na jego klatkach, inaczej wynik etapu (albo wersja z porównania). Wyłącz, żeby widzieć same linie pasa i plate. W widokach Alpha / Comp zawsze widać samą maskę – bez zielonego nalotu. Wynik LTX-2.5 idzie przycięty bieżącymi suwakami (z zapisanej surowej alfy LTX-2.5 – bez liczenia modelu)"><input type="checkbox" id="lxPvAlpha" title="Zielona alfa etapu na obrazie (wł. / wył.)"> 👁 alfa</label>${UI.infoBtn('md-band-lx', 'Pas – co widać na podglądzie')}</div>
      <div class="band-seed" id="lxBandSeed"></div>
      <div class="muted pp-hint" id="lxPvInfo" hidden></div>
      <div class="pp-sec">
<label title="Jak wynik modelu staje się alfą obiektu. Pas = ten sam pas co w MatAnyone2 / VideoMaMa / ViTMatte (suwaki, punkty pasa, wtopienia w rdzeń): LTX-2.5 decyduje tylko w pasie, środek = rdzeń + poprawki. Surowy = bez pasa – model sam decyduje, co wycina">Wynik<select id="lx6Combine" class="form-input" title="Jak wynik modelu staje się alfą obiektu"><option value="band">pas (jak w innych silnikach)</option><option value="raw">surowy (bez pasa – decyduje model)</option></select></label>        <div class="zp-sub band-exp-h lx-band-only" title="Pas krawędzi tego etapu: suwaki i punkty pasa">Pas ${UI.exportBtn({ bandexp: "1" }, "Pas tego etapu (krawędzie pasa + końce wtopień, wszystkie klatki obszaru roboczego) jako Roto w Nuke'u (schowek / plik .nk) albo maski w After Effects (skrypt .jsx)")}</div>
      ${bandRow('out', 'LTX-2.5', 'lx6RegionS', 'lx6Region', 'lx-band-only')}
        ${bandRow('in', 'LTX-2.5', 'lx6ErodeS', 'lx6Erode', 'lx-band-only')}
        ${bandRow('feather', 'LTX-2.5', 'lx6FeatherS', 'lx6Feather', 'lx-band-only')}
        ${bandRow('outFeather', 'LTX-2.5', 'lx6SoftS', 'lx6Soft', 'lx-band-only')}
      </div>
      <details class="zp-adv md-adv" id="lxAdv"><summary title="Ustawienia dla zaawansowanych: wspólny / własny pas, punkty pasa, ustawienia modelu. Działają też zwinięte – zwinięcie tylko je chowa">Zaawansowane</summary>
        <div class="vm-band-pts lx-band-only"><div class="band-mode" id="lxBandMode"></div><span class="muted pp-hint" id="lxBandInfo"></span>
          <button type="button" class="btn btn-ghost btn-xs" id="lxBandClear" title="Usuń wszystkie punkty bieżącej klatki kluczowej pasa (= usuń klatkę kluczową)">🗑 Usuń wszystkie punkty (ta klatka)</button>
          <label title="Punkty pasa z innego silnika (np. strefy „cały obrys” ViTMatte) zastępują punkty tego pasa – szerokości takie, jak tam widać">Kopiuj punkty pasa z <select id="lxBandSrc" class="form-input" title="Skąd skopiować punkty pasa"></select></label>
          <button type="button" class="btn btn-secondary btn-xs" id="lxBandCopy" title="Skopiuj punkty pasa (z kluczami) z wybranego miejsca">⇩ Kopiuj</button></div>
      <div class="pp-sec">
      <label title="Co model dostaje jako obraz. Izoluj = kadr z zamalowanymi INNYMI obiektami projektu (ich rdzenie + poprawki) – model sam wybiera pierwszy plan, więc tak go kierujemy na ten obiekt. Czysty kadr = obraz bez zmian. Izoluj + rozmyj tło = dodatkowo rozmyte wszystko poza obiektem (gdy obiekt nie jest najbliżej kamery)">Przewodnik<select id="lx6Guide" class="form-input" title="Obraz, który dostaje model (izolacja innych obiektów)">
        <option value="plain">Czysty kadr (domyślnie)</option>
        <option value="isolate">Izoluj (inne obiekty zamalowane – tylko obiekty OBOK, nie zasłaniające)</option>
        <option value="steer">Izoluj + rozmyj tło</option></select></label>
      <label title="Dłuższy bok obrazu dla LTX-2.5 (tylko w dół; potem dopełnienie do wielokrotności 32, krótszy bok ≤ 1088). Więcej = więcej detalu, więcej VRAM / czasu">Rozdzielczość LTX-2.5<select id="lx6Side" class="form-input" title="Dłuższy bok obrazu dla LTX-2.5"><option value="768">768 px</option><option value="1024">1024 px</option><option value="1280">1280 px</option><option value="1536">1536 px</option><option value="1920">1920 px</option></select></label>
      <label title="Klatki w jednej paczce modelu (8k+1, maks. 145 – dłuższe paczki: model wpuszcza RGB do maski). Paczki zachodzą na siebie 8 klatek z przenikaniem. Dłuższa = stabilniej w czasie, więcej pamięci">Długość paczki<select id="lx6Frames" class="form-input" title="Klatki w jednej paczce modelu (8k+1)"><option value="25">25 kl.</option><option value="49">49 kl.</option><option value="73">73 kl.</option><option value="97">97 kl.</option><option value="121">121 kl.</option></select></label>
      </div>
      </details>
      <div class="pp-btns md-run-pair"><button type="button" class="btn btn-secondary btn-sm" id="lx6Run" title="LTX-2.5 Alpha-Gen na zakresie pracy (oś czasu) → nowa wersja (źródło eksportu „LTX-2.5”)">▶ Policz LTX-2.5</button></div>
    </div>`;
  }
  const ltxPos = {
    get: () => { try { return JSON.parse(localStorage.getItem('md_ltx_palette') || 'null'); } catch (e) { return null; } },
    set: (p) => { try { if (p) localStorage.setItem('md_ltx_palette', JSON.stringify(p)); else localStorage.removeItem('md_ltx_palette'); } catch (e) { /* storage blocked */ } },
  };
  const ltxPvGet = (k, d) => { try { const v = localStorage.getItem(`md_ltx_${k}`); return v == null ? d : v === '1'; } catch (e) { return d; } };
  const ltxPvSet = (k, on) => { try { localStorage.setItem(`md_ltx_${k}`, on ? '1' : '0'); } catch (e) { /* storage blocked */ } };
  function renderLtxPalette() {
    const box = $('ltxPalette'); const w = $('canvasWrapper'); if (!box || !w) return;
    const show = S.stage === ST.LTX && !!S.obj && !S.auxMode && !!(V() && V().projectLoaded);
    box.style.display = show ? '' : 'none';
    if (!show) return;
    $('lxPvBand').checked = ltxPvGet('band', true);
    $('lxPvAlpha').checked = ltxPvGet('alpha', true);
    const has = !!(S.ltx && S.ltx.run);
    {   // mask of LTX: mask 1+2, stage 3 / 5 results + versions of stage Eksperymenty (stage 6 may use them; 2026-10-16)
      const sel = $('lx6Mask'); const cur = (S.ltx && S.ltx.settings && S.ltx.settings.mask_source) || sel.value;
      fillMaskSelect(sel, ['core', 'matanyone', 'vitmatte'], { versions: 'experiment', keep: cur });
    }
    placeFloating(box, w, ltxPos.get());
  }
  // the palette values (also while dragging, before they are saved)
  function ltxPvParams() {
    const n = (id, d) => { const v = +$(id).value; return isFinite(v) && $(id).value !== '' ? Math.max(0, v) : d; };
    return { region_px: n('lx6Region', 40), region_soft_px: n('lx6Soft', 8), core_erode_px: Math.round(n('lx6Erode', 2)),
             combine: $('lx6Combine').value, mask_source: $('lx6Mask').value, feather_px: n('lx6Feather', 2) };
  }
  const ltxQuery = (p) => Object.entries(p).map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join('&');
  function ltxAlphaOverlay(f) {   // the live re-limited LTX matte of frame f (Image), 'missing' or null (loading)
    if (!(S.ltx && S.ltx.run) || !ltxPvGet('alpha', true)) return 'missing';
    const q = ltxQuery(S.ltxPv || ltxPvParams());
    return settledOverlay(`${S.obj}_ltxa_${S.ltx.run}_${q}_${f}`, `/api/object/${S.obj}/ltx_preview/${f}?what=alpha&${q}`, f);
  }
  function drawLtxPreview(ctx, img, f, bandsOnly = false) {   // bandsOnly: the cut-out (comp) view – no tinted alpha
    if (!(S.stage === ST.LTX && S.obj && !S.auxMode)) return '';
    const p = S.ltxPv || ltxPvParams(); const q = ltxQuery(p);
    let note = '';
    const al = bandsOnly || !tintView() || selMaskHidden() || S.viewRun ? null : ltxAlphaOverlay(f);   // a picked version: no live result over it
    if (al && al !== 'missing') { const pa = ctx.globalAlpha; ctx.globalAlpha = 0.75; ctx.drawImage(tintCanvas(al, [60, 255, 90], `${S.obj}_ltxa_${S.ltx.run}_${q}_${f}`), 0, 0, img.width, img.height); ctx.globalAlpha = pa; note = `Wynik LTX-2.5 ${S.ltx.run} z bieżącymi suwakami (zielone)`; }
    if (ltxPvGet('band', true) || S.pvDrag === 'ltx') {
      // the one band of every stage (2026-10-24): dashed band edges + thin feather-end lines, no fill, nothing while
      // the lines load (as stages 3 / 4 / 5); „surowy” (raw) has no band – nothing to draw (the model decides)
      const lp = { reach_px: p.region_px, inset_px: p.core_erode_px, feather_px: p.feather_px, outer_feather_px: p.region_soft_px };
      if (p.combine !== 'raw' && window.MD_BANDPTS && window.MD_BANDPTS.ready
          && !window.MD_BANDPTS.drawLines(ctx, img, f, lp, { live: S.pvDrag === 'ltx' })) {
        note = note || window.MD_BANDPTS.lineNote(f, lp) || `Podgląd pasa F${f}: ładuję linie pasa…`;
      }
    }
    const info = $('lxPvInfo');
    if (info) info.textContent = `F${f}: pas na zewnątrz ${p.region_px} px, wcięcie ${p.core_erode_px} px, maska: ${{ core: 'rdzeń + poprawki', matanyone: 'MatAnyone2', vitmatte: 'ViTMatte' }[p.mask_source]}`;
    return note;
  }
  // ---- palette „VideoMaMa” (stage between MatAnyone and ViTMatte, 2026-10-16): base, the band sliders with a live
  // band preview and – when a VideoMaMa version exists – its raw matte put over the base live (no model run)
  function vmmPaletteHtml() {
    return `<div class="pts-palette vmm-palette" id="vmmPalette" style="display:none">
      <div class="pp-head" title="Przeciągnij, żeby przesunąć paletę (dwuklik = z powrotem w rogu)"><span class="ol-grip">⠿</span> VideoMaMa</div>
      <label title="Na co nakłada się wynik VideoMaMa. Rdzeń + poprawki (domyślnie) – VideoMaMa robi całą krawędź (na CLIP2_A najspokojniejsza twarda krawędź). MatAnyone2 – twarda krawędź MatAnyone2 zostaje w pasie ochrony, VideoMaMa dokłada kosmyki dalej. VideoMaMa zawsze prowadzi rdzeń + poprawki">Baza<select id="vmBase" class="form-input" title="Na co nakłada się wynik VideoMaMa">
        <option value="core">Rdzeń + poprawki</option><option value="matanyone">MatAnyone2</option></select></label>
      <div class="pp-chk"><label class="chk" title="Przerywane linie = krawędzie pasa, w którym decyduje VideoMaMa (pas na zewnątrz + wcięcie), cienkie = koniec wtopień; w środku zostaje baza"><input type="checkbox" id="vmPvBand" title="Podgląd pasa VideoMaMa (wł. / wył.)"> 👁 podgląd pasa</label>
        <label class="chk" hidden title="Zielona alfa etapu na obrazie (widok Plate): podgląd klatek etapu na jego klatkach, inaczej wynik etapu (albo wersja z porównania). Wyłącz, żeby widzieć same linie pasa i plate. W widokach Alpha / Comp zawsze widać samą maskę – bez zielonego nalotu. Wynik VideoMaMa idzie z bieżącymi suwakami (z zapisanej surowej alfy – bez liczenia modelu)"><input type="checkbox" id="vmPvAlpha" title="Zielona alfa etapu na obrazie (wł. / wył.)"> 👁 alfa</label>${UI.infoBtn('md-band-vm', 'Pas – co widać na podglądzie')}</div>
      <div class="band-seed" id="vmBandSeed"></div>
      <div class="muted pp-hint" id="vmPvInfo" hidden></div>
      <div class="pp-sec">
        <div class="zp-sub band-exp-h" title="Pas krawędzi tego etapu: suwaki i punkty pasa">Pas ${UI.exportBtn({ bandexp: "1" }, "Pas tego etapu (krawędzie pasa + końce wtopień, wszystkie klatki obszaru roboczego) jako Roto w Nuke'u (schowek / plik .nk) albo maski w After Effects (skrypt .jsx)")}</div>
      ${bandRow('out', 'VideoMaMa', 'vmReachS', 'vmReach')}
        ${bandRow('in', 'VideoMaMa', 'vmInsetS', 'vmInset')}
        ${bandRow('feather', 'VideoMaMa', 'vmFeatherS', 'vmFeather')}
        ${bandRow('outFeather', 'VideoMaMa', 'vmOuterFeatherS', 'vmOuterFeather')}
      </div>
      <details class="zp-adv md-adv" id="vmAdv"><summary title="Ustawienia dla zaawansowanych: wspólny / własny pas, punkty pasa, ustawienia modelu. Działają też zwinięte – zwinięcie tylko je chowa">Zaawansowane</summary>
      <div class="pp-sec vm-band-pts"><div class="band-mode" id="vmBandMode"></div><span class="muted pp-hint" id="vmBandInfo"></span>
        <button type="button" class="btn btn-ghost btn-xs" id="vmBandClear" title="Usuń wszystkie punkty bieżącej klatki kluczowej pasa (= usuń klatkę kluczową)">🗑 Usuń wszystkie punkty (ta klatka)</button>
        <label title="Punkty pasa z innego silnika (np. strefy „cały obrys” ViTMatte) zastępują punkty tego pasa – szerokości takie, jak tam widać">Kopiuj punkty pasa z <select id="vmBandSrc" class="form-input" title="Skąd skopiować punkty pasa"></select></label>
        <button type="button" class="btn btn-secondary btn-xs" id="vmBandCopy" title="Skopiuj punkty pasa (z kluczami) z wybranego miejsca">⇩ Kopiuj</button></div>
      <div class="pp-sec">
        <label title="Dłuższy bok kadru dla VideoMaMa (tylko w dół – kadr nigdy nie jest powiększany). Więcej = więcej detalu, więcej VRAM / czasu. auto = największa, która mieści się w pamięci tej karty (do 1280 px), niżej, gdy pamięć zajmują inne programy albo jej zabraknie">Rozdzielczość<select id="vmSide" class="form-input" title="Dłuższy bok kadru dla VideoMaMa"><option value="auto">auto</option><option value="512">512 px</option><option value="768">768 px</option><option value="1024">1024 px</option><option value="1280">1280 px</option><option value="1536">1536 px</option><option value="2048">2048 px</option></select></label>
        <label title="Klatki w jednym przebiegu modelu. Sąsiednie paczki zachodzą na siebie o „zakładkę” z przenikaniem – bez zakładki początek każdej paczki skacze. auto = 24 na każdej karcie: pamięć zależy od rozdzielczości, nie od paczki, a krótsza paczka daje więcej migotania na szwach">Paczka<select id="vmBatch" class="form-input" title="Klatki w jednym przebiegu modelu"><option value="auto">auto</option><option value="12">12 kl.</option><option value="16">16 kl.</option><option value="24">24 kl.</option><option value="32">32 kl.</option></select></label>
        <label title="Klatki wspólne sąsiednich paczek (płynne przejście). 8 przy paczce 24: szwy praktycznie znikają (+35 % czasu). auto = 1/3 paczki">Zakładka<select id="vmOverlap" class="form-input" title="Klatki wspólne sąsiednich paczek"><option value="auto">auto</option><option value="0">0 (bez)</option><option value="4">4 kl.</option><option value="8">8 kl.</option><option value="12">12 kl.</option></select></label>
      </div>
      </details>
      <div class="pp-btns md-run-pair"><button type="button" class="btn btn-secondary btn-sm" id="vmStagePv" title="Policz VideoMaMa tylko na kilku klatkach wokół bieżącej (±6 kl., jedna paczka) – szybkie sprawdzenie ustawień przed długim liczeniem całości. To NIE jest wynik etapu: nic się nie zapisuje jako wersja i nic się nie odblokowuje. Modele czasowe dostają mniej kontekstu niż w pełnym przebiegu – krawędź może się trochę różnić">👁 Podgląd klatek</button><button type="button" class="btn btn-secondary btn-sm" id="vmRun" title="VideoMaMa na zakresie pracy (oś czasu) → nowa wersja (wynik ${STN(ST.VIDEOMAMA)}: baza ViTMatte do wyboru, źródło eksportu „VideoMaMa”)">▶ Policz VideoMaMa</button></div>
    </div>`;
  }
  const vmmPos = {
    get: () => { try { return JSON.parse(localStorage.getItem('md_vmm_palette') || 'null'); } catch (e) { return null; } },
    set: (p) => { try { if (p) localStorage.setItem('md_vmm_palette', JSON.stringify(p)); else localStorage.removeItem('md_vmm_palette'); } catch (e) { /* storage blocked */ } },
  };
  const vmmPvGet = (k, d) => { try { const v = localStorage.getItem(`md_vmm_${k}`); return v == null ? d : v === '1'; } catch (e) { return d; } };
  const vmmPvSet = (k, on) => { try { localStorage.setItem(`md_vmm_${k}`, on ? '1' : '0'); } catch (e) { /* storage blocked */ } };
  function renderVmmPalette() {
    const box = $('vmmPalette'); const w = $('canvasWrapper'); if (!box || !w) return;
    const show = S.stage === ST.VIDEOMAMA && !!S.obj && !S.auxMode && !!(V() && V().projectLoaded);
    box.style.display = show ? '' : 'none';
    if (!show) return;
    $('vmPvBand').checked = vmmPvGet('band', true);
    $('vmPvAlpha').checked = vmmPvGet('alpha', true);
    placeFloating(box, w, vmmPos.get());
  }
  // the palette values (also while dragging, before they are saved)
  function vmmPvParams() {
    const n = (id, d) => { const v = +$(id).value; return isFinite(v) && $(id).value !== '' ? Math.max(0, v) : d; };
    // the unified sliders: inset / feather are sent (and saved) as soon as they exist in the palette – an object never
    // touched still shows inset 0, feather 0, which for the mask 1+2 base is the former composition exactly
    return { base: $('vmBase').value, reach_px: n('vmReach', 40), inset_px: n('vmInset', 2), feather_px: n('vmFeather', 2),
             outer_feather_px: n('vmOuterFeather', 8) };
  }
  const vmmQuery = (p) => Object.entries(p).map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join('&');
  function drawVmmPreview(ctx, img, f, bandsOnly = false) {
    if (!(S.stage === ST.VIDEOMAMA && S.obj && !S.auxMode && $('vmBase'))) return '';
    const p = S.vmmPv || vmmPvParams(); const q = vmmQuery(p);
    let note = '';
    if (!bandsOnly && tintView() && !selMaskHidden() && !S.viewRun && S.vmm && S.vmm.run && vmmPvGet('alpha', true)) {   // a picked version: no live result over it
      const key = `${S.obj}_vmma_${S.vmm.run}_${q}_${f}`;
      const al = settledOverlay(key, `/api/object/${S.obj}/videomama_preview/${f}?what=alpha&${q}`, f);
      if (al && al !== 'missing') { const pa = ctx.globalAlpha; ctx.globalAlpha = 0.75; ctx.drawImage(tintCanvas(al, [60, 255, 90], key), 0, 0, img.width, img.height); ctx.globalAlpha = pa; note = `Wynik VideoMaMa ${S.vmm.run} na bazie, bieżące suwaki (zielone)`; }
    }
    if (vmmPvGet('band', true) || S.pvDrag === 'vmm') {
      // instant band in the browser while dragging / until the server band is loaded (2026-10-17): reach outside,
      // inset inside the mask 1+2 edge (the MatAnyone base is approximated by the mask 1+2 here)
      const lp = S.pvDrag === 'vmm' ? vmmPvParams() : p;
      const live = () => {
        if (!(window.MD_ZONES && window.MD_ZONES.liveBand)) return null;
        const kind = S.info && S.info.has && S.info.has.core_fix ? 'core_fix' : 'core';
        const m = overlayFor(kind, f);
        return m && m !== 'missing' ? window.MD_ZONES.liveBand(m, `${S.obj}_${kind}_${f}`, +lp.inset_px || 0, +lp.reach_px || 0) : null;
      };
      // one band system (2026-10-22): dashed band edges + thin dashes where the feathers end, no fill – also while a
      // slider is held (user report 2026-10-23: the old filled band came back while dragging)
      const lp2 = { reach_px: lp.reach_px, inset_px: lp.inset_px, feather_px: lp.feather_px, outer_feather_px: lp.outer_feather_px };
      const pts = window.MD_BANDPTS && window.MD_BANDPTS.ready;
      if (S.pvDrag === 'vmm') {
        if (!(pts && window.MD_BANDPTS.drawLines(ctx, img, f, lp2, { live: true }))) { const c = live(); if (c) ctx.drawImage(c, 0, 0, img.width, img.height); }
      } else {
        if (!(pts && window.MD_BANDPTS.drawLines(ctx, img, f, lp2))) {
          const key = `${S.obj}_vmmb_${q}_${f}`;
          const ov = settledOverlay(key, `/api/object/${S.obj}/videomama_preview/${f}?what=band&${q}`, f);
          if (ov) drawBand(ctx, img, 'vmm', q, ov, key);
          else { const c = live(); if (c) ctx.drawImage(c, 0, 0, img.width, img.height); }
        }
      }
    }
    const info = $('vmPvInfo');
    if (info) info.textContent = `F${f}: baza ${p.base === 'matanyone' ? 'MatAnyone2' : 'rdzeń + poprawki'}, pas na zewnątrz ${p.reach_px} px, wcięcie ${p.inset_px} px, wtopienie ${p.feather_px} / ${p.outer_feather_px || 0} px`;
    return note;
  }
  // stage VideoMaMa: settings (object field `videomama`), weights / nodes, the stage result
  async function loadVmm() {
    if (!S.obj || !$('vmBase')) return;
    const d = await api('GET', `/api/object/${S.obj}/videomama`);
    S.vmm = d;
    const s = d.settings;
    {   // base MatAnyone: only with a stage-3 result (user rule 2026-10-16; bug 2026-10-17: it was offered without one –
        // the band preview stayed empty). A saved base without its result falls back to the mask 1+2, with a note.
      const sr = (S.info && S.info.stage_runs) || {};
      fillMaskSelect($('vmBase'), ['core', 'matanyone']);
      $('vmBase').value = s.base === 'matanyone' && !sr.matanyone ? 'core' : s.base;
      if (s.base === 'matanyone' && !sr.matanyone) {
        $('vmBase').value = 'core';
        vmmSetting({ base: 'core' }).catch((er) => status(`Błąd: ${er.message}`, 'err'));
        status(`Baza VideoMaMa: rdzeń + poprawki – wyniku MatAnyone2 jeszcze nie ma`, 'warn');
      }
    }
    for (const [id, v] of [['vmReach', s.reach_px], ['vmInset', s.inset_px ?? 0], ['vmFeather', s.feather_px ?? 0], ['vmOuterFeather', s.outer_feather_px ?? 0]]) { $(id).value = v; $(`${id}S`).value = v; }
    S.vmmPv = null;
    if (window.MD_BANDPTS && window.MD_BANDPTS.ready) { window.MD_BANDPTS.dirty(); window.MD_BANDPTS.onFrame(); }
    await fillBandSources('vm');
    const au = d.auto || {};   // what auto means on this card
    for (const [id, v, a] of [['vmSide', s.max_side, au.max_side && `${au.max_side} px`], ['vmBatch', s.batch, au.batch], ['vmOverlap', s.overlap, au.overlap]]) {
      const sel = $(id);
      sel.options[0].textContent = a ? `auto (${a})` : 'auto';
      if (![...sel.options].some((o) => o.value === String(v))) sel.appendChild(el(`<option value="${v}">${v}</option>`));
      sel.value = String(v);
    }
    const miss = d.missing_models || [];
    $('vmModels').innerHTML = miss.length
      ? `<span class="err">Brak wag VideoMaMa (${miss.length} plików, ${d.missing_gb} GB)</span> – Doktor → „Zainstaluj VideoMaMa”`
      : (d.missing_nodes === null ? 'Wagi VideoMaMa: OK · ComfyUI nie odpowiada (węzły nie sprawdzone)'
        : (d.missing_nodes.length ? `<span class="err">Comfy bez węzłów: ${d.missing_nodes.map(esc).join(', ')}</span> – Doktor → „Zainstaluj VideoMaMa”, restart ComfyUI` : 'Wagi VideoMaMa i węzły Comfy: OK'));
    renderStageInfo();
  }
  async function vmmSetting(body) {
    if (!S.obj) return;
    await api('PUT', `/api/object/${S.obj}/videomama`, body);
    await loadStages(); await reloadBandPalettes();
  }
  // ONE refresh of every band palette (user report 2026-10-24: a VideoMaMa slider moved the shared band, the stage-3
  // palette kept its old values): the band is the object's (engine/objband.BandSettings), so after a slider / mode
  // change made ANYWHERE stages 3 / 4 / 7 read their values again and so does the zone card of stage 5 (`zones` = false
  // when the zone panel itself made the change – it already shows the answer).
  async function reloadBandPalettes({ zones = true } = {}) {
    if (!S.obj) return;
    await Promise.all([loadEdge().catch(() => {}), loadVmm().catch(() => {}), loadLtx().catch(() => {})]);
    if (zones && S.stage === ST.VITMATTE) await loadZones().catch(() => {});
  }
  const BAND_SLIDER_KEYS3 = ['band_out_px', 'band_in_px', 'band_in_feather_px', 'band_out_feather_px'];   // stage 3's names of the four sliders
  function buildPanes() {
    const host = $('stagePanel');
    const add = (n, html, hooks) => { const e = el(html); e.style.display = 'none'; host.appendChild(e); PANES[n] = { el: e, ...hooks }; };

    add(ST.SAM3, `<div class="stage-pane" data-stage="sam3">
      ${paneTitle('SAM3', 'wykryj + rdzeń')}
      <div class="pane-section" id="st1ObjBox">
        <div class="row"><b id="st1Name"></b><button class="btn btn-ghost btn-xs" id="st1Delete" title="Usuń obiekt – folder z dysku na stałe (przed usunięciem pokażę rozmiar i zapytam)">🗑 usuń</button></div>
        <div class="muted" id="st1Status"></div>
      </div>
      <button class="btn btn-secondary" id="st1Create" title="Nowy obiekt do wycięcia – okno z nazwą i promptem">＋ Nowy obiekt</button>
      <div class="pane-section"><div id="st1Keys" class="muted"></div></div>
      <details class="pane-section" id="st1CropsBox"><summary title="Kadry pod obiekt dla SAM 3.1 – liczone same przez „▶▶ Przelicz nieaktualne”; rozwinięcie pokazuje ramki na podglądzie (żółte)">Kadry SAM 3.1 (automatyczne)</summary>
        <div class="muted">SAM 3.1 liczy maskę na obrazie <b>najwyżej 1008 px</b>; kadr przycięty pod obiekt daje mu dużo więcej szczegółu niż cała klatka 4K. „▶▶ Przelicz nieaktualne” liczy kadry sam, gdy ich brak albo klucz z nich wychodzi.</div>
        <button class="btn btn-secondary btn-sm" id="st2Crops" title="Wyznacz kadry obiektu dla SAM 3.1 od nowa (zwykle niepotrzebne – robi to „▶▶ Przelicz nieaktualne”)">⬚ Kadruj od nowa</button>
        <div id="st2List"></div></details>
      <div class="stage-status" id="st1Status2"></div>
      ${nextBtn(ST.SAM3)}
    </div>`, { show() { fillObjectForm(); updatePointsBox(); renderKeyLists(); renderCrops(); } });

    add(ST.BRUSH, `<div class="stage-pane" data-stage="cotracker">
      ${paneTitle('BRUSH', 'poprawki pędzlem')}
      <div id="b2Panel"></div>
      <div class="stage-status" id="st${ST.BRUSH}Status"></div>
      ${nextBtn(ST.BRUSH)}
    </div>`, { show() { if (window.MD_BRUSH && window.MD_BRUSH.ready) window.MD_BRUSH.onShow(); } });

    add(ST.MATANYONE, `<div class="stage-pane" data-stage="matanyone">
      ${paneTitle('MATANYONE', 'krawędź z rdzenia + poprawek')}
      <div class="muted" id="st3MaInfo"></div>
      <div class="cmp-slot"></div>
      <div class="stage-status" id="st${ST.MATANYONE}Status"></div>
      ${nextBtn(ST.MATANYONE)}
    </div>`, { show() { renderEdgePalette(); renderStageInfo(); } });

    add(ST.VIDEOMAMA, `<div class="stage-pane" data-stage="videomama">
      ${paneTitle('VIDEOMAMA', 'kosmyki z rdzenia + poprawek na bazie')}
      <div class="muted" id="vmModels"></div>
      <div class="muted" id="vmInfo"></div>
      <div class="cmp-slot"></div>
      <div class="stage-status" id="st${ST.VIDEOMAMA}Status"></div>
      ${nextBtn(ST.VIDEOMAMA)}
    </div>`, { show() { loadVmm().then(renderVmmPalette).catch((e) => status(`VideoMaMa: ${e.message}`, 'err')); } });

    add(ST.VITMATTE, `<div class="stage-pane" data-stage="vitmatte">
      ${paneTitle('VITMATTE', 'pas krawędzi na bazie: MatAnyone2, VideoMaMa albo rdzeń + poprawki')}
      <div id="st4BaseBox" class="zp-base"><label><span class="lbl-row">Baza ViTMatte${tipBtn('md-vm-base', 'Baza ViTMatte', `Na czym ViTMatte kładzie swoje strefy (poza strefami zostaje baza). MatAnyone2 = miękka krawędź modelu wszędzie poza strefą; rdzeń + poprawki = twarda maska SAM 3.1 + poprawki pędzla – etap dostępny zaraz po rdzeń + poprawki, bez liczenia MatAnyone2. Każda baza ma własny wynik – porównaj je niżej`)}</span><select id="st4BaseSel" class="form-input">
        <option value="matanyone" title="Wersja MatAnyone2 (musi być aktualna)">MatAnyone2</option>
        <option value="core" title="Rdzeń + poprawki: rdzeń SAM 3.1 + poprawki pędzla, twarda 0 / 1 poza strefą">Rdzeń + poprawki</option>
        <option value="videomama" title="Wynik VideoMaMa (musi być aktualny) – kosmyki VideoMaMa poza strefą">VideoMaMa</option></select></label>
      <div class="muted" id="st4Base"></div></div>
      <div class="pane-section" id="st4ZonePanel"><div id="z4Panel"></div></div>
      <div class="cmp-slot"></div>
      <div class="stage-status" id="st${ST.VITMATTE}Status"></div>
      ${nextBtn(ST.VITMATTE)}
    </div>`, { show() { renderStageInfo(); loadRuns().then(renderCmp).catch(() => {}); if (window.MD_ZONES && window.MD_ZONES.ready) window.MD_ZONES.onShow(); } });

    add(ST.EXPERIMENTS, `<div class="stage-pane" data-stage="experiments">
      ${paneTitle('EXPERIMENTS', 'tryby krawędzi, QA, wersje')}
      <div style="display:none">      <label title="Źródło krawędzi (SPEC 5.5); zmiana = nowa wersja przy „Przelicz finalnie”">Krawędź<select id="st4Edge" class="form-input"></select></label>
      <div class="muted" id="st4EdgeWhy"></div>
      <label id="o4BacklitL" class="chk" title="Pozwól użyć backlitu jako źródła krawędzi (gdy jest wczytany)"><input type="checkbox" id="o4Backlit" checked> Użyj backlit</label>
      <button class="btn btn-primary" id="st4Final" title="Policz finalną alphę z rdzenia: wybrany tryb krawędzi + WSZYSTKIE strefy (pędzel, ViTMatte, progowe) → nowa wersja (poprzednie zostają)">✔ Przelicz finalnie</button>
      </div>
      <details class="pane-section" id="z4Adv"><summary title="Stare kryteria progowe (ciemne / jasne / kolor / wszystko); działają na masce bazy przy „▶ Przelicz z tej bazy”">Zaawansowane: strefa progowa (ciemne / jasne / kolor / wszystko)</summary>
        <div class="muted">Narysuj obszar pędzlem na tej klatce, ustaw kryterium i zastosuj – działa na rdzeniu przed krawędzią, podąża za obiektem.</div>
        <div class="row"><select id="z4Mode" class="form-input"><option value="add">Dodaj</option><option value="remove">Usuń</option></select>
          <select id="z4Crit" class="form-input"><option value="dark">ciemne</option><option value="bright">jasne</option><option value="color">kolor</option><option value="all">wszystko</option></select></div>
        <div class="row" id="z4ColorRow" style="display:none"><span id="z4Swatch" title="Kolor strefy (brak = mediana narysowanego obszaru)" style="display:inline-block;width:22px;height:22px;border-radius:4px;border:1px solid var(--text-dim);background:repeating-linear-gradient(45deg,#3c3c42 0 4px,#2a2a2e 4px 8px)"></span>
          <button class="btn btn-secondary btn-sm" id="z4Pick">🎯 Pipeta</button><span class="muted" id="z4ColorTxt">kolor: mediana obszaru</span></div>
        <label id="z4ParamL">próg: <span id="z4ParamV">0.15</span><input id="z4Param" type="range" min="0" max="1" step="0.01" value="0.15"></label>
        <div class="row"><label class="chk"><input type="checkbox" id="z4Soft"> miękko</label><label class="chk"><input type="checkbox" id="z4Static"> nieruchoma</label></div>
        <label id="z4SoftL" style="display:none">miękkość: <span id="z4SoftV">0.05</span><input id="z4Softness" type="range" min="0.005" max="0.3" step="0.005" value="0.05"></label>
        <div class="row"><button class="btn btn-secondary btn-sm" id="z4Preview">👁 Podgląd (ta klatka)</button><button class="btn btn-secondary btn-sm" id="z4Apply">✚ Zapisz strefę progową</button></div>
      </details>
      <div class="pane-section">
        <div class="sec-title">QA</div>
        <div id="st4QA" class="muted"></div>
        <div id="st4Banner" class="banner" style="display:none"></div>
        <button class="btn btn-secondary btn-sm" id="st4NextFlag" title="Skok do następnej klatki z flagą QA [N]">⚑ Następna flaga (N)</button>
        <div class="muted">Comp: V zmienia tło (czarne / białe / 18 % / szachownica / kolor). M = mapa migotania wersji.</div>
      </div>
      <div class="pane-section" id="st4EdgeFix"></div>
      <div class="cmp-slot"></div>
      <div class="pane-section"><div class="sec-title">Wersje – szczegóły <span class="muted">(klik = podgląd)</span></div><div id="st4Runs" class="muted"></div></div>
      <div class="stage-status" id="st${ST.EXPERIMENTS}Status"></div>
      ${nextBtn(ST.EXPERIMENTS)}
    </div>`, { show() { renderEdgePalette(); loadQA().then(renderExpPalette).catch(() => {}); } });

    add(ST.LTX, `<div class="stage-pane" data-stage="ltx">
      ${paneTitle('LTX', 'generatywna alfa LTX-2.5 Alpha-Gen')}
      <div class="muted" id="lx6Models"></div>
      <div class="muted" id="lx6Info"></div>
      <div class="cmp-slot"></div>
      <div class="stage-status" id="st${ST.LTX}Status"></div>
      ${nextBtn(ST.LTX)}
    </div>`, { show() { loadLtx().then(renderLtxPalette).catch((e) => status(`LTX-2.5: ${e.message}`, 'err')); } });

    add(ST.FINAL_TOUCH, `<div class="stage-pane" data-stage="final_touch">
      ${paneTitle('FINAL_TOUCH', 'ręczne korekty')}
      <div id="ftPanel"></div>
      <div class="stage-status" id="st${ST.FINAL_TOUCH}Status"></div>
      ${nextBtn(ST.FINAL_TOUCH)}
    </div>`, { show() { if (window.MD_FT && window.MD_FT.ready) window.MD_FT.onShow(); } });
    add(ST.ROTO, `<div class="stage-pane" data-stage="roto">
      ${paneTitle('ROTO', 'maska jako krzywe')}
      <div id="rotoPanel" class="muted"></div>
      <div class="stage-status" id="st${ST.ROTO}Status"></div>
      ${nextBtn(ST.ROTO)}
    </div>`, { show() { if (window.MD_ROTO && window.MD_ROTO.ready) window.MD_ROTO.onShow(); } });
    add(ST.EXPORT, `<div class="stage-pane" data-stage="export">
      ${paneTitle('EXPORT')}
      <div id="e6Main">
      <label><span class="lbl-row">Źródło maski${tipBtn('md-export-source', 'Źródło maski', `Z którego etapu wziąć maskę. Rdzeń + poprawki = SAM 3.1 + poprawki pędzlem (twarda maska; nieaktualna rdzeń + poprawki liczy się przy eksporcie); MatAnyone2 / ViTMatte = ich wynik (musi być aktualny); wersja z listy = dowolna policzona wersja (także z Eksperymentów)${expRef()}; aktywna = jak dotąd (aktualny wynik finalny)`)}</span><select id="e6Source" class="form-input">
        <option value="core" title="Rdzeń SAM 3.1 + poprawki pędzlem – twarda maska 0/1; dostępne zaraz po rdzeniu">Rdzeń + poprawki</option>
        <option value="matanyone" title="Miękka krawędź MatAnyone2">MatAnyone2</option>
        <option value="videomama" title="VideoMaMa na bazie (rdzeń + poprawki albo MatAnyone2)">VideoMaMa</option>
        <option value="vitmatte" title="Baza + strefy ViTMatte">ViTMatte</option>
        <option value="ltx" title="Generatywna alfa LTX-2.5 Alpha-Gen">LTX-2.5</option>
        <option value="version" title="Wersja wybrana z listy niżej (lista policzonych wersji)">Wersja z listy${expRef()}</option>
        <option value="active" title="Aktywna wersja z aktualnym wynikiem finalnym (zachowanie sprzed 2026-10-15)">Aktywna wersja</option>
        <option value="final_touch" title="Baza + ręczne korekty Final Touch (obiekt bez korekt = sama baza)">Final Touch</option>
        <option value="roto" title="Maska z krzywych z poprawkami w klatkach kluczowych">Roto (beta)</option></select></label>
      <label id="e6RunL" style="display:none" title="Która wersja wybranego obiektu (tylko „⇪ Ten obiekt” / „⇪ Całość”; przy eksporcie wszystkich – aktywne wersje)">Wersja<select id="e6Run" class="form-input"></select></label>
      <div class="muted pp-hint" id="e6SrcInfo"></div>
      <label id="e6FtNukeL" style="display:none"><span class="lbl-row">Final Touch w Nuke'u${tipBtn('md-export-ftnuke', 'Final Touch w Nuke’u', `Jak korekty Final Touch trafiają do skryptu Nuke'a. Wpalony = alfa eksportu już z kreskami i wykończeniem. Grade jako węzły = kreski wpalone, czerń / biel / gamma, erode i blur jako węzły Grade / Dilate / Blur. + RotoPaint = także kreski pędzla jako RotoPaint (każda kreska tylko na swojej klatce). Alfa w programie się nie zmienia; kanał obiektu w multi-EXR zostaje wpalony`)}</span><select id="e6FtNuke" class="form-input" title="wpalony / Grade jako węzły / Grade + pędzel jako RotoPaint – działa przy eksporcie ze źródła Final Touch">
        <option value="bake">wpalony w alfę</option><option value="grade">Grade jako węzły (kreski wpalone)</option><option value="paint">Grade + pędzel jako RotoPaint</option></select></label>
      <div class="muted pp-hint" id="e6FtNukeWhy"></div>
      <div class="muted pp-hint">Alpha / Comp pokazują maskę tego źródła – dokładnie tak trafi do pliku.</div>
      </div>
      <div class="muted lbl-row">Pliki eksportu${tipBtn('md-export-files', 'Pliki eksportu', `Pełne klatki z wycinków: <code>mattes/&lt;obiekt&gt;/</code> (alpha: EXR albo PNG 8-bit – wg formatu) + przy EXR multi-EXR ujęcia (<code>&lt;obiekt&gt;.alpha</code>, <code>union.alpha</code>) i <code>outputs.json</code>. Każda maska jest cała, dokładnie jak w podglądzie: obiekty z przodu nie są od niej odejmowane.`)}</div>
      <div id="e6Main2">
      <div class="row"><label class="chk" title="Jeden plik EXR na klatkę z kanałami wszystkich obiektów"><input type="checkbox" id="e5Multi" checked> multi-EXR</label><label class="chk" title="Dodaj też rdzeń SAM 3.1 (twarda maska) do eksportu"><input type="checkbox" id="e5Core"> rdzeń</label><label class="chk" title="Dodaj kanał głębi"><input type="checkbox" id="e5Depth"> głębia</label></div>
      <label title="Format masek (project.json → export_format; manifest bez zmian). Auto: PNG 8-bit dla źródeł 8-bit (MP4 / PNG / JPG), EXR dla EXR. Multi-EXR tylko przy EXR">Format masek<select id="e5Format" class="form-input"><option value="auto">auto</option><option value="png">PNG 8-bit</option><option value="exr">EXR (half)</option></select></label>
      <label title="Katalog eksportu (project.json → export_dir; manifest bez zmian). Poza projektem – potwierdzenie">Katalog eksportu<input id="e5Dir" class="form-input" readonly></label>
      <div class="row"><button class="btn btn-secondary btn-sm" id="e5DirPick" title="Wybierz katalog eksportu">📁 Wybierz…</button><button class="btn btn-ghost btn-sm" id="e5DirDefault" title="Przywróć domyślny katalog &lt;work&gt;/matte_desk/export">domyślny</button><button class="btn btn-ghost btn-sm" id="e5NkOnly" title="Skrypt istniejącego eksportu (backdrop MASKI, anchory + stampy, węzły Final Touch) – do schowka albo jako plik .nk, bez ponownego zapisu EXR">⇪ Export .nk</button></div>
      <label><span class="lbl-row">Zakres eksportu${tipBtn('md-export-scope', 'Zakres eksportu', `Które klatki eksportować. „całość” wymaga wyniku na całym ujęciu – inaczej okno z listą brakujących klatek (nic nie zapisuje się z dziurami). Zakres pracy = znaczniki [ ] na osi czasu (Shift+B / Shift+N, Alt+X = całe ujęcie)`)}</span><select id="e5Scope" class="form-input" title="całość = całe ujęcie (wymaga wyniku na wszystkich klatkach); work area = tylko zakres pracy z osi czasu"><option value="all">całość (całe ujęcie)</option><option value="work_area">work area (zakres pracy)</option></select></label>
      <label class="chk" id="e5MembersL" style="display:none" title="Przy eksporcie grupy zapisz też osobno maski jej członków włączonych w palecie Obiekty (checkbox przy członku)"><input type="checkbox" id="e5Members" title="Zapisz też osobno maski włączonych członków grupy"> + osobno członkowie grupy (włączeni)</label>
      <div class="md-run-pair"><button class="btn btn-secondary" id="st5Export" title="Eksport maski wybranego obiektu albo grupy z wybranego źródła – cała, dokładnie jak w podglądzie">⇪ Eksport</button></div>
      </div>
      <div class="pane-section">
        <div class="sec-title">Biblioteka i kolejka</div>
        <div class="row"><button class="btn btn-secondary btn-sm" id="st5LibSave" title="Zapisuje nazwę, prompt, ustawienia krawędzi i miniatury">📚 Do biblioteki</button><button class="btn btn-secondary btn-sm" id="st5LibAdd" title="Utwórz obiekt z zapisanego w bibliotece (prompt + ustawienia)">📚 Z biblioteki</button></div>
        <div class="row"><button class="btn btn-secondary btn-sm" id="st5QAdd" title="Dodaje „Przelicz finalnie” tego obiektu do kolejki">🌙 Do kolejki</button><button class="btn btn-secondary btn-sm" id="st5QRun" title="Policz kolejkę zadań (np. na noc)">▶ Uruchom kolejkę</button></div>
        <label class="btn btn-secondary btn-sm file-btn" title="Wczytaj zaznaczenia z ‘Przeglądu klatek’ jako klucze">⤓ Import kresek z „Przeglądu klatek” (JSON)<input type="file" id="st5RevFile" accept=".json" style="display:none"></label>
      </div>
      <div class="stage-status" id="st${ST.EXPORT}Status"></div>
    </div>`, { show() { loadExportDir(); renderExportSource(); } });
    // the version comparison (2026-10-26): ONE block, moved into the .cmp-slot of the stage shown (mountCmp)
    { const c = el(cmpHtml()); c.style.display = 'none'; host.appendChild(c); }
    // the shared edge settings live in a hidden holder until the first pane that shows them
    const cw = $('canvasWrapper');
    if (cw) { const pal = el(edgeSettingsHtml()); cw.appendChild(pal); makeFloating(pal, cw, '.pp-head', epPos); }
    if (cw) { const lp = el(ltxPaletteHtml()); cw.appendChild(lp); makeFloating(lp, cw, '.pp-head', ltxPos); }
    if (cw) { const vp = el(vmmPaletteHtml()); cw.appendChild(vp); makeFloating(vp, cw, '.pp-head', vmmPos); }
    wireAdv(cw);
    if (cw) { const xp = el(expPaletteHtml()); cw.appendChild(xp); makeFloating(xp, cw, '.pp-head', expPos); }
    if (cw) {   // stage Export: its main controls moved (same ids / listeners) into a palette on the left (2026-10-30)
      const ep = el(`<div class="pts-palette e6-palette" id="e6Palette" style="display:none"><div class="pp-head" title="Przeciągnij, żeby przesunąć paletę (dwuklik = z powrotem w rogu)"><span class="ol-grip">⠿</span> Eksport</div></div>`);
      for (const id of ['e6Main', 'e6Main2']) { const n = $(id); if (n) ep.appendChild(n); }
      cw.appendChild(ep); makeFloating(ep, cw, '.pp-head', e6Pos);
    }
  }
  // stage MatAnyone / ViTMatte: which version is the result of the stage, is it current
  function renderStageInfo() {
    const runs = (S.info && S.info.stage_runs) || {};
    // with every loadStages (2026-12-21: VideoMaMa / LTX-2.5 wrote it only when the stage was opened, so after „Krawędź z:
    // Beauty” the panel still said „ustawione Backlit”)
    for (const [stage, el, none] of [['matanyone', 'st3MaInfo', 'Brak wyniku – „▶ Przelicz MatAnyone2”'],
      ['videomama', 'vmInfo', 'Brak wyniku – „▶ Policz VideoMaMa”'], ['ltx', 'lx6Info', 'Brak wyniku – „▶ Policz LTX-2.5”']]) {
      const st = stageState(stage), box = $(el);
      if (box) box.textContent = runs[stage] ? `Wynik etapu: ${runs[stage]} ${st.state === 'done' ? '✔ aktualny' : `↻ nieaktualny – ${st.why || 'przelicz'}`}`
        : (st.state === 'locked' ? (st.why || '') : none);
    }
    // the base selector lives at the top of the floating palette „Strefa” (user request 2026-10-16: what ViTMatte computes
    // from matters most) – moved once into its slot, ids and handlers unchanged
    const bb = $('st4BaseBox'), slot = $('zpBaseSlot');
    if (bb && slot && bb.parentNode !== slot) slot.appendChild(bb);
    const vb = $('st4Base');
    if (vb) {
      const base = (S.info && S.info.vitmatte_base) || 'matanyone';
      const bs = $('st4BaseSel'); if (bs && document.activeElement !== bs) bs.value = base;
      // user rule 2026-10-16: a base whose stage has no model (and no result) cannot be chosen
      // bug 2026-10-17: also a base whose stage has no result yet (MatAnyone / VideoMaMa not computed) is not offered
      if (bs && document.activeElement !== bs) fillMaskSelect(bs, ['core', 'matanyone', 'videomama'], { keep: base });
      const vs = stageState('vitmatte');
      const res = runs.vitmatte ? ` · wynik ViTMatte: ${runs.vitmatte} ${vs.state === 'done' ? '✔' : '↻ ' + (vs.why || '')}` : '';
      if (base === 'core') {
        const cs = stageState('cotracker');
        vb.textContent = isGroup(objByName(S.obj)) ? `Baza: ${coreLabel()}` + res
          : `Baza: rdzeń + poprawki ${cs.state === 'done' ? '✔' : '↻ najpierw „▶▶ Zastosuj poprawki”'}` + res;
      } else if (base === 'videomama') {
        const vs2 = stageState('videomama');
        vb.textContent = runs.videomama ? `Baza: ${runs.videomama} (VideoMaMa) ${vs2.state === 'done' ? '✔' : '↻ nieaktualna – ' + (vs2.why || 'najpierw przelicz VideoMaMa')}` + res
          : `Brak bazy – „▶ Policz VideoMaMa” albo inna baza`;
      } else {
        const ms = stageState('matanyone');
        vb.textContent = runs.matanyone ? `Baza: ${runs.matanyone} (MatAnyone2) ${ms.state === 'done' ? '✔' : '↻ nieaktualna – najpierw przelicz MatAnyone2'}` + res
          : `Brak bazy – „▶ Przelicz MatAnyone2” albo baza = rdzeń + poprawki`;
      }
    }
  }
  // ---- comparison of two versions (stage 4, 2026-10-15): A / B on the view, or |A − B| in red over A
  const baseName = (b) => ({ core: 'rdzeniu + poprawkach', videomama: 'VideoMaMa' }[b] || 'MatAnyone2');
  const stageOfRun = (r) => (r.stage === 'matanyone' ? 'MatAnyone2'
    : r.stage === 'vitmatte' ? `ViTMatte na ${baseName(r.base)}`
    : r.stage === 'videomama' ? `VideoMaMa na ${r.base === 'matanyone' ? 'MatAnyone2' : 'rdzeniu + poprawkach'}`
    : r.stage === 'core' ? 'Rdzeń + poprawki (baza ViTMatte)' : r.stage === 'ltx' ? 'LTX-2.5 Alpha-Gen'
    : r.stage === 'roto' ? 'Roto' : r.stage === 'experiment' ? `eksperyment z ${r.base_run || '?'}` : r.stage);
  const runLabel = (r) => `${r.run}${r.active ? ' ★' : ''} · ${r.stage === 'vitmatte' ? `ViTMatte na ${baseName(r.base)}`
    : r.stage === 'videomama' ? `VideoMaMa na ${r.base === 'matanyone' ? 'MatAnyone2' : 'rdzeniu + poprawkach'}`
    : r.stage === 'matanyone' ? 'MatAnyone2' : r.stage === 'core' ? 'Rdzeń + poprawki' : r.stage === 'ltx' ? 'LTX-2.5 Alpha-Gen'
    : r.stage === 'roto' ? 'Roto' : r.stage === 'experiment' ? `eksperyment z ${r.base_run || '?'}` : (r.edge_mode || '')}${r.picture === 'backlit' ? ' · Backlit' : ''}${r.motion_blur ? ` + motion blur ×${r.motion_blur.strength}` : ''}`;
  // one comparison block for the stages 3 / 4 / 5 / 6 / 7 (user decision 2026-10-26): the list = versions of THIS stage
  // (click = A, 🗑 only here), B = any version, grouped this stage first; A / B / D keys, the same key again = active ★
  const CMP_RUN_STAGE = () => ({ [ST.MATANYONE]: 'matanyone', [ST.VIDEOMAMA]: 'videomama', [ST.VITMATTE]: 'vitmatte', [ST.LTX]: 'ltx' });
  const CMP_STAGES = () => [ST.MATANYONE, ST.VIDEOMAMA, ST.VITMATTE, ST.EXPERIMENTS, ST.LTX];
  const CMP_NAME = () => ({ [ST.MATANYONE]: 'MatAnyone2', [ST.VIDEOMAMA]: 'VideoMaMa', [ST.VITMATTE]: 'ViTMatte', [ST.EXPERIMENTS]: 'Eksperymenty', [ST.LTX]: 'LTX-2.5' });
  const cmpStage = () => CMP_STAGES().includes(S.stage);
  // the stage a version belongs to; everything without its own stage (experiments, mask 1+2, old versions) = Eksperymenty
  const runStageNo = (r) => { const m = CMP_RUN_STAGE(); return +(Object.keys(m).find((k) => m[k] === r.stage) ?? ST.EXPERIMENTS); };
  const cmpPick = () => ((S.cmpPicks = S.cmpPicks || {})[S.stage] = (S.cmpPicks[S.stage] || {}));
  // A / B of the stage: the user's pick while it exists, else A = newest version of the stage, B = the previous one of the
  // stage, else the base of A, else the newest version of another stage
  function cmpCur() {
    const runs = (S.runs || []).slice().reverse();             // newest first
    const has = (v) => v && runs.some((r) => r.run === v);
    const own = runs.filter((r) => runStageNo(r) === S.stage);
    const p = cmpPick(), sr = (S.info && S.info.stage_runs) || {};
    const a = has(p.a) && own.some((r) => r.run === p.a) ? p.a : (own[0] || {}).run || '';
    const ra = runs.find((r) => r.run === a) || {};
    const baseOfA = ra.base_run || ra.applied_from || ra.ltx_mask_run || (ra.base && sr[ra.base]) || '';
    const b = has(p.b) && p.b !== a ? p.b
      : ((own.find((r) => r.run !== a) || {}).run || (has(baseOfA) && baseOfA !== a ? baseOfA : '') || (runs.find((r) => r.run !== a) || {}).run || '');
    return { runs, own, a, b };
  }
  function mountCmp(entered) {
    const c = $('stCmp'); if (!c) return;
    const pane = PANES[S.stage] && PANES[S.stage].el, slot = pane && pane.querySelector('.cmp-slot');
    if (!cmpStage() || !slot) { c.style.display = 'none'; if (entered) { S.cmpDiff = null; if (S.viewRun) showRun(null); } return; }
    if (c.parentNode !== slot) slot.appendChild(c);
    c.style.display = '';
    if (entered) S.cmpDiff = null;
    renderCmp();
    const st = S.stage, ob = S.obj;
    loadRuns().then(() => {   // entering the stage: its newest version (A) goes onto the view once the versions are known
      if (!entered || S.stage !== st || S.obj !== ob) return;
      // a fresh „👁 Podgląd klatek” of the stage stays on the view instead (user request 2026-10-26)
      const { a } = cmpCur();
      if (a && !cmpFreshPv()) { S.cmpMode = 'a'; showRun(a); } else if (S.viewRun) showRun(null);
      renderCmp();
    }).catch(() => {});
  }
  function renderCmp() {
    const box = $('stCmp'); if (!box || !cmpStage()) return;
    const { runs, own, a, b } = cmpCur();
    const nm = CMP_NAME();
    const lbl = (v) => { const r = runs.find((x) => x.run === v); return r ? runLabel(r) : '–'; };
    $('cmpNameA').textContent = a ? lbl(a) : `brak wersji ${nm[S.stage] || ''}`;
    $('cmpNameB').textContent = b ? lbl(b) : '–';
    // B: this stage first, then the other stages in the bar's order (no 🗑 here)
    const groups = [S.stage, ...CMP_STAGES().filter((n) => n !== S.stage)].map((n) => {
      const rs = runs.filter((r) => runStageNo(r) === n); if (!rs.length) return '';
      return `<optgroup label="${esc(`${nm[n]}${n === S.stage ? ' (ten silnik)' : ''}`)}">${rs.map((r) => `<option value="${esc(r.run)}">${r.run === b ? '● ' : ''}${esc(runLabel(r))}</option>`).join('')}</optgroup>`;
    }).join('');
    // the name stands in the field's header only: the chooser keeps a fixed caption, the current B marked ● inside
    const sel = $('cmpB'); sel.innerHTML = `<option value="" disabled hidden>zmień wersję B ▾</option>${groups}`; sel.value = '';
    // which mask the view shows: the filled field (A orange, B blue); the difference marks both
    // the comparison is an explicit state (S.cmpMode, 2026-10-26): A is often the active version ★ itself, so "the view
    // shows A" and "no comparison" looked the same and the second A did nothing
    const shown = S.viewRun || S.activeRun;
    const on = S.cmpDiff ? 'diff' : S.viewRun ? (S.cmpMode || (S.viewRun === a ? 'a' : S.viewRun === b ? 'b' : '')) : '';
    $('cmpFieldA').classList.toggle('on', on === 'a' || on === 'diff');
    $('cmpFieldB').classList.toggle('on', on === 'b' || on === 'diff');
    $('cmpDiff').classList.toggle('on', on === 'diff');
    $('cmpShowA').disabled = !a; $('cmpShowB').disabled = !b; $('cmpDiff').disabled = !a || !b || a === b;
    $('cmpRunsTitle').textContent = `Wersje ${nm[S.stage]} (klik = A, 🗑 = usuń)`;
    // delete (2026-10-25): a version the object still uses (active, a stage's current result, base of another version)
    // cannot go – the server also checks every other reference before deleting it for good
    const sr = (S.info && S.info.stage_runs) || {};
    const why = (r) => [r.run === S.activeRun ? T('aktywna') : '',
      Object.entries(sr).some(([k, v]) => v === r.run && k !== 'active') ? T('wynik etapu') : '',
      runs.some((x) => x.run !== r.run && (x.base_run === r.run || x.applied_from === r.run || x.ltx_mask_run === r.run)) ? T('baza innej wersji') : '']
      .filter(Boolean).join(', ');
    const lb = $('cmpRuns');
    lb.innerHTML = own.length ? own.map((r) => { const w = why(r); const isA = r.run === a, act = r.run === S.activeRun;
      return `<div class="row-item cmp-run ${isA ? 'cur' : ''}" data-a-run="${esc(r.run)}" title="${esc(isA ? `${r.run} jest w polu A` : `Klik = ${r.run} do pola A i na podgląd`)}">
        <span class="cmp-run-txt"><span class="cmp-run-name">${esc(runLabel(r))}</span>${w ? `<span class="cmp-run-why">${esc(w)}</span>` : ''}</span>
        ${act ? '' : `<button type="button" class="btn btn-ghost btn-xs cmp-run-act" data-act-run="${esc(r.run)}" title="${esc(`Ustaw ${r.run} jako aktywną wersję (★) – eksport i obiekty zależne`)}">★</button>`}
        <button type="button" class="btn btn-ghost btn-xs cmp-run-del" data-del-run="${esc(r.run)}" ${w ? 'disabled' : ''} title="${esc(w ? `Wersja ${r.run} jest w użyciu (${w}) – nie można jej usunąć` : `Usuń wersję ${r.run} z dysku na stałe – pokażę rozmiar i zapytam przed usunięciem`)}">🗑</button></div>`; }).join('')
      : `brak wersji – policz ${nm[S.stage]}`;
    lb.querySelectorAll('button[data-del-run]').forEach((bt) => bt.addEventListener('click', (e) => { e.stopPropagation(); run('cmpRuns', () => cmpDelete(bt.dataset.delRun)); }));
    lb.querySelectorAll('button[data-act-run]').forEach((bt) => bt.addEventListener('click', (e) => {
      e.stopPropagation();
      run('cmpRuns', async () => {
        const r = await api('PUT', `/api/object/${S.obj}/active_run`, { run: bt.dataset.actRun });
        clearOverlays(); await refreshList(S.obj); await loadStages(); await loadRuns();
        status(`Aktywna wersja: ${r.active_run}${r.dependents_to_recompute.length ? ` · do przeliczenia: ${r.dependents_to_recompute.join(', ')}` : ''}`, 'ok');
        loadQA();
      });
    }));
    lb.querySelectorAll('.cmp-run[data-a-run]').forEach((row) => row.addEventListener('click', () => {
      cmpPick().a = row.dataset.aRun; cmpShow(S.cmpDiff ? 'diff' : 'a');
    }));
    $('cmpInfo').textContent = S.cmpDiff ? `Różnica |A − B| (czerwone, ×3): ${S.cmpDiff.a} − ${S.cmpDiff.b}`
      : on ? `Na podglądzie: ${on.toUpperCase()} – ${shown} (aktywna ★: ${S.activeRun || '–'})`
      : S.viewRun ? `Na podglądzie: ${S.viewRun}`
      : cmpFreshPv() ? 'Porównanie wyłączone – na podglądzie: podgląd klatek etapu (poza jego klatkami wynik etapu)'
      : `Na podglądzie: aktywna wersja ★ ${S.activeRun || '–'}`;
  }
  // a „👁 Podgląd klatek” of this stage newer than its result: what the view shows when the comparison is off
  function cmpFreshPv() { const st = spvStage(); return !!(st && spvOf(st) && spvWanted(st)); }
  // end of the comparison: the stage's own view again (its fresh preview on the preview frames, else its result)
  function cmpOff() { S.cmpDiff = null; S.cmpMode = null; showRun(null); renderCmp(); V().render(); }
  async function cmpDelete(run) {
    if (!run || !S.obj) return;
    const d = await api('DELETE', `/api/object/${S.obj}/runs/${run}?dry=1`);
    if (d.refs && d.refs.length) { status(`Wersja ${run} jest w użyciu – nie usuwam (${d.refs.slice(0, 3).join('; ')})`, 'warn'); return; }
    if (!(await window.UI.confirmDelete({ title: `Usunąć wersję ${run}?`, ok: 'Usuń wersję na stałe', size: d.bytes,
      what: `Wersja ${esc(run)} obiektu „${esc(S.obj)}”: ${esc(d.files)} plików, ${esc(window.UI.bytes(d.bytes))}. Jej numer nie zostanie użyty ponownie.` }))) return;
    const r = await api('DELETE', `/api/object/${S.obj}/runs/${run}`);
    if (S.cmpDiff && (S.cmpDiff.a === run || S.cmpDiff.b === run)) S.cmpDiff = null;
    if (S.viewRun === run) showRun(null);
    await loadRuns(); renderCmp(); V().render();
    status(`Wersja ${run} usunięta z dysku (zwolniono ${window.UI.bytes(r.freed_bytes)})`, 'ok');
  }
  function cmpShow(which) {
    if (!cmpStage()) return;
    const { a, b } = cmpCur();
    if (which === 'diff') { if (!a || !b || a === b) return; S.cmpDiff = { a, b }; showRun(a); }
    else { const v = which === 'a' ? a : b; if (!v) return; S.cmpDiff = null; showRun(v); }
    S.cmpMode = which;
    renderCmp(); V().render();
  }
  // keys A / B / D: show that field; the same key again = end of the comparison (the stage preview / result again)
  function cmpKey(which) {
    if (!cmpStage()) return false;
    const { a, b } = cmpCur();
    const showing = S.cmpDiff ? 'diff' : S.viewRun ? S.cmpMode : null;
    if (showing === which) {
      cmpOff();
      toast(cmpFreshPv() ? 'Porównanie wyłączone – podgląd klatek etapu' : `Porównanie wyłączone – aktywna wersja ★ ${S.activeRun || ''}`);
      return true;
    }
    cmpShow(which);
    toast(which === 'diff' ? `Różnica |A − B|: ${a} − ${b}` : `${which.toUpperCase()}: ${which === 'a' ? a : b}`);
    return true;
  }
  function cmpHtml() {
    return `<div class="pane-section cmp" id="stCmp">
      <div class="sec-title">Porównanie wersji${tipBtn('md-cmp', 'Porównanie wersji', `Porównanie dwóch wersji na podglądzie (widok Alpha / Comp): A, B albo różnica |A − B| (czerwona, ×3). Klawisze A / B / D; ten sam klawisz drugi raz = koniec porównania (podgląd klatek etapu albo wynik etapu)`)}</div>
      <div class="cmp-fields">
        <div class="cmp-field cmp-a" id="cmpFieldA"><button type="button" class="cmp-head" id="cmpShowA" title="Pokaż wersję A (klawisz A; drugie A = koniec porównania). Wersję A wybierasz kliknięciem na liście wersji etapu niżej"><b>A</b><span id="cmpNameA">–</span></button>
          <div class="cmp-sub">wersja z listy etapu niżej</div></div>
        <div class="cmp-field cmp-b" id="cmpFieldB"><button type="button" class="cmp-head" id="cmpShowB" title="Pokaż wersję B (klawisz B; drugie B = koniec porównania)"><b>B</b><span id="cmpNameB">–</span></button>
          <select id="cmpB" class="form-input" title="Wersja B: dowolna wersja obiektu – najpierw ten etap, niżej pozostałe"></select></div>
      </div>
      <div class="row"><button type="button" class="btn btn-secondary btn-sm cmp-diff" id="cmpDiff" title="Różnica |A − B| na czerwono (×3, żeby słabe różnice półprzezroczystości były widoczne) na wersji A (klawisz D)">Różnica (D)</button>
        <button type="button" class="btn btn-ghost btn-sm" id="cmpOff" title="Koniec porównania – podgląd klatek etapu (jeśli świeży), poza nim wynik etapu">★ Aktywna</button></div>
      <details class="cmp-runs" open><summary id="cmpRunsTitle" title="Wersje tylko tego etapu; klik = do pola A; ★ = ustaw jako aktywną; 🗑 = usuń z dysku na stałe po pokazaniu rozmiaru. Wersji w użyciu (aktywnej, wyniku etapu, bazy innej wersji) nie da się usunąć">Wersje etapu</summary>
        <div id="cmpRuns" class="muted"></div></details>
      <div class="muted" id="cmpInfo"></div>
    </div>`;
  }
  // export source (2026-10-15): default = the highest current result of the selected object; "version" = the list of versions
  function renderExportSource() {
    const sel = $('e6Source'); if (!sel || !S.info) return;
    const avail = {
      core: stageState('core').state === 'done',
      matanyone: stageState('matanyone').state === 'done',
      videomama: stageState('videomama').state === 'done',
      vitmatte: stageState('vitmatte').state === 'done',
      ltx: stageState('ltx').state === 'done',
      version: !!(S.runs && S.runs.length) || !!(S.info.has && S.info.has.final),
      active: stageState('final').state === 'done',
      final_touch: stageState('final_touch').state === 'done',
      roto: !!(S.info.stage_runs || {}).roto && (stageState('roto').state === 'done' || !!(window.MD_ROTO && window.MD_ROTO.ready && window.MD_ROTO.unsavedOnly())),
    };
    // the shared mask chooser (same names / order as every stage); export needs CURRENT stage results (avail)
    const none = ` ${T('– brak wyniku')}`;
    const grp = isGroup(objByName(S.obj)) ? S.obj : null;
    if (grp) {
      // user request 2026-11-30: with a group selected only ITS masks, each named after the group – the whole-group
      // results of stages 3–7 („całość grupy”) and the composition of its members; nothing without a result
      const cur = sel.value;
      const opt = (v, label) => `<option value="${esc(v)}">🔗 ${esc(grp)} – ${esc(T(label))}</option>`;
      const html = maskSources().filter((m) => avail[m.k]).map((m) => (m.k === 'core' ? opt('core', 'złożenie członków (Do grupy z:)')
        : opt(m.k, `${m.label}${m.run ? ` · ${m.run}` : ''} – całość grupy`))).join('')
        + (avail.version ? opt('version', `wersja z listy${expRef()}`) : '')
        + (avail.active ? opt('active', 'aktywna wersja') : '')
        + (avail.final_touch ? opt('final_touch', `Final Touch`) : '') + (avail.roto ? opt('roto', 'Roto (beta)') : '');
      if (sel.dataset.html !== html) { sel.innerHTML = html; sel.dataset.html = html; }
      if ([...sel.options].some((o) => o.value === cur)) sel.value = cur;
    } else {
      const extra = `<option value="version"${avail.version ? '' : ' disabled'}>${esc(T(`Wersja z listy${expRef()}`))}${avail.version ? '' : esc(none)}</option>`
        + `<option value="active"${avail.active ? '' : ' disabled'}>${esc(T('Aktywna wersja'))}${avail.active ? '' : esc(none)}</option>`
        + `<option value="final_touch"${avail.final_touch ? '' : ' disabled'}>${esc(T('Final Touch'))}${avail.final_touch ? '' : esc(none)}</option>`
        + `<option value="roto"${avail.roto ? '' : ' disabled'}>Roto (beta)${avail.roto ? '' : esc(none)}</option>`;
      fillMaskSelect(sel, ['core', 'matanyone', 'videomama', 'vitmatte', 'ltx'], { avail: (k) => avail[k], extra });
    }
    // DECYZJA (PLAN_FINAL_TOUCH.md): an object with hand corrections exports base + corrections by default
    const hasFt = !!(S.info.final_touch && (S.info.final_touch.frames || []).length);
    const gMask = grp ? ((objByName(grp) || {}).group_info || {}).mask : null;   // the group's picked mask (2026-11-30)
    if (!S.exportSourceUser && gMask && avail[gMask]) sel.value = gMask;
    else if (!S.exportSourceUser || !avail[sel.value]) sel.value = (avail.roto ? 'roto' : hasFt && avail.final_touch ? 'final_touch' : null)
      || ['vitmatte', 'videomama', 'matanyone', 'active', 'core'].find((k) => avail[k]) || 'core';
    const runSel = $('e6Run');
    $('e6RunL').style.display = sel.value === 'version' ? '' : 'none';
    if (sel.value === 'version') {
      const cur = runSel.value;
      runSel.innerHTML = (S.runs || []).slice().reverse().map((r) => `<option value="${r.run}" title="${esc(r.edge_mode || '')} · QA ${r.gate_ok == null ? '–' : (r.gate_ok ? 'OK' : 'flagi')}">${r.run}${r.active ? ' ★' : ''} · ${esc(r.edge_mode || '')}${r.stage ? ` · ${esc(r.stage)}` : ''}</option>`).join('');
      if (cur && [...runSel.options].some((o) => o.value === cur)) runSel.value = cur;
      if (!S.runs) loadRuns().then(() => renderExportSource()).catch(() => {});
    }
    const runs = S.info.stage_runs || {};
    $('e6SrcInfo').textContent = { core: `Rdzeń + poprawki ${S.info.has && S.info.has.core_fix ? (stageState('cotracker').state === 'done' ? '(aktualna)' : '(nieaktualna – policzy się przy eksporcie)') : '(policzy się przy eksporcie)'}`,
      matanyone: runs.matanyone ? `Wersja ${runs.matanyone}` : '', vitmatte: runs.vitmatte ? `Wersja ${runs.vitmatte}` : '',
      ltx: runs.ltx ? `Wersja ${runs.ltx} (LTX-2.5)` : '', videomama: runs.videomama ? `Wersja ${runs.videomama} (VideoMaMa)` : '',
      version: 'Przy eksporcie wszystkich obiektów: aktywne wersje', active: runs.active ? `Wersja ${runs.active}` : '',
      final_touch: S.info.final_touch ? `Baza + korekty w ${(S.info.final_touch.frames || []).length} klatkach (bazę wybierasz w ${STN(ST.FINAL_TOUCH)})` : '',
      roto: runs.roto ? (stageState('roto').state === 'done' ? `Wersja ${runs.roto} (krzywe)` : 'Krzywe z ostatnimi poprawkami – zapiszą się przy eksporcie') : '' }[sel.value] || '';
    if (grp) {   // whose mask it is (user request 2026-11-30): the group's own result vs its members' composition
      const memb = ((objByName(grp) || {}).members || []).join(', ');
      $('e6SrcInfo').textContent = sel.value === 'core'
        ? `Grupa „${grp}” = złożenie członków (${memb}) – każdy ze swojego źródła „Do grupy z:”, sklejone szwem; eksport = jedna warstwa`
        : `Wynik całej grupy „${grp}” (jedna maska z członków ${memb}) – ${$('e6SrcInfo').textContent}; eksport = jedna warstwa`;
    }
    renderFtNuke();
  }
  // „Final Touch w Nuke'u” (engine/ft_nuke, 2026-11-16): per object, shown with the source Final Touch
  async function renderFtNuke() {
    const l = $('e6FtNukeL'); if (!l) return;
    const on = $('e6Source').value === 'final_touch' && !!S.obj;
    l.style.display = on ? '' : 'none'; $('e6FtNukeWhy').textContent = '';
    if (!on) return;
    let d; try { d = await api('GET', `/api/object/${S.obj}/final_touch`); } catch (e) { return; }
    const nk = d.nuke || { mode: 'bake', available: true, why: '' };
    const sel = $('e6FtNuke');
    sel.querySelectorAll('option').forEach((o) => { o.disabled = o.value !== 'bake' && !nk.available; });
    sel.value = nk.available ? nk.mode : 'bake';
    const n = Object.keys(d.frames || {}).length;
    $('e6FtNukeWhy').textContent = !nk.available ? `Tylko wpalony: ${nk.why}`
      : nk.mode === 'paint' && !n ? 'Brak kresek – RotoPaint pusty, w skrypcie same węzły Grade.'
      : nk.mode === 'paint' ? "Kreski w Nuke'u ≈ aplikacja (średnio < 1 % alfy; różnice na końcach kresek i tam, gdzie kreski się nakładają)."
      : nk.mode === 'grade' && +((d.finish || {}).erode_px || 0) ? "Erode w Nuke'u = Dilate (kwadrat zamiast koła) – w narożnikach drobne różnice." : '';
  }
  const exportBody = (single) => {
    const src = $('e6Source') ? $('e6Source').value : 'active';
    return { source: src, ...(src === 'version' && single && $('e6Run').value ? { run: $('e6Run').value } : {}) };
  };
  async function loadExportDir() {
    try { const d = await api('GET', '/api/project/export_dir'); const el = $('e5Dir'); if (el) { el.value = d.path; el.title = d.is_default ? 'domyślny' : (d.outside_work ? 'poza projektem' : ''); } } catch (e) { /* no project */ }
    try { showExportFormat(await api('GET', '/api/project/export_format')); } catch (e) { /* no project */ }
  }
  function showExportFormat(d) {
    // export_format from project.json; the "auto" option shows what it resolves to for this source (8-bit -> PNG, EXR -> EXR)
    const sel = $('e5Format'); if (!sel) return;
    const name = (f) => (f === 'png' ? 'PNG 8-bit' : 'EXR');
    sel.options[0].textContent = `auto (→ ${name(d.auto_resolves_to)}, źródło ${d.bit_depth}-bit)`;
    sel.value = d.format;
    const multi = $('e5Multi'); if (multi) { multi.disabled = d.resolved !== 'exr'; multi.parentElement.title = d.resolved === 'exr' ? '' : 'multi-EXR tylko przy formacie EXR'; }
  }

  // ------------------------------------------------------------------------------------------------ actions
  // 409 of the work area (engine/workarea.py): missing frame intervals per object / no key inside the work area
  function rangeErrorDialog(e, retry) {
    const d = e && e.detail;
    if (!d || typeof d !== 'object' || !['range_missing', 'no_key_in_range'].includes(d.code)) return false;
    const iv = (l) => l.map(([a, b]) => (a === b ? `F${a}` : `F${a}–${b}`)).join(', ');
    let html;
    if (d.code === 'no_key_in_range' && d.suggest && window.MD_WA) {
      // the work area is one per shot (often set for another object): offer it extended to the object's nearest key
      const [a, b] = d.suggest;
      V().uiDialog({ title: 'Brak klucza w zakresie pracy', tone: 'warn', ok: `Rozszerz zakres do F${a}–${b}`, cancel: 'Zostaw',
        html: `${esc(d.detail)}<br><br>Zakres pracy jest wspólny dla wszystkich obiektów: <b>F${d.range[0]}–${d.range[1]}</b> (znaczniki [ ] na osi czasu, Alt+X = całe ujęcie).` })
        .then(async (yes) => { if (yes) { await window.MD_WA.set([a, b]); if (retry) retry(); } });
      return true;
    }
    if (d.code === 'no_key_in_range') {
      html = `${esc(d.detail)}<br><br>Zakres pracy: <b>F${d.range[0]}–${d.range[1]}</b> (znaczniki [ ] na osi czasu, Alt+X = całe ujęcie).`;
    } else {
      html = `<b>${esc(d.what)}</b> nie jest policzony na ${esc(d.scope)}. Brakujące klatki:<ul>` +
        Object.entries(d.missing || {}).map(([n, l]) => `<li><b>${esc(n)}</b>: ${esc(iv(l))}</li>`).join('') + '</ul>' +
        (d.what === 'Rdzeń' ? 'Policz rdzeń w tych klatkach: „▶▶ Przelicz nieaktualne” z zakresem pracy obejmującym je (Alt+X = całe ujęcie).'
                            : 'Przelicz finalnie w tych klatkach (zakres pracy obejmujący je, Alt+X = całe ujęcie) albo wyeksportuj tylko „work area”. Nic nie zostało zapisane.');
    }
    V().uiDialog({ title: d.code === 'no_key_in_range' ? 'Brak klucza w zakresie pracy' : 'Brakujące klatki', tone: 'warn', html });
    return true;
  }
  // stage LTX Alpha-Gen (2026-10-16): settings (object field `ltx`), models, the stage result
  async function loadLtx() {
    if (!S.obj || !$('lx6Guide')) return;
    const d = await api('GET', `/api/object/${S.obj}/ltx`);
    S.ltx = d;
    const s = d.settings;
    $('lx6Guide').value = s.guide; $('lx6Combine').value = s.combine; $('lx6Mask').value = s.mask_source || 'core';
    for (const [id, v] of [['lx6Region', s.region_px], ['lx6Soft', s.region_soft_px], ['lx6Erode', s.core_erode_px], ['lx6Feather', s.feather_px ?? 0]]) { $(id).value = v; $(`${id}S`).value = v; }
    S.ltxPv = null;
    document.querySelectorAll('.lx-band-only').forEach((e) => { e.style.display = s.combine === 'band' ? '' : 'none'; });
    if (s.combine === 'band') {
      await fillBandSources('lx');
      if (window.MD_BANDPTS && window.MD_BANDPTS.ready) { window.MD_BANDPTS.dirty(); window.MD_BANDPTS.onFrame(); }
    }
    for (const [id, v] of [['lx6Side', s.max_side], ['lx6Frames', s.max_frames]]) {
      const sel = $(id);
      if (![...sel.options].some((o) => +o.value === +v)) sel.appendChild(el(`<option value="${v}">${v}</option>`));
      sel.value = String(v);
    }
    const miss = d.missing_models || [];
    $('lx6Models').innerHTML = miss.length
      ? `<span class="err">Brak modeli LTX-2.5: ${miss.map(esc).join(', ')} (${d.missing_gb} GB)</span> – Doktor → „Zainstaluj LTX-2.5” (wymaga logowania do Hugging Face i akceptacji licencji LTX-2.x)`
      : (d.missing_nodes === null ? 'Modele LTX-2.5: OK · ComfyUI nie odpowiada (węzły nie sprawdzone)'
        : (d.missing_nodes.length ? `<span class="err">Comfy bez węzłów: ${d.missing_nodes.map(esc).join(', ')}</span>` : 'Modele LTX-2.5 i węzły Comfy: OK'));
    renderStageInfo();
  }
  async function ltxSetting(body) {
    if (!S.obj) return;
    await api('PUT', `/api/object/${S.obj}/ltx`, body);
    await loadStages(); await reloadBandPalettes();
  }

  async function run(btnId, fn) {
    const b = $(btnId); if (b) b.disabled = true;
    try { await fn(); } catch (e) {
      if (e.cancelled) { status(e.message, 'warn'); return; }     // the user's own „Anuluj” is no error
      status(`Błąd: ${e.message}`, 'err'); if (!rangeErrorDialog(e, () => run(btnId, fn))) toast(`Błąd: ${e.message}`, 5000); }
    finally { if (b) b.disabled = false; loadStages().catch(() => {}); }
  }
  const curPts = () => { const pts = S.points[kp(V().currentFrame)] || []; return { positive: pts.filter((p) => p[2] > 0).map((p) => [p[0], p[1]]), negative: pts.filter((p) => p[2] < 0).map((p) => [p[0], p[1]]) }; };

  async function chooseCandidate(i) {   // Z10: candidate i -> automatic key in the detect frame
    if (!S.cands || !S.obj) return;
    const f = S.cands.f;
    await api('POST', `/api/object/${S.obj}/choose`, { frame: f, candidate: i });
    S.cands = null;
    invalidateFrame(f);
    status(`Klucz startowy (kandydat #${i}) zapisany w klatce ${f}.`, 'ok');
    await loadKeys(); await loadStages();
    toast(`Klucz z kandydata zapisany – „▶▶ Przelicz nieaktualne” policzy maskę w każdej klatce`, 5000);
  }
  function candAt(e) {   // index of the candidate box under the cursor (smallest box wins), -1 = none
    const v = V(); const img = v.getCurrentImage(); const ps = plateSize();
    if (!S.cands || !img || !ps || S.cands.f !== v.currentFrame) return -1;
    const r = v.canvas.getBoundingClientRect(); const k = img.width / ps[0];
    const x = (e.clientX - r.left - v.panX) / v.zoom / k, y = (e.clientY - r.top - v.panY) / v.zoom / k;
    let best = -1, area = Infinity;
    S.cands.boxes.forEach((b, i) => { if (x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]) { const a = (b[2] - b[0]) * (b[3] - b[1]); if (a < area) { area = a; best = i; } } });
    return best;
  }
  function drawCandidates(ctx, img, k, f) {
    if (!S.cands || S.cands.f !== f || S.stage !== ST.SAM3) return;
    const v = V();
    const hov = S.cands.hover;
    if (hov != null) {
      const ov = loadOverlay(`${S.obj}_cand${hov}_${f}`, `/api/object/${S.obj}/frame/${f}?view=cand&cand=${hov}`);
      if (ov && ov !== 'missing') { const pa = ctx.globalAlpha; ctx.globalAlpha = 0.55; ctx.drawImage(tintCanvas(ov, [255, 200, 40], `${S.obj}_cand${hov}_${f}`), 0, 0, img.width, img.height); ctx.globalAlpha = pa; }
    }
    ctx.lineWidth = 2 / v.zoom; ctx.font = `${13 / v.zoom}px "IBM Plex Sans", sans-serif`; ctx.textBaseline = 'top';
    S.cands.boxes.forEach((b, i) => {
      const hot = i === hov;
      ctx.strokeStyle = hot ? '#fde047' : 'rgba(200,200,204,0.85)'; ctx.setLineDash(hot ? [] : [6 / v.zoom, 4 / v.zoom]);
      ctx.strokeRect(b[0] * k, b[1] * k, (b[2] - b[0]) * k, (b[3] - b[1]) * k);
      ctx.setLineDash([]);
      const label = `#${i}`; const tw = ctx.measureText(label).width + 8 / v.zoom;
      ctx.fillStyle = hot ? '#fde047' : 'rgba(200,200,204,0.85)'; ctx.fillRect(b[0] * k, b[1] * k - 17 / v.zoom, tw, 17 / v.zoom);
      ctx.fillStyle = '#2a2a2e'; ctx.fillText(label, b[0] * k + 4 / v.zoom, b[1] * k - 15 / v.zoom);
    });
  }
  function wire() {
    // object selector (stage bar)
    $('objSelect').addEventListener('change', (e) => selectObject(e.target.value));
    $('objNewBtn').addEventListener('click', () => newObjectDialog());
    $('st1Create').addEventListener('click', () => newObjectDialog());
    $('st1Delete').addEventListener('click', () => { if (S.obj) deleteObjectDialog(S.obj); });
    $('objDelBtn').addEventListener('click', () => { if (S.obj) deleteObjectDialog(S.obj); });
    // prompt field (palette): saved on blur WITHOUT reloading the object (that dropped unsaved points); typing marks the
    // frame „nieprzeliczona”; Enter = save + „▶ Przelicz klatkę” (bug 2026-10-15: Enter only saved, nothing recomputed)
    $('st1Prompt').addEventListener('change', async (e) => {
      if (!S.obj) return;
      const pr = e.target.value.trim();
      try {
        await api('PUT', `/api/object/${S.obj}/settings`, { prompts: pr ? [pr] : [] });
        const me = (S.objects || []).find((o) => o.name === S.obj); if (me) me.detect = { ...(me.detect || {}), prompts: pr ? [pr] : [] };
        status(`Prompt zapisany${pr ? ` („${pr}”)` : ' (pusty)'} – „▶ Przelicz klatkę” (Enter) liczy klatkę z nowym promptem.`, 'ok');
      } catch (er) { status(`Prompt NIE zapisany: ${er.message}`, 'err'); }
    });
    $('st1Prompt').addEventListener('input', () => { if (S.obj && V()) { S.pointsDirty[V().currentFrame] = true; updatePointsBox(); } });
    $('st1Prompt').addEventListener('keydown', (e) => {
      if (e.key !== 'Enter') return;
      e.preventDefault(); e.stopPropagation();
      if (S.obj && V()) computePoints(V().currentFrame);   // the request carries the field; the server saves it too
    });
    $('st1CropsBox').addEventListener('toggle', () => { S.showCrops = $('st1CropsBox').open; renderCrops(); V().render(); });
    $('st2Crops').addEventListener('click', () => run('st2Crops', async () => {
      const d = await api('POST', `/api/object/${S.obj}/crops`);
      S.crops = d.segments; renderCrops(); V().render();
      const fl = Object.entries(d.flags || {});
      status(`Odcinków: ${d.segments.length}` + (fl.length ? `\nFlagi: ${fl.map(([k, v]) => `${k}: ${v}`).join('\n')}` : ''), 'ok');
      await loadStages();
      S.showCrops = true; V().render();
    }));
    const bdk = $('btnDelKey'); if (bdk) bdk.addEventListener('click', () => run('btnDelKey', () => deleteStageKey(V().currentFrame)));   // Z6: playback bar, key of the stage
    // no interval-engine choice in stage 1 (user decision 2026-10-16): CoTracker3 is stage 2; the API (/interval_engine) stays for agents

    // stage 4
    const setting = (body) => api('PUT', `/api/object/${S.obj}/settings`, body).then(() => {
      status('Ustawienie zmienione – „Przelicz finalnie” zrobi nową wersję', 'ok'); loadStages();
      if (Object.keys(body).some((k) => BAND_SLIDER_KEYS3.includes(k))) reloadBandPalettes().catch(() => {});   // the shared band: stages 4 / 7 too
    }).catch((e) => status(`Błąd: ${e.message}`, 'err'));
    $('st4Edge').addEventListener('change', (e) => run('st4Final', async () => {
      await api('PUT', `/api/object/${S.obj}/edge_mode`, { mode: e.target.value }); await loadEdge();
      status('Tryb krawędzi zmieniony – „Przelicz finalnie” zrobi nową wersję (A/B)', 'ok');
    }));
    const epvLive = () => { clearTimeout(S.epvTimer); S.epvTimer = setTimeout(() => { S.epvParams = edgePvParams(); V().render(); }, 250); };
    $('ePv').addEventListener('change', () => { S.edgePv = $('ePv').checked; S.epvParams = edgePvParams(); renderEdgePalette(); V().render(); });
    $('ePvAlpha').addEventListener('change', (e) => { edgePvSet('alpha', e.target.checked); V().render(); });
    $('epStagePv').addEventListener('click', () => stagePreview('matanyone', 'epStagePv'));
    $('vmStagePv').addEventListener('click', () => stagePreview('videomama', 'vmStagePv'));
    $('epCompute').addEventListener('click', () => {
      // stage 3: MatAnyone2 itself (UI v4: the panel's duplicate „▶ Przelicz MatAnyone2” is gone); stage 6: „Przelicz finalnie”
      const ma = S.stage === ST.MATANYONE;
      const locked = ma ? (!S.obj || stageState('matanyone').state === 'locked') : (!$('st4Final') || $('st4Final').disabled);
      if (locked) { toast(stageState(ma ? 'matanyone' : 'final').why || 'Teraz niedostępne – zobacz panel etapu', 5000); return; }   // never a silent click
      if (ma) runMatAnyone(); else $('st4Final').click();
    });
    // slider = shortcut, number field = the value (any, typed for experiments – user request 2026-10-16)
    // px sliders: moving one switches a legacy object (×scale / shift) to the px mode – scale 1, no shift, both px saved
    const pxSave = () => {
      const out = Math.max(0, +$('o4OutV').value || 0), inn = Math.max(0, +$('o4InV').value || 0);
      const o = S.objects.find((x) => x.name === S.obj); if (o) { o.band_out_px = out; o.band_in_px = inn; }   // the live scale's reference
      return setting({ band_out_px: out, band_in_px: inn });
    };
    // band preview while a slider is held (user request 2026-10-17): with the preview switched off, grabbing an edge
    // slider shows the band until it is released; then the preview is back to what was set (on / off)
    const pvHold = (key, ids) => ids.forEach((id) => {
      const e = $(id); if (!e) return;
      const on = () => { S.pvDrag = key; clearTimeout(S.pvDragT); V() && V().render(); };
      const off = () => { clearTimeout(S.pvDragT); S.pvDragT = setTimeout(() => { if (S.pvDrag === key && !S.pvHeld) { S.pvDrag = null; V() && V().render(); } }, 500); };
      e.addEventListener('pointerdown', () => { S.pvHeld = true; on(); });
      e.addEventListener('input', () => { on(); off(); });
      e.addEventListener('change', off);
    });
    window.addEventListener('pointerup', () => { if (S.pvHeld) { S.pvHeld = false; clearTimeout(S.pvDragT); S.pvDragT = setTimeout(() => { S.pvDrag = null; V() && V().render(); }, 250); } });
    pvHold('edge', ['o4Out', 'o4In', 'o4OutV', 'o4InV']);
    pvHold('vmm', ['vmReachS', 'vmReach', 'vmInsetS', 'vmInset', 'vmFeatherS', 'vmFeather', 'vmOuterFeatherS', 'vmOuterFeather']);
    pvHold('ltx', ['lx6RegionS', 'lx6Region', 'lx6SoftS', 'lx6Soft', 'lx6ErodeS', 'lx6Erode', 'lx6FeatherS', 'lx6Feather']);
    for (const id of ['o4Out', 'o4In']) {
      $(id).addEventListener('input', () => { $(`${id}V`).value = $(id).value; epvLive(); });
      $(id).addEventListener('change', pxSave);
      $(`${id}V`).addEventListener('input', () => { $(id).value = $(`${id}V`).value; epvLive(); });
      $(`${id}V`).addEventListener('change', () => { const v = $(`${id}V`).value; if (v !== '' && isFinite(+v) && +v >= 0) pxSave(); });
    }
    {   // outer edge feather (one band system, 2026-10-22): from the outer band edge into the core
      const ofSave = () => { const v = +$('o4OutFeatherV').value; if (isFinite(v) && v >= 0) setting({ band_out_feather_px: v }).then(() => { const o = S.objects.find((x) => x.name === S.obj); if (o) o.band_out_feather_px = v; V().render(); }); };
      $('o4OutFeather').addEventListener('input', () => { $('o4OutFeatherV').value = $('o4OutFeather').value; V().render(); });
      $('o4OutFeather').addEventListener('change', ofSave);
      $('o4OutFeatherV').addEventListener('input', () => { $('o4OutFeather').value = $('o4OutFeatherV').value; });
      $('o4OutFeatherV').addEventListener('change', ofSave);
      $('epBandClear').addEventListener('click', () => { if (window.MD_BANDPTS) window.MD_BANDPTS.deleteKeyAt(V().currentFrame); });
      $('epBandCopy').addEventListener('click', () => { const sel = $('epBandSrc'); if (sel.value && window.MD_BANDPTS) window.MD_BANDPTS.copyFrom(sel.value, sel.options[sel.selectedIndex].textContent); });
      // the whiskers of the band points scale with the px sliders while dragging (as stage 5)
      for (const id of ['o4Out', 'o4In', 'o4OutV', 'o4InV']) $(id).addEventListener('input', () => {
        const o = S.objects.find((x) => x.name === S.obj) || {};
        if (window.MD_BANDPTS) window.MD_BANDPTS.setLive(+o.band_out_px || 0, +o.band_in_px || 0, +$('o4OutV').value || 0, +$('o4InV').value || 0);
      });
    }
    {   // feather of the core inset (user request 2026-10-17): saved on release, used by „▶ Podgląd klatek” / „Run”
      const featherSave = () => { const v = +$('o4FeatherV').value; if (isFinite(v) && v >= 0) setting({ band_in_feather_px: v }); };
      $('o4Feather').addEventListener('input', () => { $('o4FeatherV').value = $('o4Feather').value; });
      $('o4Feather').addEventListener('change', featherSave);
      $('o4FeatherV').addEventListener('input', () => { $('o4Feather').value = $('o4FeatherV').value; });
      $('o4FeatherV').addEventListener('change', featherSave);
    }
    $('o4Smooth').addEventListener('change', () => setting({ temporal_smoothing: $('o4Smooth').value }));
    $('o4MaScale').addEventListener('change', () => setting({ ma_scale_mode: $('o4MaScale').value }));
    $('o4Backlit').addEventListener('change', () => setting({ use_backlit: $('o4Backlit').checked }));
    $('o4Lupa').addEventListener('change', () => {
      setting({ thin_lens: $('o4Lupa').value });   // „ramka” was drawn with the polygon (removed 2026-12-05): only shown when saved earlier
    });
    const runMatAnyone = () => run('epCompute', async () => {
      status('MatAnyone2 na rdzeniu + poprawkach (bez stref ViTMatte)…');
      await ensurePointsSaved();
      if (window.MD_BRUSH && window.MD_BRUSH.ready) await window.MD_BRUSH.flush();
      const d = await api('POST', `/api/object/${S.obj}/finalize`, { stage: 'matanyone' });
      S.edgePv = false;   // the result is there: the band preview would cover it (the checkbox brings it back)
      clearOverlays(); await loadStages(); restoreUserView();
      const grp = d.group ? ` · grupa liczona jako całość ze szwem: ${d.group.join(' + ')}${d.asked !== d.object ? ` (na obiekcie głównym „${d.object}”)` : ''}` : '';
      const out = d.group_outside_crop_px ? `
⚠ ${d.group_outside_crop_px} px całości grupy poza kadrami „${d.object}” (ucięte) – dodaj klucz obiektu głównego obejmujący część albo „Kadruj od nowa”` : '';
      status(`Wersja ${d.run} (MatAnyone2${d.whole_shot ? '' : `, zakres pracy F${d.frames[0]}–${d.frames[1]}`}): ma_scale ${d.report.ma_scale} (${d.report.ma_scale_mode || 'auto'}), ${d.report.seconds}s – baza ${STN(ST.VITMATTE)} (ViTMatte)${grp}${out}`, out ? 'warn' : 'ok');
      loadEdge(); loadQA().catch(() => {}); renderStageInfo();
      toast(`Gotowe – wersja ${d.run} (MatAnyone2). Dalej: strefy ViTMatte albo eksport`, 6000);
    });
    $('lx6Guide').addEventListener('change', (e) => ltxSetting({ guide: e.target.value }).catch((er) => status(`Błąd: ${er.message}`, 'err')));
    $('lx6Side').addEventListener('change', (e) => ltxSetting({ max_side: +e.target.value }).catch((er) => status(`Błąd: ${er.message}`, 'err')));
    $('lx6Frames').addEventListener('change', (e) => ltxSetting({ max_frames: +e.target.value }).catch((er) => status(`Błąd: ${er.message}`, 'err')));
    $('lx6Combine').addEventListener('change', (e) => { S.ltxPv = null; ltxSetting({ combine: e.target.value }).catch((er) => status(`Błąd: ${er.message}`, 'err')); });
    $('exBase').addEventListener('change', () => run('exBase', async () => {
      S.exRun = $('exBase').value || null; S.edgeFix = null;
      if (S.exRun === 'core_base') {   // mask 1+2 not yet a version: write it (reused while current), then use its id
        const d = await api('POST', `/api/object/${S.obj}/core_base`);
        S.exRun = d.run; await loadStages(); await loadRuns();
      }
      if (!S.exRun) { await loadQA(); renderExpPalette(); return; }
      showRun(S.exRun);
      await expAnalyze();   // measured once per version, then only the thresholds
    }));
    $('exAnalyze').addEventListener('click', () => run('exAnalyze', expAnalyze));
    $('exCompute').addEventListener('click', () => run('exCompute', () => expCompute($('exWithFix').checked)));
    $('exPvEdge').addEventListener('change', (e) => { expPvSet('edge', e.target.checked); V().render(); });
    $('exPvFlick').addEventListener('change', (e) => { S.flicker = e.target.checked; V().render(); });
    const exLive = () => {   // live count of the proposals from the saved measurements (nothing written)
      clearTimeout(S.exTimer);
      S.exTimer = setTimeout(async () => {
        if (!S.exRun) return;
        try {
          const d = await api('GET', `/api/object/${S.obj}/edge_recount?v=${encodeURIComponent(S.exRun)}&thr_px=${+$('exThr').value || 0.5}&min_frames=${Math.max(1, Math.round(+$('exMin').value || 5))}`);
          $('exCount').textContent = `z tymi progami: ${d.n_fix} odcinków do poprawy (mediana krawędzi ${d.median_abs} px) – puść suwak, żeby zapisać`;
        } catch (er) { $('exCount').textContent = er.message; }
      }, 200);
    };
    for (const [id, k] of [['exThr', 'exThr'], ['exMin', 'exMin']]) {
      $(`${id}S`).addEventListener('input', () => { $(id).value = $(`${id}S`).value; exLive(); });
      $(id).addEventListener('input', () => { $(`${id}S`).value = $(id).value; exLive(); });
      const save = () => { S[k] = +$(id).value; if (S.exRun) run('exAnalyze', expAnalyze); };
      $(`${id}S`).addEventListener('change', save); $(id).addEventListener('change', save);
    }
    const ltxLive = () => { clearTimeout(S.ltxTimer); S.ltxTimer = setTimeout(() => { S.ltxPv = ltxPvParams(); V().render(); }, 200); };
    const ltxSave = (body) => ltxSetting(body).catch((er) => status(`Błąd: ${er.message}`, 'err'));
    $('lxBandClear').addEventListener('click', () => { if (window.MD_BANDPTS) window.MD_BANDPTS.deleteKeyAt(V().currentFrame); });
    $('lxBandCopy').addEventListener('click', () => { const sel = $('lxBandSrc'); if (sel.value && window.MD_BANDPTS) window.MD_BANDPTS.copyFrom(sel.value, sel.options[sel.selectedIndex].textContent); });
    const ltxBandLive = () => { const s0 = (S.ltx && S.ltx.settings) || {}; if (window.MD_BANDPTS && s0.combine === 'band') window.MD_BANDPTS.setLive(+s0.region_px || 0, +s0.core_erode_px || 0, +$('lx6Region').value || 0, +$('lx6Erode').value || 0); };
    for (const [id, k, int] of [['lx6Region', 'region_px', false], ['lx6Soft', 'region_soft_px', false], ['lx6Erode', 'core_erode_px', true], ['lx6Feather', 'feather_px', false]]) {
      $(`${id}S`).addEventListener('input', () => { $(id).value = $(`${id}S`).value; ltxBandLive(); ltxLive(); });
      $(`${id}S`).addEventListener('change', () => ltxSave({ [k]: int ? Math.round(+$(id).value) : +$(id).value }));
      $(id).addEventListener('input', () => { $(`${id}S`).value = $(id).value; ltxLive(); });
      $(id).addEventListener('change', () => { const v = +$(id).value; if (isFinite(v) && v >= 0) ltxSave({ [k]: int ? Math.round(v) : v }); });
    }
    $('lx6Mask').addEventListener('change', (e) => { ltxLive(); ltxSave({ mask_source: e.target.value }); });
    $('lxPvBand').addEventListener('change', (e) => { ltxPvSet('band', e.target.checked); V().render(); });
    $('lxPvAlpha').addEventListener('change', (e) => { ltxPvSet('alpha', e.target.checked); V().render(); });
    $('lx6Run').addEventListener('click', () => run('lx6Run', async () => {
      status('LTX-2.5 Alpha-Gen… (pierwsza paczka ładuje model 22B – kilka minut)');
      await ensurePointsSaved();
      if (window.MD_BRUSH && window.MD_BRUSH.ready) await window.MD_BRUSH.flush();
      const d = await api('POST', `/api/object/${S.obj}/ltx`);
      clearOverlays(); await loadStages(); await loadRuns().catch(() => {});
      showRun(d.run);
      const grp = d.group ? ` · grupa liczona jako całość: ${d.group.join(' + ')}` : '';
      status(`Wersja ${d.run} (LTX-2.5, F${d.frames[0]}–${d.frames[1]}): ${(d.batches || []).length} paczek, ${d.seconds}s${grp}`, 'ok');
      await loadLtx();
      toast(`Gotowe – wersja ${d.run} (LTX-2.5). Porównaj z MatAnyone2, eksport: źródło „LTX-2.5”`, 6000);
    }));
    // stage VideoMaMa (2026-10-16)
    const vmmLive = () => { clearTimeout(S.vmmTimer); S.vmmTimer = setTimeout(() => { S.vmmPv = vmmPvParams(); V().render(); }, 200); };
    const vmmSave = (body) => vmmSetting(body).catch((er) => status(`Błąd: ${er.message}`, 'err'));
    $('vmBase').addEventListener('change', (e) => { vmmLive(); vmmSave({ base: e.target.value }); });
    // saving one of them saves the three together (inset_px present = the unified composition)
    const vmmEdgeSave = () => { if (!S.vmm) return;   // the palette not filled yet (loadVmm): empty fields would save zeros to the shared band
      vmmSave({ reach_px: +$('vmReach').value || 0, inset_px: +$('vmInset').value || 0, feather_px: +$('vmFeather').value || 0,
                outer_feather_px: +$('vmOuterFeather').value || 0 }); };
    // the whiskers of the band points scale with „Pas na zewnątrz” / „Wcięcie w rdzeń” while dragging (as stage 5)
    const vmmBandLive = () => { const s0 = (S.vmm && S.vmm.settings) || {}; if (window.MD_BANDPTS) window.MD_BANDPTS.setLive(+s0.reach_px || 0, +s0.inset_px || 0, +$('vmReach').value || 0, +$('vmInset').value || 0); };
    for (const id of ['vmReach', 'vmInset', 'vmFeather', 'vmOuterFeather']) {
      $(`${id}S`).addEventListener('input', () => { $(id).value = $(`${id}S`).value; vmmBandLive(); vmmLive(); });
      $(`${id}S`).addEventListener('change', vmmEdgeSave);
      $(id).addEventListener('input', () => { $(`${id}S`).value = $(id).value; vmmBandLive(); vmmLive(); });
      $(id).addEventListener('change', () => { const v = +$(id).value; if (isFinite(v) && v >= 0) vmmEdgeSave(); });
    }
    $('vmBandClear').addEventListener('click', () => { if (window.MD_BANDPTS) window.MD_BANDPTS.deleteKeyAt(V().currentFrame); });
    $('vmBandCopy').addEventListener('click', () => { const sel = $('vmBandSrc'); if (sel.value && window.MD_BANDPTS) window.MD_BANDPTS.copyFrom(sel.value, sel.options[sel.selectedIndex].textContent); });
    const numOrAuto = (v) => (v === 'auto' ? v : +v);
    $('vmSide').addEventListener('change', (e) => vmmSave({ max_side: numOrAuto(e.target.value) }));
    $('vmBatch').addEventListener('change', (e) => vmmSave({ batch: numOrAuto(e.target.value) }));
    $('vmOverlap').addEventListener('change', (e) => vmmSave({ overlap: numOrAuto(e.target.value) }));
    $('vmPvBand').addEventListener('change', (e) => { vmmPvSet('band', e.target.checked); V().render(); });
    $('vmPvAlpha').addEventListener('change', (e) => { vmmPvSet('alpha', e.target.checked); V().render(); });
    $('vmRun').addEventListener('click', () => run('vmRun', async () => {
      status('VideoMaMa… (pierwsza paczka ładuje model – ok. 10–30 s)');
      await ensurePointsSaved();
      if (window.MD_BRUSH && window.MD_BRUSH.ready) await window.MD_BRUSH.flush();
      const d = await api('POST', `/api/object/${S.obj}/videomama`);
      clearOverlays(); await loadStages(); await loadRuns().catch(() => {});
      showRun(d.run);
      const grp = d.group ? ` · grupa liczona jako całość: ${d.group.join(' + ')}` : '';
      const ran = (d.batches || []).filter((b) => b.frames);      // without the notes about a lowered resolution
      const px = ran.length ? ` · ${Math.max(...ran.map((b) => b.side))} px` : '';
      status(`Wersja ${d.run} (VideoMaMa, F${d.frames[0]}–${d.frames[1]}): ${ran.length} paczek, ${d.seconds}s${px}${grp}`, 'ok');
      await loadVmm(); renderVmmPalette();
      toast(`Gotowe – wersja ${d.run} (VideoMaMa). Porównaj z MatAnyone2; dalej: ViTMatte (baza „VideoMaMa”) albo eksport`, 6000);
    }));
    $('st4Final').addEventListener('click', () => run('st4Final', async () => {
      status('Przeliczam finalnie (krawędź + QA)…');
      await ensurePointsSaved();
      const d = await api('POST', `/api/object/${S.obj}/finalize`, {});
      clearOverlays(); await loadStages(); restoreUserView();
      status(`Wersja ${d.run}${d.whole_shot ? '' : ` (zakres pracy F${d.frames[0]}–${d.frames[1]})`}: tryb ${d.report.edge_mode}, ma_scale ${d.report.ma_scale} (${d.report.ma_scale_mode || 'auto'}), ${d.report.seconds}s`, 'ok');
      loadEdge(); await loadQA();
      const bad = S.qa && S.qa.colours ? Object.values(S.qa.colours).filter((c) => c !== 'green').length : 0;   // Z6 toast
      toast(`Gotowe – wersja ${d.run}. Obejrzyj QA${bad ? `: ${bad} kl. z flagami, N = następna flaga` : ' (zielone)'}`, 6000);
    }));
    const zoneBody = (f) => {
      const poly = (S.polys[f] || []).slice(-1)[0];
      return { mode: $('z4Mode').value, criterion: $('z4Crit').value, frame: f, polygon: poly ? poly.p : [],
        strokes: (S.strokes[f] || []).map((s) => ({ mode: 'add', radius_px: s.radius_px, p: s.p })),
        param: +$('z4Param').value, soft: $('z4Soft').checked, softness: +$('z4Softness').value, static: $('z4Static').checked,
        color_lab: $('z4Crit').value === 'color' && S.zoneColor ? S.zoneColor.lab : null };
    };
    $('z4Param').addEventListener('input', () => { $('z4ParamV').textContent = $('z4Param').value; });
    $('z4Softness').addEventListener('input', () => { $('z4SoftV').textContent = $('z4Softness').value; });
    $('z4Soft').addEventListener('change', () => { $('z4SoftL').style.display = $('z4Soft').checked ? '' : 'none'; });
    $('z4Crit').addEventListener('change', () => {
      const c = $('z4Crit').value; $('z4ParamL').style.display = c === 'all' ? 'none' : '';
      if (c === 'color') { $('z4Param').max = 60; $('z4Param').step = 0.5; $('z4Param').value = 10; } else { $('z4Param').max = 1; $('z4Param').step = 0.01; $('z4Param').value = c === 'bright' ? 0.85 : 0.15; }
      $('z4ParamV').textContent = $('z4Param').value;
      $('z4ColorRow').style.display = c === 'color' ? '' : 'none';
    });
    $('z4Pick').addEventListener('click', () => { S.pipette = !S.pipette; $('z4Pick').classList.toggle('active', S.pipette); status(S.pipette ? 'Pipeta: kliknij na obrazie kolor strefy' : 'Pipeta wyłączona'); });
    $('z4Preview').addEventListener('click', () => run('z4Preview', async () => {
      const f = V().currentFrame; const b = zoneBody(f);
      if (!b.polygon.length && !b.strokes.length) { status('Najpierw narysuj obszar strefy (P / pędzel)', 'warn'); return; }
      const d = await api('POST', `/api/object/${S.obj}/zones/preview_tmp?preview_frame=${f}`, b);
      await api('DELETE', `/api/object/${S.obj}/zones/preview_tmp`);
      // show it: green = added by the zone, red = removed (until the next preview / apply / object change)
      delete S.overlay[`${S.obj}_zone_add_${f}`]; delete S.overlay[`${S.obj}_zone_remove_${f}`];
      S.zonePreview = d.preview ? { f } : null; V().render();
      status(d.preview ? `Strefa w klatce ${f}: +${d.preview.added_px} px (zielone) / −${d.preview.removed_px} px (czerwone) – podgląd na obrazie` : 'Brak rdzenia w tej klatce – policz ujęcie', d.preview ? 'ok' : 'warn');
    }));
    $('z4Apply').addEventListener('click', () => run('z4Apply', async () => {
      const f = V().currentFrame; const b = zoneBody(f);
      if (!b.polygon.length && !b.strokes.length) { status('Najpierw narysuj obszar strefy (P / pędzel)', 'warn'); return; }
      const d = await api('POST', `/api/object/${S.obj}/zones/new`, b);
      S.polys[f] = []; S.strokes[f] = []; S.zonePreview = null; V().render(); loadZones();
      status(`Strefa ${d.zone.zone_id} zapisana – działa przy „Przelicz finalnie”`, 'ok');
    }));
    $('st4NextFlag').addEventListener('click', nextFlag);

    // stage 5
    const srcLabel = () => ($('e6Source') ? $('e6Source').selectedOptions[0].textContent.replace(/ \((brak|missing)\)$/, '') : '');
    $('st5Export').addEventListener('click', () => run('st5Export', async () => {
      // the export = the selected object / group; a group: + optionally its members switched on (user decision 2026-10-29)
      if (!S.obj) { status('Wybierz obiekt albo grupę', 'warn'); return; }
      const o = objByName(S.obj);
      const sel = [S.obj].concat(isGroup(o) && $('e5Members').checked
        ? ((o.group_info || {}).members || []).filter((m) => m.on !== false).map((m) => m.member) : []);
      const d = await api('POST', '/api/export', { objects: sel, selection: true, multichannel: $('e5Multi').checked, with_core: $('e5Core').checked, with_depth: $('e5Depth').checked, scope: $('e5Scope').value, ...exportBody(false) });
      status(`Eksport F${d.frames[0]}–${d.frames[1]} (źródło: ${srcLabel()}): ${d.outputs.objects.map((o) => `${o.depth_order}. ${o.name} ${o.version} (QA ${o.qa_status})`).join(', ')}` +
        (d.warning ? `\n⚠ ${d.warning}` : '') +
        (d.contract_errors.length ? `\nKontrakt danych: ${d.contract_errors.join('; ')}` : '\noutputs.json zgodny z kontraktem'), d.contract_errors.length || d.warning ? 'warn' : 'ok');
    }));
    $('e6Source').addEventListener('change', () => { S.exportSourceUser = true; renderExportSource(); updateViewTabs(); V().render(); });
    $('e6Run').addEventListener('change', () => V().render());
    $('st4BaseSel').addEventListener('change', () => run('st4BaseSel', async () => {
      const v = $('st4BaseSel').value;
      await api('PUT', `/api/object/${S.obj}/settings`, { vitmatte_base: v });
      await loadStages();
      // the frame preview and the cut-out follow the new base at once (user report 2026-10-17)
      if (window.MD_ZONES && window.MD_ZONES.refreshPreview) window.MD_ZONES.refreshPreview(true);
      V().render();
      status(`Baza ViTMatte: ${v === 'core' ? 'rdzeń + poprawki' : 'MatAnyone2'} – „Zastosuj na ujęcie” zrobi wynik na tej bazie (drugi wynik zostaje do porównania)`, 'ok');
    }));
    $('cmpShowA').addEventListener('click', () => cmpKey('a'));   // the field again = end of the comparison, like the key
    $('cmpShowB').addEventListener('click', () => cmpKey('b'));
    $('cmpDiff').addEventListener('click', () => cmpKey('diff'));
    $('cmpOff').addEventListener('click', () => cmpOff());
    $('cmpB').addEventListener('change', () => { if (!$('cmpB').value) return; cmpPick().b = $('cmpB').value; cmpShow(S.cmpDiff ? 'diff' : 'b'); });
    $('e5DirPick').addEventListener('click', () => run('e5DirPick', async () => {
      const cur = await api('GET', '/api/project/export_dir');
      const r = await api('POST', '/api/dialog/pick_folder', { title: 'Katalog eksportu', initial_dir: cur.path });
      if (!r.folder) { status('Nie wybrano katalogu (albo okno wyboru niedostępne)', 'warn'); return; }
      let d;
      try { d = await api('PUT', '/api/project/export_dir', { path: r.folder }); }
      catch (e) {
        if (!/poza projektem/.test(e.message) || !(await V().uiConfirm(`${e.message}\n\nZapisać eksport (EXR) w tym katalogu?`, { title: 'Katalog eksportu poza projektem', ok: 'Zapisz tutaj' }))) throw e;
        d = await api('PUT', '/api/project/export_dir', { path: r.folder, confirmed: true });
      }
      await loadExportDir(); status(`Katalog eksportu: ${d.path}`, 'ok');
    }));
    $('e5Format').addEventListener('change', () => run('e5Format', async () => {
      const d = await api('PUT', '/api/project/export_format', { format: $('e5Format').value });
      showExportFormat(d); status(`Format masek: ${d.format}${d.format === 'auto' ? ` (→ ${d.resolved})` : ''}`, 'ok');
    }));
    $('e5DirDefault').addEventListener('click', () => run('e5DirDefault', async () => { const d = await api('PUT', '/api/project/export_dir', { path: null }); await loadExportDir(); status(`Katalog eksportu: ${d.path} (domyślny)`, 'ok'); }));
    $('e5NkOnly').addEventListener('click', (e) => { e.stopPropagation(); window.UI.exportMenu($('e5NkOnly'), { what: "Skrypt Nuke'a eksportu", status,
      get: async () => { const d = await api('GET', '/api/export/nk_text'); return { text: d.text, path: d.nk }; } }); });
    $('e6FtNuke').addEventListener('change', () => run('e6FtNuke', async () => {
      await api('PUT', `/api/object/${S.obj}/final_touch/nuke`, { mode: $('e6FtNuke').value });
      await renderFtNuke(); status(`Final Touch w Nuke'u: ${$('e6FtNuke').selectedOptions[0].textContent} (działa przy eksporcie)`, 'ok');
    }));
    $('st5LibSave').addEventListener('click', () => run('st5LibSave', async () => { const d = await api('POST', '/api/library', { object: S.obj }); status(`Zapisano w bibliotece: ${d.path}`, 'ok'); }));
    $('st5LibAdd').addEventListener('click', () => run('st5LibAdd', async () => {
      const d = await api('GET', '/api/library');
      if (!d.items.length) { status('Biblioteka pusta', 'warn'); return; }
      const item = await window.UI.form({
        title: 'Dodaj z biblioteki', ok: 'Dodaj', focus: 'libPick',
        html: `<label class="md-field">Obiekt z biblioteki
          <select id="libPick" class="form-input" title="Obiekt do dodania (prompt i ustawienia; klucze i strefy nie są przenoszone)">${d.items.map((x) => `<option value="${esc(x.id)}">${esc(x.id)} – ${esc(x.prompts.join(', '))}</option>`).join('')}</select></label>`,
        submit: () => $('libPick').value,
      });
      if (!item) return;
      const r = await api('POST', '/api/library/add', { item });
      await refreshList(r.object.name); status(`Dodano ${r.object.name} z biblioteki (klucze i strefy nie są przenoszone)`, 'ok');
    }));
    $('st5QAdd').addEventListener('click', () => run('st5QAdd', async () => { const d = await api('POST', '/api/queue', { object: S.obj }); status(`Kolejka: ${d.report.pending} zadań, ETA ~${Math.round(d.report.eta_s / 60)} min`, 'ok'); }));
    $('st5QRun').addEventListener('click', () => run('st5QRun', async () => {
      await api('POST', '/api/queue/run');
      const poll = async () => { const r = await api('GET', '/api/queue');
        status('Kolejka:\n' + r.jobs.map((j) => `${j.id} ${j.object}: ${j.status}${j.qa ? ' QA ' + j.qa : ''}${j.first_flag ? ' (1. flaga ' + j.first_flag + ')' : ''}${j.error ? ' – ' + j.error : ''}`).join('\n'));
        if (r.running) setTimeout(poll, 5000); };
      poll();
    }));
    $('st5RevFile').addEventListener('change', (e) => run('st5Export', async () => {
      const file = e.target.files[0]; if (!file) return;
      const data = JSON.parse(await file.text());
      const d = await api('POST', `/api/object/${S.obj}/import_review`, data);
      status(`Zaimportowano kreski jako klucze: ${d.keys.join(', ') || 'brak'} – ${STN(ST.SAM3)} „▶▶ Przelicz nieaktualne”`, 'ok'); loadKeys();
    }));

    // "Dalej" buttons
    for (const st of STAGES) { const b = $(`st${st.n}Next`); if (b) b.addEventListener('click', () => { const nx = nextVisible(st.n); if (nx) setStage(nx.n); }); }

    // "Przesuń" (Widok) = no drawing / correction tool, only panning
    if ($('toolSelectBtn')) $('toolSelectBtn').addEventListener('click', () => { if (S.stage === ST.ROTO) { pickRotoTool('none'); return; } if (S.tool !== 'none') { S.tool = 'none'; updateDrawTools(); } });
    if ($('hudMaskAlt')) $('hudMaskAlt').addEventListener('click', (e) => {   // stage 5: the other engine's mask (2026-10-22)
      const eng = e.currentTarget.dataset.eng; if (!eng) return;
      S.vmPick = eng === ((S.info && S.info.edge_engine) || 'vitmatte') ? null : eng;
      updateMaskHud(V().currentFrame); V().render();
    });

    // view tabs
    document.querySelectorAll('#viewModeTabs .tab-btn').forEach((b) => b.addEventListener('click', () => {
      if (b.disabled) { toast(b.title); return; }
      pickView(b.dataset.view);
    }));

    // keys navigation
    $('btnPrevKey').addEventListener('click', () => keyStep(-1));
    $('btnNextKey').addEventListener('click', () => keyStep(1));
    window.addEventListener('md-key-step', (e) => keyStep(e.detail));

    // canvas interactions -------------------------------------------------------------------
    const cv = V().canvas;
    cv.addEventListener('contextmenu', (e) => { if (S.obj && !S.auxMode && (S.stage === ST.SAM3 || S.tool !== 'none')) e.preventDefault(); });
    // Alt held = temporary hand (user request 2026-10-15): every tool lets the drag through to panning (app.js),
    // releasing Alt brings the chosen tool back. The "opposite sign" of points / corrections / polygon = PPM.
    const setAltPan = (on) => {
      if (!!S.altPan === on) return;
      S.altPan = on; cv.classList.toggle('alt-pan', on);
      if (on && S.hover) S.hover = null;
      V().render();
    };
    window.addEventListener('keydown', (e) => {
      if (e.key !== 'Alt') return;
      e.preventDefault();   // Alt alone would focus the browser menu
      setAltPan(true);
    });
    window.addEventListener('keyup', (e) => { if (e.key === 'Alt') { e.preventDefault(); setAltPan(false); } });
    window.addEventListener('blur', () => setAltPan(false));
    cv.addEventListener('mousedown', (e) => {
      if (!S.obj || S.auxMode) return;
      if (window.mdAltHeld(e) && e.button === 0) return;   // Alt = hand: no tool, app.js pans
      if (S.pipette && S.stage === ST.EXPERIMENTS && e.button === 0) {   // Z24: colour of the "color" zone criterion
        e.mdHandled = true; e.preventDefault(); e.stopPropagation();
        const p = canvasToPlate(e); if (!p) return;
        S.pipette = false; $('z4Pick') && $('z4Pick').classList.remove('active');
        api('GET', `/api/object/${S.obj}/color_lab/${V().currentFrame}?x=${p[0].toFixed(1)}&y=${p[1].toFixed(1)}`).then((d) => {
          S.zoneColor = d; $('z4Swatch').style.background = d.hex;
          $('z4ColorTxt').textContent = `Lab ${d.lab.map((v) => v.toFixed(1)).join(' / ')}`;
          status(`Kolor strefy: ${d.hex} (Lab ${d.lab.join(', ')})`, 'ok');
        }).catch((er) => status(`Pipeta: ${er.message}`, 'err'));
        return;
      }
      // stage Eksperymenty without a drawing tool: a click on an edge-correction piece = (un)check it; a drag still pans
      if (S.stage === ST.EXPERIMENTS && e.button === 0 && !['brush_add', 'brush_remove'].includes(S.tool) && edgePieceAt(e)) {
        S.edgeClick = { x: e.clientX, y: e.clientY };
      }
      // Z10: stage SAM3 with candidates on the canvas – a click inside a frame chooses it (decided on mouseup, so a drag still pans)
      if (S.stage === ST.SAM3 && e.button === 0 && candAt(e) >= 0) { S.candClick = { x: e.clientX, y: e.clientY, i: candAt(e) }; return; }
      // stage SAM3: a click = point (SAM3 on „▶ Przelicz klatkę”, user request 2026-10-15) or, with Korekta + / −, a correction
      if (clickTool()) { S.clickStart = { x: e.clientX, y: e.clientY, b: e.button, alt: e.altKey }; return; }   // no click tool = only panning   // pan still allowed; click decided on mouseup
    }, true);
    // ---- Z23: brush on Pointer Events (pen pressure, eraser end, Shift + drag = size); mouse = constant radius as before
    cv.style.touchAction = 'none';
    const brushOn = () => S.obj && !S.auxMode && drawStage() && ['brush_add', 'brush_remove', 'brush_erase'].includes(S.tool);
    const platePt = (e) => {   // like canvasToPlate, without the "still loading" toast (hover)
      const v = V(); const img = v.getCurrentImage && v.getCurrentImage(); const ps = plateSize(); if (!img || !ps) return null;
      const r = v.canvas.getBoundingClientRect();
      return [((e.clientX - r.left - v.panX) / v.zoom) * ps[0] / img.width, ((e.clientY - r.top - v.panY) / v.zoom) * ps[1] / img.height];
    };
    cv.addEventListener('mousemove', (e) => {   // hover over an edge piece: highlight + pointer cursor
      if (!S.edgeFix || S.stage !== ST.EXPERIMENTS || e.buttons) return;
      const pc = ['brush_add', 'brush_remove'].includes(S.tool) ? null : edgePieceAt(e);
      const id = pc ? pc.id : null;
      cv.classList.toggle('edge-hot', !!pc);
      cv.title = pc ? `${pc.id} · ${pc.kind === 'halo' ? 'halo → zwęź' : 'ucięcie → poszerz'} · ${pc.median_px > 0 ? '+' : ''}${pc.median_px} px · klik = ${S.edgeFix.skip.has(pc.id) ? 'zaznacz' : 'odznacz'}` : '';
      if (S.edgeFix.hover !== id) { S.edgeFix.hover = id; V().render(); }
    });
    let hoverRaf = 0;
    // pen detection in every stage and tool, also on hover (was: only on a brush pointerdown in stages 3–4, so the
    // "Nacisk piórka" checkbox never showed before the first stroke) – capture, before any handler stops the event
    const notePen = (e) => {
      if (e.pointerType === 'pen') {
        if (!S.penSeen) { S.penSeen = true; S.penPressure = true; updateDrawTools(); }
      } else if (!S.penSeen && e.pointerType === 'mouse' && e.type === 'pointerdown' && e.pressure > 0 && e.pressure !== 0.5 && !S.penAsMouse) {
        S.penAsMouse = true; updateDrawTools();   // a pressure value on a "mouse" = a tablet driver posing as a mouse
      }
    };
    cv.addEventListener('pointerdown', notePen, true);
    cv.addEventListener('pointermove', notePen, true);
    cv.addEventListener('pointerdown', (e) => {
      if (!brushOn() || window.mdAltHeld(e)) return;   // Alt = hand (also when a pen event lacks altKey, 2026-11-20)
      // the pen's eraser end: button 5 on the way down, or the eraser bit WITHOUT the tip bit (some drivers raise the
      // eraser bit together with the tip – that is the tip, user report 2026-10-22: „−” painted white)
      // (a BOOLEAN: `buttons & 32` is a number, and `false !== 0` is true – with the pen every „−” stroke became „+”,
      // user report 2026-10-22)
      const eraser = e.pointerType === 'pen' && (e.button === 5 || (!!(e.buttons & 32) && !(e.buttons & 1)));
      if (e.button !== 0 && !eraser) return;
      e.preventDefault(); e.stopPropagation(); e.mdHandled = true;
      try { cv.setPointerCapture(e.pointerId); } catch (er) { /* not capturable */ }
      if (e.pointerType === 'pen' && !S.penSeen) { S.penSeen = true; S.penPressure = true; updateDrawTools(); }
      const p = clampPlate(canvasToPlate(e)); if (!p) return;
      if (e.shiftKey) { S.resizing = { x0: e.clientX, r0: S.radius, p, pid: e.pointerId }; V().render(); return; }
      const pen = e.pointerType === 'pen' && S.penPressure;
      // the pen's eraser end: in the correction stages (2 / 8) it is the eraser (wipes + and −), never the opposite brush
      // (user report 2026-10-22: the „−” pen painted white); the SAM3 key brush has no eraser – there it flips + / −
      const hasEraser = S.stage === ST.BRUSH || S.stage === ST.FINAL_TOUCH;
      const mode = S.tool === 'brush_erase' || (eraser && hasEraser) ? 'erase'
        : ((S.tool === 'brush_add') !== (eraser && !hasEraser) ? 'add' : 'remove');
      S.drawing = { f: V().currentFrame, mode, radius_px: S.radius,
                    p: [pen ? [p[0], p[1], penRadius(e)] : p], pid: e.pointerId, pen };
      if (eraser) toast(`Piórko: końcówka-gumka – ${mode === 'erase' ? 'gumka' : mode === 'add' ? 'Dodaj' : 'Usuń'}`, 1500);
      V().render();
    }, true);
    cv.addEventListener('pointermove', (e) => {
      if (S.resizing && e.pointerId === S.resizing.pid) { setRadius(S.resizing.r0 * Math.exp((e.clientX - S.resizing.x0) / 120)); return; }
      if (S.drawing && e.pointerId === S.drawing.pid) {
        const evs = (e.getCoalescedEvents && e.getCoalescedEvents().length) ? e.getCoalescedEvents() : [e];
        for (const ev of evs) {
          const p = clampPlate(platePt(ev)); if (!p) continue;
          S.drawing.p.push(S.drawing.pen ? [p[0], p[1], penRadius(ev)] : p);
        }
        S.hover = platePt(e);   // the brush circle follows the stroke (user report 2026-10-29: it stayed at the start)
        V().render(); return;
      }
      if (brushOn() && !S.altPan) { S.hover = platePt(e); if (!hoverRaf) hoverRaf = requestAnimationFrame(() => { hoverRaf = 0; V().render(); }); }
      if (S.cands && S.stage === ST.SAM3 && S.cands.f === V().currentFrame) {   // Z10: hover = highlighted candidate + its mask
        const i = candAt(e); const ci = i >= 0 ? i : null;
        if (ci !== S.cands.hover) { S.cands.hover = ci; applyCursor(); document.querySelectorAll('#st1Cands .cand-row').forEach((r) => r.classList.toggle('hot', +r.dataset.i === ci)); V().render(); }
      }
    });
    cv.addEventListener('pointerleave', () => { if (S.hover) { S.hover = null; V().render(); } });
    const endPointer = (e) => {
      if (S.resizing && e.pointerId === S.resizing.pid) { S.resizing = null; setRadius(S.radius); updateDrawTools(); return; }
      if (S.drawing && e.pointerId === S.drawing.pid) {
        const d = S.drawing; S.drawing = null; (S.strokes[d.f] = S.strokes[d.f] || []).push({ mode: d.mode, radius_px: d.radius_px, p: d.p }); V().render();
        if (S.stage === ST.SAM3) scheduleBrushKey(d.f);
        else if (S.stage === ST.BRUSH && window.MD_BRUSH && window.MD_BRUSH.ready) window.MD_BRUSH.onDraw(d.f);
        else if (S.stage === ST.FINAL_TOUCH && window.MD_FT && window.MD_FT.ready) window.MD_FT.onDraw(d.f);
        else if (S.stage === ST.VITMATTE && window.MD_ZONES && window.MD_ZONES.ready && window.MD_ZONES.wantsDraw()) window.MD_ZONES.onDraw(d.f);
      }
    };
    cv.addEventListener('pointerup', endPointer);
    cv.addEventListener('pointercancel', endPointer);
    window.addEventListener('mouseup', (e) => {
      if (S.candClick) {   // Z10
        const c = S.candClick; S.candClick = null;
        if (e.target === cv && Math.hypot(e.clientX - c.x, e.clientY - c.y) <= 4 && S.cands) { run('st1Detect', () => chooseCandidate(c.i)); return; }
      }
      if (S.edgeClick) {
        const c = S.edgeClick; S.edgeClick = null;
        if (e.target === cv && Math.hypot(e.clientX - c.x, e.clientY - c.y) <= 4) { const pc = edgePieceAt(e); if (pc) toggleEdgePiece(pc); }
      }
      if (S.clickStart && clickTool() && S.obj) {
        const c = S.clickStart; S.clickStart = null;
        if (Math.hypot(e.clientX - c.x, e.clientY - c.y) > 4) return;      // it was a pan
        if (e.target !== cv) return;
        const f = V().currentFrame;
        if (S.tool === 'corr_add' || S.tool === 'corr_remove') {   // local correction: + = fill the hole / missed part, − (PPM) = remove the leak
          const p = canvasToPlate(e); if (!p) return;
          const ps = plateSize(); if (ps && (p[0] < 0 || p[1] < 0 || p[0] >= ps[0] || p[1] >= ps[1])) { toast('Klik poza kadrem – pominięty'); return; }
          const inv = c.alt || c.b === 2;
          correctAt(f, p, (S.tool === 'corr_remove') !== inv ? 'remove' : 'add');
          return;
        }
        const hit = hitPoint(e), pf = kp(f);
        if (hit >= 0) { rememberPoints(pf); S.points[pf].splice(hit, 1); }
        else {
          const p = canvasToPlate(e); if (!p) return;
          const ps = plateSize(); if (ps && (p[0] < 0 || p[1] < 0 || p[0] >= ps[0] || p[1] >= ps[1])) { toast('Klik poza kadrem – punkt pominięty'); return; }
          const neg = (S.tool === 'pt_remove') !== (c.alt || c.b === 2);
          rememberPoints(pf);
          (S.points[pf] = S.points[pf] || []).push([p[0], p[1], neg ? -1 : 1]);
        }
        markPoints(pf);
      }
    });
    window.addEventListener('keydown', async (e) => {
      if (['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
      if (cleanMode()) {   // Cleanup: no cut-out stage shortcut (Enter = SAM 3.1, G / R = tools …); Delete = this frame's anchor
        if ((e.code === 'Delete' || e.code === 'Backspace') && !e.ctrlKey && !e.metaKey && V() &&
            cleanKeyKinds(V().currentFrame).length) { e.preventDefault(); deleteCleanKey(V().currentFrame); }
        return;
      }
      if (!S.obj || S.auxMode) return;
      const f = V() && V().currentFrame;
      const brushKeys = [ST.BRUSH, ST.VITMATTE, ST.EXPERIMENTS, ST.FINAL_TOUCH].includes(S.stage);   // G / R = brush (SAM3: points)
      const sam3 = S.stage === ST.SAM3;
      const plain = !e.ctrlKey && !e.metaKey;   // letter shortcuts never eat Ctrl+P / Ctrl+V / Ctrl+K… (audit 2026-11-02 #19)
      if (sam3 && (e.code === 'Enter' || e.code === 'NumpadEnter') && !S.poly && !e.ctrlKey && e.target.tagName !== 'BUTTON') { e.preventDefault(); computePoints(f); }
      else if (sam3 && plain && e.code === 'KeyG') setTool('pt_add');
      else if (sam3 && e.code === 'KeyR' && !e.ctrlKey) setTool('pt_remove');
      else if (sam3 && plain && e.code === 'KeyK') setTool('corr_add');
      else if (sam3 && plain && e.code === 'KeyL') setTool('corr_remove');
      else if ((S.stage === ST.BRUSH || S.stage === ST.FINAL_TOUCH) && e.code === 'KeyE' && !e.ctrlKey) setTool('brush_erase');
      else if (e.code === 'Escape' && S.tool !== 'none' && !S.poly) setTool(S.tool);   // Esc = tool off (only panning) – Z6: every tool
      else if ((e.code === 'Delete' || e.code === 'Backspace') && !e.ctrlKey && !e.metaKey) {   // Z6
        e.preventDefault();
        if (sam3 && (S.points[kp(f)] || []).length) { const pf = kp(f); rememberPoints(pf); S.points[pf].pop(); markPoints(pf); status(`F${pf}: usunięto ostatni punkt (${S.points[pf].length} zostało) – „▶ Przelicz” zapisze klucz`); }
        else if (S.stage === ST.BRUSH && window.MD_BRUSH && window.MD_BRUSH.ready) window.MD_BRUSH.deleteKeysAt(f);
        else if (S.stage === ST.FINAL_TOUCH && window.MD_FT && window.MD_FT.ready) window.MD_FT.deleteKeysAt(f);
        else if (S.stage === ST.ROTO && window.MD_ROTO && window.MD_ROTO.ready) window.MD_ROTO.deleteKeysAt(f);
        else if (sam3 || [ST.VITMATTE, ...BAND_STAGES()].includes(S.stage)) run('btnDelKey', () => deleteStageKey(f));
      }
      else if (S.stage === ST.ROTO && !plain && !e.shiftKey && !e.altKey && e.code === 'KeyA' && window.MD_ROTO && window.MD_ROTO.ready && window.MD_ROTO.has()) { e.preventDefault(); window.MD_ROTO.selectAll(); }
      else if (S.stage === ST.ROTO && plain && !e.altKey && { KeyS: 1, KeyT: 1, KeyG: 1, KeyR: 1, KeyF: 1 }[e.code] && window.MD_ROTO && window.MD_ROTO.ready && window.MD_ROTO.has()) {
        if (e.code === 'KeyF') window.MD_ROTO.toggleAll();
        else pickRotoTool({ KeyS: 'rt_edit', KeyT: 'rt_tangent', KeyG: 'rt_add', KeyR: 'rt_remove' }[e.code]);
      }
      else if (bandStage() && plain && e.code === 'KeyG') setTool('band_add');
      else if (bandStage() && e.code === 'KeyR' && !e.ctrlKey) setTool('band_remove');
      else if (brushKeys && plain && e.code === 'KeyG') setTool('brush_add');
      else if (brushKeys && e.code === 'KeyR' && !e.ctrlKey) setTool('brush_remove');
      else if (e.code === 'KeyN' && !e.shiftKey && plain) nextFlag();
      else if (e.code === 'KeyC' && !e.ctrlKey && !e.metaKey && S.stage !== ST.PLATES && S.stage !== ST.SAM3 && (V().activePlate || 'beauty') === 'beauty') { if (!S.holdC) { S.holdC = true; V().render(); } }   // Z9
      else if (e.code === 'KeyO' && !e.ctrlKey && !e.metaKey) { S.onion = !S.onion; toast(S.onion ? 'Onion skin ±1: czerwony = poprzednia, niebieski = następna klatka' : 'Onion skin wyłączony'); V().render(); }
      else if (e.code === 'KeyM' && !e.ctrlKey && !e.metaKey && versionStage()) { S.flicker = !S.flicker; toast(S.flicker ? 'Mapa migotania wersji (M wyłącza)' : 'Mapa migotania wyłączona'); V().render(); }
      else if (e.code === 'KeyB' && !e.ctrlKey && !e.metaKey && !e.shiftKey) toggleRunB();
      else if (e.code === 'KeyQ' && !e.ctrlKey && !e.metaKey && !e.shiftKey && !e.altKey) {   // Q = „👁 podgląd pasa” of the stage (2026-10-26)
        const id = { [ST.MATANYONE]: 'ePv', [ST.VIDEOMAMA]: 'vmPvBand', [ST.VITMATTE]: 'zpBandPv', [ST.LTX]: 'lxPvBand' }[S.stage];
        const cb = id && $(id);
        if (cb && !cb.disabled) { cb.click(); toast(cb.checked ? 'Podgląd pasa: wł. (Q)' : 'Podgląd pasa: wył. (Q)'); }
      }
      else if (e.code === 'KeyA' && !e.ctrlKey && !e.metaKey && !e.shiftKey && !e.altKey && cmpStage()) cmpKey('a');
      else if (e.code === 'KeyD' && !e.ctrlKey && !e.metaKey && !e.shiftKey && !e.altKey && cmpStage()) cmpKey('diff');
      else if (e.code === 'KeyV' && plain && viewAllowed('comp')) { const n = nextCompBg(); if (S.view !== 'comp' || viewCovered()) pickView('comp', false); toast(`Tło compu: ${n}`); V().render(); }
      else if (drawStage() && e.code === 'BracketLeft') setRadius(S.radius / 1.25);
      else if (drawStage() && e.code === 'BracketRight') setRadius(S.radius * 1.25 + 1);
      else if ((e.code === 'KeyC' || e.code === 'KeyV') && (e.ctrlKey || e.metaKey) && !e.altKey && !(window.getSelection && String(window.getSelection()))) {
        e.preventDefault();   // key copy / paste (2026-11-24); selected text keeps the browser's own Ctrl+C
        if (e.code === 'KeyC') copyStageKey(f); else run('btnDelKey', () => pasteStageKey(f, e.shiftKey));
      }
      else if (e.code === 'KeyZ' && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        const su = window.MD_SLIDER_UNDO;   // a slider change newer than the last edit on the image goes first (static/slider_undo.js)
        if (su && su.wants(e.shiftKey) && (e.shiftKey ? su.redo() : su.undo())) return;
        if (!e.shiftKey && (S.strokes[f] || []).length && !(S.stage === ST.BRUSH && window.MD_BRUSH && window.MD_BRUSH.saving && window.MD_BRUSH.saving())) { S.strokes[f].pop(); V().render(); return; }
        if (!e.shiftKey && (S.polys[f] || []).length) { S.polys[f].pop(); V().render(); return; }
        if (S.stage === ST.SAM3 && undoPoints(kp(f), e.shiftKey)) return;   // SAM 3.1: the last point, not the whole key
        if (!e.shiftKey && S.stage === ST.VITMATTE && window.MD_ZONES && window.MD_ZONES.ready && await window.MD_ZONES.undo(f)) return;
        if (!e.shiftKey && BAND_STAGES().includes(S.stage) && window.MD_BANDPTS && window.MD_BANDPTS.ready && await window.MD_BANDPTS.undo(f)) return;
        if (!e.shiftKey && S.stage === ST.BRUSH && window.MD_BRUSH && window.MD_BRUSH.ready && await window.MD_BRUSH.undo(f)) return;
        if (S.stage === ST.FINAL_TOUCH && window.MD_FT && window.MD_FT.ready) { if (!e.shiftKey && !(await window.MD_FT.undo(f))) status('Nic do cofnięcia w Final Touch', 'warn'); return; }
        if (S.stage === ST.ROTO && window.MD_ROTO && window.MD_ROTO.ready) { if (!e.shiftKey && !(await window.MD_ROTO.undo())) status('Nic do cofnięcia w Roto', 'warn'); return; }
        const d = await api('POST', `/api/object/${S.obj}/${e.shiftKey ? 'redo' : 'undo'}`);
        const OPS = { save_key: 'zapis klucza', delete_key: 'usunięcie klucza' };
        status(d.success ? `${e.shiftKey ? 'Ponowiono' : 'Cofnięto'} ${OPS[d.result.op] || d.result.op} F${d.result.frame}` : 'Nic do cofnięcia', d.success ? 'ok' : 'warn');
        clearOverlays(); await loadKeys(); loadStages(); V().render();
      }
    });

    window.addEventListener('keyup', (e) => { if (e.code === 'KeyC' && S.holdC) { S.holdC = false; note(''); V().render(); } });   // Z9
    window.addEventListener('md-held', () => { if (!V()) return; renderKeysLane(); updatePointsBox(); if (window.MD_BRUSH && window.MD_BRUSH.ready) window.MD_BRUSH.renderLane(); V().render(); });   // held frames: keys on every copy
    window.addEventListener('md-frame', (e) => { renderKeysLane(); updatePointsBox(); const d = e.detail || {}; preloadOverlays(d.frame ?? V().currentFrame, d.dir || 0); });
    window.addEventListener('md-frame-loaded', () => renderLoadBar());   // plate frame arrived (app.js)
    window.addEventListener('resize', () => renderLoadBar());
    // the backlit of an object set to it („Rdzeń z” / „Krawędź z”, static/picture.js) is a working plate like the beauty
    window.addEventListener('md-plate', (e) => setAuxMode(auxPlate(e.detail.plate)));
    window.addEventListener('md-work-area', () => { const o = $('e5Scope') && $('e5Scope').querySelector('option[value="work_area"]'); if (o) o.textContent = `work area (${window.MD_WA.label()})`; loadStages().catch(() => {}); });
    // cut-out on a background (user request 2026-10-17): band / alpha previews off when entering it (they look like an
    // error over the cut-out), what the user ticks there is shown; leaving the view restores the previous state
    window.addEventListener('md-compare', (e) => {
      if (e.detail.covers) {
        S.pvBeforeComp = { edge: S.edgePv, ea: edgePvGet('alpha', true), vb: vmmPvGet('band', true), va: vmmPvGet('alpha', true), lb: ltxPvGet('band', true), la: ltxPvGet('alpha', true),
                           xe: expPvGet('edge', true), fl: !!S.flicker };
        S.edgePv = false; edgePvSet('alpha', false); vmmPvSet('band', false); vmmPvSet('alpha', false); ltxPvSet('band', false); ltxPvSet('alpha', false);
        expPvSet('edge', false); S.flicker = false;
      } else if (S.pvBeforeComp) {
        const b = S.pvBeforeComp; S.pvBeforeComp = null;
        S.edgePv = b.edge; edgePvSet('alpha', b.ea); vmmPvSet('band', b.vb); vmmPvSet('alpha', b.va); ltxPvSet('band', b.lb); ltxPvSet('alpha', b.la);
        expPvSet('edge', b.xe); S.flicker = b.fl;
      }
      if (window.MD_ZONES && window.MD_ZONES.compareMode) window.MD_ZONES.compareMode(e.detail.covers);
      renderEdgePalette(); renderVmmPalette(); renderLtxPalette(); renderExpPalette(); if (V()) V().render();
    });
    window.addEventListener('md-project', () => { S.projectGen = (S.projectGen || 0) + 1; clearOverlays(); closeNewObject(); S.obj = null; S.objects = []; Object.assign(S, { points: {}, pointsDirty: {}, pointsFailed: {}, pointsBusy: {}, ptsUndo: {}, ptsRedo: {}, ptsObj: null, ptsStash: {} }); refreshList().then(() => { setAuxMode(auxPlate(V().activePlate || 'beauty')); }); });
    window.addEventListener('matte-job-finished', (e) => {
      if (!S.obj) return;
      if (pendingPointFrames().length) setTimeout(() => flushPendingPoints().catch(() => {}), 300);
      if (e.detail && e.detail.quiet) { loadStages().catch(() => {}); return; }   // SAM3 on one frame: the points flow refreshes itself
      clearOverlays(); refreshList(S.obj).catch(() => {});
    });
  }

  // a plate the object tools do not work on: any but the beauty and the plate the shown object is computed from
  const auxPlate = (p) => !(window.MD_PICTURE ? window.MD_PICTURE.isPicture(p) : p === 'beauty');
  function setAuxMode(on) {
    S.auxMode = on;
    if (on) { if (S.stage !== ST.PLATES) S.lastObjStage = S.stage; setStage(ST.PLATES); }
    else setStage(S.lastObjStage || ST.SAM3);   // setStage → usableStage: a hidden / group stage opens Zaznacz / Krawędź
    updateViewTabs();
  }

  // ------------------------------------------------------------------------------------------------ public
  window.MD = {
    S, ST, STAGES, api, el, esc, toast, setStage, setView, restoreUserView, loadStages, refreshList, renderStageBar,
    renderOthersPanel: () => renderOthersPanel(), selectObject: (n) => selectObject(n),
    objColor: (n) => objColor(n),   // the object's palette colour (Cleanup „Złożenie” → Ochrona, 2026-11-15)
    makeFloating: (...a) => makeFloating(...a), placeFloating: (...a) => placeFloating(...a), wireAdv: (root) => wireAdv(root),
    registerPane(n, pane) { pane.el.style.display = 'none'; $('stagePanel').appendChild(pane.el); PANES[n] = pane; },
    get stage() { return S.stage; }, get auxMode() { return S.auxMode; },
    updateDelKey: () => updateDelKeyBtn(),
    status(t, kind) { status(t, kind); },
    toolCursor: () => toolCursor(), applyCursor: () => applyCursor(),   // the one canvas cursor rule (2026-12-05)
    // UI v4 contracts (docs/PLAN_UI_PROSTY.md, Fala 0). openNewObject = the existing „＋ Nowy obiekt” dialog (A1 calls it
    // after „Nowy…”); openProjectDialog / openPlatesView are placeholders that A1 / A2 replace with the real ones.
    openNewObject: () => newObjectDialog(),
    openProjectDialog: (mode) => { const b = $('openProjectModalBtn'); if (b) b.click(); },   // eslint-disable-line no-unused-vars
    // the Plate'y view (stage PLATES, no phase in the bar since UI v4): a click on a phase leaves it; auxMode stays the
    // path for an active plate other than beauty (setAuxMode). A2 may replace this with the real view.
    openPlatesView: () => setStage(ST.PLATES),
    leavePlatesView: () => setStage(S.lastObjStage || ST.SAM3),
  };
  window.addEventListener('DOMContentLoaded', () => {
    const v0 = V(); if (!v0) return;
    const bar = $('stageObjectBox');
    bar.innerHTML = `<label class="obj-label">Obiekt</label><select id="objSelect" class="form-input"><option value="">— brak obiektów —</option></select><button class="btn btn-primary btn-xs obj-new" id="objNewBtn" title="Nowy obiekt do wycięcia (nazwa + opcjonalny prompt)">＋ Nowy obiekt</button><button class="btn btn-secondary btn-xs" id="objDelBtn" title="Usuń wybrany obiekt (z potwierdzeniem)">🗑</button>`;
    buildPanes();
    buildPointsPalette();   // prompt / detect controls live on the palette (wire() needs them)
    const origRender = v0.render.bind(v0);
    v0.render = function () { origRender(); drawOverlay(); };
    v0.frameReady = frameReady;   // Z20: Play waits for the plate + the overlay of the view
    wire();
    wireOverlayStyle();
    const hooks = { S, ST, api, el, esc, toast, status, run, invalidateFrame, clearOverlays, overlayFor, tintCanvas, putComp, compCanvas,
                    drawVarStroke, plateSize, loadStages, loadRuns, loadQA, setView, restoreUserView, ensurePointsSaved, tileOverlays,
                    makeFloating, placeFloating, setTool, updateDrawTools, stageState, canvasToPlate, renderKeysLane, loadOverlay,
                    reloadStageBand: async () => {   // a band edit / mode change: every band palette again (the shared band, 2026-10-24)
                      await loadStages();
                      S.epvParams = null;
                      await reloadBandPalettes({ zones: false });   // the zone panel reloads itself (MD_ZONES.reloadBand)
                    },
                    reloadBandPalettes,
                    // stage 5: the active whole-outline zone's band („zone:<id>”) – static/bandpoints.js edits it (2026-10-24)
                    zoneBand: () => (window.MD_ZONES && window.MD_ZONES.activeBandKey ? window.MD_ZONES.activeBandKey() : null),
                    updateDelKey: () => updateDelKeyBtn(),
                    keyMenu, clipFrame,   // RMB key menu + the copied key's frame on every key lane (2026-11-24)
                    // the ACTIVE version (★, user decision 2026-10-25) at frame f for the „zone alpha” tint when the frame has
                    // no zone preview; the stage preview of a few frames draws itself (drawStagePreview)
                    stageRunAlpha: (f) => {
                      const r = S.viewRun || S.activeRun || vmRunFor(vmEngine()); if (!r || !S.obj) return null;
                      const al = loadOverlay(`${S.obj}_alpha@${r}_${f}`, `/api/object/${S.obj}/frame/${f}?view=alpha&v=${encodeURIComponent(r)}`);
                      return al && al !== 'missing' ? { img: al, run: r } : null;
                    },
                    stagePreviewAt: (f) => { if (S.viewRun) return false; const pv = spvOf('vitmatte'); return !!(pv && (pv.frames || []).includes(f) && spvWanted('vitmatte')); } };
    if (window.MD_ZONES) window.MD_ZONES.init(hooks);
    if (window.MD_BANDPTS) window.MD_BANDPTS.init(hooks);
    if (window.MD_BRUSH) window.MD_BRUSH.init(hooks);
    hooks.grpTok = grpTok;
    hooks.edgeResultLabel = edgeResultLabel;   // stage 5 base name in the Final Touch list (ViTMatte / BiRefNet)
    hooks.compView = () => S.view === 'comp';   // the Comp view tab (MergeMatte preview, static/mergematte.js)
    hooks.flatDraw = flatDraw;     // brush strokes as one flat layer (brush.js keys)
    hooks.coreLabel = coreLabel;   // the „mask 1+2” base of a group = its composition (Final Touch base list)   // the selected group's composition token (overlay keys of Final Touch too)
    if (window.MD_FT) window.MD_FT.init(hooks);
    if (window.MD_ROTO) window.MD_ROTO.init(hooks);
    renderStageBar(); updateViewTabs(); updateDrawTools();
    setStage(ST.SAM3);
    // parts switched off in this release (engine/features.py): Eksperymenty (feature_experiments) hidden from the tabs
    api('GET', '/api/version').then((v) => { S.features = (v && v.features) || {}; if (S.stage !== ST.PLATES && stageHidden(S.stage)) setStage(ST.SAM3); else renderStageBar(); renderExpPalette(); }).catch(() => {});
    document.addEventListener('md-ws', (ev) => { const m = ev.detail; if (m.type === 'object_progress') status(`${m.step}: ${m.done}/${m.total}`); });
    setTimeout(() => { if (v0.projectLoaded && !S.objects.length) refreshList(); }, 1200);
  });
})();
