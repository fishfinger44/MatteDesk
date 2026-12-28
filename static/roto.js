// MatteDesk – Copyright (C) 2026 Lech Gruszewski
// SPDX-License-Identifier: GPL-3.0-or-later
// static/roto.js – stage Roto (docs/PLAN_ROTO_KRZYWE.md, user decisions 2026-12-26 / 27; engine/roto.py): a finished matte as
// Bezier shapes. Every shape is a layer: the selected one shows its points and its key frames; dragging a point = a key of
// that shape in this frame. The motion itself has no keys. Curves are edited with THE curve editor (static/curves.js) with a
// given number of points; held frames (stop motion) go through MD_HELD: a key shows and acts on every copy of its picture.
(function () {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const V = () => window.viewer;
  const T = (s) => (window.mdT ? window.mdT(s) : s);
  const esc = (t) => String(t ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const SRC = [['final_touch', 'Final Touch'], ['ltx', 'LTX-2.5'], ['vitmatte', 'ViTMatte'], ['videomama', 'VideoMaMa'], ['matanyone', 'MatAnyone2'], ['core', 'Rdzeń + poprawki']];
  const TINY = 3;                      // a shape that lives fewer frames is folded away under „Drobne”
  let H = null;                        // hooks from objects.js
  let ed = null, cv = null;            // the curve editor and its canvas over the image
  const R = { obj: null, info: null, sel: null, curves: {}, shown: {}, last: {}, busy: false, again: false, undo: [], down: null, src: null, tol: null, parts: null, fingers: null, showAll: true, all: false, range: null };
  try { R.showAll = localStorage.getItem('md_roto_all') !== '0'; } catch (e) { /* storage blocked */ }

  const obj = () => H.S.obj;
  const url = (p = '') => `/api/object/${obj()}/roto${p}`;
  const curFrame = () => V().currentFrame;
  const inStage = () => !!(H && obj() && !H.S.auxMode && H.S.stage === H.ST.ROTO);
  const has = () => !!(R.info && R.info.ready);
  const shapes = () => (has() ? R.info.shapes : []);
  const shape = (id = R.sel) => shapes().find((s) => s.id === id) || null;
  const PART = { head: 'Głowa', torso: 'Tułów', arm_r: 'Ramię P', arm_l: 'Ramię L', forearm_r: 'Przedramię P', forearm_l: 'Przedramię L', legs: 'Nogi',
    thumb_r: 'Kciuk P', index_r: 'Palec wskazujący P', middle_r: 'Palec środkowy P', ring_r: 'Palec serdeczny P', little_r: 'Mały palec P', palm_r: 'Śródręcze P', hand_r: 'Dłoń P',
    thumb_l: 'Kciuk L', index_l: 'Palec wskazujący L', middle_l: 'Palec środkowy L', ring_l: 'Palec serdeczny L', little_l: 'Mały palec L', palm_l: 'Śródręcze L', hand_l: 'Dłoń L' };
  const nameOf = (s) => s.name || (PART[s.part] && T(PART[s.part])) || `${T(s.hole ? 'Otwór' : 'Kształt')} ${+s.id.slice(1)}`;
  const covers = (f) => has() && R.info.coverage.some(([a, b]) => f >= a && f <= b);
  const keyAt = (f, s = shape()) => (s ? (window.MD_HELD ? window.MD_HELD.key(f, (x) => s.keys.includes(x)) : (s.keys.includes(f) ? f : null)) : null);
  const hasKey = (f) => { const k = keyAt(f); return k !== null && k !== undefined && shape().keys.includes(k); };

  const HOWTO = `<i>Wersja beta: Roto działa, ale jest nowe i mało sprawdzone na prawdziwych ujęciach. Zanim oddasz wynik, obejrzyj maskę w każdej klatce, a eksport otwórz w docelowym programie. Błędy zgłaszaj przez „Zgłoś problem”.</i><br><br>
    <b>1.</b> Wybierz maskę i kliknij „Zamień na krzywe”. Powstają kształty z małą liczbą punktów, które jadą za maską w każdej klatce.<br>
    <b>2.</b> Wybierz kształt na liście albo kliknij jego linię na obrazie. Strzałką z lewego paska przeciągnij punkt lub styczną: powstaje <b>klucz</b> tej klatki (romb na osi czasu).<br>
    <b>3.</b> Między kluczami poprawka przechodzi płynnie. Przed pierwszym i za ostatnim zanika przez tyle klatek, ile ustawisz w „Zanik”.<br>
    <b>4.</b> „Zapisz wynik” robi z tego wersję maski. Eksport ze źródła „Roto” zapisuje ją sam.<br><br>
    <b>Wynik: maska + poprawki</b> = maska źródłowa zostaje bez zmian (razem z włosami i miękką krawędzią), a krzywe zastępują ją tylko tam, gdzie coś poprawisz.
    <b>Same krzywe</b> = cała maska z krzywych.<br><br>
    <b>Narzędzia (lewy pasek):</b> ↖ punkty (S), ⌒ styczne (T): przeciągnij z punktu = łuk, klik = ostry narożnik, koniec stycznej = tylko ona; ⊕ dodaj punkt (G), ⊖ usuń punkt (R) – w każdej klatce.
    Ręka tylko przesuwa obraz. Dodane i usunięte punkty znikają przy „Zamień ponownie”, poprawki zostają.<br>
    <b>⧉ Wiele klatek naraz (F):</b> włączone = ruch punktu zmienia go tak samo w całym ujęciu albo w zakresie klatek ustawionym na palecie, bez klucza. Poza zakresem poprawka zanika przez tyle klatek, ile w „Zanik” (0 = kończy się od razu). Klucze działają dalej, na wierzchu.<br>
    <b>Obrót i skala:</b> wokół kilku zaznaczonych punktów jest ramka. Róg = skala, bok = jeden kierunek, kółko = obrót. Shift przy rogu = bez proporcji, przy obrocie = co 15°, Ctrl = względem środka. Ctrl+A zaznacza cały kształt.<br>
    <b>Kilka punktów naraz:</b> przeciągnij ramkę po pustym miejscu obrazu (Shift dodaje, Shift + klik = jeden punkt więcej albo mniej), potem przeciągnij dowolny z nich.
    Obraz przesuwasz środkowym przyciskiem albo z Altem.<br>
    <b>Miękkość:</b> suwak działa na cały kształt, a gdy zaznaczysz punkty – tylko na nie. „Z maski” ustawia każdy punkt tak miękko, jak krawędź maski w tym miejscu.<br>
    <b>Części ciała:</b> „Podziel na części ciała” robi osobno głowę, tułów, ręce i nogi (tylko ludzie). Każdy kształt przetniesz też sam: zaznacz dwa punkty i kliknij „✂ Podziel”.<br>
    <b>Myszka:</b> Shift + przeciągnięcie punktu = sąsiednie punkty idą za nim (zasięg: Shift + kółko), Alt + styczna = załamanie, Ctrl + przeciągnięcie = cały kształt.<br>
    <b>Klucze:</b> Ctrl+C i Ctrl+V = ten sam kształt w tym samym miejscu, Shift+Ctrl+V = sama poprawka (jedzie za obiektem), Delete = usuń klucz, Ctrl+Z = cofnij.`;

  // ------------------------------------------------------------------------------------------------ palette
  function paletteHtml() {
    return `<div class="pts-palette roto-palette" id="rotoPalette" style="display:none">
      <div class="pp-head" title="Przeciągnij, żeby przesunąć paletę (dwuklik = z powrotem w rogu)"><span class="ol-grip">⠿</span> Roto (beta)${window.UI ? window.UI.infoBtn('md-roto-howto', 'Roto – jak to działa') : ''}</div>
      <label title="Maska, z której powstają krzywe. Domyślnie ostatnia rzecz, którą zrobiłeś: Final Touch z korektami albo wynik krawędzi">Maska<select id="rtSrc" class="form-input"></select></label>
      <label class="zone-slider" title="Jak daleko krzywa może odejść od krawędzi maski (px). Mniej = dokładniej i więcej punktów. Działa przy zamianie na krzywe">Dokładność <input type="range" id="rtTol" min="1" max="30" step="0.5" style="width:100%"><b id="rtTolV"></b></label>
      <label class="chk" id="rtPartsL"><input type="checkbox" id="rtParts"> Podziel na części ciała</label>
      <label class="chk" id="rtFingersL"><input type="checkbox" id="rtFingers"> Palce</label>
      <div class="muted pp-hint" id="rtState"></div>
      <div id="rtEdit">
        <label title="Maska + poprawki: maska źródłowa zostaje, krzywe działają tylko w poprawionych miejscach. Same krzywe: cała maska z krzywych">Wynik<select id="rtMode" class="form-input"><option value="mask">maska + poprawki</option><option value="curves">same krzywe</option></select></label>
        <label class="zone-slider" title="Przez ile klatek poprawka zanika przed pierwszym i za ostatnim kluczem kształtu. 0 = nie zanika, zostaje do końca">Zanik <input type="range" id="rtReach" min="0" max="100" step="1" style="width:100%"><b id="rtReachV"></b></label>
        <div class="pp-sec">
          <div class="zp-sub rt-lh">Kształty ${window.UI ? window.UI.exportBtn('id="rtNuke"', 'Krzywe z poprawkami jako węzeł Roto do Nuke\'a: każdy kształt = warstwa. Włosy i miękkie krawędzie bierz z eksportu maski') : ''}<label class="chk" title="Pokaż na obrazie wszystkie kształty; wyłączone = tylko wybrany"><input type="checkbox" id="rtAll"> wszystkie linie</label></div>
          <div id="rtList" class="rt-list"></div>
        </div>
        <div class="pp-sec" id="rtSel">
          <label title="Nazwa warstwy">Nazwa<input id="rtName" class="form-input" maxlength="40"></label>
          <label class="zone-slider" title="Szerokość miękkiej krawędzi kształtu (px). Zmierzona na masce, możesz zmienić">Miękkość <input type="range" id="rtFeather" min="0" max="60" step="0.5" style="width:100%"><b id="rtFeatherV"></b></label>
          <div class="muted pp-hint" id="rtPts"></div>
          <div class="rt-btns"><button type="button" class="btn btn-ghost btn-xs" id="rtMeasured" title="Każdy punkt tak miękki, jak krawędź maski w tym miejscu">Miękkość z maski</button><button type="button" class="btn btn-ghost btn-xs" id="rtSame" title="Zaznaczone punkty (bez zaznaczenia: wszystkie) znów miękkie tak jak cały kształt">Jednakowa</button>
          <button type="button" class="btn btn-ghost btn-xs" id="rtSplit">✂ Podziel</button></div>
          <div id="rtSpans">
            <div id="rtRange"><div class="rt-rng" title="W których klatkach działa teraz ruch punktu (⧉)">⧉ Klatki <input type="number" id="rtRa" class="form-input"> – <input type="number" id="rtRb" class="form-input"></div>
            <div class="rt-btns"><button type="button" class="btn btn-ghost btn-xs" data-r="all">Całe ujęcie</button><button type="button" class="btn btn-ghost btn-xs" data-r="from" title="Od bieżącej klatki do końca kształtu">Od tej klatki</button>
            <button type="button" class="btn btn-ghost btn-xs" data-r="to" title="Od początku kształtu do bieżącej klatki">Do tej klatki</button><button type="button" class="btn btn-ghost btn-xs" data-r="keys" title="Od klucza przed bieżącą klatką do klucza za nią, razem z nimi">Między kluczami</button></div>
            <div class="pp-hint warn" id="rtRangeOut">Ta klatka jest poza zakresem</div></div>
            <div id="rtSpanList"></div>
          </div>
          <button type="button" class="btn btn-ghost btn-xs" id="rtZero" title="Klucz bez poprawki w tej klatce: kształt jest tu dokładnie taki jak z maski. Tak kończysz poprawkę tam, gdzie chcesz">◆ Klucz bez poprawki</button>
        </div>
      </div>
      <div class="md-run-pair"><button type="button" class="btn btn-secondary btn-sm" id="rtConvert">▶ Zamień na krzywe</button><button type="button" class="btn btn-secondary btn-sm" id="rtSave" title="Zapisz maskę z krzywych i poprawek jako wersję. Eksport robi to sam">▶ Zapisz wynik</button></div>
    </div>`;
  }
  const pos = {
    get: () => { try { return JSON.parse(localStorage.getItem('md_roto_palette') || 'null'); } catch (e) { return null; } },
    set: (q) => { try { if (q) localStorage.setItem('md_roto_palette', JSON.stringify(q)); else localStorage.removeItem('md_roto_palette'); } catch (e) { /* storage blocked */ } },
  };
  function setSl(id, v, txt) { const s = $(id); if (document.activeElement !== s || !s.matches(':active')) s.value = v; $(`${id}V`).textContent = txt; }
  function row(s) {
    const life = s.first === s.last ? `F${s.first}` : `F${s.first}–${s.last}`;
    return `<div class="rt-row${s.id === R.sel ? ' cur' : ''}${s.on ? '' : ' off'}" data-id="${s.id}" title="${esc(nameOf(s))} · ${life} · ${s.points} ${T('punktów')}">
      <input type="checkbox" data-a="on" ${s.on ? 'checked' : ''} title="${esc(T('Kształt działa w masce; wyłączony = usunięty z maski'))}">
      <i style="background:${s.color}"></i><span class="rt-n">${esc(nameOf(s))}</span>
      <span class="muted">${s.spans.length ? '⧉ ' : ''}${s.keys.length ? `◆${s.keys.length}` : ''}</span><span class="muted rt-l">${life}</span>
      <button type="button" class="rt-lock${s.lock ? ' on' : ''}" data-a="lock" title="${esc(T(s.lock ? 'Zablokowany – kliknij, żeby odblokować' : 'Zablokuj kształt przed zmianą'))}">${s.lock ? '🔒' : '🔓'}</button></div>`;
  }
  function render() {
    const box = $('rotoPalette'); if (!box) return;
    const on = inStage() && V().projectLoaded;
    box.style.display = on ? '' : 'none';
    if (!on) { clearCanvas(); return; }
    const i = R.info, ready = has();
    const src = R.src || (ready ? i.source.source : i && i.default) || '';
    const opts = SRC.map(([k, l]) => { const s = i && i.sources[k]; return `<option value="${k}"${s && s.run ? '' : ' disabled'}>${esc(T(l))}${s && s.run ? (s.ok ? '' : ' ↻') : esc(T(' – brak wyniku'))}</option>`; }).join('')
      + (ready && i.source.source === 'version' ? `<option value="version">${esc(T('wersja'))} ${esc(i.source.run)}</option>` : '');
    const sel = $('rtSrc'); if (sel.dataset.html !== opts) { sel.innerHTML = opts; sel.dataset.html = opts; }
    sel.value = src;
    const tol = R.tol ?? (ready ? i.tol : i ? i.tol_default : 5);
    setSl('rtTol', tol, `${tol} px`);
    $('rtEdit').style.display = ready ? '' : 'none';
    const st = $('rtState');
    st.className = `pp-hint ${ready && !i.source_ok ? 'warn' : 'muted'}`;
    st.textContent = !ready ? '' : !i.source_ok ? T('Maska zmieniła się po zamianie na krzywe. Zamień ponownie – poprawki przejdą na nowe krzywe.')
      : i.skipped ? T(`Pominięto drobne kształty: ${i.skipped}`) : '';
    st.style.display = st.textContent ? '' : 'none';
    const parts = R.parts ?? !!(i && i.parts), noPose = !!i && !i.pose;
    $('rtParts').checked = parts && !noPose; $('rtParts').disabled = noPose;
    $('rtPartsL').classList.toggle('off', noPose);
    const fingers = R.fingers ?? !!(i && i.fingers);
    $('rtFingers').checked = fingers && !noPose; $('rtFingers').disabled = noPose; $('rtFingersL').classList.toggle('off', noPose);
    $('rtFingersL').title = T(noPose ? 'Brak modelu Sapiens2-pose-0.4B – Doktor → Roto: części ciała → Zainstaluj' : 'Każda dłoń jako śródręcze i pięć palców – do zbliżeń. Dłoń schowana, niewyraźna albo za mała zostaje jednym kształtem. Tylko ludzie. Działa przy zamianie na krzywe, także bez podziału na części ciała');
    $('rtPartsL').title = T(noPose ? 'Brak modelu Sapiens2-pose-0.4B – Doktor → Roto: części ciała → Zainstaluj' : 'Osobne kształty: głowa z włosami, tułów, ramiona, przedramiona z dłońmi, nogi. Tylko ludzie. Działa przy zamianie na krzywe');
    const again = ready && (parts !== !!i.parts || fingers !== !!i.fingers || src !== i.source.source || tol !== i.tol || !i.source_ok);
    $('rtConvert').textContent = T(ready ? '↻ Zamień ponownie' : '▶ Zamień na krzywe');
    $('rtConvert').classList.toggle('md-next', !!i && (!ready || again));
    $('rtConvert').disabled = !i || !(i.sources[src] || {}).run;
    $('rtSave').classList.toggle('md-next', ready && !again && !i.run_ok);
    $('rtSave').disabled = !ready || i.run_ok || !i.source_ok;
    if (!ready) { place(box); return; }
    $('rtMode').value = i.mode;
    setSl('rtReach', i.reach, i.reach ? T(`${i.reach} kl.`) : T('bez zaniku'));
    $('rtAll').checked = R.showAll;
    const big = i.shapes.filter((s) => s.last - s.first + 1 >= TINY || s.keys.length || s.id === R.sel), tiny = i.shapes.filter((s) => !big.includes(s));
    const open = !!(box.querySelector('.rt-tiny') || {}).open;
    $('rtList').innerHTML = big.map(row).join('') + (tiny.length ? `<details class="rt-tiny"${open ? ' open' : ''}><summary title="${esc(T('Kształty, które żyją tylko 1–2 klatki'))}">${esc(T('Drobne'))} (${tiny.length})</summary>${tiny.map(row).join('')}</details>` : '');
    const s = shape();
    $('rtSel').style.display = s ? '' : 'none';
    if (s) {
      if (document.activeElement !== $('rtName')) { $('rtName').value = s.name; $('rtName').placeholder = nameOf({ ...s, name: '' }); }
      const pts = picked(), own = s.soft || [], w = pts.map((k) => own[k] ?? s.feather);
      const v = w.length ? Math.round(2 * w.reduce((a, b) => a + b, 0) / w.length) / 2 : s.feather;
      if (pts.length) $('rtFeather').dataset.ownUndo = '1'; else delete $('rtFeather').dataset.ownUndo;
      setSl('rtFeather', v, `${v} px`);
      $('rtPts').textContent = pts.length ? T(`Zaznaczone punkty: ${pts.length} – miękkość dotyczy tylko ich`) : own.some((x) => x != null) ? T('Część punktów ma własną miękkość') : '';
      $('rtPts').style.display = $('rtPts').textContent ? '' : 'none';
      $('rtMeasured').disabled = s.lock || !s.can_measure;
      $('rtSame').disabled = s.lock || !(pts.length ? pts : own.map((_, k) => k)).some((k) => own[k] != null);
      $('rtSplit').disabled = s.lock || s.hole || pts.length !== 2;
      $('rtSplit').title = T(s.hole ? 'Otworu nie da się podzielić' : pts.length === 2 ? 'Przetnij kształt między tymi dwoma punktami, w każdej klatce. Ctrl+Z cofa' : 'Zaznacz dwa punkty: tam przejdzie cięcie');
      const [a, b] = range(s);
      $('rtRange').style.display = R.all ? '' : 'none'; $('rtRangeOut').style.display = inRange(s) ? 'none' : '';
      for (const [id, v] of [['rtRa', a], ['rtRb', b]]) { const x = $(id); x.min = s.first; x.max = s.last; if (document.activeElement !== x) x.value = v; }
      $('rtRange').querySelector('[data-r="keys"]').disabled = !s.keys.length;
      $('rtSpanList').innerHTML = s.spans.map((q, k) => `<div class="rt-span${R.all && (q[0] ?? s.first) === a && (q[1] ?? s.last) === b ? ' cur' : ''}" data-k="${k}" title="${esc(T('Poprawka wielu klatek: klik = zmieniaj ją dalej'))}">⧉ F${q[0] ?? s.first}–${q[1] ?? s.last}<button type="button" data-x="${k}"${s.lock ? ' disabled' : ''} title="${esc(T('Usuń tę poprawkę. Klucze zostają. Ctrl+Z cofa'))}">✕</button></div>`).join('');
      $('rtZero').disabled = s.lock || curFrame() < s.first || curFrame() > s.last;
    }
    place(box);
  }
  function place(box) { if (H.placeFloating) H.placeFloating(box, $('canvasWrapper'), pos.get()); }
  function renderPanel() {
    const p = $('rotoPanel'); if (!p) return;
    const s = shape();
    p.innerHTML = !has() ? '' : `<div class="pane-section"><div class="sec-title">${esc(T('Zgodność z maską'))}</div>${shapes().filter((x) => x === s || (!s && x.last - x.first + 1 >= TINY)).slice(0, 12)
      .map((x) => `<div>${esc(nameOf(x))}: ${esc(T(`średnio ${x.err[0]} px, najgorzej ${x.err[1]} px`))} <a href="#" data-f="${x.err[2]}">F${x.err[2]}</a></div>`).join('')}</div>`;
    p.querySelectorAll('a[data-f]').forEach((a) => a.addEventListener('click', (e) => { e.preventDefault(); V().goToFrame(+a.dataset.f); }));
  }
  let toolsFor = '';
  function renderAll() {
    const k = `${inStage()}|${has()}|${R.all}`;                          // the rail's tools come with the curves
    if (k !== toolsFor) { toolsFor = k; if (H.updateDrawTools) H.updateDrawTools(); }
    render(); renderPanel(); renderLane(); if (H.updateDelKey) H.updateDelKey(); }

  // ------------------------------------------------------------------------------------------------ state
  function reset() {
    if (R.obj !== obj()) Object.assign(R, { sel: null, range: null, undo: [], src: null, tol: null, parts: null, fingers: null, last: {}, curves: {}, shown: {} });
    R.obj = obj(); R.info = null;
    if (H) renderAll();
  }
  async function load() {
    const o = obj(); if (!o) { R.info = null; renderAll(); return; }
    let d = null; try { d = await H.api('GET', url()); } catch (e) { /* no plate yet */ }
    if (o !== obj()) return;
    take(d);
  }
  function take(info) {
    if (!info) { R.info = null; renderAll(); return; }
    if (!R.info || R.info.sig !== info.sig) R.curves = {};
    R.info = info;
    if (!shape()) R.sel = info.ready && info.shapes.length ? info.shapes[0].id : null;
    renderAll(); V().render();
  }
  async function put(path, body, verb = 'PUT') {
    const o = obj();
    const r = await H.api(verb, url(path), body);
    if (o === obj()) take(r.info || r);
    H.loadStages().catch(() => {});
    return r;
  }
  function select(id) { if (id === R.sel) return; R.sel = id; if (ed) ed.pick(null, []); renderAll(); V().render(); }

  const picked = () => (ed && R.sel ? ed.selected(R.sel) : []);
  // softness of single points and cuts: undone here, in one row with the keys
  async function setSoft(body, what) {
    const s = shape(), prev = s.soft || [];
    await put(`/shapes/${s.id}`, body);
    R.undo.push({ obj: obj(), id: s.id, put: [`/shapes/${s.id}`, { widths: prev }, 'PUT'], what: 'miękkość punktów' });
    H.status(T(what), 'ok');
  }
  async function split() {
    const s = shape(), [a, b] = picked();
    await put(`/shapes/${s.id}/split`, { a, b, frame: curFrame() }, 'POST');
    R.undo.push({ obj: obj(), id: s.id, put: ['/unsplit', undefined, 'POST'], what: 'podział kształtu' });
    ed.pick(null, []); R.curves = {}; R.shown = {}; renderAll(); V().render();
    H.status(T(`${nameOf(s)}: podzielony na dwa kształty. Ctrl+Z cofa`), 'ok');
  }

  // points added / taken out in every frame, the correction of all frames
  async function editPoints(id, body, what) {
    try {
      const r = await put(`/shapes/${id}/points`, body, 'POST');
      R.undo.push({ obj: obj(), id, put: ['/undo_points', { token: r.token }, 'POST'], what: 'zmiana punktów' });
      R.curves = {}; ed.pick(id, r.point == null ? [] : [r.point]); render();
      H.status(T(what), 'ok');
    } catch (e) { H.status(T(`Nie zmieniono punktów: ${e.message}`), 'err'); H.toast(T(`Nie zmieniono punktów: ${e.message}`), 5000); }
    V().render();
  }
  async function setAll(id, body, what) {
    try {
      const r = await put(`/shapes/${id}/spans`, body);
      R.undo.push({ obj: obj(), id, put: [`/shapes/${id}/spans`, { spans: r.prev }, 'PUT'], what: 'poprawka wielu klatek' });
      H.status(T(what), 'ok');
      return true;
    } catch (e) { H.status(T(`Nie zapisano poprawki: ${e.message}`), 'err'); H.toast(T(`Nie zapisano poprawki: ${e.message}`), 5000); R.curves = {}; V().render(); return false; }
  }
  // the frames a drag changes while ⧉ is on: R.range [a, b], null = the shape's whole life
  const range = (s = shape()) => (R.range ? [Math.max(s.first, Math.min(s.last, R.range[0])), Math.max(s.first, Math.min(s.last, R.range[1]))] : [s.first, s.last]);
  const inRange = (s = shape(), f = curFrame()) => { const [a, b] = range(s); return f >= a && f <= b; };
  function toggleAll() {
    R.all = !R.all; renderAll();
    const s = shape(), [a, b] = s ? range(s) : [0, 0];
    H.status(T(R.all && s ? `Ruch punktu zmienia go w klatkach F${a}–F${b} (F wyłącza)` : 'Bieżąca klatka: ruch punktu = klucz tej klatki'), R.all ? 'warn' : 'ok');
  }
  function setRange(a, b) {
    const s = shape(); a = Math.max(s.first, Math.min(s.last, Math.round(a))); b = Math.max(s.first, Math.min(s.last, Math.round(b)));
    if (a > b) [a, b] = [b, a];
    R.range = a === s.first && b === s.last ? null : [a, b];
    renderAll();
  }
  function pickRange(kind) {
    const s = shape(), f = Math.max(s.first, Math.min(s.last, curFrame()));
    if (kind === 'all') setRange(s.first, s.last);
    else if (kind === 'from') setRange(f, s.last);
    else if (kind === 'to') setRange(s.first, f);
    else {
      const before = s.keys.filter((k) => k <= f), after = s.keys.filter((k) => k > f);
      setRange(before.length ? before[before.length - 1] : s.first, after.length ? after[0] : s.last);
    }
  }
  function selectAll() {
    const s = shape(), c = s && !s.lock && frameCurves().find((x) => x.id === s.id); if (!c) return;
    if (H.S.tool !== 'rt_edit') H.setTool('rt_edit');
    ed.pick(s.id, c.spline.pts.map((_, i) => i)); V().render();
  }

  // ------------------------------------------------------------------------------------------------ keys
  const kpath = (id, f) => `/shapes/${id}/keys/${f}`;
  async function setKey(id, f, body, what) {
    try {
      const r = await put(kpath(id, f), body);
      R.undo.push({ id, f, prev: r.prev, obj: obj() }); if (R.undo.length > 200) R.undo.shift();
      H.status(T(`F${f}: ${what}`), 'ok');
      return true;
    } catch (e) { H.status(T(`Nie zapisano klucza F${f}: ${e.message}`), 'err'); H.toast(T(`Nie zapisano klucza F${f}: ${e.message}`), 5000); R.curves = {}; V().render(); return false; }
  }
  async function deleteKeysAt(f) {
    const s = shape();
    if (!s || !hasKey(f)) { H.status(T(`F${f}: brak klucza tego kształtu`), 'warn'); return false; }
    try { const r = await put(kpath(s.id, f), undefined, 'DELETE'); R.undo.push({ id: s.id, f, prev: r.prev, obj: obj() }); H.status(T(`F${f}: klucz usunięty (Ctrl+Z cofa)`), 'ok'); return true; }
    catch (e) { H.status(T(`Nie usunięto klucza F${f}: ${e.message}`), 'err'); return false; }
  }
  async function undo() {
    const u = R.undo.pop(); if (!u || u.obj !== obj() || !shape(u.id)) return false;
    try {
      if (u.put) { await put(...u.put); if (ed) ed.pick(null, []); H.status(T(`Cofnięto: ${T(u.what)}`), 'ok'); return true; }
      if (u.prev) await put(kpath(u.id, u.prev.frame), { off: u.prev.off }); else await put(kpath(u.id, u.f), undefined, 'DELETE');
      R.sel = u.id; renderAll();
      if (curFrame() !== u.f) V().goToFrame(u.f);
      H.status(T(`Cofnięto zmianę klucza F${u.f}`), 'ok');
    } catch (e) { H.status(T(`Cofanie: ${e.message}`), 'err'); }
    return true;
  }
  // copy / paste (objects.js, user decision 2026-12-26: only within the same shape): Ctrl+V = the shape as it stands in that
  // frame, at the same place of the image (a held picture whose matte came out differently); Shift+Ctrl+V = the correction alone
  function copyKeyAt(f) {
    const s = shape(); if (!s || f < s.first || f > s.last) return null;
    return { kind: 'roto', owner: s.id, label: nameOf(s), merge: true, data: { f },
             mergeLabel: T(`◇ Wklej samą poprawkę z F${f}   Shift+Ctrl+V`), mergeTitle: T('Sama poprawka, nałożona na kształt z maski w tej klatce – jedzie za obiektem') };
  }
  async function pasteKeyAt(f, clip, merge) { return setKey(clip.owner, f, { copy_from: clip.data.f, as_shape: !merge }, `wklejono z F${clip.data.f}. Ctrl+Z cofa`); }

  // ------------------------------------------------------------------------------------------------ the matte (Alpha / Comp / export)
  function matte(f) {
    if (!has()) { H.S.matteNote = T('Maska nie jest jeszcze zamieniona na krzywe'); return null; }
    if (!covers(f)) { H.S.matteNote = T(`Krzywe nie obejmują klatki ${f}`); return null; }
    const key = `${obj()}_roto_${R.info.sig}_${f}`;
    const al = H.loadOverlay(key, url(`/frame/${f}?c=${R.info.sig}`)), l = R.live;
    H.S.matteNote = '';
    if (l && l.f === f && l.obj === obj() && l.pic) {
      if (l.on || l.sig === R.info.sig || !al) return l.pic;      // a point is being dragged, or its key is not written / drawn yet
      R.live = null;
    }
    if (al === 'missing') { H.S.matteNote = T(`Brak maski z krzywych w klatce ${f}`); return null; }
    if (al) return (R.last[f] = { img: al, key, kind: 'alpha', run: 'Roto' });
    return R.last[f] || 'loading';           // the previous picture of the frame until the corrected one is here
  }
  function hud(f) {
    if (!has()) return T('Maska: jeszcze niezamieniona na krzywe');
    return T(R.info.mode === 'curves' ? 'Maska: Roto – same krzywe' : 'Maska: Roto – maska + poprawki') + (hasKey(f) ? T(' · klucz w tej klatce') : '');
  }

  // while a point is dragged the matte follows it (Alpha / Comp): one picture at a time, always of the newest curve; nothing is
  // written before the button goes up
  function live(id, spline) {
    const f = curFrame();
    if (!['alpha', 'comp'].includes(H.S.view)) return;
    if (!R.live || !R.live.on) R.live = { obj: obj(), f, on: true, sig: R.info.sig };
    R.live.next = { id, body: JSON.stringify({ sid: id, spline }) };
    liveNext(R.live);
  }
  async function liveNext(l) {
    if (l.busy || !l.next) return;
    const { body } = l.next; l.next = null; l.busy = true;
    try {
      const r = await fetch(`/api/object/${encodeURIComponent(l.obj)}/roto/live/${l.f}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body });
      if (r.ok) {
        const src = URL.createObjectURL(await r.blob()), img = new Image();
        img.src = src;
        try { await img.decode(); } finally { URL.revokeObjectURL(src); }
        if (R.live === l && l.obj === obj()) { l.pic = { img, key: `${l.obj}_rotolive${++liveN}_${l.f}`, kind: 'alpha', run: 'Roto' }; R.last[l.f] = l.pic; V().render(); }
      }
    } catch (e) { /* the matte comes with the key */ }
    l.busy = false;
    if (R.live === l && l.on) liveNext(l);
  }
  let liveN = 0;

  // ------------------------------------------------------------------------------------------------ curves on the image
  const scale = () => { const im = V().getCurrentImage(), pd = V().projectData; return im && pd ? im.width / pd.plate_w : 0; };
  function clearCanvas() { if (cv) cv.getContext('2d').clearRect(0, 0, cv.width, cv.height); }
  async function pump() {     // one request at a time, always for the frame under the playhead
    if (R.busy || !inStage() || !has()) return;
    const f = curFrame(), o = obj(), sig = R.info.sig;
    if (R.curves[f] || !covers(f)) return;
    R.busy = true;
    try {
      const d = await H.api('GET', url(`/curves/${f}`));
      if (o === obj() && has() && sig === R.info.sig && !(ed && ed.drag)) R.curves[f] = R.shown[f] = d.shapes;
    } catch (e) { R.curves[f] = []; }
    R.busy = false;
    if (inStage()) V().render();
  }
  const frameCurves = () => (has() && covers(curFrame()) ? R.curves[curFrame()] || R.shown[curFrame()] || [] : []);
  function layers() {
    return frameCurves().filter((c) => { const s = shape(c.id); return s && (c.id === R.sel || (R.showAll && s.on)); })
      .map((c) => { const s = shape(c.id); return { id: c.id, spline: c.spline, color: s.color, dash: s.on ? [] : [5, 4], editable: c.id === R.sel && !s.lock }; })
      .sort((a, b) => (a.id === R.sel) - (b.id === R.sel));
  }
  const TOOL = { rt_edit: 'edit', rt_tangent: 'tangent', rt_add: 'add', rt_remove: 'remove' };
  function draw() {
    if (!cv) return;
    const c = V().canvas;
    if (cv.width !== c.width || cv.height !== c.height) { cv.width = c.width; cv.height = c.height; }
    if (!inStage() || !has() || !scale()) { clearCanvas(); return; }
    ed.draw(); pump();
  }
  // a point with its own softness: a short line across the curve, as long as its soft edge is wide
  function drawSoft(ctx) {
    const s = shape(), c = frameCurves().find((x) => x.id === R.sel); if (!s || !c || !s.soft) return;
    ctx.strokeStyle = 'rgba(255,255,255,.8)'; ctx.lineWidth = 1.5;
    c.spline.pts.forEach((q, i) => {
      const w = s.soft[i]; if (w == null) return;
      let d = [q.out[0] - q.in[0], q.out[1] - q.in[1]]; const l = Math.hypot(...d) || 1; d = [-d[1] / l * w / 2, d[0] / l * w / 2];
      const a = ed.o.toScreen([q.p[0] - d[0], q.p[1] - d[1]]), b = ed.o.toScreen([q.p[0] + d[0], q.p[1] + d[1]]);
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    });
  }
  const geo = (sp) => JSON.stringify(sp.pts.map((q) => [q.p, q.in, q.out]));
  function makeEditor() {
    const host = V().canvas;
    cv = document.createElement('canvas'); cv.className = 'roto-canvas';
    host.parentNode.insertBefore(cv, host.nextSibling);
    const S = () => { const v = V(); return [scale() * v.zoom, v.panX, v.panY]; };
    ed = new window.MD_CURVES.Editor({
      canvas: cv, events: host, fixed: true, handleR: 3.5, layers, afterDraw: drawSoft,
      box: () => { const s = shape(); return s && !s.lock ? s.id : null; }, onSelect: () => render(),
      toScreen: (p) => { const [k, x, y] = S(); return [p[0] * k + x, p[1] * k + y]; },
      toImage: (x0, y0) => { const [k, x, y] = S(); return [(x0 - x) / k, (y0 - y) / k]; },
      tool: () => TOOL[H.S.tool] || 'edit',
      onHover: (c) => { host.style.cursor = c || (H.S.tool === 'rt_edit' ? 'default' : host.style.cursor); },
      onAdd: (id, after, t) => { if (!R.editing) { R.editing = true; editPoints(id, { after, t }, 'Punkt dodany w każdej klatce. Ctrl+Z cofa').finally(() => { R.editing = false; }); } },
      onRemove: (id, i) => { if (!R.editing) { R.editing = true; editPoints(id, { remove: i }, 'Punkt usunięty w każdej klatce. Ctrl+Z cofa').finally(() => { R.editing = false; }); } },
      enabled: () => !!TOOL[H.S.tool] && inStage() && !!R.curves[curFrame()] && !!scale(),     // never on curves of an older state
      onChange: (id, sp, final) => {
        if (!final) { live(id, sp); return; }
        if (R.live) R.live.on = false;
        const f = curFrame(), was = R.down && R.down.geo;
        if (was && was === geo(sp)) { R.live = null; return; }              // a click on a point is no key
        (R.all ? setAll(id, { frame: f, spline: sp, a: range()[0], b: range()[1] }, `Zmienione w klatkach F${range()[0]}–F${range()[1]}. Ctrl+Z cofa`) : setKey(id, f, { spline: sp }, 'klucz kształtu zapisany. Ctrl+Z cofa')).then((ok) => { if (!ok) { R.live = null; V().render(); } });
      },
    });
    // what the shape looked like at the press; a plain click on the line of another shape selects it
    host.addEventListener('pointerdown', (e) => {                          // comes before the editor's mousedown
      if (e.button !== 0 || !inStage()) return;
      const c = frameCurves().find((x) => x.id === R.sel);
      R.down = { x: e.clientX, y: e.clientY, geo: c && geo(c.spline) };
    }, true);
    host.addEventListener('click', (e) => {
      if (!inStage() || !TOOL[H.S.tool] || !R.down || Math.hypot(e.clientX - R.down.x, e.clientY - R.down.y) > 4 || e.altKey) return;
      const { s } = ed.evPos(e), on = ed.hit(s);
      if ((H.S.tool === 'rt_add' && on) || ed.frameHit(s)) return;          // the click added a point / held the frame
      if (on && on.type !== 'curve') return;                                // a point of the selected shape
      let best = null, d = 9;
      for (const l of layers()) for (const p of window.MD_CURVES.sample(l.spline, 3 / Math.max(0.05, S()[0])).xy) {
        const q = ed.o.toScreen(p), r = Math.hypot(q[0] - s[0], q[1] - s[1]);
        if (r < d - (l.id === R.sel ? 0 : 1)) { d = r; best = l.id; }
      }
      if (best) select(best);
    });
  }

  // ------------------------------------------------------------------------------------------------ timeline
  function renderLane() {
    let lane = $('timelineRoto');
    if (!lane) {
      const keys = $('timelineKeys'); if (!keys) return;
      lane = H.el('<div class="timeline-zones" id="timelineRoto" title="Klucze wybranego kształtu Roto: klik = skok, PPM = kopiuj / wklej / usuń"></div>');
      keys.parentNode.insertBefore(lane, keys);
    }
    const v = V(), s = shape(), on = inStage() && has() && s;
    lane.style.display = on ? 'block' : 'none'; lane.innerHTML = '';
    if (!on) return;
    const n = Math.max(1, v.lastFrame - v.firstFrame), x = (f) => 100 * (f - v.firstFrame) / n;
    const bar = document.createElement('div');
    bar.className = 'rt-life'; bar.style.left = `${x(s.first)}%`; bar.style.width = `${Math.max(0.3, x(s.last) - x(s.first))}%`; bar.style.background = s.color;
    lane.appendChild(bar);
    if (R.all) {
      const [a, b] = range(s), r = document.createElement('div');
      r.className = 'rt-range'; r.style.left = `${x(a)}%`; r.style.width = `${Math.max(0.3, x(b) - x(a))}%`;
      lane.appendChild(r);
    }
    for (const { f, of } of window.MD_HELD ? window.MD_HELD.marks(s.keys) : s.keys.map((k) => ({ f: k, of: k }))) {
      const d = document.createElement('div'), zero = s.zero.includes(of);
      d.className = `zone-key rt-key${f === v.currentFrame ? ' cur' : ''}`;
      d.style.left = `${x(f)}%`; d.style.background = zero ? 'transparent' : s.color; d.style.borderColor = s.color;
      d.title = T(zero ? `F${f}: klucz bez poprawki · klik = skok · PPM = menu` : `F${f}: klucz kształtu · klik = skok · PPM = menu`);
      d.addEventListener('click', (e) => { e.stopPropagation(); v.goToFrame(f); });
      d.addEventListener('contextmenu', (e) => { e.preventDefault(); e.stopPropagation(); H.keyMenu(d, f, () => deleteKeysAt(f)); });
      if (H.clipFrame && f === H.clipFrame() && H.S.keyClip.kind === 'roto' && H.S.keyClip.owner === s.id) d.classList.add('clip-src');
      lane.appendChild(d);
    }
  }

  // ------------------------------------------------------------------------------------------------ wiring
  async function convert() {
    const body = { source: $('rtSrc').value, tol: +$('rtTol').value, parts: $('rtParts').checked, fingers: $('rtFingers').checked };
    if (body.source === 'version') body.run = R.info.source.run;
    const r = await H.api('POST', url('/convert'), body);
    R.src = R.tol = R.parts = R.fingers = null; if (ed) ed.pick(null, []); R.undo = []; R.last = {}; R.shown = {}; R.curves = {};
    take(r.info);
    H.toast(T(`Maska zamieniona na krzywe – kształty: ${r.shapes}`) + (r.kept_keys ? T(`, przeniesione klucze: ${r.kept_keys}`) : ''), 4000);
    if (r.lost_keys) H.status(T(`Nie przeniesiono kluczy: ${r.lost_keys} – ich kształtów nie ma już w masce. Poprzednie krzywe są w folderze roto/previous obiektu`), 'warn');
    if (body.fingers && !r.hands) H.status(T('Nie widzę dłoni dość dużej i wyraźnej – palce zostały w kształcie przedramienia'), 'warn');
    H.loadStages().catch(() => {});
  }
  function wire() {
    const run = (id, fn) => H.run(id, fn);
    const exp = (program) => () => H.api('POST', url('/export'), { program });
    $('rtNuke').addEventListener('click', () => window.UI.exportMenu($('rtNuke'), { what: 'Roto', status: (t, k) => H.status(t, k), get: exp('nuke'), getAe: exp('ae'), also: [
      { label: '⧉ Resolve (Fusion) – do schowka', title: 'Węzły Polygon do strony Fusion: Ctrl+V w grafie węzłów. Jedna miękkość na kształt', get: exp('fusion'), clip: true },
      { label: '💾 Resolve (Fusion) – plik .setting', title: 'Węzły Polygon jako plik .setting: przeciągnij go do grafu węzłów na stronie Fusion', get: exp('fusion') },
      { label: '⧉ Nuke – klucz w każdej klatce', title: 'Zwykły węzeł Roto bez przycisku i wyrażeń: klucz w każdej klatce. Do schowka i jako plik .nk', get: exp('nuke_all'), clip: true },
    ], off: has() ? '' : T('Maska nie jest jeszcze zamieniona na krzywe') }));
    $('rtSrc').addEventListener('change', () => { R.src = $('rtSrc').value; render(); });
    $('rtTol').addEventListener('input', () => { R.tol = +$('rtTol').value; render(); });
    $('rtFingers').addEventListener('change', () => { R.fingers = $('rtFingers').checked; render(); });
    $('rtParts').addEventListener('change', () => { R.parts = $('rtParts').checked; render(); });
    $('rtConvert').addEventListener('click', () => run('rtConvert', convert));
    $('rtSave').addEventListener('click', () => run('rtSave', async () => { const r = await put('/save', undefined, 'POST'); H.status(T(`Zapisano wersję ${r.run} z krzywych`), 'ok'); }));
    $('rtMode').addEventListener('change', () => run('rtMode', () => put('', { mode: $('rtMode').value })));
    $('rtReach').addEventListener('input', () => { $('rtReachV').textContent = +$('rtReach').value ? T(`${$('rtReach').value} kl.`) : T('bez zaniku'); });
    $('rtReach').addEventListener('change', () => run('rtReach', () => put('', { reach: +$('rtReach').value })));
    $('rtAll').addEventListener('change', () => { R.showAll = $('rtAll').checked; try { localStorage.setItem('md_roto_all', R.showAll ? '1' : '0'); } catch (e) { /* storage blocked */ } V().render(); });
    $('rtName').addEventListener('change', () => run('rtName', () => put(`/shapes/${R.sel}`, { name: $('rtName').value })));
    $('rtName').addEventListener('keydown', (e) => { if (e.key === 'Enter') $('rtName').blur(); });
    $('rtFeather').addEventListener('input', () => { $('rtFeatherV').textContent = `${$('rtFeather').value} px`; });
    $('rtFeather').addEventListener('change', () => run('rtFeather', () => { const feather = +$('rtFeather').value, points = picked();
      return points.length ? setSoft({ feather, points }, `Miękkość ${points.length} pkt: ${feather} px. Ctrl+Z cofa`) : put(`/shapes/${R.sel}`, { feather }); }));
    $('rtMeasured').addEventListener('click', () => run('rtMeasured', () => setSoft({ soft: 'measured' }, 'Miękkość punktów wzięta z maski. Ctrl+Z cofa')));
    $('rtSame').addEventListener('click', () => run('rtSame', () => setSoft({ soft: 'same', points: picked() }, 'Miękkość taka jak w całym kształcie. Ctrl+Z cofa')));
    $('rtSplit').addEventListener('click', () => run('rtSplit', split));
    $('rtRange').querySelectorAll('[data-r]').forEach((b) => b.addEventListener('click', () => pickRange(b.dataset.r)));
    for (const id of ['rtRa', 'rtRb']) $(id).addEventListener('change', () => { const [a, b] = range(); setRange($('rtRa').value === '' ? a : +$('rtRa').value, $('rtRb').value === '' ? b : +$('rtRb').value); });
    $('rtSpanList').addEventListener('click', (e) => {
      const x = e.target.closest('[data-x]'), k = e.target.closest('[data-k]'), s = shape(); if (!k) return;
      if (x) { run('rtSpans', () => setAll(s.id, { remove: +x.dataset.x }, 'Usunięto poprawkę wielu klatek. Ctrl+Z cofa')); return; }
      const q = s.spans[+k.dataset.k]; R.all = true; setRange(q[0] ?? s.first, q[1] ?? s.last);
    });
    $('rtZero').addEventListener('click', () => run('rtZero', () => setKey(R.sel, curFrame(), { zero: true }, 'klucz bez poprawki. Ctrl+Z cofa')));
    $('rtList').addEventListener('click', (e) => {
      const r = e.target.closest('.rt-row'); if (!r) return;
      const id = r.dataset.id, a = e.target.dataset.a, s = shape(id);
      if (a) { run('rtList', () => put(`/shapes/${id}`, { [a]: !s[a] })); return; }
      select(id);
      if (curFrame() < s.first || curFrame() > s.last) V().goToFrame(s.first);
    });
    window.addEventListener('md-frame', () => { if (inStage()) { render(); renderLane(); } });
    window.addEventListener('md-held', () => renderLane());
  }
  function init(hooks) {
    H = hooks;
    const w = $('canvasWrapper'); if (!w) return;
    if (window.UI) window.UI.infoText('md-roto-howto', { title: 'Roto – jak to działa', html: HOWTO });
    const p = H.el(paletteHtml()); w.appendChild(p);
    if (H.makeFloating) H.makeFloating(p, w, '.pp-head', pos);
    makeEditor(); wire();
    window.MD_ROTO.ready = true;
  }
  window.MD_ROTO = {
    init, load, reset, draw, undo, deleteKeysAt, copyKeyAt, pasteKeyAt, renderLane, matte, hud, has,
    toggleAll, selectAll, get all() { return R.all; },
    keyKinds: () => ['roto'], ownerOf: () => R.sel, hasKeyAt: (f) => hasKey(f),
    unsavedOnly: () => has() && R.info.source_ok,
    onShow() { load(); }, onStage() { if (inStage() || $('rotoPalette').style.display !== 'none') renderAll(); }, onStages() { if (inStage()) load(); },
    get state() { return R; }, get editor() { return ed; },
  };
})();
