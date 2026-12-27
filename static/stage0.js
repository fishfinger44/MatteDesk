// MatteDesk – Copyright (C) 2026 Lech Gruszewski
// SPDX-License-Identifier: GPL-3.0-or-later
// static/stage0.js – the „Plate'y” view (UI v4, docs/PLAN_UI_PROSTY.md section 2; before: stage 0 of the bar). Opened by
// window.MD.openPlatesView(plate) – „Przejrzyj →” of the project dialog's repair (static/plate_repair.js) or
// „Projekt → Plate'y…” – never through the stage bar (A3 removes stage 0 from it). Organised per plate (bar under the header: Beauty /
// Clear plate / Backlit / Głębia; the actions on the floating palette): the repair chain's steps of the plate, then its review sections.
// Former header: shot level: plates & proxies, agreement of clear plate / backlit with beauty
// (compare on the canvas: A/B, wipe, difference, contours; measure; preview "po dopasowaniu" without writing files;
// then the user decides to write <plate>_align), cleaning (deflicker / denoise – any plate), camera 2D, depth.
// Alignment applies only to the auxiliary plates (that is what it is for); nothing is ever cut out of them.
(function () {
  const $ = (id) => document.getElementById(id);
  const V = () => window.viewer;
  const AUX = ['cleanplate', 'backlit'];
  const LABEL = { beauty: 'Beauty (X1)', cleanplate: 'Clear plate (tło)', clean_plate: 'Clear plate (tło)', backlit: 'Backlit (X2)', depth: 'Głębia' };
  const label = (n) => LABEL[n] || (n.endsWith('_align') ? `${LABEL[n.slice(0, -6)] || n.slice(0, -6)} · wyrównany` : n);
  let info = null;          // /api/project/stages
  let aux = null;           // auxiliary plate shown in the compare section
  let report = null;        // Align_<aux>.json (report dict) or null
  // UI v4 view per plate: the tab shown (beauty | cleanplate | backlit | depth) + the repair chain (GET /api/plate/chain)
  const PV_KINDS = ['beauty', 'cleanplate', 'backlit', 'depth'];
  const PV_LABEL = { beauty: 'Beauty', cleanplate: 'Clear plate', backlit: 'Backlit', depth: 'Głębia' };
  let pv = 'beauty';
  let chainSt = null;
  window.UI.infoText('pv.align', { title: 'Zgodność z beauty', html: `Z clear plate'u i backlitu nic nie wycinamy – służą jako miarka krawędzi (clear plate) i źródło sylwetki (backlit). Motion control potrafi nie trzymać ruchu między przejazdami: sprawdź, czy plate pasuje do beauty, a jeśli nie – „Zmierz dopasowanie” i obejrzyj wynik, zanim zapiszesz <code>_align</code>.<br><br>
    Plate'y i przyciski porównań (Plate / A/B / Wipe / Różnica / Kontury) są w rzędzie pod górnym paskiem, pod wyborem plate'ów (lewy ↔ prawy). Pomiar dotyczy clear plate'u / backlitu wybranego w zakładce.<br><br>
    <b>Backlit</b> to ten sam przebieg kamery co beauty – z założenia 1:1, bez wyrównania; pomiar tylko po zaznaczeniu „zmierz mimo to”.` });

  const pane = window.MD.el(`<div class="stage-pane" data-stage="0">
    <div class="pane-title pv-title"><span>🔧 Naprawa plate'ów <span class="muted">(ujęcie)</span></span>
      <button class="btn btn-ghost btn-xs" id="p0Manage" title="Plate'y projektu: dodaj, podmień albo usuń plate (okno projektu)">⚙ Plate'y…</button></div>
    <div class="pane-section pv-file" data-pv="beauty,cleanplate,backlit,depth">
      <div id="p0Plates"></div>
    </div>
    <div class="pv-chain" id="pvChain"></div>
    <div class="pane-section" id="p0QaSec" data-pv="beauty,cleanplate,backlit">
      <div class="sec-title">Wynik kontroli klatek</div>
      <div class="row"><label style="display:none">Plate<select id="p0QaPlate" class="form-input input-sm"></select></label>
        <button class="btn btn-secondary btn-sm" id="p0QaSource" style="display:none">↺ Zmień naprawę</button></div>
      <div id="p0QaText" class="muted"></div>
      <canvas id="p0QaChart" class="p0qa-chart" height="64" style="display:none"></canvas>
      <div id="p0QaList" class="p0qa-list"></div>
      <div id="p0QaPrev" class="p0qa-prev" style="display:none">
        <figure><img id="p0QaBefore" alt=""><figcaption id="p0QaBeforeL">przed</figcaption></figure>
        <figure><img id="p0QaAfter" alt=""><figcaption id="p0QaAfterL">po</figcaption></figure>
      </div>
      <div class="row"><button class="btn btn-secondary btn-sm" id="p0QaAccept" style="display:none">✔ Przyjmij propozycje</button></div>
    </div>
    <div class="pane-section" id="p0AlignSec" data-pv="cleanplate,backlit">
      <div class="sec-title">Wynik i opcje pomiaru</div>
      <div class="status-card" id="p0AlignCard" style="display:none"><div id="p0AlignText" class="muted"></div></div>
      <label class="chk" id="p0BacklitForceL" style="display:none" title="Backlit (X2) to ten sam przebieg kamery motion control co beauty – z założenia jest 1:1, różnice to szum światła, nie przesunięcie (decyzja użytkownika 2026-11-03). Pomiar tylko na jawne życzenie"><input type="checkbox" id="p0BacklitForce" title="Zmierz backlit mimo założenia 1:1 z beauty"> Backlit: zmierz mimo to (domyślnie 1:1 z beauty, bez wyrównania)</label>
      <label class="chk" id="p0ResidualL" title="Mapa reszty wyrównania na tej klatce: korelacja łatek 64 px co 48 px między beauty a plate'em PO dopasowaniu (pełna rozdzielczość, bez obiektów wykluczonych). Niebieski = 0 px, czerwony ≥ 1 px, przezroczysty = bez tekstury / wykluczone. Pokazuje, gdzie wyrównanie jest słabe (paralaksa, ruch planu)"><input type="checkbox" id="p0Residual" title="Pokaż mapę reszty wyrównania na bieżącej klatce"> Mapa reszty <span id="p0ResidualInfo" class="muted"></span></label>
      <!-- layout 2026-11-10 (user: „uporządkuj tę paletę”): blocks stacked, one control per line where it was squeezed -->
      <div class="p0-block">
        <div class="p0-block-t">Wykluczenia z pomiaru</div>
        <div class="p0-line" id="p0ExclRow">
          <label class="chk" title="Pomiar omija rdzenie + poprawki (rdzeń SAM 3.1 + pędzel) zaznaczonych obiektów na KAŻDEJ klatce, poszerzone o podany margines (cienie kontaktowe, miękkie krawędzie); obszar statyczny modelu lokalnego liczony ze wszystkich klatek kotwicznych. Zmiana maski obiektu po pomiarze = „Zmierz ponownie”"><input type="checkbox" id="p0ExclObj" checked title="Omijaj rdzenie + poprawki zaznaczonych obiektów (na każdej klatce)"> Wyklucz obiekty</label>
          <label class="p0-inline" title="Margines wokół maski obiektu w px plate'u (domyślnie 32)">margines +<input type="number" id="p0ExclDilate" class="input-sm p0-excl-px" value="32" min="0" max="400" step="4" title="Margines wokół maski obiektu w px plate'u (domyślnie 32)"> px</label>
        </div>
        <div id="p0ExclList" class="p0-excl-list muted"></div>
        <div class="p0-line" id="p0ExclBoxRow">
          <button class="btn btn-secondary btn-sm" id="p0ExclRect" title="Prostokąt wykluczony z pomiaru (np. obszar bez rdzenia, nieostry pierwszy plan): kliknij, potem przeciągnij na obrazie">▭ Prostokąt wykluczenia</button>
          <span id="p0ExclRectInfo" class="muted"></span>
          <button class="btn btn-secondary btn-xs" id="p0ExclRectClear" title="Usuń prostokąt wykluczenia" style="display:none">✕</button>
        </div>
      </div>
      <div class="p0-block">
        <div class="p0-block-t">Pomiar</div>
        <div class="p0-grid2">
          <label class="p0-inline" title="Gdzie liczyć wyrównanie: Auto = GPU (Python ComfyUI), gdy działa i ComfyUI nic nie liczy, inaczej CPU (wszystkie rdzenie)">Liczenie<select id="p0Device" class="input-sm" title="Gdzie liczyć wyrównanie: Auto / GPU / CPU">
            <option value="">Auto</option><option value="gpu">GPU</option><option value="cpu">CPU</option>
          </select></label>
          <label class="p0-inline" title="Czy kamera stała nieruchomo w obu przejazdach (beauty i ten plate). Nieruchoma = jedno dopasowanie dla całego ujęcia z mediany klatek kotwicznych (kilka razy szybciej, odporne na szum). Ruchoma = osobne śledzenie każdej klatki (CoTracker3; najdokładniej, wolniej). Auto = decyzja z drgania modeli między klatkami (próg 0,5 px) dla CAŁEGO mierzonego zakresu – ujęcie mieszane (kamera stoi, potem rusza) auto traktuje jak ruchome">Kamera<select id="p0Lock" class="input-sm" title="Kamera w obu przejazdach: auto / nieruchoma / ruchoma – opis wyboru pod spodem">
            <option value="auto">auto</option><option value="on">nieruchoma</option><option value="off">ruchoma</option>
          </select>${window.UI.infoBtn('pv.lock', 'Kamera: auto / nieruchoma / ruchoma')}</label>
        </div>
        <label class="chk" title="Motion control: clear plate z drugiego przejazdu ma zwykle stałe przesunięcie kamery – wystarczy Transform / CornerPin. Zaznaczone = bez modelu lokalnego (siatka / STMap), plate nie jest zniekształcany warpem; reszta, którą poprawiłaby siatka, zostaje i jest podana w raporcie"><input type="checkbox" id="p0GlobalOnly" title="Tylko Transform / CornerPin, bez warpa siatką"> Tylko transform (bez warpa)</label>
        <label class="chk" title="Opcja (krok 6a): po modelu globalnym i lokalnym zmierz resztę na punktach kontrolnych w pełnej rozdzielczości na klatkach kotwicznych (jak „Mapa reszty”); ta reszta decyduje też, czy liczyć model lokalny. Kilka sekund na klatkę kotwiczną"><input type="checkbox" id="p0FullCheck" title="Reszta w pełnej rozdzielczości na kotwicach (wolniej, uczciwiej)"> Reszta w pełnej rozdzielczości</label>
        <button class="btn btn-secondary btn-sm" id="p0Nk" disabled title="Group Align_<plate> do Nuke'a (Transform / CornerPin / STMap z siatki wg metody)">💾 Zapisz .nk</button>
      </div>
    </div>
    <div class="pane-section" data-pv="beauty">
      <div class="sec-title">Plate do maskowania ${window.UI.infoBtn('rp.mask', 'Plate do maskowania')}</div>
      <div class="row"><label>Odszumianie<select id="p0Denoise" class="form-input"></select></label></div>
    </div>
    <div class="stage-status" id="st0Status"></div>
    <button class="btn btn-primary next-btn" id="st0Next" title="Wróć do wycinania na beauty (ostatni etap obiektu)">Gotowe → ✂ Wycinanie</button>
  </div>`);

  // ---- floating palette of 🔧 Naprawa (user 2026-12-14: like the palettes of the other stages): the
  // colour profile and proxy on top, then the plate's steps as separate cards; the pane on the right keeps status, results and measurement settings –
  // no button is in both. data-pv = the plates a section belongs to; the step numbers are those of the pane.
  const palPos = {
    get: () => { try { return JSON.parse(localStorage.getItem('md_repair_palette') || 'null'); } catch (e) { return null; } },
    set: (p) => { try { if (p) localStorage.setItem('md_repair_palette', JSON.stringify(p)); else localStorage.removeItem('md_repair_palette'); } catch (e) { /* storage blocked */ } },
  };
  // the plates = the bar under the header, in the place and look of Cut-out's phases (Select / Edge / …; user 2026-12-14)
  function mountPlateBar() {
    const bar = $('stageBar'); if (!bar || $('plateBar')) return;
    bar.insertAdjacentHTML('afterend', '<nav class="stage-bar plate-bar" id="plateBar" aria-label="Plate\'y"><div class="plate-bar-cap">Plate</div><ol class="stage-list" id="pvTabs"></ol></nav>');
  }
  const PV_MARK = { done: ['done', '✔'], waiting: ['stale', '⏸'], review: ['stale', '👁'], error: ['stale', '⚠'], blocked: ['stale', '🔒'] };
  // the next step of the plate lit like „▶ Przelicz klatkę” / „▶▶ Przelicz nieaktualne” of Cut-out (.md-run-pair .md-next)
  const lamp = (id, on) => { const b = $(id); if (b) b.classList.toggle('md-next', !!on && !b.disabled); };
  // descriptions behind (i) – nothing of the palette is repeated in the right pane (user 2026-12-14)
  function registerInfo() {
    const I = window.UI.infoText;
    I('rp.qa', { title: 'Kontrola klatek', html: `Sprawdza każdą klatkę plate'u: brak pliku / błąd odczytu / NaN, skok ekspozycji, <b>skok obrazu</b> (uszkodzona albo przesunięta klatka, np. szarpnięcie kamery), duplikat.<br><br>
      Po sprawdzeniu po prawej pojawia się wykres i lista oflagowanych klatek – przy każdej wybierasz naprawę albo „zostaw”. Potem „Zapisz _fix” zapisuje naprawiony plate obok oryginału i od tej chwili wszystkie etapy używają naprawionego.` });
    I('rp.clean', { title: 'Deflicker / odszumianie', html: `<b>Deflicker</b> wyrównuje migotanie światła między klatkami: mapy jasności + Group do Nuke'a, bez zapisu klatek.<br>
      <b>Odszumianie</b> usuwa szum (ziarno) i zapisuje pełne klatki EXR obok oryginału – najpierw zapyta o zgodę.<br><br>
      Przycisk otwiera okno z ustawieniami i podglądem przed / po; nic nie liczy się od razu.` });
    I('rp.camera', { title: 'Ruch kamery 2D', html: `Mierzy, jak kamera poruszała się przez całe ujęcie (przesunięcie, obrót, zoom), i określa typ ruchu: statyczna, panorama, zoom, paralaksa.<br><br>
      Wynik: Group do Nuke'a ze stabilizacją albo match-move (doklejenie elementu do ruchu kamery) oraz nieruchome odcinki dla „Głębi”. <b>Opcjonalne</b> – do samego wycinania niepotrzebne.<br><br>
      Nie szuka skoków i uszkodzonych klatek – to robi „Kontrola klatek”. Przycisk otwiera okno; nic nie liczy się od razu.` });
    I('rp.depth', { title: 'Głębia', html: `Mapa głębi podpowiada kolejność obiektów (kto jest z przodu) i pomaga przy Czyszczeniu 3D oraz ZDefocus w Nuke. <b>Opcjonalna.</b><br><br>
      Gotową mapę wskażesz w „⚙ Plate'y…”; bez niej liczy ją DepthCrafter w ComfyUI.` });
    I('rp.proxy', { title: 'Proxy', html: `Lekki podgląd plate'u (JPG 1920 px) do oglądania i przewijania; eksport i modele liczą z oryginału.<br><br>
      Liczy się samo: beauty przy zakładaniu projektu, pozostałe plate'y klatka po klatce podczas oglądania. Przycisk pojawia się tylko wtedy, gdy czegoś brakuje – liczy resztę od razu, żeby odtwarzanie nie czekało.` });
    I('rp.profile', { title: 'Profil koloru', html: () => `Krzywa lin ↔ log plate'u (tylko krzywa, bez gamutu) dla trybu Log w MergeMatte i eksportu .nk. „auto” = propozycja z typu źródła albo nagłówka EXR.<br><br>
      „Podgląd przez profil” zmienia tylko obraz na ekranie – obliczenia bez zmian.${profile ? `<br><br>Teraz: ${window.MD.esc(profile.effective.label)} (${window.MD.esc(profile.effective.reason)}).` : ''}` });
    I('rp.mask', { title: 'Plate do maskowania', html: () => {
      const d = info && info.mask_plate_denoise;
      return `Modele (SAM 3.1, MatAnyone2) mogą dostać odszumiony obraz – precyzyjniejsze krawędzie włosów i motion blur. RGB w eksporcie zawsze z oryginału.<br><br>
      Zmiana = obiekty z rdzeniem liczonym inaczej do przeliczenia.${d ? `<br><br>${d.global_enabled ? `Teraz: ${d.effective ? 'wł.' : 'wył.'} (${window.MD.esc(d.reason)}).` : 'Wyłączone globalnie (defaults.json → mplate.enabled = false).'}` : ''}`;
    } });
    I('pv.lock', { title: 'Kamera', html: () => Object.values(LOCK_HELP).join('<br><br>') });
  }
  function mountPalette() {
    const w = $('canvasWrapper'); if (!w || $('repairPalette')) return;
    const ib = window.UI.infoBtn;
    const pal = window.MD.el(`<div class="pts-palette repair-palette" id="repairPalette" style="display:none">
      <div class="pp-head" title="Przeciągnij, żeby przesunąć paletę (dwuklik = z powrotem w rogu)"><span class="ol-grip">⠿</span> 🔧 Naprawa plate'ów<span id="rpPlateInfo"></span></div>
      <div class="pp-sec" data-pv="beauty,cleanplate,backlit"><div class="pp-sub">Profil koloru${ib('rp.profile', 'Profil koloru')}</div>
        <div class="row"><label title="Krzywa lin ↔ log plate'u (tylko krzywa, bez gamutu): domyślna krzywa trybu Log w palecie MergeMatte i w eksporcie .nk; auto = propozycja z typu źródła / colorspace manifestu / nagłówka EXR (ACES, ARRI, Sony, RED). Zapis w project.json, nie w manifeście"><select id="p0ColorProfile" class="form-input input-sm" title="auto = propozycja (powód w nawiasie) albo krzywa wybrana ręcznie; MergeMatte „z profilu plate'u” i eksport .nk używają tej krzywej"></select></label></div>
        <label class="row" title="Pokaż plate w podglądzie przez krzywą wybranego profilu (lin → log, jak w trybie Log MergeMatte i w .nk). Tylko podgląd: modele nadal liczą na stałym obrazie PlateToDisplay – wyniki i cache bez zmian"><input type="checkbox" id="p0ProfileView" title="Podgląd plate'u przez krzywą profilu koloru – tylko podgląd, obliczenia bez zmian"> 👁 Podgląd przez profil</label></div>
      <div class="pp-sec" id="p0ProxySec"><div class="pp-sub">Proxy${ib('rp.proxy', 'Po co jest proxy')}<span class="pill" id="p0ProxyN"></span></div>
        <div class="md-run-pair" id="p0ProxyRow" style="display:none"><button type="button" class="btn btn-secondary btn-sm" id="p0Proxy" title="Policz brakujące proxy oglądanego plate'u – odtwarzanie bez czekania">⚡ Policz brakujące proxy</button></div></div>
      <div class="pp-sec pv-step" data-pv="beauty,cleanplate,backlit"><div class="pp-sub">Kontrola klatek${ib('rp.qa', 'Co sprawdza kontrola klatek')}<span class="badge badge-info" id="p0QaBadge">Nie sprawdzono</span></div>
        <div class="md-run-pair"><button type="button" class="btn btn-secondary btn-sm" id="p0QaRun">🔍 Sprawdź klatki</button><button type="button" class="btn btn-secondary btn-sm" id="p0QaWrite" disabled>💾 Zapisz _fix</button></div></div>
      <div class="pp-sec pv-step" data-pv="beauty,cleanplate,backlit"><div class="pp-sub">Deflicker / odszumianie${ib('rp.clean', 'Co robi deflicker i odszumianie')}<span class="pill" id="p0Clean"></span></div>
        <div class="md-run-pair"><button type="button" class="btn btn-secondary btn-sm" id="p0CleanOpen">🧹 Deflicker / odszumianie…</button></div></div>
      <div class="pp-sec pv-step" data-pv="cleanplate,backlit"><div class="pp-sub">Dopasowanie do beauty${ib('pv.align', 'Jak sprawdzić zgodność z beauty')}<span class="badge badge-info" id="p0AlignBadge">Nie mierzono</span></div>
        <label class="row" id="p0AlignedL" style="display:none" title="Proxy plate'u przekształcone pomiarem – podgląd wyniku „Zapisz _align” bez zapisu na dysk"><input type="checkbox" id="p0Aligned" title="Przed / po korekcie – tylko podgląd, nic nie zapisuje"> Pokaż po dopasowaniu</label>
        <div class="md-run-pair"><button type="button" class="btn btn-secondary btn-sm" id="p0Measure">📐 Zmierz</button><button type="button" class="btn btn-secondary btn-sm" id="p0Apply" disabled title="Najpierw zmierz dopasowanie">⚡ Zapisz _align</button></div>
        <div class="progress-bar-container" id="p0AlignProg" style="display:none"><div class="progress-bar-fill" id="p0AlignFill" style="width:0%"></div><span class="progress-text" id="p0AlignTxt"></span></div></div>
      <div class="pp-sec" data-pv="beauty"><div class="pp-sub">Ruch kamery 2D${ib('rp.camera', 'Co robi ruch kamery')}<span class="pill" id="p0Camera"></span></div>
        <div class="md-run-pair"><button type="button" class="btn btn-secondary btn-sm" id="p0CameraOpen">📹 Ruch kamery…</button></div></div>
      <div class="pp-sec" data-pv="depth"><div class="pp-sub">Głębia${ib('rp.depth', 'Do czego służy głębia')}<span class="pill" id="p0Depth"></span></div>
        <div class="md-run-pair"><button type="button" class="btn btn-secondary btn-sm" id="p0DepthOpen">🌗 Głębia…</button></div></div>
    </div>`);
    w.appendChild(pal);
    window.MD.makeFloating(pal, w, '.pp-head', palPos);
  }
  function showPalette() {
    const pal = $('repairPalette'); if (!pal) return;
    const on = window.MD.stage === window.MD.ST.PLATES && !!(V() && V().projectLoaded);
    pal.style.display = on ? '' : 'none';
    if (on) window.MD.placeFloating(pal, $('canvasWrapper'), palPos.get());
  }
  window.addEventListener('md-stage', showPalette);
  window.addEventListener('md-project', showPalette);

  async function refresh() {
    try { info = await window.MD.api('GET', '/api/project/stages'); } catch (e) { info = null; }
    try { chainSt = info ? await window.MD.api('GET', '/api/plate/chain') : null; } catch (e) { chainSt = null; }
    render();
    window.MD.renderStageBar();
    loadColorProfile();
  }
  // plate colour profile (project.json color_profile, 2026-11-03): auto (→ the proposed curve, reason) / a curve id;
  // MergeMatte's „z profilu plate'u” and the .nk export read it (static/mergematte.js reloads on 'md-color-profile')
  let profile = null;
  async function loadColorProfile() {
    const sel = $('p0ColorProfile'); if (!sel) return;
    if (!info) { profile = null; sel.innerHTML = ''; V().setProfileView(null); return; }
    try { profile = await window.MD.api('GET', '/api/project/color_profile'); } catch (e) { profile = null; V().setProfileView(null); }
    renderColorProfile();
  }
  function renderColorProfile() {
    const sel = $('p0ColorProfile');
    if (!sel || !profile) return;
    sel.innerHTML = profile.options.map((o) => `<option value="${window.MD.esc(o.id)}" title="${window.MD.esc(o.note || '')}">${window.MD.esc(o.label)}</option>`).join('');
    sel.value = profile.setting;
    syncProfileView();
  }
  // „👁 Podgląd przez profil” (2026-11-20): the viewer shows the plate through the profile's curve (view only); the
  // switch is a per-viewer convenience (localStorage), the curve follows the profile
  const PV_KEY = 'md.profileView';
  const pvWanted = () => { try { return localStorage.getItem(PV_KEY) === '1'; } catch (e) { return false; } };
  function syncProfileView() {
    const cb = $('p0ProfileView'); if (!cb) return;
    cb.checked = pvWanted();
    V().setProfileView(cb.checked && profile ? profile.effective.id : null, profile ? profile.effective.label : '');
  }
  // content check: measure again. Its result is a warning only, the plate is always used (user 2026-12-14)
  function contentButtons(p) {
    const c = p.content || {};
    if (!c.state || c.state === 'pending') return '';
    const b = (act, txt, tip) => `<button class="btn btn-small p0-content-act" data-p="${window.MD.esc(p.name)}" data-act="${act}" title="${tip}">${txt}</button>`;
    return b('remeasure', '↻', "Zmierz zgodność z beauty ponownie (np. po podmianie plików plate'u)");
  }
  // ---- UI v4: tabs per plate, the plate's repair chain, sections of that plate only
  const pvPlates = () => PV_KINDS.filter((k) => k === 'depth' || (info && info.plates.some((p) => p.name === k)));
  function renderTabs() {
    const box = $('pvTabs'); if (!box) return;
    const ks = pvPlates();
    if (!ks.includes(pv)) pv = 'beauty';
    box.innerHTML = ks.map((k) => {
      const st = chainSt && chainSt.plates[k] ? (chainSt.plates[k].error ? 'error' : chainSt.plates[k].state) : '';
      const [cls, ic] = PV_MARK[st] || ['todo', '○'];
      return `<li class="stage-item phase-item pv-tab ${cls} ${k === pv ? 'current' : ''}" data-k="${k}" title="${window.MD.esc(PV_LABEL[k])}: naprawa i przegląd${st ? ` – ${window.MD.esc(st)}` : ''}"><span class="stage-ic">${ic}</span><span class="stage-label">${window.MD.esc(PV_LABEL[k])}</span></li>`;
    }).join('');
    $('rpPlateInfo').innerHTML = window.UI.infoBtn(`pr.${pv}`, 'Co robi naprawa tego plate\'u');
    box.querySelectorAll('.pv-tab').forEach((b) => b.addEventListener('click', () => selectPv(b.dataset.k, true)));
    [...pane.querySelectorAll('.pane-section[data-pv]'), ...document.querySelectorAll('#repairPalette [data-pv]')].forEach((sec) => sec.classList.toggle('pv-hide', !sec.dataset.pv.split(',').includes(pv)));
  }
  function renderChain() {
    const box = $('pvChain'); if (!box) return;
    const c = chainSt && chainSt.plates[pv];
    if (!c) { box.innerHTML = ''; return; }
    const fixWait = c.steps.some((x) => x.id === 'fix' && x.state === 'wait');
    const fixTodo = c.next === 'fix';
    const running = !!chainSt.running;
    box.innerHTML = ''.concat(   // the steps and their states are on the palette; here only what waits for the user
      (c.error ? `<div class="pr-err">⚠ ${window.MD.esc(c.error)}</div>` : ''),
      (fixWait ? `<div class="pr-note pr-wait">⏸ Czeka na Twoje decyzje: wybierz naprawę każdej oflagowanej klatki w „Kontrola klatek”, potem „▶ Dokończ naprawę”.</div>` : ''),
      (c.state === 'todo' ? `<div class="pr-actions"><button type="button" class="btn btn-primary btn-sm" id="pvRun" ${running ? 'disabled' : ''} title="Dalsze kroki łańcucha w tle (okno postępu z „Przerwij”)">${running ? 'liczy się…' : fixTodo ? '▶ Dokończ naprawę' : '▶ Napraw'}</button></div>` : ''));
    const b = $('pvRun');
    if (b) b.addEventListener('click', () => { if (window.MD_PLATE_REPAIR) window.MD_PLATE_REPAIR.run([pv]); });
  }
  function selectPv(k, setPlate) {
    if (!PV_KINDS.includes(k)) return;
    pv = k;
    qaSel = null;
    if (k !== 'depth') qaPlate = k;
    if (setPlate && info && info.plates.some((p) => p.name === k) && V().activePlate !== k) {
      V().setActivePlate(k);   // an aux plate switches objects.js to its aux mode; beauty would leave the view – back to it:
      if (window.MD.stage !== window.MD.ST.PLATES) window.MD.setStage(window.MD.ST.PLATES);
    }
    render();
  }
  function backToCutting() {
    if ((V().activePlate || 'beauty') !== 'beauty') V().setActivePlate('beauty');
    const S = window.MD.S || {};
    window.MD.setStage(S.lastObjStage != null && S.lastObjStage !== window.MD.ST.PLATES ? S.lastObjStage : window.MD.ST.SAM3);
  }
  // the real view entry (replaces the Fala 0 placeholder of objects.js); never relies on the stage bar button
  async function openPlatesView(plate) {
    if (!V() || !V().projectLoaded) { window.MD.toast('Najpierw otwórz projekt'); return; }
    if (!info) await refresh();
    const k = PV_KINDS.includes(plate) ? plate : (PV_KINDS.includes(V().activePlate) ? V().activePlate : pv);
    window.MD.setStage(window.MD.ST.PLATES);
    selectPv(k, true);
    if (window.MD.stage !== window.MD.ST.PLATES) window.MD.setStage(window.MD.ST.PLATES);
    refresh();
  }

  function render() {
    if (!info) { $('p0Plates').innerHTML = '<div class="muted">Otwórz projekt.</div>'; return; }
    renderTabs();
    renderChain();
    const cur = V().activePlate || 'beauty';
    const mine = (n) => n === pv || n.replace(/_(align|fix)$/, '') === pv;
    const shownPlates = info.plates.filter((p) => mine(p.name));
    $('p0Plates').innerHTML = (pv === 'depth' && !shownPlates.length) ? '<div class="muted">Brak pliku głębi w projekcie – gotową mapę wskaż w „⚙ Plate\'y…”, albo policz ją niżej.</div>' : shownPlates.map((p) => `
      <div class="row-item plate-row ${p.name === cur ? 'cur' : ''}" data-p="${window.MD.esc(p.name)}" title="Kliknij: pokaż ten plate">
        <span class="plate-badge plate-badge-${window.MD.esc(p.name.replace('_align', ''))}">${window.MD.esc(p.name)}</span>
        <span class="plate-name">${window.MD.esc(label(p.name))}</span>
        <span class="pill ${p.exists ? 'ok' : 'warn'}">${p.exists ? `${p.frame_count} kl.` : 'brak plików'}</span>
        <span class="pill ${p.proxy_count ? 'ok' : ''}" title="proxy 1920 px">${p.proxy_count ? `proxy ${p.proxy_count}` : 'bez proxy'}</span>
        ${p.mismatch ? `<span class="pill warn" title="Inna rozdzielczość niż beauty – ten plate nie jest używany w żadnym etapie (pewnie z innego ujęcia). Podmień go albo usuń.">⚠ ${p.mismatch}</span>` : ''}
        ${p.content_note ? `<span class="pill ${{ ok: 'ok', shifted: 'warn', other: 'warn' }[(p.content || {}).state] || ''}" title="Zgodność treści z beauty (krawędzie obrazu na 3 klatkach, niezależnie od ekspozycji): „inne ujęcie” = tylko ostrzeżenie, plate jest używany; „przesunięty” = użyj „Dopasuj” (wyrównanie)">${window.MD.esc(p.content_note)}</span>` : ''}
        ${contentButtons(p)}
      </div>`).join('');
    // the content check runs in the background on the server: ask again until every plate has its answer
    clearTimeout(render.contentT);
    if (info.plates.some((p) => (p.content || {}).state === 'pending')) render.contentT = setTimeout(() => refresh().catch(() => {}), 4000);
    $('p0Plates').querySelectorAll('.plate-row').forEach((r) => r.addEventListener('click', () => V().setActivePlate(r.dataset.p)));
    $('p0Plates').querySelectorAll('.p0-content-act').forEach((b) => b.addEventListener('click', async (e) => {
      e.stopPropagation();
      b.disabled = true;
      try { await window.MD.api('POST', `/api/project/plate/${encodeURIComponent(b.dataset.p)}/content`, { action: b.dataset.act }); } catch (err) { window.MD.toast(`Zgodność plate'u: ${err.message || err}`, 6000); }
      refresh().catch(() => {});
    }));

    // alignment section: only for the auxiliary plates present
    const auxes = info.plates.filter((p) => AUX.includes(p.name)).map((p) => p.name);
    $('p0AlignSec').style.display = auxes.length && AUX.includes(pv) ? '' : 'none';
    if (auxes.length) {
      // the plate to measure = the auxiliary one of the header pair (left first), else the last used / first available
      const refP = V().compare.ref;
      if (AUX.includes(pv) && auxes.includes(pv)) aux = pv;
      else if (AUX.includes(cur)) aux = cur; else if (AUX.includes(refP)) aux = refP; else if (!aux || !auxes.includes(aux)) aux = auxes[0];
      renderAlign();
    }
    // cleaning per plate
    const cl = info.plates.filter((p) => mine(p.name)).map((p) => info.clean[p.name] || {}).find((x) => x.done);
    $('p0Clean').className = `pill ${cl ? 'ok' : ''}`;
    $('p0Clean').textContent = cl ? `−${cl.reduction_pct}% migotania${cl.noise_reduction_pct ? `, −${cl.noise_reduction_pct}% szumu` : ''}${cl.nk ? ' · .nk' : ''}` : 'nie czyszczono';
    lamp('p0CleanOpen', !cl);
    renderDenoise();
    const chip = (id, done, txt) => { $(id).className = `pill ${done ? 'ok' : ''}`; $(id).textContent = txt; };
    chip('p0Camera', info.camera.done, info.camera.done ? `policzono: ${info.camera.motion_type}` : 'opcjonalne');
    chip('p0Depth', info.depth.done, info.depth.done ? 'policzono' : 'opcjonalne');
    // proxy of the plate shown: made by itself; the button only while some frames are missing
    const px = shownPlates.find((p) => p.name === cur) || shownPlates[0], nPx = info.n_frames || 0, full = !!px && px.proxy_count >= nPx;
    $('p0ProxySec').style.display = px && px.exists ? '' : 'none';
    if (px) chip('p0ProxyN', full, full ? 'gotowe' : `${px.proxy_count} z ${nPx} kl.`);
    $('p0ProxyRow').style.display = full ? 'none' : '';
    const on = AUX.includes(cur);
    V().syncCompareUi();
    $('st0Status').textContent = info.plate_qa_block ? `⚠ ${info.plate_qa_block}` : (on ? `Oglądasz „${cur}”. Narzędzia obiektów są wyłączone – wycinamy tylko z beauty. Przytrzymaj C = beauty.` : '');
    loadQa();
  }
  // plate-to-mask denoise (project.json mask_plate_denoise): auto / on / off, shared by the core and the final pass
  function renderDenoise() {
    const d = info && info.mask_plate_denoise, sel = $('p0Denoise');
    if (!d || !sel) return;
    const onoff = (v) => (v ? 'wł.' : 'wył.');
    const autoOn = d.auto_resolves_to === 'on';
    sel.innerHTML = `<option value="auto">auto (→ ${onoff(autoOn)})</option><option value="on">wł.</option><option value="off">wył.</option>`;
    sel.value = d.setting;
    sel.disabled = !d.global_enabled;
  }

  // ---- exclusions of the measurement (align_v2 step 1, 2026-11-03): objects with a core (checkbox list), margin, box
  const excl = { objects: new Set(), box: null, arming: false, drag: null };
  function exclObjects() { return (info && info.align_objects) || []; }
  function renderExcl() {
    const objs = exclObjects();
    const list = $('p0ExclList');
    for (const o of objs) if (!excl._seen || !excl._seen.has(o.name)) excl.objects.add(o.name);   // new object = ticked
    excl._seen = new Set(objs.map((o) => o.name));
    list.innerHTML = objs.length ? objs.map((o) => `<label class="chk p0-excl-obj" title="Rdzeń + poprawki obiektu „${window.MD.esc(o.name)}” wykluczona z pomiaru"><input type="checkbox" data-o="${window.MD.esc(o.name)}" ${excl.objects.has(o.name) ? 'checked' : ''}> ${window.MD.esc(o.name)}</label>`).join('')
      : '<span title="Obiekty z rdzeniem SAM 3.1 pojawią się tu po „Rdzeń” – wtedy warto zmierzyć ponownie">(brak obiektów z rdzeniem – pomiar omija tylko to, co różni się od beauty)</span>';
    list.querySelectorAll('input').forEach((c) => c.addEventListener('change', () => { if (c.checked) excl.objects.add(c.dataset.o); else excl.objects.delete(c.dataset.o); }));
    const b = excl.box;
    $('p0ExclRectInfo').textContent = b ? `${b[0]},${b[1]} → ${b[2]},${b[3]} px` : (excl.arming ? 'przeciągnij na obrazie…' : '');
    $('p0ExclRectClear').style.display = b ? '' : 'none';
    $('p0ExclRect').classList.toggle('active', excl.arming);
  }
  function exclBody() {
    const body = {};
    body.exclude_objects = $('p0ExclObj').checked ? exclObjects().map((o) => o.name).filter((n) => excl.objects.has(n)) : [];
    body.exclude_dilate_px = Math.max(0, Math.min(400, +$('p0ExclDilate').value || 0));
    if (excl.box) body.exclude_box = excl.box;
    return body;
  }
  const LOCK_HELP = {   // user decision 2026-11-04: the choice is the user's, with a plain description (default auto)
    auto: 'Auto: jedna decyzja dla całego mierzonego zakresu – kamera nieruchoma tylko, gdy modele klatek drgają < 0,5 px; ujęcie mieszane (kamera stoi, potem rusza) liczy jak ruchome. Wynik pomiaru mówi, co wybrało.',
    on: 'Nieruchoma: jedno dopasowanie dla całego ujęcia z mediany klatek kotwicznych – kilka razy szybciej, szum uśredniony; złe, gdy kamera lub plan ruszają się w trakcie (także częściowo).',
    off: 'Ruchoma: każda klatka śledzona osobno (CoTracker3) – najdokładniej i bezpiecznie dla ujęć mieszanych, najwolniej.',
  };
  function lockText(cl) {   // step 2: the camera-lock decision and its gain
    if (!cl) return '';
    const base = `kamera ${cl.locked ? 'nieruchoma' : 'ruchoma'} (${cl.mode === 'auto' ? 'auto: ' : ''}${cl.reason || ''})`;
    if (!cl.locked || cl.anchors == null) return base;
    return `${base} · pole z mediany ${cl.anchors} kl. kotwicznych, reszta kotwic ${(+cl.local_before_px).toFixed(2)} → ${(+cl.local_after_px).toFixed(2)} px`;
  }
  function exclText(ex) {
    if (!ex) return '';
    const parts = [];
    if (ex.objects && ex.objects.length) parts.push(`obiekty ${ex.objects.join(', ')} +${ex.dilate_px} px`);
    if (ex.box) parts.push(`prostokąt ${ex.box.join(',')}`);
    if (ex.static_mask === 'all_anchors') parts.push(`obszar statyczny z klatek kotwicznych${ex.static_frac != null ? ` (${Math.round(ex.static_frac * 100)} % kadru)` : ''}`);
    return parts.length ? `wykluczono: ${parts.join(' · ')}` : 'bez wykluczeń';
  }
  function wireExcl() {
    $('p0ExclRect').addEventListener('click', () => { excl.arming = !excl.arming; V().canvas.style.cursor = excl.arming ? 'crosshair' : ''; renderExcl(); });
    $('p0ExclRectClear').addEventListener('click', () => { excl.box = null; renderExcl(); V().render(); });
    const cv = V().canvas;
    cv.addEventListener('pointerdown', (e) => {
      if (!excl.arming || e.button !== 0 || window.MD.stage !== 0) return;
      const p = window.MD.canvasToPlate(e); if (!p) return;
      e.preventDefault(); e.stopPropagation(); e.mdHandled = true;
      try { cv.setPointerCapture(e.pointerId); } catch (er) { /* not capturable */ }
      excl.drag = { pid: e.pointerId, x0: p[0], y0: p[1], x: p[0], y: p[1] };
    }, true);
    cv.addEventListener('pointermove', (e) => {
      const d = excl.drag; if (!d || e.pointerId !== d.pid) return;
      const p = window.MD.canvasToPlate(e); if (!p) return;
      d.x = p[0]; d.y = p[1]; V().render();
    });
    cv.addEventListener('pointerup', (e) => {
      const d = excl.drag; if (!d || e.pointerId !== d.pid) return;
      excl.drag = null; excl.arming = false; V().canvas.style.cursor = '';
      const ps = window.MD.plateSize() || [1, 1];
      const cl = (v, m) => Math.round(Math.max(0, Math.min(m, v)));
      const x0 = cl(Math.min(d.x0, d.x), ps[0]), x1 = cl(Math.max(d.x0, d.x), ps[0]), y0 = cl(Math.min(d.y0, d.y), ps[1]), y1 = cl(Math.max(d.y0, d.y), ps[1]);
      excl.box = (x1 - x0 >= 8 && y1 - y0 >= 8) ? [x0, y0, x1, y1] : null;
      renderExcl(); V().render();
    });
    V().overlayHooks.push((ctx, img) => {
      if (window.MD.stage !== 0) return;
      const ps = window.MD.plateSize(); if (!ps) return;
      const d = excl.drag, b = d ? [Math.min(d.x0, d.x), Math.min(d.y0, d.y), Math.max(d.x0, d.x), Math.max(d.y0, d.y)] : excl.box;
      if (!b) return;
      const sx = img.width / ps[0], sy = img.height / ps[1], z = V().zoom;
      ctx.save();
      ctx.strokeStyle = '#f87171'; ctx.lineWidth = 2 / z; ctx.setLineDash([6 / z, 4 / z]);
      ctx.fillStyle = 'rgba(248,113,113,0.15)';
      ctx.fillRect(b[0] * sx, b[1] * sy, (b[2] - b[0]) * sx, (b[3] - b[1]) * sy);
      ctx.strokeRect(b[0] * sx, b[1] * sy, (b[2] - b[0]) * sx, (b[3] - b[1]) * sy);
      ctx.restore();
    });
  }

  // ---- residual map overlay (align_v2 step 3): PNG per frame from /api/plate/align/residual/{f}, drawn over the plate
  const resid = { on: false, cache: new Map(), loading: new Set(), stats: new Map() };
  function residKey(f) { return `${aux}|${f}|${(report && report.created_at) || ''}`; }
  function residImg(f) {
    const key = residKey(f);
    if (resid.cache.has(key)) return resid.cache.get(key);
    if (resid.loading.has(key)) return null;
    resid.loading.add(key);
    const img = new Image();
    img.onload = () => { resid.loading.delete(key); resid.cache.set(key, img); if (resid.cache.size > 24) resid.cache.delete(resid.cache.keys().next().value); residInfo(); V().render(); };
    img.onerror = () => { resid.loading.delete(key); resid.cache.set(key, 'missing'); residInfo(); };
    img.src = `/api/plate/align/residual/${f}?plate=${encodeURIComponent(aux)}&side=1024&t=${encodeURIComponent(key)}`;
    window.MD.api('GET', `/api/plate/align/residual_stats/${f}?plate=${encodeURIComponent(aux)}&side=1024`).then((s) => { resid.stats.set(key, s); residInfo(); }).catch(() => {});
    return null;
  }
  function residInfo() {
    const el = $('p0ResidualInfo'); if (!el) return;
    if (!resid.on) { el.textContent = ''; return; }
    const f = V().currentFrame, key = residKey(f), s = resid.stats.get(key), im = resid.cache.get(key);
    el.textContent = im === 'missing' ? '(brak – zmierz dopasowanie)' : s ? `F${f}: mediana ${(+s.median).toFixed(2)} px · p95 ${(+s.p95).toFixed(2)} · max ${(+s.max).toFixed(1)} · ${Math.round(100 * s.frac_ok)} % < 0,3 px (${s.n} pkt)` : '(liczenie…)';
  }
  function wireResidual() {
    $('p0Residual').addEventListener('change', (e) => { resid.on = e.target.checked; residInfo(); V().render(); });
    V().overlayHooks.push((ctx, img) => {
      if (!resid.on || window.MD.stage !== 0 || !report || !AUX.includes(V().activePlate)) return;
      const im = residImg(V().currentFrame);
      if (!im || im === 'missing') return;
      ctx.save(); ctx.globalAlpha = 0.75; ctx.imageSmoothingEnabled = false;
      ctx.drawImage(im, 0, 0, img.width, img.height);
      ctx.restore();
    });
    window.addEventListener('md-frame', () => { if (resid.on) residInfo(); });
  }

  const APPLY_TIP = 'Zapisuje wyrównaną sekwencję <plate>_align obok oryginału i wpisuje ją do project.json';
  // the before / after switch sits above „Zmierz” and appears once there is a measurement of THIS plate (user 2026-12-15)
  function showAlignedSwitch(on) {
    $('p0AlignedL').style.display = on ? '' : 'none';
    if (!on && V().alignedPreview) V().setAlignedPreview(false);
    $('p0Aligned').checked = !!V().alignedPreview;
    V().updateHudMode();
  }
  // the name over the picture says WHICH clear plate is on screen (user 2026-12-15)
  window.MD.plateHud = (name, preview) => {
    const aligned = name.endsWith('_align'), base = aligned ? name.slice(0, -6) : name;
    const lab = PV_LABEL[base] || base;
    if (aligned) return `${lab} · wyrównany (_align)`;
    if (!AUX.includes(base)) return lab;
    if (preview) return `${lab} · po korekcie (podgląd)`;
    const a = info && info.align && info.align[base];
    return a && a.measured && !a.replaced && a.needs_correction ? `${lab} · przed korektą` : lab;
  };
  function renderAlign() {
    const a = info && info.align[aux];
    const badge = $('p0AlignBadge'), txt = $('p0AlignText');
    report = null;
    renderExcl();
    const backlit = aux === 'backlit';
    $('p0BacklitForceL').style.display = backlit ? '' : 'none';
    $('p0Measure').disabled = backlit && !$('p0BacklitForce').checked;
    if (!a || !a.measured) {
      badge.className = 'badge badge-info'; badge.textContent = backlit ? '1:1 z beauty (nie mierzymy)' : 'Nie mierzono';
      txt.textContent = ''; $('p0AlignCard').style.display = 'none'; lamp('p0Measure', !backlit); lamp('p0Apply', false);
      $('p0Apply').title = 'Najpierw zmierz dopasowanie'; $('p0Apply').disabled = true; $('p0Nk').disabled = true; showAlignedSwitch(false);
      $('p0Residual').disabled = true; $('p0Residual').checked = false; resid.on = false; residInfo();
      return;
    }
    report = a; $('p0AlignCard').style.display = '';
    // green only when most frames were really measured: „Zgodny” from a handful of them (no texture in the rest) is not a yes
    const blind = (a.frames_no_texture || []).length, nAll = a.frame_range[1] - a.frame_range[0] + 1;
    if (a.stale) { badge.className = 'badge badge-warning'; badge.textContent = 'Zmierz ponownie'; }
    else if (a.applied && a.applied_old) { badge.className = 'badge badge-warning'; badge.textContent = 'Nowy pomiar – zapisz _align'; }
    else if (a.applied) { badge.className = 'badge badge-success'; badge.textContent = 'Skorygowany (_align)'; }
    else if (a.needs_correction) { badge.className = 'badge badge-warning'; badge.textContent = 'Przesunięty – korekta zalecana'; }
    else if (blind > nAll / 2) { badge.className = 'badge badge-warning'; badge.textContent = `Zgodny tylko w ${nAll - blind} z ${nAll} kl.`; }
    else { badge.className = 'badge badge-success'; badge.textContent = 'Zgodny'; }
    const over = (a.frames_over || []);
    const dev = a.device ? ` · liczone na <b>${window.MD.esc(a.device.replace('cuda', 'GPU').replace('cpu', 'CPU'))}</b>` : '';
    const recParts = String(a.recommendation || '').split(' · ').filter(Boolean);
    const recHtml = recParts.map((t, i) => `<div class="p0-rec${i ? ' muted' : ''}">${i ? '· ' : ''}${window.MD.esc(t)}</div>`);
    txt.innerHTML = (blind > nAll / 2 ? `<div class="p0-stale">⚠ W ${blind} z ${nAll} klatek nie było czego zmierzyć – sprawdź wzrokowo (Wipe / Różnica) albo zmniejsz wykluczenia i zmierz ponownie.</div>` : '') + (a.stale ? `<span class="p0-stale">⚠ ${window.MD.esc(a.stale)}</span><br>` : '') +
      (recHtml[0] || '') + `<div class="p0-rec">reszta mediana <b>${(+a.residual_median).toFixed(2)} px</b>, max <b>${(+a.residual_max).toFixed(2)} px</b></div>` +
      `<details class="p0-details"><summary>Szczegóły pomiaru</summary>${recHtml.slice(1).join('')}metoda <b>${a.method}</b> · reszta mediana <b>${(+a.residual_median).toFixed(2)} px</b>, max <b>${(+a.residual_max).toFixed(2)} px</b> · F${a.frame_range[0]}–${a.frame_range[1]}${dev}` +
      (a.device_note ? `<br>${window.MD.esc(a.device_note)}` : '') +
      (a.global_only ? '<br><span class="muted">tylko transform – bez warpa siatką</span>' : '') +
      (over.length ? `<br>klatki > 0.3 px: ${over.slice(0, 12).join(', ')}${over.length > 12 ? '…' : ''}` : '') +
      ((a.frames_no_texture || []).length ? `<br><span class="p0-stale">⚠ bez tekstury w obszarze statycznym (nic nie zmierzono): ${a.frames_no_texture.slice(0, 12).join(', ')}${a.frames_no_texture.length > 12 ? '…' : ''}</span>` : '') +
      `<br><span class="muted">${window.MD.esc(exclText(a.exclusions))}</span>` +
      (a.camera_lock && a.camera_lock.mode ? `<br><span class="muted">${window.MD.esc(lockText(a.camera_lock))}</span>` : '') + '</details>';
    $('p0Apply').disabled = !a.needs_correction || a.replaced || (a.applied && !a.applied_old);
    $('p0Apply').title = a.applied && !a.applied_old ? 'Wyrównana wersja (_align) jest już zapisana i używana' : a.needs_correction ? APPLY_TIP
      : 'Plate pasuje do beauty – nie ma czego korygować';
    lamp('p0Measure', a.stale); lamp('p0Apply', !a.stale);
    $('p0Nk').disabled = false;
    $('p0Residual').disabled = false; residInfo();
    showAlignedSwitch(!a.replaced);
  }

  // ---------------------------------------------------------------- Z26: kontrola klatek (plate QA) + naprawa _fix
  const FLAG = { missing: 'brak pliku', unreadable: 'nieczytelna', nan: 'NaN / Inf', size: 'zły rozmiar', exposure_jump: 'skok ekspozycji',
    image_jump: 'skok obrazu', duplicate: 'duplikat', overexposed: 'prześwietlona' };
  const METHOD = { mean: 'średnia sąsiadów', flow: 'przepływ (duży ruch)', gain: 'wzmocnienie (ekspozycja)', keep: 'zostaw bez zmian' };
  const GATE = { none: ['badge-info', 'Nie sprawdzono'], clean: ['badge-success', 'Bez uszkodzeń'], kept: ['badge-success', 'Flagi zostawione świadomie'],
    fixed: ['badge-success', 'Naprawiony (_fix)'], undecided: ['badge-warning', 'Klatki bez decyzji'], pending: ['badge-warning', 'Zapisz naprawę'],
    other: ['badge-warning', 'Raport innego pliku – sprawdź ponownie'] };
  let qaPlate = null;       // plate shown in the QA section
  let qaRep = null;         // GET /api/plate/qa/<plate> (exists, frames, flagged, suggested, decisions, gate, fix)
  let qaSel = null;         // selected flagged frame (preview)
  const qaPlates = () => (info ? info.plates.map((p) => p.name).filter((n) => n !== 'bg') : []);
  const flagText = (r) => (r.flags || []).map((f) => (FLAG[f] || f) +
    (f === 'exposure_jump' && r.ev_dev != null ? ` ${r.ev_dev > 0 ? '+' : ''}${(+r.ev_dev).toFixed(2)} EV` : '') +
    (f === 'image_jump' && r.shift_dev_px ? ` (odchylenie ruchu ${(+r.shift_dev_px).toFixed(0)} px)` : '')).join(', ');

  // held frames (stop motion): a picture is flagged once, on its first frame; the decision counts for every copy
  const copiesOf = (f) => Object.entries((qaRep && qaRep.copy_of) || {}).filter(([c, r]) => +r === f && !(qaRep.flagged || []).includes(+c)).map(([c]) => +c);
  const qaFrames = (f) => { const g = [f, ...copiesOf(f)]; return g.length > 1 ? `F${Math.min(...g)}–${Math.max(...g)}` : `F${f}`; };

  // anomaly per frame, 1 = threshold of its measure (the chart): exposure, interpolation error, one-frame shift
  function qaScore(r, thr) {
    if ((r.flags || []).some((f) => ['missing', 'unreadable', 'nan', 'size', 'duplicate'].includes(f))) return 3;
    const ev = r.ev_dev != null ? Math.abs(r.ev_dev) / (thr.ev_jump || 0.5) : 0;
    const it = r.interp_err != null ? Math.min(r.interp_err / (thr.interp_min || 2e-3), r.interp_err / Math.max(1e-12, (thr.interp_ratio || 3) * (r.neighbour_err || 0))) : 0;
    const sh = r.shift_dev_px != null ? r.shift_dev_px / (thr.shift_px || 8) : 0;
    return Math.max(ev, it, sh);
  }
  function drawQaChart() {
    const c = $('p0QaChart');
    if (!qaRep || !qaRep.exists || qaRep.still) { c.style.display = 'none'; return; }
    c.style.display = '';
    const w = c.clientWidth || 300, h = c.height; c.width = w;
    const ctx = c.getContext('2d');
    const fr = Object.keys(qaRep.frames).map(Number).sort((a, b) => a - b);
    const thr = qaRep.thresholds || {}, flagged = new Set((qaRep.flagged || []).flatMap((f) => [f, ...copiesOf(f)]));
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = 'rgba(18,18,20,.6)'; ctx.fillRect(0, 0, w, h);
    const bw = w / Math.max(1, fr.length), top = 3;
    fr.forEach((f, i) => {
      const s = Math.min(3, qaScore(qaRep.frames[f], thr)), bh = Math.max(1, (h - top) * s / 3);
      ctx.fillStyle = flagged.has(f) ? '#ef4444' : (s > 1 ? '#f0703a' : '#6e6e75');
      ctx.fillRect(i * bw, h - bh, Math.max(1, bw - (bw > 3 ? 1 : 0)), bh);
    });
    ctx.strokeStyle = 'rgba(253,230,138,.6)'; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(0, h - (h - top) / 3); ctx.lineTo(w, h - (h - top) / 3); ctx.stroke();
    ctx.setLineDash([]);
    const ci = fr.indexOf(V().currentFrame);
    if (ci >= 0) { ctx.fillStyle = 'rgba(242,187,102,.9)'; ctx.fillRect(ci * bw + bw / 2 - 1, 0, 2, h); }
    c._frames = fr; c._bw = bw;
  }
  async function loadQa() {
    const names = qaPlates();
    const sel = $('p0QaPlate');
    if (!names.length) { $('p0QaSec').style.display = 'none'; return; }
    $('p0QaSec').style.display = '';
    if (!qaPlate || !names.includes(qaPlate)) qaPlate = names.includes(V().activePlate) ? V().activePlate : (names.includes('beauty') ? 'beauty' : names[0]);
    sel.innerHTML = names.map((n) => {
      const g = (info.plate_qa || {})[n] || { state: 'none' };
      const mark = g.blocking ? ' ⚠' : (['clean', 'kept', 'fixed'].includes(g.state) ? ' ✔' : '');
      return `<option value="${n}">${window.MD.esc(label(n))}${mark}</option>`;
    }).join('');
    sel.value = qaPlate;
    try { qaRep = await window.MD.api('GET', `/api/plate/qa/${encodeURIComponent(qaPlate)}`); } catch (e) { qaRep = null; }
    if (qaRep && qaRep.exists && qaSel != null && !(qaRep.flagged || []).includes(qaSel)) qaSel = null;
    renderQa();
  }
  function renderQa() {
    const g = (qaRep && qaRep.gate) || ((info && info.plate_qa) || {})[qaPlate] || { state: 'none' };
    const [cls, txt] = GATE[g.state] || GATE.none;
    const badge = $('p0QaBadge');
    badge.className = `badge ${cls}`;
    badge.textContent = g.state === 'undecided' ? `${g.undecided.length} kl. bez decyzji` : txt;
    const rep = qaRep && qaRep.exists ? qaRep : null;
    const fix = qaRep && qaRep.fix;
    $('p0QaSec').style.display = rep || fix ? '' : 'none';   // nothing checked = nothing to show; what it does is behind (i)
    let t = '';
    if (rep) {
      t = rep.still ? `Plate to jedna klatka użyta na całym ujęciu – sprawdzony jeden plik${(rep.flagged || []).length ? `: <b>${window.MD.esc(flagText(rep.frames[String(rep.flagged[0])] || {}))}</b>` : ', bez uszkodzeń'}.`
        : `${rep.n || Object.keys(rep.frames).length} kl. sprawdzone w ${rep.seconds} s · oflagowane: <b>${(rep.flagged || []).length}</b>`;
      if (Object.keys(rep.copy_of || {}).length) t += '<br>Zatrzymane klatki = jeden obraz: jedna flaga i jedna decyzja na całą grupę.';
      if (g.state === 'other') t += '<br>Plate wskazuje teraz inny plik niż sprawdzony – „Sprawdź klatki” ponownie.';
      if (g.state === 'undecided') t += '<br>Wycinanie zablokowane, dopóki każda oflagowana klatka nie ma decyzji (naprawa albo „zostaw”).';
      if (g.state === 'pending') t += '<br>Decyzje gotowe – „Zapisz _fix” (wycinanie czeka na zapis).';
      if (g.state === 'fixed' && fix) t += `<br>W użyciu: <code>${window.MD.esc(fix.pattern)}</code>`;
    }
    $('p0QaText').innerHTML = t;
    $('p0QaSource').style.display = fix && !(g.fixed) ? '' : 'none';
    $('p0QaSource').title = fix ? `Sprawdź ponownie oryginał (${fix.source}), żeby zmienić naprawę` : '';
    drawQaChart();
    const list = $('p0QaList');
    const fl = rep ? rep.flagged || [] : [];
    const dec = (g.decisions) || (rep && rep.decisions) || {};
    list.innerHTML = fl.map((f) => {
      const r = rep.frames[String(f)] || {}, d = dec[String(f)], sug = (rep.suggested || {})[String(f)] || 'keep';
      const val = d || sug;
      return `<div class="row-item p0qa-row ${qaSel === f ? 'cur' : ''} ${d ? 'decided' : 'undecided'}" data-f="${f}" title="Kliknij: skok do klatki ${f} i podgląd przed / po">
        <span class="p0qa-f">${qaFrames(f)}</span><span class="p0qa-why">${window.MD.esc(flagText(r))}${(rep.copy_of || {})[f] != null ? ` → kopia F${rep.copy_of[f]}` : ''}</span>
        <select class="input-sm p0qa-m" data-f="${f}">${Object.entries(METHOD).map(([k, v]) => `<option value="${k}" ${k === val ? 'selected' : ''}>${v}${k === sug ? ' · propozycja' : ''}</option>`).join('')}</select>
        ${d ? '<span class="pill ok">✔</span>' : `<button class="btn btn-secondary btn-xs p0qa-ok" data-f="${f}" title="Zatwierdź wybraną metodę dla tej klatki">✔</button>`}
      </div>`;
    }).join('');
    list.querySelectorAll('.p0qa-row').forEach((row) => row.addEventListener('click', (e) => {
      if (e.target.closest('select, button')) return;
      selectFlag(+row.dataset.f, true);
    }));
    list.querySelectorAll('.p0qa-m').forEach((s) => s.addEventListener('change', () => { decide({ [s.dataset.f]: s.value }); selectFlag(+s.dataset.f, false); }));
    list.querySelectorAll('.p0qa-ok').forEach((b) => b.addEventListener('click', () => {
      const s = list.querySelector(`.p0qa-m[data-f="${b.dataset.f}"]`); decide({ [b.dataset.f]: s.value });
    }));
    const undec = fl.filter((f) => !dec[String(f)]);
    $('p0QaAccept').style.display = undec.length ? '' : 'none';
    $('p0QaAccept').textContent = `✔ Przyjmij propozycje (${undec.length})`;
    const w = $('p0QaWrite');
    w.disabled = g.state !== 'pending';
    w.textContent = g.state === 'pending' && g.fixed && !Object.keys(g.repairs || {}).length ? '↺ Wróć do oryginału' : '💾 Zapisz _fix';
    lamp('p0QaRun', !g.state || g.state === 'none' || g.state === 'other'); lamp('p0QaWrite', true);
    renderPreview();
  }
  function selectFlag(f, jump) {
    qaSel = f;
    $('p0QaList').querySelectorAll('.p0qa-row').forEach((r) => r.classList.toggle('cur', +r.dataset.f === f));
    if (jump) {
      if (V().activePlate !== qaPlate) V().setActivePlate(qaPlate);
      V().goToFrame(f);
    }
    renderPreview();
  }
  function renderPreview() {
    const box = $('p0QaPrev');
    if (qaSel == null || !qaRep || !qaRep.exists) { box.style.display = 'none'; return; }
    const s = $('p0QaList').querySelector(`.p0qa-m[data-f="${qaSel}"]`);
    const m = s ? s.value : 'keep';
    const u = (meth) => `/api/plate/qa/${encodeURIComponent(qaPlate)}/preview/${qaSel}?method=${meth}&t=${Date.now()}`;
    box.style.display = '';
    const set = (img, cap, meth, txt) => {
      cap.textContent = `${txt} – ładowanie…`;
      img.onload = () => { cap.textContent = txt; };
      img.onerror = () => { cap.textContent = `${txt} – ${meth === 'orig' ? 'brak pliku' : 'nie da się policzyć (brak sąsiadów?)'}`; img.removeAttribute('src'); };
      img.src = u(meth);
    };
    set($('p0QaBefore'), $('p0QaBeforeL'), 'orig', `przed · F${qaSel}`);
    set($('p0QaAfter'), $('p0QaAfterL'), m === 'keep' ? 'orig' : m, `po · ${METHOD[m]}`);
  }
  async function decide(d) {
    try {
      await window.MD.api('PUT', `/api/plate/qa/${encodeURIComponent(qaPlate)}/decisions`, { decisions: d });
    } catch (e) { window.MD.toast(`Decyzja: ${e.message}`, 6000); }
    await refresh();
    if (window.MD.loadStages) window.MD.loadStages().catch(() => {});
  }
  async function runQa(source) {
    const b = $('p0QaRun'); b.disabled = true;
    const n = (info && info.n_frames) || 0, prev = qaRep && qaRep.exists ? qaRep.seconds : null;
    $('p0QaBadge').className = 'badge badge-info';
    $('p0QaBadge').textContent = `Sprawdzanie… (≈ ${prev ? Math.round(prev) : Math.max(5, Math.round(n * 0.3))} s)`;
    try {
      const r = await window.MD.api('POST', '/api/plate/qa', { plate: qaPlate, source: !!source });
      window.MD.toast(r.flagged.length ? `„${qaPlate}”: oflagowane klatki ${r.flagged.slice(0, 10).join(', ')}${r.flagged.length > 10 ? '…' : ''} – wybierz decyzję` : `„${qaPlate}”: bez uszkodzeń (${r.n} kl., ${r.seconds} s)`, 6000);
      qaSel = r.flagged.length ? r.flagged[0] : null;
    } catch (e) { window.MD.toast(`Kontrola klatek: ${e.message}`, 6000); }
    finally { b.disabled = false; }
    await refresh();
    if (window.MD.loadStages) window.MD.loadStages().catch(() => {});
  }
  async function writeFix() {
    const g = qaRep && qaRep.gate;
    if (!g) return;
    const body = { plate: qaPlate, decisions: g.decisions };
    let plan;
    try { plan = await window.MD.api('POST', '/api/plate/fix', { ...body, confirmed: false }); } catch (e) { window.MD.toast(`Plan naprawy: ${e.message}`, 8000); return; }
    const p = plan.plan || {};
    const mb = (p.bytes_written_estimate || 0) / 1048576;
    const eta = p.eta_s >= 90 ? `${Math.round(p.eta_s / 60)} min` : `${Math.max(1, Math.round(p.eta_s || 0))} s`;
    const rep = Object.entries(p.repair || {}).map(([f, m]) => `F${f} (${METHOD[m] || m})`).join(', ');
    const msg = p.restore
      ? `Wszystkie flagi „${qaPlate}” zostawione bez zmian – wrócić do oryginalnego plate'u?\n${p.restore}\nFolder _fix zostaje na dysku. Obiekty liczone z wersji _fix → do przeliczenia.`
      : `Zapisać naprawiony plate „${qaPlate}”?\n\nNaprawiane klatki: ${rep}\nZapis: ~${mb < 10 ? mb.toFixed(1) : Math.round(mb)} MB (${Object.keys(p.repair || {}).length} kl.) + ${p.hardlinks} twardych dowiązań (bez kopiowania)\nCzas: ≈ ${eta}\nFolder: ${p.dir}${p.exists ? '\n(folder istnieje – zapisany wcześniej przez MatteDesk, zostanie nadpisany)' : ''}\n\nOryginał zostaje nietknięty; project.json wskaże wersję _fix (manifest ujęcia bez zmian). Obiekty liczone z tego plate'u → do przeliczenia.`;
    if (!(await V().uiConfirm(msg, { title: p.restore ? 'Wrócić do oryginału?' : 'Zapisać plate _fix?', ok: p.restore ? 'Wróć' : 'Zapisz', tone: 'info' }))) return;
    const w = $('p0QaWrite'); w.disabled = true;
    try {
      const r = await window.MD.api('POST', '/api/plate/fix', { ...body, confirmed: true });
      const st = r.stale_objects || [];
      window.MD.toast((r.restored ? `„${qaPlate}” znów czyta oryginał` : `Zapisano ${Object.keys(r.repaired || {}).length} kl. + ${r.hardlinks} dowiązań: ${r.dir}`) +
        (st.length ? ` · do przeliczenia: ${st.join(', ')}` : ''), 9000);
      await V().loadCurrentProject();
    } catch (e) { window.MD.toast(`Zapis _fix: ${e.message}`, 8000); }
    await refresh();
    if (window.MD.loadStages) window.MD.loadStages().catch(() => {});
  }
  function wireQa() {
    $('p0QaPlate').addEventListener('change', (e) => { qaPlate = e.target.value; qaSel = null; loadQa(); });
    $('p0QaRun').addEventListener('click', () => runQa(false));
    $('p0QaSource').addEventListener('click', () => runQa(true));
    $('p0QaAccept').addEventListener('click', () => {
      const d = {};
      $('p0QaList').querySelectorAll('.p0qa-row.undecided .p0qa-m').forEach((s) => { d[s.dataset.f] = s.value; });
      if (Object.keys(d).length) decide(d);
    });
    $('p0QaWrite').addEventListener('click', writeFix);
    ['p0QaBefore', 'p0QaAfter'].forEach((id) => $(id).addEventListener('click', (e) => { if (e.target.src) window.open(e.target.src.replace(/side=\d+&?/, '') + '&side=2048', '_blank'); }));
    const c = $('p0QaChart');
    const at = (e) => { const r = c.getBoundingClientRect(); const i = Math.floor((e.clientX - r.left) / (c._bw || 1)); return (c._frames || [])[Math.max(0, Math.min((c._frames || []).length - 1, i))]; };
    c.addEventListener('mousemove', (e) => {
      const f = at(e); if (f == null || !qaRep || !qaRep.frames) return;
      const r = qaRep.frames[String(f)] || {};
      c.title = `F${f}${(r.flags || []).length ? ` · ${flagText(r)}` : ''}${r.ev_dev != null ? ` · ΔEV ${(+r.ev_dev).toFixed(2)}` : ''}${r.shift_dev_px != null ? ` · odchylenie ruchu ${(+r.shift_dev_px).toFixed(1)} px` : ''} – kliknij: skok do klatki`;
    });
    c.addEventListener('click', (e) => {
      let f = at(e); if (f == null) return;
      const src = (qaRep.copy_of || {})[f];
      if (src != null && !(qaRep.flagged || []).includes(f) && qaRep.flagged.includes(src)) f = src;
      if ((qaRep.flagged || []).includes(f)) selectFlag(f, true);
      else { if (V().activePlate !== qaPlate) V().setActivePlate(qaPlate); V().goToFrame(f); }
    });
    window.addEventListener('md-frame', () => { if (qaRep && qaRep.exists && $('p0QaSec').offsetParent) drawQaChart(); });
    window.addEventListener('resize', () => { if (qaRep && qaRep.exists) drawQaChart(); });
  }

  const prog = (show, pct, t) => { $('p0AlignProg').style.display = show ? 'flex' : 'none'; $('p0AlignFill').style.width = `${pct || 0}%`; $('p0AlignTxt').textContent = t || ''; };

  function wire() {
    $('p0Manage').addEventListener('click', () => V().openPlatesModal());
    $('p0Proxy').addEventListener('click', () => V().triggerProxyGeneration().then(refresh));
    $('p0Aligned').addEventListener('change', (e) => V().setAlignedPreview(e.target.checked));
    try { $('p0Device').value = localStorage.getItem('md.alignDevice') || ''; } catch (e) { /* no storage */ }
    try { $('p0Lock').value = localStorage.getItem('md.alignLock') || 'auto'; } catch (e) { /* no storage */ }
    $('p0Lock').addEventListener('change', (e) => { try { localStorage.setItem('md.alignLock', e.target.value); } catch (err) { /* no storage */ } });
    $('p0Device').addEventListener('change', (e) => { try { localStorage.setItem('md.alignDevice', e.target.value); } catch (err) { /* no storage */ } });
    try { $('p0GlobalOnly').checked = localStorage.getItem('md.alignGlobalOnly') === '1'; } catch (e) { /* no storage */ }
    $('p0GlobalOnly').addEventListener('change', (e) => { try { localStorage.setItem('md.alignGlobalOnly', e.target.checked ? '1' : '0'); } catch (err) { /* no storage */ } });
    $('p0BacklitForce').addEventListener('change', () => renderAlign());
    $('p0Measure').addEventListener('click', async () => {
      if (aux === 'backlit' && !$('p0BacklitForce').checked) return;
      const b = $('p0Measure'); b.disabled = true; prog(true, 0, 'Pomiar…');
      try {
        const body = { plate: aux, aux_plate_type: aux === 'backlit' ? 'backlit' : 'cleanplate', ...exclBody() };
        if ($('p0Device').value) body.device = $('p0Device').value;
        body.camera_lock = $('p0Lock').value || 'auto';
        body.fullres_check = !!$('p0FullCheck').checked;
        body.global_only = !!$('p0GlobalOnly').checked;
        const r = await window.MD.api('POST', '/api/plate/align/measure', body);
        await refresh();
        V().bumpPlate(aux);   // the frames corrected by the previous measurement are still in the page's cache
        $('p0Aligned').checked = true; V().setAlignedPreview(true);
        window.MD.toast(r.needs_correction ? 'Plate przesunięty – oglądasz podgląd po dopasowaniu (Wipe / Różnica)' : 'Plate zgodny z beauty – korekta niepotrzebna', 5000);
      } catch (e) { window.MD.toast(`Pomiar: ${e.message}`, 6000); }
      finally { b.disabled = false; prog(false); }
    });
    $('p0Apply').addEventListener('click', async () => {
      if (!(await V().uiConfirm(`Zapisać wyrównaną sekwencję OpenEXR „${aux}_align” obok oryginału?\nOryginał zostaje nietknięty; project.json wskaże wersję wyrównaną (manifest ujęcia bez zmian).`, { ok: 'Zapisz', tone: 'info' }))) return;
      const b = $('p0Apply'); b.disabled = true; prog(true, 5, 'Zapis klatek…');
      try {
        const r = await window.MD.api('POST', '/api/plate/align/apply', { plate: aux, confirmed: true });
        window.MD.toast(`Zapisano ${r.aligned_count} klatek: ${r.aligned_dir}`, 7000);
        await V().loadCurrentProject(); await refresh();
        selectPv(aux, true); V().setAlignedPreview(true); showAlignedSwitch(true);   // stay on the corrected plate, as after „Zmierz”
      } catch (e) { window.MD.toast(`Zapis: ${e.message}`, 6000); b.disabled = false; }
      finally { prog(false); }
    });
    $('p0Nk').addEventListener('click', async () => {
      try { const r = await window.MD.api('POST', '/api/plate/align/export_nk', { plate: aux }); window.MD.toast(`Zapisano ${r.nk_path} – File → Import Script albo wklej pod Read plate'u`, 7000); }
      catch (e) { window.MD.toast(`.nk: ${e.message}`, 6000); }
    });
    window.addEventListener('md-align-progress', (e) => { const m = e.detail; prog(true, m.total ? Math.round(100 * m.done / m.total) : 0, `${m.done}/${m.total} · F${m.frame}`); });
    $('p0Denoise').addEventListener('change', async (e) => {
      const sel = e.target; sel.disabled = true;
      try {
        const r = await window.MD.api('PUT', '/api/project/mask_plate_denoise', { setting: sel.value });
        window.MD.toast(`Odszumianie plate'u do maskowania: ${r.effective ? 'wł.' : 'wył.'}` +
          (r.stale_objects && r.stale_objects.length ? ` – do przeliczenia: ${r.stale_objects.join(', ')}` : ''), 6000);
        if (window.MD.loadStages) window.MD.loadStages().catch(() => {});
      } catch (err) { window.MD.toast(`Odszumianie: ${err.message}`, 6000); }
      finally { await refresh(); }
    });
    $('p0ColorProfile').addEventListener('change', async (e) => {
      const sel = e.target; sel.disabled = true;
      try {
        profile = await window.MD.api('PUT', '/api/project/color_profile', { color_profile: sel.value });
        renderColorProfile();
        window.MD.toast(`Profil koloru plate'u: ${profile.effective.label}`, 5000);
        window.dispatchEvent(new CustomEvent('md-color-profile', { detail: profile }));
      } catch (err) { window.MD.toast(`Profil koloru: ${err.message}`, 6000); await loadColorProfile(); }
      finally { sel.disabled = false; }
    });
    $('p0ProfileView').addEventListener('change', (e) => {
      try { localStorage.setItem(PV_KEY, e.target.checked ? '1' : '0'); } catch (er) { /* storage blocked */ }
      syncProfileView();
      if (e.target.checked && profile) window.MD.toast(`Podgląd przez krzywą ${profile.effective.label} – tylko podgląd, modele liczą na stałym obrazie`, 4000);
    });
    $('p0CleanOpen').addEventListener('click', () => V().openCleanModal());
    $('p0CameraOpen').addEventListener('click', () => V().openCameraModal());
    $('p0DepthOpen').addEventListener('click', () => window.openDepthModal && window.openDepthModal());
    $('st0Next').addEventListener('click', backToCutting);
    window.addEventListener('md-plate', (e) => {
      if (e.detail && PV_KINDS.includes(e.detail.plate) && window.MD.stage === window.MD.ST.PLATES) { pv = e.detail.plate; if (pv !== 'depth') qaPlate = pv; }
      if (info) render(); V().syncCompareUi();
      const p = info && e.detail && info.plates.find((x) => x.name === e.detail.plate);
      if (p && info.n_frames && p.proxy_count < info.n_frames) window.MD.toast(`„${p.name}”: proxy ${p.proxy_count}/${info.n_frames} klatek – brakujące liczone na żywo (wolniej); całość od razu: „Policz brakujące proxy”`, 6000);
    });
    window.addEventListener('md-compare-ref', () => { if (info) render(); V().syncCompareUi(); });
    window.addEventListener('md-project', refresh);
    window.addEventListener('md-plates-updated', refresh);
    window.addEventListener('matte-job-finished', refresh);
    document.querySelectorAll('#closeCleanModalBtn, #closeCleanBtn, #closeCameraModalBtn').forEach((b) => b.addEventListener('click', refresh));
  }

  window.MD.stage0State = () => (info && info.beauty_proxy_ok && !info.plate_qa_block ? 'done' : 'todo');
  window.MD.plateBlock = () => (info && info.plate_qa_block) || null;   // Z26: stage 1 locked until every flag is decided
  // the floating palette „Plate'y ujęcia” (2026-10-16) is gone (user 2026-12-14: „uporządkuj te okna”): plates, frame
  // check and cleaning are steps of the plate in the pane; the 🔧 Naprawa | ✂ Wycinanie switch enters / leaves the view
  try { localStorage.removeItem('md_plates0_palette'); } catch (e) { /* storage blocked */ }
  window.MD.leavePlatesView = backToCutting;
  window.MD.openPlatesView = openPlatesView;   // objects.js ran before this file: its placeholder is replaced here
  window.addEventListener('DOMContentLoaded', () => {
    window.MD.openPlatesView = openPlatesView;
    mountPlateBar();
    registerInfo();
    mountPalette();   // before wire(): its buttons are wired by id
    showPalette();
    window.MD.registerPane(0, { el: pane, show() { refresh(); } });
    wire();
    wireQa();
    wireExcl();
    wireResidual();
    setTimeout(() => { if (V() && V().projectLoaded) refresh(); }, 1000);
  });
})();
