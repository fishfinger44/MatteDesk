// MatteDesk – Copyright (C) 2026 Lech Gruszewski
// SPDX-License-Identifier: GPL-3.0-or-later
// Held frames (stop motion, user 2026-12-26; engine/held.py): the whole picture stands for several frames. The beauty is
// compared once in the background after the project opens; the groups are blocks on the timeline (#timelineHeld), the
// switch „Zatrzymane klatki” is in the project dialog (static/plate_repair.js draws the row from `row()`).
(function () {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const V = () => window.viewer;
  const api = (m, u, b) => window.UI.api(m, u, b);
  let H = null;                 // GET /api/project/held; null = no project
  let poll = null, failed = '', told = '';   // told: the project whose first result was already announced
  let commit = null;            // {mode, match()}: that choice once „Utwórz projekt” is clicked, saved before anything is compared
  let pending = null;           // the choice made in the dialog for a project that is not open yet

  window.UI.infoText('held', { title: 'Zatrzymane klatki', html: `W stop motion ten sam obraz stoi przez kilka klatek. Program porównuje
    klatki beauty w tle i zaznacza takie grupy na osi czasu.<br><br>
    <b>auto</b> = program sprawdza sam i włącza grupy, gdy powtórzeń jest co najmniej 10%. <b>zwykły film</b> = nic nie sprawdza.
    <b>stop motion</b> = grupy zawsze włączone.<br><br>Do grupy trafiają tylko klatki, w których stoi <b>cały obraz</b>:
    gdy rusza się choć mała część, klatka zostaje osobno.<br><br>
    <b>SAM 3.1, poprawki pędzlem, MatAnyone2, VideoMaMa, LTX-2.5, Final Touch i Inpaint</b> dają całej grupie jeden wynik, a klucz albo poprawka w jednej klatce działa na całą grupę
    (przy dwóch w grupie liczy się nowsza).<br><br>
    Wyniki policzone wcześniej się nie zmieniają, dopóki ich nie przeliczysz.<br><br>
    Prawy przycisk na pasku grup: połącz klatkę z poprzednią, odłącz ją albo rozłącz całą grupę.` });

  const running = () => !!(H && H.scan && H.scan.state === 'running');
  function text() {
    if (!H) return '';
    if (running()) return `porównuję klatki: ${H.scan.done} / ${H.scan.total}`;
    if (H.scan && H.scan.error) return `błąd: ${H.scan.error}`;
    if (H.mode === 'off') return '';
    if (!H.scanned) return 'jeszcze nie sprawdzone';
    return H.repeats ? `${H.repeats} z ${H.frames} klatek to powtórzenia` : 'brak powtórzonych klatek';
  }

  // ------------------------------------------------------------------ the row of the project dialog
  function row(open) {
    const h = open ? H : null, mode = h ? h.mode : (pending || 'auto');
    const auto = h && h.scanned ? (h.auto ? 'auto (→ stop motion)' : 'auto (→ zwykły film)') : 'auto';
    const opt = (v, t) => `<option value="${v}" ${v === mode ? 'selected' : ''}>${t}</option>`;
    return `<div class="pr-row"><label class="pr-opt" title="W stop motion ten sam obraz stoi przez kilka klatek – program zaznaczy je na osi czasu">Rodzaj materiału
      <select class="input-sm pr-held">${opt('auto', auto)}${opt('off', 'zwykły film')}${opt('on', 'stop motion')}</select></label>${window.UI.infoBtn('held', 'Co to są zatrzymane klatki')}
      <span class="muted pr-held-txt">${window.UI.esc(open ? text() : (mode === 'off' ? '' : 'sprawdzę po otwarciu projektu'))}</span></div>`;
  }
  function wireRow(box, open) {
    const s = box.querySelector('.pr-held');
    if (s) s.addEventListener('change', () => { if (open) setMode(s.value); else { pending = s.value; box.querySelector('.pr-held-txt').textContent = pending === 'off' ? '' : 'sprawdzę po otwarciu projektu'; } });
  }

  // ------------------------------------------------------------------ the timeline
  function render() {
    const lane = $('timelineHeld'), v = V();
    if (!lane || !v) return;
    const on = !!(H && H.active && v.projectLoaded);
    lane.style.display = on ? 'block' : 'none';
    lane.innerHTML = '';
    if (!on) return;
    const n = Math.max(1, v.lastFrame - v.firstFrame + 1);
    for (const [a, b] of H.groups) {
      const d = document.createElement('div');
      d.className = 'held-group';
      d.style.left = `${100 * (a - v.firstFrame) / n}%`; d.style.width = `calc(${100 * (b - a + 1) / n}% - 2px)`;   // 2 px = the gap to the next group
      d.title = `Zatrzymane klatki F${a}–${b}: ten sam obraz. Prawy przycisk = zmień grupę`;
      lane.appendChild(d);
    }
    mark();
  }
  function mark() {
    const lane = $('timelineHeld'), v = V();
    if (!lane || !H || !H.active) return;
    [...lane.children].forEach((d, i) => { const g = H.groups[i]; d.classList.toggle('cur', !!g && g[0] <= v.currentFrame && v.currentFrame <= g[1]); });
  }
  function menu(e) {
    e.preventDefault(); e.stopPropagation();
    const v = V(), r = $('timelineHeld').getBoundingClientRect(), n = Math.max(1, v.lastFrame - v.firstFrame + 1);
    const f = Math.min(v.lastFrame, v.firstFrame + Math.max(0, Math.floor((e.clientX - r.left) / r.width * n)));
    const g = H.groups.find(([a, b]) => a <= f && f <= b), linked = !!g && f > g[0];
    window.UI.menu({ getBoundingClientRect: () => ({ left: e.clientX, right: e.clientX, top: r.top, bottom: r.bottom }) }, [
      { head: true, disabled: true, label: g ? `F${f} · grupa F${g[0]}–${g[1]}` : `F${f} · bez grupy` },
      linked ? { label: `Odłącz F${f} od F${f - 1}`, run: () => put({ action: 'cut', frame: f }) }
        : { label: `Połącz F${f} z F${f - 1}`, disabled: f <= v.firstFrame, run: () => put({ action: 'join', frame: f }) },
      { label: 'Rozłącz całą grupę', disabled: !g, run: () => put({ action: 'split', frame: f }) },
      { label: 'Przywróć wykryte grupy', disabled: !H.edited, run: () => put({ action: 'reset' }) },
    ]);
  }

  // ------------------------------------------------------------------ state
  function show(h) {
    H = h; render();
    window.dispatchEvent(new CustomEvent('md-held', { detail: H }));
  }
  async function put(body) {
    try { show(await api('PUT', '/api/project/held', body)); } catch (e) { window.UI.toast(`Zatrzymane klatki: ${e.message}`, 6000); }
  }
  async function setMode(m) { await put({ mode: m }); await load(); }   // stop motion / auto picked later: compared now
  const project = () => (V() && V().currentWorkDir) || '';
  async function load() {
    clearTimeout(poll);
    const p = project();
    let h = null;
    try { h = await api('GET', '/api/project/held'); } catch (e) { h = null; }
    if (p !== project()) return;
    if (h && commit && commit.match()) { const m = commit.mode; commit = null; try { h = await api('PUT', '/api/project/held', { mode: m }); } catch (e) { /* stays auto */ } }
    if (h && h.mode !== 'off' && !h.scanned && !(h.scan && h.scan.state === 'running') && failed !== p) { told = p; try { h = await api('POST', '/api/project/held/scan'); } catch (e) { /* no beauty yet */ } }
    if (p !== project()) return;
    show(h);
    if (h && h.scan && h.scan.error) failed = p;      // asked once, not in a loop
    if (running()) poll = setTimeout(load, 1000);
    else if (h && h.scanned && told === p) {
      told = '';
      if (h.active && h.found) window.UI.toast(`Wykryto stop motion: ${h.found} z ${h.frames} klatek to powtórzenia. Grupy są na osi czasu.`, 8000);
    }
  }

  window.addEventListener('DOMContentLoaded', () => {
    const lane = $('timelineHeld');
    if (lane) lane.addEventListener('contextmenu', menu);
    window.addEventListener('md-project', load);
    window.addEventListener('md-plates-updated', load);   // the beauty may be another clip now
    window.addEventListener('md-frame', mark);
    if (V() && V().projectLoaded) load();
  });

  // One key per held picture (user 2026-12-26): every copy shows and edits the key of its group. frames(f) = the copies of
  // f's picture; key(f, at) = the frame whose key counts for f – at(x) = falsy (no key in x) or its time / true, the newest
  // wins as in engine/held.py; no key in the group = f itself (`first`: the group's first frame).
  const frames = (f) => {
    const g = H && H.active ? (H.groups || []).find(([a, b]) => a <= +f && +f <= b) : null;
    return g ? Array.from({ length: g[1] - g[0] + 1 }, (_, i) => g[0] + i) : [+f];
  };
  function key(f, at, first) {
    const g = frames(f); if (g.length < 2) return +f;
    let best = null, time = '';
    for (const x of g) { const t = at(x); if (!t) continue; const s = t === true ? '' : String(t); if (best === null || s >= time) { best = x; time = s; } }
    return best !== null ? best : first ? g[0] : +f;
  }
  // key frames -> [{f: where a mark is drawn, of: the key's frame}]: a key is marked on every copy of its picture
  const marks = (keys) => keys.flatMap((k) => frames(k).filter((x) => x === k || !keys.includes(x)).map((x) => ({ f: x, of: k })));

  // the dialog (plate_repair.js): opened = no choice yet; „Utwórz projekt” = the choice belongs to that folder
  const dialogOpened = () => { pending = null; };
  const dialogCommit = (match) => { commit = pending ? { mode: pending, match } : null; pending = null; };
  window.MD_HELD = { frames, key, marks, row, wireRow, load, dialogOpened, dialogCommit, get state() { return H; } };
})();
