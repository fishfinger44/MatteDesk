// MatteDesk – Copyright (C) 2026 Lech Gruszewski
// SPDX-License-Identifier: GPL-3.0-or-later
// static/comfy_watch.js - lost connection to ComfyUI (user request 2026-10-23): a banner that stays up while ComfyUI is
// gone, with "Przeładuj ComfyUI" (POST /api/comfy/reload). Who owns the process decides (2026-12-03): a closed ComfyUI
// is started again unless Comfy Desktop is open (then: start it there); a silent one (busy ≠ dead) is closed only when
// MatteDesk started it, after a confirmation with its PID; someone else's process gets no button.
// GET /api/comfy/health every 4 s: up | down (refused) | busy (accepts, no answer). Shown only after ComfyUI has
// answered once in this session (a ComfyUI that never started is the Doctor's job); hidden again when it answers.
(function () {
  const POLL_MS = 4000;
  const DOWN_POLLS = 2;     // ~8 s refused before the banner (one missed answer is not a lost connection)
  const BUSY_S = 120;       // accepting but silent this long -> probably hung

  const box = document.createElement('div');
  box.id = 'comfyLost';
  box.style.cssText = 'position:fixed;top:50%;left:50%;transform:translate(-50%,-50%);'
    + 'z-index:10000;display:none;align-items:center;gap:12px;max-width:min(760px,calc(100vw - 32px));padding:10px 14px;'
    + 'background:var(--bg-card,#26262a);border:1px solid var(--accent-warning,#f0703a);border-left-width:4px;'
    + 'border-radius:3px;box-shadow:0 6px 24px rgba(0,0,0,.5);font-size:13px;color:var(--text-main,#e6e6e8)';
  box.innerHTML = `<span id="comfyLostDot" style="width:9px;height:9px;border-radius:50%;background:var(--accent-warning,#f0703a);flex:none"></span>
    <span style="flex:1;min-width:0"><b id="comfyLostTitle"></b><br><span id="comfyLostText" style="color:var(--text-muted,#9a9aa0)"></span></span>
    <button class="btn" id="comfyLostBtn" style="flex:none;padding:5px 14px;font-weight:700;border:0;background:var(--accent-warning,#f0703a);color:var(--on-accent,#1c1c1e)">🔁 Przeładuj ComfyUI</button>`;
  document.body.append(box);
  const $ = (id) => document.getElementById(id);

  let wasUp = false;
  let downPolls = 0;
  let busySince = null;
  let shown = false;
  let reloading = null;     // time the reload was clicked
  let hideT = null;
  let handedShown = false;  // toasts of the hand-over to Comfy Desktop: once each
  let waitShown = false;

  function show(title, text, { btn = true, ok = false } = {}) {
    clearTimeout(hideT);
    shown = true;
    $('comfyLostTitle').textContent = title;
    $('comfyLostText').textContent = text;
    $('comfyLostBtn').style.display = btn ? '' : 'none';
    const col = ok ? 'var(--accent-success,#10b981)' : 'var(--accent-warning,#f0703a)';
    box.style.borderColor = col; $('comfyLostDot').style.background = col;
    box.style.display = 'flex';
  }

  async function poll() {
    let h = null;
    try { h = await window.UI.api('GET', '/api/comfy/health'); } catch (e) { /* MatteDesk itself gone */ }
    if (h) handle(h);
    setTimeout(poll, POLL_MS);
  }

  // "▶ Start ComfyUI" next to the indicator while a local ComfyUI is offline (user request 2026-12-14);
  // same start as the Doctor button (POST /api/comfy/start: Comfy Desktop open / port taken = blocked, told in a dialog)
  let startClicked = false;
  function startBtn() {
    let b = document.getElementById('comfyStartBtn');
    if (b) return b;
    const ind = document.getElementById('comfyStatusIndicator');
    if (!ind) return null;
    b = document.createElement('button');
    b.type = 'button';
    b.id = 'comfyStartBtn';
    b.className = 'btn btn-secondary';
    b.style.cssText = 'display:none;margin-left:6px;padding:3px 10px;font-weight:700';
    b.textContent = '▶ Uruchom ComfyUI';
    b.title = 'Uruchom ComfyUI (jak przycisk w Doktorze)';
    ind.after(b);
    b.addEventListener('click', async () => {
      b.disabled = true;
      startClicked = true;
      const st = await window.UI.api('POST', '/api/comfy/start').catch((e) => ({ state: 'failed', error: e.message }));
      b.disabled = false;
      const v = window.viewer;
      if (st.state === 'failed' || st.state === 'blocked') {
        startClicked = false;
        const title = st.state === 'failed' ? 'Nie udało się uruchomić ComfyUI' : 'ComfyUI – nie uruchamiam drugiego';
        if (v && v.uiDialog) v.uiDialog({ title, tone: st.state === 'failed' ? 'error' : undefined, html: v.esc(st.error || '') });
      }
    });
    return b;
  }

  // footer indicator ("ComfyUI :8001 [Online]"): app.js sets it once at start, kept current from here
  function footer(h) {
    const t = document.getElementById('comfyStatusText');
    const dot = document.querySelector('.status-dot');
    if (!t || !dot) return;
    const sb = startBtn();
    if (sb) sb.style.display = (h.comfy === 'down' && h.local && h.launch !== 'starting') ? '' : 'none';
    if (startClicked && h.launch === 'failed') {
      startClicked = false;
      window.UI.api('GET', '/api/comfy/launch').then((ls) => {
        const v = window.viewer;
        if (v && v.uiDialog) v.uiDialog({ title: 'Nie udało się uruchomić ComfyUI', tone: 'error', html: v.esc(ls.error || '') });
      }).catch(() => {});
    }
    if (h.comfy === 'up') startClicked = false;
    const port = h.port ? `:${h.port}` : '';
    if (h.launch === 'starting' && h.comfy !== 'up') t.textContent = 'ComfyUI: uruchamiam…';
    else if (h.comfy === 'up') t.textContent = `ComfyUI ${port} [Online]`;
    else if (h.comfy === 'busy') t.textContent = `ComfyUI ${port} [nie odpowiada]`;
    else t.textContent = `ComfyUI: Offline ${h.port ? `(${h.port})` : ''}`;
    dot.classList.toggle('online', h.comfy === 'up');
  }

  async function handle(h) {
    footer(h);
    if (h.handover === 'handed' && !handedShown) {
      handedShown = true;
      if (window.UI && window.UI.toast) window.UI.toast('Comfy Desktop przejął ComfyUI – serwer uruchomiony przez MatteDesk został zamknięty.', 8000);
    }
    if (h.handover === 'waiting' && !waitShown) {
      waitShown = true;
      if (window.UI && window.UI.toast) window.UI.toast('Comfy Desktop czeka na ComfyUI – MatteDesk zwolni go po zakończeniu liczenia.', 10000);
    }
    if (h.comfy === 'up') {
      downPolls = 0; busySince = null;
      if (shown) {
        shown = false; reloading = null;
        show('ComfyUI znów działa', 'Liczenie przerwane przez utratę połączenia – uruchom je jeszcze raz.', { btn: false, ok: true });
        shown = false;
        hideT = setTimeout(() => { box.style.display = 'none'; }, 6000);
        if (window.viewer && window.viewer.checkDoctorStatus) window.viewer.checkDoctorStatus();
      }
      wasUp = true;
      return;
    }
    if (h.comfy === 'down') { downPolls += 1; busySince = null; } else { downPolls = 0; busySince = busySince || Date.now(); }
    if (h.launch === 'starting' && (shown || reloading)) {
      show('Uruchamiam ComfyUI…', `${Math.round((Date.now() - (reloading || Date.now())) / 1000)} s – zwykle 30–90 s.`, { btn: false });
      return;
    }
    if (reloading && h.launch === 'failed') {
      reloading = null;
      let err = '';
      try { err = (await window.UI.api('GET', '/api/comfy/launch')).error || ''; } catch (e) { /* ignore */ }
      show('Nie udało się uruchomić ComfyUI', err || 'Sprawdź okno ComfyUI.');
      return;
    }
    if (!wasUp && !reloading) return;
    const busyS = busySince ? (Date.now() - busySince) / 1000 : 0;
    if (h.comfy === 'down' && downPolls >= DOWN_POLLS) {
      if (!h.local) show('Połączenie z ComfyUI zerwane', 'ComfyUI na drugim komputerze nie odpowiada – zrestartuj go tam.', { btn: false });
      else if (h.desktop_app) show('Połączenie z ComfyUI zerwane', 'ComfyUI jest zamknięty. Uruchom go w Comfy Desktop – MatteDesk połączy się sam; potem policz ponownie.', { btn: false });
      else show('Połączenie z ComfyUI zerwane', 'ComfyUI nie odpowiada (zamknięty albo padł). Przeładuj go – potem policz ponownie.');
    } else if (h.comfy === 'busy' && busyS >= BUSY_S) {
      const head = `Od ${Math.round(busyS)} s przyjmuje połączenie, ale nie odpowiada – może liczy albo się zawiesił. `;
      if (!h.local) show('ComfyUI nie odpowiada', head + 'Zrestartuj go na drugim komputerze.', { btn: false });
      else if (h.owned) show('ComfyUI nie odpowiada', head + 'Przeładuj go, jeśli to nie wczytywanie dużych danych.');
      else show('ComfyUI nie odpowiada', head + 'MatteDesk go nie uruchamiał, więc go nie zamyka – poczekaj albo zrestartuj go w Comfy Desktop / w jego oknie.', { btn: false });
    }
  }

  $('comfyLostBtn').addEventListener('click', async () => {
    const v = window.viewer;
    $('comfyLostBtn').disabled = true;
    reloading = Date.now();
    try {
      let r = await fetch('/api/comfy/reload', { method: 'POST' });
      let d = await r.json();
      if (r.ok && d.state === 'busy') {   // our own server, silent: closing it loses what it computes -> ask
        const busyS = busySince ? Math.round((Date.now() - busySince) / 1000) : 0;
        const ask = `ComfyUI uruchomiony przez MatteDesk (PID ${d.pid}) nie odpowiada od ${busyS} s. Zostanie zamknięty i uruchomiony od nowa – to, co liczył, przepadnie.`;
        if (v && v.uiConfirm && !(await v.uiConfirm(ask, { title: 'Zamknąć i uruchomić ComfyUI od nowa?', ok: '🔁 Zamknij i uruchom' }))) {
          reloading = null; $('comfyLostBtn').disabled = false; return;
        }
        r = await fetch('/api/comfy/reload?force=1', { method: 'POST' });
        d = await r.json();
      }
      if (!r.ok) {
        reloading = null;
        show('Nie udało się przeładować ComfyUI', d.detail || '', { btn: false });
      } else if (d.state === 'blocked') {
        reloading = null;
        show('ComfyUI – nie uruchamiam drugiego', d.error || '', { btn: false });
      } else if (d.state === 'failed') {
        reloading = null;
        show('Nie udało się uruchomić ComfyUI', d.error || '');
      } else {
        show('Uruchamiam ComfyUI…', d.killed ? `Zamknięto zawieszony proces ${d.killed}.` : 'Zwykle 30–90 s.', { btn: false });
      }
    } catch (e) {
      reloading = null;
      show('Nie udało się przeładować ComfyUI', String(e));
    }
    $('comfyLostBtn').disabled = false;
  });

  poll();
})();
