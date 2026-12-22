// MatteDesk – Copyright (C) 2026 Lech Gruszewski
// SPDX-License-Identifier: GPL-3.0-or-later
// static/project_menu.js – UI v4 (docs/PLAN_UI_PROSTY.md p. 1 + 2, decision 1; agent A1):
//   • the „Projekt ▾” menu in #projectMenu: Nowy… · Otwórz… · Ostatnie ▸ · Plate'y… · Zapisz · Zapisz jako…
//   • shortcuts Ctrl+S (save), Ctrl+Shift+S (save as), Ctrl+O (open) – no Ctrl+N, the browser / Edge --app keeps it
//   • the start screen in #startScreen while no project is open (big „＋ Nowy projekt” / „📂 Otwórz projekt” + recent)
//   • window.MD.openProjectDialog(mode) – 'new' | 'open' | 'plates' (app.js showProjectModal does the dialog itself)
//   • after „Nowy…” creates a project without objects: window.MD.openNewObject() (the „＋ Nowy obiekt” window)
//   • „Zapisz jako…”: full copy of <work>/matte_desk/ or settings + keys only (POST /api/project/save, sizes first)
(() => {
  const V = () => window.viewer;
  const esc = (t) => (window.UI ? window.UI.esc(t) : String(t ?? ''));
  const toast = (t, ms) => (window.UI ? window.UI.toast(t, ms) : console.log(t));
  const loaded = () => !!(V() && V().projectLoaded);
  const RECENT_ON_START = 5;

  // ------------------------------------------------------------------ actions
  function openDialog(mode = 'open', workDir = '') {
    const v = V();
    if (!v || !v.showProjectModal) return;
    if (mode === 'plates' && !loaded()) { toast("Najpierw otwórz projekt – plate'y należą do projektu"); return; }
    closeMenu();
    v.showProjectModal(mode, workDir);
  }

  // „Otwórz…” (user 2026-12-05): straight to the system file picker for the shot manifest – no dialog in between.
  // The work folder = the manifest's folder (project.json picked inside <work>/matte_desk = its parent); the plates come
  // from the manifest / project.json (inspectWorkingDir fills them), then the same open as the dialog's button.
  function workDirOf(path) {
    const parts = String(path).replaceAll('\\', '/').split('/');
    const file = parts.pop().toLowerCase();
    if (file === 'project.json' && parts.length && parts[parts.length - 1].toLowerCase() === 'matte_desk') parts.pop();
    return parts.join('/');
  }
  async function openFile() {
    const v = V();
    if (!v || !v.openOrCreateProject) return;
    closeMenu();
    let path = '';
    try {
      const init = v.currentWorkDir ? String(v.currentWorkDir).replace(/\/+$/, '').split('/').slice(0, -1).join('/') : '';
      const d = await window.UI.api('POST', '/api/dialog/pick_file', { title: 'Otwórz projekt – wybierz manifest ujęcia (shot_manifest_*.json)', initial_dir: init, kind: 'manifest' });
      path = (d && d.path) || '';
    } catch (e) { toast(`Okno wyboru pliku niedostępne: ${e.message}`); openDialog('open'); return; }
    if (!path) return;   // cancelled
    const dir = workDirOf(path);
    v.showProjectModal('open', dir);
    v.openProjectModal.style.display = 'none';   // fields only – the dialog stays hidden
    if (v.inspectWorkingDir) await v.inspectWorkingDir(dir);
    await v.openOrCreateProject();
    // not opened (not a project folder, missing plate …): show the filled dialog so the user can fix it
    const n = (p) => String(p || '').replaceAll('\\', '/').replace(/\/+$/, '').toLowerCase();
    if (n(v.currentWorkDir) !== n(dir)) v.openProjectModal.style.display = 'flex';
  }

  async function recent() {
    try {
      const r = await fetch('/api/project/recent');
      return ((await r.json()).recent || []).filter((it) => it && it.work_dir);
    } catch (e) { return []; }
  }

  async function save() {
    if (!loaded()) { toast('Brak otwartego projektu do zapisania'); return; }
    try {
      const d = await window.UI.api('POST', '/api/project/save', {});
      toast('✓ Projekt zapisany (project.json)'); console.log('[MatteDesk] saved', d.saved);
    } catch (e) { toast(`Błąd zapisu projektu: ${e.message}`); }
  }

  async function saveAs() {
    if (!loaded()) { toast('Brak otwartego projektu do zapisania'); return; }
    let sz;
    try {
      const d = await window.UI.api('POST', '/api/project/save', { dry_run: true });
      sz = { ...d.sizes, manifestName: d.manifest_name || '' };
    } catch (e) { toast(`Błąd: ${e.message}`); return; }
    const B = window.UI.bytes;
    const cur = String(V().currentWorkDir || '').replaceAll('\\', '/').replace(/\/+$/, '');
    const target = await window.UI.form({
      title: 'Zapisz projekt jako…', ok: 'Zapisz kopię', okTitle: 'Skopiuj projekt do nowego folderu i otwórz kopię',
      focus: 'pmSaveAsDir',
      html: `<div class="pm-saveas">
          <div class="muted">Kopia folderu narzędzia <code>${esc(cur)}/matte_desk</code> w nowym folderze ujęcia. Manifest ujęcia
            zostaje bez zmian – nowy folder dostaje jego kopię. Po zapisaniu otworzy się kopia.</div>
          <label class="md-field">Nowy folder ujęcia
            <span class="pm-row"><input id="pmSaveAsDir" class="form-input" placeholder="np. D:/projekty/film/work/SH010_v2" autocomplete="off">
            <button type="button" class="btn btn-secondary btn-sm" id="pmSaveAsBrowse" title="Wybierz folder i nazwę pliku w oknie systemu „Zapisz jako”">📁 Wybierz…</button></span></label>
          <label class="md-field">Nazwa pliku manifestu kopii
            <input id="pmSaveAsName" class="form-input" value="${esc(sz.manifestName)}" autocomplete="off">
            <span class="muted">zawsze shot_manifest_….json – po tym MatteDesk rozpoznaje ujęcie przy otwieraniu</span></label>
          <label class="pm-choice"><input type="radio" name="pmSaveAsMode" value="full" checked>
            <span><b>Pełna kopia</b> – ${esc(B(sz.full.bytes))} (${sz.full.files} plików)<br>
            <span class="muted">wszystkie wyniki, wersje, proxy i cache – kopia otwiera się policzona</span></span></label>
          <label class="pm-choice"><input type="radio" name="pmSaveAsMode" value="light">
            <span><b>Tylko ustawienia + klucze</b> – ${esc(B(sz.light.bytes))} (${sz.light.files} plików)<br>
            <span class="muted">obiekty, klucze, strefy, pas, ustawienia; wyniki do przeliczenia</span></span></label>
        </div>`,
      check: (root) => (root.querySelector('#pmSaveAsDir').value.trim() ? '' : null),
      submit: (root) => ({ target: root.querySelector('#pmSaveAsDir').value.trim(),
                           manifest_name: root.querySelector('#pmSaveAsName').value.trim(),
                           mode: root.querySelector('input[name="pmSaveAsMode"]:checked').value }),
    });
    if (!target) return;
    const v = V();
    v.showLoading(true, 'Zapisz jako… – kopiowanie projektu');
    let res;
    try {
      res = await window.UI.api('POST', '/api/project/save', target);
    } catch (e) {
      v.showLoading(false);
      window.UI.dialog({ title: 'Zapisz jako… – nie udało się', tone: 'error', html: esc(e.message) });
      return;
    }
    v.showLoading(false);
    const list = (a) => a.slice(0, 8).map((x) => `<li><code>${esc(x)}</code></li>`).join('') + (a.length > 8 ? `<li>… i ${a.length - 8} więcej</li>` : '');
    await window.UI.dialog({
      title: '✓ Zapisano kopię projektu', tone: 'ok', ok: 'Otwórz kopię',
      html: `<div><code>${esc(res.work_root)}</code> – ${res.files} plików, ${esc(B(res.bytes))}
          (${res.mode === 'light' ? 'ustawienia + klucze' : 'pełna kopia'}).</div>
        ${res.rewritten.length ? `<div class="pm-paths">Ścieżki przepisane na nowy folder:<ul>${list(res.rewritten)}</ul></div>` : ''}
        ${res.outside.length ? `<div class="pm-paths pm-warn">Zostają w starym folderze (działają, dopóki on istnieje):<ul>${list(res.outside)}</ul></div>` : ''}`,
    });
    v.showProjectModal('open', res.work_root);
    v.openOrCreateProject();
  }
  // the native „Save as” window for the save-as fields (user 2026-12-05): folder AND manifest file name at once
  document.addEventListener('click', async (e) => {
    if (!e.target.closest || !e.target.closest('#pmSaveAsBrowse')) return;
    const dir = document.getElementById('pmSaveAsDir'), name = document.getElementById('pmSaveAsName');
    const cur = String((V() || {}).currentWorkDir || '').replaceAll('\\', '/').replace(/\/+$/, '');
    try {
      const r = await window.UI.api('POST', '/api/dialog/pick_file', {
        kind: 'save_manifest', title: 'Zapisz projekt jako – folder nowego ujęcia i nazwa pliku manifestu',
        initial_dir: (dir && dir.value.trim()) || cur.split('/').slice(0, -1).join('/'), initial_file: name ? name.value.trim() : '' });
      if (!r.path) return;   // cancelled
      const parts = r.path.replaceAll('\\', '/').split('/');
      const file = parts.pop();
      if (dir) { dir.value = parts.join('/'); dir.dispatchEvent(new Event('input', { bubbles: true })); }
      if (name && file) name.value = file;
    } catch (err) { /* picker unavailable – type the path */ }
  });

  // ------------------------------------------------------------------ menu
  let menuEl = null;
  function closeMenu() { if (menuEl) { menuEl.remove(); menuEl = null; } }

  function item(label, key, run, { disabled = false, title = '' } = {}) {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'pm-item'; b.disabled = disabled;
    if (title) b.title = title;
    b.innerHTML = `<span>${esc(label)}</span>${key ? `<kbd>${esc(key)}</kbd>` : ''}`;
    if (run) b.addEventListener('click', (e) => { e.stopPropagation(); closeMenu(); run(); });
    return b;
  }

  async function openMenu(anchor) {
    if (menuEl) { closeMenu(); return; }
    const m = document.createElement('div');
    m.className = 'pm-menu'; m.setAttribute('role', 'menu');
    const has = loaded();
    m.append(
      item('Nowy…', '', () => openDialog('new'), { title: 'Nowy projekt ujęcia: folder roboczy + Beauty' }),
      item('Otwórz…', 'Ctrl+O', () => openFile(), { title: 'Otwórz istniejący projekt – wybierz plik manifestu ujęcia' }));
    const sub = document.createElement('div');
    sub.className = 'pm-sub';
    const subBtn = item('Ostatnie', '▸', null, { title: 'Ostatnio otwierane projekty' });
    subBtn.classList.add('pm-sub-btn');
    const subList = document.createElement('div');
    subList.className = 'pm-menu pm-sub-list';
    subList.innerHTML = '<div class="pm-empty">…</div>';
    sub.append(subBtn, subList);
    m.append(sub, document.createElement('hr'),
      item("Plate'y…", '', () => openDialog('plates'), { disabled: !has, title: "Plate'y otwartego projektu: pomocnicze, naprawa" }),
      document.createElement('hr'),
      item('Zapisz', 'Ctrl+S', save, { disabled: !has, title: 'Projekt zapisuje się sam – tu wymuszenie zapisu project.json' }),
      item('Zapisz jako…', 'Ctrl+Shift+S', saveAs, { disabled: !has, title: 'Kopia projektu w nowym folderze: pełna albo ustawienia + klucze' }));
    subBtn.addEventListener('click', (e) => { e.stopPropagation(); sub.classList.toggle('open'); });
    document.body.appendChild(m);
    const r = anchor.getBoundingClientRect();
    m.style.left = `${Math.max(8, r.left)}px`; m.style.top = `${r.bottom + 4}px`;
    menuEl = m;
    const items = await recent();
    if (menuEl !== m) return;
    subList.innerHTML = '';
    if (!items.length) subList.innerHTML = '<div class="pm-empty">brak</div>';
    items.forEach((it) => {
      const b = item('', '', () => openRecent(it), { title: it.exists ? `Otwórz ${it.work_dir}` : `Katalog nie istnieje na dysku: ${it.work_dir}` });
      const parts = it.work_dir.replace(/\/+$/, '').split('/');
      b.classList.add('pm-recent');
      b.innerHTML = `<b>${it.exists ? '' : '⚠ '}${esc(parts.pop())}</b><span>${esc(parts.join('/'))}</span>`;
      subList.appendChild(b);
    });
  }

  // a recent project: straight open when the folder has a manifest; otherwise the dialog (scan panel / wizard)
  function openRecent(it) {
    if (!it.exists) { toast(`⚠ Katalog nie istnieje: ${it.work_dir}`); return; }
    openDialog('open', it.work_dir);
    const v = V();
    let tries = 0;   // inspectWorkingDir fills the fields; open as soon as the manifest was found
    const wait = setInterval(() => {
      const hint = v.workDirStatusHint;
      if (hint && /success/.test(hint.className)) { clearInterval(wait); v.openOrCreateProject(); }
      else if (++tries > 40 || (hint && /warning|error/.test(hint.className))) clearInterval(wait);
    }, 100);
  }

  document.addEventListener('mousedown', (e) => {
    if (menuEl && !menuEl.contains(e.target) && !e.target.closest('#openProjectModalBtn')) closeMenu();
  }, true);

  // ------------------------------------------------------------------ start screen
  async function renderStart() {
    const box = document.getElementById('startScreen');
    if (!box) return;
    const show = !loaded();
    document.body.classList.toggle('md-no-project', show);
    box.hidden = !show;
    if (!show) return;
    if (!box.dataset.built) {
      box.dataset.built = '1';
      box.innerHTML = `<div class="ss-card">
          <div class="ss-btns">
            <button type="button" class="ss-big" id="ssNewBtn" title="Nowy projekt ujęcia: folder roboczy + Beauty"><span class="ss-ico">＋</span>Nowy projekt</button>
            <button type="button" class="ss-big" id="ssOpenBtn" title="Otwórz istniejący projekt (Ctrl+O)"><span class="ss-ico">📂</span>Otwórz projekt</button>
          </div>
          <div class="ss-recent" id="ssRecent"></div>
        </div>`;
      box.querySelector('#ssNewBtn').addEventListener('click', () => openDialog('new'));
      box.querySelector('#ssOpenBtn').addEventListener('click', () => openFile());
    }
    const items = (await recent()).slice(0, RECENT_ON_START);
    const list = box.querySelector('#ssRecent');
    list.innerHTML = items.length ? '<div class="ss-recent-title">Ostatnie projekty</div>' : '';
    items.forEach((it) => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'ss-recent-item'; b.disabled = !it.exists;
      b.title = it.exists ? 'Otwórz ten projekt' : 'Katalog nie istnieje na dysku';
      const parts = it.work_dir.replace(/\/+$/, '').split('/');
      b.innerHTML = `<b>${esc(parts.pop())}</b><span>${esc(parts.join('/'))}</span>`;
      b.addEventListener('click', () => openRecent(it));
      list.appendChild(b);
    });
  }

  // ------------------------------------------------------------------ wiring
  function buildButton() {   // the static „📁 Projekt ▾” button of index.html (id kept: header_fit never folds it)
    const btn = document.getElementById('openProjectModalBtn');
    if (!btn || btn.dataset.pm) return;
    btn.dataset.pm = '1';
    btn.addEventListener('click', (e) => openMenu(e.currentTarget));
  }

  function installHook() {
    window.MD = window.MD || {};
    window.MD.openProjectDialog = (mode) => openDialog(mode || 'open');
  }
  // the shot pill under the header (name · frames · resolution · colour space): a click = the project's plates (2026-12-05)
  function wirePill() {
    const pill = document.getElementById('shotInfoPill');
    if (!pill || pill.dataset.pm) return;
    pill.dataset.pm = '1';
    const go = () => { if (loaded()) openDialog('plates'); else openFile(); };
    pill.addEventListener('click', go);
    pill.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } });
  }

  window.addEventListener('keydown', (e) => {
    if (!(e.ctrlKey || e.metaKey) || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === 's') {
      e.preventDefault(); e.stopPropagation();
      if (e.shiftKey) saveAs(); else save();
    } else if (k === 'o' && !e.shiftKey) {
      e.preventDefault(); e.stopPropagation();
      openFile();
    } else return;
    closeMenu();
  }, true);
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeMenu(); });

  window.addEventListener('md-project', () => renderStart());
  window.addEventListener('md-project-dialog-done', async (e) => {
    const d = e.detail || {};
    // the rest of the proxies waits for the first object (static/plate_repair.js) – no palette = they start now
    const release = () => { if (window.MD_PLATE_REPAIR && window.MD_PLATE_REPAIR.releaseProxies) window.MD_PLATE_REPAIR.releaseProxies(); };
    if (d.mode !== 'new' || !window.MD || !window.MD.openNewObject) { release(); return; }
    // „🔧 Napraw” on at a plate of the dialog (static/plate_repair.js): the new project opens in the 🔧 Naprawa view on
    // that plate – repair before the first object; otherwise straight to Cut-out with „＋ Nowy obiekt” (user 2026-12-14)
    const fix = window.MD_PLATE_REPAIR && window.MD_PLATE_REPAIR.takeGoRepair ? window.MD_PLATE_REPAIR.takeGoRepair() : null;
    if (fix && window.MD.openPlatesView) {
      if (window.MD_CLEANUP && window.MD_CLEANUP.mode !== 'cut') window.MD_CLEANUP.setMode('cut', false);
      setTimeout(() => window.MD.openPlatesView(fix), 150);
      return;
    }
    try {   // only a project without objects (a folder that already had a project just opens)
      const objs = await window.UI.api('GET', '/api/objects');
      const list = Array.isArray(objs) ? objs : [...(objs.objects || []), ...(objs.groups || [])];
      if (!list.length) setTimeout(() => window.MD.openNewObject(), 150);
      else release();
    } catch (err) { release(); /* no list = no palette */ }
  });

  installHook();
  wirePill();
  window.addEventListener('DOMContentLoaded', () => {
    installHook();   // after objects.js built window.MD (its placeholder is replaced)
    buildButton();
    renderStart();
    setTimeout(renderStart, 1500);   // the startup reopen of the last project may land after the first paint
  });
  window.MD_PROJECT_MENU = { openDialog, save, saveAs, openMenu, renderStart };
})();
