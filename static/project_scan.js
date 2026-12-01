// MatteDesk – Copyright (C) 2026 Lech Gruszewski
// SPDX-License-Identifier: GPL-3.0-or-later
// static/project_scan.js – project dialog: a folder with MatteDesk data but no shot manifest (the matte_desk/ folder
// was moved, or the manifest lost; user decision 2026-11-24). Shows the objects and what is computed
// (POST /api/project/scan), lets the user pick the beauty plate and recreates the manifest (POST /api/project/recover),
// then opens the folder the normal way (app.inspectWorkingDir + app.openOrCreateProject).
(function () {
  const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const panel = () => document.getElementById('projectScanPanel');

  function hide() {
    const p = panel();
    if (p) { p.style.display = 'none'; p.innerHTML = ''; }
  }

  function objRows(objects) {
    const byName = new Map(objects.map((o) => [o.name, o]));
    const rows = [];
    const row = (o, indent) => {
      const chips = o.computed.length
        ? o.computed.map((c) => `<span class="ps-chip">${esc(c)}</span>`).join('')
        : '<span class="ps-dim">nic nie policzone</span>';
      const runs = o.runs.length ? `wersje: ${esc(o.runs.join(', '))}` : '';
      const exp = o.exported ? ' · ✓ eksport' : '';
      rows.push(`<tr><td class="ps-name">${indent ? '&nbsp;&nbsp;└ ' : ''}${o.kind === 'group' ? '▣ ' : ''}${esc(o.name)}</td>` +
        `<td>${chips}<span class="ps-dim">${runs ? ' ' + runs : ''}${exp}</span></td></tr>`);
    };
    objects.filter((o) => !o.group || !byName.has(o.group)).forEach((o) => {
      row(o, false);
      if (o.kind === 'group') objects.filter((m) => m.group === o.name).forEach((m) => row(m, true));
    });
    return rows.join('');
  }

  function render(app, s) {
    const p = panel();
    if (!p) return;
    const cands = s.beauty_candidates || [];
    const best = cands[0] ? cands[0].pattern : '';
    const where = s.moved ? `Folder przeniesiony z: <span class="ps-name">${esc(s.old_work_dir)}</span>` : 'Brak manifestu ujęcia.';
    p.innerHTML =
      `<h4>Znaleziono dane MatteDesk bez manifestu ujęcia</h4>` +
      `<div class="ps-meta">${esc(s.shot)} · klatki ${esc(s.first)}–${esc(s.last)} · ${esc(s.plate_w)}×${esc(s.plate_h)} · ` +
      `${esc(s.objects.length)} obiektów<br>${where}</div>` +
      (s.objects.length ? `<table>${objRows(s.objects)}</table>` : '<div class="ps-dim">Brak obiektów.</div>') +
      `<div>Plate beauty:${s.old_manifest_exists ? ' <span class="ps-dim">(ze starego manifestu)</span>' : ''}</div>` +
      (cands.length > 1 ? `<div class="ps-cands">${cands.map((c) =>
        `<button type="button" class="btn btn-ghost btn-sm" data-pat="${esc(c.pattern)}" title="${esc(c.why)}">` +
        `${esc(c.pattern)} (${esc(c.first)}–${esc(c.last)})</button>`).join('')}</div>` : '') +
      `<div class="ps-row"><input type="text" class="form-input" id="psBeauty" value="${esc(best)}" ` +
      `placeholder="Ścieżka plate'u beauty (#### albo folder)">` +
      `<button type="button" class="btn btn-ghost btn-sm" id="psBrowse" title="Wybierz plik klatki">🎞️</button></div>` +
      (cands.length ? '' : `<div class="field-hint warning">Nie znaleziono plate'u beauty – wskaż go.</div>`) +
      `<div class="ps-row"><button type="button" class="btn btn-primary btn-sm" id="psRecover">` +
      `Odtwórz manifest i otwórz</button><span class="ps-dim">Nowy manifest w ${esc(s.work_root)}</span></div>` +
      `<div class="field-hint" id="psStatus"></div>`;
    p.style.display = '';
    p.querySelectorAll('.ps-cands button').forEach((b) => b.addEventListener('click', () => {
      p.querySelector('#psBeauty').value = b.dataset.pat;
    }));
    p.querySelector('#psBrowse').addEventListener('click', async () => {
      try {
        const res = await fetch('/api/dialog/pick_file', { method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ title: window.mdT('Wybierz klatkę plate\'u beauty') }) });
        const d = await res.json();
        if (d.path) p.querySelector('#psBeauty').value = d.path;
      } catch (e) { /* picker unavailable: type the path */ }
    });
    p.querySelector('#psRecover').addEventListener('click', () => recover(app, s));
  }

  async function recover(app, s) {
    const p = panel();
    const status = p.querySelector('#psStatus');
    const btn = p.querySelector('#psRecover');
    btn.disabled = true;
    status.className = 'field-hint';
    status.textContent = 'Tworzenie manifestu…';
    try {
      const res = await fetch('/api/project/recover', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dir_path: s.work_root, beauty: p.querySelector('#psBeauty').value.trim() }) });
      const d = await res.json();
      if (!res.ok) {
        status.className = 'field-hint error';
        status.textContent = `Nie udało się: ${d.detail || res.status}`;
        btn.disabled = false;
        return;
      }
      [app.inputBeautyPlate, app.inputCleanPlate, app.inputBacklitPlate, app.inputDepthPlate].forEach((i) => { if (i) i.value = ''; });
      app.workDirInput.value = d.work_root;
      hide();
      await app.inspectWorkingDir(d.work_root);
      await app.openOrCreateProject();
      const notes = [];
      if (d.remapped && d.remapped.length) notes.push(`poprawione ścieżki: ${d.remapped.length}`);
      if (d.missing && d.missing.length) notes.push(`brak na dysku: ${d.missing.join(', ')}`);
      if (notes.length && app.showToast) app.showToast(`Manifest odtworzony – ${notes.join(' · ')}`);
    } catch (e) {
      status.className = 'field-hint error';
      status.textContent = `Błąd połączenia: ${e}`;
      btn.disabled = false;
    }
  }

  // called by app.inspectWorkingDir when the folder has no manifest; returns true when MatteDesk data was found
  async function check(app, dirPath) {
    hide();
    try {
      const res = await fetch('/api/project/scan', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dir_path: dirPath }) });
      const s = await res.json();
      if (!s.found) return false;
      if (s.manifest_found) {          // the matte_desk/ folder itself was picked: open its shot folder instead
        app.workDirInput.value = s.work_root;
        await app.inspectWorkingDir(s.work_root);
        return true;
      }
      if (!s.recoverable) return false;
      app.workDirInput.value = s.work_root;   // the matte_desk folder itself picked -> its shot folder
      render(app, s);
      return true;
    } catch (e) {
      return false;
    }
  }

  const shown = () => { const p = panel(); return !!(p && p.style.display !== 'none'); };

  window.MD_PROJECT_SCAN = { check, hide, shown };
})();
