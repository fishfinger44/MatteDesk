// MatteDesk – Copyright (C) 2026 Lech Gruszewski
// SPDX-License-Identifier: GPL-3.0-or-later
// Typing in a window above the progress window (user 2026-12-15): after „Create project” the proxy job runs while
// „＋ Nowy obiekt” is open – the real static/ui.js + static/jobs.js in jsdom; keys must reach the dialog, not be swallowed.
const fs = require('fs');
const path = require('path');
const { JSDOM } = require('jsdom');
const read = (n) => fs.readFileSync(path.join(__dirname, '..', '..', 'static', n), 'utf-8');
const fail = (m) => { console.error('FAIL', m); process.exit(1); };
const dom = new JSDOM('<!DOCTYPE html><body></body>', { runScripts: 'outside-only', url: 'http://localhost/' });
const w = dom.window;
w.eval(read('ui.js'));
const job = { id: 1, label: "Naprawa plate'ów", state: 'running', step: 'proxy', done: 3, total: 90, elapsed_s: 2 };
w.UI.api = async () => ({ jobs: [job], gpu: null });
w.eval(read('jobs.js'));
const key = (el, k) => { const e = new w.KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true }); el.dispatchEvent(e); return e; };
setTimeout(() => {
  const modal = w.document.getElementById('jobModal');
  if (modal.style.display !== 'flex') fail('the progress window is open');
  if (!key(w.document.body, 'a').defaultPrevented) fail('no window above: shortcuts stay blocked');
  let closed = false;
  w.UI.form({ title: 't', html: '<input id="nm">', focus: 'nm' }).then(() => { closed = true; });
  const inp = w.document.getElementById('nm');
  if (key(inp, 'a').defaultPrevented) fail('a letter typed into the dialog was swallowed');
  key(inp, 'Escape');
  if (modal.style.display !== 'flex') fail('Esc belongs to the dialog, the progress window stays');
  setTimeout(() => {
    if (!closed || w.document.querySelector('.md-dialog')) fail('Esc closes the dialog');
    if (!key(w.document.body, 'a').defaultPrevented) fail('blocked again after the dialog is gone');
    console.log('OK'); process.exit(0);
  }, 20);
}, 50);
