// MatteDesk – Copyright (C) 2026 Lech Gruszewski
// SPDX-License-Identifier: GPL-3.0-or-later
// EV / γ moved but not applied: the question before a model call (user 2026-12-21), real ui.js + exposure.js in jsdom.
const fs = require('fs');
const path = require('path');
const { JSDOM } = require('jsdom');
const read = (n) => fs.readFileSync(path.join(__dirname, '..', '..', 'static', n), 'utf-8');
const ok = (c, m) => { if (!c) { console.error('FAIL', m); process.exit(1); } };
const tick = () => new Promise((r) => setTimeout(r, 10));
const dom = new JSDOM(`<!DOCTYPE html><body><div id="exposureCtl"><input id="expEv" value="0"><input id="expGamma" value="1">
  <button id="expApply"></button><button id="expReset"></button><button id="expMenu"></button><span id="expInfo"></span><div id="expBody"></div></div></body>`,
{ runScripts: 'outside-only', url: 'http://localhost/' });
const w = dom.window, calls = [];
let saved = { ev: 0, gamma: 1 };
w.fetch = async (url, o) => {
  calls.push(`${o.method} ${url}`);
  if (o.method === 'PUT') { const b = JSON.parse(o.body); saved = { ev: b.ev, gamma: b.gamma }; }
  return { ok: true, status: 200, json: async () => ({ available: true, beauty: saved, backlit: { ev: 0, gamma: 1 } }) };
};
w.viewer = { activePlate: 'beauty', currentFrame: 5, goToFrame() {}, bumpPlate() {}, plateSelect: { options: [] } };
w.eval(read('ui.js'));
w.MD = { api: w.UI.api };
w.eval(read('exposure.js'));
const $ = (s) => w.document.querySelector(s);
const press = (n) => $(`.md-dialog button[data-r="${n}"]`).click();
const moved = () => { $('#expEv').value = '-3.8'; $('#expGamma').value = '0.75'; };
const posts = () => calls.filter((c) => c.startsWith('POST /api/object'));
(async () => {
  await tick(); await w.MD_EXPOSURE.load();
  await w.UI.api('POST', '/api/object/a/videomama');
  ok(!$('.md-dialog') && posts().length === 1, 'nothing moved: no question');
  moved(); calls.length = 0;
  await w.UI.api('POST', '/api/object/a/export');
  await w.UI.api('GET', '/api/object/a/videomama');
  ok(!$('.md-dialog'), 'no model = no question');

  for (const u of ['videomama', 'ltx', 'finalize', 'compute_all', 'core_fix', 'points/5', 'stage_preview/5?stage=vitmatte', 'zones/z1/apply?stage=vitmatte']) {
    calls.length = 0;
    const p = w.UI.api('POST', `/api/object/a/${u}`).then(() => null, (e) => e);
    await tick();
    ok($('.md-dialog') && !calls.length, `${u}: asked before the request`);
    press(0);
    const e = await p;
    ok(e && e.cancelled && !calls.length && $('#expEv').value === '-3.8', `${u}: cancelled = nothing sent, sliders stay`);
  }
  const two = [w.UI.api('POST', '/api/object/a/points/5'), w.UI.api('POST', '/api/object/a/compute_all')];
  await tick();
  ok(w.document.querySelectorAll('.md-dialog').length === 1, 'one question for two calls');
  press(2); await Promise.all(two);
  ok(posts().length === 2 && +$('#expEv').value === 0 && !w.MD_EXPOSURE.pending() && !calls.some((c) => c.startsWith('PUT')), 'saved values: sliders back');

  moved(); calls.length = 0;
  const p = w.UI.api('POST', '/api/object/a/videomama');
  await tick(); press(1); await p;
  ok(calls.findIndex((c) => c.startsWith('PUT /api/project/exposure')) >= 0
    && calls.findIndex((c) => c.startsWith('PUT')) < calls.indexOf('POST /api/object/a/videomama'), 'applied first, then computed');
  ok(saved.ev === -3.8 && saved.gamma === 0.75 && !w.MD_EXPOSURE.pending(), 'the slider values are saved');
  console.log('OK'); process.exit(0);
})();
