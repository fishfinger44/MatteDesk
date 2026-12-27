// MatteDesk – Copyright (C) 2026 Lech Gruszewski
// SPDX-License-Identifier: GPL-3.0-or-later
// Marks of SAM 3.1 points not computed yet (user 2026-12-16): the real functions cut out of static/objects.js, fake server.
const fs = require('fs');
const path = require('path');
const assert = require('assert');
const src = fs.readFileSync(path.join(__dirname, '..', '..', 'static', 'objects.js'), 'utf-8').replace(/\r\n/g, '\n');
const cut = (a, b) => { const i = src.indexOf(a), j = src.indexOf(b, i); assert(i >= 0 && j > i, `not found: ${a}`); return src.slice(i, j); };
const code = cut('  async function loadKeys() {', '  function renderSegsLane() {')
  + cut('  async function deleteKeyAt(f) {', '  // the key of the current stage in frame f')
  + cut('  const ptsHistKey = ', '  const ptsPos = {')
  + cut('  async function flushPoints(f) {', '  // before any computation of the object');
const S = { obj: 'puppet', keys: [], points: {}, ptsUndo: {}, ptsRedo: {}, pointsBusy: {}, pointsDirty: {}, pointsFailed: {},
  ptsObj: null, ptsStash: {}, overlay: {}, compCache: {} };
const server = { puppet: [], floor: [{ frame: 33, author: 'user', kind: 'points', positive: [[5, 5]] }] };
const calls = [];
let onPost = null;
const api = async (m, url) => {
  calls.push(`${m} ${url}`);
  const [, o, , f] = url.match(/object\/([^/]+)\/(keys|points)\/?(\d+)?/);
  if (m === 'GET') return { keys: server[o] };
  if (m === 'DELETE') { server[o] = server[o].filter((k) => k.frame !== +f); return {}; }
  if (onPost) await onPost();
  server[o] = server[o].concat({ frame: +f, author: 'user', kind: 'points', positive: [[1, 1]] });
  return { seconds: 1 };
};
const nop = () => {};
const deps = { S, api, status: nop, toast: nop, renderKeysLane: nop, renderKeyLists: nop, sweepTick: nop, renderLoadBar: nop,
  updatePointsBox: nop, invalidateFrame: nop, loadStages: async () => {}, plateSize: () => [100, 100], $: () => null,
  V: () => ({ render: nop, uiConfirm: async () => true }), window: {}, document: {}, STN: String, ST: {} };
const A = new Function(...Object.keys(deps), `${code}
  return { loadKeys, deleteKeyAt, rememberPoints, undoPoints, markPoints, clearPoints, flushPoints, switchPointDrafts, pendingPointFrames, kp, computePoints };`)(...Object.values(deps));
const add = (f) => { A.rememberPoints(f); (S.points[f] = S.points[f] || []).push([10, 10, 1]); A.markPoints(f); };
const pick = async (o) => { S.obj = o; A.switchPointDrafts(); S.keys = []; await A.loadKeys(); };

(async () => {
  await pick('puppet');
  add(41); A.clearPoints(41);
  assert.deepStrictEqual(A.pendingPointFrames(), [], 'cleared points without a key leave no mark');
  add(33);
  assert.strictEqual(await A.deleteKeyAt(33), true, 'a pending mark can be deleted');
  assert.deepStrictEqual(A.pendingPointFrames(), []);
  assert(!calls.some((c) => c.startsWith('DELETE')), 'nothing deleted on the server');
  assert(A.undoPoints(33, false) && S.points[33].length === 1, 'Ctrl+Z brings the points back');
  // another frame computed: the draft of F33 keeps its points
  add(23); await A.flushPoints(23);
  assert.strictEqual(S.points[33].length, 1, 'draft survives the key reload');
  assert.deepStrictEqual(A.pendingPointFrames(), [33]);
  // another object: no foreign marks, its own key in the same frame stays; the draft waits for the return
  await pick('floor');
  assert.deepStrictEqual(A.pendingPointFrames(), []);
  assert.strictEqual(server.floor.length, 1);
  // a real key with cleared points: pending (Update frame removes it), the delete removes key and mark
  A.clearPoints(33);
  assert.deepStrictEqual(A.pendingPointFrames(), [33]);
  await A.deleteKeyAt(33);
  assert.deepStrictEqual([server.floor.length, A.pendingPointFrames().length, A.undoPoints(33, false)], [0, 0, false]);
  await pick('puppet');
  assert.deepStrictEqual([A.pendingPointFrames(), S.points[33].length], [[33], 1], 'draft back with its object');
  // object switched while SAM 3.1 computes: a failure goes to the first object's drafts
  onPost = async () => { await pick('floor'); throw new Error('x'); };
  await A.flushPoints(33);
  assert.deepStrictEqual(A.pendingPointFrames(), []);
  await pick('puppet');
  assert.deepStrictEqual(A.pendingPointFrames(), [33]);
  // held frames (user 2026-12-26): F50–51 = one picture, the REAL key rule of static/held.js – one set of points, one key
  const hs = fs.readFileSync(path.join(__dirname, '..', '..', 'static', 'held.js'), 'utf-8').replace(/\r\n/g, '\n');
  const i = hs.indexOf('  const frames = (f) => {'), j = hs.indexOf('  // the dialog (plate_repair.js)', i);
  assert(i > 0 && j > i, 'key rule not found in held.js');
  const MD_HELD = new Function('H', `${hs.slice(i, j)}; return { frames, key, marks };`)({ active: true, groups: [[50, 51]] });
  deps.window.MD_HELD = MD_HELD;
  onPost = null;
  await A.loadKeys();
  add(A.kp(51)); assert.strictEqual(A.kp(50), 51, 'a draft placed on one copy is the draft of the other');
  await A.computePoints(50);
  assert(calls[calls.length - 2].endsWith('/points/51') || calls.some((c) => c === 'POST /api/object/puppet/points/51'), 'computed as one key');
  assert(!calls.some((c) => c.endsWith('/points/50')), 'no second key in the group');
  assert.strictEqual(await A.deleteKeyAt(50), true);
  assert(calls.includes('DELETE /api/object/puppet/keys/51?confirm=true'), 'deleted from the other copy');
  assert.deepStrictEqual(MD_HELD.marks([40, 51]), [{ f: 40, of: 40 }, { f: 50, of: 51 }, { f: 51, of: 51 }]);
  assert.deepStrictEqual([MD_HELD.key(51, (x) => ({ 50: 'b', 51: 'a' })[x]), MD_HELD.key(51, () => false), MD_HELD.key(51, () => false, true)], [50, 51, 50]);
  console.log('OK points pending');
})().catch((e) => { console.error('FAIL', e); process.exit(1); });
