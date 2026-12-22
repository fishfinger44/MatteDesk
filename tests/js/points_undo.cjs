// MatteDesk – Copyright (C) 2026 Lech Gruszewski
// SPDX-License-Identifier: GPL-3.0-or-later
// Ctrl+Z on SAM 3.1 points (user 2026-12-09): the real rememberPoints / undoPoints cut out of static/objects.js and run
// on a fake state – one point back per Ctrl+Z (was: the server's undo removed the whole key = every point at once).
const fs = require('fs');
const path = require('path');
const src = fs.readFileSync(path.join(__dirname, '..', '..', 'static', 'objects.js'), 'utf-8');
const a = src.indexOf('  const ptsHistKey = ');
const b = src.indexOf('  function markPoints(f) {');
if (a < 0 || b < a) { console.error('points history not found in objects.js'); process.exit(1); }
const S = { obj: 'person', points: {}, ptsUndo: {}, ptsRedo: {} };
let dirty = 0;
const markPoints = () => { dirty++; };
const status = () => {};
const api = new Function('S', 'markPoints', 'status', `${src.slice(a, b)}; return { rememberPoints, undoPoints };`)(S, markPoints, status);
const fail = (m) => { console.error('FAIL', m, JSON.stringify(S.points)); process.exit(1); };
const add = (f, p) => { api.rememberPoints(f); (S.points[f] = S.points[f] || []).push(p); };

add(1, [10, 10, 1]); add(1, [20, 20, 1]); add(1, [30, 30, -1]);
if (S.points[1].length !== 3) fail('3 points placed');
if (!api.undoPoints(1, false) || S.points[1].length !== 2 || S.points[1][1][0] !== 20) fail('Ctrl+Z removes only the last point');
if (!api.undoPoints(1, false) || S.points[1].length !== 1) fail('second Ctrl+Z removes one more');
if (!api.undoPoints(1, true) || S.points[1].length !== 2) fail('Ctrl+Shift+Z brings one back');
if (!api.undoPoints(1, false) || !api.undoPoints(1, false) || S.points[1].length !== 0) fail('undo down to no points');
if (api.undoPoints(1, false)) fail('nothing left: false (the caller falls back to the server undo)');
// a new click after undo clears the redo stack
api.undoPoints(1, true); add(1, [40, 40, 1]);
if (api.undoPoints(1, true)) fail('redo cleared by a new point');
// another frame / object has its own history
add(5, [1, 1, 1]); S.obj = 'other';
if (api.undoPoints(5, false)) fail('history is per object');
S.obj = 'person';
if (!api.undoPoints(5, false) || S.points[5].length !== 0) fail('frame 5 has its own history');
if (dirty < 5) fail('every undo marks the frame for „Update frame”');
console.log('OK points undo');
