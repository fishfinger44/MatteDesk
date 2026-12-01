# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""VideoMaMa at the model's size (2026-11-30): the graph gets the frames already shrunk to max_resolution and returns the
matte at that size; the node's resampling runs in MatteDesk. Against a faithful copy of the ComfyUI side
(tests/vmm_node_sim.py) the mattes must be bit-identical to the former path (whole crop in, whole crop out)."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

import engine.videomama as V
import vmm_node_sim
from engine.ltx_alpha import batches, crossfade_weight, decode_matte


def _old_run(gen: V.VideoMaMa, tag, images, masks):
    """VideoMaMa.run as it was until 2026-11-30 (whole crops to ComfyUI, the crop-size 16-bit PNG back)."""
    n = len(images)
    H, W = images[0].shape[:2]
    res = V.work_side(W, H, gen.s["max_side"])
    acc = [np.zeros((H, W), np.float32) for _ in range(n)]
    wsum = [0.0] * n
    bl = batches(n, gen.s["batch"], gen.s["overlap"])
    for bi, (a, b) in enumerate(bl):
        nb = b - a + 1
        job = (gen.io / f"old_{tag}_{bi:02d}").resolve()
        job.mkdir(parents=True, exist_ok=True)
        for i in range(nb):
            cv2.imwrite(str(job / f"g_{i:04d}.exr"), np.ascontiguousarray(np.clip(images[a + i], 0, 1), np.float32))
            m = (np.asarray(masks[a + i]) > 0.5).astype(np.float32)
            cv2.imwrite(str(job / f"m_{i:04d}.exr"), np.ascontiguousarray(np.dstack([m, m, m]), np.float32))
        r = gen._run(V.vmm_graph(str(job / "g_####.exr").replace("\\", "/"), str(job / "m_####.exr").replace("\\", "/"),
                                 nb, res, f"old/{tag}_{bi:02d}", gen.root, gen.s["seed"], gen.offload))
        files = sorted(r["outputs"]["7"]["images"], key=lambda i: i["filename"])
        for i in range(nb):
            m = decode_matte(gen.client.download_output(files[i]))
            if m.shape != (H, W):
                m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
            wgt = crossfade_weight(i, nb, bi == 0, bi == len(bl) - 1, gen.s["overlap"])
            acc[a + i] += m * wgt
            wsum[a + i] += wgt
        shutil.rmtree(job, ignore_errors=True)
    return [acc[i] / max(wsum[i], 1e-6) for i in range(n)]


def _frames(n, side, seed=0):
    rs = np.random.RandomState(seed)
    yy, xx = np.mgrid[0:side, 0:side].astype(np.float32)
    imgs, masks = [], []
    for i in range(n):
        base = 0.5 + 0.4 * np.sin(xx / (7 + i) + yy / 11.0)
        img = np.dstack([base, np.roll(base, i, 1), 1 - base]).astype(np.float32)
        img += rs.normal(0, 0.05, img.shape).astype(np.float32)          # values out of 0..1 too (clipped)
        imgs.append(img)
        r = side * (0.22 + 0.02 * i)
        masks.append((((xx - side / 2 - 3 * i) ** 2 + (yy - side / 2) ** 2) < r * r).astype(np.float32))
    return imgs, masks


def _client(tmp_path, rec):
    from mock_comfy import MockComfyClient
    cl = MockComfyClient(handlers={"SaveImageAdvanced": vmm_node_sim.handler(tmp_path / "out", rec)})
    cl.output_root = tmp_path / "out"
    return cl


@pytest.mark.parametrize("side,max_side,n,batch,overlap", [(403, 256, 5, 24, 8),     # one batch, shrunk to 256
                                                          (300, 1280, 3, 24, 8),     # smaller than max_side: 296 px
                                                          (520, 384, 11, 6, 2)])     # 3 batches, crossfaded
def test_model_size_io_bit_identical(tmp_path, side, max_side, n, batch, overlap):
    rec = []
    s = V.vmm_settings({"videomama": {"max_side": max_side, "batch": batch, "overlap": overlap}})
    gen = V.VideoMaMa(_client(tmp_path, rec), tmp_path / "io", s, tmp_path / "models")
    imgs, masks = _frames(n, side)
    old = _old_run(gen, "t", imgs, masks)
    n_old = len(rec)
    new = gen.run("t", imgs, masks)
    res = V.work_side(side, side, s["max_side"])
    assert [r["in_shape"] for r in rec[:n_old]] == [(side, side)] * n_old        # the old graph: whole crops
    assert [r["in_shape"] for r in rec[n_old:]] == [(res, res)] * (len(rec) - n_old)   # the new one: the model's size
    for a, b in zip(old, new):
        assert a.dtype == b.dtype == np.float32 and a.shape == b.shape == (side, side)
        assert np.array_equal(a, b)
    assert not any("levels_off" in x for x in gen.log)
    assert not list((tmp_path / "io").glob("vmm_*"))


def test_prepare_takes_callables_and_size(tmp_path):
    s = V.vmm_settings({"videomama": {"max_side": 256}})
    gen = V.VideoMaMa(_client(tmp_path, []), tmp_path / "io", s, tmp_path / "models")
    imgs, masks = _frames(3, 300)
    a = gen.prepare(imgs, masks)
    b = gen.prepare([lambda i=i: imgs[i] for i in range(3)], [lambda i=i: masks[i] for i in range(3)], size=(300, 300))
    assert (a["tw"], a["th"], a["res"]) == (b["tw"], b["th"], b["res"]) == (256, 256, 256)
    assert all(np.array_equal(x, y) for x, y in zip(a["img"] + a["msk"], b["img"] + b["msk"]))


def test_output_tables_and_node_roundtrip():
    k = np.arange(256, dtype=np.uint8)
    assert np.array_equal((V.u8_to_node(k) * 255).astype(np.uint8), k)       # the node's uint8 cast gives k back
    assert len(set(V._PNG16.tolist())) == 256 and (V._LEVEL[V._PNG16] == np.arange(256)).all()
    # the table = what decode_matte makes of the graph's PNG of a constant level
    for lv in (0, 1, 77, 128, 253, 255):
        v = (np.full((4, 4, 3), lv, np.uint8).astype(np.float32) / 255.0).mean(axis=-1)   # the node's matte value
        png = cv2.imencode(".png", vmm_node_sim.png16(v))[1].tobytes()
        assert decode_matte(png)[0, 0] == V._VAL[lv]
        assert V.node_levels(png)[0][0, 0] == lv
    assert V.node_target(403, 403, 256) == (256, 256) and V.node_target(1000, 500, 512) == (512, 256)
