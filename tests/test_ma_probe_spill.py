# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""MatAnyone2 auto scale probe (2026-10-21, sh060 crash 2026-10-18): the start scale follows the crop size, GPU memory
spilled to system RAM (Windows counter) pushes the scale down, and Comfy down / OOM on a crop names the scale to set."""

import types

import numpy as np
import pytest

from engine import refine
from engine.crop import CropSegment
from engine.sysinfo import SpillSampler, gpu_shared_gb, pid_on_port


def _seg(side):
    return CropSegment("s00", 1, 20, 0, 0, [0, 0, side, side], [0, 0, 0, 0], 1008 / side)


class StatsClient:
    def __init__(self, used_gb=6.0):
        self.used = used_gb

    def get_system_stats(self):
        return {"devices": [{"vram_total": 12 * 2 ** 30, "vram_free": int((12 - self.used) * 2 ** 30)}]}


def _fin(side_calls, shared=None, used_gb=6.0):
    """Finalizer without __init__: the probe only needs the client, the shared reader and _matanyone_segment."""
    fin = object.__new__(refine.Finalizer)
    fin.client = StatsClient(used_gb)
    fin.shared_gb = shared

    def ma(seg, frames, core, keys, start, scale, tag, soft=None):
        side_calls.append(scale)
        fin._cur_scale = scale
        return {}
    fin._matanyone_segment = ma
    return fin


def _probe(fin, side):
    frames = list(range(1, 21))
    core = {f: np.zeros((4, 4), np.float32) for f in frames}
    rep = refine.FinalizeReport(run="v001", edge_mode="matanyone", segments=["s00"])
    return fin.probe_scale(_seg(side), frames, core, {}, 1, rep), rep


@pytest.mark.parametrize("side,start", [(1008, 1.0), (2048, 1.0), (2049, 0.75), (2600, 0.75), (2601, 0.5), (2784, 0.5)])
def test_probe_start_scale_by_crop(side, start):
    assert refine.probe_start_scale(side) == start


def test_big_crop_never_probes_full_scale():
    calls = []
    scale, rep = _probe(_fin(calls), 2784)                 # sh060 Woman_01: 2784 px crop
    assert calls == [0.5] and scale == 0.5
    assert rep.vram_log[0] == "kadr 2784 px: próba od ma_scale 0.5"
    calls = []
    # 2200 px on the 12 GB stand-in card: 0.75 (1650 px) is estimated at ~11 GB > 9 GB budget -> the probe starts at 0.5
    scale, rep = _probe(_fin(calls), 2200)
    assert calls == [0.5] and scale == 0.5
    assert rep.vram_log[1].startswith("kadr 2200 px, 1 kl. kluczowych: MatAnyone2 przy ma_scale 0.75 ~11 GB (karta 12 GB)")
    calls = []
    scale, rep = _probe(_fin(calls), 1400)                 # small crop: as before, 1.0 first, no extra log line
    assert calls == [1.0] and scale == 1.0 and len(rep.vram_log) == 1


def test_spill_to_ram_lowers_scale():
    calls = []
    # shared GB read by the sampler: idle 0.05 -> 1.0 run spills 2 GB -> 0.75 run spills 0.3 GB (under the limit)
    level = {"v": 0.05}

    def shared():
        return level["v"]
    fin = _fin(calls, shared=shared)
    orig = fin._matanyone_segment

    def ma(seg, frames, core, keys, start, scale, tag, soft=None):
        level["v"] = {1.0: 2.05, 0.75: 0.35}[scale]          # memory still held right after the prompt
        r = orig(seg, frames, core, keys, start, scale, tag, soft)
        return r
    fin._matanyone_segment = ma
    scale, rep = _probe(fin, 1400)
    assert calls == [1.0, 0.75] and scale == 0.75
    assert "przelane do RAM 2.00 GB" in rep.vram_log[0] and "przelane do RAM 0.30 GB" in rep.vram_log[1]


def test_no_counter_keeps_vram_only_probe():
    calls = []
    scale, rep = _probe(_fin(calls, shared=lambda: None, used_gb=11.5), 1400)   # counter missing, VRAM over the limit
    assert calls == [1.0, 0.75, 0.5] and scale == 0.5 and all("przelane" not in s for s in rep.vram_log)


def test_comfy_down_error_names_crop_and_scale():
    fin = object.__new__(refine.Finalizer)

    def boom(*a, **k):
        raise RuntimeError("MatAnyone2 nie powiódł się: ComfyUI nie odpowiada (zamknięty albo padł) – uruchom go i policz ponownie")
    fin._matanyone_segment_run = boom
    with pytest.raises(RuntimeError) as e:
        fin._matanyone_segment(_seg(2784), [1, 2], {}, {}, 1, 1.0, "final")
    msg = str(e.value)
    assert "nie odpowiada" in msg and "kadr 2784 px przy MatAnyone2 scale 1.0" in msg and "ustaw MatAnyone2 scale 0.75 / 0.5" in msg
    with pytest.raises(RuntimeError) as e:
        fin._matanyone_segment(_seg(2784), [1, 2], {}, {}, 1, 0.25, "final")
    assert "już przy MatAnyone2 scale 0.25" in str(e.value)

    def other(*a, **k):
        raise RuntimeError("MatAnyone2 zwrócił 3 klatek zamiast 4")
    fin._matanyone_segment_run = other
    with pytest.raises(RuntimeError) as e:
        fin._matanyone_segment(_seg(2784), [1, 2], {}, {}, 1, 1.0, "final")
    assert str(e.value) == "MatAnyone2 zwrócił 3 klatek zamiast 4"       # unrelated errors untouched


def test_oom_and_lost_get_the_hint_too():
    assert "0.75 / 0.5" in refine.comfy_failure_hint("Brak pamięci GPU w węźle 3.", 2000, 1.0)
    assert "0.5" in refine.comfy_failure_hint("ComfyUI zrestartowany – zadanie utracone, uruchom ponownie", 2000, 0.75)
    assert refine.comfy_failure_hint("Błąd w węźle 3: shape", 2000, 1.0) == ""


def test_spill_sampler_peak_minus_idle():
    vals = iter([0.1, 0.4, 1.7, 0.9])
    s = SpillSampler(lambda: next(vals, 0.9), interval_s=0.01)
    with s:
        import time
        time.sleep(0.1)
    assert s.base == 0.1 and s.peak == pytest.approx(1.7) and s.spill_gb == pytest.approx(1.6)
    assert SpillSampler(lambda: None).__enter__() is not None
    dead = SpillSampler(lambda: (_ for _ in ()).throw(OSError("no counter")), interval_s=0.01)
    with dead:
        pass
    assert dead.spill_gb is None                             # a failing counter never raises


def test_counter_parsing_with_fake_powershell():
    out = lambda txt: (lambda *a, **k: types.SimpleNamespace(stdout=txt, returncode=0))
    assert gpu_shared_gb(123, run=out(str(3 * 2 ** 30))) == pytest.approx(3.0)
    assert gpu_shared_gb(123, run=out("")) is None
    assert gpu_shared_gb(123, run=out("1610612736,5")) == pytest.approx(1.5, abs=1e-6)   # Polish decimal comma
    assert pid_on_port(8001, run=out("4242\r\n")) == 4242 and pid_on_port(8001, run=out("")) is None


def test_reader_off_for_mock_client_and_env(monkeypatch):
    assert refine._comfy_shared_reader(object()) is None                       # no port (mock client)
    monkeypatch.setenv("MD_SHARED_PROBE", "0")
    assert refine._comfy_shared_reader(types.SimpleNamespace(port=8001)) is None


def test_shared_staging_without_vram_pressure_is_not_a_spill():
    """2026-10-29: Comfy's pinned staging buffers grew "Shared Usage" by 1.7 GB while SAM 3.1 took 143 frames with
    VRAM 4.7 / 12 GB – no spill. Only readings with the card (nearly) full count; VRAM unknown = the reading itself."""
    from engine.sysinfo import SPILL_FREE_MB, spill_view
    free = [{"mem_total_mb": 12288, "mem_used_mb": 4700}]
    full = [{"mem_total_mb": 12288, "mem_used_mb": 12288 - SPILL_FREE_MB + 100}]
    st = {}
    s = SpillSampler(iter([spill_view(v, st, g) for v, g in ((1.0, free), (2.7, free), (1.2, free))]).__next__, interval_s=60)
    with s:
        s._sample(); s._sample()
    assert s.spill_gb == 0.0
    st = {}
    vals = [spill_view(1.0, st, free), spill_view(3.4, st, full)]
    s = SpillSampler(iter(vals + vals[-1:]).__next__, interval_s=60)
    with s:
        s._sample()
    assert abs(s.spill_gb - 2.4) < 1e-9
    assert spill_view(2.0, {}, []) == 2.0          # nvidia-smi missing: the reading itself


def test_staging_kept_after_a_big_model_is_not_a_spill_2026_12_14():
    """After LTX-2.5 an idle Comfy kept 7.5 GB of pinned staging in "Shared Usage" (24 GB card, 21 GB free); a SAM 3.1
    prompt with the card filled by resident models was reported as a 7.5 GB spill. Only growth over the latest calm
    reading counts under pressure."""
    from engine.sysinfo import SPILL_FREE_MB, spill_view
    free = [{"mem_total_mb": 24564, "mem_used_mb": 3000}]
    full = [{"mem_total_mb": 24564, "mem_used_mb": 24564 - SPILL_FREE_MB + 100}]
    st = {}
    spill_view(0.3, st, free)                      # fresh Comfy
    spill_view(7.5, st, free)                      # after LTX-2.5: staging buffers, card free
    s = SpillSampler(iter([spill_view(7.6, st, full), spill_view(7.6, st, full)]).__next__, interval_s=60, base=0.0)
    with s:
        s._sample()
    assert s.spill_gb < 1.0                        # SAM 3.1 under pressure: no warning
    assert abs(spill_view(10.0, st, full) - 2.5) < 1e-9   # a real spill (growth) still counts


def test_staging_on_a_free_card_does_not_warn_2026_12_21():
    """User report: „1.7 GB of GPU memory spilled to RAM” while SAM 3.1 wrote frames, VRAM 1.8 / 12 GB. The per-prompt
    watch compares with base 0, so a calm reading has to be 0 itself."""
    from comfy_client import ComfyClient
    from engine.sysinfo import spill_view
    free, st = [{"mem_total_mb": 12288, "mem_used_mb": 1800}], {}
    s = SpillSampler(lambda: spill_view(1.7, st, free), interval_s=60, base=0.0, final=False)
    with s:
        s._sample()
        assert s.spill_gb == 0.0
        assert ComfyClient.spill_note(s, "Comfy liczy", {})[0] == "Comfy liczy"


def test_spill_sampler_without_final_reading_does_not_block():
    """comfy_client's per-prompt watch (final=False, 2026-11-30): the end of a prompt neither waits for a reading in
    progress nor takes one more (Get-Counter ~1.8 s after every prompt, its value never read)."""
    import time
    calls = []

    def slow():
        calls.append(1)
        time.sleep(0.5)
        return 1.0
    s = SpillSampler(slow, interval_s=0.01, base=0.0, final=False)
    with s:
        time.sleep(0.05)
    t = time.perf_counter()
    s.__exit__(None, None, None)
    assert time.perf_counter() - t < 0.1 and len(calls) <= 1
    t = time.perf_counter()
    with SpillSampler(slow, interval_s=10.0, base=0.0):    # the default still reads once at the end
        pass
    assert time.perf_counter() - t >= 0.45


def test_memory_estimate_starts_the_probe_where_the_full_pass_fits_2026_12_14():
    """SH180 monster: 4128 px crop, keys F1 / F7 / F44 / F70 on a 24 GB card – 0.5 (2064 px) jammed the card for 45 min
    (the 9-frame probe with 1-2 keys passed); the estimate of the full pass (working frames + permanent keys) says 0.35."""
    assert refine.ma_memory_gb(2064, 5, 4) > 24 and refine.ma_memory_gb(1445, 5, 4) < 0.75 * 24
    assert refine.ma_fit_scale(4128, 24.0, 5, 4) == 0.35
    assert refine.ma_fit_scale(2784, 12.0, 5, 3) == 0.5      # sh060: the same as probe_start_scale gave
    assert refine.ma_fit_scale(1400, 12.0, 5, 1) == 1.0
    assert refine.ma_fit_scale(4128, None, 5, 4) == 1.0      # card unknown: probe_start_scale alone
    assert refine.ma_memory_gb(1440, 0, 9) == refine.ma_memory_gb(1440, 5, 4)   # auto frames >= 5, <= 3 extra permanent keys

    calls = []
    fin = _fin(calls)
    fin.client = types.SimpleNamespace(get_system_stats=lambda: {"devices": [{"vram_total": 24 * 2 ** 30, "vram_free": 22 * 2 ** 30}]})
    frames = list(range(1, 89))
    core = {f: np.zeros((4, 4), np.float32) for f in frames}
    keys = {f: core[f] for f in (1, 7, 44, 70)}
    rep = refine.FinalizeReport(run="v001", edge_mode="matanyone", segments=["s00"])
    seg = CropSegment("s00", 1, 88, 0, 0, [0, 0, 4128, 4128], [0, 0, 0, 0], 1008 / 4128)
    scale = fin.probe_scale(seg, frames, core, keys, 44, rep)
    assert calls == [0.35] and scale == 0.35
    assert "4 kl. kluczowych" in rep.vram_log[1] and "próba od ma_scale 0.35" in rep.vram_log[1]
