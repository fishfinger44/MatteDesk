# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""The group's mask picked in its row of the Objects palette (user request 2026-11-30): the composition of its members
+ seams ("core") or a result computed on the whole group (stage key / "final_touch"); offered only when it exists,
stored in the group's `export_source`, and what exports take for the group when it is not the named object."""

import pytest

from engine import groups
from engine.objects import ObjectStore


@pytest.fixture
def grp(tmp_path):
    store = ObjectStore(tmp_path / "matte_desk")
    for i, n in enumerate(("pajak", "pajak_noga")):
        store.create(n, [n], depth_order=i)
    groups.create_group(store, "pajak_grupa", ["pajak", "pajak_noga"])
    return store


def test_group_mask_only_from_what_the_group_has(grp):
    assert groups.group_mask(grp, "pajak_grupa") is None                  # not picked
    groups.set_group_mask(grp, "pajak_grupa", "core")                     # the composition is always there
    assert groups.group_mask(grp, "pajak_grupa") == "core"
    with pytest.raises(ValueError):
        groups.set_group_mask(grp, "pajak_grupa", "videomama")            # no whole VideoMaMa result yet
    with pytest.raises(ValueError):
        groups.set_group_mask(grp, "pajak_grupa", "bogus")
    grp.update("pajak_grupa", tool={"stage_runs": {"videomama": "v002"}})
    groups.set_group_mask(grp, "pajak_grupa", "videomama")
    assert groups.group_mask(grp, "pajak_grupa") == "videomama"
    grp.update("pajak_grupa", tool={"stage_runs": {}})                     # the whole result deleted / recomputed away
    assert groups.group_mask(grp, "pajak_grupa") is None
    groups.set_group_mask(grp, "pajak_grupa", "")
    assert grp.get("pajak_grupa").get("export_source") is None
