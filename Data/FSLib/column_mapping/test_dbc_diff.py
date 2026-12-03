'''
Tests for dbc_diff.py (issue #80), on two small made-up DBCs, so no other repo is needed.
Author: Lauwrence Tuy

Run from Sims-Data:
    python -m Data.FSLib.column_mapping.test_dbc_diff
Also runs under pytest unchanged (every check is a test_* function).

The accuracy check on real DBCs (draft FS-3 -> FS-4 against the hand-written fs3_to_fs4.json5) is
not repeated here; it depends on the other repos and is described in the PR.
'''

from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

import json5

from .dbc_diff import draft
from .loader import SCHEMA_FILE, _load_transition, HERE


## "FS-7" logs, as an older car. Covers each match kind once, plus filler and a 29-bit ID.
OLD_DBC = '''VERSION ""
NS_ :
BS_:
BU_: ACC VDM

BO_ 392 ACC_TPDO_STATUS: 8 ACC
 SG_ ACC_STATUS_BMS_FAULT : 0|1@1+ (1,0) [0|1] "" VDM
 SG_ ACC_STATUS_IMD_FAULT : 1|1@1+ (1,0) [0|1] "" VDM
 SG_ ACC_STATUS_GLV_VOLTAGE : 8|16@1+ (1,0) [0|65535] "mV" VDM
 SG_ ACC_STATUS_Key_switch : 24|1@1+ (1,0) [0|1] "" VDM
 SG_ ACC_STATUS_SOC : 32|8@1+ (1,0) [0|100] "Percentage" VDM
 SG_ UNUSED_1 : 40|8@1+ (1,0) [0|255] "" VDM

BO_ 401 ACC_TPDO_SEG0_VOLTS: 8 ACC
 SG_ ACC_SEG0_VOLTS_CELL0 : 0|16@1+ (0.01,2) [2|5] "V" VDM
 SG_ ACC_SEG0_VOLTS_CELL1 : 16|16@1+ (0.01,2) [2|5] "V" VDM

BO_ 657 ACC_TPDO_SEG0_TEMPS: 8 ACC
 SG_ ACC_SEG0_TEMPS_CELL0 : 0|8@1- (1,0) [-40|120] "C" VDM
 SG_ ACC_SEG0_TEMPS_CELL1 : 8|8@1- (1,0) [-40|120] "C" VDM

BO_ 655360 VDM_GPS: 8 VDM
 SG_ VDM_GPS_SPEED : 0|16@1+ (0.01,0) [0|655] "km/h" ACC
 SG_ PDB_LV_CURRENT : 16|8@1+ (1,0) [0|255] "" ACC
'''

## "FS-8", the next car: ACC board renamed BATT, SEG renamed MOD, 4 temps per module instead of 2.
NEW_DBC = '''VERSION ""
NS_ :
BS_:
BU_: BATT VDM

BO_ 913 BATT_TPDO_STATUS: 8 BATT
 SG_ BATT_STATUS_BMS_FAULT : 0|1@1+ (1,0) [0|1] "" VDM
 SG_ BATT_STATUS_IMD_FAULT : 1|1@1+ (1,0) [0|1] "" VDM
 SG_ BATT_STATUS_GLV_VOLTAGE : 8|16@1+ (0.001,0) [0|65] "V" VDM
 SG_ ACC_STATUS_Key_Switch : 24|1@1+ (1,0) [0|1] "" VDM
 SG_ BATT_STATUS_SOC : 32|10@1+ (0.1,0) [0|100] "%" VDM

BO_ 401 BATT_TPDO_MOD0_VOLTS: 8 BATT
 SG_ BATT_MOD0_VOLTS_CELL0 : 0|16@1+ (0.01,2) [2|5] "V" VDM
 SG_ BATT_MOD0_VOLTS_CELL1 : 16|16@1+ (0.01,2) [2|5] "V" VDM

BO_ 657 BATT_TPDO_MOD0_TEMPS: 8 BATT
 SG_ BATT_MOD0_TEMPS_CELL0 : 0|8@1- (1,0) [-40|120] "C" VDM
 SG_ BATT_MOD0_TEMPS_CELL1 : 8|8@1- (1,0) [-40|120] "C" VDM
 SG_ BATT_MOD0_TEMPS_CELL2 : 16|8@1- (1,0) [-40|120] "C" VDM
 SG_ BATT_MOD0_TEMPS_CELL3 : 24|8@1- (1,0) [-40|120] "C" VDM

BO_ 655360 VDM_GPS: 8 VDM
 SG_ VDM_GPS_SPEED : 0|16@1+ (0.01,0) [0|655] "km/h" BATT
 SG_ VCU_YAW_TARGET : 24|8@1+ (1,0) [0|255] "" BATT
'''


def _run(from_car="FS-7", to_car="FS-8", old=OLD_DBC, new=NEW_DBC):
    '''Writes the two DBCs to a temp folder, drafts from_car -> to_car, returns (folder, draft text, matches).'''
    d = Path(tempfile.mkdtemp(prefix="dbc_diff_test_"))
    (d / "old.dbc").write_text(old)
    (d / "new.dbc").write_text(new)
    out, matches = draft(from_car, [d / "old.dbc"], to_car, [d / "new.dbc"], out=d / "draft.json5", today="2026-01-01")
    return d, out.read_text(), {m.src.name: m for m in matches}


def test_match_kinds():
    '''exact, case-only and word-swap matches go to the right section'''
    _, text, m = _run()
    raw = json5.loads(text)
    assert "VDM_GPS_SPEED" in raw["unchanged"]
    assert raw["renames"]["ACC_STATUS_Key_switch"] == "ACC_STATUS_Key_Switch"
    assert m["ACC_STATUS_Key_switch"].how == "case"
    assert raw["renames"]["ACC_STATUS_BMS_FAULT"] == "BATT_STATUS_BMS_FAULT"
    assert raw["renames"]["ACC_SEG0_VOLTS_CELL1"] == "BATT_MOD0_VOLTS_CELL1"
    assert m["ACC_SEG0_VOLTS_CELL1"].how == "substitution"


def test_units():
    '''an SI prefix change gets a scale; a unit spelled two ways gets nothing'''
    _, text, m = _run()
    raw = json5.loads(text)
    assert raw["renames"]["ACC_STATUS_GLV_VOLTAGE"] == {"to": "BATT_STATUS_GLV_VOLTAGE", "scale": 0.001}
    assert any("REVIEW" in n for n in m["ACC_STATUS_GLV_VOLTAGE"].notes)
    assert raw["renames"]["ACC_STATUS_SOC"] == "BATT_STATUS_SOC"  # Percentage == %, resolution only
    assert not m["ACC_STATUS_SOC"].notes or "REVIEW" not in " ".join(m["ACC_STATUS_SOC"].notes)


def test_sensor_count_mismatch_stays_legacy():
    '''2 temps per segment vs 4 per module: kept in legacy with a candidate, never matched by index'''
    _, text, m = _run()
    raw = json5.loads(text)
    entry = raw["removed"]["ACC_SEG0_TEMPS_CELL0"]
    assert entry["candidate"] == "BATT_MOD0_TEMPS_CELL0"
    assert "numbered signals" in entry["reason"]
    assert "ACC_SEG0_TEMPS_CELL0" not in raw["renames"]


def test_unmatched_filler_and_added():
    '''old-only signals go to removed, new-only to added, filler appears nowhere'''
    _, text, _ = _run()
    raw = json5.loads(text)
    assert raw["removed"]["PDB_LV_CURRENT"] == {"reason": "TODO"}
    assert "VCU_YAW_TARGET" in raw["added"]
    assert "BATT_MOD0_TEMPS_CELL3" in raw["added"]
    assert "UNUSED_1" not in text


def test_draft_loads_and_covers_every_signal():
    '''the loader accepts the draft, and every non-filler "from" signal has exactly one entry'''
    d, text, m = _run()
    schema = json5.loads((HERE / SCHEMA_FILE).read_text())
    t = _load_transition(d / "draft.json5", set(schema["columns"]), [])
    assert set(t.entries) == set(m), sorted(set(t.entries) ^ set(m))
    assert t.from_car == "FS-7" and t.to_car == "FS-8"


def test_newer_car_writes_schema_additions():
    '''a car newer than the target gets a global_schema block and a TODO pointing at it'''
    d, text, _ = _run(from_car="FS-9", to_car="FS-8")
    raw = json5.loads(text)
    assert "global_schema" in raw["removed"]["PDB_LV_CURRENT"]["reason"]
    additions = (d / "fs9_global_schema_additions.json5").read_text()
    assert '"PDB_LV_CURRENT"' in additions and '"can_id": 655360' in additions


def test_never_overwrites():
    '''an existing draft is kept unless --force'''
    d, _, _ = _run()
    try:
        draft("FS-7", [d / "old.dbc"], "FS-8", [d / "new.dbc"], out=d / "draft.json5")
    except SystemExit as e:
        assert "exists" in str(e)
    else:
        raise AssertionError("draft() overwrote an existing file without force")


def test_never_overwrites_schema_additions():
    '''an existing global_schema additions file is kept unless --force, even under a new draft name'''
    d, _, _ = _run(from_car="FS-9", to_car="FS-8")
    try:
        draft("FS-9", [d / "old.dbc"], "FS-8", [d / "new.dbc"], out=d / "draft_v2.json5")
    except SystemExit as e:
        assert "additions" in str(e)
    else:
        raise AssertionError("draft() overwrote the schema additions file without force")
    assert not (d / "draft_v2.json5").exists()


CHECKS = [test_match_kinds, test_units, test_sensor_count_mismatch_stays_legacy, test_unmatched_filler_and_added,
          test_draft_loads_and_covers_every_signal, test_newer_car_writes_schema_additions, test_never_overwrites,
          test_never_overwrites_schema_additions]


def main() -> int:
    failed = 0
    for check in CHECKS:
        try:
            check()
            print(f"PASS  {check.__doc__.strip()}")
        except Exception:
            failed += 1
            print(f"FAIL  {check.__doc__.strip()}\n    " + traceback.format_exc().replace("\n", "\n    "))
    print(f"\n{len(CHECKS) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
