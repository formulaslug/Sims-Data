'''
Coverage test for the column mapping (issue #80).
Fails if a DBC signal is not accounted for by the mapping files, if any fs-data log does not map
cleanly, or if the loader's rules (templates, transforms, legacy, collisions, by_value) break.
Author: Lauwrence Tuy

Run from Sims-Data:
    python -m Data.FSLib.column_mapping.test_coverage           # everything
    python -m Data.FSLib.column_mapping.test_coverage --quick   # skip the fs-data sweep
Also runs under pytest unchanged (every check is a test_* function).

Checks, in three groups:
    DBC     (needs fs-2, fs-3, fs-4-firmware cloned next to Sims-Data)
        1. every signal in a transition's "from" DBC is covered by that transition file
        2. every signal in a transition's "to" DBC is reached by a rename/unchanged entry or listed in `added`
        3. every key in a transition file is a signal in its "from" DBC (non_dbc entries excepted)
        4. nothing is both in `added` and a rename target
        5. global_schema columns are exactly the FS-4 DBC signals
       DBCs are read at the commit pinned in the json5 files, so the test checks the mapping against
       the DBC it was written for. A working-copy DBC that no longer matches its pinned sha256 only
       warns: the mapping needs review, but nothing is broken yet.
    DATA    (needs fs-data cloned next to Sims-Data)
        6. detect_car picks the car of the folder each log is in
        7. every log maps without unmapped, ambiguous or colliding columns, unknown units or a car mismatch
    LOGIC   (no other repos; uses a small made-up FS-7 -> FS-8 -> FS-9 mapping)
        8-13. template expansion, chained transforms, filler/drop/reserved/alias, legacy fallback,
              collisions, by_value, load-time validation, detection, and read() with car=None
A check whose repo is missing is skipped, not failed.
'''

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import tempfile
import traceback
import unittest
import warnings
from functools import lru_cache
from pathlib import Path

import json5

from .loader import (
    BO_RE,
    HERE,
    ROOT,
    SCHEMA_FILE,
    SG_RE,
    CarDetectionError,
    MappingError,
    detect_car,
    load_mappings,
    make_probe,
    plan_columns,
)


##### HELPERS


FS_DATA = ROOT / "fs-data"
DATA_SUFFIXES = (".parquet", ".pq")


def skip(reason: str):
    '''Skips the current check. unittest.SkipTest is also honored by pytest.'''
    raise unittest.SkipTest(reason)


def _parse_dbc(text: str) -> dict[str, list[str]]:
    '''{message name: [signal names]} from DBC text, using the loader's regexes.'''
    messages: dict[str, list[str]] = {}
    current = None
    for line in text.splitlines():
        bo = BO_RE.match(line)
        if bo:
            current = bo.group(1)
            messages.setdefault(current, [])
            continue
        sg = SG_RE.match(line)
        if sg and current is not None:
            messages[current].append(sg.group(1))
    return messages


def _pinned_dbc_text(entry: dict) -> str:
    '''
    Text of a DBC at the commit pinned in a json5 file. entry is {path, sha256, commit}, path is
    relative to formula-slug and its first folder is the repo. Falls back to the working copy if it
    still matches the pinned sha256 (e.g. a shallow clone without that commit). Skips if neither works.
    '''
    rel = Path(entry["path"])
    repo, inner = ROOT / rel.parts[0], Path(*rel.parts[1:])
    if not repo.exists():
        skip(f"{rel.parts[0]} is not cloned next to Sims-Data")

    work = ROOT / rel
    work_sha = hashlib.sha256(work.read_bytes()).hexdigest() if work.exists() else None
    pinned_sha = entry.get("sha256")
    if pinned_sha and work_sha != pinned_sha:
        warnings.warn(f"{rel} changed since the mapping was written (pinned {entry.get('commit', '?')[:8]}). "
                      f"Review the mapping files and re-pin.")

    commit = entry.get("commit") or entry.get("dbc_commit")
    if commit:
        r = subprocess.run(["git", "-C", str(repo), "show", f"{commit}:{inner.as_posix()}"],
                           capture_output=True, text=True, errors="replace")
        if r.returncode == 0:
            return r.stdout
    if work_sha is not None and work_sha == pinned_sha:
        return work.read_text(errors="replace")
    skip(f"cannot read {rel} at pinned commit {str(commit)[:8]}, and the working copy differs")


def _signals(dbc_entries: list[dict]) -> set[tuple[str, str]]:
    '''(message, signal) pairs across the given pinned DBCs.'''
    out = set()
    for entry in dbc_entries:
        for msg, sigs in _parse_dbc(_pinned_dbc_text(entry)).items():
            out |= {(msg, s) for s in sigs}
    return out


def _raw_transitions():
    '''(Transition, raw json5 dict) for every transition file.'''
    ms = load_mappings()
    return [(t, json5.loads(t.path.read_text())) for t in ms.transitions.values()]


def _is_filler(name: str) -> bool:
    return any(p.search(name) for p in load_mappings().filler)


def _covered(msg: str, sig: str, keys: set[str]) -> bool:
    return sig in keys or f"{msg}.{sig}" in keys


def _fail_if(problems: list[str], what: str) -> None:
    if problems:
        shown = "\n    ".join(problems[:40])
        more = f"\n    ... and {len(problems) - 40} more" if len(problems) > 40 else ""
        raise AssertionError(f"{len(problems)} {what}:\n    {shown}{more}")


##### DBC CHECKS


def test_from_dbc_signals_covered():
    '''1. Every signal in a transition's "from" DBC is handled by that transition file.'''
    problems = []
    for t, raw in _raw_transitions():
        keys = set(t.entries) | t.ambiguous
        for msg, sig in sorted(_signals(raw["from"].get("dbcs", []))):
            if not _covered(msg, sig, keys) and not _is_filler(sig):
                problems.append(f"{t.path.name}: {msg}.{sig}")
    _fail_if(problems, "signals in a 'from' DBC are not in their transition file (add them to "
                       "unchanged / renames / removed / drop)")


def test_to_dbc_signals_reached():
    '''2. Every signal in a transition's "to" DBC is a rename/unchanged target or listed in `added`.'''
    problems = []
    for t, raw in _raw_transitions():
        reached = {r.name for r in t.entries.values() if r.kind in ("keep", "global")}
        added = set(raw.get("added", []))
        for msg, sig in sorted(_signals(raw["to"].get("dbcs", []))):
            if _is_filler(sig) or sig in reached or _covered(msg, sig, added):
                continue
            problems.append(f"{t.path.name}: {msg}.{sig}")
    _fail_if(problems, "signals in a 'to' DBC are neither reached by a rename nor listed in `added`")


def test_no_stale_keys():
    '''3. Every key in a transition file is a signal in its "from" DBC (non_dbc entries excepted).'''
    problems = []
    for t, raw in _raw_transitions():
        pairs = _signals(raw["from"].get("dbcs", []))
        known = {s for _, s in pairs} | {f"{m}.{s}" for m, s in pairs}
        for key, res in sorted(t.entries.items()):
            if res.section != "non_dbc" and key not in known:
                problems.append(f"{t.path.name}: {key!r} ({res.section})")
    _fail_if(problems, "keys are not signals in the 'from' DBC (typo, or the DBC changed; logged-only "
                       "columns belong in non_dbc)")


def test_added_not_also_renamed():
    '''4. A signal cannot be both new (`added`) and the target of a rename.'''
    problems = []
    for t, raw in _raw_transitions():
        reached = {r.name for r in t.entries.values() if r.kind in ("keep", "global")}
        problems += [f"{t.path.name}: {name}" for name in sorted(set(raw.get("added", [])) & reached)]
    _fail_if(problems, "names are in `added` and also a rename target")


def test_schema_matches_fs4_dbc():
    '''5. global_schema columns are exactly the (non-filler) signals of the DBC it was frozen from.'''
    ms = load_mappings()
    src = json5.loads((HERE / SCHEMA_FILE).read_text())["source"]
    entry = {"path": src["dbc"], "sha256": src.get("dbc_sha256"), "commit": src.get("dbc_commit")}
    dbc = {s for _, s in _signals([entry]) if not _is_filler(s)}
    problems = [f"in DBC, not in schema: {s}" for s in sorted(dbc - ms.columns)]
    problems += [f"in schema, not in DBC: {s}" for s in sorted(ms.columns - dbc)]
    _fail_if(problems, "differences between global_schema and its source DBC")


##### DATA CHECKS


@lru_cache(maxsize=1)
def _data_sweep():
    '''Detection and plan for every log in fs-data, computed once for checks 6 and 7.'''
    if not FS_DATA.exists():
        skip("fs-data is not cloned next to Sims-Data")
    import polars as pl

    files = sorted(p for p in FS_DATA.glob("FS-*/**/*") if p.suffix in DATA_SUFFIXES)
    if not files:
        skip("fs-data has no parquet files")
    out = []
    for path in files:
        car = path.relative_to(FS_DATA).parts[0]   # FS-2 / FS-3 / FS-4 folder
        lf = pl.scan_parquet(path)
        cols = lf.collect_schema().names()
        try:
            found = detect_car(cols)
        except CarDetectionError:
            found = "unclear"
        plan = plan_columns(cols, car, probe=make_probe(lf))
        out.append((path.relative_to(FS_DATA), car, found, plan))
    return out


def test_detect_car_on_all_logs():
    '''6. detect_car agrees with the car folder for every log.'''
    problems = [f"{rel}: folder {car}, detected {found}" for rel, car, found, _ in _data_sweep() if found != car]
    _fail_if(problems, "logs detected as the wrong car")


def test_all_logs_map_cleanly():
    '''7. Every log maps with no unmapped, ambiguous or colliding columns, unknown units or car mismatch.'''
    ## Group identical problems so one bad mapping shows once, not once per log
    by_issue: dict[str, list[str]] = {}
    for rel, _, _, plan in _data_sweep():
        if not plan.needs_warning:
            continue
        for line in plan.summary().splitlines()[1:]:
            if not line.strip().startswith(("unit detected:", "unit decided per file")):
                by_issue.setdefault(f"{plan.car} {line.strip()}", []).append(str(rel))
    problems = [f"{issue}  ({len(logs)} log{'s' if len(logs) > 1 else ''}, e.g. {logs[0]})"
                for issue, logs in sorted(by_issue.items())]
    _fail_if(problems, "problem type(s) while mapping fs-data logs")


##### LOGIC CHECKS (made-up FS-7 -> FS-8 -> FS-9 mapping)


FIXTURE_SCHEMA = {
    "schema_version": 1,
    "source": {"car": "FS-9"},
    "filler_patterns": ["(^|_)UNUSED_"],
    "reserved": {"Time_ms": {}},
    "aliases": {"OLD_C": "C"},
    "columns": {n: {} for n in ["KEEP", "V", "X", "G", "K", "GLV", "C"]
                + [f"M{i}_C{j}" for i in range(2) for j in range(3)]},
}

FIXTURE_FS7 = {
    "format_version": 1,
    "from": {"car": "FS-7", "dbcs": []},
    "to": {"car": "FS-8", "dbcs": []},
    "drop": ["JUNK"],
    "unchanged": ["KEEP"],
    "renames": {
        "V_MV": {"to": "V", "scale": 0.001},
        "X7": {"to": "X8", "scale": 2, "offset": 1},
        "TO_GLOBAL": {"to": "G", "global": True},
        "DUP_A": "K",
        "DUP_B": "K",
        "C7": "OLD_C",
        "GLV": {"to": "GLV", "by_value": [
            {"min": 1000, "scale": 0.001, "note": "mV"},
            {"min": 5, "max": 30, "scale": 1, "note": "V"},
        ]},
    },
    "rules": [{"from": "S{i}_C{j}", "to": "M{i}_C{j}", "vars": {"i": [0, 1], "j": [0, 1, 2]}}],
    "removed": {"GONE": {"reason": "board removed"}},
}

FIXTURE_FS8 = {
    "format_version": 1,
    "from": {"car": "FS-8", "dbcs": []},
    "to": {"car": "FS-9", "dbcs": []},
    "unchanged": ["KEEP", "V", "K", "GLV", "OLD_C"],
    "renames": {"X8": {"to": "X", "scale": 3, "offset": 4}},
    "rules": [{"from": "M{i}_C{j}", "to": "M{i}_C{j}", "vars": {"i": [0, 1], "j": [0, 1, 2]}}],
}


def _fixture(fs7: dict = FIXTURE_FS7, fs8: dict = FIXTURE_FS8):
    '''Loads the made-up mapping from a temp folder and returns its MappingSet.'''
    d = Path(tempfile.mkdtemp(prefix="column_mapping_test_"))
    (d / SCHEMA_FILE).write_text(json5.dumps(FIXTURE_SCHEMA))
    (d / "fs7_to_fs8.json5").write_text(json5.dumps(fs7))
    (d / "fs8_to_fs9.json5").write_text(json5.dumps(fs8))
    return load_mappings(d)


def _plan(columns, probe=None):
    return plan_columns(columns, "FS-7", mappings=_fixture(), probe=probe)


def test_template_rules_expand():
    '''8. A template rule with two placeholders produces every combination.'''
    t = _fixture().transitions["FS-7"]
    expanded = {k: r.name for k, r in t.entries.items() if r.section == "rules"}
    assert expanded == {f"S{i}_C{j}": f"M{i}_C{j}" for i in range(2) for j in range(3)}, expanded
    assert _plan(["S1_C2"]).renames == {"S1_C2": "M1_C2"}


def test_transforms_chain():
    '''9. Scale/offset compose along the chain: (x*2 + 1)*3 + 4 = 6x + 7.'''
    plan = _plan(["X7", "V_MV"])
    assert plan.renames == {"X7": "X", "V_MV": "V"}, plan.renames
    assert plan.transforms == {"X7": (6.0, 7.0), "V_MV": (0.001, 0.0)}, plan.transforms


def test_keep_drop_global_alias():
    '''10. unchanged, drop, filler, reserved, global: true and aliases.'''
    plan = _plan(["KEEP", "JUNK", "FAN_UNUSED_1", "Time_ms", "TO_GLOBAL", "C7"])
    assert plan.renames == {"KEEP": "KEEP", "Time_ms": "Time_ms", "TO_GLOBAL": "G", "C7": "C"}, plan.renames
    assert sorted(plan.dropped) == ["FAN_UNUSED_1", "JUNK"], plan.dropped
    assert not plan.needs_warning, plan.summary()


def test_legacy_and_unmapped():
    '''11. removed -> legacy quietly; an unknown column -> legacy with a warning; nothing is lost.'''
    plan = _plan(["GONE", "MYSTERY"])
    assert plan.renames == {"GONE": "legacy.fs7.GONE", "MYSTERY": "legacy.fs7.MYSTERY"}, plan.renames
    assert plan.unmapped == ["MYSTERY"], plan.unmapped
    assert plan.needs_warning


def test_collision_goes_to_legacy():
    '''12. Two columns wanting the same name: the first keeps it, the second goes to legacy.'''
    plan = _plan(["DUP_A", "DUP_B"])
    assert plan.renames == {"DUP_A": "K", "DUP_B": "legacy.fs7.DUP_B"}, plan.renames
    assert len(plan.collisions) == 1 and plan.needs_warning


def test_by_value_picks_unit():
    '''13a. by_value picks the scale from the file's median; no matching range -> legacy with a warning.'''
    for median, expected in ((13000.0, (0.001, 0.0)), (12.5, None)):
        plan = _plan(["GLV"], probe=lambda col, s, o, m=median: m)
        assert plan.renames == {"GLV": "GLV"}, plan.renames
        assert plan.transforms.get("GLV") == expected, (median, plan.transforms)
        assert not plan.needs_warning, plan.summary()
    plan = _plan(["GLV"], probe=lambda col, s, o: 500.0)
    assert plan.renames == {"GLV": "legacy.fs7.GLV"} and plan.unit_unknown, plan.summary()


def test_bad_mapping_files_rejected():
    '''13b. A rename target missing from the next step, or overlapping by_value ranges, fail at load time.'''
    typo = dict(FIXTURE_FS7, renames={**FIXTURE_FS7["renames"], "V_MV": "V_TYPO"})
    overlap = dict(FIXTURE_FS7, renames={**FIXTURE_FS7["renames"], "GLV": {"to": "GLV", "by_value": [
        {"min": 0, "max": 100}, {"min": 50, "max": 200}]}})
    for bad in (typo, overlap):
        try:
            _fixture(fs7=bad)
        except MappingError:
            continue
        raise AssertionError(f"no MappingError for {bad['renames']}")


def test_detect_car_refuses_to_guess():
    '''13c. detect_car raises instead of guessing when no car has enough unique columns.'''
    try:
        car = detect_car(["Time_ms", "SOMETHING_ELSE"])
    except CarDetectionError:
        return
    raise AssertionError(f"detect_car guessed {car}")


def test_read_default_unchanged():
    '''13d. read() without car= returns the file as logged, plus Time: same as before car= existed.'''
    if not FS_DATA.exists():
        skip("fs-data is not cloned next to Sims-Data")
    files = sorted((FS_DATA / "FS-4").glob("**/*.parquet"))
    if not files:
        skip("no FS-4 parquet in fs-data")
    import polars as pl
    from polars.testing import assert_frame_equal
    from ..AnalysisFunctions import read

    path = files[0]
    expected = pl.read_parquet(path).fill_null(strategy="forward").fill_null(strategy="backward")
    expected = expected.insert_column(0, (expected["Time_ms"] / 1000).alias("Time"))
    assert_frame_equal(read(str(path), truePath=True), expected)


##### RUNNER


DBC_CHECKS = [test_from_dbc_signals_covered, test_to_dbc_signals_reached, test_no_stale_keys,
              test_added_not_also_renamed, test_schema_matches_fs4_dbc]
DATA_CHECKS = [test_detect_car_on_all_logs, test_all_logs_map_cleanly]
LOGIC_CHECKS = [test_template_rules_expand, test_transforms_chain, test_keep_drop_global_alias,
                test_legacy_and_unmapped, test_collision_goes_to_legacy, test_by_value_picks_unit,
                test_bad_mapping_files_rejected, test_detect_car_refuses_to_guess, test_read_default_unchanged]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Column mapping coverage test (issue #80).")
    ap.add_argument("--quick", action="store_true", help="skip the fs-data sweep (checks 6 and 7)")
    args = ap.parse_args(argv)

    groups = [("DBC", DBC_CHECKS), ("DATA", [] if args.quick else DATA_CHECKS), ("LOGIC", LOGIC_CHECKS)]
    counts = {"PASS": 0, "FAIL": 0, "SKIP": 0}
    seen_warnings: set[str] = set()
    for group, checks in groups:
        if not checks:
            print(f"\n## {group}: skipped (--quick)")
            continue
        print(f"\n## {group}")
        for check in checks:
            name = check.__doc__.strip().splitlines()[0]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    check()
                    status, detail = "PASS", ""
                except unittest.SkipTest as e:
                    status, detail = "SKIP", f"  ({e})"
                except AssertionError as e:
                    status, detail = "FAIL", "\n    " + str(e).replace("\n", "\n    ")
                except Exception:
                    status, detail = "FAIL", "\n    " + traceback.format_exc().replace("\n", "\n    ")
            counts[status] += 1
            print(f"{status}  {name}{detail}")
            for w in caught:
                msg = str(w.message)
                if issubclass(w.category, UserWarning) and msg not in seen_warnings and "changed since" in msg:
                    seen_warnings.add(msg)
                    print(f"WARN  {msg}")

    print(f"\n{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped"
          + (f", {len(seen_warnings)} warning(s)" if seen_warnings else ""))
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
