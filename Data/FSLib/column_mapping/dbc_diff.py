'''
Drafts a transition file (fsX_to_fsY.json5) by comparing two cars' DBCs (issue #80).
Author: Lauwrence Tuy

The draft is a starting point, not a finished mapping. It is written to drafts/ (which the loader
does not read), so it can never change what read() does until a person has reviewed it:
    1. Check every entry marked REVIEW and fill in every reason "TODO".
    2. For a car newer than the global car, append its new signals to global_schema.json5
       (dbc_diff writes the block to paste next to the draft) and move them to `unchanged`.
    3. Move the file next to global_schema.json5 and run test_coverage.py until it passes.

Direction: the chain walks every car towards the global car (FS-4), so a newer car's file goes
from that car to FS-4: FS-5 gets fs5_to_fs4.json5. Keys are the "from" car's column names.

Run from Sims-Data:
    python -m Data.FSLib.column_mapping.dbc_diff --from-car FS-5 --from ../fs-5/CANbus.dbc
        # --to-car / --to default to the global car and its DBC (global_schema.json5 `source`)
    python -m Data.FSLib.column_mapping.dbc_diff --from-car FS-3 --from ../fs-3/CANbus.dbc --out /tmp/x.json5

How a signal is matched, strongest first. Filler (global_schema filler_patterns) is skipped on both sides.
    exact         same name                                    -> unchanged
    case          same name ignoring case                      -> renames
    substitution  renamed by token swaps learned from the      -> renames
                  matches above and below (e.g. ACC -> BATT, SEG -> MOD)
    similar       close name, same numbers in the name         -> renames, marked REVIEW
    candidate     weaker match                                 -> removed (legacy), with `candidate`, REVIEW
    none          only in the "from" DBC                       -> removed, reason TODO
                  only in the "to" DBC                         -> added
For every matched pair the units are compared. A plain SI prefix change (mV -> V, mA -> A, ms -> s)
gets a scale and a REVIEW note; any other unit difference gets a REVIEW note and no transform.
A difference in DBC resolution alone needs nothing, because parquets hold decoded physical values.

Requires cantools (listed in Data/requirements.txt). Only this tool needs it; read() does not.
'''

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import json5

from .loader import HERE, ROOT, SCHEMA_FILE, normalize_car, short_car


##### SETTINGS


## Match thresholds on the 0..1 name score (see _score). Tuned on FS-2 -> FS-3 and FS-3 -> FS-4,
## where they reproduce the hand-written files' easy entries and push the hard ones to REVIEW.
RENAME_MIN = 0.80      # at or above, with the same numbers in both names: renamed, marked REVIEW
CANDIDATE_MIN = 0.55   # at or above: kept in legacy with a `candidate`
SUBST_MIN_SEEN = 2     # a token swap must be seen this many times before it is applied

## SI prefixes and the base units a prefix change is converted for.
PREFIX = {"": 1.0, "m": 1e-3, "u": 1e-6, "k": 1e3}
BASE_UNITS = ("Wh", "Hz", "V", "A", "W", "s", "g", "m")

## Spellings of the same unit across our DBCs.
UNIT_ALIASES = {"percentage": "%", "percent": "%", "degc": "C", "deg c": "C", "°c": "C", "celsius": "C"}

DRAFT_DIR = HERE / "drafts"
NUM_RE = re.compile(r"\d+")
TRAILING_NUM_RE = re.compile(r"\d+$")
BO_ID_RE = re.compile(r"^(BO_\s+)(\d+)", re.M)


##### READING DBCS


@dataclass(frozen=True)
class Signal:
    message: str
    name: str
    frame_id: int
    start: int
    length: int
    scale: float
    offset: float
    unit: str | None
    minimum: float | None
    maximum: float | None

    @property
    def unit_key(self) -> str:
        u = (self.unit or "").strip()
        return UNIT_ALIASES.get(u.lower(), u)


def _load_db(path: Path):
    '''
    cantools database for a DBC. Our DBCs give 29-bit IDs (e.g. VDM 0xA0000) without the
    extended-frame bit that cantools 40 requires, so it is set on any ID above 11 bits first.
    '''
    import cantools

    def fix(m: re.Match) -> str:
        frame = int(m.group(2))
        if 0x7FF < frame < 0x80000000:
            frame |= 0x80000000
        return f"{m.group(1)}{frame}"

    text = BO_ID_RE.sub(fix, path.read_text(errors="replace"))
    return cantools.database.load_string(text, database_format="dbc", strict=False)


def read_signals(paths: list[Path]) -> list[Signal]:
    '''Every signal of the given DBCs, in file order.'''
    out = []
    for path in paths:
        for msg in _load_db(path).messages:
            for s in msg.signals:
                out.append(Signal(msg.name, s.name, msg.frame_id, s.start, s.length,
                                  float(s.scale), float(s.offset), s.unit, s.minimum, s.maximum))
    return out


def _pin(path: Path) -> dict:
    '''{path, sha256, commit, commit_date} for a DBC, like the `from`/`to` blocks of the json5 files.'''
    path = path.resolve()
    try:
        rel = path.relative_to(ROOT).as_posix()
    except ValueError:
        rel = str(path)
    pin = {"path": rel, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    git = ["git", "-C", str(path.parent)]
    try:
        r = subprocess.run([*git, "log", "-1", "--format=%H %cs", "--", path.name], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            pin["commit"], pin["commit_date"] = r.stdout.split()
            dirty = subprocess.run([*git, "status", "--porcelain", "--", path.name],
                                   capture_output=True, text=True).stdout.strip()
            if dirty:
                print(f"warning: {rel} has uncommitted changes; the pinned commit does not match the file.", file=sys.stderr)
    except FileNotFoundError:
        pass  # git not installed: pin by sha256 only
    return pin


##### MATCHING


@dataclass
class Match:
    src: Signal
    dst: Signal | None
    how: str                 # exact, case, substitution, similar, candidate, none
    score: float = 1.0
    notes: list[str] = field(default_factory=list)
    scale: float | None = None


def _tokens(name: str) -> list[str]:
    return [t for t in name.upper().split("_") if t]


def _numbers(name: str) -> tuple[int, ...]:
    return tuple(int(n) for n in NUM_RE.findall(name))


def _stem(token: str) -> str:
    '''Token without its digits: SEG0 -> SEG, so a swap learned on SEG0 applies to SEG3.'''
    return NUM_RE.sub("", token)


def _score(a: Signal, b: Signal) -> float:
    '''
    0..1 likeness of two signals: mostly the names (character similarity and shared words, with
    numbers ignored), nudged by matching unit, bit length and CAN position. Different numbers in
    the names (CELL1 vs CELL2) cost a lot, so a cell or module is never matched to its neighbour.
    '''
    ta, tb = [_stem(t) for t in _tokens(a.name)], [_stem(t) for t in _tokens(b.name)]
    ratio = difflib.SequenceMatcher(None, "_".join(ta), "_".join(tb)).ratio()
    sa, sb = set(ta) - {""}, set(tb) - {""}
    jaccard = len(sa & sb) / len(sa | sb) if sa | sb else 0.0
    score = 0.6 * ratio + 0.4 * jaccard
    if a.unit_key and a.unit_key == b.unit_key:
        score += 0.05
    if a.length == b.length:
        score += 0.03
    if a.frame_id == b.frame_id and a.start == b.start:
        score += 0.07
    if _numbers(a.name) != _numbers(b.name):
        score -= 0.3
    return max(0.0, min(1.0, score))


def _swaps(src: str, dst: str) -> list[tuple[str, str]]:
    '''Word swaps (digits stripped) that turn src into dst, if both have the same number of words.'''
    ta, tb = _tokens(src), _tokens(dst)
    if len(ta) != len(tb):
        return []
    return [(_stem(x), _stem(y)) for x, y in zip(ta, tb) if x != y and _stem(x) != _stem(y)]


def _family(name: str) -> str | None:
    '''Numbered-sensor family: ACC_SEG0_TEMPS_CELL3 -> ACC_SEG0_TEMPS_CELL#. None if no trailing number.'''
    return TRAILING_NUM_RE.sub("#", name) if TRAILING_NUM_RE.search(name) else None


def _apply_swaps(name: str, swaps: dict[str, str]) -> str:
    out = []
    for tok in _tokens(name):
        stem = _stem(tok)
        out.append(tok.replace(stem, swaps[stem], 1) if stem in swaps and stem else tok)
    return "_".join(out)


def _unit_scale(src: str, dst: str) -> float | None:
    '''Factor turning a value in src units into dst units for a plain SI prefix change, else None.'''
    for base in BASE_UNITS:
        if src.endswith(base) and dst.endswith(base):
            ps, pd = src[: -len(base)], dst[: -len(base)]
            if ps in PREFIX and pd in PREFIX:
                return PREFIX[ps] / PREFIX[pd]
    return None


def _check_units(m: Match) -> None:
    if m.dst is None:
        return
    su, du = m.src.unit_key, m.dst.unit_key
    if su == du:
        return
    factor = _unit_scale(su, du) if su and du else None
    if factor is not None and factor != 1.0:
        m.scale = factor
        m.notes.append(f"REVIEW: DBC unit {su} -> {du}, converted x{factor:g}. "
                       "Check the logged values agree with the DBC unit.")
    else:
        m.notes.append(f"REVIEW: DBC unit {su or 'none'} -> {du or 'none'}, no transform written.")


def match_signals(src: list[Signal], dst: list[Signal]) -> list[Match]:
    '''One Match per "from" signal, in "from" DBC order. Each "to" signal is used at most once.'''
    dst_by_name = {s.name: s for s in dst}
    dst_by_upper = defaultdict(list)
    for s in dst:
        dst_by_upper[s.name.upper()].append(s)
    used: set[str] = set()
    found: dict[int, Match] = {}

    def take(i: int, m: Match) -> None:
        found[i] = m
        used.add(m.dst.name)

    ## exact and case-only
    for i, s in enumerate(src):
        if s.name in dst_by_name and s.name not in used:
            take(i, Match(s, dst_by_name[s.name], "exact"))
    for i, s in enumerate(src):
        if i in found:
            continue
        hits = [d for d in dst_by_upper[s.name.upper()] if d.name not in used]
        if len(hits) == 1:
            take(i, Match(s, hits[0], "case", notes=["case only"]))

    ## similar names, best pairs first
    pairs = []
    for i, s in enumerate(src):
        if i in found:
            continue
        for d in dst:
            if d.name in used:
                continue
            sc = _score(s, d)
            if sc >= CANDIDATE_MIN:
                pairs.append((sc, i, d))
    pairs.sort(key=lambda p: -p[0])

    def best_pairs() -> dict[int, tuple[float, Signal]]:
        '''Greedy best-first pairing of the "from" signals still unmatched to "to" signals still free.'''
        out, taken = {}, set()
        for sc, i, d in pairs:
            if i in found or i in out or d.name in used or d.name in taken:
                continue
            out[i] = (sc, d)
            taken.add(d.name)
        return out

    scored = best_pairs()

    ## Word swaps, learned from every likely pair with the same numbers and the same number of
    ## words (e.g. 30 x ACC_SEG{i}_VOLTS_CELL{j} -> BATT_MOD{i}_VOLTS_CELL{j} teaches ACC -> BATT and
    ## SEG -> MOD), kept if seen SUBST_MIN_SEEN times, then applied. A swap only produces a match
    ## when the swapped name exists exactly in the "to" DBC.
    swap_count = Counter()
    for m in found.values():
        swap_count.update(set(_swaps(m.src.name, m.dst.name)))
    for i, (sc, d) in scored.items():
        if _numbers(src[i].name) == _numbers(d.name):
            swap_count.update(set(_swaps(src[i].name, d.name)))
    swaps = {a: b for (a, b), n in swap_count.most_common() if n >= SUBST_MIN_SEEN}
    swaps = {a: b for a, b in swaps.items() if a not in swaps.values()}  # no chains like A->B->C
    for i, s in enumerate(src):
        if i in found or not swaps:
            continue
        target = _apply_swaps(s.name, swaps)
        hits = [d for d in dst_by_upper[target.upper()] if d.name not in used]
        if target.upper() != s.name.upper() and len(hits) == 1:
            changed = sorted({f"{_stem(a)} -> {_stem(b)}" for a, b in zip(_tokens(s.name), _tokens(hits[0].name)) if a != b})
            take(i, Match(s, hits[0], "substitution", notes=[", ".join(changed)]))

    ## Pair again: a swap may have taken a "to" signal another "from" signal was scored against.
    for i, (sc, d) in sorted(best_pairs().items()):
        if sc >= RENAME_MIN and _numbers(src[i].name) == _numbers(d.name):
            take(i, Match(src[i], d, "similar", sc, [f"REVIEW: similar name ({sc:.2f})"]))
        else:
            found[i] = Match(src[i], d, "candidate", sc)  # a candidate does not use up its target

    ## A numbered family with a different size on each car (6 temps per segment vs 12 per module)
    ## is not matched by index: a wrong guess gives plausible but wrong data. Back to legacy.
    src_fam = Counter(f for f in map(_family, (s.name for s in src)) if f)
    dst_fam = Counter(f for f in map(_family, (s.name for s in dst)) if f)
    for i, m in list(found.items()):
        fs, fd = _family(m.src.name), _family(m.dst.name)
        if m.how in ("substitution", "similar") and fs and fd and src_fam[fs] != dst_fam[fd]:
            used.discard(m.dst.name)
            found[i] = Match(m.src, m.dst, "candidate", m.score, [
                f"REVIEW: {src_fam[fs]} numbered signals like this on the old car, {dst_fam[fd]} on the new one. "
                f"Check the sensors line up before promoting."])

    out = []
    for i, s in enumerate(src):
        m = found.get(i) or Match(s, None, "none", 0.0)
        if m.how != "candidate":
            _check_units(m)
        out.append(m)
    return out


##### WRITING THE DRAFT


def _keys(signals: list[Signal]) -> dict[tuple[str, str], str]:
    '''Mapping key per (message, signal): the bare name, or MESSAGE.SIGNAL when the name repeats.'''
    counts = Counter(s.name for s in signals)
    return {(s.message, s.name): (s.name if counts[s.name] == 1 else f"{s.message}.{s.name}") for s in signals}


def _q(s: str) -> str:
    return json.dumps(s)


def _num(x: float) -> str:
    return f"{x:g}" if x != int(x) or abs(x) >= 1e16 else str(int(x))


def _schema_entry(s: Signal) -> str:
    lo = s.minimum if s.minimum is not None else s.offset
    hi = s.maximum if s.maximum is not None else s.offset + s.scale * (2 ** s.length - 1)
    entry = (f'{{"unit": {json.dumps(s.unit or None)}, "message": {_q(s.message)}, "can_id": {s.frame_id & 0x1FFFFFFF}, '
             f'"resolution": {_num(s.scale)}, "range": [{_num(lo)}, {_num(hi)}]')
    if s.length == 1:
        entry += ', "kind": "flag"'
    return f"    {_q(s.name)}: {entry}}},"


def render_draft(from_car: str, to_car: str, from_pins: list[dict], to_pins: list[dict],
                 matches: list[Match], dst: list[Signal], newer: bool, today: str) -> str:
    keys = _keys([m.src for m in matches])
    groups = defaultdict(lambda: defaultdict(list))  # section -> message -> lines
    reached = set()

    for m in matches:
        key = keys[(m.src.message, m.src.name)]
        msg = m.src.message
        note = "; ".join(m.notes)
        if m.how == "exact" and m.scale is None and key == m.dst.name:  # a MESSAGE.SIGNAL key needs a rename
            groups["unchanged"][msg].append(_q(key))
            reached.add(m.dst.name)
        elif m.how in ("exact", "case", "substitution", "similar"):
            value = _q(m.dst.name) if m.scale is None else f"{{to: {_q(m.dst.name)}, scale: {_num(m.scale)}}}"
            groups["renames"][msg].append(f"{_q(key)}: {value},{'  // ' + note if note else ''}")
            reached.add(m.dst.name)
        else:
            if m.how == "candidate":
                why = note or (f"REVIEW: possible match ({m.score:.2f}). "
                               "Promote to renames if it is the same signal and unit.")
                body = f"candidate: {_q(m.dst.name)}, reason: {_q(why)}"
            elif newer:
                why = (f"TODO: new in {from_car}. To make it global, append it to global_schema.json5 "
                       "and move it to unchanged.")
                body = f"reason: {_q(why)}"
            else:
                body = f"reason: {_q('TODO')}"
            groups["removed"][msg].append(f"{_q(key)}: {{{body}}},")

    added = defaultdict(list)
    for d in dst:
        if d.name not in reached:
            added[d.message].append(_q(d.name))

    def section(name: str, opener: str, closer: str, by_msg, joiner: str, comment: str) -> list[str]:
        lines = [f"  // {comment}", f"  {name}: {opener}"]
        for msg, items in by_msg.items():
            lines.append(f"    // {msg}")
            if joiner == "list":
                for i in range(0, len(items), 4):
                    lines.append("    " + ", ".join(items[i:i + 4]) + ",")
            else:
                lines += [f"    {it}" for it in items]
        lines.append(f"  {closer},")
        return lines

    n = Counter(m.how for m in matches)
    review = _review_count(matches)
    todo = n["none"]
    out = [
        f"// {from_car} -> {to_car} column mapping. DRAFT written by dbc_diff.py on {today} (issue #80).",
        "// Not read by the loader until it is moved next to global_schema.json5. Before that:",
        "//   * check every entry marked REVIEW, and fill in every reason \"TODO\";",
        "//   * add `rules`, `removed_rules` or `removed_messages` where a pattern is clearer than the flat list;",
        "//   * confirm units on real logs: a DBC unit can disagree with what was logged (see FS-3 GLV voltage).",
        "// Entry formats are described in the header of fs2_to_fs3.json5.",
        f"// Matched: {n['exact']} exact, {n['case']} case only, {n['substitution']} by word swaps, "
        f"{n['similar']} similar names.",
        f"// To check: {review} REVIEW, {todo} with no match.",
        "{",
        "  format_version: 1,",
        f"  from: {{car: {_q(from_car)}, dbcs: [",
        *[f"    {_pin_line(p)}" for p in from_pins],
        "  ]},",
        f"  to: {{car: {_q(to_car)}, dbcs: [",
        *[f"    {_pin_line(p)}" for p in to_pins],
        "  ]},",
        f"  created: {_q(today)},",
        "",
        "  drop: [],",
        "",
        *section("unchanged", "[", "]", groups["unchanged"], "list", f"Same name on {to_car}."),
        "",
        *section("renames", "{", "}", groups["renames"], "dict", f"Renamed on {to_car}."),
        "",
        *section("removed", "{", "}", groups["removed"], "dict", f"Moved to legacy.{short_car(from_car)}.<key>."),
        "",
        *section("added", "[", "]", added, "list", f"{to_car} signals with no {from_car} source."),
        "}",
        "",
    ]
    return "\n".join(out)


def _review_count(matches: list[Match]) -> int:
    '''Entries a person has to check: candidates and anything with a REVIEW note.'''
    return sum(1 for m in matches if m.how == "candidate" or any("REVIEW" in x for x in m.notes))


def _pin_line(p: dict) -> str:
    return "{" + ", ".join(f"{k}: {_q(v)}" for k, v in p.items()) + "},"


def render_schema_additions(from_car: str, matches: list[Match]) -> str:
    new = [m.src for m in matches if m.how in ("none", "candidate")]
    lines = [f"    // Appended for {from_car} by dbc_diff.py. Delete any line that should stay in legacy instead."]
    msg = None
    for s in new:
        if s.message != msg:
            msg = s.message
            lines.append(f"    // {msg} (0x{s.frame_id & 0x1FFFFFFF:X})")
        lines.append(_schema_entry(s))
    return "\n".join(lines) + "\n"


##### COMMAND LINE


def _car_number(car: str) -> int:
    return int(normalize_car(car).split("-")[1])


def draft(from_car: str, from_paths: list[Path], to_car: str | None = None, to_paths: list[Path] | None = None,
          out: Path | None = None, force: bool = False, today: str | None = None) -> tuple[Path, list[Match]]:
    '''Writes the draft (and, for a newer car, the global schema additions). Returns (draft path, matches).'''
    schema = json5.loads((HERE / SCHEMA_FILE).read_text())
    to_car = normalize_car(to_car or schema["source"]["car"])
    from_car = normalize_car(from_car)
    to_paths = to_paths or [ROOT / schema["source"]["dbc"]]
    filler = [re.compile(p) for p in schema.get("filler_patterns", [])]

    def keep(s: Signal) -> bool:
        return not any(p.search(s.name) for p in filler)

    src = [s for s in read_signals(from_paths) if keep(s)]
    dst = [s for s in read_signals(to_paths) if keep(s)]
    matches = match_signals(src, dst)
    newer = _car_number(from_car) > _car_number(to_car)

    today = today or dt.date.today().isoformat()
    out = out or DRAFT_DIR / f"{short_car(from_car)}_to_{short_car(to_car)}.json5"
    additions = out.with_name(f"{short_car(from_car)}_global_schema_additions.json5")
    for path in (out, additions) if newer else (out,):
        if path.exists() and not force:
            raise SystemExit(f"{path} exists; pass --force to overwrite it.")
    out.parent.mkdir(parents=True, exist_ok=True)
    text = render_draft(from_car, to_car, [_pin(p) for p in from_paths], [_pin(p) for p in to_paths],
                        matches, dst, newer, today)
    json5.loads(text)  # never write a draft the loader could not parse
    out.write_text(text)
    if newer:
        additions.write_text(render_schema_additions(from_car, matches))
    return out, matches


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Draft a column mapping transition file from two DBCs (issue #80).")
    ap.add_argument("--from-car", required=True, help="car the logs come from, e.g. FS-5")
    ap.add_argument("--from", dest="from_paths", nargs="+", required=True, type=Path, help="that car's DBC file(s)")
    ap.add_argument("--to-car", help="next car in the chain (default: the global car)")
    ap.add_argument("--to", dest="to_paths", nargs="+", type=Path,
                    help="that car's DBC file(s) (default: the global schema's DBC)")
    ap.add_argument("--out", type=Path, help="draft path (default: column_mapping/drafts/fsX_to_fsY.json5)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing draft")
    args = ap.parse_args(argv)

    out, matches = draft(args.from_car, args.from_paths, args.to_car, args.to_paths, args.out, args.force)
    n = Counter(m.how for m in matches)
    review = _review_count(matches)
    print(f"wrote {out}")
    print(f"  {len(matches)} signals: {n['exact']} exact, {n['case']} case only, {n['substitution']} word swaps, "
          f"{n['similar']} similar, {n['candidate']} candidates, {n['none']} unmatched")
    print(f"  {review} marked REVIEW. Check those, fill in the TODO reasons, then run test_coverage.py.")


if __name__ == "__main__":
    main()
