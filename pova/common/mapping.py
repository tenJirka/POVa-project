"""Czech <-> DFG <-> GTSDB crosswalk and the UNION label space.

One model, one label space (datasets/README.md §4 is the source of truth for
the crosswalk itself). The union space keeps the 365 Czech classes at their
original ids 0..364 (alias ids 337-340 included -- nothing ever shifts) and
appends:

* ``DFG:<class>``  -- one per DFG class whose tier is ``partial``/``none``
  (no safe Czech twin; 33 classes). Learned from their ~200 DFG boxes so DFG
  can be scored natively over all 200 classes.
* ``UNIT:<cz+A+names>`` -- one per composite crosswalk unit: a ``merge_into``
  key naming more than one Czech class (46 DFG classes in 19 units, e.g.
  ``IV-13-1..6`` <-> ``E2a E2b E2c``). Those DFG boxes cannot be assigned to
  one Czech id, so the unit gets its own class; the Czech members keep their
  own ids and train on Czech data only.

Only tiers ``same`` + ``variant`` merge; ``partial``/``none`` are NEVER
force-paired to the nearest Czech look-alike.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .labels import load_classes

MERGE_TIERS = ("same", "variant")
SCHOOL_CLASSES = "school-data/dataset_by_source/classes.txt"
GTSDB_CLASSES = "GTSDB/classes.txt"
MAPPING_DIR = "mapping"


def _rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=";"))


def _key_names(merge_into: str) -> tuple[str, ...]:
    return tuple(merge_into.split())


@dataclass
class UnionSpace:
    names: list[str]                                   # union id -> class name
    n_cz: int                                          # Czech ids are 0..n_cz-1
    cz_names: list[str]
    dfg_name2id: dict[str, int] = field(default_factory=dict)   # 'II-28' -> cat id
    dfg_id2name: dict[int, str] = field(default_factory=dict)
    gtsdb_id2name: dict[int, str] = field(default_factory=dict)
    dfg_to_union: dict[int, int] = field(default_factory=dict)   # all 200
    gtsdb_to_union: dict[int, int] = field(default_factory=dict)  # only merged tiers
    union_to_dfg: dict[int, set[int]] = field(default_factory=dict)
    union_to_gtsdb: dict[int, set[int]] = field(default_factory=dict)
    unit_keys: list[tuple[str, ...]] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.names)

    def is_cz(self, uid: int) -> bool:
        return uid < self.n_cz

    def allowed_dfg(self, uid: int) -> set[int]:
        return self.union_to_dfg.get(uid, set())

    def allowed_gtsdb(self, uid: int) -> set[int]:
        return self.union_to_gtsdb.get(uid, set())


def build_union_space(datasets_dir: str | Path = "datasets") -> UnionSpace:
    d = Path(datasets_dir)
    m = d / MAPPING_DIR
    cz = load_classes(d / SCHOOL_CLASSES)
    cz_idx = {name: i for i, name in enumerate(cz)}
    assert len(cz) == 365, f"expected 365 Czech classes, got {len(cz)}"

    dfg_rows = _rows(m / "class_mapping.csv")
    gtsdb_rows = _rows(m / "gtsdb_mapping.csv")
    gtsdb_names = load_classes(d / GTSDB_CLASSES)
    # crosswalk sanity: every named Czech class exists; gtsdb ids = classes.txt lines
    for r in dfg_rows:
        for name in _key_names(r["merge_into"]):
            assert name in cz_idx, f"crosswalk names unknown Czech class {name!r}"
    for r in gtsdb_rows:
        i = int(r["gtsdb_id"])
        assert gtsdb_names[i] == r["gtsdb_class"], f"gtsdb id {i} != {r['gtsdb_class']}"

    dfg_name2id = {r["dfg_class"]: int(r["dfg_id"]) for r in dfg_rows}
    dfg_id2name = {v: k for k, v in dfg_name2id.items()}
    assert len(dfg_rows) == 200

    # ---- collect merge keys (composite ones get their own UNIT class) ----
    keys: set[tuple[str, ...]] = set()
    for rows in (dfg_rows, gtsdb_rows):
        for r in rows:
            if r["tier"] in MERGE_TIERS and r["merge_into"]:
                keys.add(_key_names(r["merge_into"]))
    composite = sorted(k for k in keys if len(k) > 1)
    unit_uid = {k: None for k in composite}

    # ---- build the name list: Czech, then DFG-only, then units ----
    names = list(cz)
    uid_of = {name: i for i, name in enumerate(names)}
    dfg_only = sorted((r for r in dfg_rows if r["tier"] not in MERGE_TIERS),
                      key=lambda r: int(r["dfg_id"]))
    for r in dfg_only:
        name = f"DFG:{r['dfg_class']}"
        uid_of[name] = len(names)
        names.append(name)
    for key in composite:
        name = "UNIT:" + "+".join(key)
        unit_uid[key] = len(names)
        uid_of[name] = len(names)
        names.append(name)

    us = UnionSpace(names=names, n_cz=len(cz), cz_names=cz,
                    dfg_name2id=dfg_name2id, dfg_id2name=dfg_id2name,
                    gtsdb_id2name={i: n for i, n in enumerate(gtsdb_names)},
                    unit_keys=composite)
    us.union_to_dfg = defaultdict(set)
    us.union_to_gtsdb = defaultdict(set)

    # ---- DFG direction ----
    unit_key_of_uid: dict[int, tuple[str, ...]] = {}
    for r in dfg_rows:
        did = int(r["dfg_id"])
        if r["tier"] in MERGE_TIERS:
            key = _key_names(r["merge_into"])
            if len(key) == 1:
                uid = cz_idx[key[0]]
            else:
                uid = unit_uid[key]
                unit_key_of_uid[uid] = key
            us.dfg_to_union[did] = uid
            for name in key:                      # Czech member twins
                us.union_to_dfg[cz_idx[name]].add(did)
            us.union_to_dfg[uid].add(did)         # the unit itself
        else:
            uid = uid_of[f"DFG:{r['dfg_class']}"]
            us.dfg_to_union[did] = uid
            us.union_to_dfg[uid].add(did)
    assert len(us.dfg_to_union) == 200

    # leniency: a UNIT may also match merged DFG classes whose key INTERSECTS
    # its own Czech set (the granularity is ambiguous in both directions).
    for uid, key in unit_key_of_uid.items():
        ks = set(key)
        for r in dfg_rows:
            if r["tier"] in MERGE_TIERS and set(_key_names(r["merge_into"])) & ks:
                us.union_to_dfg[uid].add(int(r["dfg_id"]))

    # ---- GTSDB direction ----
    unmapped_gtsdb: list[str] = []
    for r in gtsdb_rows:
        gid = int(r["gtsdb_id"])
        if r["tier"] in MERGE_TIERS and r["merge_into"]:
            key = _key_names(r["merge_into"])
            uid = cz_idx[key[0]] if len(key) == 1 else unit_uid[key]
            us.gtsdb_to_union[gid] = uid
            for name in key:
                us.union_to_gtsdb[cz_idx[name]].add(gid)
            us.union_to_gtsdb[uid].add(gid)
        else:
            unmapped_gtsdb.append(r["gtsdb_class"])
    # a unit may match any GTSDB class merged into one of its Czech members
    for key in composite:
        uid = unit_uid[key]
        for name in key:
            us.union_to_gtsdb[uid] |= set(us.union_to_gtsdb.get(cz_idx[name], set()))

    # exactly one GTSDB class has no Czech twin (partial 'bend', 5 val boxes)
    assert set(unmapped_gtsdb) == {"bend"}, unmapped_gtsdb
    return us
