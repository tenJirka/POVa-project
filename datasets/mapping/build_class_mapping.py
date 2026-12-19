#!/usr/bin/env python3
"""Crosswalk between the DFG (Slovenia) 200-class taxonomy and the Czech codelist.

Run:  python3 build_class_mapping.py            (expects to live in datasets/mapping/)
      POVA_DATASETS=/path/to/datasets python3 build_class_mapping.py

Outputs, written next to this script:
  class_mapping.csv   one row per DFG class (200)
  cz_mapping.csv      one row per Czech class (365)
  summary.txt         coverage statistics

Evidence used for every row:
  * names/definitions of the old Slovenian codelist (Pravilnik o prometni
    signalizaciji in prometni opremi na javnih cestah, UL RS 46/2000 + 110/2006,
    PISRS PRAV2547) - DFG class ids (I-1, II-30-50, VI-3.1-1, VII-4.3, ...) are
    exactly that numbering,
  * English captions of the same signs (Wikipedia "Road signs in Slovenia"),
  * the real sign crops shipped in DFG/category-info/<class>/ - used wherever the
    regulation text was ambiguous (III-107*, III-202-*, III-203-2, III-206-1,
    VI-*, VII-*, X-*),
  * Czech names from school-data/prehled_trid.pdf and crops from dataset_by_source/.

Tier = how safe it is to merge the two classes into one training/scoring label:
  same     identical sign in both countries (same Vienna Convention design)
  variant  same meaning, different national design (colour / layout / wording)
  partial  concepts overlap but the class extents differ (one side is broader)
  none     no counterpart in the Czech codelist
"""

import csv
import json
import os
import re
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("POVA_DATASETS") or os.path.dirname(HERE)

# ---------------------------------------------------------------- crosswalk --
# DFG class -> (tier, [Czech classes], note)
MAP = {
    # ---- DFG I = znaki za nevarnost  ->  Czech A (vystrazne) ----
    "I-1":     ("same",    ["A1b"], "curve to the left"),
    "I-1.1":   ("same",    ["A1a"], "curve to the right"),
    "I-10":    ("same",    ["A7b"], "speed hump"),
    "I-11":    ("same",    ["A8"], "slippery road"),
    "I-13":    ("variant", ["A18"], "falling rocks from the right (kamenje pada z desne); CZ twin is A18 Kamení na vozovce, CZ has no left/right split; A17 is odlétávající štěrk (flying gravel, a different symbol)"),
    "I-13.1":  ("variant", ["A18"], "falling rocks from the left (kamenje pada z leve); same CZ twin as I-13"),
    "I-14":    ("same",    ["A11"], "pedestrian crossing"),
    "I-15":    ("same",    ["A12b"], "children"),
    "I-16":    ("same",    ["A19"], "cyclists"),
    "I-17":    ("same",    ["A13"], "cattle"),
    "I-18":    ("same",    ["A14"], "wild animals"),
    "I-19":    ("same",    ["A15"], "road works"),
    "I-2":     ("same",    ["A2b"], "double bend, first to the left"),
    "I-2.1":   ("same",    ["A2a"], "double bend, first to the right"),
    "I-20":    ("same",    ["A10"], "traffic signals"),
    "I-25":    ("same",    ["A22"], "other danger"),
    "I-27":    ("same",    ["A3"], "crossroads with a minor road"),
    "I-28":    ("partial", ["A3"], "priority road bends left; CZ = A3 + E2 shape panel"),
    "I-28.1":  ("partial", ["A3"], "priority road bends right; CZ = A3 + E2 shape panel"),
    "I-29":    ("partial", ["A3"], "merge from the left; CZ has no merge warning sign"),
    "I-29.1":  ("partial", ["A3"], "merge from the right; CZ has no merge warning sign"),
    "I-3":     ("same",    ["A5a"], "steep descent"),
    "I-30":    ("same",    ["A4"], "roundabout ahead"),
    "I-32":    ("same",    ["A24"], "ice / black ice"),
    "I-34":    ("same",    ["A28"], "soft / unstable shoulder"),
    "I-36":    ("same",    ["A29"], "level crossing with barriers"),
    "I-37":    ("same",    ["A30"], "level crossing without barriers"),
    "I-38":    ("same",    ["A32a"], "St Andrew's cross, single track"),
    "I-39-1":  ("same",    ["A31c"], "level-crossing countdown marker, 1 stripe (80 m)"),
    "I-39-2":  ("same",    ["A31b"], "level-crossing countdown marker, 2 stripes (160 m)"),
    "I-39-3":  ("same",    ["A31a"], "level-crossing countdown marker, 3 stripes (240 m)"),
    "I-4":     ("same",    ["A5b"], "steep ascent"),
    "I-5":     ("same",    ["A6a"], "road narrows from both sides"),
    "I-5.1":   ("variant", ["A6b"], "road narrows from the right; CZ has one such sign"),
    "I-5.2":   ("variant", ["A6b"], "road narrows from the left; CZ has one such sign"),
    "I-8":     ("same",    ["A7a"], "uneven road"),
    "I-9":     ("partial", ["A7a"], "road dip; CZ has no separate dip sign"),
    # ---- DFG II = znaki za izrecne odredbe  ->  Czech B / C / P ----
    "II-1":    ("same",    ["P4"], "give way"),
    "II-10.1": ("same",    ["B33"], "no trailers"),
    "II-14":   ("same",    ["B8"], "no bicycles"),
    "II-17":   ("same",    ["B30"], "no pedestrians"),
    "II-18":   ("same",    ["B11"], "no motor vehicles"),
    "II-19-4": ("partial", ["B11", "B9"], "no motor + horse-drawn vehicles; CZ splits them"),
    "II-2":    ("same",    ["P6"], "stop"),
    "II-21":   ("same",    ["B16"], "no vehicles over the stated height"),
    "II-22":   ("variant", ["B13"], "no vehicles over the stated weight; CZ class covers the family"),
    "II-23":   ("same",    ["B14"], "no vehicles over the axle load"),
    "II-26":   ("same",    ["B24b"], "no left turn"),
    "II-26.1": ("same",    ["B24a"], "no right turn"),
    "II-28":   ("same",    ["B21a"], "no overtaking of motor vehicles (law: prepovedano prehitevanje vseh motornih vozil razen enoslednih); the U-turn ban is law code II-27 and DFG has no such class"),
    "II-3":    ("same",    ["B1"], "no traffic in both directions"),
    "II-30-10": ("variant", ["B20a"], "speed limit 10; DFG splits limits by value, CZ has one class"),
    "II-30-30": ("variant", ["B20a"], "speed limit 30; DFG splits limits by value, CZ has one class"),
    "II-30-40": ("variant", ["B20a"], "speed limit 40; DFG splits limits by value, CZ has one class"),
    "II-30-50": ("variant", ["B20a"], "speed limit 50; DFG splits limits by value, CZ has one class"),
    "II-30-60": ("variant", ["B20a"], "speed limit 60; DFG splits limits by value, CZ has one class"),
    "II-30-70": ("variant", ["B20a"], "speed limit 70; DFG splits limits by value, CZ has one class"),
    "II-32":   ("none",    [], "customs stop - not in the Czech codelist"),
    "II-33":   ("same",    ["P7"], "give priority to oncoming traffic"),
    "II-34":   ("same",    ["B28"], "no stopping"),
    "II-35":   ("same",    ["B29"], "no parking"),
    "II-39":   ("same",    ["C5a"], "snow chains mandatory (C5b is the end of the duty, not a twin)"),
    "II-4":    ("same",    ["B2"], "no entry for all vehicles"),
    "II-40":   ("same",    ["C8a"], "cycle path"),
    "II-41":   ("same",    ["C7a"], "footpath"),
    "II-42":   ("same",    ["C10a"], "shared path, pedestrians left / cyclists right"),
    "II-42.1": ("variant", ["C10a"], "second layout of the shared-path sign"),
    "II-43":   ("same",    ["C9a"], "shared path, pedestrians and cyclists"),
    "II-45":   ("same",    ["C2a"], "mandatory straight ahead"),
    "II-45.1": ("same",    ["C2b"], "mandatory right - the arrow points right in every DFG image (the wiki text has 45.1/45.2 the other way round)"),
    "II-45.2": ("same",    ["C2c"], "mandatory left - the arrow points left in every DFG image"),
    "II-46":   ("same",    ["C2e"], "mandatory straight or left"),
    "II-46.1": ("same",    ["C2d"], "mandatory straight or right"),
    "II-46.2": ("same",    ["C2f"], "mandatory right or left"),
    "II-47":   ("same",    ["C4a"], "keep right"),
    "II-47.1": ("same",    ["C4b"], "keep left"),
    "II-48":   ("same",    ["C1"], "roundabout (mandatory circulation)"),
    "II-6":    ("same",    ["B5"], "no buses"),
    "II-7":    ("same",    ["B4"], "no goods vehicles"),
    "II-7.1":  ("same",    ["B13"], "no goods vehicles over 3.5 t"),
    "II-8":    ("same",    ["B18"], "no vehicles carrying dangerous goods"),
    # ---- DFG III = znaki za obvestila  ->  Czech IP / IJ / IS / IZ / P / E ----
    "III-1":     ("same",    ["P8"], "priority over oncoming traffic"),
    "III-10":    ("variant", ["IZ1a"], "motorway; CZ sign is blue, SI green"),
    "III-105":   ("none",    [], "stacionaza road-section marker, no CZ counterpart"),
    "III-105.1": ("none",    [], "stacionaza branch marker"),
    "III-105.3": ("none",    [], "stacionaza marker at the municipality border"),
    "III-107-1":  ("variant", ["Z3", "Z4a", "Z4b"], "deflector board with arrows at a sharp bend"),
    "III-107-2":  ("variant", ["Z3", "Z4a", "Z4b"], "deflector board with arrows at a sharp bend"),
    "III-107.1-1": ("variant", ["Z3", "Z4a", "Z4b"], "deflector board, two arrows"),
    "III-107.1-2": ("variant", ["Z3", "Z4a", "Z4b"], "deflector board, two arrows"),
    "III-107.2-1": ("variant", ["Z3", "Z4a", "Z4b"], "wide deflector board (150x50 cm)"),
    "III-107.2-2": ("variant", ["Z3", "Z4a", "Z4b"], "wide deflector board (150x50 cm)"),
    "III-112":   ("variant", ["IP18b"], "lane closed ahead (SI yellow panel)"),
    "III-113":   ("partial", ["IP18b"], "advance notice of a lane closure"),
    "III-12":    ("variant", ["IZ2a"], "expressway; obsolete SI design"),
    "III-120":   ("partial", ["A12b"], "SI rectangular 'SOLA' school sign, CZ uses the triangle"),
    "III-120-1": ("partial", ["A12b"], "SI fluorescent 'school route' panel"),
    "III-120.1": ("partial", ["A12b"], "SI 'SOLA' variant"),
    "III-123":   ("same",    ["IP31a"], "automatic speed enforcement"),
    "III-124":   ("none",    [], "emergency-services route, no CZ counterpart"),
    "III-14":    ("same",    ["IZ4a"], "settlement (town/village) sign"),
    "III-14.1":  ("variant", ["IZ4a"], "second layout of the settlement sign"),
    "III-15":    ("same",    ["IZ4b"], "end of settlement"),
    "III-16":    ("same",    ["B21b"], "end of no-overtaking"),
    "III-18-40": ("variant", ["B20b"], "end of speed limit 40; DFG splits by value"),
    "III-18-50": ("variant", ["B20b"], "end of speed limit 50; DFG splits by value"),
    "III-18-60": ("variant", ["B20b"], "end of speed limit 60; DFG splits by value"),
    "III-18-70": ("variant", ["B20b"], "end of speed limit 70; DFG splits by value"),
    "III-2":     ("same",    ["IP4b", "IP4a"], "one-way street"),
    "III-202-5": ("none",    [], "fluorescent 'NEVAREN CESTNI ODSEK' accident panel; concept is A22"),
    "III-203-2": ("variant", ["IP30"], "state border / EU border panel"),
    "III-206-1": ("partial", ["A19"], "fluorescent 'POZOR KOLE SARJI' cyclist panel"),
    "III-21":    ("same",    ["B26"], "end of all restrictions"),
    "III-23":    ("same",    ["C8b"], "end of cycle path"),
    "III-25":    ("same",    ["C10b"], "end of shared path"),
    "III-25.1":  ("same",    ["C9b"], "end of shared path"),
    "III-27":    ("partial", ["IP11a", "IP12"], "short-stay parking zone"),
    "III-29-30": ("variant", ["IZ8a"], "speed-limit zone 30"),
    "III-29-40": ("variant", ["IZ8a"], "speed-limit zone 40"),
    "III-3":     ("same",    ["P2"], "priority road"),
    "III-30-30": ("variant", ["IZ8b"], "end of speed-limit zone"),
    "III-33":    ("same",    ["IZ5a"], "living street / pedestrian zone"),
    "III-34":    ("same",    ["IZ5b"], "end of living street"),
    "III-35":    ("same",    ["IP11a"], "car park"),
    "III-37":    ("variant", ["IP13b", "IP13c"], "metered / disc parking"),
    "III-39":    ("same",    ["IJ3"], "first aid station"),
    "III-40":    ("same",    ["IJ8"], "garage / repair"),
    "III-42":    ("partial", ["IJ14b"], "advance caravan / camping site notice"),
    "III-43":    ("same",    ["IJ7"], "petrol station"),
    "III-45":    ("same",    ["IJ11a"], "restaurant"),
    "III-46":    ("same",    ["IJ11b"], "refreshment"),
    "III-47":    ("same",    ["IJ13"], "rest area"),
    "III-5":     ("same",    ["IP7"], "cycle crossing"),
    "III-50":    ("same",    ["IJ14a", "IJ14c"], "camping site"),
    "III-54":    ("variant", ["IJ4c"], "bus stop; CZ panel has a different layout"),
    "III-59":    ("same",    ["IJ5"], "information point"),
    "III-6":     ("same",    ["IP6"], "pedestrian crossing"),
    "III-64":    ("none",    [], "hairpin-bend number plate"),
    "III-68":    ("none",    [], "river-name plate"),
    "III-74":    ("same",    ["RADIO"], "radio frequency panel"),
    "III-77":    ("none",    [], "water-protection area, not in the CZ codelist"),
    "III-78":    ("variant", ["IS21a", "IS21b", "IS21c"], "cycle route marker"),
    "III-8-1":   ("same",    ["IP10a"], "dead end"),
    "III-84":    ("variant", ["IS6b"], "advance crossroads sign"),
    "III-84-1":  ("variant", ["IS6b"], "advance crossroads sign, variant"),
    "III-85-2":  ("variant", ["IP16", "IP17"], "lane arrangement"),
    "III-85-3":  ("variant", ["IP16", "IP17"], "lane arrangement"),
    "III-85.1":  ("variant", ["IS11b", "IS11c"], "lane / detour direction panel"),
    "III-86-1":  ("variant", ["IS3b", "IS3c"], "direction sign"),
    "III-86-2":  ("variant", ["IS3b", "IS3c"], "direction sign"),
    "III-87":    ("variant", ["IS3a", "IS3b"], "direction sign plate"),
    "III-90":    ("variant", ["IS3b"], "gantry direction sign"),
    "III-90.1":  ("variant", ["IS3b"], "gantry direction sign"),
    "III-90.2":  ("variant", ["IS3b", "IS3c"], "gantry direction sign"),
    "III-91":    ("variant", ["IP19", "IS3b"], "lane assignment over the carriageway"),
    # ---- DFG IV = dopolnilne table  ->  Czech E ----
    "IV-1":      ("same",    ["E3a", "E3b"], "distance panel"),
    "IV-1.1":    ("partial", ["E3a"], "distance to the stopping point"),
    "IV-10":     ("variant", ["IP12"], "reserved parking for disabled persons"),
    "IV-11":     ("none",    [], "tow-away zone panel, not in the CZ codelist"),
    "IV-12":     ("variant", ["E6"], "'in wet weather'"),
    "IV-12.1":   ("none",    [], "'in snowy weather'; CZ has only 'za mokra'"),
    "IV-13-1":   ("same",    ["E2a", "E2b", "E2c"], "intersection layout panel"),
    "IV-13-2":   ("same",    ["E2a", "E2b", "E2c"], "intersection layout panel"),
    "IV-13-3":   ("same",    ["E2a", "E2b", "E2c"], "intersection layout panel"),
    "IV-13-4":   ("same",    ["E2a", "E2b", "E2c"], "intersection layout panel"),
    "IV-13-5":   ("same",    ["E2a", "E2b", "E2c"], "intersection layout panel"),
    "IV-13-6":   ("same",    ["E2a", "E2b", "E2c"], "intersection layout panel"),
    "IV-13.1-2": ("same",    ["E2b", "E2c"], "intersection layout panel"),
    "IV-13.1-3": ("same",    ["E2b", "E2c"], "intersection layout panel"),
    "IV-13.1-4": ("same",    ["E2b", "E2c"], "intersection layout panel"),
    "IV-16":     ("none",    [], "'kolesnice' rut-depth panel"),
    "IV-17":     ("partial", ["E7a", "E7b"], "two-way / priority arrow panel"),
    "IV-18":     ("partial", ["A12b"], "'children' supplementary panel"),
    "IV-2":      ("same",    ["E4"], "length of the section"),
    "IV-20-1":   ("variant", ["E11d"], "toll / vignette panel"),
    "IV-3-1":    ("same",    ["E3a", "E3b"], "distance to the object"),
    "IV-3-2":    ("same",    ["E3a", "E3b"], "distance to the object"),
    "IV-3-4":    ("same",    ["E3a", "E3b"], "distance to the object"),
    "IV-3-5":    ("same",    ["E3a", "E3b"], "distance to the object"),
    "IV-5":      ("none",    [], "free-text explanation panel, CZ has no such class"),
    "IV-6":      ("partial", ["C15a"], "supplementary panel for chains / winter tyres; nearest CZ is the winter-equipment sign"),
    # ---- DFG VI = road works and obstructions  ->  Czech Z ----
    "VI-2.1":   ("variant", ["Z4a", "Z4b"], "chevron diversion panel"),
    "VI-3-1":   ("variant", ["Z4c", "Z4d"], "vertical closure panel"),
    "VI-3-2":   ("variant", ["Z4c", "Z4d"], "vertical closure panel"),
    "VI-3.1-1": ("variant", ["Z4c", "Z4d"], "vertical closure panel, mirrored"),
    "VI-3.1-2": ("variant", ["Z4c", "Z4d"], "vertical closure panel, mirrored"),
    "VI-8":     ("partial", ["Z5d"], "yellow/black traffic-island marker"),
    # ---- DFG VII = tourist and other informative signalling -> Czech IS / TURISTICKA ----
    "VII-4":     ("variant", ["TURISTICKA", "IS24a"], "destination blade"),
    "VII-4-1":   ("variant", ["TURISTICKA", "IS24a"], "destination blade"),
    "VII-4-2":   ("variant", ["TURISTICKA", "IS24a"], "destination blade"),
    "VII-4.1-1": ("variant", ["TURISTICKA", "IS24b", "IS23"], "cultural monument blade"),
    "VII-4.3":   ("variant", ["TURISTICKA", "IS5"], "important facilities blade"),
    "VII-4.3-1": ("variant", ["TURISTICKA", "IS5"], "important facilities blade"),
    "VII-4.3-2": ("variant", ["TURISTICKA", "IS5"], "important facilities blade"),
    "VII-4.4-1": ("variant", ["TURISTICKA", "IS4c"], "business / commercial blade"),
    "VII-4.4-2": ("variant", ["TURISTICKA", "IS4c"], "business / commercial blade"),
    # ---- DFG X = traffic equipment (DFG-internal numbering, not the pravilnik) --
    "X-1.1":   ("same",    ["ZRCADLO"], "road traffic mirror"),
    "X-1.2":   ("same",    ["ZRCADLO"], "road traffic mirror"),
    "X-4":     ("none",    [], "give-way triangle fitted with two flashing beacons"),
    "X-6-3":   ("none",    [], "variable speed-feedback sign (VAUSI)"),
}

# GTSDB (German, Ultralytics export, 43 classes named in English) ->
# (tier vs the Czech label, [Czech classes], [DFG classes], note)
# Verified against crops of every class in GTSDB/images/* + labels/*.
GTSDB_MAP = {
    "animals":                             ("variant", ["A14"], ["I-18"], "German Wildwechsel (deer/boar); CZ A13 is cattle"),
    "bend":                                ("partial", ["A2a", "A2b"], ["I-2", "I-2.1"], "German 'kurvenreiche Strecke' = 3+ bends"),
    "bend left":                           ("same", ["A1b"], ["I-1"], ""),
    "bend right":                          ("same", ["A1a"], ["I-1.1"], ""),
    "construction":                        ("same", ["A15"], ["I-19"], ""),
    "cycles crossing":                     ("same", ["A19"], ["I-16"], ""),
    "danger":                              ("same", ["A22"], ["I-25"], ""),
    "give way":                            ("same", ["P4"], ["II-1"], ""),
    "go left":                             ("same", ["C2c"], ["II-45.2"], "DFG numbers the left/right pair the other way round"),
    "go left or straight":                 ("same", ["C2e"], ["II-46"], ""),
    "go right":                            ("same", ["C2b"], ["II-45.1"], ""),
    "go right or straight":                ("same", ["C2d"], ["II-46.1"], ""),
    "go straight":                         ("same", ["C2a"], ["II-45"], ""),
    "keep left":                           ("same", ["C4b"], ["II-47.1"], ""),
    "keep right":                          ("same", ["C4a"], ["II-47"], ""),
    "no entry":                            ("same", ["B2"], ["II-4"], "red disc with a white bar in all three"),
    "no overtaking":                       ("same", ["B21a"], ["II-28"], "DFG II-28 is the no-overtaking sign"),
    "no overtaking (trucks)":              ("same", ["B22a"], [], "DFG has no overtaking prohibition class"),
    "no traffic both ways":                ("same", ["B1"], ["II-3"], "red ring"),
    "no trucks":                           ("same", ["B4"], ["II-7"], "may mix StVO 253 and 259 in GTSDB"),
    "pedestrian crossing":                 ("same", ["A11"], ["I-14"], ""),
    "priority at next intersection":       ("same", ["P1"], [], "Czech P1 has the identical arrow+triangle design"),
    "priority road":                       ("same", ["P2"], ["III-3"], "yellow diamond"),
    "restriction ends":                    ("variant", ["B26"], ["III-21"], "Czech one grey stripe, German four"),
    "restriction ends 80":                 ("variant", ["B20b"], [], "DFG splits end-of-limit by value, no 80 class"),
    "restriction ends (overtaking)":       ("same", ["B21b"], ["III-16"], ""),
    "restriction ends (overtaking (trucks))": ("same", ["B22b"], [], "DFG has no such class"),
    "road narrows":                        ("same", ["A6a"], ["I-5"], "StVO 101 narrows on both sides = CZ A6a; CZ A6b is one-sided"),
    "roundabout":                          ("same", ["C1"], ["II-48"], ""),
    "school crossing":                     ("same", ["A12b"], ["I-15"], ""),
    "slippery road":                       ("same", ["A8"], ["I-11"], ""),
    "snow":                                ("same", ["A24"], ["I-32"], "snowflake triangle"),
    "speed limit 100":                     ("variant", ["B20a"], [], "DFG has no 100 class"),
    "speed limit 120":                     ("variant", ["B20a"], [], "DFG has no 120 class"),
    "speed limit 20":                      ("variant", ["B20a"], [], "DFG has no 20 class"),
    "speed limit 30":                      ("variant", ["B20a"], ["II-30-30"], "value-split class"),
    "speed limit 50":                      ("variant", ["B20a"], ["II-30-50"], "value-split class"),
    "speed limit 60":                      ("variant", ["B20a"], ["II-30-60"], "value-split class"),
    "speed limit 70":                      ("variant", ["B20a"], ["II-30-70"], "value-split class"),
    "speed limit 80":                      ("variant", ["B20a"], [], "DFG has no 80 class"),
    "stop":                                ("same", ["P6"], ["II-2"], ""),
    "traffic signal":                      ("same", ["A10"], ["I-20"], ""),
    "uneven road":                         ("same", ["A7a"], ["I-8"], ""),
}


def gtsdb_classes():
    """GTSDB class name -> (id, boxes per split)"""
    root = os.path.join(DATA, "GTSDB")
    names = [l.strip() for l in open(os.path.join(root, "classes.txt"))]
    per = [Counter() for _ in names]
    for k, sp in enumerate(SPLITS):
        lp = os.path.join(root, "labels", sp)
        if not os.path.isdir(lp):
            continue
        for fn in os.listdir(lp):
            for line in open(os.path.join(lp, fn)):
                p = line.split()
                if len(p) >= 5:
                    per[int(p[0])][k] += 1
    return {n: (i, sum(per[i].values()), tuple(per[i][k] for k in range(len(SPLITS))))
            for i, n in enumerate(names)}


SPLITS = ("train", "val", "test")

TIERS = ["same", "variant", "partial", "none"]
# tiers whose DFG boxes may be folded into the Czech label (user decision)
MERGE_TIERS = ["same", "variant"]

# labels the Czech overview PDF (prehled_trid.pdf) does not provide captions for;
# identified from the crops in dataset_by_source/ - '~' marks an inferred wording
INFORMAL = {
    "Z1": "dopravni kuzel", "Z2": "docasna zarova tabule", "Z3": "usmerka (sipkova tabule)",
    "Z4a": "smeryovaci tabla (sipky)", "Z4b": "smeryovaci tabla vodorovna",
    "Z4c": "smeryovaci tabla svisla", "Z4d": "~smeryovaci tabla svisla (var.)",
    "Z4e": "~smeryovaci tabla na zlutom podkladu",
    "Z5a": "~vystrazny sloupek/tabla se srafovanim", "Z5b": "~vystrazny sloupek se srafovanim",
    "Z5c": "~vystrazny sloupek se srafovanim (var.)", "Z5d": "vystrazna tabla se zakladnou",
    "Z6a": "~zaradli/plot (sablon)", "Z6b": "~zaradli/plot (sablon)",
    "Z7": "~tabule se smerovou sipkou", "Z8a": "~vystrazna tabla", "Z8b": "~vystrazna tabla",
    "Z8c": "~vystrazna tabla", "Z9": "~vystrazna tabla", "Z10": "~vodicici deska",
    "Z11a": "vodicí sloupek (bily/erveny)", "Z11b": "vodicí sloupek s odrazkou",
    "Z11c": "~vodicí sloupek (var.)", "Z11d": "~vodicí sloupek erveny",
    "Z11e": "~vodicí sloupek zeleny", "Z11f": "~vodicí sloupek modry",
    "Z11g": "~vodicí sloupek erveny (var.)", "Z11h": "~vodicí sloupek zeleny (var.)",
    "Z12": "~sloupek/deska (sablon)",
    "MOST": "evidencni cislo mosta / mostni tabla", "RADIO": "informace o rozhlase",
    "ZRCADLO": "dopravni zrcadlo", "TURISTICKA": "turisticka smerova tabule",
    "IJ12": "WC",
    "BACK_KOSOCTVEREC": "rub znacky (kosoctverec)", "BACK_KRUH": "rub znacky (kruh)",
    "BACK_OBDELNIK": "rub znacky (obdelnik)", "BACK_PREDNOST": "rub znacky (dej prednost)",
    "BACK_PREJEZD": "rub znacky (zeleznicni prejezd)",
    "BACK_PREJEZD_VICE": "rub znacky (prejezd, vicekolejny)",
    "BACK_STOP": "rub znacky (stuj)", "BACK_TROJUHELNIK": "rub znacky (trojuhelnik)",
}


def base_id(name):
    """strip the '__aliasNNN' suffix used for duplicate annotator names"""
    return re.sub(r"__alias\d+$", "", name)


def dfg_classes():
    """DFG class name -> (category_id, train boxes, test boxes); ignore=True skipped"""
    root = os.path.join(DATA, "DFG", "annotations")
    test = json.load(open(os.path.join(root, "default", "test.json")))
    train = json.load(open(os.path.join(root, "aug", "train.json")))
    names = {c["id"]: c["name"] for c in test["categories"]}
    tr, te = Counter(), Counter()
    for path, cnt in ((os.path.join(root, "aug", "train.json"), tr),
                      (os.path.join(root, "default", "test.json"), te)):
        for ann in json.load(open(path))["annotations"]:
            if ann.get("ignore") is not True:
                cnt[ann["category_id"]] += 1
    return {names[i]: (i, tr[i], te[i]) for i in names}


def cz_classes():
    """Czech class name -> (id, boxes, caption)"""
    import sys
    sys.path.insert(0, os.path.join(DATA, "school-data", "dataset_by_source"))
    root = os.path.join(DATA, "school-data", "dataset_by_source")
    names = [l.strip() for l in open(os.path.join(root, "classes.txt"))]
    counts = Counter()
    for src in sorted(os.listdir(root)):
        lp = os.path.join(root, src, "labels")
        if not os.path.isdir(lp):
            continue
        for fn in os.listdir(lp):
            for line in open(os.path.join(lp, fn)):
                p = line.split()
                if len(p) >= 5:
                    counts[int(p[0])] += 1
    out = {}
    for i, n in enumerate(names):
        b = base_id(n)
        out[n] = (i, counts[i], INFORMAL.get(b) or CZ_CAPTIONS.get(b, ""))
    return out


CZ_CAPTIONS = {}  # filled from cz_names.json when present


def main():
    global CZ_CAPTIONS
    p = os.path.join(HERE, "cz_sign_names.json")
    if os.path.exists(p):
        CZ_CAPTIONS = json.load(open(p, encoding="utf-8"))

    dfg, cz = dfg_classes(), cz_classes()
    cz_by_base = {}
    for n in cz:
        cz_by_base.setdefault(base_id(n), []).append(n)

    # ---- sanity check of the curated table -------------------------------
    unknown = sorted({c for _, (_, cs, _) in MAP.items()
                      for c in cs if c not in cz_by_base})
    if unknown:
        raise SystemExit("crosswalk mentions unknown Czech classes: %s" % unknown)
    missing = sorted(set(dfg) - set(MAP))
    if missing:
        raise SystemExit("DFG classes missing from the crosswalk: %s" % missing)

    names = json.load(open(os.path.join(HERE, "dfg_sign_names.json"), encoding="utf-8"))

    # ---- per-DFG-class table --------------------------------------------
    with open(os.path.join(HERE, "class_mapping.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["dfg_id", "dfg_class", "family", "dfg_name", "tier",
                    "merge_into", "nearest_cz", "dfg_train", "dfg_test", "note"])
        for name, (i, tr, te) in sorted(dfg.items(), key=lambda kv: kv[1][0]):
            tier, refs, note = MAP[name]
            cs = sorted({x for r in refs for x in cz_by_base[r]}, key=lambda n: cz[n][0])
            merge = " ".join(cs) if tier in MERGE_TIERS else ""
            near = " ".join(cs) if tier == "partial" else ""
            w.writerow([i, name, name.split("-")[0], names.get(name, {}).get("sl", ""),
                        tier, merge, near, tr, te, note])

    gts = gtsdb_classes()
    unknown = sorted({c for (_, cs, _, _) in GTSDB_MAP.values() for c in cs if c not in cz_by_base})
    if unknown:
        raise SystemExit("gtsdb crosswalk mentions unknown Czech classes: %s" % unknown)
    unknown = sorted({d for (_, _, ds, _) in GTSDB_MAP.values() for d in ds if d not in dfg})
    if unknown:
        raise SystemExit("gtsdb crosswalk mentions unknown DFG classes: %s" % unknown)
    if set(gts) - set(GTSDB_MAP) or set(GTSDB_MAP) - set(gts):
        raise SystemExit("GTSDB_MAP does not cover exactly the classes in GTSDB/classes.txt")
    with open(os.path.join(HERE, "gtsdb_mapping.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["gtsdb_id", "gtsdb_class", "tier", "merge_into", "dfg_classes",
                    "boxes_train", "boxes_val", "boxes_test", "note"])
        for name, (i, tot, sp) in sorted(gts.items(), key=lambda kv: kv[1][0]):
            tier, cs, ds, note = GTSDB_MAP[name]
            c2 = sorted({x for r in cs for x in cz_by_base[r]}, key=lambda n: cz[n][0])
            w.writerow([i, name, tier, " ".join(c2) if tier in MERGE_TIERS else "",
                        " ".join(sorted(ds, key=lambda d: dfg[d][0])), *sp, note])

    # ---- per-Czech-class table ------------------------------------------
    rev, rev_g = {}, {}
    for name, (_, refs, _) in MAP.items():
        for r in refs:
            for c in cz_by_base[r]:
                rev.setdefault(c, []).append((name, MAP[name][0]))
    for name, (_, cs, _, _) in GTSDB_MAP.items():
        for r in cs:
            for c in cz_by_base[r]:
                rev_g.setdefault(c, []).append((name, GTSDB_MAP[name][0]))
    with open(os.path.join(HERE, "cz_mapping.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["cz_id", "cz_class", "cz_name", "cz_boxes", "tier", "dfg_classes",
                    "gtsdb_classes"])
        for n, (i, boxes, label) in sorted(cz.items(), key=lambda kv: kv[1][0]):
            hits = rev.get(n, [])
            tier = min((t for _, t in hits), key=TIERS.index) if hits else "none"
            w.writerow([i, n, label, boxes, tier, " ".join(sorted(d for d, _ in hits)),
                        " ".join(sorted(d for d, _ in rev_g.get(n, [])))])

    # ---- summary --------------------------------------------------------
    L, W = [], []
    for t in TIERS:
        rows = [n for n in dfg if MAP[n][0] == t]
        L.append(f"DFG tier {t:8} {len(rows):4} classes "
                 f"{sum(dfg[n][1] for n in rows):7} train boxes {sum(dfg[n][2] for n in rows):5} test boxes")
    tot_tr = sum(v[1] for v in dfg.values())
    tot_te = sum(v[2] for v in dfg.values())
    L.append(f"DFG total   {len(dfg):4} classes {tot_tr:7} train boxes {tot_te:5} test boxes")
    for kind, tiers in (("strict (same)", ["same"]),
                        ("merged (same+variant)", ["same", "variant"]),
                        ("any counterpart", ["same", "variant", "partial"])):
        sel = [n for n in dfg if MAP[n][0] in tiers]
        tr = sum(dfg[n][1] for n in sel)
        te = sum(dfg[n][2] for n in sel)
        L.append(f"{kind:22} {len(sel):4}/{len(dfg)} classes, "
                 f"DFG test boxes covered {100.0*te/tot_te:5.1f} %, train {100.0*tr/tot_tr:5.1f} %")
    cz_hit = {c for _, (_, refs, _) in MAP.items() for r in refs for c in cz_by_base[r]}
    cz_tot = sum(v[1] for v in cz.values())
    L.append(f"Czech classes with a DFG counterpart: {len(cz_hit)}/{len(cz)}")
    for kind, tiers in (("strict (same)", ["same"]),
                        ("any counterpart", ["same", "variant", "partial"])):
        sel = {c for n, (_, refs, _) in MAP.items() if MAP[n][0] in tiers
               for r in refs for c in cz_by_base[r]}
        hit = sum(cz[c][1] for c in sel)
        L.append(f"  {kind:19} {len(sel):4} CZ classes, Czech boxes covered {100.0*hit/cz_tot:5.1f} %")
    # ---- label space for a combined model / cross-dataset recognition ------
    # tier same/variant  -> DFG boxes are folded into the Czech class label
    # tier partial/none  -> DFG-only label (a Czech neighbour may exist but is
    #                       not safe to merge; kept as nearest_cz for reference)
    merged, only = {}, {}
    for n, (tier, refs, note) in MAP.items():
        pass
    for n, (tier, refs, note) in MAP.items():
        i, tr, te = dfg[n]
        if tier in MERGE_TIERS:
            for r in refs:
                for c in cz_by_base[r]:
                    e = merged.setdefault(c, {"cz_id": cz[c][0], "cz_boxes": cz[c][1],
                                              "cz_name": cz[c][2], "dfg": []})
                    e["dfg"].append(n)
        else:
            only[n] = {"dfg_id": i, "tier": tier, "dfg_train": tr, "dfg_test": te,
                       "nearest_cz": " ".join(sorted({x for r in refs for x in cz_by_base[r]})),
                       "note": note}
    for n, (tier, cs, ds, note) in GTSDB_MAP.items():
        i, tot, sp = gts[n]
        if tier in MERGE_TIERS:
            for r in cs:
                for c in cz_by_base[r]:
                    merged.setdefault(c, {"cz_id": cz[c][0], "cz_boxes": cz[c][1],
                                          "cz_name": cz[c][2], "dfg": []})["gtsdb"] = n
        else:
            only["GTSDB:" + n] = {"gtsdb_id": i, "tier": tier, "gtsdb_boxes": tot,
                                  "nearest_cz": " ".join(cs), "note": note}
    merged = dict(sorted(merged.items(), key=lambda kv: -kv[1]["cz_boxes"]))
    only = dict(sorted(only.items(), key=lambda kv: -kv[1].get("dfg_test", 0)))
    n_all = sum(1 for v in merged.values() if v.get("gtsdb") and v["dfg"])
    n_cz_dfg = sum(1 for v in merged.values() if v["dfg"] and not v.get("gtsdb"))
    n_cz_gts = sum(1 for v in merged.values() if v.get("gtsdb") and not v["dfg"])
    n_cz_only = sum(1 for v in merged.values() if not v.get("gtsdb") and not v["dfg"])
    json.dump({
        "note": "union label space: 'merged' keys are Czech class ids (canonical) that the "
                "listed DFG classes fold into; 'dfg_only' keys are DFG-only classes that have "
                "no Czech counterpart and can only be learned from DFG",
        "merge_tiers": MERGE_TIERS,
        "merged": merged, "other_only": only,
        "n_merged": len(merged), "n_dataset_only": len(only),
        "n_total": len(merged) + len(only),
        "n_in_all_three": n_all, "n_cz_and_dfg": n_cz_dfg,
        "n_cz_and_gtsdb": n_cz_gts, "n_cz_only": n_cz_only,
    }, open(os.path.join(HERE, "label_space.json"), "w", encoding="utf-8"),
        ensure_ascii=False, indent=1)
    L.append(f"label_space.json: {len(merged)} merged labels + {len(only)} dataset-only labels "
             f"= {len(merged)+len(only)} union labels")
    L.append(f"  in all three datasets {n_all:4} | CZ+DFG only {n_cz_dfg:4} | "
             f"CZ+GTSDB only {n_cz_gts:4} | CZ only {n_cz_only:4}")

    for t in TIERS:
        rows = [n for n in gts if GTSDB_MAP[n][0] == t]
        L.append(f"GTSDB tier {t:8} {len(rows):4} classes "
                 f"{sum(gts[n][1] for n in rows):7} boxes")
    L.append(f"GTSDB total   {len(gts):4} classes {sum(v[1] for v in gts.values()):7} boxes "
             f"(train {sum(v[2][0] for v in gts.values())} val {sum(v[2][1] for v in gts.values())} "
             f"test {sum(v[2][2] for v in gts.values())})")
    sel = [n for n in gts if GTSDB_MAP[n][0] in MERGE_TIERS]
    L.append(f"GTSDB classes folded into a Czech label: {len(sel)}/{len(gts)} "
             f"({100.0*sum(gts[n][1] for n in sel)/sum(v[1] for v in gts.values()):.1f} % of boxes)")
    cz_g = {c for _, cs, _, _ in GTSDB_MAP.values() for r in cs for c in cz_by_base[r]}
    gcz = sum(cz[c][1] for c in cz_g)
    L.append(f"Czech classes with a GTSDB counterpart: {len(cz_g)}/{len(cz)} "
             f"({100.0*gcz/cz_tot:.1f} % of Czech boxes)")

    # the common evaluation space: labels that exist in every dataset
    L.append("")
    L.append("Common evaluation space (tier same+variant, labels covered by all three):")
    L.append("  labels                        DFG test boxes   GTSDB boxes   Czech boxes")
    for tag, keep in (("all three datasets", lambda v: v["dfg"] and v.get("gtsdb")),
                      ("Czech + DFG", lambda v: bool(v["dfg"])),
                      ("Czech + GTSDB", lambda v: bool(v.get("gtsdb")))):
        lab = [k for k, v in merged.items() if keep(v)]
        # count each DFG / GTSDB class once even when it folds into several Czech labels
        dn = {n for k in lab for n in merged[k]["dfg"]}
        d = sum(dfg[n][2] for n in dn)
        g = sum(gts[n][1] for k in lab if (n := merged[k].get("gtsdb")))
        z = sum(cz[k][1] for k in lab)
        L.append(f"  {tag:26} {len(lab):6} {d:14} {g:12} {z:12}")

    unmapped_cz = sorted((cz[n][0], n, cz[n][1]) for n in cz if n not in cz_hit)
    W.append("# Czech classes with no DFG counterpart (%d), by box count:" % len(unmapped_cz))
    for i, n, b in sorted(unmapped_cz, key=lambda x: -x[2])[:40]:
        W.append(f"  {i:3} {n:22} {b:6}  {cz[n][2]}")

    open(os.path.join(HERE, "summary.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n\n" + "\n".join(W) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
