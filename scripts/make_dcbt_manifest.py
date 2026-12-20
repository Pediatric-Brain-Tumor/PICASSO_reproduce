"""Manifest of the Dell Children's Brain Tumor (DCBT) H&E slides for the SAE validation
(docs/dcbt_validation.md).

Reads the DCBT release manifest (``manifests_he/<version>/wsi_manifest.csv`` on Corral) and writes one
row per slide in the form scripts/import_trident.py and scripts/concept_labels.py expect:

  slide_id   the TRIDENT .h5 name (``--id-col``, default the first of wsi_id / slide_id found)
  project    the slide's class (``--label-col``; default Classification, or classification_4 from
             release v1.3.0 on, where Classification was split into classification_4 / _10)
  group      "control" where the class matches --control-pattern (non-neoplastic), else "tumour"
  patient    patient code (``--patient-col``, default code), so every patient counts once
  subtype    finer label (``--subtype-col``, default tumor_subtype) when present, for pair contrasts

Slides listed in --exclude are dropped (defaults: WSI_000170, a byte-identical copy of WSI_000024, and
WSI_000187, the retired 10x duplicate of WSI_000188; see the v1.0.5 release notes). Rows with no
class are dropped and reported.

    python scripts/make_dcbt_manifest.py --release <...>/manifests_he/v1.0.6/wsi_manifest.csv --list
    python scripts/make_dcbt_manifest.py --release <...>/wsi_manifest.csv --out $DCBT_OUT/manifest.csv

--list prints the columns and class counts and writes nothing: check it before trusting the
control/tumour split. The output holds slide ids and patient codes: keep it on TACC.
"""
import argparse, collections, pathlib, re, sys

import polars as pl

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--release", required=True, type=pathlib.Path, help="DCBT wsi_manifest.csv")
p.add_argument("--out", type=pathlib.Path)
p.add_argument("--list", action="store_true", help="print columns and class counts only")
p.add_argument("--id-col", default=None)
p.add_argument("--label-col", default=None, help="default: Classification, else classification_4")
p.add_argument("--patient-col", default="code")
p.add_argument("--subtype-col", default="tumor_subtype")
p.add_argument("--control-pattern", default=r"non[- ]?neoplastic|normal|non[- ]?tumou?r|control")
p.add_argument("--exclude", default="WSI_000170,WSI_000187", help="comma-separated slide ids to drop")
a = p.parse_args()

man = pl.read_csv(a.release, infer_schema_length=0)
cols = man.columns
id_col = a.id_col or next((c for c in ("wsi_id", "slide_id") if c in cols), None)
a.label_col = a.label_col or next((c for c in ("Classification", "classification_4") if c in cols), None)
missing = [n for n, c in (("--id-col", id_col), ("--label-col", a.label_col)) if c is None or c not in cols]
if missing:
    sys.exit(f"{a.release}: set {', '.join(missing)}; columns are {cols}")
if a.list:
    print("columns:", ", ".join(cols))
    for c in dict.fromkeys([a.label_col, a.subtype_col, "classification_10"]):
        if c in cols:
            print(f"\n{c}:")
            for v, n in collections.Counter(man[c].fill_null("<empty>")).most_common():
                ctrl = " (control)" if re.search(a.control_pattern, v, re.I) else ""
                print(f"  {n:5d}  {v}{ctrl}")
    if a.patient_col not in cols:
        print(f"\nno {a.patient_col!r} column: every slide will be its own patient (use --patient-col)")
    sys.exit(0)
if not a.out:
    sys.exit("give --out (or --list)")

drop = set(filter(None, a.exclude.split(",")))
rows, no_label, excluded = [], 0, 0
for r in man.iter_rows(named=True):
    sid, lab = (r[id_col] or "").strip(), (r[a.label_col] or "").strip()
    if not sid:
        continue
    if sid in drop:
        excluded += 1
        continue
    if "modality" in r and (r["modality"] or "").strip().upper() not in ("", "HE", "H&E"):
        continue                                    # IHC rows of a combined release manifest
    if not lab:
        no_label += 1
        continue
    rows.append({"slide_id": sid, "project": lab,
                 "group": "control" if re.search(a.control_pattern, lab, re.I) else "tumour",
                 "patient": (r.get(a.patient_col) or "").strip() or sid,
                 "subtype": (r.get(a.subtype_col) or "").strip()})
if len({r["slide_id"] for r in rows}) != len(rows):
    sys.exit("slide ids are not unique in the release manifest")
out = pl.DataFrame(rows)
a.out.parent.mkdir(parents=True, exist_ok=True)
out.write_csv(a.out)
g = collections.Counter(out["group"])
print(f"{len(out)} slides ({g['tumour']} tumour, {g['control']} control), {out['patient'].n_unique()} patients; "
      f"{excluded} excluded, {no_label} without a class -> {a.out}")
for v, n in collections.Counter(out["project"]).most_common():
    print(f"  {n:5d}  {v}")
