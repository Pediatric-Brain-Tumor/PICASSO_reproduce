"""Aggregate-only export of the DCBT SAE validation (docs/dcbt_validation.md, step 5).

Reads the private outputs on TACC (manifest, slide_concepts_<sae>.npz, labels_<sae>/) and writes to
--out-dir only numbers that hold no slide id, patient code or tissue image:

  fit.json                   SAE fit on DCBT (explained variance, cosine; gate G2), slides and patients
                             per class, the run's settings
  class_prevalence.csv       for every --watch concept and the top concepts of every contrast: mean
                             concept prevalence per class (share of a slide's tiles where it fires) and
                             the number of slides where it fires; classes with < --min-cell patients left out
  pair_<A>__vs__<B>.csv      pair contrasts (--pair A::B, a class or subtype name each): patient-level
                             AUC, Mann-Whitney p, Benjamini-Hochberg q over the concepts tested
  labels/                    concept_labels.py's summary.json, classifier.csv and the top --keep rows of
                             every associations_*.csv
  tile_concepts.txt          concept ids for scripts/dcbt_top_tiles.py (stays useful on TACC only)

Before it finishes it scans every file it wrote for any slide id or patient code of the manifest and
deletes the export if one is found.

    python scripts/dcbt_report.py --manifest $DCBT_OUT/manifest.csv \\
        --slide-concepts $DCBT_OUT/slide_concepts_virchow2_cls_x32_k30_seed42.npz \\
        --labels-dir $DCBT_OUT/labels_virchow2_cls_x32_k30_seed42 \\
        --pair "Ependymoma::High-grade CNS tumor" --watch 13855,1794 --out-dir $DCBT_OUT/export
"""
import argparse, json, pathlib, re, shutil, sys

import numpy as np
import polars as pl
from scipy import stats

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--manifest", required=True, type=pathlib.Path)
p.add_argument("--slide-concepts", required=True, type=pathlib.Path)
p.add_argument("--labels-dir", type=pathlib.Path, default=None)
p.add_argument("--summary", type=pathlib.Path, default=None, help="slide_concepts_summary.json (default: next to the npz)")
p.add_argument("--pair", action="append", default=[], help="A::B, class (project) or subtype names")
p.add_argument("--watch", default="", help="comma-separated concept ids to report in every class")
p.add_argument("--top", type=int, default=10, help="top concepts per contrast added to class_prevalence and tile_concepts")
p.add_argument("--keep", type=int, default=100, help="rows of each associations / pair CSV exported")
p.add_argument("--min-slides", type=int, default=5)
p.add_argument("--min-cell", type=int, default=5, help="classes with fewer patients are not reported per class")
p.add_argument("--out-dir", required=True, type=pathlib.Path)
a = p.parse_args()

man = pl.read_csv(a.manifest, infer_schema_length=0)
info = {r["slide_id"]: r for r in man.iter_rows(named=True)}
z = np.load(a.slide_concepts)
ids = [str(s) for s in z["slide_ids"]]
keep = np.array([s in info and int(n) > 0 for s, n in zip(ids, z["n_tiles"])])
ids = [s for s, k in zip(ids, keep) if k]
P = z["prevalence"][keep].astype(np.float32)
cls = np.array([info[s]["project"] for s in ids])
sub = np.array([info[s].get("subtype") or "" for s in ids])
pat = np.array([info[s]["patient"] or s for s in ids])
n_t = z["n_tiles"][keep]
if a.out_dir.exists():
    shutil.rmtree(a.out_dir)
a.out_dir.mkdir(parents=True)

# --- fit ------------------------------------------------------------------------------------------
sse, ssx, sx = z["sse"][keep], z["ssx"][keep], z["sx"][keep]
N = n_t.sum()
ev = float(1 - sse.sum() / (ssx.sum() - (sx.sum(0) ** 2).sum() / N))
by_class = {}
for c in np.unique(cls):
    m = cls == c
    sst_c = ssx[m].sum() - (sx[m].sum(0) ** 2).sum() / n_t[m].sum()
    by_class[c] = {"slides": int(m.sum()), "patients": int(len(np.unique(pat[m]))), "tiles": int(n_t[m].sum()),
                   "explained_variance": float(1 - sse[m].sum() / sst_c),
                   "cos_mean": float((z["cos_mean"][keep][m] * n_t[m]).sum() / n_t[m].sum())}
summ_path = a.summary or a.slide_concepts.with_name("slide_concepts_summary.json")
fit = {"sae": pathlib.Path(str(z["sae"])).parent.name, "slides": len(ids), "patients": int(len(np.unique(pat))),
       "tiles": int(N), "tiles_per_slide_median": float(np.median(n_t)), "explained_variance": ev,
       "cos_mean": float((z["cos_mean"][keep] * n_t).sum() / N), "concepts": int(P.shape[1]),
       "concepts_active_on_dcbt": int((P > 0).any(0).sum()),
       "by_class": {c: v for c, v in by_class.items() if v["patients"] >= a.min_cell},
       "classes_below_min_cell": int(sum(v["patients"] < a.min_cell for v in by_class.values()))}
if summ_path.exists():
    fit["slide_concepts_summary"] = json.loads(summ_path.read_text()).get("saes", {})
    for v in fit["slide_concepts_summary"].values():
        v.pop("path", None)
(a.out_dir / "fit.json").write_text(json.dumps(fit, indent=2) + "\n")
print(f"{fit['sae']}: EV {ev:.3f} over {N:,} tiles of {len(ids)} slides")


# --- pair contrasts ---------------------------------------------------------------------------------
def by_patient(M, pt):
    up, inv = np.unique(pt, return_inverse=True)
    out = np.zeros((len(up), M.shape[1]))
    np.add.at(out, inv, M)
    return out / np.bincount(inv)[:, None]


def bh(pv):
    o = np.argsort(pv)
    q = np.minimum.accumulate((pv[o] * len(pv) / np.arange(1, len(pv) + 1))[::-1])[::-1]
    out = np.empty(len(pv))
    out[o] = np.minimum(q, 1)
    return out


def select(name):
    for arr in (cls, sub):
        if (arr == name).any():
            return arr == name
    sys.exit(f"--pair: {name!r} is neither a class nor a subtype; classes {sorted(set(cls))}, subtypes {sorted(set(sub) - {''})}")


tops = {}
for spec in a.pair:
    A, _, B = spec.partition("::")
    if not B:
        sys.exit(f"--pair {spec!r}: write A::B")
    ma, mb = select(A), select(B)
    both = ma & mb
    ma, mb = ma & ~both, mb & ~both
    ua, ub = len(np.unique(pat[ma])), len(np.unique(pat[mb]))
    if min(ua, ub) < a.min_cell:
        print(f"pair {spec}: {ua} vs {ub} patients, below --min-cell {a.min_cell}: skipped")
        continue
    tested = np.flatnonzero((P[ma | mb] > 0).sum(0) >= a.min_slides)
    Xa, Xb = by_patient(P[ma][:, tested], pat[ma]), by_patient(P[mb][:, tested], pat[mb])
    res = stats.mannwhitneyu(Xa, Xb, axis=0, alternative="two-sided")
    auc = res.statistic / (len(Xa) * len(Xb))
    q = bh(res.pvalue)
    o = np.argsort(-np.abs(auc - 0.5))[:a.keep]
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{A}__vs__{B}")
    pl.DataFrame({"concept": tested[o], "auc": auc[o], "p": res.pvalue[o], "q": q[o],
                  "prevalence_a_mean": Xa[:, o].mean(0), "prevalence_b_mean": Xb[:, o].mean(0)}
                 ).write_csv(a.out_dir / f"pair_{safe}.csv")
    tops[f"pair:{spec}"] = tested[o[:a.top]].tolist()
    print(f"pair {spec}: {ua} vs {ub} patients, {len(tested):,} concepts tested, "
          f"{int((q < 0.05).sum())} at q < 0.05, best AUC {auc[o[0]]:.3f}")

# --- concept_labels outputs ---------------------------------------------------------------------------
if a.labels_dir and a.labels_dir.exists():
    ld = a.out_dir / "labels"
    ld.mkdir()
    for f in ("summary.json", "classifier.csv"):
        if (a.labels_dir / f).exists():
            shutil.copy(a.labels_dir / f, ld / f)
    for f in sorted(a.labels_dir.glob("associations_*.csv")):
        t = pl.read_csv(f)
        t.head(a.keep).write_csv(ld / f.name)
        tops[f.stem.removeprefix("associations_")] = t["concept"].head(a.top).to_list()

# --- per-class prevalence of watched and top concepts -------------------------------------------------
watch = [int(c) for c in a.watch.split(",") if c.strip()]
concepts = list(dict.fromkeys(watch + [c for v in tops.values() for c in v]))
concepts = [c for c in concepts if 0 <= c < P.shape[1]]
rows = []
for c in concepts:
    r = {"concept": c, "watched": c in watch, "tops": ";".join(k for k, v in tops.items() if c in v)}
    for k, v in by_class.items():
        if v["patients"] >= a.min_cell:
            m = cls == k
            r[f"prev:{k}"] = float(P[m, c].mean())
            r[f"slides_on:{k}"] = int((P[m, c] > 0).sum())
    rows.append(r)
if rows:
    pl.DataFrame(rows).write_csv(a.out_dir / "class_prevalence.csv")
(a.out_dir / "tile_concepts.txt").write_text("".join(f"{c}\n" for c in concepts))

# --- leak check -----------------------------------------------------------------------------------------
secrets = {s for s in ids} | {q for q in pat if q}
secrets = {s for s in secrets if len(s) >= 4}
pattern = re.compile("|".join(re.escape(s) for s in sorted(secrets, key=len, reverse=True)))
for f in a.out_dir.rglob("*"):
    if f.is_file() and (m := pattern.search(f.read_text(errors="ignore"))):
        shutil.rmtree(a.out_dir)
        sys.exit(f"{f.name} contains an identifier ({m.group(0)[:3]}...): export deleted, nothing written")
print(f"wrote {a.out_dir}: no slide id or patient code found in it. "
      f"Share only this folder: tar czf dcbt_export.tgz -C {a.out_dir.parent} {a.out_dir.name}")
