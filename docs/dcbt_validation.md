# Validating the brain SAE on Dell Children's (DCBT)

Methods and how to run them. Results stay on TACC; only the aggregate export may leave it.

## Question

Does the Virchow2 brain SAE (x32, k=30, seeds 42/43/44; trained on TCGA-GBM/LGG and CCDI-MCI, never on
DCBT) fit our own pediatric slides, and do its concepts separate the DCBT classes the way the
pathology says they should?

1. **Fit (gate G2).** Explained variance and reconstruction cosine on DCBT tiles, overall and per
   class, against the held-out test value (EV 0.852 for Virchow2 x32). Far lower means the concepts
   describe DCBT poorly and everything below should be read with that in mind.
2. **Tumour vs non-neoplastic.** The 44 or so non-neoplastic DCBT slides are a same-site control
   group, so a difference cannot come from scanner or site (the problem with the GBM/LGG/CCDI probe).
3. **Class contrasts.** Each class vs the other tumours (`dx:` contrasts) and chosen pairs
   (`PAIRS`). The default pair is Ependymoma vs High-grade, the confusion that RQ4 says a
   cellular-density concept may drive. Add Dr. Krishnan's subtype pairs here when his list arrives.
4. **Named concepts.** The concepts Dr. Krishnan read on 2026-12-09 (`WATCH`) should land where the
   pathology says: Rosenthal fibres in pilocytic astrocytoma, delicate capillaries in LGG/glioneuronal
   tumours, and gel foam anywhere (an artifact). Their per-class prevalence is in `class_prevalence.csv`.
5. **Classifier (gate G3).** Patient-grouped 5-fold logistic regression on concept prevalence vs the
   mean class token.

## Data

- DCBT H&E, manifest v1.0.6 (`pbt/internal/dcbt/manifests_he/v1.0.6/wsi_manifest.csv` on Corral),
  IRB STUDY00007710. Only group G-828251 may read it, so keep every output private.
- Features: TRIDENT Virchow2 at 20x, 256 px (`.../contours_hest_0.5_holes/20x_256px_0px_overlap/features_virchow2`).
  These match the SAE's training tiles (20x, 256 px, TRIDENT Virchow2 CLS). Check that this is the
  case before running: a 10x or 512 px job would not match.
- Dropped by default: `WSI_000170` (a byte-identical copy of `WSI_000024`) and `WSI_000187` (the retired
  10x duplicate). Statistics run on patients (`code`), so repeat slides count once.

## Pipeline

| Step | What | Code | Where |
|---|---|---|---|
| 0 | Manifest: `project` = Classification, `group` = control if non-neoplastic, `patient` = code | `scripts/make_dcbt_manifest.py` | login node |
| 1 | TRIDENT Virchow2 features -> per-slide class tokens (all tiles, no cap) | `scripts/import_trident.py` | `dcbt-import`, CPU |
| 2 | SAE codes per tile, summarised per slide, plus SAE fit | `scripts/slide_concepts.py` | `dcbt-concepts`, GPU |
| 3 | Associations, permutation null, bootstrap CIs, seed concordance, classifiers | `scripts/concept_labels.py --min-class 10 --seed-margin 0.1` | `dcbt-labels`, CPU |
| 4 | Aggregate-only export, pair contrasts, per-class prevalence of watched concepts, leak check | `scripts/dcbt_report.py` | `dcbt-report`, CPU |
| 5 | Top tiles of the exported concepts (PRIVATE) | `scripts/dcbt_top_tiles.py` | `dcbt-tiles`, GPU |

The thresholds are as declared for DBTA (docs/dbta_tumour_vs_control.md): hit = q < 0.01,
AUC ≥ 0.80 or ≤ 0.20, the matched concept in every other seed at AUC ≥ 0.60 (or ≤ 0.40; `--seed-margin 0.1`; a bare same-side-of-0.5 rule let seed AUCs of 0.49 pass), hits at least 10x the permutation null.
With roughly 280 slides, and classes of 12 to 100 patients, the CIs will be wide. Report n with every number.

## Known data issues (first local run, 2026-12-20)

- 21 slides with 20x / 0.293 µm/px metadata were tiled by TRIDENT as native 5x (64 px level-0 tiles, ~19 µm), giving 58% of all tiles and EV ≈ −0.05. Rerun TRIDENT for them; until then use the run without them.
- 186 slides are 10x scans (0.586 µm/px) tiled as 20x, i.e. upsampled 2x: blurrier than the SAE's training tiles.

## What may leave TACC

`$DCBT_OUT/dcbt_export.tgz` holds only numbers per concept and per class: no slide ids, no patient
codes and no images. Classes with fewer than 5 patients are left out of the per-class tables.
`dcbt_report.py` scans every file it writes for any slide id or patient code in the manifest, and
deletes the export if it finds one. Everything else stays where it is: the manifest,
`slide_concepts_*.npz`, `labels_*/` and `top_tiles_*/` (tile grids of patient tissue). Copy those to
`pbt/internal/dcbt/` on Corral if you want to keep them.

## Running it on Vista

```bash
umask 077                                   # DCBT outputs: readable only by you
# tacc.env: ALLOCATION, SYSTEM=vista, DCBT_TRIDENT, DCBT_SLIDES, DCBT_OUT, SAE_DIR (if the SAEs are in
# another user's $WORK), MATCHES_DIR (that user's compare/sae_brain), PAIRS, WATCH
python scripts/make_dcbt_manifest.py --release <Corral>/manifests_he/v1.0.6/wsi_manifest.csv --list
python scripts/make_dcbt_manifest.py --release <Corral>/manifests_he/v1.0.6/wsi_manifest.csv --out $DCBT_OUT/manifest.csv
bash slurm/submit.sh dcbt                   # import -> concepts -> labels -> report -> tiles, chained
# or one stage at a time: dcbt-import | dcbt-concepts | dcbt-labels | dcbt-report | dcbt-tiles
```

Check after it finishes: the import log shows how many slides had features and how many were
skipped. `export/fit.json` has the EV (G2). `export/labels/summary.json` lists the hits per contrast
against the shuffled-label null. Look at `top_tiles_*/index.html` on Vista.

## Tested

Tested on synthetic data: 38 fake DCBT slides as tiled TIFFs, with TRIDENT-format h5 files built
from a small SAE's decoder. One concept was planted in Ependymoma and one in the non-neoplastic slides.
The planted concepts came out as the top concepts of their contrasts and in `class_prevalence.csv`.
Their top tiles came only from the planted class. The leak check deleted an export into which a
patient code had been injected. Not yet run on the real DCBT slides or on TACC.
