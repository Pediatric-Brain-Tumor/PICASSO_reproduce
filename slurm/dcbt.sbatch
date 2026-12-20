#!/bin/bash
#SBATCH -J picasso-dcbt
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -o slurm_logs/%x-%j.out
# DCBT (Dell Children's) SAE validation (docs/dcbt_validation.md). One stage per job:
#   import    TRIDENT Virchow2 features -> per-slide class tokens (CPU)
#   concepts  per-slide concept summaries and SAE fit for the SAEs in SAES (GPU)
#   labels    tumour (vs non-neoplastic) and per-class statistics, seed concordance, classifiers (CPU)
#   report    aggregate-only export (numbers, no ids, no images) to $DCBT_OUT/export (CPU)
#   tiles     top tiles of the exported concepts, PRIVATE, to $DCBT_OUT/top_tiles (GPU)
# Submit with slurm/submit.sh dcbt-<stage> (or dcbt for all five in a chain). Settings (tacc.env):
#   DCBT_TRIDENT   DCBT TRIDENT folder .../20x_256px_0px_overlap with features_virchow2/
#   DCBT_SLIDES    DCBT raw_he/ (.svs), for the tiles stage
#   DCBT_OUT       outputs (default $SCRATCH/picasso/dcbt; keep it private to you or G-828251)
#   DCBT_MANIFEST  default $DCBT_OUT/manifest.csv, from scripts/make_dcbt_manifest.py
#   SAE_DIR        trained SAEs (default $OUTPUT_ROOT/sae); SAES run names, the first is analysed
#   MATCHES_DIR    the comparison job's matches_*.parquet (default $OUTPUT_ROOT/compare/sae_brain)
#   PAIRS          ';'-separated A::B pair contrasts; WATCH comma-separated concept ids; LABEL_ARGS
set -euo pipefail
source slurm/common.sh
umask 007   # DCBT: nothing world-readable
STAGE=${1:?stage: import | concepts | labels | report | tiles}
DCBT_OUT=${DCBT_OUT:-$SCRATCH/picasso/dcbt}
MANIFEST=${DCBT_MANIFEST:-$DCBT_OUT/manifest.csv}
SAE_DIR=${SAE_DIR:-$OUTPUT_ROOT/sae}
SAES=${SAES:-virchow2_cls_x32_k30_seed42 virchow2_cls_x32_k30_seed43 virchow2_cls_x32_k30_seed44}
read -ra RUNS <<< "$SAES"
[ -f "$MANIFEST" ] || { echo "no manifest $MANIFEST: run scripts/make_dcbt_manifest.py first" >&2; exit 1; }
case "$STAGE" in
  import)
    : "${DCBT_TRIDENT:?set DCBT_TRIDENT to the DCBT .../20x_256px_0px_overlap folder}"
    python scripts/import_trident.py --coords-dir "$DCBT_TRIDENT" --manifest "$MANIFEST" --encoders virchow2 \
      --data-root "$DCBT_OUT/data" ${DCBT_SLIDES:+--slides-dir "$DCBT_SLIDES"} --workers "${SLURM_CPUS_ON_NODE:-16}" ;;
  concepts)
    ARGS=()
    for r in "${RUNS[@]}"; do ARGS+=(--sae "$SAE_DIR/$r/sae.pt"); done
    python scripts/slide_concepts.py --manifest "$MANIFEST" --embeddings-dir "$DCBT_OUT/data/embeddings/virchow2" \
      "${ARGS[@]}" --out-dir "$DCBT_OUT" ;;
  labels)
    M=${MATCHES_DIR:-$OUTPUT_ROOT/compare/sae_brain}
    ARGS=()
    for r in "${RUNS[@]:1}"; do
      mf="$M/matches_${RUNS[0]}__$r.parquet"
      if [ -f "$DCBT_OUT/slide_concepts_$r.npz" ] && [ -f "$mf" ]; then
        ARGS+=(--other "$DCBT_OUT/slide_concepts_$r.npz" --matches "$mf")
      else
        echo "no seed concordance with $r (missing slide_concepts_$r.npz or $mf)" >&2
      fi
    done
    python scripts/concept_labels.py --manifest "$MANIFEST" --slide-concepts "$DCBT_OUT/slide_concepts_${RUNS[0]}.npz" \
      "${ARGS[@]}" --out-dir "$DCBT_OUT/labels_${RUNS[0]}" ${LABEL_ARGS:---min-class 10 --seed-margin 0.1} ;;
  report)
    ARGS=()
    IFS=';' read -ra PL <<< "${PAIRS:-}"
    for pr in "${PL[@]}"; do [ -n "$pr" ] && ARGS+=(--pair "$pr"); done
    python scripts/dcbt_report.py --manifest "$MANIFEST" --slide-concepts "$DCBT_OUT/slide_concepts_${RUNS[0]}.npz" \
      --labels-dir "$DCBT_OUT/labels_${RUNS[0]}" --watch "${WATCH:-}" "${ARGS[@]}" --out-dir "$DCBT_OUT/export"
    tar czf "$DCBT_OUT/dcbt_export.tgz" -C "$DCBT_OUT" export
    echo "aggregate export: $DCBT_OUT/dcbt_export.tgz" ;;
  tiles)
    python scripts/dcbt_top_tiles.py --data-root "$DCBT_OUT/data" --manifest "$MANIFEST" \
      --sae "$SAE_DIR/${RUNS[0]}/sae.pt" --concepts "$DCBT_OUT/export/tile_concepts.txt" \
      --out "$DCBT_OUT/top_tiles_${RUNS[0]}" --workers "${SLURM_CPUS_ON_NODE:-8}" ;;
  *) echo "unknown stage $STAGE" >&2; exit 1 ;;
esac
