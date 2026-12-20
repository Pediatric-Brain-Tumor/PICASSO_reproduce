"""Top-activating DCBT tiles of chosen SAE concepts (docs/dcbt_validation.md, step 6). PRIVATE output.

For every concept in --concepts (one id per line, e.g. the export's tile_concepts.txt), the
--per-concept tiles with the highest activation over all DCBT slides (at most --per-slide per slide)
are read from the slide files and written to --out:

  index.html              one grid per concept, with the classes of its tiles
  grids/<concept>.jpg
  tiles.csv               concept, rank, slide, class, x, y, activation

The grids show patient tissue and tiles.csv names slides: both stay on TACC (view index.html on Vista
or copy it to a machine covered by the IRB). Needs the import with --slides-dir so that
tiles/slides_summary.parquet has each slide's path.

    python scripts/dcbt_top_tiles.py --data-root $DCBT_OUT/data --manifest $DCBT_OUT/manifest.csv \\
        --sae $OUTPUT_ROOT/sae/virchow2_cls_x32_k30_seed42/sae.pt --concepts $DCBT_OUT/export/tile_concepts.txt \\
        --out $DCBT_OUT/top_tiles
"""
import argparse, collections, heapq, html, pathlib, sys

import numpy as np
import polars as pl
import torch
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from concept_tiles import grid                      # noqa: E402
from picasso.emb2img.pairs import TileItems         # noqa: E402
from picasso.model import load                      # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--data-root", required=True, type=pathlib.Path, help="import_trident.py --data-root")
p.add_argument("--manifest", required=True, type=pathlib.Path)
p.add_argument("--sae", required=True, type=pathlib.Path)
p.add_argument("--concepts", required=True, type=pathlib.Path)
p.add_argument("--encoder", default="virchow2")
p.add_argument("--out", required=True, type=pathlib.Path)
p.add_argument("--per-concept", type=int, default=12)
p.add_argument("--per-slide", type=int, default=2)
p.add_argument("--tile-size", type=int, default=192)
p.add_argument("--workers", type=int, default=8)
p.add_argument("--batch", type=int, default=8192)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = p.parse_args()

concepts = [int(l) for l in a.concepts.read_text().split() if l.strip()]
if not concepts:
    sys.exit(f"no concept ids in {a.concepts}")
cls_of = {r["slide_id"]: r["project"] for r in pl.read_csv(a.manifest, infer_schema_length=0).iter_rows(named=True)}
summ = pl.read_parquet(a.data_root / "tiles" / "slides_summary.parquet")
path_of = {s: q for s, q in zip(summ["slide_id"], summ["path"]) if q}
if not path_of:
    sys.exit("slides_summary.parquet has no slide paths: rerun the import with --slides-dir (DCBT_SLIDES)")
sae = load(a.sae, a.device)
target = torch.tensor(concepts, device=a.device)
heaps = {c: [] for c in concepts}                   # min-heaps of (activation, slide, row)
emb = a.data_root / "embeddings" / a.encoder
for j, sid in enumerate(s for s in path_of if s in cls_of):
    x_all = np.load(emb / f"{sid}.cls.npy", mmap_mode="r")
    best = collections.defaultdict(list)            # concept -> [(act, row)] of this slide
    for b in range(0, len(x_all), a.batch):
        x = torch.from_numpy(np.asarray(x_all[b:b + a.batch], np.float32)).to(a.device)
        with torch.no_grad():
            val, idx = sae.pre_activation(x).topk(sae.cfg.top_k, dim=-1)
        hit = torch.isin(idx, target)
        rows, cols = hit.nonzero(as_tuple=True)
        for r, c, v in zip((rows + b).tolist(), idx[hit].tolist(), val[hit].tolist()):
            best[c].append((v, r))
    for c, lst in best.items():
        for v, r in heapq.nlargest(a.per_slide, lst):
            item = (v, sid, r)
            if len(heaps[c]) < a.per_concept:
                heapq.heappush(heaps[c], item)
            elif v > heaps[c][0][0]:
                heapq.heapreplace(heaps[c], item)
    if (j + 1) % 50 == 0:
        print(f"{j + 1} slides", flush=True)

tiles = {s: pl.read_parquet(a.data_root / "tiles" / s / "tiles.parquet") for s in {i[1] for h in heaps.values() for i in h}}
rows, keys = [], []
for c in concepts:
    for rank, (v, sid, r) in enumerate(sorted(heaps[c], reverse=True)):
        t = tiles[sid].row(r, named=True)
        rows.append({"concept": c, "rank": rank, "slide": sid, "class": cls_of[sid], "x": t["x"], "y": t["y"], "activation": v})
        keys.append((path_of[sid], t["x"], t["y"], t["tile_l0"]))
(a.out / "grids").mkdir(parents=True, exist_ok=True)
pl.DataFrame(rows).write_csv(a.out / "tiles.csv")
ims = [None] * len(keys)
loader = torch.utils.data.DataLoader(TileItems(keys, 256, a.tile_size), batch_size=16, num_workers=a.workers)
for batch, ix in loader:
    for im, i in zip(batch.numpy(), ix.tolist()):
        ims[i] = im
parts = ["<html><head><meta charset='utf-8'><title>DCBT top tiles (PRIVATE)</title></head><body>",
         f"<h1>DCBT top tiles: {html.escape(a.sae.parent.name)}</h1><p>Patient tissue: keep on TACC.</p>"]
k = 0
for c in concepts:
    n = len(heaps[c])
    if not n:
        parts.append(f"<h2>concept {c}</h2><p>never in the top k on DCBT</p>")
        continue
    grid(ims[k:k + n], a.tile_size, 6).save(a.out / "grids" / f"{c}.jpg", quality=90)
    classes = collections.Counter(r["class"] for r in rows[k:k + n])
    parts.append(f"<h2>concept {c}</h2><p>{html.escape(', '.join(f'{v} {n_}' for v, n_ in classes.most_common()))}</p>"
                 f"<img src='grids/{c}.jpg'>")
    k += n
(a.out / "index.html").write_text("\n".join(parts) + "</body></html>\n")
print(f"wrote {a.out}/index.html ({len(concepts)} concepts)")
