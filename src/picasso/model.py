"""TopK sparse autoencoder (PICASSO recipe) with optional Matryoshka nested-prefix decoding.

Adapted from the Mind-the-Tail reference implementation. Plain TopK (what PICASSO /
SAELens trains) is ``decode(f)`` with ``prefixes=None``; Matryoshka is opt-in via
``prefixes``. Checkpoints are a one-line JSON header followed by a ``torch.save``'d
state dict (``W_enc, b_enc, W_dec, b_dec``).
"""

from __future__ import annotations

import dataclasses
import io
import json
import pathlib

import torch


@dataclasses.dataclass(frozen=True)
class SAEConfig:
    d_model: int = 1280          # Virchow2 CLS token
    d_sae: int = 40_960          # expansion 32
    top_k: int = 30
    aux_k: int = 640             # SAELens default k_aux = d_model // 2
    aux_alpha: float = 1 / 32


class TopKSAE(torch.nn.Module):
    def __init__(self, cfg: SAEConfig):
        super().__init__()
        self.cfg = cfg
        w_dec = torch.nn.init.kaiming_uniform_(torch.empty(cfg.d_sae, cfg.d_model))
        self.W_dec = torch.nn.Parameter(w_dec)
        self.b_dec = torch.nn.Parameter(torch.zeros(cfg.d_model))
        self.normalize_decoder()
        self.W_enc = torch.nn.Parameter(self.W_dec.data.T.clone())
        self.b_enc = torch.nn.Parameter(torch.zeros(cfg.d_sae))

    def pre_activation(self, x: torch.Tensor) -> torch.Tensor:
        # SAELens-style: subtract the decoder bias before encoding.
        return (x - self.b_dec) @ self.W_enc + self.b_enc

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pre_activation(x)
        values, idx = h.topk(self.cfg.top_k, dim=-1, sorted=False)
        return torch.zeros_like(h).scatter(-1, idx, values)

    def decode(self, f: torch.Tensor, prefixes: torch.Tensor | None = None) -> torch.Tensor:
        """Reconstructions using latents ``[0, p)`` for each prefix length ``p``.

        Returns ``[batch, n_prefixes, d_model]``; with ``prefixes=None`` a single
        full-dictionary reconstruction (plain TopK SAE).
        """
        if prefixes is None:
            return (f @ self.W_dec + self.b_dec)[:, None, :]
        bounds = [0, *prefixes.tolist()]
        blocks = [f[:, a:b] @ self.W_dec[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
        blocks[0] = blocks[0] + self.b_dec
        return torch.cumsum(torch.stack(blocks, dim=1), dim=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.encode(x)
        return f, self.decode(f)[:, -1]

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.W_dec.data /= self.W_dec.data.norm(dim=1, keepdim=True)

    @torch.no_grad()
    def remove_parallel_grads(self) -> None:
        """Drop the gradient component along each unit-norm decoder row."""
        if self.W_dec.grad is None:
            return
        parallel = (self.W_dec.grad * self.W_dec.data).sum(dim=1, keepdim=True)
        self.W_dec.grad -= parallel * self.W_dec.data


def dump(path: pathlib.Path, sae: TopKSAE, extra: dict | None = None) -> None:
    cfg = sae.cfg
    header = {
        "schema": 5,
        "cfg": {
            "d_model": cfg.d_model,
            "d_sae": cfg.d_sae,
            "activation": {
                "cls": "TopK",
                "params": {
                    "top_k": cfg.top_k,
                    "aux": {"cls": "AuxK", "params": {"k_aux": cfg.aux_k, "alpha": cfg.aux_alpha}},
                },
            },
        },
        **(extra or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fd:
        fd.write((json.dumps(header) + "\n").encode())
        torch.save(sae.state_dict(), fd)


def export_safetensors(sae: TopKSAE, out_dir: pathlib.Path, extra: dict | None = None) -> None:
    """Release format: ``sae.safetensors`` + ``config.json`` in ``out_dir``."""
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in sae.state_dict().items()}, str(out_dir / "sae.safetensors"))
    cfg = dataclasses.asdict(sae.cfg) | (extra or {})
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")


def require_raw_cls(path: pathlib.Path) -> None:
    """Exit unless the SAE was trained on raw class tokens (field cls, no normalize_input).

    Tools that encode raw CLS features or add decoder directions in raw CLS space would give wrong
    codes and edits for SAEs trained on z-scored inputs or on mean-patch tokens.
    """
    path = pathlib.Path(path)
    if path.is_dir() or path.suffix == ".safetensors":
        cfg_path = (path if path.is_dir() else path.parent) / "config.json"
        header = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    else:
        with open(path, "rb") as fd:
            header = json.loads(fd.readline())
    if header.get("normalize_input"):
        raise SystemExit(f"{path} was trained with normalize_input: this tool takes raw CLS features only")
    if header.get("field", "cls") != "cls":
        raise SystemExit(f"{path} was trained on {header['field']!r} tokens: this tool takes CLS features only")


def load(path: pathlib.Path, device: str = "cpu") -> TopKSAE:
    """Load ``sae.pt`` (training format) or a release directory / ``sae.safetensors``."""
    path = pathlib.Path(path)
    if path.is_dir() or path.suffix == ".safetensors":
        from safetensors.torch import load_file

        d = path if path.is_dir() else path.parent
        raw = json.loads((d / "config.json").read_text())
        names = {f.name for f in dataclasses.fields(SAEConfig)}
        sae = TopKSAE(SAEConfig(**{k: v for k, v in raw.items() if k in names}))
        sae.load_state_dict(load_file(str(d / "sae.safetensors")))
        return sae.to(device).eval()
    with open(path, "rb") as fd:
        header = json.loads(fd.readline())
        state = torch.load(io.BytesIO(fd.read()), map_location=device, weights_only=True)
    params = header["cfg"]["activation"]["params"]
    aux = params.get("aux", {}).get("params", {})
    cfg = SAEConfig(
        d_model=header["cfg"]["d_model"],
        d_sae=header["cfg"]["d_sae"],
        top_k=params["top_k"],
        aux_k=aux.get("k_aux", 640),
        aux_alpha=aux.get("alpha", 1 / 32),
    )
    sae = TopKSAE(cfg)
    sae.load_state_dict(state)
    return sae.to(device).eval()
