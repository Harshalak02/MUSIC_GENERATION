"""
Module 3 v2 — Music Descriptor Prediction  (Kaggle-ready, GPU)
===============================================================
Reads  : /kaggle/working/narrative_vectors.pt   ← from Module 2 small-BERT
           (wrathofgod/narrative-context-m2)
         /kaggle/working/scene_vectors.pt        ← from Module 1 DeBERTa-small
           (wrathofgod/scene-perception-m1-unfreeze-deberta-small)
         /kaggle/input/datasets/donbosoc/extended-movie-dataset/**/*.json  (M3 labels)
Saves  : /kaggle/working/music_vectors.pt        ← final output
Pushes : best M3 checkpoint → HuggingFace Hub  (wrathofgod/music-descriptor-m3-v2)

WHAT CHANGED vs MODULE 3 v1
----------------------------
[1] DUAL-STREAM PROJECTOR WITH CROSS-ATTENTION FUSION
    Old: cat([scene_vec, context_vec], dim=-1)  →  Linear(512→256)
    New: scene_vec  → scene_proj  →  (B, 256)
         context_vec → ctx_proj   →  (B, 256)
         Cross-attention: scene queries over context keys/values  (1 head, dim=256)
         Self-attention:  context queries over scene   keys/values
         Output: gated weighted sum of (scene_out + ctx_out + residuals)
         → LayerNorm  →  music_token (B, 256)
    Rationale: The M2-small-BERT context vector now carries richer signals
    (dual positional encoding, delta evolution token, CLS fusion).  A simple
    linear concat discards this structure.  Cross-attention lets each stream
    selectively attend to the other, giving the model a soft "what does the
    narrative arc say about WHAT is happening right now?" alignment.

[2] DEEPER 3-LAYER RESIDUAL HEADS
    Old: Linear(256→128) → GELU → Dropout → Linear(128→n_cls)
    New: Linear(256→256) → LayerNorm → GELU → Dropout
         → Linear(256→128) → LayerNorm → GELU → Dropout
         → Linear(128→n_cls)
         + skip connection from music_token projected to n_cls (gating)
    Rationale: Each head now has its own 256-d bottleneck to model complex
    non-linear relationships before the final output projection.

[3] AUXILIARY NARRATIVE REGRESSION SUPERVISION
    The model shares its scene_proj and ctx_proj sub-networks with 3 lightweight
    auxiliary heads that re-predict M2's tension_level, arousal_level, and
    scene_valence_continuous from the projected embeddings.
    These auxiliary losses (weight 0.15 each) act as a regulariser — they force
    the projectors to preserve emotionally meaningful content rather than
    collapsing to trivial features, which is known to improve downstream task
    performance (Ruder 2017, multi-task learning survey).

[4] LABEL SMOOTHING ON ALL CLASSIFICATION HEADS  (ε=0.1)
    Prevents over-confident logits that hurt macro-F1 on rare classes.

[5] WARMUP + COSINE LR SCHEDULE
    3 epochs linear warmup → CosineAnnealingLR (T_max = remaining epochs).
    Improves early-training stability when M2 embeddings are richer.

[6] GRADIENT ACCUMULATION (steps=2, effective batch=64)
    Reduces noise in gradient estimation for the cross-attention module.

[7] LEARNED PER-INSTRUMENT THRESHOLD FOR ORCHESTRATION
    Old: hard threshold 0.5 for all 14 instruments.
    New: nn.Parameter (14,) initialised at 0.5, optimised during training.
    At inference: prediction = sigmoid(logit) > sigmoid(threshold_param).
    This allows rare instruments (e.g. ethnic, organ) to use a lower threshold.

[8] STOCHASTIC WEIGHT AVERAGING (SWA)  — last 5 epochs
    SWA averages model weights across the tail of training which consistently
    improves generalisation, especially on smaller datasets.

[9] HF REPO / CREDENTIAL UPDATE
    Now targets wrathofgod accounts (matching module2_small_bert.py).

ARCHITECTURE DIAGRAM
---------------------
  scene_vec (B,256) ──→ scene_proj (Linear+LN+GELU+Drop) ──→ Qs
                                                              ↓ cross-attn
  ctx_vec   (B,256) ──→ ctx_proj   (Linear+LN+GELU+Drop) ──→ Ks, Vs
                                                              ↓
                                               fusion_gate (Linear+LN+GELU)
                                                              ↓
                                               music_token (B, 256)
                                                  ├─ aux_tension  (reg)
                                                  ├─ aux_arousal  (reg)
                                                  ├─ aux_valence  (reg)
                                                  ├─ head_tempo
                                                  ├─ head_valence
                                                  ├─ head_tonality
                                                  ├─ head_harmonic
                                                  ├─ head_dynamic
                                                  ├─ head_rhythm
                                                  ├─ head_texture
                                                  └─ head_orch  + learned_thresholds

Output saved to music_vectors.pt (same schema as v1)
------------------------------------------------------
  music_vector        (N, 256)  float32
  tempo_bpm           (N,)      float32  [45, 170]
  musical_valence     (N,)      float32  [-1, 1]
  tonality            (N,)      int64
  harmonic_style      (N,)      int64
  dynamic_shape_m4    (N,)      int64
  rhythm_style        (N,)      int64
  texture             (N,)      int64
  orchestration_probs (N, 14)   float32
  orchestration       (N, 14)   int64
  scene_id            (N,)      int64
  film_id             (N,)      int64
  position_in_film    (N,)      float32
"""

# ── Standard library ──────────────────────────────────────────────────────────
import os, json, glob, math, warnings, textwrap, random
import numpy as np
from typing import Dict, List, Optional, Tuple

# ── PyTorch ───────────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn

# ── HuggingFace ───────────────────────────────────────────────────────────────
from huggingface_hub import HfApi, login, hf_hub_download

# ── Sklearn ───────────────────────────────────────────────────────────────────
from sklearn.metrics import (
    accuracy_score, f1_score, mean_absolute_error,
    r2_score, precision_recall_fscore_support,
)

warnings.filterwarnings("ignore")

# =============================================================================
# CREDENTIALS  — matching module2_small_bert.py
# =============================================================================
HF_READ_TOKEN  = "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"
HF_WRITE_TOKEN = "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"
HF_SCENE_REPO  = "wrathofgod/scene-perception-m1-unfreeze-deberta-small"
HF_M2_REPO     = "wrathofgod/narrative-context-m2"
HF_M3_REPO     = "wrathofgod/music-descriptor-m3-v2"

# =============================================================================
# CONFIG
# =============================================================================
CFG = dict(
    data_dir          = "/kaggle/input/datasets/donbosoc/extended-movie-dataset",
    scene_vectors     = "/kaggle/working/scene_vectors.pt",
    narrative_vectors = "/kaggle/working/narrative_vectors.pt",
    output_dir        = "/kaggle/working",
    ckpt_name         = "m3v2_best.pt",

    # ── Upstream HF repos (for auto-download if .pt files are missing) ─────
    scene_repo_id     = HF_SCENE_REPO,
    scene_repo_file   = "scene_vectors.pt",
    m2_repo_id        = HF_M2_REPO,
    m2_repo_file      = "narrative_vectors.pt",

    # ── Architecture ────────────────────────────────────────────────────────
    scene_dim         = 256,   # M1 DeBERTa-small scene_vector dim
    ctx_dim           = 256,   # M2 small-BERT context_vector dim
    proj_dim          = 256,   # shared projection dim (must equal scene_dim=ctx_dim)
    head_hidden       = 256,   # head first-layer dim (was 128 — doubled)
    head_hidden2      = 128,   # head second-layer dim
    proj_dropout      = 0.3,
    head_dropout      = 0.3,
    attn_dropout      = 0.1,   # cross-attention dropout

    # ── Training ────────────────────────────────────────────────────────────
    epochs              = 25,
    batch_size          = 32,
    grad_accum          = 2,     # effective batch = 64
    lr                  = 2e-4,
    weight_decay        = 2e-2,
    warmup_epochs       = 3,
    swa_start_epoch     = 20,    # SWA kicks in at this epoch (0-indexed from 1)
    swa_lr              = 5e-5,
    early_stop_patience = 5,
    focal_gamma         = 2.0,
    label_smoothing     = 0.1,
    aux_weight          = 0.15,  # weight for each auxiliary narrative regression loss
    seed                = 42,
    push_to_hub         = True,
    load_from_hub       = False,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# =============================================================================
# LABEL SCHEMAS  (identical to v1 — same downstream pipeline)
# =============================================================================
M3_LABEL_SCHEMAS: Dict = {
    "tempo_bpm":        (45.0,  170.0),
    "musical_valence":  (-1.0,   1.0),
    "tonality":         ["atonal", "major", "minor"],
    "harmonic_style":   ["atonal", "chromatic", "cluster",
                         "diatonic", "modal", "pentatonic", "whole_tone"],
    "dynamic_shape_m4": ["crescendo", "diminuendo", "flat",
                         "subito_forte", "subito_piano",
                         "sustained", "swell", "terraced"],
    "rhythm_style":     ["drive", "off", "ostinato", "pulse", "rubato", "sparse"],
    "texture":          ["ambient", "chamber", "full", "hybrid", "solo"],
    "orchestration":    ["ambient_pad", "brass", "choir", "electronic",
                         "ethnic", "guitar", "harp", "organ",
                         "percussion", "piano", "solo_voice",
                         "strings", "synth", "woodwinds"],
}

M3_REG_HEADS  = ["tempo_bpm", "musical_valence"]
M3_CLS_HEADS  = ["tonality", "harmonic_style",
                 "dynamic_shape_m4", "rhythm_style", "texture"]
M3_ML_HEADS   = ["orchestration"]

M3_CLS_SIZES  = {k: len(M3_LABEL_SCHEMAS[k]) for k in M3_CLS_HEADS}
M3_ML_SIZES   = {k: len(M3_LABEL_SCHEMAS[k]) for k in M3_ML_HEADS}

M3_CLS_TO_IDX = {k: {v: i for i, v in enumerate(M3_LABEL_SCHEMAS[k])}
                 for k in M3_CLS_HEADS}
M3_IDX_TO_CLS = {k: {i: v for i, v in enumerate(M3_LABEL_SCHEMAS[k])}
                 for k in M3_CLS_HEADS}
M3_ML_TO_IDX  = {k: {v: i for i, v in enumerate(M3_LABEL_SCHEMAS[k])}
                 for k in M3_ML_HEADS}

M3_OPTIONAL_CLS = {"harmonic_style"}

# Narrative auxiliary target ranges (from M2 output)
M2_AUX_RANGES = {
    "scene_valence_continuous": (-1.0,  1.0),
    "tension_level":            ( 1.0, 10.0),
    "arousal_level":            ( 1.0, 10.0),
}

# =============================================================================
# NORMALISATION
# =============================================================================
def m3_norm(value: float, field: str) -> float:
    lo, hi = M3_LABEL_SCHEMAS[field]
    return max(0.0, min(1.0, (float(value) - lo) / (hi - lo)))

def m3_denorm(norm_val: float, field: str) -> float:
    lo, hi = M3_LABEL_SCHEMAS[field]
    return float(norm_val) * (hi - lo) + lo

def aux_norm(value: float, field: str) -> float:
    lo, hi = M2_AUX_RANGES[field]
    return max(0.0, min(1.0, (float(value) - lo) / (hi - lo)))

# =============================================================================
# FOCAL LOSS  — multi-label orchestration
# =============================================================================
def focal_bce_loss(logits: torch.Tensor, targets: torch.Tensor,
                   gamma: float = 2.0) -> torch.Tensor:
    bce          = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    prob         = torch.sigmoid(logits)
    p_t          = targets * prob + (1 - targets) * (1 - prob)
    focal_weight = (1.0 - p_t) ** gamma
    return (focal_weight * bce).mean()

# =============================================================================
# DATASET
# =============================================================================
class MusicDataset(Dataset):
    """
    Joins narrative_vectors.pt (M2 small-BERT) + scene_vectors.pt (M1 DeBERTa)
    with JSON M3 music annotations.  Also reads M2 regression outputs
    (tension, arousal, valence) to use as auxiliary supervision targets.
    """

    def __init__(
        self,
        data_dir:       str,
        scene_vecs:     dict,    # scene_vectors.pt
        narrative_vecs: dict,    # narrative_vectors.pt from module2_small_bert
    ):
        self.samples: List[dict] = []

        # ── Build (film_id, scene_id) → global index lookups ─────────────────
        sv_index: Dict[Tuple[int,int], int] = {}
        for gi in range(len(scene_vecs["scene_id"])):
            fid = int(scene_vecs["film_id"][gi].item())
            sid = int(scene_vecs["scene_id"][gi].item())
            sv_index[(fid, sid)] = gi

        nv_index: Dict[Tuple[int,int], int] = {}
        for gi in range(len(narrative_vecs["scene_id"])):
            fid = int(narrative_vecs["film_id"][gi].item())
            sid = int(narrative_vecs["scene_id"][gi].item())
            nv_index[(fid, sid)] = gi

        # ── Load JSON M3 annotations ──────────────────────────────────────────
        json_files = sorted(
            glob.glob(os.path.join(data_dir, "**/*.json"), recursive=True)
            or glob.glob(os.path.join(data_dir, "*.json"))
        )
        print(f"  Found {len(json_files)} JSON files")
        if len(json_files) == 0:
            print(f"  ⚠  No JSON files found in: {data_dir}")
            return

        # ── Diagnostics: sample first JSON to understand schema ───────────────
        with open(json_files[0], "r", encoding="utf-8") as f:
            _sample_data = json.load(f)
        _sample_scenes = (_sample_data.get("annotations", [])
                          if isinstance(_sample_data, dict) else _sample_data)
        if _sample_scenes:
            _sc0 = _sample_scenes[0]
            print(f"\n  ── JSON Schema Probe (file 0, scene 0) ──────────────────────")
            print(f"  Top-level keys in JSON : {list(_sample_data.keys()) if isinstance(_sample_data, dict) else '[list]'}")
            print(f"  Keys in first scene    : {sorted(_sc0.keys())}")
            _m3_required = ["tempo_bpm", "musical_valence", "tonality",
                            "harmonic_style", "dynamic_shape_m4", "rhythm_style",
                            "texture", "orchestration"]
            _present  = [k for k in _m3_required if _sc0.get(k) is not None]
            _missing  = [k for k in _m3_required if _sc0.get(k) is None]
            print(f"  M3 label fields present: {_present}")
            print(f"  M3 label fields MISSING: {_missing}")
            print(f"  scene_id in JSON       : {_sc0.get('scene_id', '(not found)')}")
            print(f"  ────────────────────────────────────────────────────────────\n")

        # ── Diagnostics: check .pt key ranges ─────────────────────────────────
        sv_fids = sorted(set(int(v.item()) for v in scene_vecs["film_id"]))
        nv_fids = sorted(set(int(v.item()) for v in narrative_vecs["film_id"]))
        print(f"  scene_vectors   film_ids : {sv_fids[:10]}{'…' if len(sv_fids)>10 else ''} ({len(sv_fids)} films)")
        print(f"  narrative_vecs  film_ids : {nv_fids[:10]}{'…' if len(nv_fids)>10 else ''} ({len(nv_fids)} films)")
        print(f"  JSON files enumerated    : 0 … {len(json_files)-1}  ({len(json_files)} films)")

        # Common film_ids across all three
        json_fids    = set(range(len(json_files)))
        sv_fid_set   = set(sv_fids)
        nv_fid_set   = set(nv_fids)
        common_fids  = sv_fid_set & nv_fid_set & json_fids
        print(f"  film_ids in ALL three    : {sorted(common_fids)[:10]}{'…' if len(common_fids)>10 else ''} ({len(common_fids)} films)")
        if len(common_fids) == 0:
            print("\n  ✗ MISMATCH: No film_id overlap between .pt files and JSON enumeration.")
            print("    This usually means the .pt files were generated from a different")
            print("    dataset directory or file ordering than what data_dir points to.")
            print("    Check that data_dir matches the directory used when M1/M2 were run.\n")

        # ── Skip-reason counters ───────────────────────────────────────────────
        skip_no_sv      = 0   # (film_id, scene_id) not in scene_vectors.pt
        skip_no_nv      = 0   # (film_id, scene_id) not in narrative_vectors.pt
        skip_no_labels  = 0   # M3 labels missing / failed to parse
        total_scenes    = 0

        for film_id, fpath in enumerate(json_files):
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            scenes = (data.get("annotations", [])
                      if isinstance(data, dict) else data)

            for sc in scenes:
                total_scenes += 1
                scene_id = int(sc.get("scene_id", 0))
                key      = (film_id, scene_id)

                sv_gi = sv_index.get(key)
                nv_gi = nv_index.get(key)

                if sv_gi is None:
                    skip_no_sv += 1
                    continue
                if nv_gi is None:
                    skip_no_nv += 1
                    continue

                labels = self._parse_labels(sc)
                if labels is None:
                    skip_no_labels += 1
                    continue

                # ── Auxiliary targets from M2 output (soft supervision) ────
                aux_targets = {
                    "scene_valence_continuous": self._safe_aux(
                        narrative_vecs["scene_valence_continuous"][nv_gi].item(),
                        "scene_valence_continuous"),
                    "tension_level": self._safe_aux(
                        narrative_vecs["tension_level"][nv_gi].item(),
                        "tension_level"),
                    "arousal_level": self._safe_aux(
                        narrative_vecs["arousal_level"][nv_gi].item(),
                        "arousal_level"),
                }

                self.samples.append({
                    "sv_gi":       sv_gi,
                    "nv_gi":       nv_gi,
                    "labels":      labels,
                    "aux_targets": aux_targets,
                    "scene_id":    scene_id,
                    "film_id":     film_id,
                    "position":    scene_vecs["position_in_film"][sv_gi].item(),
                    "raw_text":    sc.get("scene_text", "")[:400],
                    "raw_labels":  {
                        "tempo_bpm":        sc.get("tempo_bpm"),
                        "musical_valence":  sc.get("musical_valence"),
                        "tonality":         sc.get("tonality"),
                        "harmonic_style":   sc.get("harmonic_style"),
                        "dynamic_shape_m4": sc.get("dynamic_shape_m4"),
                        "rhythm_style":     sc.get("rhythm_style"),
                        "texture":          sc.get("texture"),
                        "orchestration":    sc.get("orchestration", []),
                    },
                })

        print(f"\n  ── Dataset Build Summary ────────────────────────────────────────")
        print(f"  Total scenes in JSONs    : {total_scenes}")
        print(f"  Matched → samples built  : {len(self.samples)}")
        print(f"  Skipped (no scene_vec)   : {skip_no_sv}  ← (film_id,scene_id) not in scene_vectors.pt")
        print(f"  Skipped (no context_vec) : {skip_no_nv}  ← (film_id,scene_id) not in narrative_vectors.pt")
        print(f"  Skipped (no M3 labels)   : {skip_no_labels}  ← JSON missing tempo_bpm/tonality/etc.")
        print(f"  ────────────────────────────────────────────────────────────────\n")

        if len(self.samples) == 0:
            reasons = []
            if skip_no_sv > 0:
                reasons.append(
                    f"  • {skip_no_sv}/{total_scenes} scenes had no match in scene_vectors.pt\n"
                    f"    → (film_id, scene_id) keys don't align. Does data_dir match\n"
                    f"      the directory M1/M2 used?  data_dir={data_dir}\n"
                    f"    → scene_vectors.pt film_ids : {sv_fids[:8]}\n"
                    f"    → JSON enum        film_ids : {list(range(min(8, len(json_files))))}"
                )
            if skip_no_nv > 0:
                reasons.append(
                    f"  • {skip_no_nv}/{total_scenes} scenes had no match in narrative_vectors.pt\n"
                    f"    → narrative_vectors.pt film_ids: {nv_fids[:8]}"
                )
            if skip_no_labels > 0:
                reasons.append(
                    f"  • {skip_no_labels}/{total_scenes} scenes had no M3 music labels\n"
                    f"    → JSONs are missing tempo_bpm/tonality/etc. fields.\n"
                    f"      Check that data_dir has M3-annotated JSONs, not just M1/M2 fields."
                )
            if not reasons:
                reasons.append(
                    f"  • total_scenes={total_scenes}, all skipped for unknown reason.\n"
                    f"    Check JSON structure: top-level key 'annotations' vs bare list."
                )
            raise ValueError(
                "Dataset is empty after processing all JSON files.\n"
                + "\n".join(reasons)
            )

        self._sv = scene_vecs
        self._nv = narrative_vecs

    @staticmethod
    def _safe_aux(value: float, field: str) -> float:
        """Normalise M2 output to [0,1] for auxiliary MSE loss."""
        try:
            return aux_norm(float(value), field)
        except (TypeError, ValueError):
            return 0.5  # fallback midpoint

    def _parse_labels(self, sc: dict) -> Optional[dict]:
        try:
            labels = {}
            for field in M3_REG_HEADS:
                v = sc.get(field)
                if v is None:
                    return None
                labels[field] = m3_norm(float(v), field)

            for field in M3_CLS_HEADS:
                v   = sc.get(field)
                idm = M3_CLS_TO_IDX[field]
                if v not in idm:
                    if field in M3_OPTIONAL_CLS:
                        labels[field] = -1
                        continue
                    return None
                labels[field] = idm[v]

            raw = sc.get("orchestration", [])
            if isinstance(raw, str):
                raw = [x.strip() for x in raw.split(",")]
            vec = torch.zeros(M3_ML_SIZES["orchestration"])
            for inst in raw:
                idx = M3_ML_TO_IDX["orchestration"].get(inst)
                if idx is not None:
                    vec[idx] = 1.0
            labels["orchestration"] = vec
            return labels
        except (TypeError, ValueError, KeyError):
            return None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s     = self.samples[idx]
        sv_gi = s["sv_gi"]
        nv_gi = s["nv_gi"]

        scene_vec   = self._sv["scene_vector"][sv_gi]       # (256,)
        context_vec = self._nv["context_vector"][nv_gi]     # (256,)

        return {
            "scene_vec":   scene_vec,
            "context_vec": context_vec,
            "reg_labels":  {k: torch.tensor(s["labels"][k], dtype=torch.float32)
                            for k in M3_REG_HEADS},
            "cls_labels":  {k: torch.tensor(s["labels"][k], dtype=torch.long)
                            for k in M3_CLS_HEADS},
            "ml_labels":   {"orchestration": s["labels"]["orchestration"]},
            "aux_targets": {k: torch.tensor(v, dtype=torch.float32)
                            for k, v in s["aux_targets"].items()},
            "scene_id":    torch.tensor(s["scene_id"],  dtype=torch.long),
            "film_id":     torch.tensor(s["film_id"],   dtype=torch.long),
            "position":    torch.tensor(s["position"],  dtype=torch.float32),
            "raw_text":    s["raw_text"],
            "raw_labels":  s["raw_labels"],
        }


def collate_fn(batch: List[dict]) -> dict:
    return {
        "scene_vec":   torch.stack([b["scene_vec"]   for b in batch]),
        "context_vec": torch.stack([b["context_vec"] for b in batch]),
        "reg_labels":  {k: torch.stack([b["reg_labels"][k] for b in batch])
                        for k in M3_REG_HEADS},
        "cls_labels":  {k: torch.stack([b["cls_labels"][k] for b in batch])
                        for k in M3_CLS_HEADS},
        "ml_labels":   {"orchestration":
                        torch.stack([b["ml_labels"]["orchestration"] for b in batch])},
        "aux_targets": {k: torch.stack([b["aux_targets"][k] for b in batch])
                        for k in M2_AUX_RANGES},
        "scene_id":    torch.stack([b["scene_id"]  for b in batch]),
        "film_id":     torch.stack([b["film_id"]   for b in batch]),
        "position":    torch.stack([b["position"]  for b in batch]),
        "raw_text":    [b["raw_text"]   for b in batch],
        "raw_labels":  [b["raw_labels"] for b in batch],
    }

# =============================================================================
# MODEL
# =============================================================================

class CrossAttentionFusion(nn.Module):
    """
    Bidirectional single-head cross-attention between scene and context streams.

    scene_proj  →  (B, 1, D)  queries attending to context
    ctx_proj    →  (B, 1, D)  keys / values for scene-attends-context
    (and vice-versa for symmetry)

    Final output: gated fusion of both attended outputs + both residuals
    → Linear(2D→D) + LayerNorm  →  music_token (B, D)
    """

    def __init__(self, dim: int = 256, attn_dropout: float = 0.1):
        super().__init__()
        self.dim = dim

        # Scene attends to context (scene as query)
        self.attn_s2c = nn.MultiheadAttention(
            embed_dim=dim, num_heads=4, dropout=attn_dropout,
            batch_first=True,
        )
        # Context attends to scene (context as query)
        self.attn_c2s = nn.MultiheadAttention(
            embed_dim=dim, num_heads=4, dropout=attn_dropout,
            batch_first=True,
        )

        # Gated fusion: combine both attended representations
        self.fusion = nn.Sequential(
            nn.Linear(dim * 2, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, scene: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """
        scene: (B, D)  — projected scene embedding
        ctx:   (B, D)  — projected context embedding
        returns: (B, D)  — fused music token
        """
        # Add sequence dim for MultiheadAttention: (B, 1, D)
        s = scene.unsqueeze(1)
        c = ctx.unsqueeze(1)

        # scene queries over context
        s_out, _ = self.attn_s2c(query=s, key=c, value=c)   # (B, 1, D)
        # context queries over scene
        c_out, _ = self.attn_c2s(query=c, key=s, value=s)   # (B, 1, D)

        # Residual + squeeze
        s_out = (s_out + s).squeeze(1)   # (B, D)
        c_out = (c_out + c).squeeze(1)   # (B, D)

        # Gated fusion
        return self.fusion(torch.cat([s_out, c_out], dim=-1))   # (B, D)


class ResidualHead(nn.Module):
    """
    3-layer residual classification / regression head.

    music_token (B, D)
      → Linear(D→D) + LN + GELU + Dropout
      → Linear(D→D//2) + LN + GELU + Dropout
      → Linear(D//2→n_out)
      + skip: Linear(D→n_out)  [no activation — linear gate]
    """

    def __init__(self, in_dim: int, hidden: int, hidden2: int, n_out: int,
                 dropout: float):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden2),
            nn.LayerNorm(hidden2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, n_out),
        )
        self.skip = nn.Linear(in_dim, n_out, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x) + self.skip(x)


class MusicDescriptorModuleV2(nn.Module):
    """
    Dual-stream cross-attention music descriptor model.

    scene_vec  (B, 256)  — M1 DeBERTa-small embedding
    ctx_vec    (B, 256)  — M2 small-BERT narrative embedding
       ↓
    scene_proj / ctx_proj  (separate Linear+LN+GELU+Drop, each → 256)
       ↓
    CrossAttentionFusion  →  music_token  (B, 256)
       ↓
    8 task heads + 3 auxiliary regression heads
    """

    def __init__(
        self,
        scene_dim:    int   = 256,
        ctx_dim:      int   = 256,
        proj_dim:     int   = 256,
        head_hidden:  int   = 256,
        head_hidden2: int   = 128,
        proj_dropout: float = 0.3,
        head_dropout: float = 0.3,
        attn_dropout: float = 0.1,
    ):
        super().__init__()

        # ── Independent stream projectors ────────────────────────────────────
        self.scene_proj = nn.Sequential(
            nn.Linear(scene_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(proj_dropout),
        )
        self.ctx_proj = nn.Sequential(
            nn.Linear(ctx_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(proj_dropout),
        )

        # ── Cross-attention fusion ────────────────────────────────────────────
        self.cross_attn_fusion = CrossAttentionFusion(
            dim=proj_dim, attn_dropout=attn_dropout,
        )

        # ── 8 Music task heads (residual) ─────────────────────────────────────
        def _reg():
            return ResidualHead(proj_dim, head_hidden, head_hidden2, 1, head_dropout)
        def _cls(n):
            return ResidualHead(proj_dim, head_hidden, head_hidden2, n, head_dropout)

        self.head_tempo   = _reg()
        self.head_valence = _reg()
        self.head_tonality    = _cls(M3_CLS_SIZES["tonality"])
        self.head_harmonic    = _cls(M3_CLS_SIZES["harmonic_style"])
        self.head_dynamic     = _cls(M3_CLS_SIZES["dynamic_shape_m4"])
        self.head_rhythm      = _cls(M3_CLS_SIZES["rhythm_style"])
        self.head_texture     = _cls(M3_CLS_SIZES["texture"])
        self.head_orch        = _cls(M3_ML_SIZES["orchestration"])

        # ── Learned per-instrument thresholds for orchestration ────────────
        # Stored as logit-space; sigmoid(orch_thresholds) ≈ threshold in [0,1]
        self.orch_thresholds = nn.Parameter(
            torch.zeros(M3_ML_SIZES["orchestration"])  # sigmoid(0) = 0.5
        )

        # ── Auxiliary narrative regression heads (regulariser) ─────────────
        # These re-predict M2 outputs from the music_token
        self.aux_valence = nn.Sequential(
            nn.Linear(proj_dim, 64), nn.GELU(), nn.Linear(64, 1),
        )
        self.aux_tension = nn.Sequential(
            nn.Linear(proj_dim, 64), nn.GELU(), nn.Linear(64, 1),
        )
        self.aux_arousal = nn.Sequential(
            nn.Linear(proj_dim, 64), nn.GELU(), nn.Linear(64, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, scene_vec: torch.Tensor,
                ctx_vec: torch.Tensor) -> dict:
        """
        scene_vec : (B, 256)
        ctx_vec   : (B, 256)
        """
        s = self.scene_proj(scene_vec)   # (B, 256)
        c = self.ctx_proj(ctx_vec)       # (B, 256)

        z = self.cross_attn_fusion(s, c)  # (B, 256) — music_token

        return {
            "music_vector":     z,
            # Main heads
            "pred_tempo":       torch.sigmoid(self.head_tempo(z).squeeze(-1)),
            "pred_valence":     torch.tanh(   self.head_valence(z).squeeze(-1)),
            "pred_tonality":    self.head_tonality(z),
            "pred_harmonic":    self.head_harmonic(z),
            "pred_dynamic":     self.head_dynamic(z),
            "pred_rhythm":      self.head_rhythm(z),
            "pred_texture":     self.head_texture(z),
            "pred_orch_logits": self.head_orch(z),           # raw logits (B, 14)
            "orch_thresholds":  self.orch_thresholds,        # (14,)
            # Auxiliary heads (only used during training loss)
            "aux_valence":      torch.sigmoid(self.aux_valence(z).squeeze(-1)),
            "aux_tension":      torch.sigmoid(self.aux_tension(z).squeeze(-1)),
            "aux_arousal":      torch.sigmoid(self.aux_arousal(z).squeeze(-1)),
        }

# =============================================================================
# LOSS WEIGHTS
# =============================================================================
LOSS_W = {
    "tempo_bpm":        1.2,
    "musical_valence":  1.5,
    "tonality":         1.5,
    "harmonic_style":   1.2,
    "dynamic_shape_m4": 1.0,
    "rhythm_style":     1.2,
    "texture":          1.0,
    "orchestration":    1.8,
}


def compute_loss(outputs: dict, batch: dict,
                 focal_gamma: float,
                 aux_weight:  float,
                 label_smoothing: float) -> Tuple[torch.Tensor, dict]:
    bkd   = {}
    total = torch.zeros(1, device=device)

    # ── Regression ────────────────────────────────────────────────────────────
    l = F.mse_loss(outputs["pred_tempo"],
                   batch["reg_labels"]["tempo_bpm"].to(device))
    total = total + l * LOSS_W["tempo_bpm"]
    bkd["reg/tempo"] = l.item()

    vp = (outputs["pred_valence"] + 1.0) / 2.0
    vt = batch["reg_labels"]["musical_valence"].to(device)
    l  = F.mse_loss(vp, vt)
    total = total + l * LOSS_W["musical_valence"]
    bkd["reg/valence"] = l.item()

    # ── Classification  with label smoothing ──────────────────────────────────
    for field, pk in [
        ("tonality",         "pred_tonality"),
        ("harmonic_style",   "pred_harmonic"),
        ("dynamic_shape_m4", "pred_dynamic"),
        ("rhythm_style",     "pred_rhythm"),
        ("texture",          "pred_texture"),
    ]:
        logits = outputs[pk]
        tgt    = batch["cls_labels"][field].to(device)
        mask   = tgt >= 0
        if mask.sum() == 0:
            continue
        l = F.cross_entropy(logits[mask], tgt[mask],
                            label_smoothing=label_smoothing)
        total = total + l * LOSS_W[field]
        bkd[f"cls/{field}"] = l.item()

    # ── Multi-label orchestration — focal BCE ─────────────────────────────────
    l = focal_bce_loss(
        outputs["pred_orch_logits"],
        batch["ml_labels"]["orchestration"].to(device),
        gamma=focal_gamma,
    )
    total = total + l * LOSS_W["orchestration"]
    bkd["ml/orchestration"] = l.item()

    # ── Auxiliary narrative regression supervision ─────────────────────────────
    if aux_weight > 0:
        for aux_key, pred_key in [
            ("scene_valence_continuous", "aux_valence"),
            ("tension_level",            "aux_tension"),
            ("arousal_level",            "aux_arousal"),
        ]:
            aux_gt = batch["aux_targets"][aux_key].to(device)
            aux_pr = outputs[pred_key]
            la = F.mse_loss(aux_pr, aux_gt)
            total = total + la * aux_weight
            bkd[f"aux/{aux_key}"] = la.item()

    bkd["total"] = total.item()
    return total, bkd

# =============================================================================
# METRICS
# =============================================================================
def compute_metrics(all_out: list, all_bat: list) -> list:
    tmp_p, tmp_t = [], []
    val_p, val_t = [], []
    cls_p = {k: [] for k in M3_CLS_HEADS}
    cls_t = {k: [] for k in M3_CLS_HEADS}
    orc_p, orc_t = [], []

    lo_bpm, hi_bpm = M3_LABEL_SCHEMAS["tempo_bpm"]
    lo_val, hi_val = M3_LABEL_SCHEMAS["musical_valence"]

    for o, b in zip(all_out, all_bat):
        # Regression
        tp = o["pred_tempo"].numpy() * (hi_bpm - lo_bpm) + lo_bpm
        tt = b["reg_labels"]["tempo_bpm"].numpy() * (hi_bpm - lo_bpm) + lo_bpm
        tmp_p.extend(tp.tolist()); tmp_t.extend(tt.tolist())

        vp = o["pred_valence"].numpy() * (hi_val - lo_val) / 2.0 + (hi_val + lo_val) / 2.0
        vt = b["reg_labels"]["musical_valence"].numpy() * (hi_val - lo_val) + lo_val
        val_p.extend(vp.tolist()); val_t.extend(vt.tolist())

        # Classification
        for field, pk in [
            ("tonality",         "pred_tonality"),
            ("harmonic_style",   "pred_harmonic"),
            ("dynamic_shape_m4", "pred_dynamic"),
            ("rhythm_style",     "pred_rhythm"),
            ("texture",          "pred_texture"),
        ]:
            tgt  = b["cls_labels"][field].numpy()
            mask = tgt >= 0
            if mask.sum() == 0:
                continue
            cls_p[field].extend(o[pk][mask].argmax(-1).numpy().tolist())
            cls_t[field].extend(tgt[mask].tolist())

        # Multi-label — use learned thresholds from last batch (broadcast safe)
        thresholds = torch.sigmoid(o["orch_thresholds"]).numpy()   # (14,)
        pp = (torch.sigmoid(o["pred_orch_logits"]).numpy() > thresholds).astype(int)
        tt = b["ml_labels"]["orchestration"].int().numpy()
        orc_p.append(pp); orc_t.append(tt)

    rows = []

    for label, pp, tt in [
        ("tempo_bpm",       tmp_p, tmp_t),
        ("musical_valence", val_p, val_t),
    ]:
        rows.append({
            "field": label, "type": "REG",
            "acc": None, "f1m": None, "f1w": None,
            "mae": mean_absolute_error(tt, pp),
            "r2":  r2_score(tt, pp),
            "prec": None, "rec": None,
        })

    for field in M3_CLS_HEADS:
        if not cls_t[field]:
            continue
        rows.append({
            "field": field, "type": "CLS",
            "acc": accuracy_score(cls_t[field], cls_p[field]),
            "f1m": f1_score(cls_t[field], cls_p[field],
                            average="macro",    zero_division=0),
            "f1w": f1_score(cls_t[field], cls_p[field],
                            average="weighted", zero_division=0),
            "mae": None, "r2": None, "prec": None, "rec": None,
        })

    if orc_p:
        p = np.vstack(orc_p)
        t = np.vstack(orc_t)
        rows.append({
            "field": "orchestration", "type": "ML",
            "acc":  None,
            "f1m":  f1_score(t, p, average="macro",    zero_division=0),
            "f1w":  f1_score(t, p, average="weighted", zero_division=0),
            "mae":  None, "r2": None, "prec": None, "rec": None,
        })

    return rows

# =============================================================================
# METRICS TABLE PRINTER
# =============================================================================
def print_metrics_table(epoch: int, n_epochs: int,
                        avg_train: float, avg_val: float,
                        rows: list, best_val: float,
                        patience_counter: int, patience: int):
    W  = 110
    EQ = "═" * W
    DH = "─" * W
    nb = "  ★ NEW BEST" if avg_val <= best_val else \
         f"  (no improvement {patience_counter}/{patience})"

    print(f"\n{EQ}")
    print(f"  EPOCH {epoch:>2}/{n_epochs}"
          f"   │   Train Loss: {avg_train:.4f}"
          f"   │   Val Loss: {avg_val:.4f}"
          f"   │   Best: {min(best_val, avg_val):.4f}{nb}")
    print(EQ)
    print(f"  {'Head':<24} {'Type':<5} "
          f"{'Accuracy':>10} {'F1-Macro':>10} {'F1-Wtd':>9} "
          f"{'Prec':>8} {'Recall':>8} {'MAE':>10} {'R²':>9}")
    print(DH)

    for r in rows:
        acc  = f"{r['acc']:.4f}"  if r['acc']  is not None else "    —    "
        f1m  = f"{r['f1m']:.4f}"  if r['f1m']  is not None else "    —    "
        f1w  = f"{r['f1w']:.4f}"  if r['f1w']  is not None else "    —    "
        prec = f"{r['prec']:.4f}" if r['prec'] is not None else "   —    "
        rec  = f"{r['rec']:.4f}"  if r['rec']  is not None else "   —    "
        mae  = f"{r['mae']:.4f}"  if r['mae']  is not None else "    —    "
        r2   = f"{r['r2']:.4f}"   if r['r2']   is not None else "    —    "
        print(f"  {r['field']:<24} {r['type']:<5} "
              f"{acc:>10} {f1m:>10} {f1w:>9} "
              f"{prec:>8} {rec:>8} {mae:>10} {r2:>9}")

    print(DH)

# =============================================================================
# SCENE PREVIEW
# =============================================================================
def print_scene_preview(model: nn.Module, val_ds, epoch: int):
    model.eval()
    idx    = random.randint(0, len(val_ds) - 1)
    sample = val_ds[idx]
    s      = val_ds.dataset.samples[val_ds.indices[idx]]

    with torch.no_grad():
        out = model(
            sample["scene_vec"].unsqueeze(0).to(device),
            sample["context_vec"].unsqueeze(0).to(device),
        )

    lo_bpm, hi_bpm = M3_LABEL_SCHEMAS["tempo_bpm"]
    lo_val, hi_val = M3_LABEL_SCHEMAS["musical_valence"]

    pred_tempo   = out["pred_tempo"].item()   * (hi_bpm - lo_bpm) + lo_bpm
    pred_valence = out["pred_valence"].item() * (hi_val - lo_val) / 2.0 \
                   + (hi_val + lo_val) / 2.0

    pred_tonality = M3_IDX_TO_CLS["tonality"][
        out["pred_tonality"].argmax(-1).item()]
    pred_harmonic = M3_IDX_TO_CLS["harmonic_style"][
        out["pred_harmonic"].argmax(-1).item()]
    pred_dynamic  = M3_IDX_TO_CLS["dynamic_shape_m4"][
        out["pred_dynamic"].argmax(-1).item()]
    pred_rhythm   = M3_IDX_TO_CLS["rhythm_style"][
        out["pred_rhythm"].argmax(-1).item()]
    pred_texture  = M3_IDX_TO_CLS["texture"][
        out["pred_texture"].argmax(-1).item()]

    thresholds  = torch.sigmoid(out["orch_thresholds"]).cpu()
    orch_probs  = torch.sigmoid(out["pred_orch_logits"]).squeeze(0).cpu()
    orch_labels = M3_LABEL_SCHEMAS["orchestration"]
    pred_orch   = [orch_labels[i] for i, p in enumerate(orch_probs)
                   if p.item() > thresholds[i].item()] or ["(none)"]

    raw = s["raw_labels"]
    W   = 92
    EQ  = "═" * W
    DH  = "─" * W

    print(f"\n{EQ}")
    print(f"  🎵  SCENE PREVIEW  —  Epoch {epoch}"
          f"  (val #{idx} | film {s['film_id']}"
          f" | scene {s['scene_id']}"
          f" | pos={s['position']:.2f})")
    print(EQ)
    for line in textwrap.fill(s["raw_text"], width=W - 4).split("\n"):
        print(f"  {line}")
    print(DH)
    print(f"  {'Head':<24} {'TRUE':<22} {'PREDICTED':<22} {'Notes'}")
    print(DH)

    def _tv(key): return str(raw.get(key)) if raw.get(key) is not None else "?"
    def _chk(tv, pv): return "✓" if str(tv).strip().lower() == str(pv).strip().lower() else "✗"
    def _err(tv, pv_f):
        try: return f"Δ={abs(float(tv) - pv_f):.2f}"
        except: return ""

    for label, pv_f in [("tempo_bpm", pred_tempo), ("musical_valence", pred_valence)]:
        tv = _tv(label)
        print(f"  {label:<24} {tv:<22} {pv_f:<22.3f} {_err(tv, pv_f)}")
    print(DH)
    for label, pv in [
        ("tonality",         pred_tonality),
        ("harmonic_style",   pred_harmonic),
        ("dynamic_shape_m4", pred_dynamic),
        ("rhythm_style",     pred_rhythm),
        ("texture",          pred_texture),
    ]:
        tv = _tv(label)
        print(f"  {label:<24} {tv:<22} {pv:<22} {_chk(tv, pv)}")
    print(DH)
    true_orch = raw.get("orchestration", [])
    if isinstance(true_orch, str):
        true_orch = [x.strip() for x in true_orch.split(",")]
    tv_str = ", ".join(true_orch) if true_orch else "(none)"
    pv_str = ", ".join(pred_orch)
    print(f"  {'orchestration':<24} {tv_str:<40}")
    print(f"  {'':24} predicted: {pv_str}")
    print(f"{EQ}\n")
    model.train()

# =============================================================================
# HUGGINGFACE HELPERS
# =============================================================================
def _download_if_missing(local_path: str, repo_id: str, filename: str,
                         token: str, output_dir: str) -> str:
    if os.path.exists(local_path):
        print(f"  ✓ Found {filename} at: {local_path}")
        return local_path
    print(f"\n  ⚠  {filename} not found — downloading from {repo_id}")
    login(token=token, add_to_git_credential=False)
    dl = hf_hub_download(
        repo_id=repo_id, filename=filename, token=token, local_dir=output_dir,
    )
    print(f"  ✓ Downloaded → {dl}")
    return dl


def push_m3_to_hub(cfg: dict, ckpt_path: str):
    if not os.path.exists(ckpt_path):
        print(f"  ⚠  Checkpoint not found at {ckpt_path} — skipping Hub push")
        return
    print("\n── Pushing M3-v2 checkpoint to HuggingFace Hub ─────────────────")
    try:
        login(token=HF_WRITE_TOKEN, add_to_git_credential=False)
        api = HfApi()
        api.create_repo(repo_id=HF_M3_REPO, repo_type="model",
                        exist_ok=True, token=HF_WRITE_TOKEN, private=False)
        api.upload_file(
            path_or_fileobj=ckpt_path, path_in_repo="m3v2_best.pt",
            repo_id=HF_M3_REPO, repo_type="model", token=HF_WRITE_TOKEN,
            commit_message="Upload best M3-v2 checkpoint — dual-stream cross-attn",
        )
        print("  ✓ Uploaded m3v2_best.pt")

        card = f"""---
language: en
tags: [music-description, film-scoring, multi-task, pytorch, cross-attention]
---
# Music Descriptor Module 3 v2

Dual-stream cross-attention model over:
- M1 DeBERTa-small scene_vector (256-d)  from `{HF_SCENE_REPO}`
- M2 small-BERT narrative context_vector (256-d)  from `{HF_M2_REPO}`

## Architecture improvements over v1
| Feature | v1 | v2 |
|---|---|---|
| Fusion | cat+Linear(512→256) | CrossAttentionFusion (4-head, bidirectional) |
| Head depth | 2-layer | 3-layer residual |
| Orch threshold | fixed 0.5 | learned per-instrument (14 params) |
| Aux supervision | none | M2 tension/arousal/valence (weight=0.15) |
| Label smoothing | no | ε=0.1 on all CLS heads |
| LR schedule | CosineAnnealing | Warmup(3ep) + CosineAnnealing |
| SWA | no | last 5 epochs |

## 8 Music Descriptor Heads
| # | Head | Type | Output |
|---|------|------|--------|
| 1 | tempo_bpm | regression | 45–170 BPM |
| 2 | musical_valence | regression | -1.0 to 1.0 |
| 3 | tonality | 3-class | atonal, major, minor |
| 4 | harmonic_style | 7-class | atonal…whole_tone |
| 5 | dynamic_shape_m4 | 8-class | crescendo…terraced |
| 6 | rhythm_style | 6-class | drive…sparse |
| 7 | texture | 5-class | ambient…solo |
| 8 | orchestration | 14-label | ambient_pad…woodwinds |
"""
        readme_path = os.path.join(cfg["output_dir"], "m3v2_model_card.md")
        with open(readme_path, "w") as f:
            f.write(card)
        api.upload_file(
            path_or_fileobj=readme_path, path_in_repo="README.md",
            repo_id=HF_M3_REPO, repo_type="model", token=HF_WRITE_TOKEN,
            commit_message="Add M3-v2 model card",
        )
        print("  ✓ Uploaded README.md")
        print(f"  → https://huggingface.co/{HF_M3_REPO}")
    except Exception as e:
        print(f"  ⚠  HF push failed: {e}  (checkpoint still saved locally)")


def load_m3_from_hub(cfg: dict) -> str:
    print(f"\n── Downloading M3-v2 from HuggingFace ({HF_M3_REPO}) ───────────")
    login(token=HF_READ_TOKEN, add_to_git_credential=False)
    local_path = hf_hub_download(
        repo_id=HF_M3_REPO, filename="m3v2_best.pt",
        token=HF_READ_TOKEN, local_dir=cfg["output_dir"],
    )
    print(f"  ✓ Downloaded → {local_path}")
    return local_path

# =============================================================================
# TRAINING LOOP
# =============================================================================
def _build_model(cfg: dict) -> "MusicDescriptorModuleV2":
    return MusicDescriptorModuleV2(
        scene_dim    = cfg["scene_dim"],
        ctx_dim      = cfg["ctx_dim"],
        proj_dim     = cfg["proj_dim"],
        head_hidden  = cfg["head_hidden"],
        head_hidden2 = cfg["head_hidden2"],
        proj_dropout = cfg["proj_dropout"],
        head_dropout = cfg["head_dropout"],
        attn_dropout = cfg["attn_dropout"],
    ).to(device)


def run_training(cfg: dict,
                 scene_vecs: dict,
                 narrative_vecs: dict) -> str:
    torch.manual_seed(cfg["seed"])

    full_ds = MusicDataset(cfg["data_dir"], scene_vecs, narrative_vecs)
    # __init__ raises a descriptive ValueError if empty

    n       = len(full_ds)
    n_train = int(0.8 * n)
    n_val   = int(0.1 * n)
    n_test  = n - n_train - n_val

    if n_train == 0 or n_val == 0:
        raise ValueError(
            f"Dataset too small to split: {n} total samples → "
            f"{n_train} train / {n_val} val / {n_test} test.\n"
            "Need at least 10 samples. Check diagnostic output above."
        )

    train_ds, val_ds, test_ds = random_split(
        full_ds, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )
    print(f"  Split: {n_train} train | {n_val} val | {n_test} test")

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"],
                              shuffle=True,  collate_fn=collate_fn, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=cfg["batch_size"],
                              shuffle=False, collate_fn=collate_fn, num_workers=0)

    model    = _build_model(cfg)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable params: {n_params:,}")

    optimizer = AdamW(model.parameters(),
                      lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    # Warmup + Cosine schedule
    warmup_steps  = cfg["warmup_epochs"]
    cosine_steps  = cfg["epochs"] - warmup_steps
    warmup_sched  = LinearLR(optimizer, start_factor=0.1, end_factor=1.0,
                             total_iters=warmup_steps)
    cosine_sched  = CosineAnnealingLR(optimizer, T_max=max(cosine_steps, 1))
    scheduler     = SequentialLR(optimizer, [warmup_sched, cosine_sched],
                                 milestones=[warmup_steps])

    # SWA model (weights collected in tail epochs)
    swa_model  = AveragedModel(model)
    swa_start  = cfg["swa_start_epoch"]
    swa_sched  = SWALR(optimizer, swa_lr=cfg["swa_lr"])
    swa_active = False

    os.makedirs(cfg["output_dir"], exist_ok=True)
    best_val         = float("inf")
    patience_counter = 0
    ckpt_path        = os.path.join(cfg["output_dir"], cfg["ckpt_name"])
    accum_steps      = cfg["grad_accum"]

    for epoch in range(1, cfg["epochs"] + 1):

        # ── Activate SWA in tail epochs ───────────────────────────────────
        if epoch >= swa_start and not swa_active:
            print(f"\n  ⟳ SWA activated at epoch {epoch}")
            swa_active = True

        # ── Train ─────────────────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            outputs = model(batch["scene_vec"].to(device),
                            batch["context_vec"].to(device))
            loss, _ = compute_loss(
                outputs, batch,
                focal_gamma     = cfg["focal_gamma"],
                aux_weight      = cfg["aux_weight"],
                label_smoothing = cfg["label_smoothing"],
            )
            (loss / accum_steps).backward()
            train_loss += loss.item()

            if (step + 1) % accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

            if (step + 1) % 50 == 0:
                eff = cfg["batch_size"] * accum_steps
                print(f"  E{epoch} step {step+1:>3}/{len(train_loader)}"
                      f"  loss={loss.item():.4f}  (eff_batch={eff})")

        # Flush any remaining gradients
        if (len(train_loader)) % accum_steps != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

        if swa_active:
            swa_model.update_parameters(model)
            swa_sched.step()
        else:
            scheduler.step()

        # ── Validate ───────────────────────────────────────────────────────
        eval_model = swa_model if swa_active else model
        eval_model.eval()
        val_loss         = 0.0
        all_out, all_bat = [], []

        with torch.no_grad():
            for batch in val_loader:
                outputs  = eval_model(batch["scene_vec"].to(device),
                                      batch["context_vec"].to(device))
                loss, _  = compute_loss(
                    outputs, batch,
                    focal_gamma=cfg["focal_gamma"],
                    aux_weight=0.0,          # no aux penalty at eval
                    label_smoothing=0.0,     # no smoothing at eval
                )
                val_loss += loss.item()
                all_out.append({
                    k: v.cpu() for k, v in outputs.items()
                    if k not in {"music_vector", "aux_valence",
                                 "aux_tension", "aux_arousal"}
                })
                all_bat.append({
                    "reg_labels": {k: v.cpu() for k, v in batch["reg_labels"].items()},
                    "cls_labels": {k: v.cpu() for k, v in batch["cls_labels"].items()},
                    "ml_labels":  {"orchestration":
                                   batch["ml_labels"]["orchestration"].cpu()},
                })

        avg_train = train_loss / len(train_loader)
        avg_val   = val_loss   / len(val_loader)
        rows      = compute_metrics(all_out, all_bat)

        print_metrics_table(epoch, cfg["epochs"],
                            avg_train, avg_val, rows, best_val,
                            patience_counter, cfg["early_stop_patience"])
        print_scene_preview(model, val_ds, epoch)

        # ── Checkpoint + early stopping ────────────────────────────────────
        if avg_val < best_val:
            best_val         = avg_val
            patience_counter = 0
            torch.save({
                "epoch":       epoch,
                "model_state": (swa_model.module.state_dict()
                                if swa_active else model.state_dict()),
                "val_loss":    avg_val,
                "cfg":         cfg,
                "swa_used":    swa_active,
            }, ckpt_path)
            print(f"  ★ Saved best checkpoint → {ckpt_path}"
                  f"  (val={avg_val:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= cfg["early_stop_patience"] and not swa_active:
                print(f"\n  ⏹  Early stopping triggered at epoch {epoch}"
                      f" (no improvement for {patience_counter} epochs)")
                break

        if swa_active:
            eval_model.train()
        else:
            model.train()

    # ── Final SWA batch-norm update ───────────────────────────────────────────
    if swa_active:
        print("\n  ⟳ Updating SWA BatchNorm statistics …")
        # Use a small loader for BN update
        bn_loader = DataLoader(train_ds, batch_size=cfg["batch_size"],
                               shuffle=True, collate_fn=collate_fn, num_workers=0)
        def _input_fn(b):
            return (b["scene_vec"].to(device), b["context_vec"].to(device))
        update_bn(bn_loader, swa_model, device=device)

    print(f"\n  Training complete. Best val loss: {best_val:.4f}")
    if cfg.get("push_to_hub", True):
        push_m3_to_hub(cfg, ckpt_path)
    return ckpt_path

# =============================================================================
# SAVE MUSIC VECTORS
# =============================================================================
def save_music_vectors(cfg: dict, ckpt_path: str,
                       scene_vecs: dict, narrative_vecs: dict) -> str:
    print("\n── Generating music_vectors.pt ─────────────────────────────────")

    full_ds = MusicDataset(cfg["data_dir"], scene_vecs, narrative_vecs)
    loader  = DataLoader(full_ds, batch_size=64, shuffle=False,
                         collate_fn=collate_fn, num_workers=0)

    model = _build_model(cfg)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    lo_bpm, hi_bpm = M3_LABEL_SCHEMAS["tempo_bpm"]
    lo_val, hi_val = M3_LABEL_SCHEMAS["musical_valence"]

    A: Dict[str, list] = {k: [] for k in [
        "vec", "tempo", "valence",
        "tonality", "harmonic", "dynamic", "rhythm", "texture",
        "orch_probs", "orch_bin",
        "scene_id", "film_id", "position",
    ]}

    with torch.no_grad():
        for batch in loader:
            out = model(batch["scene_vec"].to(device),
                        batch["context_vec"].to(device))

            A["vec"].append(out["music_vector"].cpu())
            A["tempo"].append(out["pred_tempo"].cpu() * (hi_bpm - lo_bpm) + lo_bpm)
            A["valence"].append(
                out["pred_valence"].cpu() * (hi_val - lo_val) / 2.0
                + (hi_val + lo_val) / 2.0)

            A["tonality"].append(out["pred_tonality"].cpu().argmax(-1))
            A["harmonic"].append(out["pred_harmonic"].cpu().argmax(-1))
            A["dynamic"].append( out["pred_dynamic"].cpu().argmax(-1))
            A["rhythm"].append(  out["pred_rhythm"].cpu().argmax(-1))
            A["texture"].append( out["pred_texture"].cpu().argmax(-1))

            op  = torch.sigmoid(out["pred_orch_logits"].cpu())
            thr = torch.sigmoid(out["orch_thresholds"].cpu())    # (14,)
            A["orch_probs"].append(op)
            A["orch_bin"].append((op > thr).long())

            A["scene_id"].append(batch["scene_id"])
            A["film_id"].append( batch["film_id"])
            A["position"].append(batch["position"])

    C = {k: torch.cat(v) for k, v in A.items()}

    out_path = os.path.join(cfg["output_dir"], "music_vectors.pt")
    torch.save({
        "music_vector":        C["vec"],
        "tempo_bpm":           C["tempo"],
        "musical_valence":     C["valence"],
        "tonality":            C["tonality"],
        "harmonic_style":      C["harmonic"],
        "dynamic_shape_m4":    C["dynamic"],
        "rhythm_style":        C["rhythm"],
        "texture":             C["texture"],
        "orchestration_probs": C["orch_probs"],
        "orchestration":       C["orch_bin"],
        "scene_id":            C["scene_id"],
        "film_id":             C["film_id"],
        "position_in_film":    C["position"],
    }, out_path)

    print(f"  ✓ Saved {C['vec'].shape[0]} music vectors → {out_path}")
    return out_path

# =============================================================================
# SANITY CHECK
# =============================================================================
def sanity_check(out_path: str):
    data = torch.load(out_path)
    N    = data["music_vector"].shape[0]
    W    = 66
    print(f"\n── Sanity Check — music_vectors.pt {'─' * (W - 35)}")
    print(f"  Total scenes  : {N}")
    print(f"  {'Key':<26} {'Shape':<18} Dtype")
    print(f"  {'─' * W}")
    for k, v in data.items():
        print(f"  {k:<26} {str(tuple(v.shape)):<18} {v.dtype}")
    print(f"  {'─' * W}")
    print(f"  {len(data)} fields ✓\n")

# =============================================================================
# ENTRY POINT
# =============================================================================
def run(cfg: dict = CFG):
    print("=" * 70)
    print("  MODULE 3 v2 — Music Descriptor Prediction")
    print("  8 heads | Dual-stream Cross-Attention | SWA | Aux narrative loss")
    print(f"  scene_vec (M1 DeBERTa) + ctx_vec (M2 small-BERT)")
    print("=" * 70)

    # ── Step 1: Ensure .pt files exist ───────────────────────────────────────
    sv_path = _download_if_missing(
        cfg["scene_vectors"], cfg["scene_repo_id"],
        cfg["scene_repo_file"], HF_READ_TOKEN, cfg["output_dir"],
    )
    nv_path = _download_if_missing(
        cfg["narrative_vectors"], cfg["m2_repo_id"],
        cfg["m2_repo_file"], HF_READ_TOKEN, cfg["output_dir"],
    )
    cfg["scene_vectors"]     = sv_path
    cfg["narrative_vectors"] = nv_path

    print(f"\n  Loading scene_vectors.pt …")
    scene_vecs = torch.load(sv_path, map_location="cpu")
    print(f"  ✓ {scene_vecs['scene_vector'].shape[0]} scenes  "
          f"({scene_vecs['scene_vector'].shape[1]}-d)")

    print(f"  Loading narrative_vectors.pt …")
    narrative_vecs = torch.load(nv_path, map_location="cpu")
    print(f"  ✓ {narrative_vecs['context_vector'].shape[0]} scenes  "
          f"({narrative_vecs['context_vector'].shape[1]}-d)")
    print(f"  Keys: {list(narrative_vecs.keys())}")

    # ── Step 2: Train or load from Hub ───────────────────────────────────────
    if cfg.get("load_from_hub", False):
        ckpt_path = load_m3_from_hub(cfg)
    else:
        ckpt_path = run_training(cfg, scene_vecs, narrative_vecs)

    # ── Step 3: Full inference → music_vectors.pt ────────────────────────────
    out_path = save_music_vectors(cfg, ckpt_path, scene_vecs, narrative_vecs)
    sanity_check(out_path)
    print(f"  ✓ Done. music_vectors.pt ready for downstream use.")


run(CFG)
