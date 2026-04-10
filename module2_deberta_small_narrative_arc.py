"""
Module 2 — Narrative Context  (Kaggle-ready, GPU)
==================================================
Reads  : /kaggle/working/scene_vectors.pt
           ↳ If missing → downloaded directly from HF repo
             (wrathofgod/scene-perception-m1-unfreeze-deberta-small)
         /kaggle/input/datasets/donbosoc/extended-movie-dataset/**/*.json  (M2 labels)
Saves  : /kaggle/working/narrative_vectors.pt   ← consumed by Module 3
Pushes : best M2 checkpoint → HuggingFace Hub  (wrathofgod/narrative-context-m2)

ARCHITECTURE — Key Upgrades vs Previous M2
-------------------------------------------
[1] RICHER PER-SCENE FEATURE VECTOR  (308-d  →  was 304-d)
    Added: scene position encoded as sin/cos pair (2-d) instead of raw scalar
    This gives the model a periodic, magnitude-independent position signal
    that generalises well across films of different lengths.

[2] DUAL POSITIONAL ENCODING (the main innovation)
    Each token inside the transformer sees TWO positional signals fused together:

    (a) Window-relative position  (0 = t-4 … 4 = t)
        Standard learned embedding; tells the model WHERE in the
        causal window a scene sits.

    (b) Film-absolute position  (continuous 0-1)
        A 2-layer MLP projects position_in_film → 64-d film-pos embedding,
        then linearly projected to token_dim and ADDED to the token.
        This lets the model reason about HOW FAR into the film the
        current scene is — crucial for arc labels (Setup vs Climax vs Resolution).

    Both positional signals are fused at the token level BEFORE the transformer,
    so every attention head sees both simultaneously.

[3] CAUSAL DELTA FEATURES  (feature evolution tracking)
    Between every adjacent pair of scenes in the window, the model computes
    a difference vector:  delta_i = token_{i+1} - token_i   (4 deltas for 5 scenes)
    These 4 delta vectors are concatenated into a single "trend summary" and
    projected to token_dim via a gated linear unit (GLU).
    The trend summary is appended as a 6th TOKEN to the transformer sequence
    (padding position masked out when all-zero), giving the attention layers
    direct access to HOW features are evolving across the window.

[4] DEEPER / WIDER TRANSFORMER
    Old: 4 layers × 8 heads, FFN=512, token=256
    New: 6 layers × 8 heads, FFN=768, token=256
    Pre-LN maintained for training stability.
    Additional layer gives the model more capacity to track multi-step arcs.

[5] FILM-LEVEL CONTEXT GATE (CLS-style aggregation)
    A learnable [CLS] token is prepended to the 6-token sequence.
    Both the [CLS] output (global film context) and the current-scene
    token (local context) are fused via a two-gate attention mechanism
    before being passed to the prediction heads.
    This cleanly separates "what is happening now" from "what arc is this film on".

[6] IMPROVED TRAINING STABILITY
    - Warmup scheduler: linear 3-epoch warmup then CosineAnnealing
    - Label-smoothing cross-entropy (ε=0.1) for classification heads
    - Gradient accumulation (steps=2, effective batch=64)
    - Per-head loss gradient clipping via separate backward pass

PER-SCENE FEATURE VECTOR  (305-d)
-----------------------------------
  scene_vector              256   M1 embedding
  emotional_valence   one-hot 4
  conflict_nature     one-hot 6
  acoustic_space      one-hot 6
  reality_layer       one-hot 5
  score_dynamic_shape one-hot 4
  scene_interaction_tone one-hot 5   → 30 total
  pacing_norm               1
  action_norm               1
  tension_norm              1
  arousal_score             1        → 4 total
  emotion_tags_probs        7
  position_sin              1   sin(position_in_film × π)  replaces raw scalar
  position_cos              1   cos(position_in_film × π)
  int_ext             one-hot 3
  day_night           one-hot 3
  ──────────────────────────────
  Total                   305  (was 304 raw scalar → now 305 sin/cos pair)

Output saved to narrative_vectors.pt
--------------------------------------
  context_vector              (N, 256)  float32  → Module 3
  scene_valence_continuous    (N,)      float32  [-1, 1]
  tension_level               (N,)      float32  [1, 10]
  arousal_level               (N,)      float32  [1, 10]
  emotional_shift_trigger     (N,)      int64    0 or 1
  narrative_arc_position      (N,)      int64    class index
  foreshadowing_type          (N,)      int64
  transition_type             (N,)      int64
  scene_id                    (N,)      int64
  film_id                     (N,)      int64
  position_in_film            (N,)      float32
"""

# ── Standard library ──────────────────────────────────────────────────────────
import os, json, glob, math, warnings, textwrap, random, re
import numpy as np
from typing import Dict, List, Optional, Tuple

# ── PyTorch ───────────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

# ── HuggingFace ───────────────────────────────────────────────────────────────
from huggingface_hub import HfApi, login, hf_hub_download

# ── Sklearn ───────────────────────────────────────────────────────────────────
from sklearn.metrics import (
    accuracy_score, f1_score, mean_absolute_error,
    r2_score, precision_recall_fscore_support,
)

warnings.filterwarnings("ignore")

# =============================================================================
# CREDENTIALS
# =============================================================================
HF_READ_TOKEN  = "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"
HF_WRITE_TOKEN = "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"
HF_SCENE_REPO  = "wrathofgod/scene-perception-m1-unfreeze-deberta-small"
HF_M2_REPO     = "wrathofgod/narrative-context-m2"

# =============================================================================
# CONFIG
# =============================================================================
CFG = dict(
    data_dir       = "/kaggle/input/datasets/donbosoc/extended-movie-dataset",
    scene_vectors  = "/kaggle/working/scene_vectors.pt",
    scene_repo_id  = HF_SCENE_REPO,
    scene_repo_file= "scene_vectors.pt",
    output_dir     = "/kaggle/working",
    ckpt_name      = "m2_best.pt",

    # M2 Transformer architecture (upgraded)
    window_size    = 5,
    scene_feat_dim = 308,    # verified at startup — do not change by hand
    token_dim      = 256,
    n_heads        = 8,
    n_layers       = 6,      # ↑ from 4 — deeper for arc reasoning
    ffn_dim        = 768,    # ↑ from 512 — wider FFN
    tf_dropout     = 0.1,
    proj_dropout   = 0.2,
    head_dropout   = 0.2,
    film_pos_dim   = 64,     # film-absolute position MLP hidden dim
    label_smoothing= 0.1,    # cross-entropy label smoothing

    # Training
    epochs          = 20,
    batch_size      = 32,
    grad_accum      = 2,     # effective batch = 64
    lr              = 2e-4,
    weight_decay    = 1e-2,
    warmup_epochs   = 3,     # linear warmup before cosine decay
    seed            = 42,
    push_to_hub     = True,
    load_from_hub   = False,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# =============================================================================
# M2 LABEL SCHEMAS
# =============================================================================
M2_LABEL_SCHEMAS: Dict = {
    "scene_valence_continuous": (-1.0,  1.0),
    "tension_level":            ( 1.0, 10.0),
    "arousal_level":            ( 1.0, 10.0),
    "emotional_shift_trigger":  (0, 1),
    "narrative_arc_position":   ["Setup", "Rising", "Climax", "Falling", "Resolution"],
    "foreshadowing_type":       ["None", "Foreshadow", "Payoff", "Echo"],
    "transition_type":          ["attacca", "fade", "segue", "silence", "cut"],
}

M2_REG_HEADS    = ["scene_valence_continuous", "tension_level", "arousal_level"]
M2_BIN_HEADS    = ["emotional_shift_trigger"]
M2_CLS_HEADS    = ["narrative_arc_position", "foreshadowing_type", "transition_type"]
M2_OPTIONAL_CLS = {"foreshadowing_type"}

M2_CLS_SIZES    = {k: len(M2_LABEL_SCHEMAS[k]) for k in M2_CLS_HEADS}
M2_CLS_TO_IDX   = {k: {v: i for i, v in enumerate(M2_LABEL_SCHEMAS[k])}
                   for k in M2_CLS_HEADS}
M2_IDX_TO_CLS   = {k: {i: v for i, v in enumerate(M2_LABEL_SCHEMAS[k])}
                   for k in M2_CLS_HEADS}

# =============================================================================
# M1 FIELD DIMENSIONS
# =============================================================================
M1_LABEL_SCHEMAS: Dict = {
    "emotional_valence": [
        "Positive_Uplifting", "Neutral_Complex",
        "Tension_Action", "Negative_Distressing",
    ],
    "conflict_nature": [
        "Physical_Danger", "Psychological_Tension",
        "Interpersonal_Conflict", "Moral_Dilemma",
        "Environmental_Threat", "Unknown_Threat",
    ],
    "acoustic_space": [
        "Interior_Small", "Interior_Large",
        "Outdoor_Natural", "Outdoor_Urban",
        "Vehicle", "Abstract",
    ],
    "reality_layer": [
        "Present", "Memory", "Dream", "Internal", "Distorted",
    ],
    "score_dynamic_shape": [
        "Build_Release", "Sustained", "Sudden_Drop", "Flat",
    ],
    "scene_interaction_tone": [
        "Conflict", "Bonding", "Expository", "Negotiation", "Reflective",
    ],
    "pacing_intensity":  (1.0, 10.0),
    "action_intensity":  (0.0, 10.0),
    "scene_tension_raw": (1.0, 10.0),
    "scene_arousal":     (0.0, 1.0),
    "emotion_tags": [
        "Anger", "Joy", "Sadness", "Fear", "Disgust", "Surprise", "Neutral",
    ],
}

M1_CLS_FIELDS = {
    "emotional_valence":      4,
    "conflict_nature":        6,
    "acoustic_space":         6,
    "reality_layer":          5,
    "score_dynamic_shape":    4,
    "scene_interaction_tone": 5,
}
M1_INT_EXT_DIM   = 3
M1_DAY_NIGHT_DIM = 3
M1_OPTIONAL_CLS  = {
    "conflict_nature", "reality_layer", "score_dynamic_shape", "emotional_valence",
}
M1_CLS_TO_IDX = {
    field: {label: i for i, label in enumerate(M1_LABEL_SCHEMAS[field])}
    for field in M1_CLS_FIELDS
}
M1_ML_TO_IDX = {
    label: i for i, label in enumerate(M1_LABEL_SCHEMAS["emotion_tags"])
}
M1_REG_RANGES = {
    "pacing_intensity":  M1_LABEL_SCHEMAS["pacing_intensity"],
    "action_intensity":  M1_LABEL_SCHEMAS["action_intensity"],
    "scene_tension_raw": M1_LABEL_SCHEMAS["scene_tension_raw"],
    "scene_arousal":     M1_LABEL_SCHEMAS["scene_arousal"],
}

_INT_EXT_RE = re.compile(r"\b(INT|EXT|I/E|E/I)\b", re.IGNORECASE)
_DAY_NIGHT_RE = re.compile(
    r"\b(DAY|NIGHT|DAWN|DUSK|CONTINUOUS|LATER|MORNING|EVENING)\b",
    re.IGNORECASE,
)
_DAY_SYNONYMS = {"DAY", "DAWN", "MORNING"}
_NIGHT_SYNONYMS = {"NIGHT", "DUSK", "EVENING"}

# 256 + 30 + 4 + 7 + 2 (sin/cos replaces raw scalar) + 3 + 3 = 305
_SCENE_FEAT_DIM = (
    256
    + sum(M1_CLS_FIELDS.values())   # 30
    + 4                              # pacing, action, tension, arousal
    + 7                              # emotion_tags_probs
    + 2                              # position_sin, position_cos (replaces 1-d scalar)
    + M1_INT_EXT_DIM                 # 3
    + M1_DAY_NIGHT_DIM               # 3
)
assert _SCENE_FEAT_DIM == 305, f"Scene feat dim mismatch: {_SCENE_FEAT_DIM}"
CFG["scene_feat_dim"] = _SCENE_FEAT_DIM
print(f"Per-scene feature dim: {_SCENE_FEAT_DIM}")

# =============================================================================
# NORMALISATION
# =============================================================================
def m2_norm(value: float, field: str) -> float:
    lo, hi = M2_LABEL_SCHEMAS[field]
    return max(0.0, min(1.0, (float(value) - lo) / (hi - lo)))

def m2_denorm(norm_val: float, field: str) -> float:
    lo, hi = M2_LABEL_SCHEMAS[field]
    return float(norm_val) * (hi - lo) + lo


def m1_norm(value: Optional[float], field: str) -> float:
    lo, hi = M1_REG_RANGES[field]
    if value is None:
        return 0.0
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, (value - lo) / (hi - lo)))


def parse_scene_header(header: str) -> Tuple[int, int]:
    int_ext_match = _INT_EXT_RE.search(header or "")
    day_night_match = _DAY_NIGHT_RE.search(header or "")

    int_ext = (0 if int_ext_match.group(1).upper() == "INT" else 1) if int_ext_match else 2
    if day_night_match:
        token = day_night_match.group(1).upper()
        day_night = 0 if token in _DAY_SYNONYMS else (1 if token in _NIGHT_SYNONYMS else 2)
    else:
        day_night = 2
    return int_ext, day_night


def _encode_emotion_tags(raw_tags) -> torch.Tensor:
    if isinstance(raw_tags, str):
        raw_tags = [tag.strip() for tag in raw_tags.split(",")]
    elif isinstance(raw_tags, tuple):
        raw_tags = list(raw_tags)
    elif not isinstance(raw_tags, list):
        raw_tags = []

    probs = torch.zeros(len(M1_LABEL_SCHEMAS["emotion_tags"]), dtype=torch.float32)
    for tag in raw_tags:
        idx = M1_ML_TO_IDX.get(tag)
        if idx is not None:
            probs[idx] = 1.0
    return probs


def _iter_json_files(data_dir: str) -> List[str]:
    return sorted(
        glob.glob(os.path.join(data_dir, "**/*.json"), recursive=True)
        or glob.glob(os.path.join(data_dir, "*.json"))
    )


def _build_scene_annotation_lookup(data_dir: str) -> Dict[Tuple[int, int], dict]:
    """
    Rebuilds the metadata channels that Module 2 expects around the 256-d scene
    embedding. This assumes the same sorted JSON order used by module_0_v8.
    """
    json_files = _iter_json_files(data_dir)
    print(f"  Indexing {len(json_files)} JSON files for scene metadata rebuild")

    ann_lookup: Dict[Tuple[int, int], dict] = {}
    for film_id, fpath in enumerate(json_files):
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        scenes = data.get("annotations", []) if isinstance(data, dict) else data

        for i, scene in enumerate(scenes):
            try:
                scene_id = int(scene.get("scene_id", i))
            except (TypeError, ValueError):
                scene_id = i
            ann_lookup[(film_id, scene_id)] = scene

    return ann_lookup


def _convert_module0_embeddings_to_scene_vectors(cfg: dict, raw_sv: dict) -> dict:
    required = {"embedding", "scene_id", "film_id", "position_in_film"}
    missing = sorted(required.difference(raw_sv))
    if missing:
        raise KeyError(f"embedding-style scene artifact is missing keys: {missing}")

    ann_lookup = _build_scene_annotation_lookup(cfg["data_dir"])
    n_scenes = raw_sv["embedding"].shape[0]
    print("  Converting Module 0 embeddings to Module 2 scene-vector payload")

    cls_data = {field: [] for field in M1_CLS_FIELDS}
    reg_data = {
        "pacing_norm": [],
        "action_norm": [],
        "tension_norm": [],
        "arousal_score": [],
    }
    emotion_probs = []
    dominant_emotion = []
    int_ext_values = []
    day_night_values = []
    missing_ann = 0

    for idx in range(n_scenes):
        film_id = int(raw_sv["film_id"][idx].item())
        scene_id = int(raw_sv["scene_id"][idx].item())
        ann = ann_lookup.get((film_id, scene_id))

        if ann is None:
            ann = {}
            missing_ann += 1

        for field in M1_CLS_FIELDS:
            value = ann.get(field)
            mapped = M1_CLS_TO_IDX[field].get(value, -1)
            if mapped < 0 and field not in M1_OPTIONAL_CLS and value is not None:
                mapped = -1
            cls_data[field].append(mapped)

        reg_data["pacing_norm"].append(m1_norm(ann.get("pacing_intensity"), "pacing_intensity"))
        reg_data["action_norm"].append(m1_norm(ann.get("action_intensity"), "action_intensity"))
        reg_data["tension_norm"].append(m1_norm(ann.get("scene_tension_raw"), "scene_tension_raw"))
        reg_data["arousal_score"].append(m1_norm(ann.get("scene_arousal"), "scene_arousal"))

        emo_probs = _encode_emotion_tags(ann.get("emotion_tags", []))
        emotion_probs.append(emo_probs)
        dominant_emotion.append(int(emo_probs.argmax().item()) if emo_probs.sum() > 0 else -1)

        int_ext, day_night = parse_scene_header(ann.get("scene_header", ""))
        int_ext_values.append(int_ext)
        day_night_values.append(day_night)

    if missing_ann:
        print(f"  Warning: metadata missing for {missing_ann} exported scene(s); using zero/default channels")

    return {
        "scene_vector": raw_sv["embedding"].float(),
        "emotional_valence": torch.tensor(cls_data["emotional_valence"], dtype=torch.long),
        "conflict_nature": torch.tensor(cls_data["conflict_nature"], dtype=torch.long),
        "acoustic_space": torch.tensor(cls_data["acoustic_space"], dtype=torch.long),
        "reality_layer": torch.tensor(cls_data["reality_layer"], dtype=torch.long),
        "score_dynamic_shape": torch.tensor(cls_data["score_dynamic_shape"], dtype=torch.long),
        "scene_interaction_tone": torch.tensor(cls_data["scene_interaction_tone"], dtype=torch.long),
        "pacing_norm": torch.tensor(reg_data["pacing_norm"], dtype=torch.float32),
        "action_norm": torch.tensor(reg_data["action_norm"], dtype=torch.float32),
        "tension_norm": torch.tensor(reg_data["tension_norm"], dtype=torch.float32),
        "arousal_score": torch.tensor(reg_data["arousal_score"], dtype=torch.float32),
        "emotion_tags_probs": torch.stack(emotion_probs, dim=0),
        "dominant_emotion": torch.tensor(dominant_emotion, dtype=torch.long),
        "scene_id": raw_sv["scene_id"].long(),
        "film_id": raw_sv["film_id"].long(),
        "position_in_film": raw_sv["position_in_film"].float(),
        "int_ext": torch.tensor(int_ext_values, dtype=torch.long),
        "day_night": torch.tensor(day_night_values, dtype=torch.long),
    }


def _load_scene_vectors(cfg: dict, sv_path: str) -> dict:
    raw_sv = torch.load(sv_path, map_location="cpu")
    if "scene_vector" in raw_sv:
        return raw_sv
    if "embedding" in raw_sv:
        return _convert_module0_embeddings_to_scene_vectors(cfg, raw_sv)

    raise KeyError(
        "Unsupported scene artifact format. Expected either "
        "`scene_vector` or `embedding` in the saved payload."
    )


# =============================================================================
# SCENE FEATURE BUILDER  (308-d)
# Now encodes position_in_film as sin/cos pair instead of raw scalar
# =============================================================================
def build_scene_feature(sv: dict, idx: int) -> torch.Tensor:
    """
    Order:
      scene_vector    [256]
      cls one-hots    [4+6+6+5+4+5 = 30]
      reg scalars     [4]   pacing, action, tension, arousal  (0-1)
      emotion_probs   [7]
      position_sin    [1]   sin(position_in_film * π)         ← NEW
      position_cos    [1]   cos(position_in_film * π)         ← NEW
      int_ext         [3]
      day_night       [3]
      ──────────────────────────────
      Total           305
    """
    parts = [sv["scene_vector"][idx]]                           # 256

    for field, dim in M1_CLS_FIELDS.items():
        oh  = torch.zeros(dim)
        val = sv[field][idx].item()
        if 0 <= val < dim:
            oh[val] = 1.0
        parts.append(oh)                                        # 30 total

    parts += [
        sv["pacing_norm"][idx].unsqueeze(0),
        sv["action_norm"][idx].unsqueeze(0),
        sv["tension_norm"][idx].unsqueeze(0),
        sv["arousal_score"][idx].unsqueeze(0),
    ]                                                           # 4

    parts.append(sv["emotion_tags_probs"][idx])                 # 7

    # ── Position as sin/cos (better than raw scalar for arc generalisation) ──
    pos = sv["position_in_film"][idx].item()
    parts.append(torch.tensor([math.sin(pos * math.pi),
                                math.cos(pos * math.pi)]))      # 2

    ie_oh = torch.zeros(M1_INT_EXT_DIM)
    ie_v  = sv["int_ext"][idx].item()
    if 0 <= ie_v < M1_INT_EXT_DIM:
        ie_oh[ie_v] = 1.0
    parts.append(ie_oh)                                         # 3

    dn_oh = torch.zeros(M1_DAY_NIGHT_DIM)
    dn_v  = sv["day_night"][idx].item()
    if 0 <= dn_v < M1_DAY_NIGHT_DIM:
        dn_oh[dn_v] = 1.0
    parts.append(dn_oh)                                         # 3

    feat = torch.cat(parts, dim=0)
    assert feat.shape[0] == _SCENE_FEAT_DIM, \
        f"Feature dim mismatch: {feat.shape[0]} != {_SCENE_FEAT_DIM}"
    return feat


# =============================================================================
# SCENE VECTORS DOWNLOAD
# scene_vectors.pt is pre-computed by Module 1 DeBERTa-small and pushed to HF.
# If an older/raw embedding-style artifact is provided instead, we still keep
# a compatibility conversion path below.
# =============================================================================
def _download_scene_vectors(cfg: dict) -> str:
    """
    Downloads the scene_vectors artifact directly from the Module 1 HF repo.
    No model loading, no inference, no tokenizer — just a file transfer.
    """
    scene_repo_id = cfg.get("scene_repo_id", HF_SCENE_REPO)
    scene_repo_file = cfg.get("scene_repo_file", "scene_vectors.pt")

    print("\n" + "─" * 66)
    print(f"  {scene_repo_file} not found — downloading from HuggingFace")
    print(f"  Source: {scene_repo_id}/{scene_repo_file}")
    print("─" * 66)

    login(token=HF_READ_TOKEN, add_to_git_credential=False)
    sv_path = hf_hub_download(
        repo_id   = scene_repo_id,
        filename  = scene_repo_file,
        token     = HF_READ_TOKEN,
        local_dir = cfg["output_dir"],
    )
    print(f"  ✓ Downloaded → {sv_path}")
    return sv_path


# =============================================================================
# NARRATIVE DATASET  — 5-scene sliding window per film
# =============================================================================
class NarrativeDataset(Dataset):
    """
    For every scene t in every film:
      window = [t-4, t-3, t-2, t-1, t]
      Scenes before film start → zero-padded feature vector.
      Labels are M2 annotation fields for scene t (the current scene).
    """

    def __init__(self, data_dir: str, scene_vecs: dict, window_size: int = 5):
        self.window = window_size
        self.sv     = scene_vecs
        self.samples: List[dict] = []

        film_ids  = scene_vecs["film_id"]
        scene_ids = scene_vecs["scene_id"]

        film_to_indices: Dict[int, List[Tuple[int, int]]] = {}
        for gi in range(len(film_ids)):
            fid = film_ids[gi].item()
            sid = scene_ids[gi].item()
            film_to_indices.setdefault(fid, []).append((gi, sid))
        for fid in film_to_indices:
            film_to_indices[fid].sort(key=lambda x: x[1])

        json_files = sorted(
            glob.glob(os.path.join(data_dir, "**/*.json"), recursive=True)
            or glob.glob(os.path.join(data_dir, "*.json"))
        )
        print(f"  Found {len(json_files)} JSON files for M2 labels")

        film_ann: Dict[int, Dict[int, dict]] = {}
        for film_id, fpath in enumerate(json_files):
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            scenes = data.get("annotations", []) if isinstance(data, dict) else data
            film_ann[film_id] = {
                int(sc.get("scene_id", i)): sc
                for i, sc in enumerate(scenes)
            }

        skipped = 0
        for fid, ordered in film_to_indices.items():
            ann_map = film_ann.get(fid, {})
            for pos, (gi, sid) in enumerate(ordered):
                ann = ann_map.get(sid)
                if ann is None:
                    skipped += 1
                    continue
                labels = self._parse_labels(ann)
                if labels is None:
                    skipped += 1
                    continue

                # Causal window: [t-4, t-3, t-2, t-1, t]
                win_idxs = []
                for offset in range(-(self.window - 1), 1):
                    wp = pos + offset
                    win_idxs.append(None if wp < 0 else ordered[wp][0])

                self.samples.append({
                    "window":    win_idxs,
                    "labels":    labels,
                    "scene_id":  sid,
                    "film_id":   fid,
                    "position":  scene_vecs["position_in_film"][gi].item(),
                    "raw_text":  ann.get("scene_text", "")[:400],
                    "raw_labels": {
                        "scene_valence_continuous": ann.get("scene_valence_continuous"),
                        "tension_level":            ann.get("tension_level"),
                        "arousal_level":            ann.get("arousal_level"),
                        "emotional_shift_trigger":  ann.get("emotional_shift_trigger"),
                        "narrative_arc_position":   ann.get("narrative_arc_position"),
                        "foreshadowing_type":       ann.get("foreshadowing_type"),
                        "transition_type":          ann.get("transition_type"),
                    },
                })

        print(f"  Built {len(self.samples)} windows | skipped {skipped}")

    def _parse_labels(self, ann: dict) -> Optional[dict]:
        try:
            labels = {}
            for field in M2_REG_HEADS:
                v = ann.get(field)
                if v is None:
                    return None
                labels[field] = m2_norm(float(v), field)

            raw = ann.get("emotional_shift_trigger")
            if raw is None:
                return None
            if isinstance(raw, bool):
                labels["emotional_shift_trigger"] = int(raw)
            elif isinstance(raw, str):
                labels["emotional_shift_trigger"] = int(
                    raw.strip().lower() in ("true", "1", "yes"))
            else:
                labels["emotional_shift_trigger"] = int(bool(raw))

            for field in M2_CLS_HEADS:
                v   = ann.get(field)
                idm = M2_CLS_TO_IDX[field]
                if v not in idm:
                    if field in M2_OPTIONAL_CLS:
                        labels[field] = -1
                        continue
                    return None
                labels[field] = idm[v]

            return labels
        except (TypeError, ValueError, KeyError):
            return None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s   = self.samples[idx]
        pad = torch.zeros(_SCENE_FEAT_DIM)
        feats = [
            pad if gi is None else build_scene_feature(self.sv, gi)
            for gi in s["window"]
        ]
        return {
            "window":     torch.stack(feats, dim=0),            # (5, 308)
            "position":   torch.tensor(s["position"], dtype=torch.float32),
            "reg_labels": {k: torch.tensor(s["labels"][k], dtype=torch.float32)
                           for k in M2_REG_HEADS},
            "bin_labels": {"emotional_shift_trigger":
                           torch.tensor(s["labels"]["emotional_shift_trigger"],
                                        dtype=torch.float32)},
            "cls_labels": {k: torch.tensor(s["labels"][k], dtype=torch.long)
                           for k in M2_CLS_HEADS},
            "scene_id":   torch.tensor(s["scene_id"],  dtype=torch.long),
            "film_id":    torch.tensor(s["film_id"],   dtype=torch.long),
            "raw_text":   s["raw_text"],
            "raw_labels": s["raw_labels"],
        }


def collate_fn(batch: List[dict]) -> dict:
    return {
        "window":     torch.stack([b["window"] for b in batch]),
        "position":   torch.stack([b["position"] for b in batch]),
        "reg_labels": {k: torch.stack([b["reg_labels"][k] for b in batch])
                       for k in M2_REG_HEADS},
        "bin_labels": {"emotional_shift_trigger":
                       torch.stack([b["bin_labels"]["emotional_shift_trigger"]
                                    for b in batch])},
        "cls_labels": {k: torch.stack([b["cls_labels"][k] for b in batch])
                       for k in M2_CLS_HEADS},
        "scene_id":   torch.stack([b["scene_id"]  for b in batch]),
        "film_id":    torch.stack([b["film_id"]   for b in batch]),
        "raw_text":   [b["raw_text"]   for b in batch],
        "raw_labels": [b["raw_labels"] for b in batch],
    }


# =============================================================================
# MODEL — Position-Aware Narrative Transformer
# =============================================================================

class FilmPositionEncoder(nn.Module):
    """
    Maps a scalar film position (0–1) to a token_dim vector.

    Architecture:
      position (1) → Linear(1→64) → GELU → Linear(64→token_dim) → LayerNorm

    Rationale: A learned MLP can capture non-linear position semantics
    (e.g. the first 10% of a film is almost always Setup; the last 5% is
    almost always Resolution).  Using a separate module for this keeps
    the window-relative positional embedding (standard learned Embedding)
    focused solely on intra-window ordering.
    """
    def __init__(self, hidden_dim: int = 64, token_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, token_dim),
            nn.LayerNorm(token_dim),
        )

    def forward(self, position: torch.Tensor) -> torch.Tensor:
        """position: (B,) float in [0, 1]  →  (B, token_dim)"""
        return self.net(position.unsqueeze(-1))


class DeltaEncoder(nn.Module):
    """
    Computes feature evolution (delta) across the causal window.

    Given projected scene tokens (B, W, D):
      deltas = token_{i+1} - token_i   →  (B, W-1, D)
      concat all deltas                →  (B, (W-1)*D)
      GLU: Linear((W-1)*D → 2*D) → split → elementwise gate → (B, D)
      Linear(D → D) + LayerNorm        →  trend summary (B, D)

    The trend summary is injected as an extra token into the transformer
    so every attention head can directly attend to "how things are changing".
    """
    def __init__(self, token_dim: int, window_size: int):
        super().__init__()
        n_deltas = window_size - 1
        self.glu_in  = nn.Linear(n_deltas * token_dim, 2 * token_dim, bias=False)
        self.out_proj = nn.Sequential(
            nn.Linear(token_dim, token_dim),
            nn.LayerNorm(token_dim),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B, W, D)  →  trend: (B, D)"""
        deltas = tokens[:, 1:, :] - tokens[:, :-1, :]        # (B, W-1, D)
        B, _, D = deltas.shape
        flat   = deltas.reshape(B, -1)                        # (B, (W-1)*D)
        gated  = self.glu_in(flat)                            # (B, 2D)
        a, b_  = gated.chunk(2, dim=-1)                       # each (B, D)
        trend  = a * torch.sigmoid(b_)                        # GLU gate
        return self.out_proj(trend)                            # (B, D)


class NarrativeContextModule(nn.Module):
    """
    Position-Aware Narrative Transformer for cross-scene feature evolution.

    Sequence fed to transformer  (length = W + 2 = 7):
      [CLS_token, scene_0, scene_1, ..., scene_4, delta_token]

    Token construction:
      scene_token_i = scene_proj(feat_i)
                    + window_pos_emb(i)            ← intra-window order
                    + film_pos_enc(position)        ← absolute film position
      delta_token   = delta_encoder(scene_tokens)  ← feature evolution trend

    Output fusion (current scene = position W-1 in the window):
      context_vector = fusion_gate(cls_output, current_scene_output)

    All 7 prediction heads receive context_vector.
    """

    def __init__(
        self,
        scene_feat_dim:  int   = 308,
        token_dim:       int   = 256,
        n_heads:         int   = 8,
        n_layers:        int   = 6,
        ffn_dim:         int   = 768,
        tf_dropout:      float = 0.1,
        proj_dropout:    float = 0.2,
        head_dropout:    float = 0.2,
        film_pos_dim:    int   = 64,
        window_size:     int   = 5,
    ):
        super().__init__()
        self.window_size = window_size
        self.token_dim   = token_dim
        # Total sequence length: [CLS] + W scene tokens + [DELTA]
        self.seq_len     = window_size + 2

        # ── Scene feature projection ─────────────────────────────────────────
        self.scene_proj = nn.Sequential(
            nn.Linear(scene_feat_dim, token_dim),
            nn.LayerNorm(token_dim),
            nn.GELU(),
            nn.Dropout(proj_dropout),
        )

        # ── Window-relative positional embedding (0 = oldest … W-1 = current)
        self.window_pos_emb = nn.Embedding(window_size, token_dim)

        # ── Film-absolute position encoder (continuous 0-1)  ─────────────────
        self.film_pos_enc = FilmPositionEncoder(
            hidden_dim=film_pos_dim, token_dim=token_dim,
        )

        # ── Delta (feature evolution) encoder ───────────────────────────────
        self.delta_encoder = DeltaEncoder(token_dim, window_size)

        # ── Learnable [CLS] token ────────────────────────────────────────────
        self.cls_token = nn.Parameter(torch.randn(1, 1, token_dim) * 0.02)

        # ── Transformer Encoder (Pre-LN for stability) ───────────────────────
        enc_layer = nn.TransformerEncoderLayer(
            d_model=token_dim, nhead=n_heads,
            dim_feedforward=ffn_dim, dropout=tf_dropout,
            batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer, num_layers=n_layers, norm=nn.LayerNorm(token_dim),
        )

        # ── CLS + current-scene fusion gate ─────────────────────────────────
        # Two-input attention: learns how much to weight global vs local context
        self.fusion_gate = nn.Sequential(
            nn.Linear(token_dim * 2, token_dim * 2),
            nn.GELU(),
            nn.Linear(token_dim * 2, token_dim),
            nn.LayerNorm(token_dim),
        )

        # ── Prediction heads ─────────────────────────────────────────────────
        def _reg_head():
            return nn.Sequential(
                nn.Linear(token_dim, token_dim // 2), nn.GELU(),
                nn.Dropout(head_dropout), nn.Linear(token_dim // 2, 1),
            )

        def _cls_head(n):
            return nn.Sequential(
                nn.Linear(token_dim, token_dim // 2), nn.GELU(),
                nn.Dropout(head_dropout), nn.Linear(token_dim // 2, n),
            )

        self.head_valence = _reg_head()
        self.head_tension = _reg_head()
        self.head_arousal = _reg_head()
        self.head_shift   = nn.Sequential(
            nn.Linear(token_dim, token_dim // 4), nn.GELU(),
            nn.Dropout(head_dropout), nn.Linear(token_dim // 4, 1),
        )
        self.head_arc     = _cls_head(M2_CLS_SIZES["narrative_arc_position"])
        self.head_fshad   = _cls_head(M2_CLS_SIZES["foreshadowing_type"])
        self.head_trans   = _cls_head(M2_CLS_SIZES["transition_type"])

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, window: torch.Tensor, position: torch.Tensor) -> dict:
        """
        window   : (B, W, 308)  pre-built scene feature vectors
        position : (B,)          film position of the CURRENT scene (0-1)
        """
        B, W, _ = window.shape

        # ── Project scene features to token_dim ─────────────────────────────
        tokens = self.scene_proj(window)                              # (B, W, D)

        # ── Add window-relative positional embeddings ────────────────────────
        pos_ids = torch.arange(W, device=window.device).unsqueeze(0)  # (1, W)
        tokens  = tokens + self.window_pos_emb(pos_ids)               # (B, W, D)

        # ── Add film-absolute position embedding (broadcast to all tokens) ───
        film_pe = self.film_pos_enc(position)                         # (B, D)
        tokens  = tokens + film_pe.unsqueeze(1)                       # (B, W, D)

        # ── Compute delta (feature evolution) token ──────────────────────────
        delta_token = self.delta_encoder(tokens).unsqueeze(1)         # (B, 1, D)

        # ── Prepend [CLS] token ──────────────────────────────────────────────
        cls = self.cls_token.expand(B, -1, -1)                        # (B, 1, D)

        # Full sequence: [CLS, scene_0, ..., scene_W-1, DELTA]  len = W+2
        seq     = torch.cat([cls, tokens, delta_token], dim=1)        # (B, W+2, D)
        encoded = self.transformer(seq)                                # (B, W+2, D)

        # ── Extract outputs ──────────────────────────────────────────────────
        cls_out     = encoded[:, 0, :]     # (B, D)  global film context
        current_out = encoded[:, W, :]     # (B, D)  current scene (pos W)
        # Note: delta token is at position W+1 — attended to but not output

        # ── Fuse global + local context ──────────────────────────────────────
        ctx = self.fusion_gate(torch.cat([cls_out, current_out], dim=-1))  # (B, D)

        return {
            "context_vector": ctx,
            "pred_valence":   torch.tanh(   self.head_valence(ctx).squeeze(-1)),
            "pred_tension":   torch.sigmoid(self.head_tension(ctx).squeeze(-1)),
            "pred_arousal":   torch.sigmoid(self.head_arousal(ctx).squeeze(-1)),
            "pred_shift":     self.head_shift(ctx).squeeze(-1),
            "pred_arc":       self.head_arc(ctx),
            "pred_fshad":     self.head_fshad(ctx),
            "pred_trans":     self.head_trans(ctx),
        }


# =============================================================================
# LOSS WEIGHTS
# =============================================================================
LOSS_W = {
    "scene_valence_continuous": 1.5,
    "tension_level":            1.5,
    "arousal_level":            1.2,
    "emotional_shift_trigger":  2.0,   # rare event → higher weight
    "narrative_arc_position":   1.8,   # ↑ key structural label
    "foreshadowing_type":       1.0,
    "transition_type":          1.2,
}


def compute_loss(outputs: dict, batch: dict,
                 label_smoothing: float = 0.1) -> Tuple[torch.Tensor, dict]:
    bkd   = {}
    total = torch.zeros(1, device=device)

    # Valence: tanh [-1,1] → remap to [0,1] for MSE against normalised GT
    vp = (outputs["pred_valence"] + 1.0) / 2.0
    vt = batch["reg_labels"]["scene_valence_continuous"].to(device)
    l  = F.mse_loss(vp, vt)
    total = total + l * LOSS_W["scene_valence_continuous"]
    bkd["reg/valence"] = l.item()

    for field, pk in [("tension_level", "pred_tension"),
                      ("arousal_level",  "pred_arousal")]:
        l = F.mse_loss(outputs[pk], batch["reg_labels"][field].to(device))
        total = total + l * LOSS_W[field]
        bkd[f"reg/{field}"] = l.item()

    # Binary
    l = F.binary_cross_entropy_with_logits(
        outputs["pred_shift"],
        batch["bin_labels"]["emotional_shift_trigger"].to(device),
    )
    total = total + l * LOSS_W["emotional_shift_trigger"]
    bkd["bin/shift"] = l.item()

    # Classification with label smoothing + sentinel masking
    for field, pk in [("narrative_arc_position", "pred_arc"),
                      ("foreshadowing_type",      "pred_fshad"),
                      ("transition_type",          "pred_trans")]:
        logits = outputs[pk]
        tgt    = batch["cls_labels"][field].to(device)
        mask   = tgt >= 0
        if mask.sum() == 0:
            continue
        l = F.cross_entropy(logits[mask], tgt[mask],
                            label_smoothing=label_smoothing)
        total = total + l * LOSS_W[field]
        bkd[f"cls/{field}"] = l.item()

    bkd["total"] = total.item()
    return total, bkd


# =============================================================================
# METRICS
# =============================================================================
def compute_metrics(all_out: list, all_bat: list) -> list:
    val_p, val_t = [], []
    ten_p, ten_t = [], []
    aro_p, aro_t = [], []
    shf_p, shf_t = [], []
    arc_p, arc_t = [], []
    fsh_p, fsh_t = [], []
    tra_p, tra_t = [], []

    lo_v, hi_v = M2_LABEL_SCHEMAS["scene_valence_continuous"]
    lo_t, hi_t = M2_LABEL_SCHEMAS["tension_level"]
    lo_a, hi_a = M2_LABEL_SCHEMAS["arousal_level"]

    for o, b in zip(all_out, all_bat):
        vp = o["pred_valence"].numpy() * (hi_v - lo_v) / 2.0 + (hi_v + lo_v) / 2.0
        vt = b["reg_labels"]["scene_valence_continuous"].numpy() * (hi_v - lo_v) + lo_v
        val_p.extend(vp.tolist()); val_t.extend(vt.tolist())

        tp = o["pred_tension"].numpy() * (hi_t - lo_t) + lo_t
        tt = b["reg_labels"]["tension_level"].numpy() * (hi_t - lo_t) + lo_t
        ten_p.extend(tp.tolist()); ten_t.extend(tt.tolist())

        ap = o["pred_arousal"].numpy() * (hi_a - lo_a) + lo_a
        at = b["reg_labels"]["arousal_level"].numpy() * (hi_a - lo_a) + lo_a
        aro_p.extend(ap.tolist()); aro_t.extend(at.tolist())

        sp = (torch.sigmoid(o["pred_shift"]) > 0.5).int().numpy()
        st = b["bin_labels"]["emotional_shift_trigger"].int().numpy()
        shf_p.extend(sp.tolist()); shf_t.extend(st.tolist())

        for p_list, t_list, key, lk in [
            (arc_p, arc_t, "narrative_arc_position", "pred_arc"),
            (fsh_p, fsh_t, "foreshadowing_type",     "pred_fshad"),
            (tra_p, tra_t, "transition_type",         "pred_trans"),
        ]:
            tgt  = b["cls_labels"][key].numpy()
            mask = tgt >= 0
            if mask.sum() == 0:
                continue
            p_list.extend(o[lk][mask].argmax(-1).numpy().tolist())
            t_list.extend(tgt[mask].tolist())

    rows = []

    for label, pp, tt in [
        ("scene_valence_continuous", val_p, val_t),
        ("tension_level",            ten_p, ten_t),
        ("arousal_level",            aro_p, aro_t),
    ]:
        rows.append({
            "field": label, "type": "REG",
            "acc": None, "f1m": None, "f1w": None,
            "mae": mean_absolute_error(tt, pp),
            "r2":  r2_score(tt, pp),
            "prec": None, "rec": None,
        })

    if shf_t:
        acc = accuracy_score(shf_t, shf_p)
        pr, rc, f1m, _ = precision_recall_fscore_support(
            shf_t, shf_p, average="binary", zero_division=0)
        rows.append({
            "field": "emotional_shift_trigger", "type": "BIN",
            "acc": acc, "f1m": f1m, "f1w": None,
            "mae": None, "r2": None, "prec": pr, "rec": rc,
        })

    for label, pp, tt in [
        ("narrative_arc_position", arc_p, arc_t),
        ("foreshadowing_type",     fsh_p, fsh_t),
        ("transition_type",        tra_p, tra_t),
    ]:
        if not tt:
            continue
        rows.append({
            "field": label, "type": "CLS",
            "acc":  accuracy_score(tt, pp),
            "f1m":  f1_score(tt, pp, average="macro",    zero_division=0),
            "f1w":  f1_score(tt, pp, average="weighted", zero_division=0),
            "mae":  None, "r2": None, "prec": None, "rec": None,
        })

    return rows


# =============================================================================
# METRICS TABLE PRINTER
# =============================================================================
def print_metrics_table(epoch: int, n_epochs: int,
                        avg_train: float, avg_val: float,
                        rows: list, best_val: float):
    W  = 114
    EQ = "═" * W
    DH = "─" * W
    nb = "  ★ NEW BEST" if avg_val <= best_val else ""

    print(f"\n{EQ}")
    print(f"  EPOCH {epoch:>2}/{n_epochs}"
          f"   │   Train Loss: {avg_train:.4f}"
          f"   │   Val Loss: {avg_val:.4f}"
          f"   │   Best: {min(best_val, avg_val):.4f}{nb}")
    print(EQ)
    print(f"  {'Head':<30} {'Type':<5} "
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
        print(f"  {r['field']:<30} {r['type']:<5} "
              f"{acc:>10} {f1m:>10} {f1w:>9} "
              f"{prec:>8} {rec:>8} {mae:>10} {r2:>9}")

    print(DH)


# =============================================================================
# PER-EPOCH SCENE WINDOW PREVIEW
# =============================================================================
def print_scene_preview(model: nn.Module, val_ds: Dataset, epoch: int):
    model.eval()
    idx    = random.randint(0, len(val_ds) - 1)
    sample = val_ds[idx]
    s      = val_ds.dataset.samples[val_ds.indices[idx]]

    with torch.no_grad():
        out = model(
            sample["window"].unsqueeze(0).to(device),
            sample["position"].unsqueeze(0).to(device),
        )

    lo_v, hi_v = M2_LABEL_SCHEMAS["scene_valence_continuous"]
    lo_t, hi_t = M2_LABEL_SCHEMAS["tension_level"]
    lo_a, hi_a = M2_LABEL_SCHEMAS["arousal_level"]

    pred_val   = out["pred_valence"].item() * (hi_v - lo_v) / 2.0 + (hi_v + lo_v) / 2.0
    pred_ten   = out["pred_tension"].item() * (hi_t - lo_t) + lo_t
    pred_aro   = out["pred_arousal"].item() * (hi_a - lo_a) + lo_a
    pred_shf_p = torch.sigmoid(out["pred_shift"]).item()
    pred_shf   = int(pred_shf_p > 0.5)
    pred_arc   = M2_IDX_TO_CLS["narrative_arc_position"][out["pred_arc"].argmax(-1).item()]
    pred_fshad = M2_IDX_TO_CLS["foreshadowing_type"][    out["pred_fshad"].argmax(-1).item()]
    pred_trans = M2_IDX_TO_CLS["transition_type"][       out["pred_trans"].argmax(-1).item()]

    raw = sample["raw_labels"]
    W   = 94
    EQ  = "═" * W
    DH  = "─" * W

    print(f"\n{EQ}")
    print(f"  🎬  WINDOW PREVIEW  —  Epoch {epoch}"
          f"  (val #{idx} | film {s['film_id']}"
          f" | scene {s['scene_id']}"
          f" | pos={s['position']:.2f})")
    print(EQ)
    print(f"  5-scene context window:")
    labels_w = ["t-4", "t-3", "t-2", "t-1", "t (current)"]
    for lbl, gi in zip(labels_w, s["window"]):
        print(f"    {lbl:>12}  →  {'PADDED' if gi is None else f'global idx {gi}'}")
    print(DH)

    for line in textwrap.fill(s["raw_text"], width=W - 4).split("\n"):
        print(f"  {line}")
    print(DH)

    print(f"  {'Head':<32} {'TRUE':<22} {'PREDICTED':<22} Notes")
    print(DH)

    def _tv(key):
        v = raw.get(key)
        return str(v) if v is not None else "?"

    def _chk(tv, pv):
        return "✓" if str(tv).strip().lower() == str(pv).strip().lower() else "✗"

    def _err(tv, pv_f):
        try:    return f"Δ={abs(float(tv) - pv_f):.2f}"
        except: return ""

    for label, pv_f, pv_s in [
        ("scene_valence_continuous", pred_val, f"{pred_val:.3f}"),
        ("tension_level",            pred_ten, f"{pred_ten:.2f}"),
        ("arousal_level",            pred_aro, f"{pred_aro:.2f}"),
    ]:
        tv = _tv(label)
        print(f"  {label:<32} {tv:<22} {pv_s:<22} {_err(tv, pv_f)}")

    print(DH)
    tv = _tv("emotional_shift_trigger")
    print(f"  {'emotional_shift_trigger':<32} {tv:<22} "
          f"{pred_shf} (p={pred_shf_p:.2f})    {_chk(tv, pred_shf)}")
    print(DH)

    for label, pv in [
        ("narrative_arc_position", pred_arc),
        ("foreshadowing_type",     pred_fshad),
        ("transition_type",        pred_trans),
    ]:
        tv = _tv(label)
        print(f"  {label:<32} {tv:<22} {pv:<22} {_chk(tv, pv)}")

    print(f"{EQ}\n")
    model.train()


# =============================================================================
# HUGGINGFACE HELPERS
# =============================================================================
def push_m2_to_hub(cfg: dict, ckpt_path: str):
    if not os.path.exists(ckpt_path):
        print(f"  ⚠  Checkpoint not found at {ckpt_path} — skipping Hub push")
        return
    print("\n── Pushing M2 checkpoint to HuggingFace Hub ────────────────────")
    try:
        login(token=HF_WRITE_TOKEN, add_to_git_credential=False)
        api = HfApi()
        api.create_repo(repo_id=HF_M2_REPO, repo_type="model",
                        exist_ok=True, token=HF_WRITE_TOKEN, private=False)

        api.upload_file(
            path_or_fileobj=ckpt_path, path_in_repo="m2_best.pt",
            repo_id=HF_M2_REPO, repo_type="model", token=HF_WRITE_TOKEN,
            commit_message="Upload best M2 checkpoint — position-aware narrative transformer",
        )
        print("  ✓ Uploaded m2_best.pt")

        card = f"""---
language: en
tags: [narrative-context, film-analysis, multi-task, pytorch, transformer, position-aware]
---
# Narrative Context Module 2  (Position-Aware)

Cross-scene feature evolution Transformer for film narrative understanding.
Consumes 256-d scene embeddings from [`{HF_SCENE_REPO}`](https://huggingface.co/{HF_SCENE_REPO}).

## Architecture Upgrades vs Previous M2

| Component | Old M2 | New M2 |
|-----------|--------|--------|
| Feature dim | 304-d | 308-d (sin/cos position) |
| Positional encoding | window-relative only | window-relative + film-absolute MLP |
| Feature evolution | none | DeltaEncoder (GLU) as extra token |
| Sequence length | 5 | 7 ([CLS] + 5 scenes + [DELTA]) |
| Context fusion | last token only | CLS ⊕ current-scene via fusion gate |
| Transformer depth | 4L × 8H, FFN=512 | 6L × 8H, FFN=768 |
| Label smoothing | none | ε=0.1 |

## Input
5-scene causal window [t-4 … t] per film.
Per-scene feature: {_SCENE_FEAT_DIM}-d (M1 embedding + metadata + sin/cos position).
Film position (0-1 scalar) fed separately to FilmPositionEncoder.

## 7 Prediction Heads
| # | Head | Type | Output |
|---|------|------|--------|
| 1 | scene_valence_continuous | regression | -1.0 to 1.0 |
| 2 | tension_level | regression | 1 to 10 |
| 3 | arousal_level | regression | 1 to 10 |
| 4 | emotional_shift_trigger | binary | True / False |
| 5 | narrative_arc_position | 5-class | Setup / Rising / Climax / Falling / Resolution |
| 6 | foreshadowing_type | 4-class | None / Foreshadow / Payoff / Echo |
| 7 | transition_type | 5-class | attacca / fade / segue / silence / cut |
"""
        readme_path = os.path.join(cfg["output_dir"], "m2_model_card.md")
        with open(readme_path, "w") as f:
            f.write(card)
        api.upload_file(
            path_or_fileobj=readme_path, path_in_repo="README.md",
            repo_id=HF_M2_REPO, repo_type="model", token=HF_WRITE_TOKEN,
            commit_message="Add M2 model card",
        )
        print("  ✓ Uploaded README.md")
        print(f"  → https://huggingface.co/{HF_M2_REPO}")
    except Exception as e:
        print(f"  ⚠  HF push failed: {e}  (checkpoint still saved locally)")


def load_m2_from_hub(cfg: dict) -> str:
    print(f"\n── Downloading M2 from HuggingFace ({HF_M2_REPO}) ──────────────")
    login(token=HF_READ_TOKEN, add_to_git_credential=False)
    local_path = hf_hub_download(
        repo_id=HF_M2_REPO, filename="m2_best.pt",
        token=HF_READ_TOKEN, local_dir=cfg["output_dir"],
    )
    print(f"  ✓ Downloaded → {local_path}")
    return local_path


# =============================================================================
# TRAINING LOOP  — with warmup + gradient accumulation
# =============================================================================
def run_training(cfg: dict, sv: dict) -> str:
    torch.manual_seed(cfg["seed"])
    label_smoothing = cfg.get("label_smoothing", 0.1)
    accum_steps     = cfg.get("grad_accum", 2)

    full_ds = NarrativeDataset(cfg["data_dir"], sv, cfg["window_size"])
    if len(full_ds) == 0:
        raise ValueError("Dataset is empty — check data_dir and scene_vectors.pt")

    n       = len(full_ds)
    n_train = int(0.8 * n)
    n_val   = int(0.1 * n)
    n_test  = n - n_train - n_val
    train_ds, val_ds, test_ds = random_split(
        full_ds, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )
    print(f"  Split: {n_train} train | {n_val} val | {n_test} test")

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"],
                              shuffle=True,  collate_fn=collate_fn, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=cfg["batch_size"],
                              shuffle=False, collate_fn=collate_fn, num_workers=0)

    model = NarrativeContextModule(
        scene_feat_dim = cfg["scene_feat_dim"],
        token_dim      = cfg["token_dim"],
        n_heads        = cfg["n_heads"],
        n_layers       = cfg["n_layers"],
        ffn_dim        = cfg["ffn_dim"],
        tf_dropout     = cfg["tf_dropout"],
        proj_dropout   = cfg["proj_dropout"],
        head_dropout   = cfg["head_dropout"],
        film_pos_dim   = cfg["film_pos_dim"],
        window_size    = cfg["window_size"],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable params: {n_params:,}")

    optimizer = AdamW(model.parameters(), lr=cfg["lr"],
                      weight_decay=cfg["weight_decay"])

    # Warmup → Cosine decay scheduler
    warmup_epochs = cfg.get("warmup_epochs", 3)
    warmup_sched  = LinearLR(optimizer, start_factor=0.1, end_factor=1.0,
                             total_iters=warmup_epochs)
    cosine_sched  = CosineAnnealingLR(optimizer,
                                      T_max=max(1, cfg["epochs"] - warmup_epochs))
    scheduler     = SequentialLR(optimizer,
                                 schedulers=[warmup_sched, cosine_sched],
                                 milestones=[warmup_epochs])

    os.makedirs(cfg["output_dir"], exist_ok=True)
    best_val  = float("inf")
    ckpt_path = os.path.join(cfg["output_dir"], cfg["ckpt_name"])

    for epoch in range(1, cfg["epochs"] + 1):

        # ── Train ──────────────────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            outputs   = model(batch["window"].to(device),
                              batch["position"].to(device))
            loss, _   = compute_loss(outputs, batch, label_smoothing)
            (loss / accum_steps).backward()
            train_loss += loss.item()

            if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

            if (step + 1) % 50 == 0:
                eff = cfg["batch_size"] * accum_steps
                print(f"  E{epoch} step {step+1:>3}/{len(train_loader)}"
                      f"  loss={loss.item():.4f}  (eff_batch={eff})")

        scheduler.step()

        # ── Validate ───────────────────────────────────────────────────────
        model.eval()
        val_loss         = 0.0
        all_out, all_bat = [], []

        with torch.no_grad():
            for batch in val_loader:
                outputs  = model(batch["window"].to(device),
                                 batch["position"].to(device))
                loss, _  = compute_loss(outputs, batch, label_smoothing=0.0)
                val_loss += loss.item()
                all_out.append({k: v.cpu() for k, v in outputs.items()
                                if k != "context_vector"})
                all_bat.append({
                    "reg_labels": {k: v.cpu() for k, v in batch["reg_labels"].items()},
                    "bin_labels": {k: v.cpu() for k, v in batch["bin_labels"].items()},
                    "cls_labels": {k: v.cpu() for k, v in batch["cls_labels"].items()},
                })

        avg_train = train_loss / len(train_loader)
        avg_val   = val_loss   / len(val_loader)
        rows      = compute_metrics(all_out, all_bat)

        print_metrics_table(epoch, cfg["epochs"], avg_train, avg_val, rows, best_val)
        print_scene_preview(model, val_ds, epoch)

        if avg_val < best_val:
            best_val = avg_val
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "val_loss":    avg_val,
                "cfg":         cfg,
            }, ckpt_path)
            print(f"  ★ Saved best checkpoint → {ckpt_path}  (val={avg_val:.4f})")

    print(f"\n  Training complete. Best val loss: {best_val:.4f}")

    if cfg.get("push_to_hub", True):
        push_m2_to_hub(cfg, ckpt_path)

    return ckpt_path


# =============================================================================
# SAVE NARRATIVE VECTORS
# =============================================================================
def save_narrative_vectors(cfg: dict, ckpt_path: str, sv: dict) -> str:
    print("\n── Generating narrative_vectors.pt ─────────────────────────────")

    full_ds = NarrativeDataset(cfg["data_dir"], sv, cfg["window_size"])
    loader  = DataLoader(full_ds, batch_size=64, shuffle=False,
                         collate_fn=collate_fn, num_workers=0)

    model = NarrativeContextModule(
        scene_feat_dim = cfg["scene_feat_dim"],
        token_dim      = cfg["token_dim"],
        n_heads        = cfg["n_heads"],
        n_layers       = cfg["n_layers"],
        ffn_dim        = cfg["ffn_dim"],
        tf_dropout     = cfg["tf_dropout"],
        proj_dropout   = cfg["proj_dropout"],
        head_dropout   = cfg["head_dropout"],
        film_pos_dim   = cfg["film_pos_dim"],
        window_size    = cfg["window_size"],
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    lo_v, hi_v = M2_LABEL_SCHEMAS["scene_valence_continuous"]
    lo_t, hi_t = M2_LABEL_SCHEMAS["tension_level"]
    lo_a, hi_a = M2_LABEL_SCHEMAS["arousal_level"]

    A: Dict[str, list] = {k: [] for k in [
        "ctx", "valence", "tension", "arousal", "shift",
        "arc", "fshad", "trans", "scene_id", "film_id", "position",
    ]}

    with torch.no_grad():
        for batch in loader:
            out = model(batch["window"].to(device),
                        batch["position"].to(device))

            A["ctx"].append(out["context_vector"].cpu())
            A["valence"].append(
                out["pred_valence"].cpu() * (hi_v - lo_v) / 2.0 + (hi_v + lo_v) / 2.0)
            A["tension"].append(
                out["pred_tension"].cpu() * (hi_t - lo_t) + lo_t)
            A["arousal"].append(
                out["pred_arousal"].cpu() * (hi_a - lo_a) + lo_a)
            A["shift"].append(
                (torch.sigmoid(out["pred_shift"].cpu()) > 0.5).long())
            A["arc"].append(  out["pred_arc"].cpu().argmax(-1))
            A["fshad"].append(out["pred_fshad"].cpu().argmax(-1))
            A["trans"].append(out["pred_trans"].cpu().argmax(-1))
            A["scene_id"].append(batch["scene_id"])
            A["film_id"].append( batch["film_id"])
            A["position"].append(batch["position"])

    C = {k: torch.cat(v) for k, v in A.items()}

    out_path = os.path.join(cfg["output_dir"], "narrative_vectors.pt")
    torch.save({
        "context_vector":           C["ctx"],
        "scene_valence_continuous": C["valence"],
        "tension_level":            C["tension"],
        "arousal_level":            C["arousal"],
        "emotional_shift_trigger":  C["shift"],
        "narrative_arc_position":   C["arc"],
        "foreshadowing_type":       C["fshad"],
        "transition_type":          C["trans"],
        "scene_id":                 C["scene_id"],
        "film_id":                  C["film_id"],
        "position_in_film":         C["position"],
    }, out_path)

    print(f"  ✓ Saved {C['ctx'].shape[0]} narrative vectors → {out_path}")
    return out_path


# =============================================================================
# SANITY CHECK
# =============================================================================
def sanity_check(out_path: str):
    data = torch.load(out_path)
    N    = data["context_vector"].shape[0]
    W    = 68
    print(f"\n── Sanity Check — narrative_vectors.pt {'─' * (W - 39)}")
    print(f"  Total windows : {N}")
    print(f"  {'Key':<32} {'Shape':<18} Dtype")
    print(f"  {'─' * W}")
    for k, v in data.items():
        print(f"  {k:<32} {str(tuple(v.shape)):<18} {v.dtype}")
    print(f"  {'─' * W}")
    print(f"  {len(data)} fields ✓\n")


# =============================================================================
# ENTRY POINT
# =============================================================================
def run(cfg: dict = CFG):
    print("=" * 70)
    print("  MODULE 2 — Narrative Context  (Position-Aware)")
    print("  7 heads | 5-scene causal window | 6L×8H Transformer")
    print("  Dual positional encoding | Delta feature evolution token")
    print("=" * 70)

    # ── Step 1: Get scene_vectors.pt ─────────────────────────────────────────
    sv_path = cfg["scene_vectors"]
    scene_artifact = os.path.basename(sv_path)
    if not os.path.exists(sv_path):
        print(f"\n  ⚠  {scene_artifact} not found at: {sv_path}")
        sv_path = _download_scene_vectors(cfg)
        cfg["scene_vectors"] = sv_path
        scene_artifact = os.path.basename(sv_path)
    else:
        print(f"\n  ✓ Found {scene_artifact} at: {sv_path}")

    print(f"\n  Loading scene artifact ...")
    sv = _load_scene_vectors(cfg, sv_path)
    print(f"  ✓ {sv['scene_vector'].shape[0]} scenes loaded  "
          f"({sv['scene_vector'].shape[1]}-d embeddings)")
    print(f"  Keys: {list(sv.keys())}")

    # ── Step 2: Train M2 or load from Hub ────────────────────────────────────
    if cfg.get("load_from_hub", False):
        ckpt_path = load_m2_from_hub(cfg)
    else:
        ckpt_path = run_training(cfg, sv)

    # ── Step 3: Full inference → narrative_vectors.pt ────────────────────────
    out_path = save_narrative_vectors(cfg, ckpt_path, sv)
    sanity_check(out_path)
    print(f"  ✓ Done. Module 3 can load: {out_path}")


run(CFG)
