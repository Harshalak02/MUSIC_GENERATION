"""
Module 1 — Scene Perception  (Kaggle-ready, GPU)
=================================================
NEW ARCHITECTURE: Uses pre-computed DeBERTa-v3-small embeddings from Module 0 v8
  Module 0 HF Repo : wrathofgod/movie-scene-module0-v8
  Input            : module0 scene embeddings  (loaded via HF or local .pt)
  Saves            : /kaggle/working/scene_vectors.pt   ← consumed by Module 2
  Pushes           : best checkpoint → HuggingFace Hub  (wrathofgod/scene-perception-m1-unfreeze)

WHY THIS ARCHITECTURE?
  Module 0 v8 (DeBERTa-v3-small) is a strong scene-level text encoder trained
  specifically on movie scene data with supervised contrastive + MLM objectives.
  Rather than re-encoding with a weaker backbone, Module 1 consumes frozen
  Module-0 embeddings and runs a dedicated multi-head prediction network on top.
  This gives:
    • Better upstream representations (domain-adapted DeBERTa-v3-small)
    • Faster training (no large backbone to fine-tune in M1)
    • Clean separation of concerns: M0 encodes, M1 classifies
  actual backbone hidden size = 768 (deberta-v2-base weights in v8 repo)

HEADS — exactly 11, all scene-level
-------------------------------------
  Classification × 6
    emotional_valence        4-class  Positive_Uplifting | Neutral_Complex |
                                      Tension_Action | Negative_Distressing
    conflict_nature          6-class  Physical_Danger | Psychological_Tension |
                                      Interpersonal_Conflict | Moral_Dilemma |
                                      Environmental_Threat | Unknown_Threat
    acoustic_space           6-class  Interior_Small | Interior_Large |
                                      Outdoor_Natural | Outdoor_Urban |
                                      Vehicle | Abstract
    reality_layer            5-class  Present | Memory | Dream |
                                      Internal | Distorted
    score_dynamic_shape      4-class  Build_Release | Sustained |
                                      Sudden_Drop | Flat
    scene_interaction_tone   5-class  Conflict | Bonding | Expository |
                                      Negotiation | Reflective

  Regression × 4
    pacing_intensity         float  1.0 – 10.0
    action_intensity         float  0.0 – 10.0
    scene_tension_raw        float  1.0 – 10.0
    scene_arousal            float  0.0 – 1.0

  Multi-label × 1
    emotion_tags             7-hot   Anger | Joy | Sadness | Fear |
                                     Disgust | Surprise | Neutral

Output dict saved to scene_vectors.pt
--------------------------------------
  scene_vector            (N, 256)  float32  — 256-d embedding for M2
  emotional_valence       (N,)      int64    — class index
  conflict_nature         (N,)      int64
  acoustic_space          (N,)      int64
  reality_layer           (N,)      int64
  score_dynamic_shape     (N,)      int64
  scene_interaction_tone  (N,)      int64
  pacing_norm             (N,)      float32  — normalised 0-1
  action_norm             (N,)      float32
  tension_norm            (N,)      float32
  arousal_score           (N,)      float32
  emotion_tags_probs      (N, 7)    float32  — sigmoid probabilities
  dominant_emotion        (N,)      int64    — argmax of emotion_tags_probs
  scene_id                (N,)      int64
  film_id                 (N,)      int64
  position_in_film        (N,)      float32  0-1
  int_ext                 (N,)      int64    0=INT 1=EXT 2=unknown
  day_night               (N,)      int64    0=DAY 1=NIGHT 2=unknown
"""

# ── Standard library ──────────────────────────────────────────────────────────
import os, re, json, glob, warnings, textwrap, random
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ── PyTorch ───────────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split, TensorDataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

# ── HuggingFace ───────────────────────────────────────────────────────────────
from transformers import AutoTokenizer, AutoModel
from huggingface_hub import HfApi, login, hf_hub_download, snapshot_download

# ── Sklearn ───────────────────────────────────────────────────────────────────
from sklearn.metrics import (
    accuracy_score, f1_score, mean_absolute_error, r2_score
)

warnings.filterwarnings("ignore")

# =============================================================================
# HUGGINGFACE CREDENTIALS
# =============================================================================
HF_READ_TOKEN   = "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"
HF_WRITE_TOKEN  = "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"
HF_REPO_M1      = "wrathofgod/scene-perception-m1-unfreeze-deberta-small"
HF_REPO_M0      = "wrathofgod/movie-scene-module0-v8"   # ← v8: deberta-v3-small backbone

# =============================================================================
# CONFIG
# =============================================================================
CFG = dict(
    data_dir        = "/kaggle/input/datasets/donbosoc/extended-movie-dataset",
    output_dir      = "/kaggle/working",
    ckpt_name       = "m1_best.pt",

    # ── Module 0 embedding settings ──────────────────────────────────────────
    # Tokenizer + weights both come from wrathofgod/movie-scene-module0-v8 on HF.
    # v8 backbone saved with hidden size = 768 (deberta-v2-base weights).
    # NOTE: Module 0 v8 exports a 256-d projected embedding via its proj heads,
    #       but Module 1 attaches to the raw [CLS] hidden state (768-d) for
    #       maximum flexibility when fine-tuning the last DeBERTa layers.
    m0_repo_id      = HF_REPO_M0,
    m0_embed_dim    = 768,    # actual hidden size of the saved backbone (768-d)
    m0_max_length   = 128,    # match v8 training max_length for best compatibility

    # ── Partial DeBERTa unfreezing ────────────────────────────────────────────
    # How many of DeBERTa's LAST transformer layers to unfreeze and fine-tune.
    # Set to 0 to freeze all of DeBERTa (pure head-only training).
    # 2 layers ≈ 14M params — OOM-safe on 16GB GPU with batch_size=8 + grad_checkpoint
    layers_to_unfreeze = 1,
    lr_deberta         = 1e-5,   # much smaller LR for the unfrozen layers
    grad_checkpoint    = True,   # trade compute for memory — recomputes activations on backward
    grad_accum_steps   = 4,      # accumulate 4 micro-steps → effective batch = 32

    # ── Module 1 head network settings ───────────────────────────────────────
    embed_dim       = 256,    # MUST stay 256 — M2 contract (projection output)
    hidden_dim      = 512,    # intermediate trunk width (768→512→256)
    dropout         = 0.3,
    epochs          = 20,
    batch_size      = 8,      # OOM-safe with live DeBERTa on 16GB GPU
    lr              = 1e-3,   # head network LR
    weight_decay    = 1e-2,
    T0              = 10,     # CosineAnnealingWarmRestarts period
    seed            = 42,

    push_to_hub     = True,
    load_from_hub   = False,  # set True to skip training, load M1 from Hub

    # ── Pre-extraction cache ──────────────────────────────────────────────────
    # Used ONLY when layers_to_unfreeze == 0 (fully frozen DeBERTa).
    # When any DeBERTa layers are unfrozen, embeddings change every epoch
    # so caching is skipped automatically and DeBERTa runs live each batch.
    cache_m0_embeds = True,
    cache_path      = "/kaggle/working/m0_embeddings_cache.pt",
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# =============================================================================
# LABEL SCHEMAS
# =============================================================================
LABEL_SCHEMAS: Dict = {
    "emotional_valence": [
        "Positive_Uplifting", "Neutral_Complex",
        "Tension_Action",     "Negative_Distressing",
    ],
    "conflict_nature": [
        "Physical_Danger",        "Psychological_Tension",
        "Interpersonal_Conflict", "Moral_Dilemma",
        "Environmental_Threat",   "Unknown_Threat",
    ],
    "acoustic_space": [
        "Interior_Small", "Interior_Large",
        "Outdoor_Natural", "Outdoor_Urban",
        "Vehicle",         "Abstract",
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
    "scene_arousal":     (0.0,  1.0),
    "emotion_tags": [
        "Anger", "Joy", "Sadness", "Fear", "Disgust", "Surprise", "Neutral",
    ],
}

CLS_HEADS = [
    "emotional_valence", "conflict_nature", "acoustic_space",
    "reality_layer",     "score_dynamic_shape", "scene_interaction_tone",
]
REG_HEADS = ["pacing_intensity", "action_intensity", "scene_tension_raw", "scene_arousal"]
ML_HEADS  = ["emotion_tags"]

CLS_SIZES  = {k: len(LABEL_SCHEMAS[k]) for k in CLS_HEADS}
ML_SIZES   = {k: len(LABEL_SCHEMAS[k]) for k in ML_HEADS}
CLS_TO_IDX = {k: {v: i for i, v in enumerate(LABEL_SCHEMAS[k])} for k in CLS_HEADS}
IDX_TO_CLS = {k: {i: v for i, v in enumerate(LABEL_SCHEMAS[k])} for k in CLS_HEADS}
ML_TO_IDX  = {k: {v: i for i, v in enumerate(LABEL_SCHEMAS[k])} for k in ML_HEADS}
IDX_TO_ML  = {k: {i: v for i, v in enumerate(LABEL_SCHEMAS[k])} for k in ML_HEADS}

OPTIONAL_CLS = {"conflict_nature", "reality_layer", "score_dynamic_shape", "emotional_valence"}


# =============================================================================
# NORMALISATION
# =============================================================================
def norm(value: float, field: str) -> float:
    lo, hi = LABEL_SCHEMAS[field]
    return max(0.0, min(1.0, (float(value) - lo) / (hi - lo)))

def denorm(norm_val: float, field: str) -> float:
    lo, hi = LABEL_SCHEMAS[field]
    return float(norm_val) * (hi - lo) + lo


# =============================================================================
# SCENE HEADER PARSER
# =============================================================================
_INT_EXT_RE   = re.compile(r'\b(INT|EXT|I/E|E/I)\b', re.IGNORECASE)
_DAY_NIGHT_RE = re.compile(
    r'\b(DAY|NIGHT|DAWN|DUSK|CONTINUOUS|LATER|MORNING|EVENING)\b', re.IGNORECASE
)
_DAY_SYNONYMS   = {"DAY", "DAWN", "MORNING"}
_NIGHT_SYNONYMS = {"NIGHT", "DUSK", "EVENING"}


def parse_scene_header(header: str) -> Tuple[int, int]:
    ie_m = _INT_EXT_RE.search(header or "")
    dn_m = _DAY_NIGHT_RE.search(header or "")
    int_ext = (0 if ie_m.group(1).upper() == "INT" else 1) if ie_m else 2
    if dn_m:
        tok = dn_m.group(1).upper()
        day_night = 0 if tok in _DAY_SYNONYMS else (
                    1 if tok in _NIGHT_SYNONYMS else 2)
    else:
        day_night = 2
    return int_ext, day_night


# =============================================================================
# DATASET  — raw text + labels (for M0 embedding extraction)
# =============================================================================
class SceneDataset(Dataset):
    """
    Reads JSON files and tokenises with the Module-0 DeBERTa-v2 tokeniser.
    Used for two purposes:
      1) Extract M0 embeddings once (cache them to disk)
      2) Provide label tensors for training the M1 head network
    """

    def __init__(self, data_dir: str, tokenizer, max_length: int = 512):
        self.tokenizer  = tokenizer
        self.max_length = max_length
        self.samples: List[dict] = []

        json_files = sorted(
            glob.glob(os.path.join(data_dir, "**/*.json"), recursive=True)
            or glob.glob(os.path.join(data_dir, "*.json"))
        )
        print(f"  Found {len(json_files)} JSON file(s) in {data_dir}")

        skipped = 0
        for film_id, fpath in enumerate(json_files):
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            scenes = (data.get("annotations", [])
                      if isinstance(data, dict) else data)
            total_scenes = (data.get("total_scenes", len(scenes))
                            if isinstance(data, dict) else len(scenes))
            for scene in scenes:
                s = self._parse(scene, film_id, total_scenes)
                if s is None:
                    skipped += 1
                else:
                    self.samples.append(s)

        print(f"  Loaded {len(self.samples)} scenes | skipped {skipped}")

    def _parse(self, scene: dict, film_id: int, total_scenes: int) -> Optional[dict]:
        text = scene.get("scene_text", "").strip()
        if not text:
            return None
        try:
            cls_labels = {}
            for field in CLS_HEADS:
                val = scene.get(field)
                if val not in CLS_TO_IDX[field]:
                    if field in OPTIONAL_CLS:
                        cls_labels[field] = -1
                        continue
                    return None
                cls_labels[field] = CLS_TO_IDX[field][val]

            reg_labels = {}
            for field in REG_HEADS:
                val = scene.get(field)
                if val is None:
                    return None
                reg_labels[field] = norm(float(val), field)

            ml_labels = {}
            for field in ML_HEADS:
                raw = scene.get(field, [])
                if isinstance(raw, str):
                    raw = [x.strip() for x in raw.split(",")]
                vec = torch.zeros(ML_SIZES[field])
                for tag in raw:
                    idx = ML_TO_IDX[field].get(tag)
                    if idx is not None:
                        vec[idx] = 1.0
                ml_labels[field] = vec

            scene_id    = int(scene.get("scene_id", 0))
            position    = scene_id / max(total_scenes, 1)
            int_ext, dn = parse_scene_header(scene.get("scene_header", ""))

            return {
                "text":         text,
                "cls_labels":   cls_labels,
                "reg_labels":   reg_labels,
                "ml_labels":    ml_labels,
                "scene_id":     scene_id,
                "film_id":      film_id,
                "position":     position,
                "int_ext":      int_ext,
                "day_night":    dn,
                "raw_cls":      {f: scene.get(f, "?")   for f in CLS_HEADS},
                "raw_reg":      {f: scene.get(f, None)  for f in REG_HEADS},
                "raw_ml":       {f: scene.get(f, [])    for f in ML_HEADS},
                "text_preview": text[:400],
            }
        except (TypeError, ValueError, KeyError):
            return None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s   = self.samples[idx]
        enc = self.tokenizer(
            s["text"], max_length=self.max_length,
            truncation=True, padding="max_length", return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "cls_labels":     {k: torch.tensor(v, dtype=torch.long)
                               for k, v in s["cls_labels"].items()},
            "reg_labels":     {k: torch.tensor(v, dtype=torch.float32)
                               for k, v in s["reg_labels"].items()},
            "ml_labels":      s["ml_labels"],
            "scene_id":       torch.tensor(s["scene_id"],  dtype=torch.long),
            "film_id":        torch.tensor(s["film_id"],   dtype=torch.long),
            "position":       torch.tensor(s["position"],  dtype=torch.float32),
            "int_ext":        torch.tensor(s["int_ext"],   dtype=torch.long),
            "day_night":      torch.tensor(s["day_night"], dtype=torch.long),
            "raw_cls":        s["raw_cls"],
            "raw_reg":        s["raw_reg"],
            "raw_ml":         s["raw_ml"],
            "text_preview":   s["text_preview"],
        }


def collate_fn(batch: List[dict]) -> dict:
    return {
        "input_ids":      torch.stack([b["input_ids"]      for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "cls_labels":     {k: torch.stack([b["cls_labels"][k] for b in batch])
                           for k in CLS_HEADS},
        "reg_labels":     {k: torch.stack([b["reg_labels"][k] for b in batch])
                           for k in REG_HEADS},
        "ml_labels":      {k: torch.stack([b["ml_labels"][k]  for b in batch])
                           for k in ML_HEADS},
        "scene_id":       torch.stack([b["scene_id"]  for b in batch]),
        "film_id":        torch.stack([b["film_id"]   for b in batch]),
        "position":       torch.stack([b["position"]  for b in batch]),
        "int_ext":        torch.stack([b["int_ext"]   for b in batch]),
        "day_night":      torch.stack([b["day_night"] for b in batch]),
        "raw_cls":        [b["raw_cls"]      for b in batch],
        "raw_reg":        [b["raw_reg"]      for b in batch],
        "raw_ml":         [b["raw_ml"]       for b in batch],
        "text_preview":   [b["text_preview"] for b in batch],
    }


# =============================================================================
# MODULE 0 LOCAL DIR  — download once, reuse everywhere (tokenizer + encoder)
# =============================================================================
_M0_LOCAL_DIR: Optional[str] = None   # module-level cache of the local path

def get_m0_local_dir(cfg: dict) -> str:
    """
    Downloads wrathofgod/movie-scene-module0 from HF once per process.
    Returns the local directory path (contains tokenizer + model.safetensors).
    Subsequent calls return the cached path without re-downloading.
    """
    global _M0_LOCAL_DIR
    if _M0_LOCAL_DIR is not None:
        return _M0_LOCAL_DIR

    print(f"\n── Downloading Module-0 repo: {cfg['m0_repo_id']} ──────────────")
    login(token=HF_READ_TOKEN, add_to_git_credential=False)
    local_dir = snapshot_download(
        repo_id=cfg["m0_repo_id"],
        token=HF_READ_TOKEN,
        ignore_patterns=["module0_best.pt"],   # skip full checkpoint; keep model.safetensors
    )
    print(f"  ✓ Downloaded → {local_dir}")
    _M0_LOCAL_DIR = local_dir
    return local_dir


# =============================================================================
# MODULE 0 ENCODER  — loads the DeBERTa-v2 checkpoint from HF
#                     Supports partial layer unfreezing for fine-tuning
# =============================================================================
class Module0Encoder(nn.Module):
    """
    Wraps the Module-0 DeBERTa-v3-small backbone from wrathofgod/movie-scene-module0-v8.

    v8 saves the full MLM model (AutoModelForMaskedLM) to the backbone directory.
    We load it with AutoModel to get just the encoder (no MLM head), which gives
    the raw hidden states we need for Module 1's head network.

    Freezing strategy (controlled by cfg['layers_to_unfreeze']):
      layers_to_unfreeze = 0  → entire DeBERTa frozen  (fast, head-only)
      layers_to_unfreeze = N  → last N transformer layers unfrozen
                                early layers (generic language) stay frozen
                                unfrozen layers adapt to movie-scene domain

    The unfrozen layers are trained with a much smaller LR (cfg['lr_deberta'])
    than the head network (cfg['lr']) to avoid destroying pretrained weights.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        local_dir        = get_m0_local_dir(cfg)
        # v8 checkpoint is saved via save_pretrained (MLM model), so we load
        # the base encoder with AutoModel (ignore_mismatched_sizes handles the
        # absent lm_head weights cleanly).
        self.encoder     = AutoModel.from_pretrained(local_dir, ignore_mismatched_sizes=True)
        self.hidden_size = self.encoder.config.hidden_size   # 768 (actual backbone hidden size)

        # ── Step 1: Freeze everything ────────────────────────────────────────
        for p in self.encoder.parameters():
            p.requires_grad = False

        # ── Step 2: Selectively unfreeze last N transformer layers ───────────
        n_unfreeze = cfg.get("layers_to_unfreeze", 0)
        if n_unfreeze > 0:
            # DeBERTa-v2 stores transformer layers at encoder.layer
            deberta_layers = self.encoder.encoder.layer
            total_layers   = len(deberta_layers)
            unfreeze_from  = max(0, total_layers - n_unfreeze)

            for layer in deberta_layers[unfreeze_from:]:
                for p in layer.parameters():
                    p.requires_grad = True

            # Also unfreeze the final LayerNorm if present
            if hasattr(self.encoder, "encoder") and hasattr(self.encoder.encoder, "LayerNorm"):
                for p in self.encoder.encoder.LayerNorm.parameters():
                    p.requires_grad = True

            n_trainable = sum(p.numel() for p in self.encoder.parameters() if p.requires_grad)

            # Gradient checkpointing: recomputes activations on backward
            # instead of storing them. Cuts activation memory ~60-70%
            # at cost of ~20% extra compute. Essential when DeBERTa unfrozen.
            if cfg.get("grad_checkpoint", True):
                self.encoder.gradient_checkpointing_enable()
                gc_str = " | grad_checkpoint=ON"
            else:
                gc_str = ""

            print(f"  ✓ Encoder loaded | hidden_size={self.hidden_size}{gc_str}")
            print(f"    Layers unfrozen : last {n_unfreeze} of {total_layers} "
                  f"(layers {unfreeze_from}–{total_layers - 1})")
            print(f"    Trainable DeBERTa params : {n_trainable:,}")
        else:
            print(f"  ✓ Encoder loaded | hidden_size={self.hidden_size} | fully frozen")

    def deberta_parameters(self):
        """Returns only the unfrozen DeBERTa parameters (for separate optimizer group)."""
        return [p for p in self.encoder.parameters() if p.requires_grad]

    def forward(self, input_ids, attention_mask) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # v8 backbone is saved in bf16; cast to float32 so the float32 head
        # network (trunk, cls/reg/ml heads) receives the expected dtype.
        return out.last_hidden_state[:, 0, :].float()   # (B, 768)  [CLS] token


# =============================================================================
# EMBEDDING EXTRACTION  — runs M0 over all scenes, caches result
# NOTE: caching is only used when layers_to_unfreeze == 0 (fully frozen).
#       When DeBERTa layers are being fine-tuned, embeddings change every
#       epoch so live inference is used instead (no cache).
# =============================================================================
def extract_m0_embeddings(cfg: dict, full_ds: SceneDataset,
                           m0: Optional["Module0Encoder"] = None) -> torch.Tensor:
    """
    Extracts 768-d [CLS] embeddings for every scene.

    If layers_to_unfreeze == 0:  result cached to disk, reused on next run.
    If layers_to_unfreeze  > 0:  always runs live (weights change each epoch).

    Pass an existing Module0Encoder as `m0` to avoid re-loading weights.
    Returns: Tensor (N, 768)
    """
    cache_path  = cfg["cache_path"]
    fine_tuning = cfg.get("layers_to_unfreeze", 0) > 0

    # Return cache only when DeBERTa is fully frozen
    if not fine_tuning and cfg.get("cache_m0_embeds", True) and os.path.exists(cache_path):
        print(f"\n  ✓ Loading cached M0 embeddings from {cache_path}")
        return torch.load(cache_path, map_location="cpu")

    print("\n── Extracting Module-0 embeddings ──────────────────────────────")
    owns_m0 = m0 is None
    if owns_m0:
        m0 = Module0Encoder(cfg).to(device)

    m0.eval()
    loader = DataLoader(
        full_ds, batch_size=64, shuffle=False,
        collate_fn=collate_fn, num_workers=0,
    )

    all_embeds = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            emb = m0(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            all_embeds.append(emb.cpu())
            if (i + 1) % 10 == 0:
                print(f"  Extracted {(i+1)*64} / {len(full_ds)} scenes...")

    embeddings = torch.cat(all_embeds, dim=0)   # (N, 768)
    print(f"  ✓ Embeddings shape: {embeddings.shape}")

    # Only cache when fully frozen (embeddings are static)
    if not fine_tuning and cfg.get("cache_m0_embeds", True):
        torch.save(embeddings, cache_path)
        print(f"  ✓ Cached → {cache_path}")

    if owns_m0:
        del m0
        torch.cuda.empty_cache()

    return embeddings


# =============================================================================
# LABEL TENSOR BUILDER  — packs all labels from SceneDataset into tensors
#                         indexed the same way as the embeddings
# =============================================================================
def build_label_tensors(full_ds: SceneDataset) -> dict:
    """
    Iterates once over the dataset and stacks all label tensors.
    Returns a dict of (N, ...) tensors ready for TensorDataset slicing.
    """
    cls_lists = {k: [] for k in CLS_HEADS}
    reg_lists = {k: [] for k in REG_HEADS}
    ml_lists  = {k: [] for k in ML_HEADS}
    meta_lists = {
        "scene_id": [], "film_id": [], "position": [],
        "int_ext": [], "day_night": [],
    }

    for sample in full_ds:
        for k in CLS_HEADS:
            cls_lists[k].append(sample["cls_labels"][k])
        for k in REG_HEADS:
            reg_lists[k].append(sample["reg_labels"][k])
        for k in ML_HEADS:
            ml_lists[k].append(sample["ml_labels"][k])
        meta_lists["scene_id"].append(sample["scene_id"])
        meta_lists["film_id"].append(sample["film_id"])
        meta_lists["position"].append(sample["position"])
        meta_lists["int_ext"].append(sample["int_ext"])
        meta_lists["day_night"].append(sample["day_night"])

    return {
        **{k: torch.stack(v) for k, v in cls_lists.items()},
        **{k: torch.stack(v) for k, v in reg_lists.items()},
        **{k: torch.stack(v) for k, v in ml_lists.items()},
        **{k: torch.stack(v) for k, v in meta_lists.items()},
    }


# =============================================================================
# EMBEDDING DATASET  — wraps pre-extracted tensors for fast DataLoader
# =============================================================================
class EmbeddingDataset(Dataset):
    """
    Wraps (embeddings, label_tensors) so the DataLoader only sees
    pre-computed 768-d vectors — no tokenisation on each batch.
    """

    def __init__(self, embeddings: torch.Tensor, labels: dict, indices: torch.Tensor):
        self.embeddings = embeddings[indices]
        self.labels     = {k: v[indices] for k, v in labels.items()}
        self.indices    = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict:
        return {
            "embedding":  self.embeddings[idx],
            **{k: v[idx] for k, v in self.labels.items()},
        }


def emb_collate(batch: List[dict]) -> dict:
    keys = batch[0].keys()
    out  = {}
    for k in keys:
        vals = [b[k] for b in batch]
        out[k] = torch.stack(vals)
    return out


# =============================================================================
# MODEL  — Head network + optional live DeBERTa encoder
# =============================================================================
class ScenePerceptionModule(nn.Module):
    """
    Two modes depending on cfg['layers_to_unfreeze']:

    ── Frozen mode (layers_to_unfreeze = 0) ─────────────────────────────────
      forward(x) receives pre-extracted (B, 768) tensors.
      DeBERTa not part of this module — lives only during extraction.

    ── Fine-tune mode (layers_to_unfreeze > 0) ──────────────────────────────
      Module0Encoder is embedded inside this module.
      forward(input_ids, attention_mask) runs DeBERTa live each batch.
      Gradients flow through the unfrozen DeBERTa layers.

    Architecture (head network — same in both modes)
    ─────────────────────────────────────────────────
    M0_embed (768)
        │
        ▼
    ┌──────────────────────────────────────────────────────────┐
    │  Shared Trunk                                            │
    │  LN → Linear(768→512) → GELU → Dropout                  │
    │       Linear(512→256) → GELU → Dropout  ← scene_embed   │
    └──────────────────────────────────────────────────────────┘
        │
        ├──► CLS heads × 6   Linear(256→128)→GELU→Drop→Linear(128→n_cls)
        ├──► REG shared      Linear(256→128)→GELU→Drop
        │        └── 4 × Linear(128→1) + sigmoid
        └──► ML head × 1     Linear(256→128)→GELU→Drop→Linear(128→7)
    """

    def __init__(self, cfg: dict):
        super().__init__()
        m0_dim     = cfg["m0_embed_dim"]     # 768
        embed_dim  = cfg["embed_dim"]         # 256
        hidden_dim = cfg["hidden_dim"]        # 512
        dropout    = cfg["dropout"]
        self.embed_dim    = embed_dim
        self.fine_tuning  = cfg.get("layers_to_unfreeze", 0) > 0

        # ── Embed DeBERTa encoder only in fine-tune mode ─────────────────────
        if self.fine_tuning:
            self.m0_encoder = Module0Encoder(cfg)
        else:
            self.m0_encoder = None

        # ── Shared trunk: 768 → 512 → 256 ───────────────────────────────────
        self.trunk = nn.Sequential(
            nn.LayerNorm(m0_dim),
            nn.Linear(m0_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ── Classification heads ─────────────────────────────────────────────
        self.cls_heads = nn.ModuleDict({
            field: nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim // 2, n_cls),
            )
            for field, n_cls in CLS_SIZES.items()
        })

        # ── Regression: shared 128-d bottleneck, one scalar each ─────────────
        self.reg_shared = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.reg_heads = nn.ModuleDict({
            field: nn.Linear(embed_dim // 2, 1) for field in REG_HEADS
        })

        # ── Multi-label head ─────────────────────────────────────────────────
        self.ml_heads = nn.ModuleDict({
            field: nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim // 2, n_cls),
            )
            for field, n_cls in ML_SIZES.items()
        })

    def head_parameters(self):
        """Head network params only (trunk + all prediction heads)."""
        for m in [self.trunk, self.cls_heads, self.reg_shared,
                  self.reg_heads, self.ml_heads]:
            yield from m.parameters()

    def deberta_parameters(self):
        """Unfrozen DeBERTa params (empty list when fully frozen)."""
        if self.m0_encoder is not None:
            return self.m0_encoder.deberta_parameters()
        return []

    def _run_heads(self, x: torch.Tensor) -> dict:
        scene_embed = self.trunk(x)
        reg_base    = self.reg_shared(scene_embed)
        return {
            "embedding":  scene_embed,
            "cls_logits": {k: h(scene_embed)                          for k, h in self.cls_heads.items()},
            "reg_preds":  {k: torch.sigmoid(h(reg_base)).squeeze(-1) for k, h in self.reg_heads.items()},
            "ml_logits":  {k: h(scene_embed)                          for k, h in self.ml_heads.items()},
        }

    def forward(self, x_or_ids, attention_mask=None) -> dict:
        """
        Fine-tune mode : forward(input_ids, attention_mask)  → runs DeBERTa live
        Frozen mode    : forward(embeddings)                  → embeddings pre-extracted
        """
        if self.fine_tuning:
            # x_or_ids = input_ids (B, seq_len)
            x = self.m0_encoder(x_or_ids, attention_mask)   # (B, 768)
        else:
            # x_or_ids = pre-extracted embedding tensor (B, 768)
            x = x_or_ids
        return self._run_heads(x)


# =============================================================================
# LOSS WEIGHTS
# =============================================================================
LOSS_W = {
    "emotional_valence":      1.5,
    "conflict_nature":        1.2,
    "acoustic_space":         0.8,
    "reality_layer":          1.0,
    "score_dynamic_shape":    1.0,
    "scene_interaction_tone": 1.0,
    "pacing_intensity":       1.0,
    "action_intensity":       1.0,
    "scene_tension_raw":      1.5,
    "scene_arousal":          1.2,
    "emotion_tags":           1.5,
}


def compute_loss(outputs: dict, batch: dict) -> Tuple[torch.Tensor, dict]:
    breakdown = {}
    total     = torch.zeros(1, device=device)

    for field in CLS_HEADS:
        logits = outputs["cls_logits"][field]
        target = batch[field].to(device)    # EmbeddingDataset uses flat keys
        mask   = target >= 0
        if mask.sum() == 0:
            continue
        loss   = F.cross_entropy(logits[mask], target[mask])
        total  = total + loss * LOSS_W[field]
        breakdown[f"cls/{field}"] = loss.item()

    for field in REG_HEADS:
        pred   = outputs["reg_preds"][field]
        target = batch[field].to(device)
        loss   = F.mse_loss(pred, target)
        total  = total + loss * LOSS_W[field]
        breakdown[f"reg/{field}"] = loss.item()

    for field in ML_HEADS:
        logits = outputs["ml_logits"][field]
        target = batch[field].to(device)
        loss   = F.binary_cross_entropy_with_logits(logits, target)
        total  = total + loss * LOSS_W[field]
        breakdown[f"ml/{field}"] = loss.item()

    breakdown["total"] = total.item()
    return total, breakdown


# =============================================================================
# METRICS
# =============================================================================
def compute_metrics(all_out: list, all_bat: list) -> list:
    cls_p = {k: [] for k in CLS_HEADS}
    cls_t = {k: [] for k in CLS_HEADS}
    reg_p = {k: [] for k in REG_HEADS}
    reg_t = {k: [] for k in REG_HEADS}
    ml_p  = {k: [] for k in ML_HEADS}
    ml_t  = {k: [] for k in ML_HEADS}

    for o, b in zip(all_out, all_bat):
        for field in CLS_HEADS:
            tgt  = b[field].numpy()
            mask = tgt >= 0
            if mask.sum() == 0:
                continue
            cls_p[field].extend(
                o["cls_logits"][field][mask].argmax(-1).numpy().tolist())
            cls_t[field].extend(tgt[mask].tolist())

        for field in REG_HEADS:
            lo, hi = LABEL_SCHEMAS[field]
            p = o["reg_preds"][field].numpy() * (hi - lo) + lo
            t = b[field].numpy() * (hi - lo) + lo
            reg_p[field].extend(p.tolist())
            reg_t[field].extend(t.tolist())

        for field in ML_HEADS:
            p = (torch.sigmoid(o["ml_logits"][field]) > 0.5).int().numpy()
            t = b[field].int().numpy()
            ml_p[field].append(p)
            ml_t[field].append(t)

    rows = []

    for field in CLS_HEADS:
        if not cls_t[field]:
            rows.append({"field": field, "type": "CLS",
                         "acc": None, "f1m": None, "f1w": None,
                         "mae": None, "r2": None})
            continue
        acc = accuracy_score(cls_t[field], cls_p[field])
        f1m = f1_score(cls_t[field], cls_p[field], average="macro",    zero_division=0)
        f1w = f1_score(cls_t[field], cls_p[field], average="weighted", zero_division=0)
        rows.append({"field": field, "type": "CLS",
                     "acc": acc, "f1m": f1m, "f1w": f1w,
                     "mae": None, "r2": None})

    for field in REG_HEADS:
        mae = mean_absolute_error(reg_t[field], reg_p[field])
        r2  = r2_score(reg_t[field], reg_p[field])
        rows.append({"field": field, "type": "REG",
                     "acc": None, "f1m": None, "f1w": None,
                     "mae": mae, "r2": r2})

    for field in ML_HEADS:
        p   = np.vstack(ml_p[field])
        t   = np.vstack(ml_t[field])
        f1m = f1_score(t, p, average="macro",    zero_division=0)
        f1w = f1_score(t, p, average="weighted", zero_division=0)
        rows.append({"field": field, "type": "ML",
                     "acc": None, "f1m": f1m, "f1w": f1w,
                     "mae": None, "r2": None})

    return rows


# =============================================================================
# METRICS TABLE PRINTER
# =============================================================================
def print_metrics_table(epoch: int, n_epochs: int,
                        avg_train: float, avg_val: float,
                        rows: list, best_val: float):
    W   = 102
    EQ  = "═" * W
    DH  = "─" * W
    new = "  ★ NEW BEST" if avg_val <= best_val else ""

    print(f"\n{EQ}")
    print(f"  EPOCH {epoch:>2}/{n_epochs}"
          f"   │   Train Loss: {avg_train:.4f}"
          f"   │   Val Loss: {avg_val:.4f}"
          f"   │   Best So Far: {min(best_val, avg_val):.4f}{new}")
    print(EQ)
    print(f"  {'Head':<28} {'Type':<5} "
          f"{'Accuracy':>10} {'F1-Macro':>10} {'F1-Wtd':>9} "
          f"{'MAE':>10} {'R²':>9}")
    print(DH)

    for r in rows:
        acc = f"{r['acc']:.4f}" if r['acc'] is not None else "    —    "
        f1m = f"{r['f1m']:.4f}" if r['f1m'] is not None else "    —    "
        f1w = f"{r['f1w']:.4f}" if r['f1w'] is not None else "    —    "
        mae = f"{r['mae']:.4f}" if r['mae'] is not None else "    —    "
        r2  = f"{r['r2']:.4f}"  if r['r2']  is not None else "    —    "
        print(f"  {r['field']:<28} {r['type']:<5} "
              f"{acc:>10} {f1m:>10} {f1w:>9} "
              f"{mae:>10} {r2:>9}")

    print(DH)


# =============================================================================
# PER-EPOCH SCENE PREVIEW  (uses raw text sample from SceneDataset)
# =============================================================================
def print_scene_preview(model: nn.Module, val_indices: torch.Tensor,
                        embeddings: Optional[torch.Tensor], full_ds: SceneDataset,
                        epoch: int, fine_tuning: bool = False):
    model.eval()
    local_idx  = random.randint(0, len(val_indices) - 1)
    global_idx = val_indices[local_idx].item()
    sample     = full_ds[global_idx]

    with torch.no_grad():
        if fine_tuning:
            # Run DeBERTa live
            inp = sample["input_ids"].unsqueeze(0).to(device)
            msk = sample["attention_mask"].unsqueeze(0).to(device)
            out = model(inp, msk)
        else:
            emb = embeddings[global_idx].unsqueeze(0).to(device)
            out = model(emb)

    pred_cls, pred_reg, pred_ml = {}, {}, {}

    for field in CLS_HEADS:
        pi = out["cls_logits"][field].argmax(-1).item()
        pred_cls[field] = LABEL_SCHEMAS[field][pi]

    for field in REG_HEADS:
        pred_reg[field] = denorm(out["reg_preds"][field].item(), field)

    for field in ML_HEADS:
        probs = torch.sigmoid(out["ml_logits"][field]).squeeze(0)
        tags  = [LABEL_SCHEMAS[field][i] for i, p in enumerate(probs) if p > 0.5]
        pred_ml[field] = tags if tags else ["(none)"]

    emo_probs  = torch.sigmoid(out["ml_logits"]["emotion_tags"]).squeeze(0)
    pred_dom   = LABEL_SCHEMAS["emotion_tags"][emo_probs.argmax().item()]
    pred_dom_p = emo_probs.max().item()

    true_cls = sample["raw_cls"]
    true_reg = sample["raw_reg"]
    true_ml  = sample["raw_ml"]

    W  = 86
    EQ = "═" * W
    DH = "─" * W

    print(f"\n{EQ}")
    print(f"  📽   SCENE PREVIEW  —  Epoch {epoch}  (val sample #{global_idx})")
    print(EQ)
    wrapped = textwrap.fill(sample["text_preview"], width=W - 4)
    for line in wrapped.split("\n"):
        print(f"  {line}")
    print(DH)
    print(f"  {'Head':<30} {'TRUE Label':<26} {'PREDICTED':<26} {'✓/✗'}")
    print(DH)

    for field in CLS_HEADS:
        tv    = str(true_cls.get(field, "?"))
        pv    = pred_cls[field]
        match = "✓" if tv.strip().lower() == pv.strip().lower() else "✗"
        print(f"  {field:<30} {tv:<26} {pv:<26} {match}")
    print(DH)

    for field in REG_HEADS:
        tv_raw = true_reg.get(field)
        tv_str = f"{float(tv_raw):.2f}" if tv_raw is not None else "?"
        pv_str = f"{pred_reg[field]:.2f}"
        err    = abs(float(tv_raw) - pred_reg[field]) if tv_raw is not None else None
        err_s  = f"  Δ={err:.2f}" if err is not None else ""
        print(f"  {field:<30} {tv_str:<26} {pv_str:<26}{err_s}")
    print(DH)

    for field in ML_HEADS:
        raw = true_ml.get(field, [])
        if isinstance(raw, str):
            raw = [x.strip() for x in raw.split(",")]
        tv_str = ", ".join(raw) if raw else "(none)"
        pv_str = ", ".join(pred_ml[field])
        print(f"  {field:<30} {tv_str:<26} {pv_str}")
    print(DH)
    print(f"  {'dominant_emotion (derived)':<30} "
          f"{'—':<26} {pred_dom}  (p={pred_dom_p:.2f})")
    print(f"{EQ}\n")
    model.train()


# =============================================================================
# HUGGINGFACE HELPERS
# =============================================================================
def push_to_huggingface(cfg: dict, ckpt_path: str):
    print("\n── Pushing checkpoint to HuggingFace Hub ───────────────────────")
    try:
        login(token=HF_WRITE_TOKEN, add_to_git_credential=False)
        api = HfApi()
        api.create_repo(
            repo_id=HF_REPO_M1, repo_type="model",
            exist_ok=True, token=HF_WRITE_TOKEN, private=False,
        )
        api.upload_file(
            path_or_fileobj=ckpt_path, path_in_repo="m1_best.pt",
            repo_id=HF_REPO_M1, repo_type="model", token=HF_WRITE_TOKEN,
            commit_message="Upload best M1 checkpoint (M0-embed backbone)",
        )
        print("  ✓ Uploaded m1_best.pt")

        card = f"""---
language: en
tags:
  - scene-perception
  - film-analysis
  - multi-task
  - pytorch
  - deberta-v3
---
# Scene Perception Module 1  (M0-v8 embedding backbone)

Multi-task **head network** for single-scene film analysis.
Consumes frozen **DeBERTa-v3-small** embeddings from [`wrathofgod/movie-scene-module0-v8`](https://huggingface.co/wrathofgod/movie-scene-module0-v8)
and produces 256-d scene embeddings consumed by Module 2.

## Architecture change vs previous version
| | Old M1 | New M1 |
|--|--|--|
| Backbone | deberta-v2-base (768-d) | 768-d backbone from M0-v8 (frozen) |
| Input | Raw scene text | Pre-extracted 768-d embeddings |
| Head depth | 2-layer trunk + per-head MLP | Same |
| Training speed | Slow (full backbone) | Fast (heads only) |
| Trunk width | same: 768→512→256 |

## 11 Scene-Level Heads
| # | Head | Type | Output |
|---|------|------|--------|
| 1 | emotional_valence | 4-class | Positive_Uplifting, Neutral_Complex, Tension_Action, Negative_Distressing |
| 2 | conflict_nature | 6-class | Physical_Danger, Psychological_Tension, Interpersonal_Conflict, Moral_Dilemma, Environmental_Threat, Unknown_Threat |
| 3 | acoustic_space | 6-class | Interior_Small, Interior_Large, Outdoor_Natural, Outdoor_Urban, Vehicle, Abstract |
| 4 | reality_layer | 5-class | Present, Memory, Dream, Internal, Distorted |
| 5 | score_dynamic_shape | 4-class | Build_Release, Sustained, Sudden_Drop, Flat |
| 6 | scene_interaction_tone | 5-class | Conflict, Bonding, Expository, Negotiation, Reflective |
| 7 | pacing_intensity | regression | 1–10 |
| 8 | action_intensity | regression | 0–10 |
| 9 | scene_tension_raw | regression | 1–10 |
| 10 | scene_arousal | regression | 0–1 |
| 11 | emotion_tags | multi-label 7 | Anger, Joy, Sadness, Fear, Disgust, Surprise, Neutral |
"""
        readme_path = os.path.join(cfg["output_dir"], "README.md")
        with open(readme_path, "w") as f:
            f.write(card)
        api.upload_file(
            path_or_fileobj=readme_path, path_in_repo="README.md",
            repo_id=HF_REPO_M1, repo_type="model", token=HF_WRITE_TOKEN,
            commit_message="Add model card",
        )
        print("  ✓ Uploaded README.md")
        print(f"  → View: https://huggingface.co/{HF_REPO_M1}")
    except Exception as e:
        print(f"  ⚠  HF push failed: {e}")
        print("     Checkpoint is still saved locally.")


def load_checkpoint_from_hub(cfg: dict) -> str:
    print(f"\n── Downloading from HuggingFace ({HF_REPO_M1}) ─────────────────")
    login(token=HF_READ_TOKEN, add_to_git_credential=False)
    local_path = hf_hub_download(
        repo_id=HF_REPO_M1, filename="m1_best.pt",
        token=HF_READ_TOKEN, local_dir=cfg["output_dir"],
    )
    print(f"  ✓ Downloaded → {local_path}")
    return local_path


# =============================================================================
# TRAINING LOOP
# =============================================================================
def run_training(cfg: dict) -> str:
    torch.manual_seed(cfg["seed"])
    fine_tuning = cfg.get("layers_to_unfreeze", 0) > 0

    # ── Step 1: Load raw dataset ───────────────────────────────────────────
    print("\n── Step 1: Loading dataset ─────────────────────────────────────")
    local_m0_dir = get_m0_local_dir(cfg)
    tokenizer    = AutoTokenizer.from_pretrained(local_m0_dir)
    full_ds      = SceneDataset(cfg["data_dir"], tokenizer, cfg["m0_max_length"])

    if len(full_ds) == 0:
        raise ValueError("Dataset is empty — check data_dir and JSON format.")

    # ── Step 2: Build label tensors ────────────────────────────────────────
    print("\n── Step 2: Building label tensors ──────────────────────────────")
    labels = build_label_tensors(full_ds)

    # ── Step 3: Split indices ──────────────────────────────────────────────
    N       = len(full_ds)
    n_train = int(0.8 * N)
    n_val   = int(0.1 * N)
    n_test  = N - n_train - n_val

    gen     = torch.Generator().manual_seed(cfg["seed"])
    idx     = torch.randperm(N, generator=gen)
    train_idx, val_idx, test_idx = (
        idx[:n_train], idx[n_train:n_train+n_val], idx[n_train+n_val:]
    )
    print(f"  Split: {n_train} train | {n_val} val | {n_test} test")

    # ── Step 4: Build model ────────────────────────────────────────────────
    print("\n── Step 4: Building model ──────────────────────────────────────")
    model = ScenePerceptionModule(cfg).to(device)

    # ── Step 5: Setup data loaders + pre-extract embeddings if frozen ──────
    if fine_tuning:
        # DeBERTa runs live — use SceneDataset directly (returns input_ids)
        print(f"\n  Fine-tune mode: last {cfg['layers_to_unfreeze']} DeBERTa layers "
              f"train at lr={cfg['lr_deberta']}")
        train_ds = torch.utils.data.Subset(full_ds, train_idx.tolist())
        val_ds   = torch.utils.data.Subset(full_ds, val_idx.tolist())

        train_loader = DataLoader(
            train_ds, batch_size=cfg["batch_size"],
            shuffle=True, collate_fn=collate_fn, num_workers=0,
        )
        val_loader = DataLoader(
            val_ds, batch_size=cfg["batch_size"],
            shuffle=False, collate_fn=collate_fn, num_workers=0,
        )
        # For scene preview we need raw full_ds access — kept as-is
        embeddings_for_preview = None

    else:
        # DeBERTa frozen — extract once, cache, train heads on static vectors
        print("\n── Step 3b: Extracting Module-0 embeddings (frozen mode) ───────")
        embeddings = extract_m0_embeddings(cfg, full_ds)

        train_ds = EmbeddingDataset(embeddings, labels, train_idx)
        val_ds   = EmbeddingDataset(embeddings, labels, val_idx)

        train_loader = DataLoader(
            train_ds, batch_size=cfg["batch_size"],
            shuffle=True, collate_fn=emb_collate, num_workers=0,
        )
        val_loader = DataLoader(
            val_ds, batch_size=cfg["batch_size"],
            shuffle=False, collate_fn=emb_collate, num_workers=0,
        )
        embeddings_for_preview = embeddings

    # ── Step 6: Optimizer — separate param groups ──────────────────────────
    deberta_params = list(model.deberta_parameters())
    head_params    = list(model.head_parameters())

    param_groups = [{"params": head_params, "lr": cfg["lr"]}]
    if deberta_params:
        param_groups.append({
            "params":       deberta_params,
            "lr":           cfg["lr_deberta"],
            "weight_decay": 1e-3,   # lighter decay for pretrained weights
        })

    optimizer = AdamW(param_groups, weight_decay=cfg["weight_decay"])
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=cfg["T0"])

    n_head    = sum(p.numel() for p in head_params if p.requires_grad)
    n_deberta = sum(p.numel() for p in deberta_params)
    print(f"\n  Trainable params — heads: {n_head:,}  |  DeBERTa: {n_deberta:,}")

    os.makedirs(cfg["output_dir"], exist_ok=True)
    best_val  = float("inf")
    ckpt_path = os.path.join(cfg["output_dir"], cfg["ckpt_name"])

    # ── Training epochs ────────────────────────────────────────────────────
    for epoch in range(1, cfg["epochs"] + 1):

        model.train()
        train_loss = 0.0

        accum_steps = cfg.get("grad_accum_steps", 1)
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):

            if fine_tuning:
                outputs = model(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                )
                # Remap batch label keys for compute_loss compatibility
                label_batch = {
                    **{k: batch["cls_labels"][k] for k in CLS_HEADS},
                    **{k: batch["reg_labels"][k] for k in REG_HEADS},
                    **{k: batch["ml_labels"][k]  for k in ML_HEADS},
                }
            else:
                outputs     = model(batch["embedding"].to(device))
                label_batch = batch

            loss, _  = compute_loss(outputs, label_batch)
            # Scale loss by accumulation steps so gradients are averaged
            (loss / accum_steps).backward()
            train_loss += loss.item()

            # Only step optimizer every accum_steps batches
            if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

            if (step + 1) % 50 == 0:
                eff_batch = cfg["batch_size"] * accum_steps
                print(f"  E{epoch} step {step+1:>3}/{len(train_loader)}"
                      f"  loss={loss.item():.4f}"
                      f"  (eff_batch={eff_batch})")

        scheduler.step(epoch)

        # ── Validation ────────────────────────────────────────────────────
        model.eval()
        val_loss         = 0.0
        all_out, all_bat = [], []

        with torch.no_grad():
            for batch in val_loader:
                if fine_tuning:
                    outputs = model(
                        batch["input_ids"].to(device),
                        batch["attention_mask"].to(device),
                    )
                    label_batch = {
                        **{k: batch["cls_labels"][k] for k in CLS_HEADS},
                        **{k: batch["reg_labels"][k] for k in REG_HEADS},
                        **{k: batch["ml_labels"][k]  for k in ML_HEADS},
                    }
                else:
                    outputs     = model(batch["embedding"].to(device))
                    label_batch = batch

                loss, _ = compute_loss(outputs, label_batch)
                val_loss += loss.item()
                all_out.append({
                    "cls_logits": {k: v.cpu() for k, v in outputs["cls_logits"].items()},
                    "reg_preds":  {k: v.cpu() for k, v in outputs["reg_preds"].items()},
                    "ml_logits":  {k: v.cpu() for k, v in outputs["ml_logits"].items()},
                })
                all_bat.append({k: label_batch[k].cpu()
                                for k in list(CLS_HEADS) + list(REG_HEADS) + list(ML_HEADS)})

        avg_train = train_loss / len(train_loader)
        avg_val   = val_loss   / len(val_loader)
        rows      = compute_metrics(all_out, all_bat)

        print_metrics_table(epoch, cfg["epochs"], avg_train, avg_val, rows, best_val)
        print_scene_preview(model, val_idx, embeddings_for_preview, full_ds, epoch, fine_tuning)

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
        push_to_huggingface(cfg, ckpt_path)

    return ckpt_path


# =============================================================================
# SAVE SCENE VECTORS
# =============================================================================
def save_scene_vectors(cfg: dict, ckpt_path: str) -> str:
    print("\n── Generating scene_vectors.pt ─────────────────────────────────")

    if cfg.get("load_from_hub", False):
        ckpt_path = load_checkpoint_from_hub(cfg)

    fine_tuning  = cfg.get("layers_to_unfreeze", 0) > 0
    local_m0_dir = get_m0_local_dir(cfg)
    tokenizer    = AutoTokenizer.from_pretrained(local_m0_dir)
    full_ds      = SceneDataset(cfg["data_dir"], tokenizer, cfg["m0_max_length"])
    labels       = build_label_tensors(full_ds)

    # Load trained model
    model = ScenePerceptionModule(cfg).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    if fine_tuning:
        # DeBERTa is part of the model — run live inference
        loader = DataLoader(
            full_ds, batch_size=32, shuffle=False,
            collate_fn=collate_fn, num_workers=0,
        )
    else:
        # Extract embeddings (uses cache if available)
        embeddings = extract_m0_embeddings(cfg, full_ds)
        all_idx    = torch.arange(len(full_ds))
        inf_ds     = EmbeddingDataset(embeddings, labels, all_idx)
        loader     = DataLoader(inf_ds, batch_size=256, shuffle=False,
                                collate_fn=emb_collate, num_workers=0)

    A: Dict[str, list] = {
        "vecs": [], "scene_id": [], "film_id": [],
        "position": [], "int_ext": [], "day_night": [],
        "emo_probs": [], "dom_emo": [],
        **{f: [] for f in CLS_HEADS},
        **{f: [] for f in REG_HEADS},
    }

    with torch.no_grad():
        for batch in loader:
            if fine_tuning:
                out = model(batch["input_ids"].to(device),
                            batch["attention_mask"].to(device))
                meta = batch
            else:
                out  = model(batch["embedding"].to(device))
                meta = batch

            A["vecs"].append(out["embedding"].cpu())

            for field in CLS_HEADS:
                A[field].append(out["cls_logits"][field].cpu().argmax(dim=-1))
            for field in REG_HEADS:
                A[field].append(out["reg_preds"][field].cpu())

            emo_probs = torch.sigmoid(out["ml_logits"]["emotion_tags"]).cpu()
            A["emo_probs"].append(emo_probs)
            A["dom_emo"].append(emo_probs.argmax(dim=-1))

            A["scene_id"].append(meta["scene_id"])
            A["film_id"].append(meta["film_id"])
            A["position"].append(meta["position"])
            A["int_ext"].append(meta["int_ext"])
            A["day_night"].append(meta["day_night"])

    C = {k: torch.cat(v) for k, v in A.items()}

    out_path = os.path.join(cfg["output_dir"], "scene_vectors.pt")
    torch.save({
        "scene_vector":           C["vecs"],
        "emotional_valence":      C["emotional_valence"],
        "conflict_nature":        C["conflict_nature"],
        "acoustic_space":         C["acoustic_space"],
        "reality_layer":          C["reality_layer"],
        "score_dynamic_shape":    C["score_dynamic_shape"],
        "scene_interaction_tone": C["scene_interaction_tone"],
        "pacing_norm":            C["pacing_intensity"],
        "action_norm":            C["action_intensity"],
        "tension_norm":           C["scene_tension_raw"],
        "arousal_score":          C["scene_arousal"],
        "emotion_tags_probs":     C["emo_probs"],
        "dominant_emotion":       C["dom_emo"],
        "scene_id":               C["scene_id"],
        "film_id":                C["film_id"],
        "position_in_film":       C["position"],
        "int_ext":                C["int_ext"],
        "day_night":              C["day_night"],
    }, out_path)

    print(f"  ✓ Saved {C['vecs'].shape[0]} scene vectors → {out_path}")
    return out_path


# =============================================================================
# SANITY CHECK
# =============================================================================
def sanity_check(out_path: str):
    data = torch.load(out_path)
    N    = data["scene_vector"].shape[0]
    W    = 62
    print(f"\n── Sanity Check — scene_vectors.pt {'─' * (W - 36)}")
    print(f"  Total scenes  : {N}")
    print(f"  {'Key':<30} {'Shape':<18} Dtype")
    print(f"  {'─' * W}")
    for k, v in data.items():
        print(f"  {k:<30} {str(tuple(v.shape)):<18} {v.dtype}")
    print(f"  {'─' * W}")
    print(f"  {len(data)} fields ✓\n")


# =============================================================================
# ENTRY POINT
# =============================================================================
def run(cfg: dict = CFG):
    print("=" * 68)
    print("  MODULE 1 — Scene Perception  (M0-v8 DeBERTa-v3-small backbone)")
    print("  11 heads | head-only training | M0 backbone frozen")
    print("=" * 68)

    if cfg.get("load_from_hub", False):
        ckpt_path = load_checkpoint_from_hub(cfg)
    else:
        ckpt_path = run_training(cfg)

    out_path = save_scene_vectors(cfg, ckpt_path)
    sanity_check(out_path)
    print(f"  ✓ Done. Module 2 can load: {out_path}")


run(CFG)
