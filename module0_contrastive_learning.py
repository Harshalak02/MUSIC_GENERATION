"""
Module 0 — Scene Encoder Pretraining (Kaggle-ready)  [v8 — kernel restart + cache fixes]
====================================================================================
v8 changes (on top of v7)
--------------------------
  IMPORTANT: v7 changes (bf16 load, use_reentrant=False) did NOT take effect
  because the Kaggle kernel was not restarted — identical OOM numbers confirmed this.
  YOU MUST RESTART THE KERNEL before running v8.

  Fixes in v8:
  1. WANDB STEP BUG — step=max(global_step, epoch) caused non-monotonic steps
     when epoch > global_step early in training. All wandb calls now use
     global_step directly.

  2. EMPTY_CACHE AFTER BACKWARD — PyTorch reserves memory after backward but
     doesn't release it (1.85 GiB reserved-unallocated in OOM trace). Calling
     empty_cache() after each accumulation cycle and around validation releases
     this back to the allocator before the next forward pass.

  3. CARRY-FORWARD from v7 (verify these are active after kernel restart):
     - Model loads in bf16 → ~halves weight memory
     - gradient_checkpointing use_reentrant=False → actually recomputes activations
     - scene_batch_size=8, scene_max_length=128, grad_accum=16
"""

import glob
import json
import math
import os
import random
import re
import warnings
from collections import defaultdict
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from huggingface_hub import HfApi, login
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    get_cosine_schedule_with_warmup,
)

try:
    import wandb
except Exception:
    wandb = None

warnings.filterwarnings("ignore")


# =============================================================================
# CONFIG
# =============================================================================
CFG = dict(
    annotations_dir="/kaggle/input/datasets/donbosoc/extended-movie-dataset",
    output_dir="/kaggle/working",
    backbone="microsoft/deberta-v3-small",  # v5: small (44M) better fits 9000 scenes than base (183M)
    hf_token=os.getenv("HF_TOKEN", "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"),
    hf_username=os.getenv("HF_USERNAME", "wrathofgod"),
    hf_repo_name=os.getenv("HF_REPO_NAME", "movie-scene-module0-v8"),
    push_to_hub=True,
    hub_private=False,
    wandb_enabled=True,
    wandb_api_key=os.getenv(
        "WANDB_API_KEY",
        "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",
    ),
    wandb_entity=os.getenv("WANDB_ENTITY", "sp9054138-iiit-hyderabad"),
    wandb_project=os.getenv("WANDB_PROJECT", "movie-scene-module0"),
    wandb_run_name=os.getenv("WANDB_RUN_NAME", "module0-pretrain-v3"),
    wandb_log_every=10,

    # ── Architecture ──────────────────────────────────────────────────────────
    embed_dim=256,
    scene_max_length=128,      # v7: 192→128; biggest single memory lever
    mlm_max_length=96,         # v7: 128→96

    # ── Batching / accumulation ───────────────────────────────────────────────
    # v7: still OOM at batch=16. Root causes fixed:
    #   (a) model now loads in bf16 → halves weight memory
    #   (b) gradient_checkpointing use_reentrant=False → actually works on DeBERTa
    #   (c) smaller physical batch + more accum steps preserves signal
    scene_batch_size=8,        # v7: 16→8; GPU sees ~8×5=40 scenes max per step
    mlm_batch_size=4,          # v7: 8→4
    grad_accum_steps=16,       # v7: 8→16; effective batch = 8×16=128 scenes per update
    mlm_interleave=4,          # v7: 3→4

    # ── Schedule ──────────────────────────────────────────────────────────────
    epochs=6,                  # v1=4; extra epochs compensate for repeats=1
    lr_backbone=2e-5,
    lr_head=1e-4,
    weight_decay=1e-2,
    warmup_ratio=0.06,         # v1=0.1; shorter warmup → more cosine time
    lr_min_ratio=0.05,         # cosine floor = lr * lr_min_ratio

    # ── MLM ───────────────────────────────────────────────────────────────────
    mlm_probability=0.15,

    # ── Contrastive ───────────────────────────────────────────────────────────
    contrastive_temperature_start=0.20,   # NEW: warm start temperature
    contrastive_temperature_end=0.07,     # v1=0.07 (now the final target)
    contrastive_weight=1.0,
    # ── Loss weights ──────────────────────────────────────────────────────────
    aux_weight=0.65,
    mlm_weight=0.15,           # v1=0.20; reduced since MLM runs less often
    cls_label_smoothing=0.05,  # NEW: label smoothing on classification heads

    # ── Contrastive pair mining (v3: label-based, not heuristic-based) ───────
    # Positives: scenes that match on ALL of (emotional_valence,
    #   scene_interaction_tone, narrative_arc_position, primary_emotion,
    #   tension_bucket, arousal_bucket, valence_bucket). Strictly correct;
    #   no heuristic score involved.
    positive_topk=8,           # max positives sampled per anchor from label-match pool
    # Negatives: scenes that differ on ALL three highest-weight label dims
    #   (emotional_valence, scene_interaction_tone, narrative_arc_position).
    #   Sampled from a full-dataset inverted index → no 200-sample window limit.
    negative_pool_size=48,     # negatives cached per anchor from full-dataset index
    num_explicit_negatives_per_anchor=4,   # v7: 6→4; batch=8×(1+1+4)=48 scenes max — fits in 14.5 GiB

    # Heuristic is used only to rank the hardest guaranteed negatives after
    # label filtering. It no longer controls masking or positive selection.

    # Tension/arousal bucket count for label-key construction (must match
    # build_label_key() below).
    label_key_n_buckets=4,

    # Legacy keys kept for backward compat with any downstream code that reads CFG.
    # They no longer drive sampling logic.
    positive_score_floor=0.58,      # retained for reference / logging only
    negative_score_ceiling=0.25,    # retained for reference / logging only
    max_group_candidates=96,        # retained for reference / logging only
    positive_neighbor_window=3,     # retained for reference / logging only
    train_repeats=1,

    # ── Data / infra ──────────────────────────────────────────────────────────
    val_film_ratio=0.15,
    num_workers=4,             # v1=2
    gradient_checkpointing=True,
    use_fp16=True,
    prefer_bf16=True,
    force_model_fp32=False,    # v1=True; now let bf16 actually run in bf16
    save_embeddings=True,
    seed=42,

    # ── Stability ─────────────────────────────────────────────────────────────
    grad_clip=1.0,
    scaler_init_scale=2**14,   # v1 default=2**16; lower → fewer overflow resets
)


# =============================================================================
# LABEL SPACE  (unchanged from v1)
# =============================================================================
CLS_LABELS: Dict[str, List[str]] = {
    "emotional_valence": [
        "Positive_Uplifting",
        "Neutral_Complex",
        "Tension_Action",
        "Negative_Distressing",
    ],
    "scene_interaction_tone": [
        "Conflict",
        "Bonding",
        "Expository",
        "Negotiation",
        "Reflective",
    ],
    "conflict_nature": [
        "Physical_Danger",
        "Psychological_Tension",
        "Interpersonal_Conflict",
        "Moral_Dilemma",
        "Environmental_Threat",
        "Unknown_Threat",
    ],
    "acoustic_space": [
        "Interior_Small",
        "Interior_Large",
        "Outdoor_Natural",
        "Outdoor_Urban",
        "Vehicle",
        "Abstract",
    ],
    "reality_layer": [
        "Present",
        "Memory",
        "Dream",
        "Internal",
        "Distorted",
    ],
    "score_dynamic_shape": [
        "Build_Release",
        "Sustained",
        "Sudden_Drop",
        "Flat",
    ],
    "narrative_arc_position": [
        "Setup",
        "Rising",
        "Climax",
        "Falling",
        "Resolution",
    ],
    "foreshadowing_type": [
        "None",
        "Foreshadow",
        "Payoff",
        "Echo",
    ],
    "transition_type": [
        "attacca",
        "fade",
        "segue",
        "silence",
        "cut",
    ],
}

REG_RANGES: Dict[str, Tuple[float, float]] = {
    "scene_tension_raw": (1.0, 10.0),
    "scene_arousal": (0.0, 1.0),
    "scene_valence_continuous": (-1.0, 1.0),
    "pacing_intensity": (1.0, 10.0),
    "action_intensity": (0.0, 10.0),
}

BIN_FIELDS = ["emotional_shift_trigger"]

ML_LABELS: Dict[str, List[str]] = {
    "emotion_tags": [
        "Anger",
        "Joy",
        "Sadness",
        "Fear",
        "Disgust",
        "Surprise",
        "Neutral",
    ]
}

AUX_CLS_FIELDS = list(CLS_LABELS.keys())
AUX_REG_FIELDS = list(REG_RANGES.keys())
AUX_ML_FIELDS = list(ML_LABELS.keys())

CLS_TO_ID = {k: {v: i for i, v in enumerate(vals)} for k, vals in CLS_LABELS.items()}
ID_TO_CLS = {k: {i: v for i, v in enumerate(vals)} for k, vals in CLS_LABELS.items()}
ML_TO_ID = {k: {v: i for i, v in enumerate(vals)} for k, vals in ML_LABELS.items()}

AUX_LOSS_W = {
    "emotional_valence": 1.50,
    "scene_interaction_tone": 1.30,
    "conflict_nature": 0.80,
    "acoustic_space": 0.60,
    "reality_layer": 0.70,
    "score_dynamic_shape": 0.50,
    "narrative_arc_position": 0.90,
    "foreshadowing_type": 0.50,
    "transition_type": 0.50,
    "scene_tension_raw": 1.50,
    "scene_arousal": 1.40,
    "scene_valence_continuous": 1.40,
    "pacing_intensity": 1.00,
    "action_intensity": 0.80,
    "emotional_shift_trigger": 0.60,
    "emotion_tags": 1.40,
}


# =============================================================================
# HEADER PARSER
# =============================================================================
_INT_EXT_RE = re.compile(r"\b(INT|EXT|I/E|E/I)\b", re.IGNORECASE)
_DAY_NIGHT_RE = re.compile(
    r"\b(DAY|NIGHT|DAWN|DUSK|CONTINUOUS|LATER|MORNING|EVENING)\b",
    re.IGNORECASE,
)
_DAY_SYNONYMS = {"DAY", "DAWN", "MORNING"}
_NIGHT_SYNONYMS = {"NIGHT", "DUSK", "EVENING"}


def parse_scene_header(header: str) -> Tuple[int, int]:
    ie_match = _INT_EXT_RE.search(header or "")
    dn_match = _DAY_NIGHT_RE.search(header or "")
    int_ext = (0 if ie_match.group(1).upper() == "INT" else 1) if ie_match else 2
    if dn_match:
        token = dn_match.group(1).upper()
        day_night = 0 if token in _DAY_SYNONYMS else (1 if token in _NIGHT_SYNONYMS else 2)
    else:
        day_night = 2
    return int_ext, day_night


# =============================================================================
# UTILS
# =============================================================================
def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def norm(value: float, field: str) -> float:
    lo, hi = REG_RANGES[field]
    value = float(value)
    return max(0.0, min(1.0, (value - lo) / (hi - lo)))


def denorm(value: torch.Tensor, field: str) -> torch.Tensor:
    lo, hi = REG_RANGES[field]
    return value * (hi - lo) + lo


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).float()
    masked = last_hidden_state * mask
    summed = masked.sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1.0)
    pooled = summed / counts
    # NaN guard: replace any non-finite value before it propagates
    return torch.nan_to_num(pooled, nan=0.0, posinf=1.0, neginf=-1.0)


def safe_loss(loss: torch.Tensor, name: str = "") -> torch.Tensor:
    """Return 0 if loss is non-finite; avoids NaN poisoning the whole backward pass."""
    if not torch.isfinite(loss):
        print(f"  [WARNING] Non-finite loss detected in '{name}'; skipping this term.")
        return torch.zeros(1, device=loss.device, dtype=loss.dtype)
    return loss


def get_temperature(cfg: dict, global_step: int, total_steps: int) -> float:
    """
    Cosine anneal contrastive temperature from start → end over training.
    Starting warm (0.20) avoids gradient vanishing on an untrained model;
    annealing to 0.07 sharpens the decision boundary as training matures.
    """
    t_start = cfg["contrastive_temperature_start"]
    t_end = cfg["contrastive_temperature_end"]
    progress = min(1.0, global_step / max(total_steps, 1))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return t_end + (t_start - t_end) * cosine


def sample_cap(items: List[int], cap: int, rng: random.Random) -> List[int]:
    if len(items) <= cap:
        return items
    return rng.sample(items, cap)


def clean_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def chunk_script_text(text: str, words_per_chunk: int = 180, overlap: int = 40) -> List[str]:
    """Slightly smaller chunks (180 vs 220) to match the reduced max_length=192 for MLM."""
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, words_per_chunk - overlap)
    for start in range(0, len(words), step):
        chunk = words[start: start + words_per_chunk]
        if len(chunk) < 40:
            continue
        chunks.append(" ".join(chunk))
    return chunks


def resolve_annotation_files(root: str) -> List[str]:
    return sorted(
        glob.glob(os.path.join(root, "**", "*.json"), recursive=True)
        or glob.glob(os.path.join(root, "*.json"))
    )


def public_cfg(cfg: dict) -> dict:
    scrubbed = {}
    for key, value in cfg.items():
        if any(token in key.lower() for token in ["token", "key"]):
            scrubbed[key] = "***"
        else:
            scrubbed[key] = value
    return scrubbed


def print_dataset_statistics(records: List["SceneRecord"], split_name: str) -> Dict[str, float]:
    films = len({record.film_id for record in records})
    total = len(records)
    scenes_per_film = total / max(films, 1)
    avg_scene_id = sum(record.scene_id for record in records) / max(total, 1)
    avg_position = sum(record.position_in_film for record in records) / max(total, 1)
    int_ratio = sum(1 for record in records if record.int_ext == 0) / max(total, 1)
    ext_ratio = sum(1 for record in records if record.int_ext == 1) / max(total, 1)
    day_ratio = sum(1 for record in records if record.day_night == 0) / max(total, 1)
    night_ratio = sum(1 for record in records if record.day_night == 1) / max(total, 1)

    stats = {
        "films": float(films),
        "scenes": float(total),
        "avg_scenes_per_film": float(scenes_per_film),
        "avg_scene_id": float(avg_scene_id),
        "avg_position_in_film": float(avg_position),
        "int_ratio": float(int_ratio),
        "ext_ratio": float(ext_ratio),
        "day_ratio": float(day_ratio),
        "night_ratio": float(night_ratio),
    }

    print(
        f"{split_name} stats | "
        f"films={films} scenes={total} avg_scenes_per_film={scenes_per_film:.2f} "
        f"avg_position={avg_position:.3f} INT={int_ratio:.2%} EXT={ext_ratio:.2%} "
        f"DAY={day_ratio:.2%} NIGHT={night_ratio:.2%}"
    )
    return stats


@dataclass
class SceneRecord:
    film_id: int
    film_name: str
    scene_id: int
    total_scenes: int
    position_in_film: float
    int_ext: int
    day_night: int
    raw_scene_text: str
    formatted_text: str
    aux_cls: Dict[str, int]
    aux_reg: Dict[str, float]
    aux_bin: Dict[str, float]
    aux_ml: Dict[str, List[float]]
    primary_emotion: int
    aux_reg_is_normalized: bool = True


def parse_scene(scene: dict, film_id: int, film_name: str, total_scenes: int) -> Optional[SceneRecord]:
    scene_text = clean_text(scene.get("scene_text", ""))
    if not scene_text:
        return None

    header = scene.get("scene_header", "").strip()
    int_ext, day_night = parse_scene_header(header)
    scene_id = int(scene.get("scene_id", 0))
    position = scene_id / max(total_scenes, 1)

    aux_cls: Dict[str, int] = {}
    for field in AUX_CLS_FIELDS:
        value = scene.get(field)
        if value not in CLS_TO_ID[field]:
            return None
        aux_cls[field] = CLS_TO_ID[field][value]

    aux_reg: Dict[str, float] = {}
    for field in AUX_REG_FIELDS:
        value = scene.get(field, None)
        if value is None:
            return None
        aux_reg[field] = norm(float(value), field)

    aux_bin = {
        "emotional_shift_trigger": float(bool(scene.get("emotional_shift_trigger", False)))
    }

    aux_ml: Dict[str, List[float]] = {}
    for field, labels in ML_LABELS.items():
        raw = scene.get(field, [])
        if isinstance(raw, str):
            raw = [item.strip() for item in raw.split(",") if item.strip()]
        vec = [0.0] * len(labels)
        for label in raw:
            idx = ML_TO_ID[field].get(label)
            if idx is not None:
                vec[idx] = 1.0
        if sum(vec) == 0:
            neutral_idx = ML_TO_ID[field].get("Neutral")
            if neutral_idx is not None:
                vec[neutral_idx] = 1.0
        aux_ml[field] = vec

    primary_emotion = int(max(range(len(aux_ml["emotion_tags"])), key=lambda i: aux_ml["emotion_tags"][i]))

    prefix = (
        f"[SCENE_ID] {scene_id} of {total_scenes}\n"
        f"[SCENE_POSITION] {position:.4f}\n"
        f"[SCENE_HEADER] {header or 'UNKNOWN'}\n"
    )
    formatted_text = clean_text(prefix + "\n" + scene_text)

    return SceneRecord(
        film_id=film_id,
        film_name=film_name,
        scene_id=scene_id,
        total_scenes=total_scenes,
        position_in_film=position,
        int_ext=int_ext,
        day_night=day_night,
        raw_scene_text=scene_text,
        formatted_text=formatted_text,
        aux_cls=aux_cls,
        aux_reg=aux_reg,
        aux_bin=aux_bin,
        aux_ml=aux_ml,
        primary_emotion=primary_emotion,
    )


def load_scene_records(annotation_root: str) -> List[SceneRecord]:
    files = resolve_annotation_files(annotation_root)
    print(f"Found {len(files)} annotation JSON file(s)")
    records: List[SceneRecord] = []

    for film_id, path in enumerate(files):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        scenes = data.get("annotations", []) if isinstance(data, dict) else data
        total_scenes = data.get("total_scenes", len(scenes)) if isinstance(data, dict) else len(scenes)
        film_name = data.get("script", Path(path).stem) if isinstance(data, dict) else Path(path).stem
        film_records = []
        for scene in scenes:
            parsed = parse_scene(scene, film_id=film_id, film_name=film_name, total_scenes=total_scenes)
            if parsed is not None:
                film_records.append(parsed)
        film_records.sort(key=lambda x: x.scene_id)
        records.extend(film_records)

    print(f"Loaded {len(records)} scene records")
    return records


def split_by_film(records: List[SceneRecord], val_ratio: float, seed: int) -> Tuple[List[SceneRecord], List[SceneRecord]]:
    film_ids = sorted({record.film_id for record in records})
    rng = random.Random(seed)
    rng.shuffle(film_ids)
    n_val = max(1, int(round(len(film_ids) * val_ratio)))
    val_films = set(film_ids[:n_val])
    train_records = [record for record in records if record.film_id not in val_films]
    val_records = [record for record in records if record.film_id in val_films]
    return train_records, val_records


def summarize_positive_map(records: List[SceneRecord], positive_map: Dict[int, List[int]], split_name: str) -> Dict[str, float]:
    anchors = len(positive_map)
    non_empty = sum(1 for values in positive_map.values() if values)
    total_pos = sum(len(values) for values in positive_map.values())
    avg_pos = total_pos / max(anchors, 1)
    same_film_rate = 0.0
    cross_film_rate = 0.0
    counted = 0

    for anchor_idx, candidates in positive_map.items():
        if not candidates:
            continue
        partner = records[candidates[0]]
        anchor = records[anchor_idx]
        counted += 1
        if anchor.film_id == partner.film_id:
            same_film_rate += 1.0
        else:
            cross_film_rate += 1.0

    same_film_rate /= max(counted, 1)
    cross_film_rate /= max(counted, 1)
    print(
        f"{split_name} positives | anchors={anchors} usable={non_empty} "
        f"avg_candidates={avg_pos:.2f} same_film_top1={same_film_rate:.2%} "
        f"cross_film_top1={cross_film_rate:.2%}"
    )
    return {
        "anchors": float(anchors),
        "usable": float(non_empty),
        "avg_candidates": float(avg_pos),
        "same_film_top1": float(same_film_rate),
        "cross_film_top1": float(cross_film_rate),
    }


def print_positive_pair_preview(records: List[SceneRecord], positive_map: Dict[int, List[int]], split_name: str, n: int = 5) -> List[dict]:
    """
    Preview positive pairs.  Replaces the heuristic `sim` score with
    `label_key_match` (1 if both scenes share the same full label key, 0 if
    they are a legacy pair that slipped in). With v3 mining all shown pairs
    should have label_key_match=1.
    """
    previews: List[dict] = []
    print(f"\n{split_name} positive-pair preview:")
    shown = 0
    for anchor_idx, candidates in positive_map.items():
        if not candidates:
            continue
        anchor = records[anchor_idx]
        partner = records[candidates[0]]
        n_buckets = CFG.get("label_key_n_buckets", 4)
        label_match = int(
            share_label_key(anchor, partner, n_buckets=n_buckets)
        )
        # Also compute heuristic sim for reference (displayed but not used for sampling).
        heuristic_sim = round(scene_similarity(anchor, partner), 4)
        row = {
            "film": anchor.film_name,
            "anchor_scene": anchor.scene_id,
            "positive_scene": partner.scene_id,
            "label_key_match": label_match,
            "heuristic_sim": heuristic_sim,
            "anchor_valence": ID_TO_CLS["emotional_valence"][anchor.aux_cls["emotional_valence"]],
            "positive_valence": ID_TO_CLS["emotional_valence"][partner.aux_cls["emotional_valence"]],
            "anchor_tone": ID_TO_CLS["scene_interaction_tone"][anchor.aux_cls["scene_interaction_tone"]],
            "positive_tone": ID_TO_CLS["scene_interaction_tone"][partner.aux_cls["scene_interaction_tone"]],
        }
        previews.append(row)
        print(
            f"  {anchor.film_name} | scene {anchor.scene_id} -> {partner.scene_id} | "
            f"label_match={label_match} heuristic_sim={heuristic_sim:.3f} | "
            f"valence={row['anchor_valence']}->{row['positive_valence']} | "
            f"tone={row['anchor_tone']}->{row['positive_tone']}"
        )
        shown += 1
        if shown >= n:
            break
    if shown == 0:
        print("  No positive pairs available.")
    return previews


def setup_hf_and_wandb(cfg: dict):
    hf_repo_id = f"{cfg['hf_username']}/{cfg['hf_repo_name']}"
    wandb_run = None

    if cfg.get("push_to_hub", False):
        try:
            os.environ["HF_TOKEN"] = cfg["hf_token"]
            login(token=cfg["hf_token"], add_to_git_credential=False)
            print(f"Hugging Face ready: repo will be pushed to {hf_repo_id}")
        except Exception as exc:
            print(f"Hugging Face login failed; push will be skipped. Reason: {exc}")
            cfg["push_to_hub"] = False

    if cfg.get("wandb_enabled", False):
        if wandb is None:
            print("wandb is not installed; W&B logging disabled")
            cfg["wandb_enabled"] = False
        else:
            try:
                os.environ["WANDB_API_KEY"] = cfg["wandb_api_key"]
                wandb.login(key=cfg["wandb_api_key"], relogin=True)
                wandb_run = wandb.init(
                    project=cfg["wandb_project"],
                    entity=cfg["wandb_entity"],
                    name=cfg["wandb_run_name"],
                    config=public_cfg(cfg),
                    job_type="train",
                    reinit=True,
                )
                print(
                    f"W&B ready: entity={cfg['wandb_entity']} "
                    f"project={cfg['wandb_project']} run={cfg['wandb_run_name']}"
                )
                if getattr(wandb_run, "url", None):
                    print(f"W&B run URL: {wandb_run.url}")
            except Exception as exc:
                print(f"W&B init failed; training will continue without W&B. Reason: {exc}")
                cfg["wandb_enabled"] = False
                wandb_run = None

    return hf_repo_id, wandb_run


def wandb_log_if_available(wandb_run, payload: dict, step: Optional[int] = None) -> None:
    if wandb_run is None:
        return
    cleaned = {}
    for key, value in payload.items():
        if value is None:
            continue  # skip optional metrics that didn't fire this step (e.g. mlm on non-MLM steps)
        if isinstance(value, (int, float)) and math.isfinite(value):
            cleaned[key] = value
    if step is None:
        wandb_run.log(cleaned)
    else:
        wandb_run.log(cleaned, step=step)


def write_model_card(backbone_dir: Path, cfg: dict, best_metrics: dict, dataset_summary: dict) -> None:
    metrics_text = "\n".join(f"- {k}: {v:.4f}" for k, v in best_metrics.items())
    summary_text = "\n".join(f"- {k}: {v}" for k, v in dataset_summary.items())
    readme = f"""# Module 0 Scene Encoder (v3 — Supervised Contrastive)

Joint pretraining for movie-scene understanding with:
- **supervised contrastive learning** with label-key positives (no heuristic noise)
  and full-dataset label-based negatives (no 200-sample window)
- full-batch SupCon so every in-batch same-key scene contributes as a positive
- masked language modelling on annotation scene_text
- auxiliary scene-label prediction (SmoothL1 regression, label-smoothed classification)

## Backbone
- base_model: {cfg['backbone']}
- embedding_dim: {cfg['embed_dim']}

## Dataset Summary
{summary_text}

## Best Validation Metrics
{metrics_text}

## Intended Use
Use this encoder as the backbone for Module 1 by setting:

```python
CFG["backbone"] = "/kaggle/working/module0_backbone"
```
"""
    with open(backbone_dir / "README.md", "w", encoding="utf-8") as f:
        f.write(readme)


def push_artifacts_to_hub(cfg: dict, hf_repo_id: str, best_metrics: dict, dataset_summary: dict) -> Optional[str]:
    if not cfg.get("push_to_hub", False):
        return None

    output_dir = Path(cfg["output_dir"])
    backbone_dir = output_dir / "module0_backbone"
    best_ckpt_path = output_dir / "module0_best.pt"
    metrics_path = output_dir / "module0_metrics.json"

    if not backbone_dir.exists():
        print("Backbone directory missing; cannot push to Hugging Face")
        return None

    metrics_payload = {
        "repo_id": hf_repo_id,
        "timestamp_utc": datetime.utcnow().isoformat(),
        "best_metrics": best_metrics,
        "dataset_summary": dataset_summary,
        "config": public_cfg(cfg),
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    write_model_card(backbone_dir, cfg, best_metrics, dataset_summary)

    try:
        api = HfApi(token=cfg["hf_token"])
        api.create_repo(repo_id=hf_repo_id, repo_type="model", private=cfg["hub_private"], exist_ok=True)
        api.upload_folder(
            repo_id=hf_repo_id,
            repo_type="model",
            folder_path=str(backbone_dir),
            commit_message="Upload Module 0 backbone v2",
        )
        if best_ckpt_path.exists():
            api.upload_file(
                path_or_fileobj=str(best_ckpt_path),
                path_in_repo="module0_best.pt",
                repo_id=hf_repo_id,
                repo_type="model",
                commit_message="Upload Module 0 checkpoint v2",
            )
        api.upload_file(
            path_or_fileobj=str(metrics_path),
            path_in_repo="module0_metrics.json",
            repo_id=hf_repo_id,
            repo_type="model",
            commit_message="Upload Module 0 metrics v2",
        )
        url = f"https://huggingface.co/{hf_repo_id}"
        print(f"Hugging Face push complete: {url}")
        return url
    except Exception as exc:
        print(f"Failed to push artifacts to Hugging Face: {exc}")
        return None


# =============================================================================
# SCENE SIMILARITY FOR CONTRASTIVE POSITIVES
# =============================================================================
def jaccard_from_binary_lists(a: List[float], b: List[float]) -> float:
    inter = sum(1.0 for x, y in zip(a, b) if x > 0 and y > 0)
    union = sum(1.0 for x, y in zip(a, b) if x > 0 or y > 0)
    return inter / union if union > 0 else 0.0


def closeness(a: float, b: float) -> float:
    return max(0.0, 1.0 - abs(a - b))


def valence_bucket(v: float) -> int:
    return min(4, int((v + 1.0) * 2.5))


def scene_similarity(a: SceneRecord, b: SceneRecord) -> float:
    same_film_flow = 0.0
    if a.film_id == b.film_id:
        distance = abs(a.scene_id - b.scene_id)
        same_film_flow = math.exp(-distance / 6.0)

    score = 0.0
    score += 0.15 * float(a.aux_cls["emotional_valence"] == b.aux_cls["emotional_valence"])
    score += 0.13 * jaccard_from_binary_lists(a.aux_ml["emotion_tags"], b.aux_ml["emotion_tags"])
    score += 0.11 * closeness(a.aux_reg["scene_valence_continuous"], b.aux_reg["scene_valence_continuous"])
    score += 0.10 * closeness(a.aux_reg["scene_tension_raw"], b.aux_reg["scene_tension_raw"])
    score += 0.10 * closeness(a.aux_reg["scene_arousal"], b.aux_reg["scene_arousal"])
    score += 0.12 * float(a.aux_cls["scene_interaction_tone"] == b.aux_cls["scene_interaction_tone"])
    score += 0.05 * float(a.aux_cls["conflict_nature"] == b.aux_cls["conflict_nature"])
    score += 0.07 * closeness(a.aux_reg["pacing_intensity"], b.aux_reg["pacing_intensity"])
    score += 0.03 * closeness(a.aux_reg["action_intensity"], b.aux_reg["action_intensity"])
    score += 0.04 * float(a.aux_cls["narrative_arc_position"] == b.aux_cls["narrative_arc_position"])
    score += 0.01 * float(a.aux_cls["acoustic_space"] == b.aux_cls["acoustic_space"])
    score += 0.01 * float(a.aux_cls["reality_layer"] == b.aux_cls["reality_layer"])
    score += 0.01 * float(a.int_ext == b.int_ext)
    score += 0.01 * float(a.day_night == b.day_night)
    score += 0.06 * same_film_flow
    return score


# =============================================================================
# LABEL-KEY BASED SUPERVISED CONTRASTIVE MINING  (v3)
# =============================================================================

def normalize_reg_for_label_key(record: "SceneRecord", field: str) -> float:
    """
    Return a unit-interval value for label-key bucketing.

    SceneRecord.aux_reg is normalized at ingest in this file, but this helper
    keeps build_label_key() robust if future callers construct records from raw
    regression values instead.
    """
    value = float(record.aux_reg[field])
    if getattr(record, "aux_reg_is_normalized", True):
        return max(0.0, min(1.0, value))
    return norm(value, field)


def bucket_unit_interval(value: float, n_buckets: int) -> int:
    clipped = max(0.0, min(1.0, float(value)))
    return min(n_buckets - 1, int(clipped * n_buckets))


def build_label_key(record: "SceneRecord", n_buckets: int = 4) -> tuple:
    """
    Return a discrete, deterministic identity tuple for a scene drawn
    entirely from its structured annotation labels.

    Two scenes with the same key are "strong positives": they share the same
    emotional valence, interaction tone, narrative position, primary emotion,
    and binned continuous values for tension / arousal / valence.

    Why this is better than the heuristic:
    - Deterministic: two records either match or they don't. No floating-point
      threshold to tune.
    - Derived from clean, human-annotated labels — not a weighted sum of
      label coincidences that can score 0.55 for two quite different scenes.
    - Continuous fields are normalized into the same [0, 1] space before
      bucketing, so raw-vs-normalized storage and zero-crossings stay stable.
    """
    tension_norm = normalize_reg_for_label_key(record, "scene_tension_raw")
    arousal_norm = normalize_reg_for_label_key(record, "scene_arousal")
    valence_norm = normalize_reg_for_label_key(record, "scene_valence_continuous")
    return (
        record.aux_cls["emotional_valence"],            # 4 classes
        record.aux_cls["scene_interaction_tone"],       # 5 classes
        record.aux_cls["narrative_arc_position"],       # 5 classes
        record.primary_emotion,                         # 7 classes
        bucket_unit_interval(tension_norm, n_buckets),  # n_buckets bins
        bucket_unit_interval(arousal_norm, n_buckets),  # n_buckets bins
        bucket_unit_interval(valence_norm, n_buckets),  # n_buckets bins
    )


def share_label_key(a: "SceneRecord", b: "SceneRecord", n_buckets: int = 4) -> bool:
    return build_label_key(a, n_buckets) == build_label_key(b, n_buckets)


def build_label_index(
    records: List["SceneRecord"],
    cfg: dict,
) -> Tuple[Dict[tuple, List[int]],          # label_key → [indices with same key]
           Dict[tuple, List[int]]]:          # neg_key_prefix → [indices for hard-neg lookup]
    """
    Build two inverted indexes over the full record list in a single pass:

    1. pos_index[label_key] = list of all record indices that share that exact key.
       Used by build_positive_map_v3 to find clean same-label positives.

    2. neg_index[(valence, tone, arc)] = list of all record indices having
       EXACTLY those three values.  A negative for anchor A is any scene from
       a bucket where valence != A.valence AND tone != A.tone AND arc != A.arc.
       We store by (valence, tone, arc) so the lookup is a set difference over
       three inverted lists — O(1) per query after build.

    Complexity: O(N) to build; O(1) per query.
    Scales to any dataset size without the 200-sample window approximation.
    """
    n_buckets = cfg.get("label_key_n_buckets", 4)
    pos_index: Dict[tuple, List[int]] = defaultdict(list)
    neg_index: Dict[tuple, List[int]] = defaultdict(list)   # keyed by (val, tone, arc)

    for idx, record in enumerate(records):
        key = build_label_key(record, n_buckets)
        pos_index[key].append(idx)
        # Store under the three-dim prefix for fast negative lookup
        neg_index[(
            record.aux_cls["emotional_valence"],
            record.aux_cls["scene_interaction_tone"],
            record.aux_cls["narrative_arc_position"],
        )].append(idx)

    n_keys = len(pos_index)
    avg_per_key = sum(len(v) for v in pos_index.values()) / max(n_keys, 1)
    print(
        f"Label index built over {len(records)} records | "
        f"unique label_keys={n_keys} | avg_per_key={avg_per_key:.1f}"
    )
    return dict(pos_index), dict(neg_index)


def build_positive_map_v3(
    records: List["SceneRecord"],
    pos_index: Dict[tuple, List[int]],
    cfg: dict,
) -> Dict[int, List[int]]:
    """
    Build a positive pool for each anchor using ONLY exact label-key matches.

    No heuristic scores. No medium-similarity tier. No neighbour fallback
    that smuggles ambiguous pairs back in.

    If an anchor has no same-key partner (rare for small datasets), it is
    silently excluded from training rather than given a noisy positive.
    A summary is printed so you can see how many anchors are usable.
    """
    rng = random.Random(cfg["seed"])
    topk = cfg.get("positive_topk", 8)
    n_buckets = cfg.get("label_key_n_buckets", 4)
    positive_map: Dict[int, List[int]] = {}

    for idx, record in enumerate(records):
        key = build_label_key(record, n_buckets)
        same_key = [i for i in pos_index.get(key, []) if i != idx]
        if not same_key:
            # No clean positive exists for this anchor; exclude from training.
            # This is correct behaviour: better to skip than use a noisy positive.
            positive_map[idx] = []
            continue
        rng.shuffle(same_key)
        positive_map[idx] = same_key[:topk]

    usable = sum(1 for v in positive_map.values() if v)
    no_pos  = len(records) - usable
    avg_pool = sum(len(v) for v in positive_map.values()) / max(usable, 1)
    print(
        f"Positive map (label-key): {usable}/{len(records)} anchors usable "
        f"| {no_pos} excluded (no same-key partner) "
        f"| avg_pool={avg_pool:.2f}"
    )
    if usable < 0.5 * len(records):
        print(
            "  [WARNING] Fewer than 50% of anchors have clean positives. "
            "Consider loosening label_key_n_buckets or checking label diversity."
        )
    return positive_map


def build_negative_map_v3(
    records: List["SceneRecord"],
    neg_index: Dict[tuple, List[int]],
    cfg: dict,
    usable_indices: Optional[List[int]] = None,
) -> Dict[int, List[int]]:
    """
    Build a guaranteed-negative pool for each anchor using the inverted index.

    A scene is a guaranteed negative for anchor A iff it differs on ALL three
    highest-weight label dimensions simultaneously:
        emotional_valence   ≠  A.emotional_valence
        scene_interaction_tone  ≠  A.scene_interaction_tone
        narrative_arc_position  ≠  A.narrative_arc_position

    This is a strict logical criterion — no floating-point threshold — and
    it uses the full dataset (not a 200-sample window), so every record has
    access to the best available negatives regardless of dataset size.

    Implementation: iterate over all (val, tone, arc) triples that differ on
    all three dimensions from the anchor's triple, collect their indices from
    neg_index, then keep the hardest valid negatives by heuristic similarity.
    """
    pool_size = cfg.get("negative_pool_size", 48)
    indices_to_process = usable_indices if usable_indices is not None else list(range(len(records)))

    val_values  = list(range(len(CLS_LABELS["emotional_valence"])))
    tone_values = list(range(len(CLS_LABELS["scene_interaction_tone"])))
    arc_values  = list(range(len(CLS_LABELS["narrative_arc_position"])))

    negative_map: Dict[int, List[int]] = {}

    for idx in indices_to_process:
        record = records[idx]
        a_val  = record.aux_cls["emotional_valence"]
        a_tone = record.aux_cls["scene_interaction_tone"]
        a_arc  = record.aux_cls["narrative_arc_position"]

        # Collect all indices that differ on all three dims.
        # We iterate over (val, tone, arc) triples — there are at most
        # 4*5*5=100 distinct triples, so this inner loop is tiny.
        candidates: List[int] = []
        for val in val_values:
            if val == a_val:
                continue
            for tone in tone_values:
                if tone == a_tone:
                    continue
                for arc in arc_values:
                    if arc == a_arc:
                        continue
                    bucket_list = neg_index.get((val, tone, arc), [])
                    candidates.extend(bucket_list)

        # Remove self and deduplicate (a scene can appear in multiple buckets).
        deduped: List[int] = []
        seen = set()
        for candidate_idx in candidates:
            if candidate_idx == idx or candidate_idx in seen:
                continue
            seen.add(candidate_idx)
            deduped.append(candidate_idx)

        if not deduped:
            negative_map[idx] = []
            continue

        if len(deduped) > pool_size:
            scored = sorted(
                deduped,
                key=lambda j: (scene_similarity(record, records[j]), -j),
                reverse=True,
            )
            negative_map[idx] = scored[:pool_size]
        else:
            negative_map[idx] = deduped

    usable  = sum(1 for v in negative_map.values() if v)
    avg_neg = sum(len(v) for v in negative_map.values()) / max(usable, 1)
    print(
        f"Negative map (label-key): {usable}/{len(indices_to_process)} usable anchors have negatives "
        f"| avg_neg_pool={avg_neg:.1f}"
    )
    return negative_map


# Keep old names as thin wrappers so nothing in main() breaks if called by name.
def build_positive_map(records: List["SceneRecord"], cfg: dict) -> Dict[int, List[int]]:
    """Wrapper: builds the label index then delegates to build_positive_map_v3."""
    pos_index, _ = build_label_index(records, cfg)
    return build_positive_map_v3(records, pos_index, cfg)


def build_negative_map(records: List["SceneRecord"], cfg: dict) -> Dict[int, List[int]]:
    """Wrapper: builds the label index then delegates to build_negative_map_v3."""
    _, neg_index = build_label_index(records, cfg)
    return build_negative_map_v3(records, neg_index, cfg)


# =============================================================================
# DATASETS
# =============================================================================
class ContrastiveSceneDataset(Dataset):
    def __init__(
        self,
        records: List[SceneRecord],
        positive_map: Dict[int, List[int]],
        # FIX: accept precomputed negative pool.
        # Each anchor now yields (anchor, strong_positive, strong_negatives)
        # instead of letting random batch collisions supply the negatives.
        negative_map: Optional[Dict[int, List[int]]] = None,
        repeats: int = 1,
        random_positive: bool = True,
        seed: int = 42,
        num_explicit_negs: int = 4,
    ):
        self.records = records
        self.positive_map = positive_map
        self.negative_map = negative_map or {}
        self.anchor_indices = [idx for idx, cands in positive_map.items() if cands]
        self.anchor_indices = self.anchor_indices * max(1, repeats)
        self.random_positive = random_positive
        self.rng = random.Random(seed)
        self.num_explicit_negs = max(0, int(num_explicit_negs))

    def __len__(self) -> int:
        return len(self.anchor_indices)

    def __getitem__(self, idx: int) -> dict:
        anchor_idx = self.anchor_indices[idx]
        candidates = self.positive_map[anchor_idx]
        # Training can sample positives; validation should be deterministic.
        if self.random_positive and len(candidates) > 1:
            positive_idx = self.rng.choice(candidates)
        else:
            positive_idx = candidates[0]

        # Sample up to `num_explicit_negs` strong negatives from the pool so
        # each SupCon batch contains hard, label-verified negatives in addition
        # to the sampled co-positives.
        neg_pool = self.negative_map.get(anchor_idx, [])
        if len(neg_pool) >= self.num_explicit_negs and self.random_positive:
            sampled_negs = self.rng.sample(neg_pool, self.num_explicit_negs)
        else:
            sampled_negs = list(neg_pool[:self.num_explicit_negs])

        return {
            "anchor": self.records[anchor_idx],
            "positive": self.records[positive_idx],
            "anchor_idx": anchor_idx,
            # List of SceneRecord objects that are strong negatives for this anchor.
            "explicit_negatives": [self.records[n] for n in sampled_negs],
        }


class ScenePairCollator:
    def __init__(self, tokenizer, max_length: int, label_key_n_buckets: int = 4):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label_key_n_buckets = label_key_n_buckets

    def _encode_records(self, records: List[SceneRecord]) -> dict:
        enc = self.tokenizer(
            [record.formatted_text for record in records],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        cls_labels = {
            field: torch.tensor([record.aux_cls[field] for record in records], dtype=torch.long)
            for field in AUX_CLS_FIELDS
        }
        reg_labels = {
            field: torch.tensor([record.aux_reg[field] for record in records], dtype=torch.float32)
            for field in AUX_REG_FIELDS
        }
        bin_labels = {
            field: torch.tensor([record.aux_bin[field] for record in records], dtype=torch.float32)
            for field in BIN_FIELDS
        }
        ml_labels = {
            field: torch.tensor([record.aux_ml[field] for record in records], dtype=torch.float32)
            for field in AUX_ML_FIELDS
        }
        meta = {
            "scene_id": torch.tensor([record.scene_id for record in records], dtype=torch.long),
            "film_id": torch.tensor([record.film_id for record in records], dtype=torch.long),
            "position_in_film": torch.tensor(
                [record.position_in_film for record in records], dtype=torch.float32
            ),
        }
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "cls_labels": cls_labels,
            "reg_labels": reg_labels,
            "bin_labels": bin_labels,
            "ml_labels": ml_labels,
            "meta": meta,
        }

    def _dedupe_records(self, batch: List[dict]) -> List[SceneRecord]:
        records: List[SceneRecord] = []
        seen = set()
        for item in batch:
            ordered_records = [item["anchor"], item["positive"], *item.get("explicit_negatives", [])]
            for record in ordered_records:
                key = (record.film_id, record.scene_id)
                if key in seen:
                    continue
                seen.add(key)
                records.append(record)
        return records

    def _build_positive_mask(self, records: List[SceneRecord]) -> Tuple[List[tuple], torch.Tensor]:
        label_keys = [build_label_key(record, self.label_key_n_buckets) for record in records]
        n = len(records)
        positive_mask = torch.zeros(n, n, dtype=torch.bool)
        for i in range(n):
            for j in range(n):
                if i != j and label_keys[i] == label_keys[j]:
                    positive_mask[i, j] = True
        return label_keys, positive_mask

    def __call__(self, batch: List[dict]) -> dict:
        records = self._dedupe_records(batch)
        label_keys, positive_mask = self._build_positive_mask(records)
        return {
            "scene": self._encode_records(records),
            "label_keys": label_keys,
            "positive_mask": positive_mask,
        }


class ScriptChunkDataset(Dataset):
    def __init__(self, chunks: List[str]):
        self.chunks = chunks

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, idx: int) -> str:
        return self.chunks[idx]


class MLMCollator:
    def __init__(self, tokenizer, max_length: int, mlm_probability: float):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=mlm_probability,
            pad_to_multiple_of=8,
        )

    def __call__(self, batch_texts: List[str]) -> dict:
        enc = self.tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_special_tokens_mask=True,
        )
        features = []
        for i in range(len(batch_texts)):
            features.append({k: enc[k][i] for k in enc})
        return self.data_collator(features)


class SceneEmbeddingDataset(Dataset):
    def __init__(self, records: List[SceneRecord]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> SceneRecord:
        return self.records[idx]


class SceneEmbeddingCollator:
    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: List[SceneRecord]) -> dict:
        enc = self.tokenizer(
            [record.formatted_text for record in batch],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "scene_id": torch.tensor([record.scene_id for record in batch], dtype=torch.long),
            "film_id": torch.tensor([record.film_id for record in batch], dtype=torch.long),
            "position_in_film": torch.tensor([record.position_in_film for record in batch], dtype=torch.float32),
        }


def build_mlm_chunks_from_scene_records(records: List[SceneRecord]) -> List[str]:
    chunks: List[str] = []
    for record in records:
        text = clean_text(record.raw_scene_text)
        if len(text) < 40:
            continue
        split_chunks = chunk_script_text(text, words_per_chunk=180, overlap=40)
        if split_chunks:
            chunks.extend(split_chunks)
        else:
            if len(text.split()) >= 20:
                chunks.append(text)
    print(f"Built {len(chunks)} MLM chunks from scene_text")
    return chunks


# =============================================================================
# MODEL
# =============================================================================
class Module0SceneEncoder(nn.Module):
    def __init__(self, backbone: str, embed_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        # Load in bf16 if available — halves weight memory (44M params × 2 bytes vs 4).
        # The training loop runs autocast(bf16) anyway, so this is consistent.
        _load_dtype = (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float32
        )
        self.mlm_model = AutoModelForMaskedLM.from_pretrained(
            backbone,
            torch_dtype=_load_dtype,
        )
        # Keep a float32 copy only if bf16 is not available (legacy path).
        if _load_dtype == torch.float32:
            self.mlm_model = self.mlm_model.float()
        self.base_model_prefix = self.mlm_model.base_model_prefix
        self.encoder = getattr(self.mlm_model, self.base_model_prefix)
        hidden = self.mlm_model.config.hidden_size

        self.shared = nn.Sequential(
            nn.LayerNorm(hidden, eps=1e-6),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.proj_in = nn.Linear(hidden, embed_dim)
        self.proj_mid = nn.Sequential(
            nn.LayerNorm(embed_dim, eps=1e-6),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )

        self.cls_heads = nn.ModuleDict(
            {
                field: nn.Sequential(
                    nn.Linear(hidden, hidden // 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden // 2, len(labels)),
                )
                for field, labels in CLS_LABELS.items()
            }
        )
        self.reg_heads = nn.ModuleDict(
            {
                field: nn.Sequential(
                    nn.Linear(hidden, hidden // 3),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden // 3, 1),
                )
                for field in REG_RANGES
            }
        )
        self.bin_heads = nn.ModuleDict(
            {
                field: nn.Sequential(
                    nn.Linear(hidden, hidden // 3),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden // 3, 1),
                )
                for field in BIN_FIELDS
            }
        )
        self.ml_heads = nn.ModuleDict(
            {
                field: nn.Sequential(
                    nn.Linear(hidden, hidden // 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden // 2, len(labels)),
                )
                for field, labels in ML_LABELS.items()
            }
        )

        # Initialise regression head output biases so sigmoid(bias)=0.5 at init.
        # sigmoid(0.0)=0.5 is the normalised midpoint — correct since encode()
        # applies sigmoid() on top of these heads. Using 0.5 directly (as before)
        # would give sigmoid(0.5)≈0.622 and bias every prediction high from step 0.
        for head in self.reg_heads.values():
            final_linear = head[-1]
            if isinstance(final_linear, nn.Linear):
                nn.init.zeros_(final_linear.weight)
                nn.init.constant_(final_linear.bias, 0.0)  # sigmoid(0.0)=0.5

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        pooled = mean_pool(outputs.last_hidden_state, attention_mask)
        shared = self.shared(pooled)

        proj_base = self.proj_in(shared)
        # Clamp before normalisation to prevent NaN from extreme values in bf16
        proj_combined = (proj_base + self.proj_mid(proj_base)).clamp(-50.0, 50.0)
        embedding = F.normalize(proj_combined, dim=-1)

        aux_outputs = {
            "cls": {field: head(shared) for field, head in self.cls_heads.items()},
            "reg": {field: torch.sigmoid(head(shared)).squeeze(-1) for field, head in self.reg_heads.items()},
            "bin": {field: head(shared).squeeze(-1) for field, head in self.bin_heads.items()},
            "ml": {field: head(shared) for field, head in self.ml_heads.items()},
        }
        return embedding, aux_outputs

    def forward_mlm(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        outputs = self.mlm_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True,
        )
        return outputs.loss


# =============================================================================
# LOSSES + METRICS
# =============================================================================
def supervised_contrastive_loss(
    emb: torch.Tensor,
    positive_mask: torch.Tensor,
    temperature: float,
) -> Tuple[torch.Tensor, float]:
    """
    Full supervised contrastive loss over all samples in the batch.

    `positive_mask[i, j]` is True when sample j is a non-self positive for
    anchor i (same label key). Every in-batch co-positive contributes to the
    numerator, and samples with no positive partner are ignored for the loss.
    """
    n = emb.size(0)
    if n == 0:
        zero = emb.new_zeros(1)
        return zero, 0.0

    positive_mask = positive_mask.to(device=emb.device, dtype=torch.bool)
    self_mask = torch.eye(n, dtype=torch.bool, device=emb.device)
    sim = torch.matmul(emb, emb.t()).clamp(-50.0, 50.0) / temperature
    sim_no_self = sim.masked_fill(self_mask, -1e4)
    log_probs = sim_no_self - torch.logsumexp(sim_no_self, dim=1, keepdim=True)

    pos_counts = positive_mask.sum(dim=1)
    has_positive = pos_counts > 0
    if not has_positive.any():
        zero = emb.new_zeros(1)
        return zero, 0.0

    pos_mask_float = positive_mask.float()
    per_anchor = -(log_probs * pos_mask_float).sum(dim=1) / pos_counts.clamp(min=1).float()
    loss = safe_loss(per_anchor[has_positive].mean(), "sup_con")

    top1 = sim_no_self.argmax(dim=1)
    anchor_idx = torch.arange(n, device=emb.device)
    r_at_1 = float(
        positive_mask[anchor_idx, top1][has_positive].float().mean().item()
    )
    return loss, r_at_1


def compute_aux_loss(
    aux_outputs: dict,
    labels: dict,
    device: torch.device,
    label_smoothing: float = 0.0,
) -> Tuple[torch.Tensor, dict]:
    """
    Weighted auxiliary loss.

    Changes vs v1:
    - SmoothL1 (β=0.1) replaces MSE for regression.
      SmoothL1 with β=0.1 behaves like L1 for |error|>0.1 and L2 for smaller
      errors: more robust to outliers, no need for ad-hoc ×10 scaling hack.
      We keep a modest scale factor (5.0) to stay in the same CE magnitude range.
    - label_smoothing on classification CE (ε=0.05 by default)
    - All per-term losses guarded with safe_loss()
    """
    SMOOTH_L1_BETA = 0.1
    REG_SCALE_FACTOR = 5.0  # reduced from 10.0; SmoothL1 has a better scale

    total = torch.zeros(1, device=device)
    denom = 0.0
    stats = {
        "cls_acc_sum": 0.0, "cls_acc_n": 0,
        "reg_mae_sum": 0.0, "reg_mae_n": 0,
        "bin_acc_sum": 0.0, "bin_acc_n": 0,
        "per_task_loss": {},
    }

    for field in AUX_CLS_FIELDS:
        logits = aux_outputs["cls"][field]
        target = labels["cls_labels"][field].to(device)
        loss = safe_loss(
            F.cross_entropy(logits, target, label_smoothing=label_smoothing),
            f"cls/{field}"
        )
        weight = AUX_LOSS_W[field]
        total = total + weight * loss
        denom += weight
        stats["per_task_loss"][field] = float(loss.item())
        pred = logits.argmax(dim=1)
        stats["cls_acc_sum"] += float((pred == target).float().mean().item())
        stats["cls_acc_n"] += 1

    for field in AUX_REG_FIELDS:
        pred = aux_outputs["reg"][field]
        target = labels["reg_labels"][field].to(device)
        loss = safe_loss(
            F.smooth_l1_loss(pred, target, beta=SMOOTH_L1_BETA) * REG_SCALE_FACTOR,
            f"reg/{field}"
        )
        weight = AUX_LOSS_W[field]
        total = total + weight * loss
        denom += weight
        stats["per_task_loss"][field] = float(loss.item())
        mae = (denorm(pred.detach(), field) - denorm(target.detach(), field)).abs().mean()
        stats["reg_mae_sum"] += float(mae.item())
        stats["reg_mae_n"] += 1

    for field in BIN_FIELDS:
        logits = aux_outputs["bin"][field]
        target = labels["bin_labels"][field].to(device)
        loss = safe_loss(
            F.binary_cross_entropy_with_logits(logits, target),
            f"bin/{field}"
        )
        weight = AUX_LOSS_W[field]
        total = total + weight * loss
        denom += weight
        stats["per_task_loss"][field] = float(loss.item())
        pred = (torch.sigmoid(logits) >= 0.5).float()
        stats["bin_acc_sum"] += float((pred == target).float().mean().item())
        stats["bin_acc_n"] += 1

    for field in AUX_ML_FIELDS:
        logits = aux_outputs["ml"][field]
        target = labels["ml_labels"][field].to(device)
        loss = safe_loss(
            F.binary_cross_entropy_with_logits(logits, target),
            f"ml/{field}"
        )
        weight = AUX_LOSS_W[field]
        total = total + weight * loss
        denom += weight
        stats["per_task_loss"][field] = float(loss.item())

    return safe_loss(total / max(denom, 1e-8), "aux_total"), stats


def merge_stats(dst: dict, src: dict) -> None:
    for key, value in src.items():
        if key == "per_task_loss":
            continue
        if isinstance(value, (int, float)):
            dst[key] = dst.get(key, 0.0) + value


def average_stats(stats: dict) -> dict:
    cls_acc = stats["cls_acc_sum"] / max(stats["cls_acc_n"], 1)
    reg_mae = stats["reg_mae_sum"] / max(stats["reg_mae_n"], 1)
    bin_acc = stats["bin_acc_sum"] / max(stats["bin_acc_n"], 1)
    return {
        "avg_cls_acc": cls_acc,
        "avg_reg_mae": reg_mae,
        "avg_bin_acc": bin_acc,
    }


# =============================================================================
# LAYER-WISE FREEZING  (v4)
# =============================================================================
def freeze_deberta_layers(model: "Module0SceneEncoder", freeze_up_to_layer: int) -> None:
    """
    Freeze DeBERTa encoder layers 0..freeze_up_to_layer-1.
    Embeddings are always frozen regardless of the layer argument.
    All heads (cls/reg/bin/ml), the projection layers, and the shared MLP
    are never touched — they remain trainable at all times.

    Why: with contrastive loss near log(N) (i.e. zero signal), backpropagating
    through all 183M DeBERTa params corrupts the pretrained representations
    before the heads have had any chance to stabilise.  Freezing the bottom
    layers gives the top layers and heads clean, stable features to work from.
    """
    encoder = model.encoder  # the bare DeBERTa encoder (no MLM head)

    # Always freeze embeddings — they are universal and don't need updating.
    if hasattr(encoder, "embeddings"):
        for param in encoder.embeddings.parameters():
            param.requires_grad = False

    # Freeze / unfreeze transformer layers individually.
    transformer_layers = None
    if hasattr(encoder, "encoder") and hasattr(encoder.encoder, "layer"):
        transformer_layers = encoder.encoder.layer          # DeBERTa-v3
    elif hasattr(encoder, "transformer") and hasattr(encoder.transformer, "layer"):
        transformer_layers = encoder.transformer.layer     # fallback

    if transformer_layers is not None:
        for layer_idx, layer in enumerate(transformer_layers):
            requires = layer_idx >= freeze_up_to_layer
            for param in layer.parameters():
                param.requires_grad = requires

    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[freeze] freeze_up_to_layer={freeze_up_to_layer} | "
        f"frozen={frozen/1e6:.1f}M params | trainable={trainable/1e6:.1f}M params"
    )


# =============================================================================
# TRAIN / VAL
# =============================================================================
def to_device(batch: dict, device: torch.device) -> dict:
    moved = {}
    for key, value in batch.items():
        if isinstance(value, dict):
            moved[key] = to_device(value, device)
        elif torch.is_tensor(value):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def cycle_next(iterator, loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def get_amp_settings(cfg: dict, device: torch.device) -> Tuple[bool, torch.dtype, bool]:
    amp_enabled = device.type == "cuda" and bool(cfg.get("use_fp16", True))
    amp_dtype = torch.float16
    if amp_enabled and bool(cfg.get("prefer_bf16", True)):
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
    use_scaler = amp_enabled and amp_dtype == torch.float16
    return amp_enabled, amp_dtype, use_scaler


def validate(model, loader, device, cfg, temperature: float) -> dict:
    model.eval()
    amp_enabled, amp_dtype, _ = get_amp_settings(cfg, device)
    total_loss = 0.0
    total_contrastive = 0.0
    total_aux = 0.0
    total_r1 = 0.0
    num_batches = 0
    agg_stats = {
        "cls_acc_sum": 0.0, "cls_acc_n": 0,
        "reg_mae_sum": 0.0, "reg_mae_n": 0,
        "bin_acc_sum": 0.0, "bin_acc_n": 0,
        "per_task_loss": defaultdict(float),
        "per_task_n": 0,
    }

    with torch.no_grad():
        for batch in tqdm(loader, desc="Validation", leave=False):
            batch = to_device(batch, device)
            with autocast(enabled=amp_enabled, dtype=amp_dtype):
                scene_emb, scene_aux = model.encode(
                    batch["scene"]["input_ids"], batch["scene"]["attention_mask"]
                )
                contrastive_loss, r_at_1 = supervised_contrastive_loss(
                    scene_emb,
                    batch["positive_mask"],
                    temperature,
                )
                aux_loss, scene_stats = compute_aux_loss(
                    scene_aux, batch["scene"], device, cfg["cls_label_smoothing"]
                )
                loss = cfg["contrastive_weight"] * contrastive_loss + cfg["aux_weight"] * aux_loss

            if not torch.isfinite(loss):
                continue  # skip non-finite validation batches

            total_loss += float(loss.item())
            total_contrastive += float(contrastive_loss.item())
            total_aux += float(aux_loss.item())
            total_r1 += r_at_1
            num_batches += 1
            merge_stats(agg_stats, scene_stats)

            for field, value in scene_stats.get("per_task_loss", {}).items():
                agg_stats["per_task_loss"][field] += value
            agg_stats["per_task_n"] += 1

    avg_aux = average_stats(agg_stats)
    n = max(num_batches, 1)
    n_task = max(agg_stats["per_task_n"], 1)

    per_task_avg = {
        f"val_task/{field}": v / n_task
        for field, v in agg_stats["per_task_loss"].items()
    }

    return {
        "val_loss": total_loss / n,
        "val_contrastive_loss": total_contrastive / n,
        "val_aux_loss": total_aux / n,
        "val_r_at_1": total_r1 / n,
        "val_temperature": temperature,
        **avg_aux,
        **per_task_avg,
    }


def train(model, train_scene_loader, val_scene_loader, mlm_loader, tokenizer, cfg, wandb_run=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    # When force_model_fp32=False, master weights remain fp32 but autocast runs bf16.
    # When force_model_fp32=True (legacy), everything stays fp32.
    if cfg.get("force_model_fp32", False):
        model.to(dtype=torch.float32)

    amp_enabled, amp_dtype, use_scaler = get_amp_settings(cfg, device)

    if cfg["gradient_checkpointing"] and hasattr(model.mlm_model, "gradient_checkpointing_enable"):
        # use_reentrant=False is required for DeBERTa-v3 and saves more memory
        # than the default reentrant mode; also avoids a known autocast interaction bug.
        try:
            model.mlm_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            # Older transformers versions don't accept kwargs — fall back gracefully.
            model.mlm_model.gradient_checkpointing_enable()

    # ── Layer-wise freezing ───────────────────────────────────────────────────
    # deberta-v3-small has 6 layers (vs 12 in base).
    # Start with layers 0–3 frozen, train layers 4–5 + all heads.
    # At epoch 3 unfreeze layers 2–5, keeping only 0–1 + embeddings frozen.
    freeze_deberta_layers(model, freeze_up_to_layer=4)

    backbone_prefix = f"mlm_model.{model.base_model_prefix}."
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith(backbone_prefix):
            backbone_params.append(param)
        else:
            head_params.append(param)

    optimizer = AdamW(
        [
            {"params": backbone_params, "lr": cfg["lr_backbone"], "weight_decay": cfg["weight_decay"]},
            {"params": head_params, "lr": cfg["lr_head"], "weight_decay": cfg["weight_decay"]},
        ]
    )

    # steps_per_epoch is dictated by the scene loader only.
    # MLM is interleaved (runs every mlm_interleave steps via cycle_next), so its
    # loader length must NOT inflate the loop count — that would cause redundant
    # scene-batch forward passes and bloat training time proportionally.
    steps_per_epoch = len(train_scene_loader)
    total_optim_steps = math.ceil((steps_per_epoch * cfg["epochs"]) / cfg["grad_accum_steps"])
    warmup_steps = int(total_optim_steps * cfg["warmup_ratio"])

    # Cosine schedule with restarts: better than linear for longer training runs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optim_steps,
        num_cycles=0.5,
    )

    # Lower init_scale avoids the first-step overflow that triggers scaler resets
    scaler = GradScaler(enabled=use_scaler, init_scale=cfg.get("scaler_init_scale", 2**14))
    amp_name = "off"
    if amp_enabled:
        amp_name = "bf16" if amp_dtype == torch.bfloat16 else "fp16"
    print(f"Mixed precision mode: {amp_name} | GradScaler: {'on' if scaler.is_enabled() else 'off'}")

    best_state = None
    best_metrics = None
    best_score = float("inf")
    global_step = 0
    mlm_interleave = cfg.get("mlm_interleave", 2)

    for epoch in range(1, cfg["epochs"] + 1):
        # ── Gradual unfreeze at epoch 3 ──────────────────────────────────────
        # deberta-v3-small has 6 layers. After 2 epochs unfreeze layers 2–5;
        # layers 0–1 and embeddings stay frozen throughout.
        if epoch == 3:
            freeze_deberta_layers(model, freeze_up_to_layer=2)
            print(f"Epoch {epoch}: unfreezing DeBERTa layers 2–5; rebuilding optimizer param groups.")
            # Rebuild param groups so the newly unfrozen backbone params are included.
            backbone_params = [
                p for n, p in model.named_parameters()
                if p.requires_grad and n.startswith(backbone_prefix)
            ]
            head_params = [
                p for n, p in model.named_parameters()
                if p.requires_grad and not n.startswith(backbone_prefix)
            ]
            optimizer.param_groups[0]["params"] = backbone_params
            optimizer.param_groups[1]["params"] = head_params

        model.train()
        scene_iter = iter(train_scene_loader)
        mlm_iter = iter(mlm_loader) if mlm_loader is not None else None

        running = {
            "loss": 0.0,
            "contrastive": 0.0,
            "aux": 0.0,
            "mlm": 0.0,
            "mlm_batches": 0,   # separate counter: only incremented when MLM actually ran
            "r1": 0.0,
            "batches": 0,
            "nan_steps": 0,
        }

        progress = tqdm(range(steps_per_epoch), desc=f"Epoch {epoch}/{cfg['epochs']}", leave=False)
        optimizer.zero_grad(set_to_none=True)
        last_mlm_loss: Optional[float] = None  # tracks most recent real MLM loss for W&B logging

        for step in progress:
            # Compute current temperature for this step
            current_temp = get_temperature(cfg, global_step, total_optim_steps)

            scene_batch, scene_iter = cycle_next(scene_iter, train_scene_loader)
            scene_batch = to_device(scene_batch, device)

            # Only fetch MLM batch every mlm_interleave steps
            mlm_batch = None
            if mlm_loader is not None and (step % mlm_interleave == 0):
                mlm_batch, mlm_iter = cycle_next(mlm_iter, mlm_loader)
                mlm_batch = to_device(mlm_batch, device)

            with autocast(enabled=amp_enabled, dtype=amp_dtype):
                scene_emb, scene_aux = model.encode(
                    scene_batch["scene"]["input_ids"], scene_batch["scene"]["attention_mask"]
                )
                contrastive_loss, r_at_1 = supervised_contrastive_loss(
                    scene_emb,
                    scene_batch["positive_mask"],
                    current_temp,
                )

                aux_loss, _ = compute_aux_loss(
                    scene_aux, scene_batch["scene"], device, cfg["cls_label_smoothing"]
                )

                total_loss = cfg["contrastive_weight"] * contrastive_loss + cfg["aux_weight"] * aux_loss
                mlm_loss = torch.zeros(1, device=device)
                if mlm_batch is not None:
                    raw_mlm = model.forward_mlm(
                        mlm_batch["input_ids"],
                        mlm_batch["attention_mask"],
                        mlm_batch["labels"],
                    )
                    mlm_loss = safe_loss(raw_mlm, "mlm")
                    total_loss = total_loss + cfg["mlm_weight"] * mlm_loss

            # Skip step if loss is non-finite (NaN/inf guard)
            if not torch.isfinite(total_loss):
                print(f"  [WARNING] Non-finite total_loss at epoch={epoch} step={step}; skipping update.")
                optimizer.zero_grad(set_to_none=True)
                running["nan_steps"] += 1
                continue

            loss_for_backward = total_loss / cfg["grad_accum_steps"]
            if scaler.is_enabled():
                scaler.scale(loss_for_backward).backward()
            else:
                loss_for_backward.backward()

            # Release reserved-but-unallocated memory after each backward.
            # Prevents the 1.85 GiB fragmentation buildup seen in OOM traces.
            if (step + 1) % cfg["grad_accum_steps"] == 0:
                torch.cuda.empty_cache()

            if (step + 1) % cfg["grad_accum_steps"] == 0 or (step + 1) == steps_per_epoch:
                if scaler.is_enabled():
                    try:
                        scaler.unscale_(optimizer)
                    except ValueError as exc:
                        if "Attempting to unscale FP16 gradients" in str(exc):
                            print(
                                "GradScaler encountered fp16 gradients; "
                                "switching to non-scaled updates for stability."
                            )
                            optimizer.zero_grad(set_to_none=True)
                            scaler = GradScaler(enabled=False)
                            continue
                        raise

                # Clip and check for NaN gradients
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
                if not torch.isfinite(grad_norm):
                    print(f"  [WARNING] Non-finite grad norm at step {step}; skipping optimizer step.")
                    optimizer.zero_grad(set_to_none=True)
                    if scaler.is_enabled():
                        scaler.update()
                    running["nan_steps"] += 1
                    continue

                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            running["loss"] += float(total_loss.item())
            running["contrastive"] += float(contrastive_loss.item())
            running["aux"] += float(aux_loss.item())
            if mlm_batch is not None:
                running["mlm"] += float(mlm_loss.item())
                running["mlm_batches"] += 1
                last_mlm_loss = float(mlm_loss.item())  # update tracker whenever MLM actually ran
            running["r1"] += r_at_1
            running["batches"] += 1

            if wandb_run is not None and (
                ((step + 1) % cfg["wandb_log_every"] == 0) or ((step + 1) == steps_per_epoch)
            ):
                positive_pair_ratio: Optional[float] = None
                positive_mask = scene_batch.get("positive_mask")
                if positive_mask is not None:
                    total_off = positive_mask.numel() - positive_mask.size(0)
                    positive_pair_ratio = float(positive_mask.sum().item() / max(total_off, 1))
                wandb_log_if_available(
                    wandb_run,
                    {
                        "train_step/loss": float(total_loss.item()),
                        "train_step/contrastive_loss": float(contrastive_loss.item()),
                        "train_step/aux_loss": float(aux_loss.item()),
                        "train_step/mlm_loss": last_mlm_loss,
                        "train_step/r_at_1": float(r_at_1),
                        "train_step/temperature": current_temp,
                        "train_step/positive_pair_ratio": positive_pair_ratio,
                        "train_step/supcon_batch_size": float(scene_emb.size(0)),
                        "lr/backbone": float(optimizer.param_groups[0]["lr"]),
                        "lr/head": float(optimizer.param_groups[1]["lr"]),
                        "epoch": float(epoch),
                    },
                    step=global_step,  # never use max(global_step,1) — step=0 is valid
                )

            progress.set_postfix(
                loss=f"{running['loss'] / max(running['batches'], 1):.4f}",
                r1=f"{running['r1'] / max(running['batches'], 1):.3f}",
                mlm=f"{running['mlm'] / max(running['mlm_batches'], 1):.4f}" if running['mlm_batches'] > 0 else "n/a",
                temp=f"{current_temp:.3f}",
                nans=running["nan_steps"],
            )

        # End-of-epoch validation
        torch.cuda.empty_cache()  # free train activations before val forward passes
        val_temp = get_temperature(cfg, global_step, total_optim_steps)
        val_metrics = validate(model, val_scene_loader, device, cfg, temperature=val_temp)
        torch.cuda.empty_cache()  # free val activations before next train epoch

        if running["nan_steps"] > 0:
            print(f"  [INFO] {running['nan_steps']} NaN steps skipped this epoch.")

        per_task_metrics = {k: v for k, v in val_metrics.items() if k.startswith("val_task/")}

        epoch_metrics = {
            "epoch": float(epoch),
            "train/loss": running["loss"] / max(running["batches"], 1),
            "train/contrastive_loss": running["contrastive"] / max(running["batches"], 1),
            "train/aux_loss": running["aux"] / max(running["batches"], 1),
            "train/mlm_loss": running["mlm"] / max(running["mlm_batches"], 1),
            "train/r_at_1": running["r1"] / max(running["batches"], 1),
            "val/loss": val_metrics["val_loss"],
            "val/contrastive_loss": val_metrics["val_contrastive_loss"],
            "val/aux_loss": val_metrics["val_aux_loss"],
            "val/r_at_1": val_metrics["val_r_at_1"],
            "val/avg_cls_acc": val_metrics["avg_cls_acc"],
            "val/avg_reg_mae": val_metrics["avg_reg_mae"],
            "val/avg_bin_acc": val_metrics["avg_bin_acc"],
            "val/temperature": val_temp,
            "best_val_loss_so_far": min(best_score, val_metrics["val_loss"]),
            **per_task_metrics,
        }

        ev_loss = val_metrics.get("val_task/emotional_valence", float("nan"))
        ten_loss = val_metrics.get("val_task/scene_tension_raw", float("nan"))
        emo_loss = val_metrics.get("val_task/emotion_tags", float("nan"))
        print(
            f"Epoch {epoch}: "
            f"train_loss={running['loss'] / max(running['batches'], 1):.4f} | "
            f"train_r1={running['r1'] / max(running['batches'], 1):.4f} | "
            f"val_loss={val_metrics['val_loss']:.4f} | "
            f"val_r1={val_metrics['val_r_at_1']:.4f} | "
            f"val_cls_acc={val_metrics['avg_cls_acc']:.4f} | "
            f"val_reg_mae={val_metrics['avg_reg_mae']:.4f} | "
            f"val_bin_acc={val_metrics['avg_bin_acc']:.4f} | "
            f"temp={val_temp:.3f} | "
            f"task/ev={ev_loss:.4f} task/tension={ten_loss:.4f} task/emo={emo_loss:.4f}"
        )
        wandb_log_if_available(wandb_run, epoch_metrics, step=global_step)

        if val_metrics["val_loss"] < best_score:
            best_score = val_metrics["val_loss"]
            best_metrics = val_metrics
            best_state = {
                "model_state": model.state_dict(),
                "cfg": cfg,
                "metrics": val_metrics,
                "label_maps": {
                    "cls_labels": CLS_LABELS,
                    "reg_ranges": REG_RANGES,
                    "ml_labels": ML_LABELS,
                },
            }

            output_dir = Path(cfg["output_dir"])
            output_dir.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, output_dir / "module0_best.pt")

            backbone_dir = output_dir / "module0_backbone"
            model.mlm_model.save_pretrained(backbone_dir)
            tokenizer.save_pretrained(backbone_dir)
            print(
                f"  New best checkpoint saved | val_loss={val_metrics['val_loss']:.4f} "
                f"| val_r1={val_metrics['val_r_at_1']:.4f}"
            )
            wandb_log_if_available(
                wandb_run,
                {
                    "best/val_loss": val_metrics["val_loss"],
                    "best/val_r_at_1": val_metrics["val_r_at_1"],
                    "best/avg_cls_acc": val_metrics["avg_cls_acc"],
                    "best/avg_reg_mae": val_metrics["avg_reg_mae"],
                },
                step=global_step,
            )

    if best_state is not None:
        model.load_state_dict(best_state["model_state"])
    return model, best_metrics


# =============================================================================
# EMBEDDING EXPORT
# =============================================================================
def export_embeddings(model, tokenizer, records: List[SceneRecord], cfg: dict) -> None:
    if not cfg["save_embeddings"]:
        return

    device = next(model.parameters()).device
    amp_enabled, amp_dtype, _ = get_amp_settings(cfg, device)
    loader = DataLoader(
        SceneEmbeddingDataset(records),
        batch_size=max(cfg["scene_batch_size"], 16),
        shuffle=False,
        num_workers=cfg["num_workers"],
        collate_fn=SceneEmbeddingCollator(tokenizer, cfg["scene_max_length"]),
        pin_memory=device.type == "cuda",
        persistent_workers=cfg["num_workers"] > 0,
    )

    all_embeddings = []
    all_scene_ids = []
    all_film_ids = []
    all_positions = []

    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="Exporting embeddings", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            with autocast(enabled=amp_enabled, dtype=amp_dtype):
                embedding, _ = model.encode(input_ids, attention_mask)
            all_embeddings.append(embedding.cpu())
            all_scene_ids.append(batch["scene_id"])
            all_film_ids.append(batch["film_id"])
            all_positions.append(batch["position_in_film"])

    payload = {
        "embedding": torch.cat(all_embeddings, dim=0),
        "scene_id": torch.cat(all_scene_ids, dim=0),
        "film_id": torch.cat(all_film_ids, dim=0),
        "position_in_film": torch.cat(all_positions, dim=0),
    }
    torch.save(payload, Path(cfg["output_dir"]) / "module0_scene_embeddings.pt")


# =============================================================================
# MAIN
# =============================================================================
def main():
    # Reduce CUDA allocator fragmentation — helps when many differently-sized
    # tensors are allocated/freed across accumulation steps.
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

    set_seed(CFG["seed"])
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.empty_cache()

    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"Backbone: {CFG['backbone']}")
    print(f"Hugging Face user/repo: {CFG['hf_username']}/{CFG['hf_repo_name']}")
    print(f"W&B entity/project: {CFG['wandb_entity']}/{CFG['wandb_project']}")
    print(
        f"Key settings: scene_max_length={CFG['scene_max_length']} | "
        f"scene_batch_size={CFG['scene_batch_size']} | "
        f"explicit_negs_per_anchor={CFG['num_explicit_negatives_per_anchor']} | "
        f"grad_accum_steps={CFG['grad_accum_steps']} | "
        f"epochs={CFG['epochs']} | "
        f"temp_warmup={CFG['contrastive_temperature_start']}→{CFG['contrastive_temperature_end']}"
    )

    hf_repo_id, wandb_run = setup_hf_and_wandb(CFG)

    records = load_scene_records(CFG["annotations_dir"])
    if len(records) < 32:
        raise RuntimeError("Not enough scene records found for contrastive training.")

    train_records, val_records = split_by_film(records, CFG["val_film_ratio"], CFG["seed"])
    print(f"Train scenes: {len(train_records)} | Val scenes: {len(val_records)}")
    all_stats = print_dataset_statistics(records, "All")
    train_stats = print_dataset_statistics(train_records, "Train")
    val_stats = print_dataset_statistics(val_records, "Val")

    tokenizer = AutoTokenizer.from_pretrained(CFG["backbone"], use_fast=True)

    # Build label indexes once per split, then derive both positive and negative maps.
    # This avoids iterating the full record list four times (was: two separate builds
    # each calling build_label_index internally).
    train_pos_index, train_neg_index = build_label_index(train_records, CFG)
    val_pos_index,   val_neg_index   = build_label_index(val_records,   CFG)

    train_positive_map = build_positive_map_v3(train_records, train_pos_index, CFG)
    val_positive_map   = build_positive_map_v3(val_records,   val_pos_index,   CFG)
    train_usable_indices = [idx for idx, cands in train_positive_map.items() if cands]
    val_usable_indices = [idx for idx, cands in val_positive_map.items() if cands]
    # Label-based negatives: full-dataset coverage via inverted index, O(1) per anchor.
    train_negative_map = build_negative_map_v3(
        train_records, train_neg_index, CFG, usable_indices=train_usable_indices
    )
    val_negative_map   = build_negative_map_v3(
        val_records, val_neg_index, CFG, usable_indices=val_usable_indices
    )
    train_positive_stats = summarize_positive_map(train_records, train_positive_map, "Train")
    val_positive_stats = summarize_positive_map(val_records, val_positive_map, "Val")
    train_previews = print_positive_pair_preview(train_records, train_positive_map, "Train", n=5)
    val_previews = print_positive_pair_preview(val_records, val_positive_map, "Val", n=3)

    _dloader_kwargs = dict(
        num_workers=CFG["num_workers"],
        pin_memory=torch.cuda.is_available(),
        persistent_workers=CFG["num_workers"] > 0,
        prefetch_factor=2 if CFG["num_workers"] > 0 else None,
    )

    train_scene_loader = DataLoader(
        ContrastiveSceneDataset(
            train_records,
            train_positive_map,
            negative_map=train_negative_map,   # FIX: controlled strong negatives
            repeats=CFG["train_repeats"],
            random_positive=True,
            seed=CFG["seed"],
            num_explicit_negs=CFG["num_explicit_negatives_per_anchor"],
        ),
        batch_size=CFG["scene_batch_size"],
        shuffle=True,
        collate_fn=ScenePairCollator(
            tokenizer,
            CFG["scene_max_length"],
            label_key_n_buckets=CFG["label_key_n_buckets"],
        ),
        drop_last=True,
        **_dloader_kwargs,
    )

    val_scene_loader = DataLoader(
        ContrastiveSceneDataset(
            val_records,
            val_positive_map,
            negative_map=val_negative_map,     # FIX: controlled strong negatives
            repeats=1,
            random_positive=False,
            seed=CFG["seed"],
            num_explicit_negs=CFG["num_explicit_negatives_per_anchor"],
        ),
        batch_size=CFG["scene_batch_size"],
        shuffle=False,
        collate_fn=ScenePairCollator(
            tokenizer,
            CFG["scene_max_length"],
            label_key_n_buckets=CFG["label_key_n_buckets"],
        ),
        drop_last=False,
        **_dloader_kwargs,
    )

    mlm_chunks = build_mlm_chunks_from_scene_records(train_records)
    print(f"MLM chunks available from train scene_text: {len(mlm_chunks)}")
    mlm_loader = None
    if mlm_chunks:
        mlm_loader = DataLoader(
            ScriptChunkDataset(mlm_chunks),
            batch_size=CFG["mlm_batch_size"],
            shuffle=True,
            collate_fn=MLMCollator(tokenizer, CFG["mlm_max_length"], CFG["mlm_probability"]),
            drop_last=True,
            **_dloader_kwargs,
        )
        if len(mlm_loader) == 0:
            print("MLM loader is empty with current batch size; skipping MLM for this run")
            mlm_loader = None

    if len(train_scene_loader) == 0:
        raise RuntimeError(
            "Train scene loader is empty. Reduce scene_batch_size or loosen label_key_n_buckets."
        )
    if len(val_scene_loader) == 0:
        raise RuntimeError(
            "Val scene loader is empty. Reduce scene_batch_size or loosen label_key_n_buckets."
        )

    dataset_summary = {
        "all_scenes": int(all_stats["scenes"]),
        "train_scenes": int(train_stats["scenes"]),
        "val_scenes": int(val_stats["scenes"]),
        "all_films": int(all_stats["films"]),
        "train_positive_avg_candidates": round(train_positive_stats["avg_candidates"], 4),
        "val_positive_avg_candidates": round(val_positive_stats["avg_candidates"], 4),
        "mlm_chunks": int(len(mlm_chunks)),
    }

    wandb_log_if_available(
        wandb_run,
        {
            "data/all_scenes": all_stats["scenes"],
            "data/train_scenes": train_stats["scenes"],
            "data/val_scenes": val_stats["scenes"],
            "data/all_films": all_stats["films"],
            "data/train_positive_avg_candidates": train_positive_stats["avg_candidates"],
            "data/val_positive_avg_candidates": val_positive_stats["avg_candidates"],
            "data/mlm_chunks": float(len(mlm_chunks)),
        },
    )
    if wandb_run is not None:
        preview_rows = train_previews + val_previews
        if preview_rows:
            table = wandb.Table(
                columns=[
                    "film",
                    "anchor_scene",
                    "positive_scene",
                    "label_key_match",
                    "heuristic_sim",
                    "anchor_valence",
                    "positive_valence",
                    "anchor_tone",
                    "positive_tone",
                ]
            )
            for row in preview_rows:
                table.add_data(
                    row["film"],
                    row["anchor_scene"],
                    row["positive_scene"],
                    row["label_key_match"],
                    row["heuristic_sim"],
                    row["anchor_valence"],
                    row["positive_valence"],
                    row["anchor_tone"],
                    row["positive_tone"],
                )
            wandb_run.log({"positive_pair_preview": table})

    model = Module0SceneEncoder(
        backbone=CFG["backbone"],
        embed_dim=CFG["embed_dim"],
        dropout=0.1,
    )

    model, best_metrics = train(
        model=model,
        train_scene_loader=train_scene_loader,
        val_scene_loader=val_scene_loader,
        mlm_loader=mlm_loader,
        tokenizer=tokenizer,
        cfg=CFG,
        wandb_run=wandb_run,
    )

    export_embeddings(model, tokenizer, records, CFG)
    hub_url = push_artifacts_to_hub(CFG, hf_repo_id, best_metrics or {}, dataset_summary)

    print("\nBest validation metrics:")
    if best_metrics is None:
        print("  No validation metrics captured.")
    else:
        for key, value in best_metrics.items():
            print(f"  {key}: {value:.4f}")

    print("\nNext step for Module 1:")
    print('  Set CFG["backbone"] = "/kaggle/working/module0_backbone"')
    if hub_url:
        print(f"  Hugging Face repo: {hub_url}")
    if wandb_run is not None:
        if hub_url:
            wandb_run.summary["huggingface_repo"] = hub_url
        wandb_run.summary["module1_backbone_path"] = "/kaggle/working/module0_backbone"
        wandb_run.finish()


if __name__ == "__main__":
    main()

