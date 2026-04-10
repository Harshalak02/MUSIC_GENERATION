"""
evaluate_all_modules.py
=======================
Local evaluation script for Module 1, Module 2, and Module 3.

USAGE (local terminal):
  python eval.py
  python eval.py --json-dir dataset --working-dir local_eval

NOTES:
  • By default the script reads JSON files from ./dataset relative to this file.
  • Checkpoints/vectors are reused from the local working directory if present.
  • Missing artifacts are downloaded from Hugging Face.
  • If the repos are private, pass --hf-token or export HF_TOKEN.

What this script does:
  • Downloads M0 backbone + M1/M2/M3 checkpoints from HuggingFace
  • Downloads scene_vectors.pt and narrative_vectors.pt from HF if not present
  • Runs inference on the 3 ground-truth JSON files
  • Computes per-label metrics for each module
  • Prints a formatted table: individual label performance + module averages
  • Saves a JSON report to <working-dir>/eval_report.json by default

METRICS used:
  Classification → Accuracy, F1-Macro, F1-Weighted
  Regression     → MAE, R²
  Binary         → Accuracy, F1, Precision, Recall
  Multi-label    → F1-Macro, F1-Weighted (sample-wise)
"""

# ── Standard library ──────────────────────────────────────────────────────────
import argparse, glob, json, math, os, re, shutil, warnings
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ── PyTorch ───────────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ── HuggingFace ───────────────────────────────────────────────────────────────
from transformers import AutoTokenizer, AutoModel
from huggingface_hub import hf_hub_download, snapshot_download

# ── Sklearn ───────────────────────────────────────────────────────────────────
from sklearn.metrics import (
    accuracy_score, f1_score, mean_absolute_error,
    r2_score, precision_recall_fscore_support,
)

warnings.filterwarnings("ignore")

# =============================================================================
# ── CONFIG — edit paths here ──────────────────────────────────────────────────
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_JSON_DIR = BASE_DIR / "dataset"
DEFAULT_WORKING_DIR = BASE_DIR / "local_eval"
DEFAULT_HF_TOKEN = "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"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate Module 1, Module 2, and Module 3 on local JSON annotations."
    )
    parser.add_argument(
        "--json-dir",
        default=str(DEFAULT_JSON_DIR),
        help="JSON input directory, a single JSON file, or a glob pattern.",
    )
    parser.add_argument(
        "--working-dir",
        default=str(DEFAULT_WORKING_DIR),
        help="Local directory used for downloaded checkpoints, vectors, and report output.",
    )
    parser.add_argument(
        "--report-path",
        default=None,
        help="Optional output path for eval_report.json. Defaults to <working-dir>/eval_report.json.",
    )
    parser.add_argument(
        "--hf-token",
        default=os.getenv("HF_TOKEN", DEFAULT_HF_TOKEN),
        help="Optional Hugging Face token. Falls back to HF_TOKEN, then the built-in default token.",
    )
    return parser.parse_args()


ARGS = parse_args()
HF_TOKEN = ARGS.hf_token
GT_JSON_DIR = ARGS.json_dir
WORKING_DIR = ARGS.working_dir
REPORT_PATH = ARGS.report_path or os.path.join(WORKING_DIR, "eval_report.json")

# HuggingFace repos
HF_M0_REPO    = "wrathofgod/movie-scene-module0-v8"
HF_M1_REPO    = "wrathofgod/scene-perception-m1-unfreeze-deberta-small"
HF_M2_REPO    = "wrathofgod/narrative-context-m2"
HF_M3_REPO    = "wrathofgod/music-descriptor-m3-v2"

M0_LOCAL_DIR = os.path.join(WORKING_DIR, "module0_backbone")

# Local artifact paths (auto-downloaded from HF if missing)
SCENE_VECTORS_PATH     = os.path.join(WORKING_DIR, "scene_vectors.pt")
NARRATIVE_VECTORS_PATH = os.path.join(WORKING_DIR, "narrative_vectors.pt")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
print(f"JSON input: {GT_JSON_DIR}")
print(f"Working directory: {WORKING_DIR}")
print(f"Report path: {REPORT_PATH}")

os.makedirs(WORKING_DIR, exist_ok=True)
os.makedirs(os.path.dirname(REPORT_PATH) or ".", exist_ok=True)


# =============================================================================
# ── SHARED HELPERS ────────────────────────────────────────────────────────────
# =============================================================================
def _iter_json_files(data_path: str) -> List[str]:
    path = Path(data_path).expanduser()
    if path.is_file():
        return [str(path)]
    if path.is_dir():
        return sorted(str(p) for p in path.rglob("*.json"))
    return sorted(p for p in glob.glob(data_path, recursive=True) if p.lower().endswith(".json"))


def _require_json_files(data_path: str) -> List[str]:
    json_files = _iter_json_files(data_path)
    if not json_files:
        raise FileNotFoundError(
            f"No JSON files found for '{data_path}'. "
            "Pass --json-dir with a local directory, single JSON file, or glob pattern."
        )
    return json_files


def _find_local_file(filename: str, preferred_path: Optional[str] = None) -> Optional[str]:
    candidates = []
    if preferred_path:
        candidates.append(preferred_path)
    candidates.append(os.path.join(str(BASE_DIR), filename))

    seen = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if os.path.exists(candidate):
            print(f"  ✓ Found {filename} locally: {candidate}")
            return candidate
    return None


def _hf_kwargs() -> dict:
    return {"token": HF_TOKEN} if HF_TOKEN else {}

def _download_file(repo_id: str, filename: str, local_dir: str) -> str:
    try:
        path = hf_hub_download(repo_id=repo_id, filename=filename,
                               local_dir=local_dir, **_hf_kwargs())
    except Exception as exc:
        raise RuntimeError(
            f"Could not download '{filename}' from '{repo_id}'. "
            f"Place the file in '{local_dir}' (or next to eval.py), or provide --hf-token/HF_TOKEN if needed. "
            f"Original error: {exc}"
        ) from exc
    print(f"  ✓ Downloaded {filename} from {repo_id}")
    return path

def _ensure(local_path: str, repo_id: str, filename: str) -> str:
    existing = _find_local_file(filename, local_path)
    if existing:
        return existing
    print(f"  ⚠  {filename} not found — downloading …")
    return _download_file(repo_id, filename, os.path.dirname(local_path) or WORKING_DIR)


def _ensure_snapshot(local_dir: str, repo_id: str, expected_files: Optional[List[str]] = None,
                     ignore_patterns: Optional[List[str]] = None) -> str:
    expected_files = expected_files or []
    candidate_dirs = [local_dir]
    fallback_dir = os.path.join(str(BASE_DIR), os.path.basename(local_dir))
    if fallback_dir not in candidate_dirs:
        candidate_dirs.append(fallback_dir)

    for candidate_dir in candidate_dirs:
        if expected_files and all(os.path.exists(os.path.join(candidate_dir, name)) for name in expected_files):
            print(f"  ✓ Found backbone snapshot locally: {candidate_dir}")
            return candidate_dir

    print(f"  ⚠  Snapshot for {repo_id} not found locally — downloading …")
    try:
        snapshot_path = snapshot_download(
            repo_id=repo_id,
            local_dir=local_dir,
            ignore_patterns=ignore_patterns,
            **_hf_kwargs(),
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not download snapshot for '{repo_id}'. "
            f"Provide --hf-token/HF_TOKEN if the repo is private, or pre-download it into '{local_dir}'. "
            f"Original error: {exc}"
        ) from exc
    print(f"  ✓ Snapshot ready: {snapshot_path}")
    return snapshot_path


INPUT_JSON_FILES = _require_json_files(GT_JSON_DIR)
print(f"Discovered {len(INPUT_JSON_FILES)} input JSON file(s) before model loading")


def _rewrite_tokenizer_json_for_legacy_tokenizers(tokenizer_json_path: Path) -> bool:
    with open(tokenizer_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    changed = False

    def _patch(obj):
        nonlocal changed
        if isinstance(obj, dict):
            if obj.get("type") == "Metaspace":
                prepend = obj.pop("prepend_scheme", None)
                if prepend is not None:
                    obj["add_prefix_space"] = prepend == "always"
                    changed = True
                if "split" in obj:
                    obj.pop("split", None)
                    changed = True
            for value in obj.values():
                _patch(value)
        elif isinstance(obj, list):
            for item in obj:
                _patch(item)

    _patch(data)

    if changed:
        with open(tokenizer_json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    return changed


def _prepare_legacy_tokenizer_dir(model_dir: str) -> str:
    source_dir = Path(model_dir)
    compat_dir = Path(WORKING_DIR) / f"{source_dir.name}_tokenizer_compat"
    compat_dir.mkdir(parents=True, exist_ok=True)

    for path in source_dir.iterdir():
        if path.is_file():
            shutil.copy2(path, compat_dir / path.name)

    tokenizer_json_path = compat_dir / "tokenizer.json"
    if not tokenizer_json_path.exists():
        raise FileNotFoundError(f"Missing tokenizer.json in {model_dir}")

    changed = _rewrite_tokenizer_json_for_legacy_tokenizers(tokenizer_json_path)
    if not changed:
        raise RuntimeError(
            "Tokenizer compatibility fallback was triggered, but tokenizer.json did not contain "
            "the expected newer Metaspace fields to rewrite."
        )

    return str(compat_dir)


def _load_tokenizer(model_dir: str):
    try:
        return AutoTokenizer.from_pretrained(model_dir)
    except Exception as exc:
        if "PyPreTokenizerTypeWrapper" not in str(exc):
            raise

        print("  ⚠  Local tokenizers package is older than the downloaded tokenizer.json format")
        compat_dir = _prepare_legacy_tokenizer_dir(model_dir)
        print(f"  ✓ Using compatibility-patched tokenizer files from: {compat_dir}")
        return AutoTokenizer.from_pretrained(compat_dir)

_INT_EXT_RE   = re.compile(r'\b(INT|EXT|I/E|E/I)\b', re.IGNORECASE)
_DAY_NIGHT_RE = re.compile(
    r'\b(DAY|NIGHT|DAWN|DUSK|CONTINUOUS|LATER|MORNING|EVENING)\b', re.IGNORECASE)
_DAY_SYN  = {"DAY", "DAWN", "MORNING"}
_NIGHT_SYN = {"NIGHT", "DUSK", "EVENING"}

def parse_scene_header(header: str) -> Tuple[int, int]:
    ie_m = _INT_EXT_RE.search(header or "")
    dn_m = _DAY_NIGHT_RE.search(header or "")
    int_ext   = (0 if ie_m.group(1).upper() == "INT" else 1) if ie_m else 2
    if dn_m:
        tok = dn_m.group(1).upper()
        day_night = 0 if tok in _DAY_SYN else (1 if tok in _NIGHT_SYN else 2)
    else:
        day_night = 2
    return int_ext, day_night

def safe_float(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default

# =============================================================================
# ═══════════════════════════════════════════════════════════════════════════════
#  MODULE 1 — Scene Perception
# ═══════════════════════════════════════════════════════════════════════════════
# =============================================================================
print("\n" + "═"*70)
print("  MODULE 1 — Scene Perception Evaluation")
print("═"*70)

# ── M1 Label Schemas ──────────────────────────────────────────────────────────
M1_LABEL_SCHEMAS = {
    "emotional_valence":      ["Positive_Uplifting","Neutral_Complex","Tension_Action","Negative_Distressing"],
    "conflict_nature":        ["Physical_Danger","Psychological_Tension","Interpersonal_Conflict","Moral_Dilemma","Environmental_Threat","Unknown_Threat"],
    "acoustic_space":         ["Interior_Small","Interior_Large","Outdoor_Natural","Outdoor_Urban","Vehicle","Abstract"],
    "reality_layer":          ["Present","Memory","Dream","Internal","Distorted"],
    "score_dynamic_shape":    ["Build_Release","Sustained","Sudden_Drop","Flat"],
    "scene_interaction_tone": ["Conflict","Bonding","Expository","Negotiation","Reflective"],
    "pacing_intensity":       (1.0, 10.0),
    "action_intensity":       (0.0, 10.0),
    "scene_tension_raw":      (1.0, 10.0),
    "scene_arousal":          (0.0,  1.0),
    "emotion_tags":           ["Anger","Joy","Sadness","Fear","Disgust","Surprise","Neutral"],
}
M1_CLS_HEADS = ["emotional_valence","conflict_nature","acoustic_space","reality_layer","score_dynamic_shape","scene_interaction_tone"]
M1_REG_HEADS = ["pacing_intensity","action_intensity","scene_tension_raw","scene_arousal"]
M1_ML_HEADS  = ["emotion_tags"]
M1_OPTIONAL_CLS = {"conflict_nature","reality_layer","score_dynamic_shape","emotional_valence"}
M1_CLS_SIZES    = {k: len(M1_LABEL_SCHEMAS[k]) for k in M1_CLS_HEADS}
M1_ML_SIZES     = {k: len(M1_LABEL_SCHEMAS[k]) for k in M1_ML_HEADS}
M1_CLS_TO_IDX   = {k: {v: i for i,v in enumerate(M1_LABEL_SCHEMAS[k])} for k in M1_CLS_HEADS}
M1_ML_TO_IDX    = {k: {v: i for i,v in enumerate(M1_LABEL_SCHEMAS[k])} for k in M1_ML_HEADS}

def m1_norm(v, field):
    lo, hi = M1_LABEL_SCHEMAS[field]
    return max(0.0, min(1.0, (safe_float(v) - lo) / (hi - lo)))

def m1_denorm(n, field):
    lo, hi = M1_LABEL_SCHEMAS[field]
    return float(n) * (hi - lo) + lo


# ── M1 Model Definition ───────────────────────────────────────────────────────
class Module0Encoder(nn.Module):
    def __init__(self, local_dir: str, layers_to_unfreeze: int = 0):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(local_dir, ignore_mismatched_sizes=True)
        self.hidden_size = self.encoder.config.hidden_size
        for p in self.encoder.parameters():
            p.requires_grad = False

    def forward(self, input_ids, attention_mask) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0, :].float()


class ScenePerceptionModule(nn.Module):
    def __init__(self, m0_embed_dim=768, embed_dim=256, hidden_dim=512, dropout=0.3):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.LayerNorm(m0_embed_dim),
            nn.Linear(m0_embed_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),   nn.GELU(), nn.Dropout(dropout),
        )
        self.cls_heads = nn.ModuleDict({
            field: nn.Sequential(
                nn.Linear(embed_dim, embed_dim//2), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(embed_dim//2, n_cls),
            ) for field, n_cls in M1_CLS_SIZES.items()
        })
        self.reg_shared = nn.Sequential(
            nn.Linear(embed_dim, embed_dim//2), nn.GELU(), nn.Dropout(dropout),
        )
        self.reg_heads = nn.ModuleDict({
            field: nn.Linear(embed_dim//2, 1) for field in M1_REG_HEADS
        })
        self.ml_heads = nn.ModuleDict({
            field: nn.Sequential(
                nn.Linear(embed_dim, embed_dim//2), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(embed_dim//2, n_cls),
            ) for field, n_cls in M1_ML_SIZES.items()
        })

    def forward(self, x: torch.Tensor) -> dict:
        scene_embed = self.trunk(x)
        reg_base    = self.reg_shared(scene_embed)
        return {
            "embedding":  scene_embed,
            "cls_logits": {k: h(scene_embed) for k, h in self.cls_heads.items()},
            "reg_preds":  {k: torch.sigmoid(h(reg_base)).squeeze(-1) for k, h in self.reg_heads.items()},
            "ml_logits":  {k: h(scene_embed) for k, h in self.ml_heads.items()},
        }


# ── Load M1 model + M0 encoder ────────────────────────────────────────────────
print("\n── Loading Module 1 (Scene Perception) ─────────────────────────────")
m0_local = _ensure_snapshot(
    M0_LOCAL_DIR,
    HF_M0_REPO,
    expected_files=["config.json"],
    ignore_patterns=["module0_best.pt"],
)
print(f"  ✓ M0 backbone ready: {m0_local}")

m1_ckpt_path = _ensure(
    os.path.join(WORKING_DIR, "m1_best.pt"), HF_M1_REPO, "m1_best.pt"
)

tokenizer = _load_tokenizer(m0_local)
m0_encoder = Module0Encoder(m0_local).to(device)
m0_encoder.eval()

m1_model = ScenePerceptionModule().to(device)
m1_ckpt  = torch.load(m1_ckpt_path, map_location=device)
m1_model.load_state_dict(m1_ckpt["model_state"], strict=False)
m1_model.eval()
print("  ✓ M1 model loaded")


# ── M1 Inference & Evaluation ────────────────────────────────────────────────
def run_m1_evaluation(json_dir: str) -> dict:
    json_files = _require_json_files(json_dir)
    print(f"\n  Found {len(json_files)} JSON file(s) for M1 evaluation")

    # Collect predictions and ground truth
    cls_pred = {k: [] for k in M1_CLS_HEADS}
    cls_true = {k: [] for k in M1_CLS_HEADS}
    reg_pred = {k: [] for k in M1_REG_HEADS}
    reg_true = {k: [] for k in M1_REG_HEADS}
    ml_pred  = {k: [] for k in M1_ML_HEADS}
    ml_true  = {k: [] for k in M1_ML_HEADS}

    total_scenes = 0
    skipped      = 0

    for film_id, fpath in enumerate(json_files):
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        scenes = data.get("annotations", []) if isinstance(data, dict) else data
        print(f"  [{film_id}] {os.path.basename(fpath)} — {len(scenes)} scenes")

        for scene in scenes:
            total_scenes += 1
            text = scene.get("scene_text", "").strip()
            if not text:
                skipped += 1
                continue

            # Tokenise & embed
            enc = tokenizer(text, max_length=128, truncation=True,
                            padding="max_length", return_tensors="pt")
            with torch.no_grad():
                emb = m0_encoder(enc["input_ids"].to(device),
                                 enc["attention_mask"].to(device))   # (1,768)
                out = m1_model(emb)

            # Classification
            for field in M1_CLS_HEADS:
                true_val = scene.get(field)
                true_idx = M1_CLS_TO_IDX[field].get(true_val, -1)
                if true_idx < 0:
                    continue   # unknown label — skip
                pred_idx = out["cls_logits"][field].argmax(-1).item()
                cls_pred[field].append(pred_idx)
                cls_true[field].append(true_idx)

            # Regression
            for field in M1_REG_HEADS:
                true_val = scene.get(field)
                if true_val is None:
                    continue
                pred_norm = out["reg_preds"][field].item()
                pred_val  = m1_denorm(pred_norm, field)
                reg_pred[field].append(pred_val)
                reg_true[field].append(safe_float(true_val))

            # Multi-label (emotion_tags)
            for field in M1_ML_HEADS:
                raw = scene.get(field, [])
                if isinstance(raw, str):
                    raw = [x.strip() for x in raw.split(",")]
                true_vec = np.zeros(M1_ML_SIZES[field], dtype=int)
                for tag in raw:
                    idx = M1_ML_TO_IDX[field].get(tag)
                    if idx is not None:
                        true_vec[idx] = 1
                probs = torch.sigmoid(out["ml_logits"][field]).squeeze(0).cpu().numpy()
                pred_vec = (probs > 0.5).astype(int)
                ml_pred[field].append(pred_vec)
                ml_true[field].append(true_vec)

    print(f"  Processed {total_scenes} scenes | skipped {skipped}")

    # Build metric rows
    rows = []
    for field in M1_CLS_HEADS:
        if not cls_true[field]:
            rows.append({"module": 1, "head": field, "type": "CLS",
                         "acc": None, "f1m": None, "f1w": None, "mae": None, "r2": None})
            continue
        rows.append({
            "module": 1, "head": field, "type": "CLS",
            "acc": accuracy_score(cls_true[field], cls_pred[field]),
            "f1m": f1_score(cls_true[field], cls_pred[field], average="macro",    zero_division=0),
            "f1w": f1_score(cls_true[field], cls_pred[field], average="weighted", zero_division=0),
            "mae": None, "r2": None, "prec": None, "rec": None,
        })

    for field in M1_REG_HEADS:
        if not reg_true[field]:
            rows.append({"module": 1, "head": field, "type": "REG",
                         "acc": None, "f1m": None, "f1w": None, "mae": None, "r2": None})
            continue
        rows.append({
            "module": 1, "head": field, "type": "REG",
            "acc": None, "f1m": None, "f1w": None,
            "mae": mean_absolute_error(reg_true[field], reg_pred[field]),
            "r2":  r2_score(reg_true[field], reg_pred[field]),
            "prec": None, "rec": None,
        })

    for field in M1_ML_HEADS:
        if not ml_true[field]:
            continue
        p = np.vstack(ml_pred[field])
        t = np.vstack(ml_true[field])
        rows.append({
            "module": 1, "head": field, "type": "ML",
            "acc": None,
            "f1m": f1_score(t, p, average="macro",    zero_division=0),
            "f1w": f1_score(t, p, average="weighted", zero_division=0),
            "mae": None, "r2": None, "prec": None, "rec": None,
        })

    return {"rows": rows}


m1_results = run_m1_evaluation(GT_JSON_DIR)

# Free GPU memory before M2
del m0_encoder, m1_model
torch.cuda.empty_cache()


# =============================================================================
# ═══════════════════════════════════════════════════════════════════════════════
#  MODULE 2 — Narrative Context
# ═══════════════════════════════════════════════════════════════════════════════
# =============================================================================
print("\n" + "═"*70)
print("  MODULE 2 — Narrative Context Evaluation")
print("═"*70)

# ── M2 Label Schemas ──────────────────────────────────────────────────────────
M2_LABEL_SCHEMAS = {
    "scene_valence_continuous": (-1.0,  1.0),
    "tension_level":            ( 1.0, 10.0),
    "arousal_level":            ( 1.0, 10.0),
    "emotional_shift_trigger":  (0, 1),
    "narrative_arc_position":   ["Setup","Rising","Climax","Falling","Resolution"],
    "foreshadowing_type":       ["None","Foreshadow","Payoff","Echo"],
    "transition_type":          ["attacca","fade","segue","silence","cut"],
}
M2_REG_HEADS     = ["scene_valence_continuous","tension_level","arousal_level"]
M2_BIN_HEADS     = ["emotional_shift_trigger"]
M2_CLS_HEADS     = ["narrative_arc_position","foreshadowing_type","transition_type"]
M2_OPTIONAL_CLS  = {"foreshadowing_type"}
M2_CLS_SIZES     = {k: len(M2_LABEL_SCHEMAS[k]) for k in M2_CLS_HEADS}
M2_CLS_TO_IDX    = {k: {v: i for i,v in enumerate(M2_LABEL_SCHEMAS[k])} for k in M2_CLS_HEADS}

def m2_norm(v, field):
    lo, hi = M2_LABEL_SCHEMAS[field]
    return max(0.0, min(1.0, (safe_float(v) - lo) / (hi - lo)))

def m2_denorm(n, field):
    lo, hi = M2_LABEL_SCHEMAS[field]
    return float(n) * (hi - lo) + lo

_SCENE_FEAT_DIM = 305  # 256 + 30 + 4 + 7 + 2 + 3 + 3

M1_CLS_FIELDS = {
    "emotional_valence": 4, "conflict_nature": 6, "acoustic_space": 6,
    "reality_layer": 5, "score_dynamic_shape": 4, "scene_interaction_tone": 5,
}
M1_CLS_TO_IDX_M2 = {k: {v: i for i,v in enumerate(M1_LABEL_SCHEMAS[k])} for k in M1_CLS_FIELDS}
M1_ML_TO_IDX_M2  = {label: i for i,label in enumerate(M1_LABEL_SCHEMAS["emotion_tags"])}
M1_REG_RANGES = {
    "pacing_intensity":  M1_LABEL_SCHEMAS["pacing_intensity"],
    "action_intensity":  M1_LABEL_SCHEMAS["action_intensity"],
    "scene_tension_raw": M1_LABEL_SCHEMAS["scene_tension_raw"],
    "scene_arousal":     M1_LABEL_SCHEMAS["scene_arousal"],
}

def m1_norm_for_m2(v, field):
    lo, hi = M1_REG_RANGES[field]
    if v is None: return 0.0
    return max(0.0, min(1.0, (safe_float(v) - lo) / (hi - lo)))

def build_scene_feature(sv: dict, idx: int) -> torch.Tensor:
    parts = [sv["scene_vector"][idx]]                            # 256
    for field, dim in M1_CLS_FIELDS.items():
        oh  = torch.zeros(dim)
        val = sv[field][idx].item()
        if 0 <= val < dim:
            oh[val] = 1.0
        parts.append(oh)                                         # 30
    parts += [
        sv["pacing_norm"][idx].unsqueeze(0),
        sv["action_norm"][idx].unsqueeze(0),
        sv["tension_norm"][idx].unsqueeze(0),
        sv["arousal_score"][idx].unsqueeze(0),
    ]                                                            # 4
    parts.append(sv["emotion_tags_probs"][idx])                  # 7
    pos = sv["position_in_film"][idx].item()
    parts.append(torch.tensor([math.sin(pos * math.pi), math.cos(pos * math.pi)]))  # 2
    ie_oh = torch.zeros(3); ie_v = sv["int_ext"][idx].item()
    if 0 <= ie_v < 3: ie_oh[ie_v] = 1.0
    parts.append(ie_oh)                                          # 3
    dn_oh = torch.zeros(3); dn_v = sv["day_night"][idx].item()
    if 0 <= dn_v < 3: dn_oh[dn_v] = 1.0
    parts.append(dn_oh)                                          # 3
    return torch.cat(parts, dim=0)                               # 305


# ── M2 Model Definition ───────────────────────────────────────────────────────
class FilmPositionEncoder(nn.Module):
    def __init__(self, hidden_dim=64, token_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, token_dim), nn.LayerNorm(token_dim),
        )
    def forward(self, position):
        return self.net(position.unsqueeze(-1))

class DeltaEncoder(nn.Module):
    def __init__(self, token_dim=256, window_size=5):
        super().__init__()
        self.glu_in   = nn.Linear((window_size-1)*token_dim, 2*token_dim, bias=False)
        self.out_proj = nn.Sequential(nn.Linear(token_dim, token_dim), nn.LayerNorm(token_dim))
    def forward(self, tokens):
        deltas = tokens[:, 1:, :] - tokens[:, :-1, :]
        B, _, D = deltas.shape
        flat   = deltas.reshape(B, -1)
        gated  = self.glu_in(flat)
        a, b_  = gated.chunk(2, dim=-1)
        trend  = a * torch.sigmoid(b_)
        return self.out_proj(trend)

class NarrativeContextModule(nn.Module):
    def __init__(self, scene_feat_dim=305, token_dim=256, n_heads=8, n_layers=6,
                 ffn_dim=768, tf_dropout=0.1, proj_dropout=0.2, head_dropout=0.2,
                 film_pos_dim=64, window_size=5):
        super().__init__()
        self.window_size = window_size
        self.token_dim   = token_dim
        self.scene_proj  = nn.Sequential(
            nn.Linear(scene_feat_dim, token_dim), nn.LayerNorm(token_dim),
            nn.GELU(), nn.Dropout(proj_dropout),
        )
        self.window_pos_emb = nn.Embedding(window_size, token_dim)
        self.film_pos_enc   = FilmPositionEncoder(film_pos_dim, token_dim)
        self.delta_encoder  = DeltaEncoder(token_dim, window_size)
        self.cls_token      = nn.Parameter(torch.randn(1, 1, token_dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=token_dim, nhead=n_heads, dim_feedforward=ffn_dim,
            dropout=tf_dropout, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers,
                                                  norm=nn.LayerNorm(token_dim))
        self.fusion_gate = nn.Sequential(
            nn.Linear(token_dim*2, token_dim*2), nn.GELU(),
            nn.Linear(token_dim*2, token_dim),  nn.LayerNorm(token_dim),
        )
        def _reg(): return nn.Sequential(
            nn.Linear(token_dim, token_dim//2), nn.GELU(),
            nn.Dropout(head_dropout), nn.Linear(token_dim//2, 1))
        def _cls(n): return nn.Sequential(
            nn.Linear(token_dim, token_dim//2), nn.GELU(),
            nn.Dropout(head_dropout), nn.Linear(token_dim//2, n))
        self.head_valence = _reg()
        self.head_tension = _reg()
        self.head_arousal = _reg()
        self.head_shift   = nn.Sequential(
            nn.Linear(token_dim, token_dim//4), nn.GELU(),
            nn.Dropout(head_dropout), nn.Linear(token_dim//4, 1))
        self.head_arc   = _cls(M2_CLS_SIZES["narrative_arc_position"])
        self.head_fshad = _cls(M2_CLS_SIZES["foreshadowing_type"])
        self.head_trans = _cls(M2_CLS_SIZES["transition_type"])

    def forward(self, window, position):
        B, W, _ = window.shape
        tokens  = self.scene_proj(window)
        pos_ids = torch.arange(W, device=window.device).unsqueeze(0)
        tokens  = tokens + self.window_pos_emb(pos_ids)
        film_pe = self.film_pos_enc(position)
        tokens  = tokens + film_pe.unsqueeze(1)
        delta   = self.delta_encoder(tokens).unsqueeze(1)
        cls     = self.cls_token.expand(B, -1, -1)
        seq     = torch.cat([cls, tokens, delta], dim=1)
        enc     = self.transformer(seq)
        cls_out = enc[:, 0, :]
        cur_out = enc[:, W, :]
        ctx     = self.fusion_gate(torch.cat([cls_out, cur_out], dim=-1))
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


# ── Load M2 ───────────────────────────────────────────────────────────────────
print("\n── Loading Module 2 (Narrative Context) ────────────────────────────")
sv_path = _ensure(SCENE_VECTORS_PATH, HF_M1_REPO, "scene_vectors.pt")
scene_vecs = torch.load(sv_path, map_location="cpu")
print(f"  ✓ scene_vectors: {scene_vecs['scene_vector'].shape[0]} scenes")

m2_ckpt_path = _ensure(os.path.join(WORKING_DIR, "m2_best.pt"), HF_M2_REPO, "m2_best.pt")
m2_model = NarrativeContextModule().to(device)
m2_ckpt  = torch.load(m2_ckpt_path, map_location=device)
m2_model.load_state_dict(m2_ckpt["model_state"], strict=False)
m2_model.eval()
print("  ✓ M2 model loaded")


def run_m2_evaluation(json_dir: str, sv: dict) -> dict:
    json_files = _require_json_files(json_dir)
    print(f"\n  Found {len(json_files)} JSON file(s) for M2 evaluation")

    # Build (film_id, scene_id) → global index for scene_vectors
    sv_index: Dict[Tuple[int,int],int] = {}
    for gi in range(len(sv["scene_id"])):
        fid = int(sv["film_id"][gi].item())
        sid = int(sv["scene_id"][gi].item())
        sv_index[(fid, sid)] = gi

    # Build causal-window index per film
    film_to_ordered: Dict[int, List[Tuple[int,int]]] = {}
    for gi in range(len(sv["scene_id"])):
        fid = int(sv["film_id"][gi].item())
        sid = int(sv["scene_id"][gi].item())
        film_to_ordered.setdefault(fid, []).append((gi, sid))
    for fid in film_to_ordered:
        film_to_ordered[fid].sort(key=lambda x: x[1])

    reg_pred = {k: [] for k in M2_REG_HEADS}
    reg_true = {k: [] for k in M2_REG_HEADS}
    bin_pred, bin_true = [], []
    cls_pred = {k: [] for k in M2_CLS_HEADS}
    cls_true = {k: [] for k in M2_CLS_HEADS}

    total, skipped = 0, 0
    WINDOW = 5

    for film_id, fpath in enumerate(json_files):
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        scenes = data.get("annotations", []) if isinstance(data, dict) else data
        print(f"  [{film_id}] {os.path.basename(fpath)} — {len(scenes)} scenes")

        ordered = film_to_ordered.get(film_id, [])
        pos_to_global = {pos: gi for pos, (gi, sid) in enumerate(ordered)}
        sid_to_pos    = {sid: pos for pos, (gi, sid) in enumerate(ordered)}

        for ann in scenes:
            total += 1
            scene_id = int(ann.get("scene_id", 0))
            pos = sid_to_pos.get(scene_id)
            if pos is None:
                skipped += 1; continue

            # Build causal window
            pad = torch.zeros(_SCENE_FEAT_DIM)
            feats = []
            for offset in range(-(WINDOW-1), 1):
                wp = pos + offset
                if wp < 0 or wp >= len(ordered):
                    feats.append(pad)
                else:
                    gi = pos_to_global[wp]
                    feats.append(build_scene_feature(sv, gi))
            window_tensor = torch.stack(feats, dim=0).unsqueeze(0).to(device)  # (1,5,305)
            gi_cur        = pos_to_global.get(pos)
            if gi_cur is None:
                skipped += 1; continue
            position_val  = sv["position_in_film"][gi_cur].unsqueeze(0).to(device)

            with torch.no_grad():
                out = m2_model(window_tensor, position_val)

            lo_v, hi_v = M2_LABEL_SCHEMAS["scene_valence_continuous"]
            lo_t, hi_t = M2_LABEL_SCHEMAS["tension_level"]
            lo_a, hi_a = M2_LABEL_SCHEMAS["arousal_level"]

            # Regression
            for field, pk, lo, hi in [
                ("scene_valence_continuous", "pred_valence", lo_v, hi_v),
                ("tension_level",            "pred_tension", lo_t, hi_t),
                ("arousal_level",            "pred_arousal", lo_a, hi_a),
            ]:
                true_v = ann.get(field)
                if true_v is None: continue
                if field == "scene_valence_continuous":
                    pred_v = out[pk].item() * (hi - lo) / 2.0 + (hi + lo) / 2.0
                else:
                    pred_v = out[pk].item() * (hi - lo) + lo
                reg_pred[field].append(pred_v)
                reg_true[field].append(safe_float(true_v))

            # Binary
            raw_shift = ann.get("emotional_shift_trigger")
            if raw_shift is not None:
                if isinstance(raw_shift, bool):
                    true_shift = int(raw_shift)
                elif isinstance(raw_shift, str):
                    true_shift = int(raw_shift.strip().lower() in ("true","1","yes"))
                else:
                    true_shift = int(bool(raw_shift))
                pred_shift = int(torch.sigmoid(out["pred_shift"]).item() > 0.5)
                bin_pred.append(pred_shift)
                bin_true.append(true_shift)

            # Classification
            for field, pk in [("narrative_arc_position","pred_arc"),
                               ("foreshadowing_type","pred_fshad"),
                               ("transition_type","pred_trans")]:
                true_val = ann.get(field)
                true_idx = M2_CLS_TO_IDX[field].get(true_val, -1)
                if true_idx < 0: continue
                pred_idx = out[pk].argmax(-1).item()
                cls_pred[field].append(pred_idx)
                cls_true[field].append(true_idx)

    print(f"  Processed {total} scenes | skipped {skipped}")

    rows = []
    for field in M2_REG_HEADS:
        if not reg_true[field]: continue
        rows.append({
            "module": 2, "head": field, "type": "REG",
            "acc": None, "f1m": None, "f1w": None,
            "mae": mean_absolute_error(reg_true[field], reg_pred[field]),
            "r2":  r2_score(reg_true[field], reg_pred[field]),
            "prec": None, "rec": None,
        })

    if bin_true:
        pr, rc, f1m, _ = precision_recall_fscore_support(bin_true, bin_pred,
                                                          average="binary", zero_division=0)
        rows.append({
            "module": 2, "head": "emotional_shift_trigger", "type": "BIN",
            "acc": accuracy_score(bin_true, bin_pred),
            "f1m": f1m, "f1w": None,
            "mae": None, "r2": None, "prec": pr, "rec": rc,
        })

    for field in M2_CLS_HEADS:
        if not cls_true[field]: continue
        rows.append({
            "module": 2, "head": field, "type": "CLS",
            "acc": accuracy_score(cls_true[field], cls_pred[field]),
            "f1m": f1_score(cls_true[field], cls_pred[field], average="macro",    zero_division=0),
            "f1w": f1_score(cls_true[field], cls_pred[field], average="weighted", zero_division=0),
            "mae": None, "r2": None, "prec": None, "rec": None,
        })

    return {"rows": rows}


m2_results = run_m2_evaluation(GT_JSON_DIR, scene_vecs)

# Free memory
del m2_model
torch.cuda.empty_cache()


# =============================================================================
# ═══════════════════════════════════════════════════════════════════════════════
#  MODULE 3 — Music Descriptor
# ═══════════════════════════════════════════════════════════════════════════════
# =============================================================================
print("\n" + "═"*70)
print("  MODULE 3 — Music Descriptor Evaluation")
print("═"*70)

# ── M3 Label Schemas ──────────────────────────────────────────────────────────
M3_LABEL_SCHEMAS = {
    "tempo_bpm":        (45.0,  170.0),
    "musical_valence":  (-1.0,   1.0),
    "tonality":         ["atonal","major","minor"],
    "harmonic_style":   ["atonal","chromatic","cluster","diatonic","modal","pentatonic","whole_tone"],
    "dynamic_shape_m4": ["crescendo","diminuendo","flat","subito_forte","subito_piano","sustained","swell","terraced"],
    "rhythm_style":     ["drive","off","ostinato","pulse","rubato","sparse"],
    "texture":          ["ambient","chamber","full","hybrid","solo"],
    "orchestration":    ["ambient_pad","brass","choir","electronic","ethnic","guitar","harp","organ",
                         "percussion","piano","solo_voice","strings","synth","woodwinds"],
}
M3_REG_HEADS  = ["tempo_bpm","musical_valence"]
M3_CLS_HEADS  = ["tonality","harmonic_style","dynamic_shape_m4","rhythm_style","texture"]
M3_ML_HEADS   = ["orchestration"]
M3_CLS_SIZES  = {k: len(M3_LABEL_SCHEMAS[k]) for k in M3_CLS_HEADS}
M3_ML_SIZES   = {k: len(M3_LABEL_SCHEMAS[k]) for k in M3_ML_HEADS}
M3_CLS_TO_IDX = {k: {v: i for i,v in enumerate(M3_LABEL_SCHEMAS[k])} for k in M3_CLS_HEADS}
M3_ML_TO_IDX  = {k: {v: i for i,v in enumerate(M3_LABEL_SCHEMAS[k])} for k in M3_ML_HEADS}

def m3_denorm(n, field):
    lo, hi = M3_LABEL_SCHEMAS[field]
    return float(n) * (hi - lo) + lo


# ── M3 Model Definition ───────────────────────────────────────────────────────
class CrossAttentionFusion(nn.Module):
    def __init__(self, dim=256, attn_dropout=0.1):
        super().__init__()
        self.attn_s2c = nn.MultiheadAttention(dim, 4, dropout=attn_dropout, batch_first=True)
        self.attn_c2s = nn.MultiheadAttention(dim, 4, dropout=attn_dropout, batch_first=True)
        self.fusion   = nn.Sequential(
            nn.Linear(dim*2, dim*2), nn.GELU(), nn.Linear(dim*2, dim), nn.LayerNorm(dim))
    def forward(self, scene, ctx):
        s = scene.unsqueeze(1); c = ctx.unsqueeze(1)
        s_out, _ = self.attn_s2c(query=s, key=c, value=c)
        c_out, _ = self.attn_c2s(query=c, key=s, value=s)
        s_out = (s_out + s).squeeze(1); c_out = (c_out + c).squeeze(1)
        return self.fusion(torch.cat([s_out, c_out], dim=-1))

class ResidualHead(nn.Module):
    def __init__(self, in_dim, hidden, hidden2, n_out, dropout):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(in_dim, hidden),  nn.LayerNorm(hidden),  nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden2), nn.LayerNorm(hidden2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden2, n_out),
        )
        self.skip = nn.Linear(in_dim, n_out, bias=False)
    def forward(self, x):
        return self.body(x) + self.skip(x)

class MusicDescriptorModuleV2(nn.Module):
    def __init__(self, scene_dim=256, ctx_dim=256, proj_dim=256, head_hidden=256,
                 head_hidden2=128, proj_dropout=0.3, head_dropout=0.3, attn_dropout=0.1):
        super().__init__()
        self.scene_proj = nn.Sequential(
            nn.Linear(scene_dim, proj_dim), nn.LayerNorm(proj_dim), nn.GELU(), nn.Dropout(proj_dropout))
        self.ctx_proj   = nn.Sequential(
            nn.Linear(ctx_dim, proj_dim), nn.LayerNorm(proj_dim), nn.GELU(), nn.Dropout(proj_dropout))
        self.cross_attn_fusion = CrossAttentionFusion(proj_dim, attn_dropout)
        def _reg(): return ResidualHead(proj_dim, head_hidden, head_hidden2, 1, head_dropout)
        def _cls(n): return ResidualHead(proj_dim, head_hidden, head_hidden2, n, head_dropout)
        self.head_tempo   = _reg()
        self.head_valence = _reg()
        self.head_tonality    = _cls(M3_CLS_SIZES["tonality"])
        self.head_harmonic    = _cls(M3_CLS_SIZES["harmonic_style"])
        self.head_dynamic     = _cls(M3_CLS_SIZES["dynamic_shape_m4"])
        self.head_rhythm      = _cls(M3_CLS_SIZES["rhythm_style"])
        self.head_texture     = _cls(M3_CLS_SIZES["texture"])
        self.head_orch        = _cls(M3_ML_SIZES["orchestration"])
        self.orch_thresholds  = nn.Parameter(torch.zeros(M3_ML_SIZES["orchestration"]))
        self.aux_valence = nn.Sequential(nn.Linear(proj_dim, 64), nn.GELU(), nn.Linear(64, 1))
        self.aux_tension = nn.Sequential(nn.Linear(proj_dim, 64), nn.GELU(), nn.Linear(64, 1))
        self.aux_arousal = nn.Sequential(nn.Linear(proj_dim, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, scene_vec, ctx_vec):
        s = self.scene_proj(scene_vec)
        c = self.ctx_proj(ctx_vec)
        z = self.cross_attn_fusion(s, c)
        return {
            "music_vector":     z,
            "pred_tempo":       torch.sigmoid(self.head_tempo(z).squeeze(-1)),
            "pred_valence":     torch.tanh(   self.head_valence(z).squeeze(-1)),
            "pred_tonality":    self.head_tonality(z),
            "pred_harmonic":    self.head_harmonic(z),
            "pred_dynamic":     self.head_dynamic(z),
            "pred_rhythm":      self.head_rhythm(z),
            "pred_texture":     self.head_texture(z),
            "pred_orch_logits": self.head_orch(z),
            "orch_thresholds":  self.orch_thresholds,
        }


# ── Load M3 ───────────────────────────────────────────────────────────────────
print("\n── Loading Module 3 (Music Descriptor) ─────────────────────────────")
nv_path = _ensure(NARRATIVE_VECTORS_PATH, HF_M2_REPO, "narrative_vectors.pt")
narrative_vecs = torch.load(nv_path, map_location="cpu")
print(f"  ✓ narrative_vectors: {narrative_vecs['context_vector'].shape[0]} scenes")

m3_ckpt_path = _ensure(os.path.join(WORKING_DIR, "m3v2_best.pt"), HF_M3_REPO, "m3v2_best.pt")
m3_model = MusicDescriptorModuleV2().to(device)
m3_ckpt  = torch.load(m3_ckpt_path, map_location=device)
m3_model.load_state_dict(m3_ckpt["model_state"], strict=False)
m3_model.eval()
print("  ✓ M3 model loaded")


def run_m3_evaluation(json_dir: str, sv: dict, nv: dict) -> dict:
    json_files = _require_json_files(json_dir)
    print(f"\n  Found {len(json_files)} JSON file(s) for M3 evaluation")

    sv_index: Dict[Tuple[int,int],int] = {}
    for gi in range(len(sv["scene_id"])):
        sv_index[(int(sv["film_id"][gi].item()), int(sv["scene_id"][gi].item()))] = gi

    nv_index: Dict[Tuple[int,int],int] = {}
    for gi in range(len(nv["scene_id"])):
        nv_index[(int(nv["film_id"][gi].item()), int(nv["scene_id"][gi].item()))] = gi

    reg_pred = {k: [] for k in M3_REG_HEADS}
    reg_true = {k: [] for k in M3_REG_HEADS}
    cls_pred = {k: [] for k in M3_CLS_HEADS}
    cls_true = {k: [] for k in M3_CLS_HEADS}
    ml_pred, ml_true = [], []

    total, skipped = 0, 0
    lo_bpm, hi_bpm = M3_LABEL_SCHEMAS["tempo_bpm"]
    lo_val, hi_val = M3_LABEL_SCHEMAS["musical_valence"]

    for film_id, fpath in enumerate(json_files):
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        scenes = data.get("annotations", []) if isinstance(data, dict) else data
        print(f"  [{film_id}] {os.path.basename(fpath)} — {len(scenes)} scenes")

        for ann in scenes:
            total += 1
            scene_id = int(ann.get("scene_id", 0))
            key = (film_id, scene_id)
            sv_gi = sv_index.get(key)
            nv_gi = nv_index.get(key)
            if sv_gi is None or nv_gi is None:
                skipped += 1; continue

            scene_vec   = sv["scene_vector"][sv_gi].unsqueeze(0).to(device)
            context_vec = nv["context_vector"][nv_gi].unsqueeze(0).to(device)

            with torch.no_grad():
                out = m3_model(scene_vec, context_vec)

            # Regression
            pred_tempo   = out["pred_tempo"].item()   * (hi_bpm - lo_bpm) + lo_bpm
            pred_valence = out["pred_valence"].item() * (hi_val - lo_val) / 2.0 + (hi_val + lo_val) / 2.0
            for field, pred_v in [("tempo_bpm", pred_tempo), ("musical_valence", pred_valence)]:
                true_v = ann.get(field)
                if true_v is None: continue
                reg_pred[field].append(pred_v)
                reg_true[field].append(safe_float(true_v))

            # Classification
            for field, pk in [("tonality","pred_tonality"),("harmonic_style","pred_harmonic"),
                               ("dynamic_shape_m4","pred_dynamic"),("rhythm_style","pred_rhythm"),
                               ("texture","pred_texture")]:
                true_val = ann.get(field)
                true_idx = M3_CLS_TO_IDX[field].get(true_val, -1)
                if true_idx < 0: continue
                pred_idx = out[pk].argmax(-1).item()
                cls_pred[field].append(pred_idx)
                cls_true[field].append(true_idx)

            # Multi-label (orchestration)
            raw = ann.get("orchestration", [])
            if isinstance(raw, str):
                raw = [x.strip() for x in raw.split(",")]
            true_vec  = np.zeros(M3_ML_SIZES["orchestration"], dtype=int)
            for inst in raw:
                idx = M3_ML_TO_IDX["orchestration"].get(inst)
                if idx is not None: true_vec[idx] = 1
            thr  = torch.sigmoid(out["orch_thresholds"].detach()).cpu().numpy()
            prob = torch.sigmoid(out["pred_orch_logits"].detach()).squeeze(0).cpu().numpy()
            pred_vec = (prob > thr).astype(int)
            ml_pred.append(pred_vec)
            ml_true.append(true_vec)

    print(f"  Processed {total} scenes | skipped {skipped}")

    rows = []
    for field in M3_REG_HEADS:
        if not reg_true[field]: continue
        rows.append({
            "module": 3, "head": field, "type": "REG",
            "acc": None, "f1m": None, "f1w": None,
            "mae": mean_absolute_error(reg_true[field], reg_pred[field]),
            "r2":  r2_score(reg_true[field], reg_pred[field]),
            "prec": None, "rec": None,
        })
    for field in M3_CLS_HEADS:
        if not cls_true[field]: continue
        rows.append({
            "module": 3, "head": field, "type": "CLS",
            "acc": accuracy_score(cls_true[field], cls_pred[field]),
            "f1m": f1_score(cls_true[field], cls_pred[field], average="macro",    zero_division=0),
            "f1w": f1_score(cls_true[field], cls_pred[field], average="weighted", zero_division=0),
            "mae": None, "r2": None, "prec": None, "rec": None,
        })
    if ml_pred:
        p = np.vstack(ml_pred); t = np.vstack(ml_true)
        rows.append({
            "module": 3, "head": "orchestration", "type": "ML",
            "acc": None,
            "f1m": f1_score(t, p, average="macro",    zero_division=0),
            "f1w": f1_score(t, p, average="weighted", zero_division=0),
            "mae": None, "r2": None, "prec": None, "rec": None,
        })

    return {"rows": rows}


m3_results = run_m3_evaluation(GT_JSON_DIR, scene_vecs, narrative_vecs)


# =============================================================================
# ═══════════════════════════════════════════════════════════════════════════════
#  COMBINED REPORT — per-label + module average performance
# ═══════════════════════════════════════════════════════════════════════════════
# =============================================================================
def compute_module_avg(rows: list) -> dict:
    """
    Computes a single average score per module.
    CLS/ML heads: average F1-Macro
    REG heads:    average R² (clipped at 0 so negative R² doesn't drag down)
    BIN heads:    F1
    Returns dict with avg_f1, avg_r2, overall_score (simple mean of both).
    """
    f1_vals, r2_vals = [], []
    for r in rows:
        if r["type"] in ("CLS", "ML") and r.get("f1m") is not None:
            f1_vals.append(r["f1m"])
        elif r["type"] == "BIN" and r.get("f1m") is not None:
            f1_vals.append(r["f1m"])
        elif r["type"] == "REG" and r.get("r2") is not None:
            r2_vals.append(max(0.0, r["r2"]))
    avg_f1 = float(np.mean(f1_vals)) if f1_vals else None
    avg_r2 = float(np.mean(r2_vals)) if r2_vals else None
    parts  = [x for x in [avg_f1, avg_r2] if x is not None]
    overall = float(np.mean(parts)) if parts else None
    return {"avg_f1_macro": avg_f1, "avg_r2": avg_r2, "overall_score": overall}

all_rows = m1_results["rows"] + m2_results["rows"] + m3_results["rows"]

module_avgs = {
    1: compute_module_avg(m1_results["rows"]),
    2: compute_module_avg(m2_results["rows"]),
    3: compute_module_avg(m3_results["rows"]),
}

# =============================================================================
# PRINT TABLES
# =============================================================================
W    = 118
EQ   = "═" * W
DH   = "─" * W
HDR  = (f"  {'Module':<8} {'Head':<30} {'Type':<5} "
        f"{'Accuracy':>10} {'F1-Macro':>10} {'F1-Wtd':>9} "
        f"{'Prec':>8} {'Recall':>8} {'MAE':>10} {'R²':>9}")

MODULE_NAMES = {1: "Scene Perception", 2: "Narrative Context", 3: "Music Descriptor"}

print(f"\n\n{'═'*W}")
print("  FULL EVALUATION REPORT — All Modules, All Labels")
print(f"{'═'*W}")
print(HDR)

for mod_id in (1, 2, 3):
    rows = [r for r in all_rows if r["module"] == mod_id]
    print(DH)
    print(f"  ── MODULE {mod_id}: {MODULE_NAMES[mod_id]} ──")
    for r in rows:
        acc  = f"{r['acc']:.4f}"  if r.get("acc")  is not None else "    —    "
        f1m  = f"{r['f1m']:.4f}"  if r.get("f1m")  is not None else "    —    "
        f1w  = f"{r['f1w']:.4f}"  if r.get("f1w")  is not None else "    —    "
        prec = f"{r['prec']:.4f}" if r.get("prec") is not None else "   —    "
        rec  = f"{r['rec']:.4f}"  if r.get("rec")  is not None else "   —    "
        mae  = f"{r['mae']:.4f}"  if r.get("mae")  is not None else "    —    "
        r2   = f"{r['r2']:.4f}"   if r.get("r2")   is not None else "    —    "
        print(f"  {'M'+str(mod_id):<8} {r['head']:<30} {r['type']:<5} "
              f"{acc:>10} {f1m:>10} {f1w:>9} "
              f"{prec:>8} {rec:>8} {mae:>10} {r2:>9}")

    avg = module_avgs[mod_id]
    print(DH)
    f1s  = f"{avg['avg_f1_macro']:.4f}" if avg["avg_f1_macro"] is not None else "   —  "
    r2s  = f"{avg['avg_r2']:.4f}"       if avg["avg_r2"]       is not None else "   —  "
    ovs  = f"{avg['overall_score']:.4f}" if avg["overall_score"] is not None else "   —  "
    print(f"  {'':8} {'MODULE AVERAGE':<30} {'':5} "
          f"{'':>10} {f1s:>10} {'':>9} {'':>8} {'':>8} {'':>10} {r2s:>9}")
    print(f"  {'':8} {'OVERALL SCORE (F1↔R² mean)':<30} {'':5} "
          f"{'':>10} {ovs:>10}")

print(EQ)

# =============================================================================
# MODULE SUMMARY TABLE
# =============================================================================
print(f"\n\n{'═'*60}")
print("  MODULE SUMMARY")
print(f"{'═'*60}")
print(f"  {'Module':<22} {'Avg F1-Macro':>14} {'Avg R²':>10} {'Overall':>10}")
print(f"  {'─'*58}")
for mod_id in (1, 2, 3):
    avg  = module_avgs[mod_id]
    name = f"M{mod_id} {MODULE_NAMES[mod_id]}"
    f1s  = f"{avg['avg_f1_macro']:.4f}" if avg["avg_f1_macro"] is not None else "    —    "
    r2s  = f"{avg['avg_r2']:.4f}"       if avg["avg_r2"]       is not None else "    —  "
    ovs  = f"{avg['overall_score']:.4f}" if avg["overall_score"] is not None else "    —  "
    print(f"  {name:<22} {f1s:>14} {r2s:>10} {ovs:>10}")
print(f"{'═'*60}")

# =============================================================================
# SAVE JSON REPORT
# =============================================================================
report = {
    "module_1": {"heads": m1_results["rows"], "summary": module_avgs[1]},
    "module_2": {"heads": m2_results["rows"], "summary": module_avgs[2]},
    "module_3": {"heads": m3_results["rows"], "summary": module_avgs[3]},
}
with open(REPORT_PATH, "w") as f:
    json.dump(report, f, indent=2)
print(f"\n  ✓ Full JSON report saved → {REPORT_PATH}")
print("  Done.\n")
