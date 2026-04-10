"""
data_utils.py  –  Dataset classes and data loading utilities.

Covers:
  - Loading and parsing all movie JSON files
  - Movie-level train/val/test split  (no scene-level leakage)
  - Class-weight computation          (inverse-frequency, no data dropped)
  - SceneDataset   (Module 1 – single scenes)
  - MovieDataset   (Module 2 – full movie sequences)
  - CachedDataset  (Module 3 – cached M2 vectors)
  - Baseline metric computation       (majority-class / mean-predictor)
"""

import os
import json
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaTokenizer
from collections import defaultdict, Counter
import pickle

import config as C


# ─────────────────────────────────────────────────────
#  1. Raw data loading
# ─────────────────────────────────────────────────────

def load_all_movies(dataset_dir: str):
    """
    Reads every *.json file in dataset_dir.
    Returns: list of (movie_name, [scene_dict, ...])
    """
    movies = []
    json_files = sorted([
        f for f in os.listdir(dataset_dir) if f.endswith(".json")
    ])
    print(f"[DATA] Found {len(json_files)} movie JSON files.")

    for fname in json_files:
        path = os.path.join(dataset_dir, fname)
        with open(path, "r", encoding="utf-8") as fh:
            try:
                data = json.load(fh)
            except json.JSONDecodeError as e:
                print(f"  [WARN] Could not parse {fname}: {e}")
                continue

        movie_name = fname.replace(".json", "").replace("-", " ")

        if isinstance(data, dict) and "annotations" in data:
            scenes = data["annotations"]
        elif isinstance(data, list):
            scenes = data
        else:
            print(f"  [WARN] Unknown format in {fname}, skipping.")
            continue

        scenes = [s for s in scenes if s.get("scene_text", "").strip()]
        if not scenes:
            print(f"  [WARN] No usable scenes in {fname}, skipping.")
            continue

        scenes = sorted(scenes, key=lambda s: s.get("scene_id", 0))
        movies.append((movie_name, scenes))

    total_scenes = sum(len(s) for _, s in movies)
    print(f"[DATA] Loaded {len(movies)} movies, {total_scenes} total scenes.")
    return movies


def split_movies(movies, seed=C.RANDOM_SEED):
    """Movie-level split — prevents train/val scene leakage."""
    random.seed(seed)
    indices = list(range(len(movies)))
    random.shuffle(indices)

    n       = len(indices)
    n_train = int(n * C.TRAIN_RATIO)
    n_val   = int(n * C.VAL_RATIO)

    train = [movies[i] for i in indices[:n_train]]
    val   = [movies[i] for i in indices[n_train:n_train + n_val]]
    test  = [movies[i] for i in indices[n_train + n_val:]]

    print(f"[DATA] Split — train: {len(train)} movies, "
          f"val: {len(val)} movies, test: {len(test)} movies")
    return train, val, test


# ─────────────────────────────────────────────────────
#  2. Class-weight computation  (NO data dropped)
#
#  Strategy: inverse-frequency weighting applied inside the loss function.
#  Every sample is kept; rare classes simply receive a higher gradient signal.
#  Weights are clamped to [min_w, max_w] so no single class dominates.
# ─────────────────────────────────────────────────────

def compute_class_weights(movies, vocab_list, field_name,
                          min_w=0.5, max_w=10.0):
    """
    Count label occurrences across all scenes in `movies`,
    return a FloatTensor of shape (len(vocab_list),) with inverse-frequency
    weights — clamped to [min_w, max_w].

    NOTE: uses ALL movies passed in (call with train_movies only to avoid
    leaking val/test distribution into weights).
    """
    counts = Counter()
    total  = 0
    for _, scenes in movies:
        for sc in scenes:
            val = sc.get(field_name)
            if val is not None:
                label_str = str(val)
                if label_str in vocab_list:
                    counts[label_str] += 1
                    total += 1

    if total == 0:
        return torch.ones(len(vocab_list))

    n_cls   = len(vocab_list)
    weights = []
    for cls in vocab_list:
        cnt = counts.get(cls, 0)
        if cnt == 0:
            # Unseen class gets maximum weight — it will be very rare
            w = max_w
        else:
            # Inverse frequency, normalised so mean weight ≈ 1
            w = total / (n_cls * cnt)
        w = float(np.clip(w, min_w, max_w))
        weights.append(w)

    weight_tensor = torch.tensor(weights, dtype=torch.float)
    print(f"[WEIGHTS] {field_name}: "
          f"min={weight_tensor.min():.2f}  max={weight_tensor.max():.2f}  "
          f"mean={weight_tensor.mean():.2f}")
    for cls, w in zip(vocab_list, weights):
        cnt = counts.get(cls, 0)
        pct = 100 * cnt / total if total else 0
        print(f"          {cls:<35s}  count={cnt:5d}  ({pct:5.1f}%)  w={w:.2f}")
    return weight_tensor


def compute_all_class_weights(train_movies):
    """
    Compute and return a dict of class-weight tensors for every categorical
    head in M1 and M2.  Call once after splitting, pass result to trainers.
    """
    print("\n[WEIGHTS] Computing class weights from training split …")
    cw = {}
    specs = [
        # (field_name_in_json,          vocab_list,                   dict_key)
        ("emotional_valence",    C.EMOTIONAL_VALENCE_CLASSES,    "emotional_valence"),
        ("conflict_nature",      C.CONFLICT_NATURE_CLASSES,      "conflict_nature"),
        ("acoustic_space",       C.ACOUSTIC_SPACE_CLASSES,       "acoustic_space"),
        ("reality_layer",        C.REALITY_LAYER_CLASSES,        "reality_layer"),
        ("score_dynamic_shape",  C.SCORE_DYNAMIC_SHAPE_CLASSES,  "score_dynamic_shape"),
        ("scene_interaction_tone",C.SCENE_INTERACTION_TONE_CLASSES,"scene_interaction_tone"),
        ("narrative_arc_position",C.NARRATIVE_ARC_CLASSES,       "narrative_arc_position"),
        ("foreshadowing_type",   C.FORESHADOWING_CLASSES,        "foreshadowing_type"),
        ("transition_type",      C.TRANSITION_CLASSES,           "transition_type"),
        # M3
        ("tonality",             C.TONALITY_CLASSES,             "tonality"),
        ("harmonic_style",       C.HARMONIC_STYLE_CLASSES,       "harmonic_style"),
        ("dynamic_shape_m4",     C.DYNAMIC_SHAPE_M4_CLASSES,     "dynamic_shape_m4"),
        ("rhythm_style",         C.RHYTHM_STYLE_CLASSES,         "rhythm_style"),
        ("texture",              C.TEXTURE_CLASSES,              "texture"),
    ]
    for field, vocab, key in specs:
        cw[key] = compute_class_weights(train_movies, vocab, field)
    print("[WEIGHTS] Done.\n")
    return cw


# ─────────────────────────────────────────────────────
#  3. Label encoding helpers
# ─────────────────────────────────────────────────────

def safe_label_index(value, vocab_list, default=0):
    if value is None:
        return default
    try:
        return vocab_list.index(str(value))
    except ValueError:
        return default


def encode_multilabel(value, vocab_list):
    vec = [0.0] * len(vocab_list)
    if isinstance(value, list):
        for tag in value:
            if tag in vocab_list:
                vec[vocab_list.index(tag)] = 1.0
    elif isinstance(value, str) and value in vocab_list:
        vec[vocab_list.index(value)] = 1.0
    return vec


def normalise(value, lo, hi):
    if value is None:
        return 0.5
    v = float(value)
    v = max(lo, min(hi, v))
    return (v - lo) / (hi - lo + 1e-8)


def build_scene_labels_m1(scene: dict) -> dict:
    return {
        "emotional_valence"     : safe_label_index(scene.get("emotional_valence"),      C.EMOTIONAL_VALENCE_CLASSES),
        "conflict_nature"       : safe_label_index(scene.get("conflict_nature"),         C.CONFLICT_NATURE_CLASSES),
        "acoustic_space"        : safe_label_index(scene.get("acoustic_space"),          C.ACOUSTIC_SPACE_CLASSES),
        "reality_layer"         : safe_label_index(scene.get("reality_layer"),           C.REALITY_LAYER_CLASSES),
        "score_dynamic_shape"   : safe_label_index(scene.get("score_dynamic_shape"),     C.SCORE_DYNAMIC_SHAPE_CLASSES),
        "scene_interaction_tone": safe_label_index(scene.get("scene_interaction_tone"),  C.SCENE_INTERACTION_TONE_CLASSES),
        "emotion_tags"          : encode_multilabel(scene.get("emotion_tags", []),       C.EMOTION_TAGS),
        "pacing_intensity"      : normalise(scene.get("pacing_intensity", 5),  *C.NUMERIC_LABEL_RANGES["pacing_intensity"]),
        "action_intensity"      : normalise(scene.get("action_intensity",  0),  *C.NUMERIC_LABEL_RANGES["action_intensity"]),
        "scene_tension_raw"     : normalise(scene.get("scene_tension_raw", 5),  *C.NUMERIC_LABEL_RANGES["scene_tension_raw"]),
        "scene_arousal"         : normalise(scene.get("scene_arousal",   0.5),  *C.NUMERIC_LABEL_RANGES["scene_arousal"]),
    }


def build_scene_labels_m2(scene: dict) -> dict:
    return {
        "narrative_arc_position"  : safe_label_index(scene.get("narrative_arc_position"), C.NARRATIVE_ARC_CLASSES),
        "foreshadowing_type"      : safe_label_index(scene.get("foreshadowing_type"),      C.FORESHADOWING_CLASSES),
        "transition_type"         : safe_label_index(scene.get("transition_type"),         C.TRANSITION_CLASSES),
        "emotional_shift_trigger" : float(1 if scene.get("emotional_shift_trigger") else 0),
        "scene_valence_continuous": normalise(scene.get("scene_valence_continuous", 0.0), *C.NUMERIC_LABEL_RANGES["scene_valence_continuous"]),
        "tension_level"           : normalise(scene.get("tension_level", 5),              *C.NUMERIC_LABEL_RANGES["tension_level"]),
        "arousal_level"           : normalise(scene.get("arousal_level", 5),              *C.NUMERIC_LABEL_RANGES["arousal_level"]),
        # Raw integer versions for ordinal loss (1-10, kept as-is)
        "tension_level_raw"       : int(scene.get("tension_level", 5)) - 1,   # 0-indexed
        "arousal_level_raw"       : int(scene.get("arousal_level", 5)) - 1,   # 0-indexed
    }


def build_scene_labels_m3(scene: dict) -> dict:
    return {
        "tempo_bpm"        : normalise(scene.get("tempo_bpm",       90),   *C.NUMERIC_LABEL_RANGES["tempo_bpm"]),
        "musical_valence"  : normalise(scene.get("musical_valence", 0.0),  *C.NUMERIC_LABEL_RANGES["musical_valence"]),
        "tonality"         : safe_label_index(scene.get("tonality"),          C.TONALITY_CLASSES),
        "harmonic_style"   : safe_label_index(scene.get("harmonic_style"),    C.HARMONIC_STYLE_CLASSES),
        "orchestration"    : encode_multilabel(scene.get("orchestration", []),C.ORCHESTRATION_CLASSES),
        "dynamic_shape_m4" : safe_label_index(scene.get("dynamic_shape_m4"), C.DYNAMIC_SHAPE_M4_CLASSES),
        "rhythm_style"     : safe_label_index(scene.get("rhythm_style"),      C.RHYTHM_STYLE_CLASSES),
        "texture"          : safe_label_index(scene.get("texture"),           C.TEXTURE_CLASSES),
    }


# ─────────────────────────────────────────────────────
#  4. Naive baseline metrics  (call before training)
# ─────────────────────────────────────────────────────

def compute_baselines(train_movies, val_movies):
    """
    Compute naive baselines:
      - Classification: majority-class accuracy and macro-F1
      - Regression: mean-prediction MAE
    Print results so you can verify trained models beat them.
    """
    print("\n" + "="*60)
    print("  NAIVE BASELINES  (must be beaten by trained model)")
    print("="*60)

    cls_fields = [
        ("emotional_valence",     C.EMOTIONAL_VALENCE_CLASSES),
        ("conflict_nature",       C.CONFLICT_NATURE_CLASSES),
        ("acoustic_space",        C.ACOUSTIC_SPACE_CLASSES),
        ("reality_layer",         C.REALITY_LAYER_CLASSES),
        ("score_dynamic_shape",   C.SCORE_DYNAMIC_SHAPE_CLASSES),
        ("scene_interaction_tone",C.SCENE_INTERACTION_TONE_CLASSES),
        ("tonality",              C.TONALITY_CLASSES),
        ("harmonic_style",        C.HARMONIC_STYLE_CLASSES),
        ("dynamic_shape_m4",      C.DYNAMIC_SHAPE_M4_CLASSES),
        ("rhythm_style",          C.RHYTHM_STYLE_CLASSES),
        ("texture",               C.TEXTURE_CLASSES),
    ]
    reg_fields = [
        ("pacing_intensity",  C.NUMERIC_LABEL_RANGES["pacing_intensity"]),
        ("action_intensity",  C.NUMERIC_LABEL_RANGES["action_intensity"]),
        ("scene_tension_raw", C.NUMERIC_LABEL_RANGES["scene_tension_raw"]),
        ("scene_arousal",     C.NUMERIC_LABEL_RANGES["scene_arousal"]),
        ("tension_level",     C.NUMERIC_LABEL_RANGES["tension_level"]),
        ("arousal_level",     C.NUMERIC_LABEL_RANGES["arousal_level"]),
        ("tempo_bpm",         C.NUMERIC_LABEL_RANGES["tempo_bpm"]),
    ]

    # Collect training labels
    train_labels = defaultdict(list)
    val_labels   = defaultdict(list)
    for split, labs in [(train_movies, train_labels), (val_movies, val_labels)]:
        for _, scenes in split:
            for sc in scenes:
                for field, vocab in cls_fields:
                    v = sc.get(field)
                    if v is not None and str(v) in vocab:
                        labs[field].append(vocab.index(str(v)))
                for field, (lo, hi) in reg_fields:
                    v = sc.get(field)
                    if v is not None:
                        labs[field].append(float(np.clip(float(v), lo, hi)))

    baselines = {}

    print("\n  Classification (majority-class accuracy on val):")
    for field, vocab in cls_fields:
        if not train_labels[field] or not val_labels[field]:
            continue
        majority = Counter(train_labels[field]).most_common(1)[0][0]
        correct  = sum(1 for x in val_labels[field] if x == majority)
        acc      = correct / len(val_labels[field])
        maj_name = vocab[majority]
        print(f"    {field:<35s}  majority='{maj_name}'  acc={acc:.3f}")
        baselines[f"baseline_acc_{field}"] = acc

    print("\n  Regression (mean-predict MAE on val):")
    for field, (lo, hi) in reg_fields:
        if not train_labels[field] or not val_labels[field]:
            continue
        mean_pred = float(np.mean(train_labels[field]))
        val_arr   = np.array(val_labels[field])
        mae       = float(np.mean(np.abs(val_arr - mean_pred)))
        print(f"    {field:<35s}  mean={mean_pred:.2f}  MAE={mae:.3f}")
        baselines[f"baseline_mae_{field}"] = mae

    print("="*60 + "\n")
    return baselines


# ─────────────────────────────────────────────────────
#  5. Dataset: Module 1 (single scenes)
# ─────────────────────────────────────────────────────

class SceneDataset(Dataset):
    """
    One item = one scene.
    Returns tokenized scene_text + all M1, M2, M3 labels.
    Used for Module 1 training and M1 vector caching.
    """
    def __init__(self, movies, tokenizer, max_len=C.MAX_SEQ_LEN):
        self.tokenizer = tokenizer
        self.max_len   = max_len
        self.items     = []

        for movie_name, scenes in movies:
            for scene in scenes:
                text = scene.get("scene_text", "").strip()
                if not text:
                    continue
                self.items.append({
                    "movie"    : movie_name,
                    "scene_id" : scene.get("scene_id", 0),
                    "text"     : text,
                    "m1_labels": build_scene_labels_m1(scene),
                    "m2_labels": build_scene_labels_m2(scene),
                    "m3_labels": build_scene_labels_m3(scene),
                    "header"   : scene.get("scene_header", ""),
                })

        print(f"[SceneDataset] {len(self.items)} scenes loaded.")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        enc  = self.tokenizer(
            item["text"],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids      = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)

        m1 = item["m1_labels"]
        m2 = item["m2_labels"]
        m3 = item["m3_labels"]

        return {
            "input_ids"               : input_ids,
            "attention_mask"          : attention_mask,
            # M1
            "emotional_valence"       : torch.tensor(m1["emotional_valence"],      dtype=torch.long),
            "conflict_nature"         : torch.tensor(m1["conflict_nature"],         dtype=torch.long),
            "acoustic_space"          : torch.tensor(m1["acoustic_space"],          dtype=torch.long),
            "reality_layer"           : torch.tensor(m1["reality_layer"],           dtype=torch.long),
            "score_dynamic_shape"     : torch.tensor(m1["score_dynamic_shape"],     dtype=torch.long),
            "scene_interaction_tone"  : torch.tensor(m1["scene_interaction_tone"],  dtype=torch.long),
            "emotion_tags"            : torch.tensor(m1["emotion_tags"],            dtype=torch.float),
            "pacing_intensity"        : torch.tensor([m1["pacing_intensity"]],      dtype=torch.float),
            "action_intensity"        : torch.tensor([m1["action_intensity"]],      dtype=torch.float),
            "scene_tension_raw"       : torch.tensor([m1["scene_tension_raw"]],     dtype=torch.float),
            "scene_arousal"           : torch.tensor([m1["scene_arousal"]],         dtype=torch.float),
            # M2 (also needed for E2E pass)
            "narrative_arc_position"  : torch.tensor(m2["narrative_arc_position"],  dtype=torch.long),
            "transition_type"         : torch.tensor(m2["transition_type"],         dtype=torch.long),
            "emotional_shift_trigger" : torch.tensor([m2["emotional_shift_trigger"]],dtype=torch.float),
            # Ordinal raw indices for tension / arousal (0-based, 0–9)
            "tension_level_raw"       : torch.tensor(m2["tension_level_raw"],       dtype=torch.long),
            "arousal_level_raw"       : torch.tensor(m2["arousal_level_raw"],       dtype=torch.long),
            # M3
            "tempo_bpm"               : torch.tensor([m3["tempo_bpm"]],             dtype=torch.float),
            "musical_valence"         : torch.tensor([m3["musical_valence"]],       dtype=torch.float),
            "tonality"                : torch.tensor(m3["tonality"],                dtype=torch.long),
            "harmonic_style"          : torch.tensor(m3["harmonic_style"],          dtype=torch.long),
            "orchestration"           : torch.tensor(m3["orchestration"],           dtype=torch.float),
            "dynamic_shape_m4"        : torch.tensor(m3["dynamic_shape_m4"],        dtype=torch.long),
            "rhythm_style"            : torch.tensor(m3["rhythm_style"],            dtype=torch.long),
            "texture"                 : torch.tensor(m3["texture"],                 dtype=torch.long),
        }


# ─────────────────────────────────────────────────────
#  6. Dataset: Module 2 (full movie sequences)
# ─────────────────────────────────────────────────────

class MovieDataset(Dataset):
    """
    One item = one full movie as a sequence of cached M1 scene vectors.
    """
    def __init__(self, movies, vector_cache: dict, max_scenes=C.M2_MAX_SCENES):
        self.max_scenes = max_scenes
        self.movie_data = []

        for movie_name, scenes in movies:
            vecs    = []
            m2_labs = []
            valid   = True

            for sc in scenes:
                key = f"{movie_name}__scene_{sc.get('scene_id', 0)}"
                if key not in vector_cache:
                    valid = False
                    break
                vecs.append(vector_cache[key])
                m2_labs.append(build_scene_labels_m2(sc))

            if not valid or not vecs:
                continue

            # Also store M3 labels so the E2E loop can supervise Module3.
            # MovieDataset is the only loader used during E2E; without M3 labels
            # here, loss_m3 is always 0 and Module3 never learns in Phase 5.
            m3_labs = [build_scene_labels_m3(sc) for sc in scenes if
                       f"{movie_name}__scene_{sc.get('scene_id', 0)}" in vector_cache]

            self.movie_data.append({
                "movie"    : movie_name,
                "vectors"  : vecs,
                "m2_labels": m2_labs,
                "m3_labels": m3_labs,
                "n_scenes" : len(vecs),
            })

        print(f"[MovieDataset] {len(self.movie_data)} movies loaded.")

    def __len__(self):
        return len(self.movie_data)

    def __getitem__(self, idx):
        item = self.movie_data[idx]
        n    = min(item["n_scenes"], self.max_scenes)
        vecs = item["vectors"][:n]
        labs = item["m2_labels"][:n]
        m3   = item["m3_labels"][:n]

        vec_tensor = torch.tensor(np.stack(vecs, axis=0), dtype=torch.float)
        scene_idx  = torch.arange(n, dtype=torch.long)
        arc_pos    = torch.tensor([l["narrative_arc_position"] for l in labs], dtype=torch.long)
        trans_type = torch.tensor([l["transition_type"]        for l in labs], dtype=torch.long)

        return {
            "vectors"                 : vec_tensor,
            "scene_idx"               : scene_idx,
            "arc_pos"                 : arc_pos,
            "trans_type"              : trans_type,
            "transition_type"         : trans_type,   # alias – fixes compute_loss KeyError
            "narrative_arc_position"  : arc_pos,
            "foreshadowing_type"      : torch.tensor([l["foreshadowing_type"]       for l in labs], dtype=torch.long),
            "emotional_shift_trigger" : torch.tensor([[l["emotional_shift_trigger"]] for l in labs], dtype=torch.float),
            "scene_valence_continuous": torch.tensor([[l["scene_valence_continuous"]]for l in labs], dtype=torch.float),
            "tension_level"           : torch.tensor([[l["tension_level"]]           for l in labs], dtype=torch.float),
            "arousal_level"           : torch.tensor([[l["arousal_level"]]           for l in labs], dtype=torch.float),
            # Ordinal raw (0-based 0–9) for ordinal CE loss
            "tension_level_raw"       : torch.tensor([l["tension_level_raw"]         for l in labs], dtype=torch.long),
            "arousal_level_raw"       : torch.tensor([l["arousal_level_raw"]         for l in labs], dtype=torch.long),
            "padding_mask"            : torch.zeros(n, dtype=torch.bool),
            "n_scenes"                : n,
            # M3 labels — needed by E2E loop (Phase 5) to supervise Module3
            "tempo_bpm"               : torch.tensor([[s["tempo_bpm"]]        for s in m3], dtype=torch.float),
            "musical_valence"         : torch.tensor([[s["musical_valence"]]  for s in m3], dtype=torch.float),
            "tonality"                : torch.tensor([s["tonality"]           for s in m3], dtype=torch.long),
            "harmonic_style"          : torch.tensor([s["harmonic_style"]     for s in m3], dtype=torch.long),
            "orchestration"           : torch.tensor([s["orchestration"]      for s in m3], dtype=torch.float),
            "dynamic_shape_m4"        : torch.tensor([s["dynamic_shape_m4"]   for s in m3], dtype=torch.long),
            "rhythm_style"            : torch.tensor([s["rhythm_style"]       for s in m3], dtype=torch.long),
            "texture"                 : torch.tensor([s["texture"]            for s in m3], dtype=torch.long),
        }


def collate_movie_batch(batch):
    """Pad movie sequences to the same length within a batch."""
    max_n = max(b["n_scenes"] for b in batch)
    dim   = batch[0]["vectors"].shape[1]

    out = defaultdict(list)
    for b in batch:
        n   = b["n_scenes"]
        pad = max_n - n

        out["vectors"].append(
            torch.cat([b["vectors"], torch.zeros(pad, dim)], dim=0))

        for key in ["scene_idx", "arc_pos", "trans_type",
                    "narrative_arc_position", "foreshadowing_type",
                    "tension_level_raw", "arousal_level_raw"]:
            out[key].append(
                torch.cat([b[key], torch.zeros(pad, dtype=torch.long)], dim=0))

        for key in ["emotional_shift_trigger", "scene_valence_continuous",
                    "tension_level", "arousal_level"]:
            out[key].append(
                torch.cat([b[key], torch.zeros(pad, 1)], dim=0))

        # M3 labels — pad with zeros (masked by padding_mask in E2E loss slice)
        for key in ["tempo_bpm", "musical_valence"]:
            if key in b:
                out[key].append(
                    torch.cat([b[key], torch.zeros(pad, 1)], dim=0))
        for key in ["tonality", "harmonic_style", "dynamic_shape_m4",
                    "rhythm_style", "texture"]:
            if key in b:
                out[key].append(
                    torch.cat([b[key], torch.zeros(pad, dtype=torch.long)], dim=0))
        n_orch = len(C.ORCHESTRATION_CLASSES)
        if "orchestration" in b:
            out["orchestration"].append(
                torch.cat([b["orchestration"], torch.zeros(pad, n_orch)], dim=0))

        mask = torch.cat([
            torch.zeros(n,   dtype=torch.bool),
            torch.ones(pad,  dtype=torch.bool),
        ], dim=0)
        out["padding_mask"].append(mask)
        out["n_scenes"].append(n)

    stacked = {k: torch.stack(v, dim=0) for k, v in out.items() if k != "n_scenes"}
    stacked["n_scenes"] = [b["n_scenes"] for b in batch]
    return stacked


# ─────────────────────────────────────────────────────
#  7. Dataset: Module 3 (cached M2 vectors)
# ─────────────────────────────────────────────────────

class CachedSceneDataset(Dataset):
    """
    One item = one scene with its cached M1 + M2 vectors + M3 labels.

    Always returns both vector_m1 and vector_m2 as separate tensors so
    Module3's gated fusion can learn how much to draw from each.
    m1_vector_cache is now required (not optional) — M3 needs both.
    """
    def __init__(self, movies, m2_vector_cache: dict, m1_vector_cache: dict = None):
        self.items = []

        for movie_name, scenes in movies:
            for sc in scenes:
                key = f"{movie_name}__scene_{sc.get('scene_id', 0)}"
                if key not in m2_vector_cache:
                    continue
                entry = {
                    "key"       : key,
                    "vector_m2" : m2_vector_cache[key],
                    "m3_labels" : build_scene_labels_m3(sc),
                    "header"    : sc.get("scene_header", ""),
                    "scene_text": sc.get("scene_text", "")[:200],
                }
                if m1_vector_cache is not None and key in m1_vector_cache:
                    entry["vector_m1"] = m1_vector_cache[key]
                self.items.append(entry)

        print(f"[CachedSceneDataset] {len(self.items)} scenes loaded.")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        m3   = item["m3_labels"]

        vec_m2 = torch.tensor(item["vector_m2"], dtype=torch.float)  # (768,)

        # Always return m1 and m2 separately for gated fusion in Module3.
        # If m1 not available (legacy cache), duplicate m2 as fallback.
        if "vector_m1" in item:
            vec_m1 = torch.tensor(item["vector_m1"], dtype=torch.float)  # (768,)
        else:
            vec_m1 = vec_m2.clone()   # fallback: same vector, gate learns to ignore

        return {
            "vector_m1"       : vec_m1,
            "vector_m2"       : vec_m2,
            # Keep "vector" as m2 for any legacy evaluate_ functions
            "vector"          : vec_m2,
            "tempo_bpm"       : torch.tensor([m3["tempo_bpm"]],       dtype=torch.float),
            "musical_valence" : torch.tensor([m3["musical_valence"]],  dtype=torch.float),
            "tonality"        : torch.tensor(m3["tonality"],           dtype=torch.long),
            "harmonic_style"  : torch.tensor(m3["harmonic_style"],     dtype=torch.long),
            "orchestration"   : torch.tensor(m3["orchestration"],      dtype=torch.float),
            "dynamic_shape_m4": torch.tensor(m3["dynamic_shape_m4"],   dtype=torch.long),
            "rhythm_style"    : torch.tensor(m3["rhythm_style"],       dtype=torch.long),
            "texture"         : torch.tensor(m3["texture"],            dtype=torch.long),
            "header"          : item["header"],
            "scene_text"      : item["scene_text"],
        }


# ─────────────────────────────────────────────────────
#  8. Vector cache save / load
# ─────────────────────────────────────────────────────

def save_vector_cache(cache: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(cache, f)
    print(f"[CACHE] Saved {len(cache)} vectors → {path}")


def load_vector_cache(path: str) -> dict:
    with open(path, "rb") as f:
        cache = pickle.load(f)
    print(f"[CACHE] Loaded {len(cache)} vectors ← {path}")
    return cache


def get_dataloader(dataset, batch_size, shuffle=True, collate_fn=None):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate_fn,
    )
