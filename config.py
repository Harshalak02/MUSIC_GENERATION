"""
Central configuration for Cinematic Music Descriptor Model.
All hyperparameters, label schemas, paths, and API keys live here.
"""

import os

# ─────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────
DATASET_DIR   = "/kaggle/input/datasets/donbosoc/extended-movie-dataset"
OUTPUT_DIR    = "/kaggle/working/cinematic_music_output"
CACHE_DIR     = "/kaggle/working/cache"
CHECKPOINT_DIR = "/kaggle/working/checkpoints"

# ─────────────────────────────────────────────
#  HUGGING FACE
# ─────────────────────────────────────────────
HF_READ_TOKEN  = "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"
HF_WRITE_TOKEN = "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"
HF_REPO_ID     = "suyashnpande/cinematic-music-descriptor-v2"  # NEW: v2 repos, won't overwrite v1
HF_MODEL_CARD  = True

# ─────────────────────────────────────────────
#  WANDB
# ─────────────────────────────────────────────
WANDB_API_KEY  = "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"
WANDB_ENTITY   = "suyashnpande-iiit-hyderabad"
WANDB_PROJECT  = "Project_Music_Descriptors_v2"   # NEW: won't overwrite v1 runs

# ─────────────────────────────────────────────
#  BASE MODEL
# ─────────────────────────────────────────────
ROBERTA_MODEL  = "roberta-base"
HIDDEN_DIM     = 768
MAX_SEQ_LEN    = 256   # OOM FIX: reduced from 512 (quadratic memory in attention)
DROPOUT        = 0.2

# ─────────────────────────────────────────────────────
#  MEMORY OPTIMISATION FLAGS  (Kaggle T4/P100 ~15 GB)
# ─────────────────────────────────────────────────────
USE_FP16            = True   # mixed-precision training — saves ~40% VRAM
MLM_GRAD_ACCUM      = 4      # effective MLM batch = M1_BATCH_SIZE * MLM_GRAD_ACCUM
FINETUNE_GRAD_ACCUM = 2      # effective finetune batch = M1_BATCH_SIZE * this

# ─────────────────────────────────────────────
#  DATA SPLIT (at movie level)
# ─────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
RANDOM_SEED = 42

# ─────────────────────────────────────────────
#  MODULE 1  –  Local Scene Encoder
# ─────────────────────────────────────────────
M1_LR_PRETRAIN      = 1e-5   # continued MLM on scripts
M1_LR_FINETUNE      = 2e-5   # scene-level multi-task
M1_LR_REGRESSION    = 1e-5   # after adding regression heads
M1_EPOCHS_PRETRAIN  = 3
M1_EPOCHS_FINETUNE  = 15
M1_EPOCHS_REGRESSION= 10
M1_BATCH_SIZE       = 4      # OOM FIX: reduced from 16; use MLM_GRAD_ACCUM=4 for same effective batch
M1_UNFREEZE_TOP_N   = 4      # unfreeze top N roberta layers for MLM step
M1_MLM_PROBABILITY  = 0.15
M1_GRAD_CLIP        = 1.0
M1_WARMUP_RATIO     = 0.1

# ─────────────────────────────────────────────
#  MODULE 2  –  Cross-Scene Context Transformer
# ─────────────────────────────────────────────
M2_N_LAYERS         = 4
M2_N_HEADS          = 8
M2_FFN_DIM          = 2048
M2_MAX_SCENES       = 250    # max scenes per movie
M2_MASK_RATIO       = 0.20   # masked scene prediction
M2_LR_PRETRAIN      = 3e-4
M2_LR_FINETUNE      = 1e-4
M2_EPOCHS_PRETRAIN  = 25
M2_EPOCHS_FINETUNE  = 20
M2_BATCH_SIZE       = 4      # full movies per batch
M2_GRAD_CLIP        = 1.0
M2_WARMUP_RATIO     = 0.1

# ─────────────────────────────────────────────
#  MODULE 3  –  Music Descriptor Heads
# ─────────────────────────────────────────────
M3_LR               = 1e-3
M3_LR_E2E           = 5e-6   # end-to-end final finetune
M3_EPOCHS           = 40
M3_EPOCHS_E2E       = 8
M3_BATCH_SIZE       = 32
M3_GRAD_CLIP        = 1.0
M3_LABEL_SMOOTHING  = 0.1
M3_FOCAL_GAMMA      = 2.0    # focal loss for orchestration head

# Loss weights for Module 3 combined loss
M3_LOSS_WEIGHTS = {
    "tempo_bpm"       : 1.0,
    "musical_valence" : 1.0,
    "tonality"        : 0.5,
    "harmonic_style"  : 0.5,
    "orchestration"   : 1.5,   # higher: multi-label + rare classes
    "dynamic_shape_m4": 0.5,
    "rhythm_style"    : 0.5,
    "texture"         : 0.5,
}

# ─────────────────────────────────────────────
#  LABEL SCHEMAS
# ─────────────────────────────────────────────

# ── Module 1: scene-level classification labels ──
EMOTIONAL_VALENCE_CLASSES = [
    "Positive_Uplifting", "Neutral_Complex",
    "Tension_Action", "Negative_Distressing"
]

EMOTION_TAGS = [
    "Anger", "Joy", "Sadness", "Fear", "Disgust", "Surprise", "Neutral"
]

CONFLICT_NATURE_CLASSES = [
    "Physical_Danger", "Psychological_Tension", "Interpersonal_Conflict",
    "Moral_Dilemma", "Environmental_Threat", "Unknown_Threat"
]

ACOUSTIC_SPACE_CLASSES = [
    "Interior_Small", "Interior_Large", "Outdoor_Natural",
    "Outdoor_Urban", "Vehicle", "Abstract"
]

REALITY_LAYER_CLASSES = [
    "Present", "Memory", "Dream", "Internal", "Distorted"
]

SCORE_DYNAMIC_SHAPE_CLASSES = [
    "Build_Release", "Sustained", "Sudden_Drop", "Flat"
]

SCENE_INTERACTION_TONE_CLASSES = [
    "Conflict", "Bonding", "Expository", "Negotiation", "Reflective"
]

# ── Module 2: cross-scene labels ──
NARRATIVE_ARC_CLASSES = [
    "Setup", "Rising", "Climax", "Falling", "Resolution"
]

FORESHADOWING_CLASSES = [
    "None", "Foreshadow", "Payoff", "Echo"
]

TRANSITION_CLASSES = [
    "attacca", "fade", "segue", "silence", "cut"
]

# ── Module 3: music descriptor labels ──
TONALITY_CLASSES      = ["atonal", "major", "minor"]
HARMONIC_STYLE_CLASSES = [
    "atonal", "chromatic", "cluster", "diatonic",
    "modal", "pentatonic", "whole_tone"
]
ORCHESTRATION_CLASSES = [
    "ambient_pad", "brass", "choir", "electronic", "ethnic",
    "guitar", "harp", "organ", "percussion", "piano",
    "solo_voice", "strings", "synth", "woodwinds"
]
DYNAMIC_SHAPE_M4_CLASSES = [
    "crescendo", "diminuendo", "flat", "subito_forte",
    "subito_piano", "sustained", "swell", "terraced"
]
RHYTHM_STYLE_CLASSES = [
    "drive", "off", "ostinato", "pulse", "rubato", "sparse"
]
TEXTURE_CLASSES = [
    "ambient", "chamber", "full", "hybrid", "solo"
]

# Numeric label ranges (for normalisation)
NUMERIC_LABEL_RANGES = {
    "pacing_intensity"       : (1,  10),
    "action_intensity"       : (0,  10),
    "scene_tension_raw"      : (1,  10),
    "scene_arousal"          : (0.0, 1.0),
    "scene_valence_continuous": (-1.0, 1.0),
    "tension_level"          : (1,  10),
    "arousal_level"          : (1,  10),
    "tempo_bpm"              : (45, 170),
    "musical_valence"        : (-0.93, 0.68),
}

# Which M1 heads to use and their configs
M1_HEADS = {
    # name             : (type,        n_classes / output_dim)
    "emotional_valence" : ("classify",  len(EMOTIONAL_VALENCE_CLASSES)),
    "emotion_tags"      : ("multilabel",len(EMOTION_TAGS)),
    "conflict_nature"   : ("classify",  len(CONFLICT_NATURE_CLASSES)),
    "acoustic_space"    : ("classify",  len(ACOUSTIC_SPACE_CLASSES)),
    "reality_layer"     : ("classify",  len(REALITY_LAYER_CLASSES)),
    "score_dynamic_shape":("classify",  len(SCORE_DYNAMIC_SHAPE_CLASSES)),
    "scene_interaction_tone":("classify",len(SCENE_INTERACTION_TONE_CLASSES)),
    "pacing_intensity"  : ("regress",   1),
    "action_intensity"  : ("regress",   1),
    "scene_tension_raw" : ("regress",   1),
    "scene_arousal"     : ("regress",   1),
}

M2_HEADS = {
    "narrative_arc_position"  : ("classify",  len(NARRATIVE_ARC_CLASSES)),
    "foreshadowing_type"      : ("classify",  len(FORESHADOWING_CLASSES)),
    "transition_type"         : ("classify",  len(TRANSITION_CLASSES)),
    "emotional_shift_trigger" : ("binary",    1),
    "scene_valence_continuous": ("regress",   1),
    "tension_level"           : ("regress",   1),
    "arousal_level"           : ("regress",   1),
}

M3_HEADS = {
    "tempo_bpm"       : ("regress",    1),
    "musical_valence" : ("regress",    1),
    "tonality"        : ("classify",   len(TONALITY_CLASSES)),
    "harmonic_style"  : ("classify",   len(HARMONIC_STYLE_CLASSES)),
    "orchestration"   : ("multilabel", len(ORCHESTRATION_CLASSES)),
    "dynamic_shape_m4": ("classify",   len(DYNAMIC_SHAPE_M4_CLASSES)),
    "rhythm_style"    : ("classify",   len(RHYTHM_STYLE_CLASSES)),
    "texture"         : ("classify",   len(TEXTURE_CLASSES)),
}
