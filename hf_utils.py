"""
hf_utils.py  –  Hugging Face model saving and uploading utilities.

Handles:
  - Saving each module with proper HF-compatible format
  - Generating model card (README.md)
  - Pushing all three modules + config to HF Hub
"""

import os
import json
import torch
from huggingface_hub import HfApi, create_repo, upload_folder
from transformers import RobertaModel, RobertaTokenizer

import config as C


HF_MODULE1_REPO = f"{C.HF_REPO_ID}-module1"
HF_MODULE2_REPO = f"{C.HF_REPO_ID}-module2"
HF_MODULE3_REPO = f"{C.HF_REPO_ID}-module3"
HF_FULL_REPO    = f"{C.HF_REPO_ID}-full"


def _ensure_repo(api: HfApi, repo_id: str):
    try:
        create_repo(repo_id, token=C.HF_WRITE_TOKEN,
                    repo_type="model", exist_ok=True)
        print(f"[HF] Repo ready: https://huggingface.co/{repo_id}")
    except Exception as e:
        print(f"[HF] Repo create note: {e}")


def _write_model_card(save_dir: str, module_name: str, description: str,
                      label_info: dict):
    card = f"""---
language: en
tags:
  - cinematic
  - music-generation
  - movie-scripts
  - multi-task
license: apache-2.0
---

# Cinematic Music Descriptor — {module_name}

{description}

## Label Schema

"""
    for section, labels in label_info.items():
        card += f"### {section}\n"
        for lname, ltype in labels.items():
            card += f"- **{lname}**: {ltype}\n"
        card += "\n"

    card += """
## Training Details

- Base model: `roberta-base`
- Dataset: ~11,000 scenes from 60–80 movies
- Framework: PyTorch + HuggingFace Transformers
- Logging: Weights & Biases

## Usage

```python
import torch
from huggingface_hub import hf_hub_download
import config as C

# Download weights  (repo ID is built from HF_REPO_ID in config.py)
# e.g. "suyashnpande/cinematic-music-descriptor-v2-module3"
repo_id = f"{C.HF_REPO_ID}-module3"
path = hf_hub_download(repo_id=repo_id,
                       filename="module3_final.pt",
                       token=C.HF_READ_TOKEN)
```

## Citation

If you use this model, please cite the project.
"""
    with open(os.path.join(save_dir, "README.md"), "w") as f:
        f.write(card)


def save_and_push_module1(model, tokenizer, phase_name="final"):
    """Save Module1 (RoBERTa backbone + heads) and push to HF."""
    save_dir = os.path.join(C.OUTPUT_DIR, "module1")
    os.makedirs(save_dir, exist_ok=True)

    # Save RoBERTa backbone in HF format (so it's loadable normally)
    model.roberta.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    # Save the full module state dict separately
    torch.save(model.state_dict(),
               os.path.join(save_dir, f"module1_{phase_name}.pt"))

    # Save config
    with open(os.path.join(save_dir, "cinematic_config.json"), "w") as f:
        json.dump({
            "module": "Module1",
            "base_model": C.ROBERTA_MODEL,
            "hidden_dim": C.HIDDEN_DIM,
            "max_seq_len": C.MAX_SEQ_LEN,
            "m1_heads": {k: list(v) for k, v in C.M1_HEADS.items()},
            "emotional_valence_classes": C.EMOTIONAL_VALENCE_CLASSES,
            "emotion_tags": C.EMOTION_TAGS,
            "conflict_nature_classes": C.CONFLICT_NATURE_CLASSES,
            "acoustic_space_classes": C.ACOUSTIC_SPACE_CLASSES,
            "reality_layer_classes": C.REALITY_LAYER_CLASSES,
            "score_dynamic_shape_classes": C.SCORE_DYNAMIC_SHAPE_CLASSES,
            "scene_interaction_tone_classes": C.SCENE_INTERACTION_TONE_CLASSES,
        }, f, indent=2)

    _write_model_card(save_dir, "Module 1 – Local Scene Encoder",
        "RoBERTa-base finetuned to encode individual movie script scenes into "
        "768-dim vectors, with multi-task heads for scene-level cinematic attributes.",
        {
            "Classification": {
                "emotional_valence": "4 classes",
                "conflict_nature": "6 classes",
                "acoustic_space": "6 classes",
                "reality_layer": "5 classes",
            },
            "Regression": {
                "pacing_intensity": "1–10",
                "scene_arousal": "0.0–1.0",
            },
        })

    # Push to HF
    api = HfApi()
    _ensure_repo(api, HF_MODULE1_REPO)
    api.upload_folder(
        folder_path=save_dir,
        repo_id=HF_MODULE1_REPO,
        repo_type="model",
        token=C.HF_WRITE_TOKEN,
    )
    print(f"[HF] Module1 pushed → https://huggingface.co/{HF_MODULE1_REPO}")


def save_and_push_module2(model, phase_name="final"):
    """Save Module2 state dict and push to HF."""
    save_dir = os.path.join(C.OUTPUT_DIR, "module2")
    os.makedirs(save_dir, exist_ok=True)

    torch.save(model.state_dict(),
               os.path.join(save_dir, f"module2_{phase_name}.pt"))

    with open(os.path.join(save_dir, "cinematic_config.json"), "w") as f:
        json.dump({
            "module": "Module2",
            "hidden_dim": C.HIDDEN_DIM,
            "n_layers": C.M2_N_LAYERS,
            "n_heads": C.M2_N_HEADS,
            "ffn_dim": C.M2_FFN_DIM,
            "max_scenes": C.M2_MAX_SCENES,
            "narrative_arc_classes": C.NARRATIVE_ARC_CLASSES,
            "foreshadowing_classes": C.FORESHADOWING_CLASSES,
            "transition_classes": C.TRANSITION_CLASSES,
            "m2_heads": {k: list(v) for k, v in C.M2_HEADS.items()},
        }, f, indent=2)

    _write_model_card(save_dir, "Module 2 – Cross-Scene Context Transformer",
        "4-layer transformer trained from scratch over sequences of Module1 scene "
        "vectors. Learns narrative arc, pacing flow, and scene-to-scene transitions.",
        {
            "Classification": {
                "narrative_arc_position": "5 classes (Setup/Rising/Climax/Falling/Resolution)",
                "foreshadowing_type": "4 classes",
                "transition_type": "5 classes",
            },
            "Regression": {
                "scene_valence_continuous": "-1.0 to 1.0",
                "tension_level": "1–10",
                "arousal_level": "1–10",
            },
        })

    api = HfApi()
    _ensure_repo(api, HF_MODULE2_REPO)
    api.upload_folder(
        folder_path=save_dir,
        repo_id=HF_MODULE2_REPO,
        repo_type="model",
        token=C.HF_WRITE_TOKEN,
    )
    print(f"[HF] Module2 pushed → https://huggingface.co/{HF_MODULE2_REPO}")


def save_and_push_module3(model, phase_name="final"):
    """Save Module3 state dict and push to HF."""
    save_dir = os.path.join(C.OUTPUT_DIR, "module3")
    os.makedirs(save_dir, exist_ok=True)

    torch.save(model.state_dict(),
               os.path.join(save_dir, f"module3_{phase_name}.pt"))

    with open(os.path.join(save_dir, "cinematic_config.json"), "w") as f:
        json.dump({
            "module": "Module3",
            "in_dim": C.HIDDEN_DIM,
            "tonality_classes": C.TONALITY_CLASSES,
            "harmonic_style_classes": C.HARMONIC_STYLE_CLASSES,
            "orchestration_classes": C.ORCHESTRATION_CLASSES,
            "dynamic_shape_m4_classes": C.DYNAMIC_SHAPE_M4_CLASSES,
            "rhythm_style_classes": C.RHYTHM_STYLE_CLASSES,
            "texture_classes": C.TEXTURE_CLASSES,
            "numeric_ranges": C.NUMERIC_LABEL_RANGES,
        }, f, indent=2)

    _write_model_card(save_dir, "Module 3 – Music Descriptor Heads",
        "Multi-head MLP that takes Module2 context vectors and predicts all "
        "music descriptors for a scene: tempo, tonality, orchestration, etc.",
        {
            "Regression": {
                "tempo_bpm": "45–170 BPM",
                "musical_valence": "-0.93 to 0.68",
            },
            "Classification": {
                "tonality": str(C.TONALITY_CLASSES),
                "harmonic_style": str(C.HARMONIC_STYLE_CLASSES),
                "dynamic_shape_m4": str(C.DYNAMIC_SHAPE_M4_CLASSES),
                "rhythm_style": str(C.RHYTHM_STYLE_CLASSES),
                "texture": str(C.TEXTURE_CLASSES),
            },
            "Multi-label": {
                "orchestration": str(C.ORCHESTRATION_CLASSES),
            },
        })

    api = HfApi()
    _ensure_repo(api, HF_MODULE3_REPO)
    api.upload_folder(
        folder_path=save_dir,
        repo_id=HF_MODULE3_REPO,
        repo_type="model",
        token=C.HF_WRITE_TOKEN,
    )
    print(f"[HF] Module3 pushed → https://huggingface.co/{HF_MODULE3_REPO}")


def push_full_pipeline(m1, m2, m3, tokenizer):
    """Push all three modules together in one repo."""
    save_dir = os.path.join(C.OUTPUT_DIR, "full_pipeline")
    os.makedirs(save_dir, exist_ok=True)

    m1.roberta.save_pretrained(os.path.join(save_dir, "roberta_backbone"))
    tokenizer.save_pretrained(os.path.join(save_dir, "roberta_backbone"))
    torch.save(m1.state_dict(), os.path.join(save_dir, "module1_full.pt"))
    torch.save(m2.state_dict(), os.path.join(save_dir, "module2_full.pt"))
    torch.save(m3.state_dict(), os.path.join(save_dir, "module3_full.pt"))

    with open(os.path.join(save_dir, "pipeline_config.json"), "w") as f:
        json.dump({
            "modules": ["module1", "module2", "module3"],
            "base_model": C.ROBERTA_MODEL,
            "hidden_dim": C.HIDDEN_DIM,
            "all_music_labels": {
                "tempo_bpm": "regression",
                "musical_valence": "regression",
                "tonality": C.TONALITY_CLASSES,
                "harmonic_style": C.HARMONIC_STYLE_CLASSES,
                "orchestration": C.ORCHESTRATION_CLASSES,
                "dynamic_shape_m4": C.DYNAMIC_SHAPE_M4_CLASSES,
                "rhythm_style": C.RHYTHM_STYLE_CLASSES,
                "texture": C.TEXTURE_CLASSES,
            }
        }, f, indent=2)

    api = HfApi()
    _ensure_repo(api, HF_FULL_REPO)
    api.upload_folder(
        folder_path=save_dir,
        repo_id=HF_FULL_REPO,
        repo_type="model",
        token=C.HF_WRITE_TOKEN,
    )
    print(f"[HF] Full pipeline pushed → https://huggingface.co/{HF_FULL_REPO}")


# ─────────────────────────────────────────────────────────────────────────────
#  PER-EPOCH PUSH HELPERS  (pass these as hf_push_fn= in trainer.train())
# ─────────────────────────────────────────────────────────────────────────────

def make_m1_push_fn(tokenizer):
    """
    Returns a callable suitable for M1Trainer.train(hf_push_fn=...).

    Usage in train.py:
        m1_trainer.train(..., hf_push_fn=hf_utils.make_m1_push_fn(tokenizer),
                              hf_push_every=2)
    """
    def _push(model, phase_name, epoch_num):
        save_and_push_module1(model, tokenizer,
                              phase_name=f"{phase_name}_epoch{epoch_num:02d}")
    return _push


def make_m2_push_fn():
    """
    Returns a callable suitable for Module2Trainer.train(hf_push_fn=...).

    Usage in train.py:
        m2_trainer.train(..., hf_push_fn=hf_utils.make_m2_push_fn(),
                              hf_push_every=2)
    """
    def _push(model, phase_name, epoch_num):
        save_and_push_module2(model,
                              phase_name=f"{phase_name}_epoch{epoch_num:02d}")
    return _push


def make_m3_push_fn():
    """
    Returns a callable suitable for Module3Trainer.train(hf_push_fn=...).

    Usage in train.py:
        m3_trainer.train(..., hf_push_fn=hf_utils.make_m3_push_fn(),
                              hf_push_every=2)
    """
    def _push(model, phase_name, epoch_num):
        save_and_push_module3(model,
                              phase_name=f"{phase_name}_epoch{epoch_num:02d}")
    return _push


def load_m2_checkpoint(model, checkpoint_path, device="cpu"):
    """
    Load a per-epoch checkpoint saved by Module2Trainer and return the
    next epoch index to resume from.

    Usage:
        start_epoch = hf_utils.load_m2_checkpoint(module2, ckpt_path, device)
        m2_trainer.train(..., start_epoch=start_epoch)
    """
    ckpt = torch.load(checkpoint_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
        start = ckpt.get("epoch", 0)
        print(f"[RESUME] Loaded '{ckpt.get('phase_name', '?')}' "
              f"epoch {start}  val_loss={ckpt.get('val_loss', '?'):.4f}  "
              f"→ resuming from epoch {start + 1}")
        return start          # trainer will do range(start, total_epochs)
    else:
        # Legacy: bare state_dict — just load weights, start from 0
        model.load_state_dict(ckpt)
        print(f"[RESUME] Loaded bare state_dict from {checkpoint_path}")
        return 0


def load_m1_checkpoint(model, checkpoint_path, device="cpu"):
    """Same as load_m2_checkpoint but for Module1."""
    return load_m2_checkpoint(model, checkpoint_path, device)
