# Cinematic Music Descriptor — Training Code

## Files

| File | Purpose |
|------|---------|
| `config.py` | All hyperparameters, label schemas, API keys |
| `data_utils.py` | Dataset classes, label encoding, vector caching |
| `models.py` | Module1 (RoBERTa), Module2 (cross-scene), Module3 (music heads) |
| `trainer.py` | Training loops, WandB logging, evaluation metrics |
| `hf_utils.py` | HuggingFace push utilities |
| `train.py` | Master script — runs all 6 phases |

## Kaggle Setup

### Option A: Upload as a dataset (recommended)

1. Zip all `.py` files
2. Create a new Kaggle Dataset named `cinematic-music-src`
3. Upload the zip
4. In your notebook, add the dataset and the `extended-movie-dataset`
5. In a notebook cell:

```python
import subprocess, sys, shutil, os

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
    "transformers==4.40.0", "huggingface_hub==0.22.2",
    "wandb==0.16.6", "scikit-learn", "scipy"])

WORK = "/kaggle/working/src"
os.makedirs(WORK, exist_ok=True)
for f in os.listdir("/kaggle/input/cinematic-music-src"):
    if f.endswith(".py"):
        shutil.copy(f"/kaggle/input/cinematic-music-src/{f}", f"{WORK}/{f}")

sys.path.insert(0, WORK)
exec(open(f"{WORK}/train.py").read())
```

### Option B: Paste directly

Paste each `.py` file into its own Kaggle notebook cell with `%%writefile /kaggle/working/src/<name>.py` at the top, then run `train.py` last.

## Resume from checkpoint

In `train.py`, set skip flags:

```python
SKIP_PHASE2_MLM  = True   # already done
SKIP_PHASE2_TUNE = True   # already done
SKIP_M1_CACHE    = True   # already cached
# ... etc
```

## WandB Tracking

All metrics logged automatically. View at:
https://wandb.ai/suyashnpande-iiit-hyderabad/Project_Music_Descriptors

## HuggingFace Repos (created automatically)

- Module1: `suyashnpande/cinematic-music-descriptor-module1`
- Module2: `suyashnpande/cinematic-music-descriptor-module2`
- Module3: `suyashnpande/cinematic-music-descriptor-module3`
- Full pipeline: `suyashnpande/cinematic-music-descriptor-full`

## Expected Training Time (Kaggle P100/T4)

| Phase | Time |
|-------|------|
| Module1 MLM (3 epochs) | ~1.5h |
| Module1 finetune (15+10 epochs) | ~3h |
| M1 vector caching | ~20min |
| Module2 pretrain (25 epochs) | ~1h |
| Module2 finetune (20 epochs) | ~45min |
| M2 vector caching | ~15min |
| Module3 (40 epochs) | ~1h |
| E2E finetune (8 epochs) | ~1.5h |
| **Total** | **~10h** |

Use two Kaggle sessions if needed (use skip flags to resume).
