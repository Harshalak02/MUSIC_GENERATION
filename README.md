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
## All metrics logged automatically. View at:
https://wandb.ai/suyashnpande-iiit-hyderabad/Project_Music_Descriptors_v2

## HuggingFace Repos 

- Module1: `suyashnpande/cinematic-music-descriptor-module1`
- Module2: `suyashnpande/cinematic-music-descriptor-module2`
- Module3: `suyashnpande/cinematic-music-descriptor-module3`
- Full pipeline: `suyashnpande/cinematic-music-descriptor-full`


## Hugging face link of final checkpoint of each model:-
https://huggingface.co/suyashnpandecinematic-music-descriptor-v2-all-checkpoints


## ### Methodology

The system is a three-module cascaded pipeline that processes movie scene text and produces structured cinematic music descriptors.

**Module 1 (Local Scene Encoder)** fine-tunes RoBERTa-base on individual scene descriptions. The backbone is first adapted to the screenplay domain via masked language modelling (MLM) on the script corpus, then trained in a multi-task supervised setting with 10 prediction heads — six classification heads (emotional valence, conflict nature, acoustic space, reality layer, score dynamic shape, scene interaction tone) and four regression heads (pacing intensity, action intensity, scene tension, scene arousal).

**Module 2 (Cross-Scene Context Transformer)** takes the frozen scene embeddings from M1 and processes the entire sequence of scenes in a movie through a 4-layer Transformer encoder (8 heads, FFN dim 2048, up to 250 scenes). This gives the model access to full narrative context. It predicts five cross-scene descriptors: narrative arc position, foreshadowing type, transition type, tension, and arousal. It is first pretrained with a masked-scene objective, then fine-tuned with supervision.

**Module 3 (Music Descriptor Heads)** sits on top of the combined M1+M2 representations and predicts eight music-specific outputs: tempo, musical valence, tonality, harmonic style, orchestration (multi-label, 14 instrument classes), dynamic shape, rhythm style, and texture. Focal loss is used for the orchestration head to handle class imbalance, with label smoothing across all categorical heads.

The full pipeline is trained across six sequential phases, culminating in an end-to-end joint fine-tuning pass over all three modules together.

---

### Best Results (Final Model)
# Model Evaluation Results

The following table summarizes the performance metrics for each feature evaluated in this project.

| Feature | Metric | Score |
| :--- | :--- | :--- |
| **Emotional Valence** | Macro F1 | 0.4881 |
| **Conflict Nature** | Macro F1 | 0.3717 |
| **Acoustic Space** | Macro F1 | 0.6592 |
| **Reality Layer** | Macro F1 | 0.2491 |
| **Score Dynamic Shape** | Macro F1 | 0.3955 |
| **Scene Interaction Tone** | Macro F1 | 0.4569 |
| **Pacing Intensity** | Pearson $r$ | 0.6981 |
| **Action Intensity** | Pearson $r$ | 0.7539 |
| **Scene Tension** | Pearson $r$ | 0.6708 |
| **Scene Arousal** | Pearson $r$ | 0.6727 |
| **Narrative Arc Position** | Macro F1 | 0.4137 |
| **Foreshadowing Type** | Macro F1 | 0.3330 |
| **Transition Type** | Macro F1 | 0.2900 |
| **Tension** | Spearman $\rho$ | 0.5987 |
| **Arousal** | Spearman $\rho$ | 0.6200 |
| **Tonality** | Macro F1 | 0.4492 |
| **Harmonic Style** | Macro F1 | 0.2212 |
| **Dynamic Shape** | Macro F1 | 0.2227 |
| **Rhythm Style** | Macro F1 | 0.3088 |
| **Texture** | Macro F1 | 0.3388 |
| **Tempo (BPM)** | Pearson $r$ | 0.6882 |
| **Musical Valence** | Pearson $r$ | 0.5218 |
| **Orchestration** | Macro F1 | 0.7518 |