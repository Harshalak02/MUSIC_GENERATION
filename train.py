"""
train.py  –  Master training script. Run this on Kaggle.

Execution order:
  Phase 1  : Load data, split movies, compute class weights, baselines
  Phase 2a : Module1 – continued MLM (domain adaptation)
  Phase 2b : Module1 – multi-task classification finetune
  Phase 2c : Module1 – regression head training
  Phase 3a : Module2 – masked sequence pretraining
  Phase 3b : Module2 – cross-scene finetune
  Phase 4  : Module3 – music descriptor head training
  Phase 5  : End-to-end joint finetuning
  Phase 6  : Final evaluation + Hugging Face push

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  CONTROL PANEL  –  edit these flags before running
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

# ── Which phases to RUN (False = skip and load checkpoint instead) ──────────
RUN_M1_MLM      = False   # Phase 2a  – continued MLM          ✓ done
RUN_M1_FINETUNE = False   # Phase 2b  – classification heads    ✓ done
RUN_M1_REGRESS  = False   # Phase 2c  – regression heads        ✓ done
RUN_M2_PRETRAIN = False   # Phase 3a  – masked sequence pretrain ✓ done
RUN_M2_FINETUNE = False   # Phase 3b  – cross-scene finetune    ✓ done
RUN_M3          = True    # Phase 4   – music descriptor heads  ← resume here
RUN_E2E         = True    # Phase 5   – end-to-end joint finetune

# ── HF / eval schedule ──────────────────────────────────────────────────────
HF_PUSH_EVERY_PHASE = True   # push to HF after each phase completes
EVAL_AFTER_PHASE    = True   # run test-set eval after each module finishes
HF_PUSH_EVERY_EPOCH = 2      # also push mid-training every N epochs (0 = off)

"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  RESUME EXAMPLE  (completed 2a, starting from 2b):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  RUN_M1_MLM      = False   # already done
  RUN_M1_FINETUNE = True    # ← picks up here; loads MLM ckpt automatically
  RUN_M1_REGRESS  = True
  RUN_M2_PRETRAIN = True
  RUN_M2_FINETUNE = True
  RUN_M3          = True
  RUN_E2E         = True

  When a phase is False the script tries the local checkpoint first,
  then falls back to downloading from HF — so you always have the right
  weights before the next phase starts.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import os
import sys
import time
import random
import gc
import numpy as np
import torch
from torch.cuda.amp import autocast, GradScaler
from transformers import RobertaTokenizer, DataCollatorForLanguageModeling
from torch.optim import AdamW as AdamWTorch

# OOM FIX: reduce allocator fragmentation
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import config as C
import data_utils as D
import models as M
import trainer as T
import hf_utils as HF


# ─────────────────────────────────────────────────────
#  Reproducibility
# ─────────────────────────────────────────────────────
random.seed(C.RANDOM_SEED)
np.random.seed(C.RANDOM_SEED)
torch.manual_seed(C.RANDOM_SEED)
torch.cuda.manual_seed_all(C.RANDOM_SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n{'='*60}")
print(f"  Cinematic Music Descriptor Training")
print(f"  Device : {device}")
if torch.cuda.is_available():
    print(f"  GPU    : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
print(f"{'='*60}\n")
print(f"  Run schedule:")
print(f"    2a MLM      : {'RUN' if RUN_M1_MLM      else 'SKIP (load ckpt)'}")
print(f"    2b Finetune : {'RUN' if RUN_M1_FINETUNE else 'SKIP (load ckpt)'}")
print(f"    2c Regress  : {'RUN' if RUN_M1_REGRESS  else 'SKIP (load ckpt)'}")
print(f"    3a M2 Pre   : {'RUN' if RUN_M2_PRETRAIN else 'SKIP (load ckpt)'}")
print(f"    3b M2 Fine  : {'RUN' if RUN_M2_FINETUNE else 'SKIP (load ckpt)'}")
print(f"    4  M3       : {'RUN' if RUN_M3          else 'SKIP (load ckpt)'}")
print(f"    5  E2E      : {'RUN' if RUN_E2E         else 'SKIP'}")
print(f"  HF push every phase : {HF_PUSH_EVERY_PHASE}")
print(f"  HF push every epoch : {HF_PUSH_EVERY_EPOCH} (0=off)")
print(f"  Eval after phase    : {EVAL_AFTER_PHASE}")
print()

os.makedirs(C.OUTPUT_DIR,     exist_ok=True)
os.makedirs(C.CACHE_DIR,      exist_ok=True)
os.makedirs(C.CHECKPOINT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────
#  Checkpoint loading helper
#  Local first → HF fallback.  Never silently uses random weights.
# ─────────────────────────────────────────────────────

def _load_checkpoint(model, local_path, hf_repo, hf_filename, device):
    """
    Load weights into `model`.
    1. Tries `local_path`.
    2. Falls back to hf_hub_download(hf_repo, hf_filename).
    Raises RuntimeError if neither source exists, so training never
    accidentally continues from a random-init model.
    """
    if os.path.exists(local_path):
        sd = torch.load(local_path, map_location=device)
        if isinstance(sd, dict) and "model_state_dict" in sd:
            sd = sd["model_state_dict"]
        model.load_state_dict(sd)
        print(f"  [CKPT] Loaded local: {local_path}")
        return

    print(f"  [CKPT] {local_path} not found — downloading from HF "
          f"({hf_repo}/{hf_filename})…")
    try:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(
            repo_id=hf_repo,
            filename=hf_filename,
            token=C.HF_READ_TOKEN,
        )
        sd = torch.load(path, map_location=device)
        if isinstance(sd, dict) and "model_state_dict" in sd:
            sd = sd["model_state_dict"]
        model.load_state_dict(sd)
        print(f"  [CKPT] Loaded from HF: {hf_repo}/{hf_filename}")
    except Exception as e:
        raise RuntimeError(
            f"Cannot load checkpoint for skipped phase.\n"
            f"  local : {local_path} (missing)\n"
            f"  HF    : {hf_repo}/{hf_filename}\n"
            f"  error : {e}\n"
            f"Either run the phase first, or push the checkpoint to HF."
        )


def _try_hf_push(fn, *args, label="", **kwargs):
    """Wrapper that catches HF push errors so training never aborts."""
    try:
        fn(*args, **kwargs)
        print(f"  [HF] ✓ {label} pushed.")
    except Exception as e:
        print(f"  [HF] Push failed ({label}) — non-fatal: {e}")


# ─────────────────────────────────────────────────────
#  PHASE 1  :  Load data + class weights + baselines
# ─────────────────────────────────────────────────────
print("\n" + "="*60)
print("  PHASE 1 : Loading dataset")
print("="*60)

movies                 = D.load_all_movies(C.DATASET_DIR)
train_m, val_m, test_m = D.split_movies(movies)

tokenizer = RobertaTokenizer.from_pretrained(
    C.ROBERTA_MODEL, token=C.HF_READ_TOKEN)

class_weights = D.compute_all_class_weights(train_m)
baselines     = D.compute_baselines(train_m, val_m)

train_scene_ds = D.SceneDataset(train_m, tokenizer)
val_scene_ds   = D.SceneDataset(val_m,   tokenizer)
test_scene_ds  = D.SceneDataset(test_m,  tokenizer)

train_loader = D.get_dataloader(train_scene_ds, C.M1_BATCH_SIZE, shuffle=True)
val_loader   = D.get_dataloader(val_scene_ds,   C.M1_BATCH_SIZE, shuffle=False)

print(f"\n[PHASE1] Train scenes : {len(train_scene_ds)}")
print(f"[PHASE1] Val scenes   : {len(val_scene_ds)}")
print(f"[PHASE1] Test scenes  : {len(test_scene_ds)}")


# ─────────────────────────────────────────────────────
#  PHASE 2  :  Module 1
# ─────────────────────────────────────────────────────
print("\n" + "="*60)
print("  PHASE 2 : Module 1 – Local Scene Encoder")
print("="*60)

module1 = M.Module1()

run_m1 = T.init_wandb("module1_training", {
    "lr_pretrain":     C.M1_LR_PRETRAIN,
    "lr_finetune":     C.M1_LR_FINETUNE,
    "epochs_pretrain": C.M1_EPOCHS_PRETRAIN,
    "epochs_finetune": C.M1_EPOCHS_FINETUNE,
    "batch_size":      C.M1_BATCH_SIZE,
})
T.log_baselines(run_m1, baselines)

m1_trainer = T.Module1Trainer(
    module1, train_loader, val_loader, device,
    class_weights=class_weights)

# ── 2a: Continued MLM ───────────────────────────────────────────────────────
if RUN_M1_MLM:
    print("\n[PHASE2a] Continued MLM on script texts…")
    module1.freeze_backbone(n_unfreeze_top=C.M1_UNFREEZE_TOP_N)

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=True,
        mlm_probability=C.M1_MLM_PROBABILITY)

    from torch.utils.data import DataLoader as TorchDL

    class TextOnlyDataset(torch.utils.data.Dataset):
        def __init__(self, scene_ds):
            self.enc_list = [
                {"input_ids":      item["input_ids"],
                 "attention_mask": item["attention_mask"]}
                for item in scene_ds]
        def __len__(self): return len(self.enc_list)
        def __getitem__(self, idx): return self.enc_list[idx]

    mlm_ds     = TextOnlyDataset(train_scene_ds)
    mlm_loader = TorchDL(mlm_ds, batch_size=C.M1_BATCH_SIZE,
                         shuffle=True, collate_fn=data_collator, num_workers=0)

    mlm_optimizer = AdamWTorch(
        filter(lambda p: p.requires_grad, module1.parameters()),
        lr=C.M1_LR_PRETRAIN, weight_decay=1e-2)
    mlm_scaler = GradScaler(enabled=C.USE_FP16)
    grad_accum = C.MLM_GRAD_ACCUM

    from transformers import RobertaForMaskedLM
    # OOM FIX: keep module1 classification heads on CPU during MLM phase.
    # Only the MLM model (backbone shared via reference + LM head) goes to GPU.
    # This avoids having both the LM head AND all M1 classification heads on
    # GPU simultaneously, saving ~300 MB VRAM at peak.
    module1.cpu()
    gc.collect(); torch.cuda.empty_cache()
    module1._mlm_model = RobertaForMaskedLM.from_pretrained(
        C.ROBERTA_MODEL, token=C.HF_READ_TOKEN)
    module1._mlm_model.roberta = module1.roberta   # shared backbone reference
    module1._mlm_model.to(device)
    # Move only the shared backbone (already referenced by _mlm_model) to GPU;
    # the rest of module1's heads stay on CPU.
    module1.roberta.to(device)

    for epoch in range(C.M1_EPOCHS_PRETRAIN):
        module1.train()
        total = 0.0
        mlm_optimizer.zero_grad()
        pending_grads = False

        for step, batch in enumerate(mlm_loader):
            ids  = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labs = batch["labels"].to(device)

            with autocast(enabled=C.USE_FP16):
                mlm_out = module1._mlm_model(
                    input_ids=ids, attention_mask=mask, labels=labs)
                loss = mlm_out.loss / grad_accum

            mlm_scaler.scale(loss).backward()
            pending_grads = True

            if (step + 1) % grad_accum == 0:
                mlm_scaler.unscale_(mlm_optimizer)
                torch.nn.utils.clip_grad_norm_(module1.parameters(), 1.0)
                mlm_scaler.step(mlm_optimizer)
                mlm_scaler.update()
                mlm_optimizer.zero_grad()
                pending_grads = False

            total += loss.item() * grad_accum
            if (step + 1) % 100 == 0:
                print(f"  [MLM] Epoch {epoch+1} step {step+1}  "
                      f"loss={total/(step+1):.4f}")
                run_m1.log({"m1/mlm/loss": loss.item() * grad_accum})

        if pending_grads:
            mlm_scaler.unscale_(mlm_optimizer)
            torch.nn.utils.clip_grad_norm_(module1.parameters(), 1.0)
            mlm_scaler.step(mlm_optimizer)
            mlm_scaler.update()
            mlm_optimizer.zero_grad()

        print(f"[MLM] Epoch {epoch+1}/{C.M1_EPOCHS_PRETRAIN}  "
              f"avg_loss={total/len(mlm_loader):.4f}")

    del module1._mlm_model
    gc.collect(); torch.cuda.empty_cache()

    torch.save(module1.state_dict(),
               os.path.join(C.CHECKPOINT_DIR, "m1_after_mlm.pt"))
    print("[PHASE2a] MLM done. Checkpoint saved.")

    if HF_PUSH_EVERY_PHASE:
        print("[PHASE2a] Pushing to HF…")
        _try_hf_push(HF.save_and_push_module1, module1, tokenizer,
                     phase_name="mlm_final", label="Phase2a MLM")

    gc.collect(); torch.cuda.empty_cache()
else:
    print("[PHASE2a] Skipping MLM — loading checkpoint.")
    _load_checkpoint(
        module1,
        local_path=os.path.join(C.CHECKPOINT_DIR, "m1_after_mlm.pt"),
        hf_repo=HF.HF_MODULE1_REPO,
        hf_filename="module1_mlm_final.pt",
        device=device,
    )

# ── 2b: Classification finetune ─────────────────────────────────────────────
if RUN_M1_FINETUNE:
    print("\n[PHASE2b] Multi-task scene-level finetuning (classification heads)…")
    module1.unfreeze_all()
    m1_trainer.train(
        epochs=C.M1_EPOCHS_FINETUNE, lr=C.M1_LR_FINETUNE,
        phase_name="finetune", run=run_m1,
        hf_push_fn=(HF.make_m1_push_fn(tokenizer)
                    if HF_PUSH_EVERY_EPOCH > 0 else None),
        hf_push_every=max(1, HF_PUSH_EVERY_EPOCH),
    )

    if HF_PUSH_EVERY_PHASE:
        print("[PHASE2b] Pushing to HF…")
        _try_hf_push(HF.save_and_push_module1, module1, tokenizer,
                     phase_name="finetune_final", label="Phase2b finetune")
else:
    print("[PHASE2b] Skipping M1 classification finetune — loading checkpoint.")
    _load_checkpoint(
        module1,
        local_path=os.path.join(C.CHECKPOINT_DIR, "m1_finetune_best.pt"),
        hf_repo=HF.HF_MODULE1_REPO,
        hf_filename="module1_finetune_final.pt",
        device=device,
    )

# ── 2c: Regression heads ────────────────────────────────────────────────────
if RUN_M1_REGRESS:
    print("\n[PHASE2c] Continued training with regression heads…")
    m1_trainer.train(
        epochs=C.M1_EPOCHS_REGRESSION, lr=C.M1_LR_REGRESSION,
        phase_name="regression", run=run_m1,
        hf_push_fn=(HF.make_m1_push_fn(tokenizer)
                    if HF_PUSH_EVERY_EPOCH > 0 else None),
        hf_push_every=max(1, HF_PUSH_EVERY_EPOCH),
    )

    if HF_PUSH_EVERY_PHASE:
        print("[PHASE2c] Pushing to HF…")
        _try_hf_push(HF.save_and_push_module1, module1, tokenizer,
                     phase_name="regression_final", label="Phase2c regression")

    if EVAL_AFTER_PHASE:
        print("\n[EVAL] Module1 test-set evaluation…")
        test_loader_m1 = D.get_dataloader(test_scene_ds, C.M1_BATCH_SIZE, shuffle=False)
        m1_test = T.evaluate_m1(module1, test_loader_m1, device,
                                 class_weights=class_weights)
        print("  Module1 test metrics:")
        for k, v in sorted(m1_test.items()):
            print(f"    {k:45s} = {v:.4f}")
        run_m1.log({f"test_m1/{k}": v for k, v in m1_test.items()})
else:
    print("[PHASE2c] Skipping M1 regression — loading checkpoint.")
    _load_checkpoint(
        module1,
        local_path=os.path.join(C.CHECKPOINT_DIR, "m1_regression_best.pt"),
        hf_repo=HF.HF_MODULE1_REPO,
        hf_filename="module1_regression_final.pt",
        device=device,
    )

run_m1.finish()

# ── OOM FIX: Move Module1 to CPU after its training is done ─────────────────
# This frees ~1.5 GB GPU VRAM before M2 training starts.
module1.cpu()
gc.collect()
torch.cuda.empty_cache()
print("[OOM] Module1 moved to CPU. GPU cache cleared.")

# ── Cache Module1 scene vectors ─────────────────────────────────────────────
M1_CACHE_PATH = os.path.join(C.CACHE_DIR, "m1_scene_vectors.pkl")
if not os.path.exists(M1_CACHE_PATH):
    print("\n[CACHE] Extracting Module1 scene vectors for all splits…")
    # Temporarily move back to GPU for fast inference (~10x vs CPU),
    # then return to CPU so M2 training has full VRAM.
    module1.to(device)
    module1.eval()
    m1_cache = {}
    for split_name, split_movies in [("train", train_m), ("val", val_m),
                                      ("test",  test_m)]:
        split_ds = D.SceneDataset(split_movies, tokenizer)
        ldr      = D.get_dataloader(split_ds, batch_size=32, shuffle=False)
        item_idx = 0
        with torch.no_grad():
            for batch in ldr:
                ids  = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                vecs = module1.get_scene_vector(ids, mask)
                for bi in range(vecs.shape[0]):
                    gi  = split_ds.items[item_idx]
                    key = f"{gi['movie']}__scene_{gi['scene_id']}"
                    m1_cache[key] = vecs[bi].cpu().numpy()
                    item_idx += 1
        print(f"  [{split_name}] {item_idx} vectors extracted")
    D.save_vector_cache(m1_cache, M1_CACHE_PATH)
    # Move Module1 back to CPU now that caching is done — free VRAM for M2.
    module1.cpu()
    gc.collect()
    torch.cuda.empty_cache()
    print("[OOM] Module1 returned to CPU after caching. GPU cache cleared.")
else:
    print("[CACHE] Loading existing M1 cache…")
    m1_cache = D.load_vector_cache(M1_CACHE_PATH)


# ─────────────────────────────────────────────────────
#  PHASE 3  :  Module 2
# ─────────────────────────────────────────────────────
print("\n" + "="*60)
print("  PHASE 3 : Module 2 – Cross-Scene Context Transformer")
print("="*60)

module2 = M.Module2()

train_movie_ds  = D.MovieDataset(train_m, m1_cache)
val_movie_ds    = D.MovieDataset(val_m,   m1_cache)

train_movie_ldr = D.get_dataloader(
    train_movie_ds, C.M2_BATCH_SIZE, shuffle=True,
    collate_fn=D.collate_movie_batch)
val_movie_ldr   = D.get_dataloader(
    val_movie_ds, C.M2_BATCH_SIZE, shuffle=False,
    collate_fn=D.collate_movie_batch)

run_m2 = T.init_wandb("module2_training", {
    "m2_layers":       C.M2_N_LAYERS,
    "m2_heads":        C.M2_N_HEADS,
    "lr_pretrain":     C.M2_LR_PRETRAIN,
    "lr_finetune":     C.M2_LR_FINETUNE,
    "epochs_pretrain": C.M2_EPOCHS_PRETRAIN,
    "mask_ratio":      C.M2_MASK_RATIO,
    "ordinal_loss":    True,
})
T.log_baselines(run_m2, baselines)

m2_trainer = T.Module2Trainer(
    module2, train_movie_ldr, val_movie_ldr, device,
    class_weights=class_weights)

# ── 3a: Masked sequence pretraining ─────────────────────────────────────────
if RUN_M2_PRETRAIN:
    print("\n[PHASE3a] Module2 pretraining (masked scene prediction + arc/shift)…")
    m2_trainer.train(
        epochs=C.M2_EPOCHS_PRETRAIN, lr=C.M2_LR_PRETRAIN,
        phase_name="pretrain", run=run_m2, use_masking=True,
        hf_push_fn=HF.make_m2_push_fn() if HF_PUSH_EVERY_EPOCH > 0 else None,
        hf_push_every=max(1, HF_PUSH_EVERY_EPOCH),
    )

    if HF_PUSH_EVERY_PHASE:
        print("[PHASE3a] Pushing to HF…")
        _try_hf_push(HF.save_and_push_module2, module2,
                     phase_name="pretrain_final", label="Phase3a M2 pretrain")
else:
    print("[PHASE3a] Skipping M2 pretraining — loading checkpoint.")
    _load_checkpoint(
        module2,
        local_path=os.path.join(C.CHECKPOINT_DIR, "m2_pretrain_best.pt"),
        hf_repo=HF.HF_MODULE2_REPO,
        hf_filename="module2_pretrain_final.pt",
        device=device,
    )

# ── 3b: Cross-scene finetune ─────────────────────────────────────────────────
if RUN_M2_FINETUNE:
    print("\n[PHASE3b] Module2 finetuning (cross-scene labels, ordinal heads)…")
    m2_trainer.train(
        epochs=C.M2_EPOCHS_FINETUNE, lr=C.M2_LR_FINETUNE,
        phase_name="finetune", run=run_m2, use_masking=False,
        hf_push_fn=HF.make_m2_push_fn() if HF_PUSH_EVERY_EPOCH > 0 else None,
        hf_push_every=max(1, HF_PUSH_EVERY_EPOCH),
    )

    if HF_PUSH_EVERY_PHASE:
        print("[PHASE3b] Pushing to HF…")
        _try_hf_push(HF.save_and_push_module2, module2,
                     phase_name="finetune_final", label="Phase3b M2 finetune")

    if EVAL_AFTER_PHASE:
        print("\n[EVAL] Module2 test-set evaluation…")
        test_movie_ds  = D.MovieDataset(test_m, m1_cache)
        test_movie_ldr = D.get_dataloader(
            test_movie_ds, C.M2_BATCH_SIZE, shuffle=False,
            collate_fn=D.collate_movie_batch)
        m2_test = T.evaluate_m2_ordinal(module2, test_movie_ldr, device,
                                         class_weights=class_weights)
        print("  Module2 test metrics:")
        for k, v in sorted(m2_test.items()):
            print(f"    {k:45s} = {v:.4f}")
        run_m2.log({f"test_m2/{k}": v for k, v in m2_test.items()})
else:
    print("[PHASE3b] Skipping M2 finetune — loading checkpoint.")
    _load_checkpoint(
        module2,
        local_path=os.path.join(C.CHECKPOINT_DIR, "m2_finetune_best.pt"),
        hf_repo=HF.HF_MODULE2_REPO,
        hf_filename="module2_finetune_final.pt",
        device=device,
    )

run_m2.finish()

# ── OOM FIX: Move Module2 to CPU after its training ──────────────────────────
module2.cpu()
gc.collect()
torch.cuda.empty_cache()
print("[OOM] Module2 moved to CPU. GPU cache cleared.")

# ── Cache Module2 context vectors ───────────────────────────────────────────
M2_CACHE_PATH = os.path.join(C.CACHE_DIR, "m2_context_vectors.pkl")
if not os.path.exists(M2_CACHE_PATH):
    print("\n[CACHE] Extracting Module2 context vectors…")
    module2.to(device)   # OOM FIX: bring back to GPU for inference
    module2.eval()
    m2_cache = {}
    for split_name, split_movies_list in [("train", train_m),
                                           ("val",   val_m),
                                           ("test",  test_m)]:
        movie_ds = D.MovieDataset(split_movies_list, m1_cache)
        ldr      = D.get_dataloader(
            movie_ds, batch_size=1, shuffle=False,
            collate_fn=D.collate_movie_batch)
        count = 0
        with torch.no_grad():
            for bi, batch in enumerate(ldr):
                b   = {k: v.to(device) if torch.is_tensor(v) else v
                       for k, v in batch.items()}
                out = module2(
                    b["vectors"], b["scene_idx"], b["arc_pos"],
                    b["trans_type"], padding_mask=b["padding_mask"])
                ctx    = out["context_vectors"].squeeze(0)
                n      = b["n_scenes"][0]
                ctx_np = ctx[:n].cpu().numpy()
                movie_name, movie_scenes = split_movies_list[bi]
                for si, sc in enumerate(movie_scenes[:n]):
                    key = f"{movie_name}__scene_{sc.get('scene_id', 0)}"
                    m2_cache[key] = ctx_np[si]
                    count += 1
        print(f"  [{split_name}] {count} context vectors cached")
    D.save_vector_cache(m2_cache, M2_CACHE_PATH)
    module2.cpu()
    gc.collect(); torch.cuda.empty_cache()
    print("[OOM] Module2 returned to CPU after caching. GPU cache cleared.")
else:
    print("[CACHE] Loading existing M2 cache…")
    m2_cache = D.load_vector_cache(M2_CACHE_PATH)


# ─────────────────────────────────────────────────────
#  PHASE 4  :  Module 3
# ─────────────────────────────────────────────────────
print("\n" + "="*60)
print("  PHASE 4 : Module 3 – Music Descriptor Heads")
print("="*60)

# Module3 now uses gated M1+M2 fusion internally — always pass both caches.
print("[M3] Using gated M1+M2 fusion (local + context, learned gate per dimension)")
module3 = M.Module3()

train_cached_ds  = D.CachedSceneDataset(train_m, m2_cache, m1_vector_cache=m1_cache)
val_cached_ds    = D.CachedSceneDataset(val_m,   m2_cache, m1_vector_cache=m1_cache)
train_cached_ldr = D.get_dataloader(train_cached_ds, C.M3_BATCH_SIZE, shuffle=True)
val_cached_ldr   = D.get_dataloader(val_cached_ds,   C.M3_BATCH_SIZE, shuffle=False)

run_m3 = T.init_wandb("module3_training", {
    "lr":              C.M3_LR,
    "epochs":          C.M3_EPOCHS,
    "label_smoothing": C.M3_LABEL_SMOOTHING,
    "focal_gamma":     C.M3_FOCAL_GAMMA,
    "loss_weights":    C.M3_LOSS_WEIGHTS,
    "m3_fusion":       "gated_m1_m2",
})
T.log_baselines(run_m3, baselines)

m3_trainer = T.Module3Trainer(
    module3, train_cached_ldr, val_cached_ldr, device,
    class_weights=class_weights)

if RUN_M3:
    m3_trainer.train(
        epochs=C.M3_EPOCHS, lr=C.M3_LR, run=run_m3,
        hf_push_fn=HF.make_m3_push_fn() if HF_PUSH_EVERY_EPOCH > 0 else None,
        hf_push_every=max(1, HF_PUSH_EVERY_EPOCH),
    )

    if HF_PUSH_EVERY_PHASE:
        print("[PHASE4] Pushing to HF…")
        _try_hf_push(HF.save_and_push_module3, module3,
                     phase_name="m3_final", label="Phase4 M3")

    if EVAL_AFTER_PHASE:
        print("\n[EVAL] Module3 test-set evaluation…")
        test_cached_ds_p4  = D.CachedSceneDataset(test_m, m2_cache,
                                                    m1_vector_cache=m1_cache)
        test_cached_ldr_p4 = D.get_dataloader(
            test_cached_ds_p4, C.M3_BATCH_SIZE, shuffle=False)
        m3_test = T.evaluate_m3(module3, test_cached_ldr_p4, device,
                                 class_weights=class_weights)
        print("  Module3 test metrics:")
        for k, v in sorted(m3_test.items()):
            print(f"    {k:45s} = {v:.4f}")
        run_m3.log({f"test_m3/{k}": v for k, v in m3_test.items()})
else:
    print("[PHASE4] Skipping M3 training — loading checkpoint.")
    _load_checkpoint(
        module3,
        local_path=os.path.join(C.CHECKPOINT_DIR, "m3_best.pt"),
        hf_repo=HF.HF_MODULE3_REPO,
        hf_filename="module3_m3_final.pt",
        device=device,
    )

run_m3.finish()


# ─────────────────────────────────────────────────────
#  PHASE 5  :  End-to-end joint finetuning
# ─────────────────────────────────────────────────────
print("\n" + "="*60)
print("  PHASE 5 : End-to-end joint finetuning (full movie sequences)")
print("="*60)

if RUN_E2E:
    print("[E2E] Fine-tuning M2 + M3 jointly on full movie sequences…")
    # NOTE: We use frozen M1 cached vectors + train M2 and M3 together.
    # Full M1 backprop through movie sequences would require ~100x more VRAM.
    # M1 is already well-trained; M2+M3 benefit most from joint tuning.

    run_e2e = T.init_wandb("e2e_finetuning", {
        "lr":      C.M3_LR_E2E,
        "epochs":  C.M3_EPOCHS_E2E,
        "m3_fusion": "gated_m1_m2",
        "note":    "M2+M3 joint; M1 frozen (cached vectors)",
    })
    T.log_baselines(run_e2e, baselines)

    # Move M2 and M3 back to GPU for E2E
    module2.to(device)
    module3.to(device)
    module2.train()
    module3.train()

    # M1 stays on CPU — we use the cached m2_cache vectors as M2 input
    # but re-run M2 live so gradients flow through it into M3.
    # Re-build movie loaders that supply the original M1 cached vectors.
    e2e_train_ldr = D.get_dataloader(
        train_movie_ds, C.M2_BATCH_SIZE, shuffle=True,
        collate_fn=D.collate_movie_batch)
    e2e_val_ldr = D.get_dataloader(
        val_movie_ds, C.M2_BATCH_SIZE, shuffle=False,
        collate_fn=D.collate_movie_batch)

    param_groups = [
        {"params": module2.parameters(), "lr": C.M3_LR_E2E * 3},
        {"params": module3.parameters(), "lr": C.M3_LR_E2E * 10},
    ]
    e2e_optimizer = AdamWTorch(param_groups, weight_decay=1e-2)
    n_steps       = C.M3_EPOCHS_E2E * len(e2e_train_ldr)
    e2e_scheduler = T.make_scheduler(e2e_optimizer, n_steps, warmup_ratio=0.1)

    best_val_e2e = float("inf")

    for epoch in range(C.M3_EPOCHS_E2E):
        module2.train()
        module3.train()
        total_loss = 0.0
        t0 = time.time()

        for step, batch in enumerate(e2e_train_ldr):
            b = {k: v.to(device) if torch.is_tensor(v) else v
                 for k, v in batch.items()}

            # Forward M2 live (gradients flow)
            m2_out   = module2(
                b["vectors"], b["scene_idx"], b["arc_pos"], b["trans_type"],
                padding_mask=b["padding_mask"])
            ctx_vecs  = m2_out["context_vectors"]
            valid_mask = ~b["padding_mask"]

            # M2 loss
            loss_m2, _ = module2.compute_loss(m2_out, b,
                                               class_weights=class_weights)

            # M3: gated fusion of M1 local vectors + M2 context vectors
            # b["vectors"] contains the M1 cached vectors (from MovieDataset)
            m1_valid = b["vectors"][valid_mask]    # (V, 768) local M1
            m2_valid = ctx_vecs[valid_mask]         # (V, 768) M2 context
            m3_out   = module3(m1_valid, m2_valid)

            # Build M3 label batch from valid scene positions in batch
            # b contains movie-level labels padded; slice valid positions
            m3_label_keys = [
                "tempo_bpm", "musical_valence", "tonality", "harmonic_style",
                "orchestration", "dynamic_shape_m4", "rhythm_style", "texture"
            ]
            scene_batch_m3 = {}
            for k in m3_label_keys:
                if k in b:
                    scene_batch_m3[k] = b[k][valid_mask]

            if scene_batch_m3:
                loss_m3, sub_m3 = module3.compute_loss(
                    m3_out, scene_batch_m3, class_weights=class_weights)
            else:
                loss_m3 = torch.tensor(0.0, device=device)
                sub_m3  = {}

            loss = loss_m3 + 0.3 * loss_m2

            e2e_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(module2.parameters()) +
                list(module3.parameters()), C.M3_GRAD_CLIP)
            e2e_optimizer.step()
            e2e_scheduler.step()

            total_loss += loss.item()
            run_e2e.log({
                "e2e/loss":    loss.item(),
                "e2e/loss_m3": loss_m3.item() if torch.is_tensor(loss_m3) else 0.0,
                "e2e/loss_m2": loss_m2.item(),
                "e2e/lr_m2":   e2e_optimizer.param_groups[0]["lr"],
                "e2e/lr_m3":   e2e_optimizer.param_groups[1]["lr"],
                **{f"e2e/m3_{k}": v.item() for k, v in sub_m3.items()},
            })

            if (step + 1) % 20 == 0:
                print(f"  [E2E] Epoch {epoch+1} step {step+1}  "
                      f"loss={total_loss/(step+1):.4f}  "
                      f"elapsed={time.time()-t0:.0f}s")

        # Rebuild fresh m2 context cache for M3 eval (with updated M2 weights)
        module2.eval()
        e2e_m2_cache = {}
        global_movie_idx = 0   # flat counter — safe across variable-size last batch
        with torch.no_grad():
            for bi, batch in enumerate(e2e_val_ldr):
                b   = {k: v.to(device) if torch.is_tensor(v) else v
                       for k, v in batch.items()}
                out = module2(
                    b["vectors"], b["scene_idx"], b["arc_pos"],
                    b["trans_type"], padding_mask=b["padding_mask"])
                ctx = out["context_vectors"]
                for movie_i in range(b["vectors"].shape[0]):
                    n = (b["n_scenes"][movie_i]
                         if isinstance(b["n_scenes"], list)
                         else b["n_scenes"][movie_i].item())
                    # Use flat counter instead of bi*BATCH_SIZE+movie_i:
                    # the last batch is often smaller than M2_BATCH_SIZE, so
                    # the multiplication would give wrong indices there.
                    if global_movie_idx < len(val_m):
                        movie_name, movie_scenes = val_m[global_movie_idx]
                        for si, sc in enumerate(movie_scenes[:n]):
                            key = f"{movie_name}__scene_{sc.get('scene_id', 0)}"
                            e2e_m2_cache[key] = ctx[movie_i, si].cpu().numpy()
                    global_movie_idx += 1

        val_cached_e2e = D.CachedSceneDataset(val_m, e2e_m2_cache,
                                               m1_vector_cache=m1_cache)
        val_ldr_e2e    = D.get_dataloader(val_cached_e2e, C.M3_BATCH_SIZE,
                                           shuffle=False)
        val_metrics    = T.evaluate_m3(module3, val_ldr_e2e, device,
                                        class_weights=class_weights)
        val_loss = val_metrics["val_loss_m3"]

        run_e2e.log({f"e2e/val_{k}": v for k, v in val_metrics.items()})
        print(f"\n[E2E] Epoch {epoch+1}/{C.M3_EPOCHS_E2E}  "
              f"train={total_loss/len(e2e_train_ldr):.4f}  val={val_loss:.4f}")
        print(f"  Tonality F1={val_metrics.get('val_f1_tonality',0):.3f}  "
              f"Texture F1={val_metrics.get('val_f1_texture',0):.3f}  "
              f"Tempo MAE={val_metrics.get('val_mae_tempo_bpm',0):.1f} BPM")

        if val_loss < best_val_e2e:
            best_val_e2e = val_loss
            for mod, name in [(module2, "m2_e2e_best"),
                              (module3, "m3_e2e_best")]:
                torch.save(mod.state_dict(),
                           os.path.join(C.CHECKPOINT_DIR, f"{name}.pt"))
            print("  [E2E] Saved best M2+M3 checkpoints.")

        if HF_PUSH_EVERY_EPOCH > 0 and (epoch + 1) % HF_PUSH_EVERY_EPOCH == 0:
            tag = f"e2e_epoch{epoch+1:02d}"
            print(f"  [E2E] Epoch {epoch+1}: pushing to HF…")
            _try_hf_push(HF.save_and_push_module2, module2,
                         phase_name=tag, label=f"E2E M2 {tag}")
            _try_hf_push(HF.save_and_push_module3, module3,
                         phase_name=tag, label=f"E2E M3 {tag}")

        # ── OOM FIX: delete previous E2E epoch HF-push checkpoint to free disk ─
        # Unlike standalone trainers, E2E saves per-epoch files inside
        # save_and_push_module* under OUTPUT_DIR. Clean them up here so
        # Kaggle's 20 GB /kaggle/working disk doesn't fill over 8 epochs.
        if epoch >= 1:
            prev_tag = f"e2e_epoch{epoch:02d}"
            for out_subdir, fname_tmpl in [
                ("module2", f"module2_{prev_tag}.pt"),
                ("module3", f"module3_{prev_tag}.pt"),
            ]:
                old_file = os.path.join(C.OUTPUT_DIR, out_subdir, fname_tmpl)
                if os.path.exists(old_file):
                    os.remove(old_file)
                    print(f"  [DISK] Removed stale E2E ckpt: {old_file}")

        # OOM: clear GPU cache each epoch
        gc.collect()
        torch.cuda.empty_cache()

    run_e2e.finish()
    print(f"[E2E] Done. Best val loss = {best_val_e2e:.4f}")

    if HF_PUSH_EVERY_PHASE:
        print("[PHASE5] Pushing E2E best checkpoints to HF…")
        _try_hf_push(HF.save_and_push_module2, module2,
                     phase_name="e2e_best", label="Phase5 E2E M2")
        _try_hf_push(HF.save_and_push_module3, module3,
                     phase_name="e2e_best", label="Phase5 E2E M3")
else:
    print("[PHASE5] Skipping E2E — using existing module checkpoints.")


# ─────────────────────────────────────────────────────
#  PHASE 6  :  Final evaluation + HuggingFace upload
# ─────────────────────────────────────────────────────
print("\n" + "="*60)
print("  PHASE 6 : Final evaluation + Hugging Face upload")
print("="*60)

# Load best weights for each module.
# M1: E2E doesn't touch M1 anymore, so use best regression checkpoint.
# M2, M3: use E2E best if it exists, else individual best.
def _load_best(model, primary_ckpt, fallback_ckpt, label):
    for ckpt in [primary_ckpt, fallback_ckpt]:
        if ckpt and os.path.exists(ckpt):
            sd = torch.load(ckpt, map_location=device)
            if isinstance(sd, dict) and "model_state_dict" in sd:
                sd = sd["model_state_dict"]
            model.load_state_dict(sd)
            print(f"  [Phase6] {label} loaded from {ckpt}")
            return
    print(f"  [Phase6] WARNING: no checkpoint found for {label}")

_load_best(module1,
    os.path.join(C.CHECKPOINT_DIR, "m1_regression_best.pt"),
    os.path.join(C.CHECKPOINT_DIR, "m1_finetune_best.pt"),
    "Module1")
_load_best(module2,
    os.path.join(C.CHECKPOINT_DIR, "m2_e2e_best.pt"),
    os.path.join(C.CHECKPOINT_DIR, "m2_finetune_best.pt"),
    "Module2")
_load_best(module3,
    os.path.join(C.CHECKPOINT_DIR, "m3_e2e_best.pt"),
    os.path.join(C.CHECKPOINT_DIR, "m3_best.pt"),
    "Module3")

# Move all to GPU for final eval
module1.to(device); module2.to(device); module3.to(device)

test_cached_ds  = D.CachedSceneDataset(
    test_m, m2_cache, m1_vector_cache=m1_cache)
test_cached_ldr = D.get_dataloader(
    test_cached_ds, C.M3_BATCH_SIZE, shuffle=False)

print("\n[EVAL] Final test-set evaluation:")
test_metrics = T.evaluate_m3(
    module3, test_cached_ldr, device, class_weights=class_weights)

print("\n  Music Descriptor Results (test set):")
for k, v in sorted(test_metrics.items()):
    print(f"    {k:45s} = {v:.4f}")

print("\n  Baseline comparison:")
for k, v in sorted(baselines.items()):
    field       = k.replace("baseline_acc_", "").replace("baseline_mae_", "")
    metric_type = "acc" if "acc" in k else "mae"
    model_key   = f"val_f1_{field}" if metric_type == "acc" else f"val_mae_{field}"
    model_v     = test_metrics.get(model_key)
    if model_v is not None:
        delta  = model_v - v if metric_type == "acc" else v - model_v
        status = "✓ beats" if delta > 0 else "✗ BELOW"
        print(f"    {status} baseline on {field}: "
              f"baseline={v:.3f}  model={model_v:.3f}  Δ={delta:+.3f}")

run_final = T.init_wandb("final_evaluation")
run_final.log({f"test/{k}": v for k, v in test_metrics.items()})
run_final.log({f"baseline/{k}": v for k, v in baselines.items()})
run_final.finish()

# Final push always runs in Phase 6
print("\n[HF] Final push of all modules + full pipeline…")
_try_hf_push(HF.save_and_push_module1, module1, tokenizer,
             phase_name="e2e_final", label="Final M1")
_try_hf_push(HF.save_and_push_module2, module2,
             phase_name="e2e_final", label="Final M2")
_try_hf_push(HF.save_and_push_module3, module3,
             phase_name="e2e_final", label="Final M3")
_try_hf_push(HF.push_full_pipeline, module1, module2, module3, tokenizer,
             label="Full pipeline")

print("\n" + "="*60)
print("  TRAINING COMPLETE")
print("="*60)
print(f"\n  HF repos:")
print(f"    Module1 : https://huggingface.co/{HF.HF_MODULE1_REPO}")
print(f"    Module2 : https://huggingface.co/{HF.HF_MODULE2_REPO}")
print(f"    Module3 : https://huggingface.co/{HF.HF_MODULE3_REPO}")
print(f"    Full    : https://huggingface.co/{HF.HF_FULL_REPO}")
print(f"\n  WandB : https://wandb.ai/{C.WANDB_ENTITY}/{C.WANDB_PROJECT}")