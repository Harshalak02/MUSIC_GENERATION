"""
trainer.py  –  Training loops for all three modules.

Fixes vs original:
  - Class weights passed through to compute_loss() everywhere
  - Spearman rank correlation added for ordinal heads (tension, arousal)
  - Per-instrument F1 reported for orchestration head
  - Ordinal predictions decoded correctly via OrdinalHead.predict()
  - Baseline comparison logged to WandB
"""

import os
import gc
import time
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from sklearn.metrics import f1_score, mean_absolute_error
from scipy.stats import pearsonr, spearmanr
import wandb

import config as C
from models import Module1, Module2, Module3, OrdinalHead
from data_utils import get_dataloader, collate_movie_batch


# ─────────────────────────────────────────────────────
#  WandB helpers
# ─────────────────────────────────────────────────────

def init_wandb(run_name: str, extra_config: dict = None):
    os.environ["WANDB_API_KEY"] = C.WANDB_API_KEY
    cfg = {
        "roberta_model": C.ROBERTA_MODEL,
        "hidden_dim"   : C.HIDDEN_DIM,
        "max_seq_len"  : C.MAX_SEQ_LEN,
        "train_ratio"  : C.TRAIN_RATIO,
        "val_ratio"    : C.VAL_RATIO,
        "seed"         : C.RANDOM_SEED,
    }
    if extra_config:
        cfg.update(extra_config)

    run = wandb.init(
        entity=C.WANDB_ENTITY,
        project=C.WANDB_PROJECT,
        name=run_name,
        config=cfg,
        reinit=True,
    )
    print(f"[WANDB] Run started: {run.name}  |  URL: {run.url}")
    return run


# ─────────────────────────────────────────────────────
#  Scheduler helper
# ─────────────────────────────────────────────────────

def make_scheduler(optimizer, n_steps: int, warmup_ratio=0.1):
    warmup_steps = max(1, int(n_steps * warmup_ratio))
    warmup  = LinearLR(optimizer, start_factor=0.1, end_factor=1.0,
                       total_iters=warmup_steps)
    cosine  = CosineAnnealingLR(optimizer,
                                T_max=max(1, n_steps - warmup_steps),
                                eta_min=1e-7)
    return SequentialLR(optimizer, schedulers=[warmup, cosine],
                        milestones=[warmup_steps])


# ─────────────────────────────────────────────────────
#  Pretty prediction printers
# ─────────────────────────────────────────────────────

def print_sample_predictions_m1(model, batch, device, n=3):
    model.eval()
    with torch.no_grad():
        ids  = batch["input_ids"][:n].to(device)
        mask = batch["attention_mask"][:n].to(device)
        out  = model(ids, mask)

    print("\n" + "─"*60)
    print("  SAMPLE M1 PREDICTIONS")
    print("─"*60)
    for i in range(min(n, ids.shape[0])):
        pred_val = out["emotional_valence"][i].argmax().item()
        true_val = batch["emotional_valence"][i].item()
        pred_ten = out["scene_tension_raw"][i].item()
        true_ten = batch["scene_tension_raw"][i].item()

        pred_tags = (torch.sigmoid(out["emotion_tags"][i]) > 0.5).nonzero(
            as_tuple=True)[0].tolist()
        pred_tag_names = [C.EMOTION_TAGS[t] for t in pred_tags]

        print(f"  Scene {i+1}:")
        print(f"    Valence  pred={C.EMOTIONAL_VALENCE_CLASSES[pred_val]:<25}"
              f"  true={C.EMOTIONAL_VALENCE_CLASSES[true_val]}")
        print(f"    Tension  pred={pred_ten:.3f}   true={true_ten:.3f}")
        print(f"    Tags     pred={pred_tag_names}")
    print("─"*60 + "\n")
    model.train()


def print_sample_predictions_m3(model, batch, device, n=3):
    model.eval()
    with torch.no_grad():
        vec_m1 = batch["vector_m1"][:n].to(device)
        vec_m2 = batch["vector_m2"][:n].to(device)
        out    = model(vec_m1, vec_m2)

    print("\n" + "─"*60)
    print("  SAMPLE MUSIC DESCRIPTOR PREDICTIONS")
    print("─"*60)
    for i in range(min(n, vec_m1.shape[0])):
        bpm_lo, bpm_hi = C.NUMERIC_LABEL_RANGES["tempo_bpm"]
        pred_bpm = out["tempo_bpm"][i].item() * (bpm_hi - bpm_lo) + bpm_lo
        true_bpm = batch["tempo_bpm"][i].item() * (bpm_hi - bpm_lo) + bpm_lo

        pred_ton = out["tonality"][i].argmax().item()
        true_ton = batch["tonality"][i].item()
        pred_tex = out["texture"][i].argmax().item()
        true_tex = batch["texture"][i].item()

        pred_orch = (torch.sigmoid(out["orchestration"][i]) > 0.5).nonzero(
            as_tuple=True)[0].tolist()
        true_orch = batch["orchestration"][i].nonzero(as_tuple=True)[0].tolist()

        print(f"  Scene {i+1}")
        print(f"    Tempo   pred={pred_bpm:.0f} BPM  true={true_bpm:.0f} BPM")
        print(f"    Tonality pred={C.TONALITY_CLASSES[pred_ton]:<10}  true={C.TONALITY_CLASSES[true_ton]}")
        print(f"    Texture  pred={C.TEXTURE_CLASSES[pred_tex]:<10}   true={C.TEXTURE_CLASSES[true_tex]}")
        print(f"    Orch pred={[C.ORCHESTRATION_CLASSES[o] for o in pred_orch]}")
        print(f"    Orch true={[C.ORCHESTRATION_CLASSES[o] for o in true_orch]}")
    print("─"*60 + "\n")
    model.train()


# ─────────────────────────────────────────────────────
#  Evaluation helpers
# ─────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_m1(model, loader, device, class_weights=None):
    model.eval()
    cls_keys = ["emotional_valence", "acoustic_space", "conflict_nature", "reality_layer"]
    cls_preds = {k: [] for k in cls_keys}
    cls_trues = {k: [] for k in cls_keys}
    reg_keys  = ["pacing_intensity", "scene_tension_raw", "scene_arousal"]
    reg_preds = {k: [] for k in reg_keys}
    reg_trues = {k: [] for k in reg_keys}
    total_loss = 0.0; n_batches = 0

    for batch in loader:
        ids  = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        bdev = {k: v.to(device) if torch.is_tensor(v) else v
                for k, v in batch.items()}
        out  = model(ids, mask)
        loss, _ = model.compute_loss(out, bdev, class_weights=class_weights)
        total_loss += loss.item(); n_batches += 1

        for k in cls_keys:
            cls_preds[k].extend(out[k].argmax(dim=-1).cpu().tolist())
            cls_trues[k].extend(batch[k].tolist())
        for k in reg_keys:
            reg_preds[k].extend(out[k].reshape(-1).cpu().tolist())  # reshape(-1): squeeze() on batch_size=1 collapses to 0-dim scalar → not iterable
            reg_trues[k].extend(batch[k].reshape(-1).tolist())

    metrics = {"val_loss_m1": total_loss / max(n_batches, 1)}
    for k in cls_keys:
        metrics[f"val_f1_{k}"] = f1_score(
            cls_trues[k], cls_preds[k], average="macro", zero_division=0)
    for k in reg_keys:
        pa = np.array(reg_preds[k]); ta = np.array(reg_trues[k])
        metrics[f"val_mae_{k}"] = mean_absolute_error(ta, pa)
        try:
            metrics[f"val_pearson_{k}"] = pearsonr(ta, pa)[0]
        except Exception:
            metrics[f"val_pearson_{k}"] = 0.0

    model.train()
    return metrics


@torch.no_grad()
def evaluate_m3(model, loader, device, class_weights=None):
    model.eval()
    cls_keys = ["tonality", "harmonic_style", "dynamic_shape_m4", "rhythm_style", "texture"]
    reg_keys = ["tempo_bpm", "musical_valence"]
    ml_key   = "orchestration"

    cls_preds = {k: [] for k in cls_keys}
    cls_trues = {k: [] for k in cls_keys}
    reg_preds = {k: [] for k in reg_keys}
    reg_trues = {k: [] for k in reg_keys}
    orch_preds, orch_trues = [], []
    total_loss = 0.0; n_batches = 0

    for batch in loader:
        vec_m1 = batch["vector_m1"].to(device)
        vec_m2 = batch["vector_m2"].to(device)
        bdev   = {k: v.to(device) if torch.is_tensor(v) else v
                  for k, v in batch.items()}
        out  = model(vec_m1, vec_m2)   # gated fusion inside Module3
        loss, _ = model.compute_loss(out, bdev, class_weights=class_weights)
        total_loss += loss.item(); n_batches += 1

        for k in cls_keys:
            cls_preds[k].extend(out[k].argmax(dim=-1).cpu().tolist())
            cls_trues[k].extend(batch[k].tolist())
        for k in reg_keys:
            reg_preds[k].extend(out[k].reshape(-1).cpu().tolist())  # reshape(-1): squeeze() on batch_size=1 collapses to 0-dim scalar → not iterable
            reg_trues[k].extend(batch[k].reshape(-1).tolist())

        probs = torch.sigmoid(out[ml_key]).cpu().numpy()
        trues = batch[ml_key].cpu().numpy()
        orch_preds.append(probs)
        orch_trues.append(trues)

    metrics = {"val_loss_m3": total_loss / max(n_batches, 1)}

    for k in cls_keys:
        metrics[f"val_f1_{k}"] = f1_score(
            cls_trues[k], cls_preds[k], average="macro", zero_division=0)

    bpm_lo, bpm_hi = C.NUMERIC_LABEL_RANGES["tempo_bpm"]
    for k in reg_keys:
        ap = np.array(reg_preds[k]); at = np.array(reg_trues[k])
        if k == "tempo_bpm":
            ap = ap * (bpm_hi - bpm_lo) + bpm_lo
            at = at * (bpm_hi - bpm_lo) + bpm_lo
        metrics[f"val_mae_{k}"] = mean_absolute_error(at, ap)
        try:
            metrics[f"val_pearson_{k}"] = pearsonr(at, ap)[0]
        except Exception:
            metrics[f"val_pearson_{k}"] = 0.0

    # Orchestration: micro + macro F1, PLUS per-instrument F1
    all_p = (np.concatenate(orch_preds, axis=0) > 0.5).astype(int)
    all_t = np.concatenate(orch_trues, axis=0).astype(int)
    metrics["val_micro_f1_orchestration"] = f1_score(
        all_t, all_p, average="micro", zero_division=0)
    metrics["val_macro_f1_orchestration"] = f1_score(
        all_t, all_p, average="macro", zero_division=0)

    # Per-instrument F1 (for identifying which instruments need more weight)
    per_inst_f1 = f1_score(all_t, all_p, average=None, zero_division=0)
    print("\n  Per-instrument orchestration F1:")
    for inst, f1_val in zip(C.ORCHESTRATION_CLASSES, per_inst_f1):
        metrics[f"val_f1_orch_{inst}"] = float(f1_val)
        print(f"    {inst:<20s}  F1={f1_val:.3f}")

    model.train()
    return metrics


@torch.no_grad()
def evaluate_m2_ordinal(model, loader, device, class_weights=None):
    """
    Evaluate M2 ordinal heads (tension, arousal) with Spearman correlation.
    Returns metrics dict including spearman for both heads.
    """
    model.eval()
    tension_preds, tension_trues = [], []
    arousal_preds, arousal_trues = [], []
    total_loss = 0.0; n_batches = 0

    for batch in loader:
        b = {k: v.to(device) if torch.is_tensor(v) else v
             for k, v in batch.items()}
        out  = model(b["vectors"], b["scene_idx"], b["arc_pos"],
                     b["trans_type"], padding_mask=b["padding_mask"])
        loss, _ = model.compute_loss(out, b, class_weights=class_weights)
        total_loss += loss.item(); n_batches += 1

        valid = ~b["padding_mask"]   # (B, N)

        # Decode ordinal predictions
        t_pred = OrdinalHead.predict(out["tension_logits"][valid]).cpu().tolist()
        t_true = b["tension_level_raw"][valid].cpu().tolist()
        a_pred = OrdinalHead.predict(out["arousal_logits"][valid]).cpu().tolist()
        a_true = b["arousal_level_raw"][valid].cpu().tolist()

        tension_preds.extend(t_pred); tension_trues.extend(t_true)
        arousal_preds.extend(a_pred); arousal_trues.extend(a_true)

    metrics = {"val_loss_m2": total_loss / max(n_batches, 1)}

    for name, preds, trues in [
        ("tension", tension_preds, tension_trues),
        ("arousal", arousal_preds, arousal_trues),
    ]:
        pa = np.array(preds, dtype=float)
        ta = np.array(trues, dtype=float)
        metrics[f"val_mae_{name}"]  = mean_absolute_error(ta, pa)
        try:
            metrics[f"val_spearman_{name}"] = spearmanr(ta, pa).correlation
        except Exception:
            metrics[f"val_spearman_{name}"] = 0.0
        try:
            metrics[f"val_pearson_{name}"]  = pearsonr(ta, pa)[0]
        except Exception:
            metrics[f"val_pearson_{name}"]  = 0.0

    model.train()
    return metrics


def log_baselines(run, baselines: dict):
    """Log naive baseline metrics to WandB for reference during training."""
    if baselines:
        run.log({f"baseline/{k}": v for k, v in baselines.items()})
        print("[WANDB] Baseline metrics logged.")


# ─────────────────────────────────────────────────────
#  MODULE 1 TRAINER
# ─────────────────────────────────────────────────────

class Module1Trainer:
    def __init__(self, model: Module1, train_loader, val_loader, device,
                 class_weights=None):
        # OOM FIX: do NOT call model.to(device) here.
        # train.py may still have the MLM model on GPU when this __init__ runs.
        # We move the model to device lazily inside train() instead.
        self.model        = model          # stays on CPU until train() is called
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.device       = device
        self.cw           = class_weights   # dict of FloatTensors
        self.scaler       = GradScaler(enabled=C.USE_FP16)

    def _run_epoch(self, optimizer, scheduler, epoch, run, phase_name,
                   print_every=50, grad_accum=None):
        if grad_accum is None:
            grad_accum = C.FINETUNE_GRAD_ACCUM
        self.model.train()
        total_loss = 0.0
        t0 = time.time()
        optimizer.zero_grad()

        for step, batch in enumerate(self.train_loader):
            ids  = batch["input_ids"].to(self.device)
            mask = batch["attention_mask"].to(self.device)
            bdev = {k: v.to(self.device) if torch.is_tensor(v) else v
                    for k, v in batch.items()}

            # OOM FIX: mixed-precision forward
            with autocast(enabled=C.USE_FP16):
                out       = self.model(ids, mask)
                loss, sub = self.model.compute_loss(out, bdev,
                                                    class_weights=self.cw)
                loss = loss / grad_accum

            self.scaler.scale(loss).backward()

            if (step + 1) % grad_accum == 0:
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), C.M1_GRAD_CLIP)
                self.scaler.step(optimizer)
                self.scaler.update()
                optimizer.zero_grad()
                scheduler.step()

            total_loss += loss.item() * grad_accum
            lr_now = optimizer.param_groups[0]["lr"]

            run.log({f"m1/{phase_name}/loss": loss.item() * grad_accum,
                     f"m1/{phase_name}/lr": lr_now,
                     **{f"m1/{phase_name}/{k}": v.item()
                        for k, v in sub.items()}})

            if (step + 1) % print_every == 0:
                avg = total_loss / (step + 1)
                print(f"  [M1 {phase_name}] Epoch {epoch+1} "
                      f"step {step+1}/{len(self.train_loader)}  "
                      f"avg_loss={avg:.4f}  lr={lr_now:.2e}  "
                      f"elapsed={time.time()-t0:.0f}s")
                if (step + 1) % (print_every * 2) == 0:
                    print_sample_predictions_m1(
                        self.model, batch, self.device, n=2)

        return total_loss / len(self.train_loader)

    def train(self, epochs, lr, phase_name, run,
              warmup_ratio=C.M1_WARMUP_RATIO,
              hf_push_fn=None, hf_push_every=1, start_epoch=0):
        """
        Args:
            hf_push_fn    : callable(model, tokenizer, phase_name, epoch_num).
                            Pass None to skip HF pushing.
            hf_push_every : push to HF every N epochs (default 1 = every epoch).
            start_epoch   : resume from this epoch index (0-based).
        """
        # OOM FIX: move model to GPU here (lazily), not in __init__.
        # By now the MLM model has been deleted and cache cleared.
        self.model = self.model.to(self.device)
        n_steps   = epochs * len(self.train_loader)
        optimizer = AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=lr, weight_decay=1e-2)
        scheduler = make_scheduler(optimizer, n_steps, warmup_ratio)
        best_val  = float("inf")
        os.makedirs(C.CHECKPOINT_DIR, exist_ok=True)

        for epoch in range(start_epoch, epochs):
            train_loss = self._run_epoch(
                optimizer, scheduler, epoch, run, phase_name)
            val_metrics = evaluate_m1(
                self.model, self.val_loader, self.device,
                class_weights=self.cw)

            print(f"\n[M1] Epoch {epoch+1}/{epochs}  "
                  f"train_loss={train_loss:.4f}  "
                  f"val_loss={val_metrics['val_loss_m1']:.4f}")
            for k, v in val_metrics.items():
                if "f1" in k:
                    print(f"       {k} = {v:.4f}")

            run.log({f"m1/{phase_name}/val_{k}": v
                     for k, v in val_metrics.items()})
            run.log({f"m1/{phase_name}/epoch": epoch + 1})

            # ── Save per-epoch checkpoint (always) ──────────────────────────
            epoch_ckpt = os.path.join(
                C.CHECKPOINT_DIR, f"m1_{phase_name}_epoch{epoch+1:02d}.pt")
            torch.save({
                "epoch"           : epoch + 1,
                "model_state_dict": self.model.state_dict(),
                "val_loss"        : val_metrics["val_loss_m1"],
                "phase_name"      : phase_name,
            }, epoch_ckpt)
            print(f"  [M1] Epoch ckpt → {epoch_ckpt}")

            if val_metrics["val_loss_m1"] < best_val:
                best_val = val_metrics["val_loss_m1"]
                ckpt = os.path.join(
                    C.CHECKPOINT_DIR, f"m1_{phase_name}_best.pt")
                torch.save(self.model.state_dict(), ckpt)
                print(f"  [M1] New best → {ckpt}")

            # ── Push to HuggingFace Hub ──────────────────────────────────────
            if hf_push_fn is not None and (epoch + 1) % hf_push_every == 0:
                try:
                    hf_push_fn(self.model, phase_name, epoch + 1)
                    print(f"  [HF] Pushed epoch {epoch+1} checkpoint.")
                except Exception as e:
                    print(f"  [HF] Push failed (non-fatal): {e}")

            # ── OOM FIX: delete previous epoch checkpoint to free disk ────────
            if epoch >= 1:
                old_ckpt = os.path.join(
                    C.CHECKPOINT_DIR, f"m1_{phase_name}_epoch{epoch:02d}.pt")
                if os.path.exists(old_ckpt):
                    os.remove(old_ckpt)

            # ── OOM FIX: free GPU memory after every epoch ───────────────────
            gc.collect()
            torch.cuda.empty_cache()

        print(f"\n[M1] {phase_name} complete. Best val loss: {best_val:.4f}")


# ─────────────────────────────────────────────────────
#  MODULE 2 TRAINER
# ─────────────────────────────────────────────────────

def _random_masked_indices(batch_size, n_scenes_list,
                           mask_ratio=C.M2_MASK_RATIO):
    masked = []
    for bi, n in enumerate(n_scenes_list):
        n_mask    = max(1, int(n * mask_ratio))
        positions = random.sample(range(n), n_mask)
        for si in positions:
            masked.append((bi, si))
    return masked


class Module2Trainer:
    def __init__(self, model: Module2, train_loader, val_loader, device,
                 class_weights=None):
        self.model        = model.to(device)
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.device       = device
        self.cw           = class_weights

    def _move_batch(self, batch):
        return {k: v.to(self.device) if torch.is_tensor(v) else v
                for k, v in batch.items()}

    def _run_epoch(self, optimizer, scheduler, epoch, run,
                   phase_name, use_masking, print_every=20):
        self.model.train()
        total_loss = 0.0; t0 = time.time()

        for step, batch in enumerate(self.train_loader):
            b = self._move_batch(batch)
            n_scenes_list = (b["n_scenes"] if isinstance(b["n_scenes"], list)
                             else b["n_scenes"].tolist())

            masked_idx = None
            orig_vecs  = None
            if use_masking:
                orig_vecs  = b["vectors"].clone()
                masked_idx = _random_masked_indices(
                    b["vectors"].shape[0], n_scenes_list)

            out = self.model(
                b["vectors"], b["scene_idx"], b["arc_pos"], b["trans_type"],
                padding_mask=b["padding_mask"], masked_indices=masked_idx)

            loss, sub = self.model.compute_loss(
                out, b, orig_vecs, masked_idx, class_weights=self.cw)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), C.M2_GRAD_CLIP)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            lr_now = optimizer.param_groups[0]["lr"]

            run.log({f"m2/{phase_name}/loss": loss.item(),
                     f"m2/{phase_name}/lr": lr_now,
                     **{f"m2/{phase_name}/{k}": v.item()
                        for k, v in sub.items()}})

            if (step + 1) % print_every == 0:
                avg = total_loss / (step + 1)
                print(f"  [M2 {phase_name}] Epoch {epoch+1} "
                      f"step {step+1}/{len(self.train_loader)}  "
                      f"avg_loss={avg:.4f}  lr={lr_now:.2e}  "
                      f"elapsed={time.time()-t0:.0f}s")
                if use_masking and masked_idx and (step + 1) % (print_every * 2) == 0:
                    recon = sub.get("reconstruction", torch.tensor(0.0)).item()
                    print(f"    Reconstruction MSE = {recon:.5f}")

        return total_loss / len(self.train_loader)

    def train(self, epochs, lr, phase_name, run,
              use_masking=True, warmup_ratio=C.M2_WARMUP_RATIO,
              hf_push_fn=None, hf_push_every=1, start_epoch=0):
        """
        Args:
            hf_push_fn    : callable(model, phase_name, epoch_num) → pushes to HF Hub.
                            Pass None to skip HF pushing.
            hf_push_every : push to HF every N epochs (default 1 = every epoch).
            start_epoch   : resume from this epoch index (0-based).
                            Load checkpoint weights before calling .train().
        """
        n_steps   = epochs * len(self.train_loader)
        optimizer = AdamW(self.model.parameters(), lr=lr, weight_decay=1e-2)
        scheduler = make_scheduler(optimizer, n_steps, warmup_ratio)
        best_val  = float("inf")
        best_ckpt = os.path.join(C.CHECKPOINT_DIR, f"m2_{phase_name}_best.pt")
        os.makedirs(C.CHECKPOINT_DIR, exist_ok=True)

        for epoch in range(start_epoch, epochs):
            train_loss = self._run_epoch(
                optimizer, scheduler, epoch, run, phase_name, use_masking)

            # Evaluate with ordinal metrics
            ord_metrics = evaluate_m2_ordinal(
                self.model, self.val_loader, self.device,
                class_weights=self.cw)
            val_loss = ord_metrics["val_loss_m2"]

            print(f"\n[M2] Epoch {epoch+1}/{epochs}  "
                  f"train={train_loss:.4f}  val={val_loss:.4f}  "
                  f"tension_spearman={ord_metrics.get('val_spearman_tension', 0):.3f}  "
                  f"arousal_spearman={ord_metrics.get('val_spearman_arousal', 0):.3f}")
            run.log({f"m2/{phase_name}/val_{k}": v
                     for k, v in ord_metrics.items()})
            run.log({f"m2/{phase_name}/epoch": epoch + 1})

            # ── Save per-epoch checkpoint (always) ──────────────────────────
            epoch_ckpt = os.path.join(
                C.CHECKPOINT_DIR, f"m2_{phase_name}_epoch{epoch+1:02d}.pt")
            torch.save({
                "epoch"           : epoch + 1,
                "model_state_dict": self.model.state_dict(),
                "val_loss"        : val_loss,
                "phase_name"      : phase_name,
            }, epoch_ckpt)
            print(f"  [M2] Epoch ckpt → {epoch_ckpt}")

            if val_loss < best_val:
                best_val = val_loss
                torch.save(self.model.state_dict(), best_ckpt)
                print(f"  [M2] New best → {best_ckpt}")

            # ── Push to HuggingFace Hub ──────────────────────────────────────
            if hf_push_fn is not None and (epoch + 1) % hf_push_every == 0:
                try:
                    hf_push_fn(self.model, phase_name, epoch + 1)
                    print(f"  [HF] Pushed epoch {epoch+1} checkpoint.")
                except Exception as e:
                    print(f"  [HF] Push failed (non-fatal): {e}")

            # ── OOM FIX: delete previous epoch checkpoint to free disk ────────
            if epoch >= 1:
                old_ckpt = os.path.join(
                    C.CHECKPOINT_DIR, f"m2_{phase_name}_epoch{epoch:02d}.pt")
                if os.path.exists(old_ckpt):
                    os.remove(old_ckpt)

            # ── OOM FIX: free GPU memory after every epoch ───────────────────
            gc.collect()
            torch.cuda.empty_cache()

        print(f"[M2] {phase_name} done. Best val = {best_val:.4f}")


# ─────────────────────────────────────────────────────
#  MODULE 3 TRAINER
# ─────────────────────────────────────────────────────

class Module3Trainer:
    def __init__(self, model: Module3, train_loader, val_loader, device,
                 class_weights=None):
        self.model        = model.to(device)
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.device       = device
        self.cw           = class_weights

    def _run_epoch(self, optimizer, scheduler, epoch, run, print_every=50):
        self.model.train()
        total_loss = 0.0; t0 = time.time()

        for step, batch in enumerate(self.train_loader):
            vec_m1 = batch["vector_m1"].to(self.device)
            vec_m2 = batch["vector_m2"].to(self.device)
            bdev   = {k: v.to(self.device) if torch.is_tensor(v) else v
                      for k, v in batch.items()}
            out       = self.model(vec_m1, vec_m2)   # gated fusion inside
            loss, sub = self.model.compute_loss(out, bdev,
                                                class_weights=self.cw)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), C.M3_GRAD_CLIP)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            lr_now = optimizer.param_groups[0]["lr"]

            run.log({"m3/loss": loss.item(), "m3/lr": lr_now,
                     **{f"m3/{k}": v.item() for k, v in sub.items()}})

            if (step + 1) % print_every == 0:
                avg = total_loss / (step + 1)
                print(f"  [M3] Epoch {epoch+1} "
                      f"step {step+1}/{len(self.train_loader)}  "
                      f"avg_loss={avg:.4f}  lr={lr_now:.2e}  "
                      f"elapsed={time.time()-t0:.0f}s")
                if (step + 1) % (print_every * 2) == 0:
                    print_sample_predictions_m3(
                        self.model, batch, self.device, n=3)

        return total_loss / len(self.train_loader)

    def train(self, epochs, lr, run,
              hf_push_fn=None, hf_push_every=1):
        """
        Args:
            hf_push_fn    : callable(model, phase_name, epoch_num) → pushes to HF Hub.
                            Pass None to skip HF pushing.
            hf_push_every : push to HF every N epochs (default 1 = every epoch).
        """
        n_steps   = epochs * len(self.train_loader)
        optimizer = AdamW(self.model.parameters(), lr=lr, weight_decay=1e-2)
        scheduler = make_scheduler(optimizer, n_steps, warmup_ratio=0.05)
        best_val  = float("inf")
        best_ckpt = os.path.join(C.CHECKPOINT_DIR, "m3_best.pt")
        os.makedirs(C.CHECKPOINT_DIR, exist_ok=True)

        for epoch in range(epochs):
            train_loss  = self._run_epoch(optimizer, scheduler, epoch, run)
            val_metrics = evaluate_m3(
                self.model, self.val_loader, self.device,
                class_weights=self.cw)

            print(f"\n[M3] Epoch {epoch+1}/{epochs}  "
                  f"train_loss={train_loss:.4f}  "
                  f"val_loss={val_metrics['val_loss_m3']:.4f}")
            print(f"     Tempo MAE={val_metrics.get('val_mae_tempo_bpm', 0):.1f} BPM  "
                  f"Tonality F1={val_metrics.get('val_f1_tonality', 0):.3f}  "
                  f"Orch micro-F1={val_metrics.get('val_micro_f1_orchestration', 0):.3f}")

            run.log({f"m3/val_{k}": v for k, v in val_metrics.items()})
            run.log({"m3/epoch": epoch + 1})

            # ── Save per-epoch checkpoint (always) ──────────────────────────
            epoch_ckpt = os.path.join(
                C.CHECKPOINT_DIR, f"m3_epoch{epoch+1:02d}.pt")
            torch.save({
                "epoch"           : epoch + 1,
                "model_state_dict": self.model.state_dict(),
                "val_loss"        : val_metrics["val_loss_m3"],
                "phase_name"      : "m3",
            }, epoch_ckpt)
            print(f"  [M3] Epoch ckpt → {epoch_ckpt}")

            if val_metrics["val_loss_m3"] < best_val:
                best_val = val_metrics["val_loss_m3"]
                torch.save(self.model.state_dict(), best_ckpt)
                print(f"  [M3] Saved best → {best_ckpt}")

            # ── Push to HuggingFace Hub ──────────────────────────────────────
            if hf_push_fn is not None and (epoch + 1) % hf_push_every == 0:
                try:
                    hf_push_fn(self.model, "m3", epoch + 1)
                    print(f"  [HF] Pushed M3 epoch {epoch+1} checkpoint.")
                except Exception as e:
                    print(f"  [HF] M3 push failed (non-fatal): {e}")

            # ── OOM FIX: delete previous epoch checkpoint to free disk ────────
            if epoch >= 1:
                old_ckpt = os.path.join(
                    C.CHECKPOINT_DIR, f"m3_epoch{epoch:02d}.pt")
                if os.path.exists(old_ckpt):
                    os.remove(old_ckpt)

            # ── OOM FIX: free GPU memory after every epoch ───────────────────
            gc.collect()
            torch.cuda.empty_cache()

        return best_val
