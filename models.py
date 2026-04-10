"""
models.py  –  Module 1, 2 and 3 architectures.

Module1  : RoBERTa-based local scene encoder with multi-task heads
Module2  : Cross-scene context transformer (trained from scratch)
Module3  : Music descriptor prediction heads
           – accepts either 768-dim (M2 only) or 1536-dim (M1+M2 concat)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import RobertaModel
import math

import config as C


# ─────────────────────────────────────────────────────
#  Shared building blocks
# ─────────────────────────────────────────────────────

class MLP(nn.Module):
    """Two-layer MLP with LayerNorm + ReLU + Dropout."""
    def __init__(self, in_dim, hidden_dim, out_dim, dropout=C.DROPOUT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class FocalBCELoss(nn.Module):
    """Focal Binary Cross-Entropy — down-weights easy negatives for multi-label."""
    def __init__(self, gamma=C.M3_FOCAL_GAMMA):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        bce   = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt    = torch.where(targets == 1, probs, 1 - probs)
        focal = ((1 - pt) ** self.gamma) * bce
        return focal.mean()


def label_smoothed_ce(logits, targets, weight=None, smoothing=C.M3_LABEL_SMOOTHING):
    """Cross-entropy with optional per-class weights and label smoothing."""
    n_cls = logits.size(-1)
    with torch.no_grad():
        smooth_targets = torch.full_like(logits, smoothing / (n_cls - 1))
        smooth_targets.scatter_(-1, targets.unsqueeze(-1), 1.0 - smoothing)
    log_prob = F.log_softmax(logits, dim=-1)
    loss = -(smooth_targets * log_prob).sum(dim=-1)   # (N,)

    if weight is not None:
        # Apply per-sample weight based on true class
        w = weight.to(logits.device)[targets]          # (N,)
        loss = loss * w

    return loss.mean()


def weighted_ce(logits, targets, weight=None):
    """Plain cross-entropy with optional class weights (no label smoothing)."""
    if weight is not None:
        weight = weight.to(logits.device)
    return F.cross_entropy(logits, targets, weight=weight)


# ─────────────────────────────────────────────────────
#  Ordinal cross-entropy loss
#
#  For 1–10 ordinal scales (tension, arousal): each level k is represented
#  as a cumulative binary problem — "is score >= k?" for k=1..K-1.
#  This lets the model learn that level 7 is closer to 8 than to 1.
#  Input: logits (N, K-1) from K-1 sigmoid outputs; targets (N,) in 0..K-1.
# ─────────────────────────────────────────────────────

class OrdinalHead(nn.Module):
    """
    MLP head that outputs K-1 logits for K ordinal classes.
    Monotonicity is encouraged (but not enforced) by initialising
    biases in decreasing order.
    """
    def __init__(self, in_dim, n_levels, hidden_dim=128):
        super().__init__()
        self.n_levels = n_levels
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(C.DROPOUT),
            nn.Linear(hidden_dim, n_levels - 1),
        )
        # Bias init: decreasing so P(>= k) decreases with k at init
        with torch.no_grad():
            self.net[-1].bias.copy_(
                torch.linspace(2.0, -2.0, n_levels - 1))

    def forward(self, x):
        return self.net(x)   # (N, K-1) logits — no sigmoid here

    @staticmethod
    def loss(logits, targets):
        """
        Cumulative-link loss.
        logits  : (N, K-1) — one logit per cumulative threshold
        targets : (N,)     — class index in 0..K-1
        """
        K     = logits.shape[1] + 1
        N     = logits.shape[0]
        device = logits.device

        # Build binary targets: label_ij = 1 if targets[i] >= j+1
        j       = torch.arange(1, K, device=device).unsqueeze(0)   # (1, K-1)
        tgt_bin = (targets.unsqueeze(1) >= j).float()               # (N, K-1)

        # BCE across all thresholds
        return F.binary_cross_entropy_with_logits(logits, tgt_bin)

    @staticmethod
    def predict(logits):
        """Return expected class index: sum of P(>= k) gives E[rank]."""
        probs = torch.sigmoid(logits)        # (N, K-1)
        return probs.sum(dim=-1).round().long()   # (N,)


# ─────────────────────────────────────────────────────
#  MODULE 1  –  Local Scene Encoder
# ─────────────────────────────────────────────────────

class Module1(nn.Module):
    """
    RoBERTa backbone + multi-task heads.
    Class weights injected at loss-computation time — no data is dropped.
    """

    def __init__(self):
        super().__init__()
        self.roberta = RobertaModel.from_pretrained(C.ROBERTA_MODEL)
        # OOM FIX: gradient checkpointing trades compute for activation memory
        # (~40% less activation RAM during backward pass on T4)
        self.roberta.gradient_checkpointing_enable()
        hidden = C.HIDDEN_DIM

        # Classification heads
        self.head_emotional_valence      = MLP(hidden, 256, len(C.EMOTIONAL_VALENCE_CLASSES))
        self.head_conflict_nature        = MLP(hidden, 256, len(C.CONFLICT_NATURE_CLASSES))
        self.head_acoustic_space         = MLP(hidden, 256, len(C.ACOUSTIC_SPACE_CLASSES))
        self.head_reality_layer          = MLP(hidden, 256, len(C.REALITY_LAYER_CLASSES))
        self.head_score_dynamic_shape    = MLP(hidden, 256, len(C.SCORE_DYNAMIC_SHAPE_CLASSES))
        self.head_scene_interaction_tone = MLP(hidden, 256, len(C.SCENE_INTERACTION_TONE_CLASSES))

        # Multi-label head
        self.head_emotion_tags = MLP(hidden, 256, len(C.EMOTION_TAGS))

        # Regression heads
        self.head_pacing_intensity = MLP(hidden, 128, 1)
        self.head_action_intensity = MLP(hidden, 128, 1)
        self.head_scene_tension    = MLP(hidden, 128, 1)
        self.head_scene_arousal    = MLP(hidden, 128, 1)

    # ── Freezing helpers ──────────────────────────────────────

    def freeze_backbone(self, n_unfreeze_top=C.M1_UNFREEZE_TOP_N):
        for p in self.roberta.parameters():
            p.requires_grad = False
        for layer in self.roberta.encoder.layer[-n_unfreeze_top:]:
            for p in layer.parameters():
                p.requires_grad = True
        for p in self.roberta.embeddings.parameters():
            p.requires_grad = True

    def unfreeze_all(self):
        for p in self.roberta.parameters():
            p.requires_grad = True

    # ── Forward ───────────────────────────────────────────────

    def get_scene_vector(self, input_ids, attention_mask):
        out = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0, :]   # (B, 768)

    def forward(self, input_ids, attention_mask):
        cls = self.get_scene_vector(input_ids, attention_mask)
        return {
            "scene_vector"           : cls,
            "emotional_valence"      : self.head_emotional_valence(cls),
            "conflict_nature"        : self.head_conflict_nature(cls),
            "acoustic_space"         : self.head_acoustic_space(cls),
            "reality_layer"          : self.head_reality_layer(cls),
            "score_dynamic_shape"    : self.head_score_dynamic_shape(cls),
            "scene_interaction_tone" : self.head_scene_interaction_tone(cls),
            "emotion_tags"           : self.head_emotion_tags(cls),
            "pacing_intensity"       : self.head_pacing_intensity(cls),
            "action_intensity"       : self.head_action_intensity(cls),
            "scene_tension_raw"      : self.head_scene_tension(cls),
            "scene_arousal"          : self.head_scene_arousal(cls),
        }

    def compute_loss(self, preds, batch, class_weights=None):
        """
        class_weights: dict mapping head name → FloatTensor of shape (n_classes,)
        All scenes are used; rare classes get higher gradient via class weights.
        """
        losses = {}
        cw = class_weights or {}

        # Weighted cross-entropy (no label smoothing on M1 — keeps gradients clean)
        for name in ["emotional_valence", "conflict_nature", "acoustic_space",
                     "reality_layer", "score_dynamic_shape", "scene_interaction_tone"]:
            losses[name] = weighted_ce(preds[name], batch[name],
                                       weight=cw.get(name))

        # Multi-label BCE (emotion_tags are fairly balanced — no focal needed)
        losses["emotion_tags"] = F.binary_cross_entropy_with_logits(
            preds["emotion_tags"], batch["emotion_tags"])

        # Regression MSE (2x weight as per plan)
        for name in ["pacing_intensity", "action_intensity",
                     "scene_tension_raw", "scene_arousal"]:
            losses[name] = 2.0 * F.mse_loss(preds[name], batch[name])

        total = sum(losses.values())
        return total, losses


# ─────────────────────────────────────────────────────
#  MODULE 2  –  Cross-Scene Context Transformer
# ─────────────────────────────────────────────────────

class ScenePositionalEncoding(nn.Module):
    """
    Learnable positional encoding: scene_index only.

    arc_position and transition_type were removed because they are also
    prediction targets of Module2. Feeding them as inputs causes perfect
    label leakage (M2 just reads back what it was given → F1=1.000 on
    those heads, zero real learning). Using only scene_idx also makes
    training and inference consistent — at inference on a raw unseen
    script we have no ground-truth arc/transition labels.
    """
    def __init__(self, hidden_dim=C.HIDDEN_DIM, max_scenes=C.M2_MAX_SCENES):
        super().__init__()
        self.scene_idx_emb = nn.Embedding(max_scenes + 1, hidden_dim)
        self.dropout       = nn.Dropout(C.DROPOUT)

    def forward(self, scene_idx, arc_pos=None, trans_type=None):
        # arc_pos and trans_type accepted but ignored — kept for call-site
        # compatibility so no changes needed anywhere else.
        return self.dropout(self.scene_idx_emb(scene_idx))


class Module2(nn.Module):
    """
    4-layer transformer over a full movie sequence of 768-dim scene vectors.
    Ordinal heads for tension_level and arousal_level (OrdinalHead).
    """

    # Number of ordinal levels for tension / arousal (raw 1–10, 0-indexed 0–9)
    N_ORDINAL = 10

    def __init__(self):
        super().__init__()
        hidden = C.HIDDEN_DIM

        self.input_proj = nn.Linear(hidden, hidden)
        self.pos_enc    = ScenePositionalEncoding(hidden)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=C.M2_N_HEADS,
            dim_feedforward=C.M2_FFN_DIM,
            dropout=C.DROPOUT,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=C.M2_N_LAYERS,
            norm=nn.LayerNorm(hidden),
        )

        # Masked scene reconstruction
        self.mask_token  = nn.Parameter(torch.randn(hidden))
        self.reconstruct = nn.Linear(hidden, hidden)

        # Classification / binary heads
        self.head_arc_pos    = MLP(hidden, 256, len(C.NARRATIVE_ARC_CLASSES))
        self.head_foreshadow = MLP(hidden, 256, len(C.FORESHADOWING_CLASSES))
        self.head_transition = MLP(hidden, 256, len(C.TRANSITION_CLASSES))
        self.head_shift      = MLP(hidden, 128, 1)

        # Regression head (continuous valence)
        self.head_valence = MLP(hidden, 128, 1)

        # Ordinal heads for tension and arousal (10 levels → 9 thresholds)
        self.head_tension = OrdinalHead(hidden, self.N_ORDINAL, hidden_dim=128)
        self.head_arousal = OrdinalHead(hidden, self.N_ORDINAL, hidden_dim=128)

    def forward(self, vectors, scene_idx, arc_pos, trans_type,
                padding_mask=None, masked_indices=None):
        x = self.input_proj(vectors)

        if masked_indices is not None:
            x_masked = x.clone()
            for (bi, si) in masked_indices:
                x_masked[bi, si] = self.mask_token
            x = x_masked

        x = x + self.pos_enc(scene_idx, arc_pos, trans_type)
        h = self.transformer(x, src_key_padding_mask=padding_mask)

        return {
            "context_vectors"         : h,
            "reconstructed"           : self.reconstruct(h),
            "narrative_arc_position"  : self.head_arc_pos(h),
            "foreshadowing_type"      : self.head_foreshadow(h),
            "transition_type"         : self.head_transition(h),
            "emotional_shift_trigger" : self.head_shift(h),
            "scene_valence_continuous": torch.sigmoid(self.head_valence(h)),  # target is normalised [0,1]
            # Ordinal: raw logits (B, N, K-1)
            "tension_logits"          : self.head_tension(h),
            "arousal_logits"          : self.head_arousal(h),
        }

    def compute_loss(self, preds, batch, original_vectors=None,
                     masked_indices=None, class_weights=None):
        losses = {}
        cw = class_weights or {}

        # Masked scene reconstruction
        if original_vectors is not None and masked_indices is not None:
            recon      = preds["reconstructed"]
            recon_loss = 0.0
            for (bi, si) in masked_indices:
                recon_loss += F.mse_loss(recon[bi, si], original_vectors[bi, si])
            if masked_indices:
                losses["reconstruction"] = 2.0 * recon_loss / len(masked_indices)

        # Valid (non-padded) mask: True = valid position
        valid = ~batch["padding_mask"]   # (B, N)

        def masked_ce(logit, target, weight=None):
            return weighted_ce(logit[valid], target[valid], weight=weight)

        def masked_bce(pred, target):
            return F.binary_cross_entropy_with_logits(pred[valid], target[valid])

        def masked_mse(pred, target):
            return F.mse_loss(pred[valid], target[valid])

        def masked_ordinal(logits, target):
            # logits: (B, N, K-1)  target: (B, N)
            return OrdinalHead.loss(logits[valid], target[valid])

        losses["narrative_arc_position"]   = masked_ce(
            preds["narrative_arc_position"], batch["narrative_arc_position"],
            weight=cw.get("narrative_arc_position"))
        losses["foreshadowing_type"]       = masked_ce(
            preds["foreshadowing_type"], batch["foreshadowing_type"],
            weight=cw.get("foreshadowing_type"))
        losses["transition_type"]          = masked_ce(
            preds["transition_type"],
            batch.get("transition_type", batch.get("trans_type")),
            weight=cw.get("transition_type"))
        losses["emotional_shift_trigger"]  = masked_bce(
            preds["emotional_shift_trigger"], batch["emotional_shift_trigger"])
        losses["scene_valence_continuous"] = 2.0 * masked_mse(
            preds["scene_valence_continuous"], batch["scene_valence_continuous"])

        # Ordinal losses for tension and arousal
        losses["tension_level"] = 2.0 * masked_ordinal(
            preds["tension_logits"], batch["tension_level_raw"])
        losses["arousal_level"] = 2.0 * masked_ordinal(
            preds["arousal_logits"], batch["arousal_level_raw"])

        total = sum(losses.values())
        return total, losses


# ─────────────────────────────────────────────────────
#  MODULE 3  –  Music Descriptor Heads
# ─────────────────────────────────────────────────────

class M1M2GatedFusion(nn.Module):
    """
    Fuses the local M1 scene vector and the contextual M2 vector using a
    learned gate: for each dimension, the gate decides how much to take
    from M1 (local detail) vs M2 (narrative context).

    Why not plain concat?  A raw 1536-dim concat doubles the parameter
    count of every downstream MLP and treats both vectors symmetrically.
    A gate lets the model learn per-task routing:
      - rhythm_style / dynamic_shape → lean on M1 (sharp local texture)
      - foreshadowing / tension arc  → lean on M2 (narrative context)
      - musical_valence              → blend both

    Output dim is still 768 so all downstream head MLPs stay unchanged.
    """
    def __init__(self, hidden_dim=C.HIDDEN_DIM):
        super().__init__()
        # Project M2 context so it's in the same space as M1
        self.m2_proj  = nn.Linear(hidden_dim, hidden_dim)
        # Gate: takes [m1 | m2_proj] → scalar per dimension in [0,1]
        # 0 = take M1 fully, 1 = take M2 fully
        self.gate     = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )
        self.norm     = nn.LayerNorm(hidden_dim)

    def forward(self, m1_vec, m2_vec):
        """
        m1_vec : (N, 768)  – raw M1 scene vector (local)
        m2_vec : (N, 768)  – M2 context vector (narrative)
        returns : (N, 768) – gated fusion
        """
        m2_p  = self.m2_proj(m2_vec)
        gate  = self.gate(torch.cat([m1_vec, m2_p], dim=-1))   # (N, 768)
        fused = gate * m2_p + (1 - gate) * m1_vec              # (N, 768)
        return self.norm(fused)


class Module3(nn.Module):
    """
    Takes BOTH M1 local vector and M2 context vector, fuses them with a
    learned gate (M1M2GatedFusion), then runs 8 independent MLP heads.

    Why both vectors?
      M1 preserves sharp local scene texture (is this scene arrhythmic
      silence or a driving pulse?). M2 smooths that into narrative context
      (this is the 3rd escalation in a tension arc). Music needs both:
      tempo/orchestration care about local energy; harmonic style and
      dynamic shape care about narrative position.

    forward() accepts either:
      - (m1_vec, m2_vec) as two separate tensors  [standard path]
      - a single pre-fused tensor of shape (N, 768) [legacy / E2E path]
    """

    def __init__(self):
        super().__init__()
        hidden = C.HIDDEN_DIM   # 768

        self.fusion = M1M2GatedFusion(hidden)

        self.head_tempo          = MLP(hidden, 256, 1)
        self.head_musical_val    = MLP(hidden, 256, 1)
        self.head_tonality       = MLP(hidden, 256, len(C.TONALITY_CLASSES))
        self.head_harmonic_style = MLP(hidden, 256, len(C.HARMONIC_STYLE_CLASSES))
        self.head_orchestration  = MLP(hidden, 256, len(C.ORCHESTRATION_CLASSES))
        self.head_dynamic_shape  = MLP(hidden, 256, len(C.DYNAMIC_SHAPE_M4_CLASSES))
        self.head_rhythm_style   = MLP(hidden, 256, len(C.RHYTHM_STYLE_CLASSES))
        self.head_texture        = MLP(hidden, 256, len(C.TEXTURE_CLASSES))

        self.focal_bce = FocalBCELoss(gamma=C.M3_FOCAL_GAMMA)
        self.weights   = C.M3_LOSS_WEIGHTS

    def forward(self, m1_vec, m2_vec=None):
        """
        m1_vec : (N, 768)  M1 local vector  — OR pre-fused vector if m2_vec is None
        m2_vec : (N, 768)  M2 context vector (optional for legacy callers)
        """
        if m2_vec is not None:
            x = self.fusion(m1_vec, m2_vec)
        else:
            # Legacy path: single pre-fused or M2-only vector passed in
            x = m1_vec

        return {
            "tempo_bpm"        : torch.sigmoid(self.head_tempo(x)),
            "musical_valence"  : torch.sigmoid(self.head_musical_val(x)),  # target is normalise()d to [0,1]
            "tonality"         : self.head_tonality(x),
            "harmonic_style"   : self.head_harmonic_style(x),
            "orchestration"    : self.head_orchestration(x),
            "dynamic_shape_m4" : self.head_dynamic_shape(x),
            "rhythm_style"     : self.head_rhythm_style(x),
            "texture"          : self.head_texture(x),
        }

    def compute_loss(self, preds, batch, class_weights=None):
        losses = {}
        cw = class_weights or {}

        losses["tempo_bpm"] = self.weights["tempo_bpm"] * F.mse_loss(
            preds["tempo_bpm"], batch["tempo_bpm"])
        losses["musical_valence"] = self.weights["musical_valence"] * F.mse_loss(
            preds["musical_valence"], batch["musical_valence"])

        for name in ["tonality", "harmonic_style", "dynamic_shape_m4",
                     "rhythm_style", "texture"]:
            losses[name] = self.weights[name] * label_smoothed_ce(
                preds[name], batch[name], weight=cw.get(name))

        losses["orchestration"] = self.weights["orchestration"] * self.focal_bce(
            preds["orchestration"], batch["orchestration"])

        total = sum(losses.values())
        return total, losses


# ─────────────────────────────────────────────────────
#  Full pipeline wrapper (inference)
# ─────────────────────────────────────────────────────

class CinematicMusicModel(nn.Module):
    """Module1 + Module2 + Module3 combined for inference on raw movie scripts."""

    def __init__(self):
        super().__init__()
        self.module1 = Module1()
        self.module2 = Module2()
        self.module3 = Module3()   # gated fusion built-in; no in_dim arg needed

    def forward(self, movie_inputs):
        """
        movie_inputs: list of (input_ids, attention_mask) per scene.
        Returns (m2_out, m3_out) dicts.
        """
        scene_vecs = []
        for ids, mask in movie_inputs:
            with torch.no_grad():
                vec = self.module1.get_scene_vector(
                    ids.unsqueeze(0), mask.unsqueeze(0))
            scene_vecs.append(vec)

        m1_stack = torch.cat(scene_vecs, dim=0)       # (N, 768)
        vectors  = m1_stack.unsqueeze(0)              # (1, N, 768)
        n        = vectors.shape[1]
        device   = vectors.device

        # Only scene_idx needed — arc_pos/trans_type removed from pos encoding
        scene_idx = torch.arange(n).unsqueeze(0).to(device)

        m2_out   = self.module2(vectors, scene_idx)
        ctx_vecs = m2_out["context_vectors"].squeeze(0)   # (N, 768)

        # Gated fusion: M3 receives both M1 local and M2 context vectors
        m3_out = self.module3(m1_stack, ctx_vecs)
        return m2_out, m3_out
