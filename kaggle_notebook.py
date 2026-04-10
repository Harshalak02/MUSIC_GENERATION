# ╔══════════════════════════════════════════════════════════════╗
# ║   CINEMATIC MUSIC DESCRIPTOR - KAGGLE NOTEBOOK              ║
# ║   Paste each section as a separate code cell                ║
# ╚══════════════════════════════════════════════════════════════╝

# ══════════════════════════════════════════════════════════════
# CELL 1 — Install dependencies
# ══════════════════════════════════════════════════════════════
import subprocess, sys, os, gc

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

def pip(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

pip("transformers==4.40.0")
pip("huggingface_hub==0.22.2")
pip("wandb==0.16.6")
pip("scikit-learn")
pip("scipy")

print("✓ Packages installed")

# ══════════════════════════════════════════════════════════════
# CELL 2 — Copy source files from attached dataset to /kaggle/working
# ══════════════════════════════════════════════════════════════
import shutil

WORK = "/kaggle/working"
# Adjust SRC_DATASET to wherever you uploaded the cinematic-music-v3.zip
# as a Kaggle dataset (it will appear under /kaggle/input/).
SRC_DATASET = "/kaggle/input/cinematic-music-src"

for fname in ["config.py", "data_utils.py", "hf_utils.py",
              "models.py", "trainer.py", "train.py"]:
    src = os.path.join(SRC_DATASET, fname)
    dst = os.path.join(WORK, fname)
    if os.path.exists(src):
        shutil.copy(src, dst)
    else:
        print(f"⚠  {fname} not found in {SRC_DATASET} — check dataset path")

sys.path.insert(0, WORK)
os.chdir(WORK)
print("✓ Source files ready in", WORK)

# ══════════════════════════════════════════════════════════════
# CELL 3 — Sanity-check: confirm fixes are present
#           (they are already baked in; this cell just verifies)
# ══════════════════════════════════════════════════════════════
with open(f"{WORK}/trainer.py") as f:
    src = f.read()
assert "vec_m1.shape[0]" in src, \
    "❌ Fix missing: vecs → vec_m1 in print_sample_predictions_m3"
print("✓ trainer.py  — vec_m1.shape[0] fix present")

with open(f"{WORK}/train.py") as f:
    src = f.read()
assert "module1.cpu()  # keep only MLM head on GPU during Phase 2a" in src, \
    "❌ Fix missing: module1.cpu() before MLM model creation"
print("✓ train.py    — module1.cpu() before MLM fix present")
assert "Removed stale E2E ckpt" in src, \
    "❌ Fix missing: E2E disk-OOM cleanup"
print("✓ train.py    — E2E epoch checkpoint cleanup present")

# ══════════════════════════════════════════════════════════════
# CELL 4 — Run training
#
# Edit the RUN_* flags below to skip phases you've already done.
# When a phase is False the script loads its checkpoint from
# /kaggle/working/checkpoints/ (local) or downloads from HF.
#
# Full fresh run  → leave everything True.
# Resume from 2b  → set RUN_M1_MLM=False only.
# Resume from 3a  → set RUN_M1_MLM=False, RUN_M1_FINETUNE=False,
#                       RUN_M1_REGRESS=False.
# ══════════════════════════════════════════════════════════════

# These names match the RUN_* variables at the top of train.py exactly.
_flags = dict(
    RUN_M1_MLM      = True,   # Phase 2a  – domain-adaptive MLM
    RUN_M1_FINETUNE = True,   # Phase 2b  – classification heads
    RUN_M1_REGRESS  = True,   # Phase 2c  – regression heads
    RUN_M2_PRETRAIN = True,   # Phase 3a  – masked sequence pretrain
    RUN_M2_FINETUNE = True,   # Phase 3b  – cross-scene finetune
    RUN_M3          = True,   # Phase 4   – music descriptor heads
    RUN_E2E         = True,   # Phase 5   – end-to-end M2+M3 finetune

    HF_PUSH_EVERY_PHASE = True,   # push to HF after each phase completes
    EVAL_AFTER_PHASE    = True,   # run test-set eval after each module
    HF_PUSH_EVERY_EPOCH = 2,      # mid-training push cadence (0 = off)
)

# ── Hotfix: patch train.py source before exec() ─────────────────────────────
# Fixes device mismatch in M1 cache extraction: the original code sends
# input_ids/attention_mask to GPU while module1 is already on CPU.
# Solution: bounce module1 back to GPU just for caching, then free VRAM for M2.
train_src = open(f"{WORK}/train.py").read()

_OLD_CACHE = (
    '    print("\\n[CACHE] Extracting Module1 scene vectors for all splits\\u2026")\n'
    '    module1.eval()\n'
    '    m1_cache = {}\n'
    '    for split_name, split_movies in [("train", train_m), ("val", val_m),\n'
    '                                      ("test",  test_m)]:\n'
    '        split_ds = D.SceneDataset(split_movies, tokenizer)\n'
    '        ldr      = D.get_dataloader(split_ds, batch_size=32, shuffle=False)\n'
    '        item_idx = 0\n'
    '        with torch.no_grad():\n'
    '            for batch in ldr:\n'
    '                ids  = batch["input_ids"].to(device)\n'
    '                mask = batch["attention_mask"].to(device)\n'
    '                vecs = module1.get_scene_vector(ids, mask)'
)
_NEW_CACHE = (
    '    print("\\n[CACHE] Extracting Module1 scene vectors for all splits\\u2026")\n'
    '    module1.to(device)  # bounce to GPU for fast inference\n'
    '    module1.eval()\n'
    '    m1_cache = {}\n'
    '    for split_name, split_movies in [("train", train_m), ("val", val_m),\n'
    '                                      ("test",  test_m)]:\n'
    '        split_ds = D.SceneDataset(split_movies, tokenizer)\n'
    '        ldr      = D.get_dataloader(split_ds, batch_size=32, shuffle=False)\n'
    '        item_idx = 0\n'
    '        with torch.no_grad():\n'
    '            for batch in ldr:\n'
    '                ids  = batch["input_ids"].to(device)\n'
    '                mask = batch["attention_mask"].to(device)\n'
    '                vecs = module1.get_scene_vector(ids, mask)'
)
_OLD_SAVE = (
    '    D.save_vector_cache(m1_cache, M1_CACHE_PATH)\n'
    'else:\n'
    '    print("[CACHE] Loading existing M1 cache\\u2026")'
)
_NEW_SAVE = (
    '    D.save_vector_cache(m1_cache, M1_CACHE_PATH)\n'
    '    module1.cpu(); gc.collect(); torch.cuda.empty_cache()\n'
    '    print("[OOM] Module1 returned to CPU. GPU cache cleared.")\n'
    'else:\n'
    '    print("[CACHE] Loading existing M1 cache\\u2026")'
)

if _OLD_CACHE in train_src:
    train_src = train_src.replace(_OLD_CACHE, _NEW_CACHE)
    train_src = train_src.replace(_OLD_SAVE,  _NEW_SAVE)
    print("✓ Hotfix applied: M1 cache will run on GPU then release VRAM")
else:
    print("⚠ Hotfix pattern not matched — train.py already patched or changed")

exec(compile(train_src, f"{WORK}/train.py", "exec"),
     {**_flags, "__file__": f"{WORK}/train.py"})
