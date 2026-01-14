#!/usr/bin/env python3
"""Batch consolidate FSDP checkpoints and merge LoRA adapters."""

import subprocess
from pathlib import Path

def find_unconsolidated_checkpoints(base_dir):
    """Find actor dirs that need consolidation."""
    base_path = Path(base_dir)

    for checkpoint_dir in sorted(
        base_path.glob("global_step_*/actor"),
        key=lambda p: int(p.parent.name.split("_")[-1]),
        reverse=True # sort from latest first to save some time
        ):
        complete_marker = checkpoint_dir / ".complete"
        if complete_marker.exists():
            continue

        if not (checkpoint_dir / "fsdp_config.json").exists():
            continue

        yield checkpoint_dir

def consolidate_checkpoint(actor_dir):
    """Run FSDP merger then LoRA merger."""
    target_dir = actor_dir.parent / f"{actor_dir.parent.name}_hf"

    # Step 1: Consolidate FSDP shards
    cmd = [
        "python", "-m", "verl.model_merger", "merge",
        "--backend", "fsdp",
        "--local_dir", str(actor_dir),
        "--target_dir", str(target_dir)
    ]

    print(f"\n==> Consolidating FSDP shards: {actor_dir}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"FAILED: {actor_dir}")
        print(result.stderr)
        return False

    # Step 2: Merge LoRA adapters if they exist
    lora_dir = actor_dir / "lora_adapter"
    if lora_dir.exists() and (lora_dir / "adapter_model.safetensors").exists():
        print(f"==> Merging LoRA adapters from {lora_dir}")
        merge_lora(target_dir, lora_dir)

    (actor_dir / ".complete").touch()
    print(f"✓ Done: {target_dir}")
    return True

def merge_lora(base_model_dir, lora_dir):
    """Merge LoRA adapters into base model using PEFT."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    # Load base model
    print(f"  Loading base model from {base_model_dir}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_dir,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    # Load and merge LoRA
    print(f"  Loading LoRA from {lora_dir}")
    model = PeftModel.from_pretrained(model, lora_dir)

    print("  Merging LoRA weights...")
    model = model.merge_and_unload()

    # Save merged model
    print(f"  Saving merged model to {base_model_dir}")
    model.save_pretrained(base_model_dir)

    # Tokenizer should already be there, but ensure it's saved
    tokenizer = AutoTokenizer.from_pretrained(base_model_dir)
    tokenizer.save_pretrained(base_model_dir)

    del model
    torch.cuda.empty_cache()

if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python consolidate_all.py <base_dir>")
        sys.exit(1)

    base_dir = sys.argv[1]
    checkpoints = list(find_unconsolidated_checkpoints(base_dir))

    if not checkpoints:
        print("No unconsolidated checkpoints found.")
        sys.exit(0)

    print(f"Found {len(checkpoints)} checkpoints to consolidate")

    for ckpt in checkpoints:
        consolidate_checkpoint(ckpt)