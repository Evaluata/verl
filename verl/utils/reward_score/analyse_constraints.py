"""
Analyze instruction coverage in preprocessed Dolci IF dataset.
"""
import pandas as pd
from collections import Counter
import argparse

def analyze_parquet(path):
    df = pd.read_parquet(path)

    print(f"=== FILE: {path} ===")
    print(f"Total rows: {len(df)}")
    print(f"Columns: {df.columns.tolist()}\n")

    # Look at first row structure
    row = df.iloc[0]
    print("=== SAMPLE ROW STRUCTURE ===")
    print(f"reward_model type: {type(row['reward_model'])}")
    print(f"reward_model keys: {row['reward_model'].keys() if isinstance(row['reward_model'], dict) else 'N/A'}")

    gt = row['reward_model'].get('ground_truth') if isinstance(row['reward_model'], dict) else None
    print(f"ground_truth type: {type(gt)}")
    print(f"ground_truth: {gt}")
    print()

    # Extract all instruction_ids
    all_instruction_ids = []
    missing_gt = 0

    for _, row in df.iterrows():
        rm = row['reward_model']
        if not isinstance(rm, dict):
            missing_gt += 1
            continue

        gt = rm.get('ground_truth')
        if gt is None:
            missing_gt += 1
            continue

        # ground_truth should be a dict with 'instruction_id' key
        if isinstance(gt, dict):
            inst_ids = gt.get('instruction_id', [])
            # Handle both lists and numpy arrays
            if hasattr(inst_ids, '__iter__') and not isinstance(inst_ids, str):
                all_instruction_ids.extend(list(inst_ids))
        else:
            print(f"Unexpected gt type: {type(gt)} -> {gt}")
            missing_gt += 1

    print(f"=== INSTRUCTION ID COVERAGE ===")
    print(f"Rows with missing/invalid ground_truth: {missing_gt}")
    print(f"Total instruction occurrences: {len(all_instruction_ids)}")
    print(f"Unique instruction types: {len(set(all_instruction_ids))}")
    print()

    for inst_id, count in Counter(all_instruction_ids).most_common():
        print(f"{count:5d}  {inst_id}")

    return set(all_instruction_ids)


def check_coverage(instruction_ids):
    """Check which instructions are covered by dolci_if_reward.py"""
    from dolci_zero_rl_if import INSTRUCTION_HANDLERS

    print("\n=== COVERAGE CHECK ===")
    covered = []
    missing = []

    for inst_id in sorted(instruction_ids):
        if inst_id in INSTRUCTION_HANDLERS:
            covered.append(inst_id)
        else:
            missing.append(inst_id)

    print(f"Covered: {len(covered)}/{len(instruction_ids)}")
    if missing:
        print(f"\nMISSING HANDLERS:")
        for m in missing:
            print(f"  - {m}")
    else:
        print("All instructions have handlers!")

    return missing


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="/tier1/_q4/evaluation/birdBrain/verl/data/dolci_zero_rl_if")
    args = parser.parse_args()

    import os
    train_path = os.path.join(args.data_dir, "train.parquet")
    test_path = os.path.join(args.data_dir, "test.parquet")

    all_ids = set()

    if os.path.exists(train_path):
        all_ids |= analyze_parquet(train_path)
    if os.path.exists(test_path):
        all_ids |= analyze_parquet(test_path)

    if all_ids:
        check_coverage(all_ids)