# preprocess_dpo_for_grpo.py
import argparse
import os
import datasets


def extract_prompt(messages):
    """Extract conversation up to (excluding) final assistant response."""
    if not messages:
        return []

    if messages[-1]["role"] == "assistant":
        return messages[:-1]

    return messages


def is_valid_conversation(messages):
    """Verify roles alternate properly."""
    if not messages:
        return False

    for i in range(len(messages) - 1):
        if messages[i]["role"] == messages[i+1]["role"]:
            return False

    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", default="allenai/Dolci-Instruct-DPO")
    parser.add_argument("--local_save_dir", default="~/data/dolci_prompts")
    parser.add_argument("--val_split_ratio", type=float, default=0.05)
    args = parser.parse_args()

    dataset = datasets.load_dataset(args.dataset_name, split="train")

    def process_fn(example, idx):
        prompt = extract_prompt(example["chosen"])

        return {
            "data_source": args.dataset_name,
            "prompt": prompt,
            "reward_model": {"style": "model"},
            "extra_info": {
                "index": idx,
                "prompt_id": example.get("prompt_id", f"{idx}"),
            },
        }

    processed = dataset.map(function=process_fn, with_indices=True)

    # Filter out any malformed conversations
    before_count = len(processed)
    processed = processed.filter(lambda x: is_valid_conversation(x["prompt"]))
    after_count = len(processed)

    if before_count > after_count:
        print(f"Filtered out {before_count - after_count} malformed examples")

    split_dataset = processed.train_test_split(test_size=args.val_split_ratio, seed=42)

    os.makedirs(os.path.expanduser(args.local_save_dir), exist_ok=True)

    train_path = os.path.join(os.path.expanduser(args.local_save_dir), "train.parquet")
    val_path = os.path.join(os.path.expanduser(args.local_save_dir), "validation.parquet")

    split_dataset["train"].to_parquet(train_path)
    split_dataset["test"].to_parquet(val_path)

    print(f"Train: {len(split_dataset['train'])} samples -> {train_path}")
    print(f"Val: {len(split_dataset['test'])} samples -> {val_path}")