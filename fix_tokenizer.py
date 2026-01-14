from transformers import AutoTokenizer
import json
from pathlib import Path

# Fix tokenizer
tokenizer = AutoTokenizer.from_pretrained("/tier1/_q4/evaluation/birdBrain/verl/models/nano_225")
tokenizer.pad_token = None
tokenizer.pad_token_id = None
tokenizer.save_pretrained("/tier1/_q4/evaluation/birdBrain/verl/models/nano_225")

# Verify the config is clean
config_path = Path("/tier1/_q4/evaluation/birdBrain/verl/models/nano_225/config.json")
config = json.loads(config_path.read_text())
config["pad_token_id"] = None
config_path.write_text(json.dumps(config, indent=2))