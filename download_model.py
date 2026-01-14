from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "/tier1/_q4/evaluation/birdBrain/verl/models/Mistral-Small-24B-Instruct-2501"

model = AutoModelForCausalLM.from_pretrained(
    "mistralai/Mistral-Small-24B-Instruct-2501",
    torch_dtype="auto",
    cache_dir=model_path
)

tokenizer = AutoTokenizer.from_pretrained(
    "mistralai/Mistral-Small-24B-Instruct-2501",
    cache_dir=model_path
)

print(f"Model cached to {model_path}")