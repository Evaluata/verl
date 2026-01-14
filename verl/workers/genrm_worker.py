"""
Generative Reward Model (GenRM) Worker for verl.

This worker implements support for generative reward models like
nvidia/Qwen3-Nemotron-32B-GenRM-Principle that compute rewards by
generating Yes/No tokens and extracting log probability differences.

Unlike standard Bradley-Terry reward models that output scalar logits,
GenRM uses the formula: reward = log_prob("Yes") - log_prob("No")
"""

import datetime
import os
import warnings
from typing import Optional

import numpy as np
import torch
from omegaconf import DictConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

from verl import DataProto
from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
from verl.utils.device import get_device_id, get_nccl_backend
from verl.utils.fs import copy_to_local
from verl.utils.import_utils import import_external_libs
from verl.utils.profiler import DistProfiler, DistProfilerExtension, ProfilerConfig
from verl.utils.config import omega_conf_to_dataclass


class GenRMWorker(Worker, DistProfilerExtension):
    """
    Generative Reward Model Worker.

    This worker handles reward computation for generative reward models that:
    1. Use AutoModelForCausalLM (not classification heads)
    2. Generate Yes/No tokens to score responses
    3. Compute rewards as log_prob(Yes) - log_prob(No)
    4. Support a special 'principle' role in the chat template

    Configuration fields (in addition to standard reward_model config):
        model.principle (str): The evaluation principle (default: "correctness")
        model.yes_token_id (int): Token ID for " Yes" (model-specific)
        model.no_token_id (int): Token ID for " No" (model-specific)
        model.max_new_tokens (int): Max tokens to generate (default: 1)
    """

    def __init__(self, config: DictConfig):
        Worker.__init__(self)

        # Set up profiler
        omega_profiler_config = config.get("profiler", {})
        profiler_config = omega_conf_to_dataclass(omega_profiler_config, dataclass_type=ProfilerConfig)
        if omega_profiler_config.get("tool", None) in ["npu", "nsys", "torch", "torch_memory"]:
            tool_config = omega_conf_to_dataclass(
                omega_profiler_config.get("tool_config", {}).get(omega_profiler_config.get("tool"))
            )
        else:
            tool_config = None
        DistProfilerExtension.__init__(
            self,
            DistProfiler(rank=self.rank, config=profiler_config, tool_config=tool_config),
        )

        self.config = config

        # Initialize distributed if needed
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(
                backend=get_nccl_backend(),
                timeout=datetime.timedelta(seconds=self.config.get("nccl_timeout", 600)),
                init_method=os.environ.get("DIST_INIT_METHOD", None),
            )

        # Register dispatch info for data distribution
        self._register_dispatch_collect_info("reward", dp_rank=self.rank, is_collect=True)

        # GenRM-specific config
        self.principle = config.model.get("principle", "correctness")
        self.yes_token_id = config.model.get("yes_token_id", None)  # Will auto-detect if None
        self.no_token_id = config.model.get("no_token_id", None)    # Will auto-detect if None
        self.max_new_tokens = config.model.get("max_new_tokens", 2048)

        # Normalize micro_batch_size config
        if self.config.micro_batch_size is not None:
            self.config.micro_batch_size //= torch.distributed.get_world_size()
            self.config.micro_batch_size_per_gpu = self.config.micro_batch_size

        # Placeholder for model and tokenizer
        self.model = None
        self.tokenizer = None
        self.input_tokenizer = None  # For decoding policy model outputs

    def _detect_yes_no_token_ids(self):
        """
        Auto-detect the token IDs for " Yes" and " No".

        Different models may have different token IDs for these tokens.
        This method attempts to find them automatically.
        """
        # Try common variations
        yes_candidates = [" Yes", "Yes", " yes", "yes", " YES", "YES"]
        no_candidates = [" No", "No", " no", "no", " NO", "NO"]

        for candidate in yes_candidates:
            tokens = self.tokenizer.encode(candidate, add_special_tokens=False)
            if len(tokens) == 1:
                self.yes_token_id = tokens[0]
                if self.rank == 0:
                    print(f"[GenRM] Detected YES token: '{candidate}' -> {self.yes_token_id}")
                break

        for candidate in no_candidates:
            tokens = self.tokenizer.encode(candidate, add_special_tokens=False)
            if len(tokens) == 1:
                self.no_token_id = tokens[0]
                if self.rank == 0:
                    print(f"[GenRM] Detected NO token: '{candidate}' -> {self.no_token_id}")
                break

        if self.yes_token_id is None or self.no_token_id is None:
            raise ValueError(
                f"Could not auto-detect Yes/No token IDs. "
                f"Please specify model.yes_token_id and model.no_token_id in config. "
                f"For Qwen3 models, typical values are yes_token_id=7414 and no_token_id=2308"
            )

    def _build_model(self, config: DictConfig):
        """Build the generative reward model."""
        use_shm = config.model.get("use_shm", False)
        local_path = copy_to_local(config.model.path, use_shm=use_shm)
        trust_remote_code = config.model.get("trust_remote_code", False)

        self.tokenizer = AutoTokenizer.from_pretrained(
            local_path,
            trust_remote_code=trust_remote_code,
        )

        if config.model.input_tokenizer is not None:
            input_tokenizer_path = copy_to_local(config.model.input_tokenizer, use_shm=use_shm)
            self.input_tokenizer = AutoTokenizer.from_pretrained(
                input_tokenizer_path,
                trust_remote_code=trust_remote_code,
            )
        else:
            self.input_tokenizer = self.tokenizer

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Load to CPU first, we'll move to GPU only during inference
            model = AutoModelForCausalLM.from_pretrained(
                local_path,
                torch_dtype=torch.bfloat16,
                device_map="cpu",  # Load to CPU, not GPU
                trust_remote_code=trust_remote_code,
            )

        model.eval()

        if self.yes_token_id is None or self.no_token_id is None:
            self._detect_yes_no_token_ids()

        return model

    def _move_model_to_gpu(self):
        """Move model to GPU for inference."""
        self.model = self.model.to(get_device_id())
        torch.cuda.empty_cache()


    def _move_model_to_cpu(self):
        """Move model back to CPU to free GPU memory."""
        self.model = self.model.to("cpu")
        torch.cuda.empty_cache()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        """Initialize the GenRM model. Called by the trainer after worker creation."""
        # Import any external libraries specified in config
        import_external_libs(self.config.model.get("external_lib", None))

        self.model = self._build_model(self.config)

        if self.rank == 0:
            print(f"[GenRM] Model loaded: {self.config.model.path}")
            print(f"[GenRM] Principle: {self.principle}")
            print(f"[GenRM] Yes token ID: {self.yes_token_id}")
            print(f"[GenRM] No token ID: {self.no_token_id}")

    def _build_genrm_messages(
        self,
        prompt: str,
        response: str,
        principle: Optional[str] = None
    ) -> list[dict]:
        """
        Build the chat messages with the special 'principle' role.

        Args:
            prompt: The user prompt
            response: The assistant response to evaluate
            principle: The evaluation principle (uses self.principle if None)

        Returns:
            List of message dicts in the format expected by the tokenizer
        """
        return [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
            {"role": "principle", "content": principle or self.principle},
        ]

    def _compute_single_reward(
        self,
        prompt: str,
        response: str,
        principle: Optional[str] = None
    ) -> float:
        """Compute reward for a single prompt-response pair."""
        messages = self._build_genrm_messages(prompt, response, principle)

        tokenized = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )

        input_ids = tokenized["input_ids"].to(self.model.device)
        attention_mask = tokenized["attention_mask"].to(self.model.device)

        reward = 0.0

        try:
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=self.max_new_tokens,
                    return_dict_in_generate=True,
                    output_scores=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                )

                # Extract reward IMMEDIATELY while still in no_grad
                if len(outputs.scores) >= 2:
                    logits = outputs.scores[-2][0]
                    score_max = torch.max(logits).item()
                    score_yes = max(logits[self.yes_token_id].item() - score_max, -50.0)
                    score_no = max(logits[self.no_token_id].item() - score_max, -50.0)
                    reward = score_yes - score_no
                else:
                    # Fallback if generation too short
                    reward = 0.0

        finally:
            # CRITICAL: Explicit cleanup
            if 'outputs' in dir():
                del outputs
            if 'logits' in dir():
                del logits
            del input_ids
            del attention_mask
            del tokenized
            torch.cuda.empty_cache()

        return reward

    def _expand_to_token_level(
        self,
        data: DataProto,
        scores: list[float]
    ) -> torch.Tensor:
        """
        Expand scalar rewards to token-level format.

        verl expects rewards in shape (batch_size, response_length) where
        the reward is placed at the last valid response token position.

        Args:
            data: The input DataProto with attention masks
            scores: List of scalar rewards for each sample

        Returns:
            Tensor of shape (batch_size, response_length) with rewards
        """
        batch_size = data.batch.batch_size[0]
        prompt_length = data.batch["prompts"].shape[-1]
        response_length = data.batch["responses"].shape[-1]
        attention_mask = data.batch["attention_mask"]

        # Create zero tensor for token-level scores
        token_level_scores = torch.zeros(
            batch_size, response_length,
            dtype=torch.float32,
            device="cpu"  # Will be moved to CPU for return
        )

        # Place reward at last valid response token for each sample
        for i, score in enumerate(scores):
            # Get valid response length from attention mask
            valid_response_len = attention_mask[i, prompt_length:].sum().item()
            if valid_response_len > 0:
                token_level_scores[i, int(valid_response_len) - 1] = score

        return token_level_scores

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="reward"))
    @DistProfiler.annotate(color="brown")
    def compute_rm_score(self, data: DataProto) -> DataProto:
        """
        Compute GenRM scores for a batch of responses.

        This is the main entry point called by the PPO trainer.

        Args:
            data: DataProto containing prompts, responses, and attention masks

        Returns:
            DataProto with 'rm_scores' tensor in the expected format
        """
        # Move model to GPU for inference
        self._move_model_to_gpu()

        try:
            data = data.to(get_device_id())

            batch_size = data.batch.batch_size[0]
            prompt_ids = data.batch["prompts"]
            response_ids = data.batch["responses"]
            attention_mask = data.batch["attention_mask"]
            prompt_length = prompt_ids.shape[-1]

            scores = []



            for i in range(batch_size):
                # Extract valid prompt tokens
                valid_prompt_len = int(attention_mask[i, :prompt_length].sum().item())
                # Handle left-padded prompts (take last valid_prompt_len tokens)
                valid_prompt_ids = prompt_ids[i, -valid_prompt_len:] if valid_prompt_len > 0 else prompt_ids[i]

                # Extract valid response tokens
                valid_response_len = int(attention_mask[i, prompt_length:].sum().item())
                valid_response_ids = response_ids[i, :valid_response_len] if valid_response_len > 0 else response_ids[i]

                # Decode to text using the input tokenizer
                prompt_str = self.input_tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
                response_str = self.input_tokenizer.decode(valid_response_ids, skip_special_tokens=True)

                # Get principle from data if available (allows per-sample principles)
                principle = None
                if "principle" in data.non_tensor_batch:
                    principle = data.non_tensor_batch["principle"][i]

                # Compute reward
                reward = self._compute_single_reward(prompt_str, response_str, principle)
                scores.append(reward)

                # Periodic cache clear every N samples
                if (i + 1) % 4 == 0:
                    torch.cuda.empty_cache()

                # Debug output for first sample
                if self.rank == 0 and i == 0:
                    print(f"[GenRM Debug]\\nPrompt: {prompt_str}")
                    print(f"[GenRM Debug]\\Response: {response_str}")
                    print(f"[GenRM Debug] Score: {reward}")

            token_level_scores = self._expand_to_token_level(data, scores)
            output = DataProto.from_dict(tensors={"rm_scores": token_level_scores})
            output = output.to("cpu")

        finally:
            # CRITICAL: Move model back to CPU to free GPU memory for actor training
            self._move_model_to_cpu()


        return output