#!/bin/bash
#SBATCH --job-name=verl-biondi
#SBATCH --nodes=24
#SBATCH --ntasks-per-node=1
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --partition=mistral
#SBATCH --time=0:00:00
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=32
#SBATCH --output=slurm_logs/slurm-%j.out
#SBATCH --error=slurm_logs/slurm-%j.err

set -euo pipefail  # Fail fast, fail loud

# ============================================================================
# ENVIRONMENT SETUP
# ============================================================================

source /tier1/_q4/evaluation/birdBrain/verl/.venv/bin/activate

# Clear AMD GPU visibility - we're using CUDA
unset ROCR_VISIBLE_DEVICES
unset HIP_VISIBLE_DEVICES

# Paths
verl_workdir=/tier1/_q4/evaluation/birdBrain/verl
train_files=$verl_workdir/data/dolci_instruct_dpo_mt/train.parquet
val_files=$verl_workdir/data/dolci_instruct_dpo_mt/validation.parquet

cd "$verl_workdir" || exit 1

# ============================================================================
# VALIDATE ENVIRONMENT - Because assumptions kill production systems
# ============================================================================

echo "=== Environment Validation ==="
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-NOT SET}"
echo "SLURM_NNODES: ${SLURM_NNODES:-NOT SET}"
echo "SLURM_GPUS_PER_NODE: ${SLURM_GPUS_PER_NODE:-NOT SET}"
echo "SLURM_CPUS_PER_TASK: ${SLURM_CPUS_PER_TASK:-NOT SET}"
echo "SLURM_JOB_NODELIST: ${SLURM_JOB_NODELIST:-NOT SET}"

if [ -z "${SLURM_NNODES:-}" ] || [ -z "${SLURM_JOB_NODELIST:-}" ]; then
    echo "ERROR: Critical SLURM variables missing. Are you running under SLURM?"
    exit 1
fi

# Set safe defaults with actual values
CPUS_PER_NODE=${SLURM_CPUS_PER_TASK:-32}
GPUS_PER_NODE=${SLURM_GPUS_PER_NODE:-8}
NUM_NODES=${SLURM_NNODES:-2}

echo "Using: ${NUM_NODES} nodes, ${GPUS_PER_NODE} GPUs/node, ${CPUS_PER_NODE} CPUs/node"
echo "=============================="

# ============================================================================
# RAY CLUSTER SETUP
# ============================================================================

# ray stop --force || echo "Killing previous Ray processes if exists???"
# sleep 15

# Get node list
nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
mapfile -t nodes_array <<< "$nodes"

head_node=${nodes_array[0]}
head_node_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address)

# Handle IPv6 - because network stacks are a mess
if [[ "$head_node_ip" == *" "* ]]; then
    IFS=' ' read -ra ADDR <<<"$head_node_ip"
    if [[ ${#ADDR[0]} -gt 16 ]]; then
        head_node_ip=${ADDR[1]}
    else
        head_node_ip=${ADDR[0]}
    fi
    echo "IPv6 detected, using IPv4: $head_node_ip"
fi

port=6379
ip_head=$head_node_ip:$port
export ip_head

echo "Ray head node: $head_node ($head_node_ip:$port)"

# ============================================================================
# NCCL CONFIGURATION - Because your network is a disaster
# ============================================================================

# Find the actual working network interface
# Run this on one node to check: ip addr show | grep -E 'ib|eth|bond'
# Then set it explicitly here

export NCCL_SOCKET_IFNAME=vlan622,vlan722
export NCCL_SOCKET_FAMILY=AF_INET
export NCCL_IB_DISABLE=0
export NCCL_IB_HCA=mlx5_0,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9
export UCX_NET_DEVICES=mlx5_0:1,mlx5_3:1,mlx5_4:1,mlx5_5:1,mlx5_6:1,mlx5_7:1,mlx5_8:1,mlx5_9:1
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET
export NCCL_TIMEOUT=1800
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1800

# Propagate to all Ray nodes
echo "NCCL Configuration:"
echo "  NCCL_SOCKET_IFNAME=$NCCL_SOCKET_IFNAME"
echo "  NCCL_SOCKET_FAMILY=$NCCL_SOCKET_FAMILY"


# ============================================================================
# START RAY HEAD NODE
# ============================================================================

# START HEAD NODE with NCCL env
srun --nodes=1 --ntasks=1 -w "$head_node" \
    bash -c "export NCCL_SOCKET_IFNAME=$NCCL_SOCKET_IFNAME; \
             export NCCL_SOCKET_FAMILY=$NCCL_SOCKET_FAMILY; \
             export NCCL_DEBUG=$NCCL_DEBUG; \
             export NCCL_IB_DISABLE=$NCCL_IB_DISABLE; \
             export NCCL_TIMEOUT=$NCCL_TIMEOUT; \
             export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=$TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC; \
             unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES; \
             ray start --head \
             --node-ip-address='$head_node_ip' \
             --port=$port \
             --num-cpus $CPUS_PER_NODE \
             --num-gpus $GPUS_PER_NODE \
             --block" &


# Don't just sleep - actually verify GCS is up
echo "Waiting for Ray GCS to become available..."
max_attempts=60
attempt=0
while [ $attempt -lt $max_attempts ]; do
    if ray health-check --address="$ip_head" 2>/dev/null; then
        echo "Ray GCS is ready after $attempt attempts"
        break
    fi
    attempt=$((attempt + 1))
    sleep 2
done

if [ $attempt -eq $max_attempts ]; then
    echo "ERROR: Ray GCS failed to start within 120 seconds"
    exit 1
fi

# ============================================================================
# START RAY WORKER NODES
# ============================================================================

worker_num=$((NUM_NODES - 1))

if [ $worker_num -gt 0 ]; then
    for ((i = 1; i <= worker_num; i++)); do
        node_i=${nodes_array[$i]}
        echo "Starting Ray WORKER $i on $node_i..."
        srun --nodes=1 --ntasks=1 -w "$node_i" \
            bash -c "export NCCL_SOCKET_IFNAME=$NCCL_SOCKET_IFNAME; \
                     export NCCL_SOCKET_FAMILY=$NCCL_SOCKET_FAMILY; \
                     export NCCL_DEBUG=$NCCL_DEBUG; \
                     export NCCL_IB_DISABLE=$NCCL_IB_DISABLE; \
                     export NCCL_TIMEOUT=$NCCL_TIMEOUT; \
                     export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=$TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC; \
                     unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES; \
                     ray start --address='$ip_head' \
                     --num-cpus $CPUS_PER_NODE \
                     --num-gpus $GPUS_PER_NODE \
                     --block" &
        sleep 10
    done
fi

echo "Waiting for Ray cluster to stabilize..."
sleep 30

# ============================================================================
# VALIDATE RAY CLUSTER - Trust but verify
# ============================================================================

echo "Checking Ray cluster status..."
if ! ray status --address="$ip_head"; then
    echo "WARNING: Ray status check failed, but attempting to continue..."
fi

echo "Validating GPU visibility..."
python3 -c "
import ray
import sys

try:
    ray.init(address='auto')
    resources = ray.cluster_resources()
    gpus = int(resources.get('GPU', 0))
    expected = $GPUS_PER_NODE * $NUM_NODES

    print(f'Ray cluster: {gpus} GPUs detected (expected {expected})')

    if gpus < expected:
        print(f'WARNING: GPU count mismatch! Continuing anyway...')
    elif gpus == 0:
        print('ERROR: No GPUs visible to Ray!')
        sys.exit(1)

    ray.shutdown()
except Exception as e:
    print(f'WARNING: Ray validation failed: {e}')
    print('Attempting to continue...')
"

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

max_prompt_length=2048
max_response_length=2048
gen_tp=1
n_per_prompt=16
adv_estimator="grpo"

project_name=slurm_24nodes_zhongguo
exp_name="dapo_3b_dolci_rl_02a"

echo "============================================"
echo "Starting VERL GRPO Training"
echo "Experiment: $exp_name"
echo "Algorithm: $adv_estimator"
echo "Samples per prompt: $n_per_prompt"
echo "============================================"

# ============================================================================
# RUN TRAINING - The actual work
# ============================================================================

PYTHONUNBUFFERED=1 python3 -m recipe.dapo.main_dapo \
    algorithm.adv_estimator=$adv_estimator \
    data.train_files=$train_files \
    data.val_files=$val_files \
    data.train_batch_size=3072 \
    data.prompt_key="prompt" \
    data.return_raw_input_ids=False \
    data.return_raw_chat=True \
    data.return_full_prompt=True \
    data.max_prompt_length=$max_prompt_length \
    data.max_response_length=$max_response_length \
    data.filter_overlong_prompts=True \
    data.truncation='left' \
    actor_rollout_ref.model.path=/tier1/_q4/evaluation/birdBrain/verl/models/zhongguo_222 \
    actor_rollout_ref.model.lora_rank=64 \
    actor_rollout_ref.model.lora_alpha=64 \
    actor_rollout_ref.model.use_shm=False \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.model.target_modules=all-linear \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.optim.lr=2e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.actor.optim.weight_decay=0.001 \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.ppo_mini_batch_size=512 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=7 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0\
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    algorithm.filter_groups.enable=True \
    algorithm.filter_groups.max_num_gen_batches=10 \
    algorithm.filter_groups.metric=score \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=7 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.temperature=0.7 \
    actor_rollout_ref.rollout.top_p=0.95 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.7 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=7 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n=$n_per_prompt \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.15 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp} \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.nccl_timeout=1800 \
    reward_model.enable=True \
    reward_model.strategy=genrm \
    actor_rollout_ref.model.enable_activation_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    reward_model.model.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False \
    actor_rollout_ref.ref.fsdp_config.use_torch_compile=False \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    reward_model.model.path=/tier1/_q4/evaluation/birdBrain/verl/models/Qwen3-Nemotron-32B-GenRM-Principle/models--nvidia--Qwen3-Nemotron-32B-GenRM-Principle/snapshots/9fd58dd68f50bfd03fc1cd95f1413a8457eda5ab \
    +reward_model.model.principle=helpfulness \
    +reward_model.model.yes_token_id=7414 \
    +reward_model.model.no_token_id=2308 \
    reward_model.model.input_tokenizer=/tier1/_q4/evaluation/birdBrain/verl/models/zhongguo_222 \
    reward_model.micro_batch_size_per_gpu=2 \
    reward_model.overlong_buffer.enable=True \
    reward_model.overlong_buffer.len=1024 \
    reward_model.overlong_buffer.penalty_factor=1.0 \
    reward_model.reward_manager=dapo \
    algorithm.use_kl_in_reward=False \
    algorithm.kl_ctrl.kl_coef=0.0 \
    trainer.logger='["console", "wandb"]' \
    trainer.val_before_train=False \
    trainer.project_name=$project_name \
    trainer.experiment_name=$exp_name \
    trainer.n_gpus_per_node="${GPUS_PER_NODE}" \
    trainer.nnodes="${NUM_NODES}" \
    trainer.save_freq=20 \
    trainer.test_freq=20 \
    trainer.total_epochs=3 2>&1 | tee verl_slurm.log

training_exit_code=$?

# ============================================================================
# CLEANUP
# ============================================================================

echo "Training finished with exit code: $training_exit_code"
echo "Shutting down Ray cluster..."
ray stop --force || echo "Ray stop failed, but job is done anyway"

exit $training_exit_code