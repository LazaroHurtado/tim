The goal of this repo is to show Train-Inference Mismatch (TIM) between a trainer and generator during RL training.

This repro uses Ray for managing actors for the trainer and generator. Each requests 1 GPU on the local machine and uses NCCL for weight sync. Feel free to update `config.yaml` for your workload but by default we GRPO RL train Qwen2.5-0.5B-Instruct on GSM8K dataset.

The trainer keeps FP32 parameters and uses BF16 autocast. vLLM uses online FP8
quantization via `generator.engine.quantization: fp8_per_tensor`. Native NCCL
weight updates re-quantize the weights and refresh their scales. The policy loss
uses detached token-level importance weights capped at 2.

Each rollout batch gets up to two optimizer updates, one per half, before
synchronizing the generator. Advantages use the original reward groups.
The second half is scored after the first half's update, using its original
rollout logprobs. Mismatch metrics pool both halves, so they include policy
staleness as well as numerical differences. `updates` counts optimizer steps,
and `grad_norm` reports the largest pre-clipping norm across the two halves.

The main metric to track on wandb is `mismatch/p50`, `mismatch/p90`, `mismatch/p99`, `mismatch/mean`, and `mismatch/max` which measures the p50, p90, p99, average and max difference between trainer and generator logprobs for the same sampled tokens and prefixes on all generated ids in the batch.

## How to run

You will need `uv`, Python 3.12, and two available CUDA GPUs:

```bash
uv sync
uv run wandb login
uv run python main.py
```

For the BF16 rollout baseline, run
`uv run python main.py generator.engine.quantization=null`.

The default run trains for 1,000 steps and logs to W&B