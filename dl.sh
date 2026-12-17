#!/bin/zsh
source .venv/bin/activate
export HF_HUB_DISABLE_PROGRESS_BARS=1
hf download HuggingFaceTB/SmolLM2-1.7B-Instruct --include "*.json" --include "*.txt" --include "model*.safetensors" > logs/dl_smol.log 2>&1 && echo smol ok
hf download mlx-community/Qwen2.5-7B-Instruct-8bit > logs/dl_q25.log 2>&1 && echo q25 ok
hf download mlx-community/Qwen4-35B-A3B-4bit-text > logs/dl_q4.log 2>&1 && echo q4 ok
