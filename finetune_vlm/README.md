# Finetune VLM

This folder contains finetuning and evaluation utilities for VLM experiments.

## Structure

- `finetune/`: notes and finetuning guidance
- `evaluation/`: batched inference and evaluation scripts

## Typical workflow

1. Prepare finetuned checkpoint.
2. Set model paths in evaluation scripts.
3. Run batch inference.
4. Run judgement/evaluation scripts.

## Important

- Replace all `YOUR_*` placeholders with your local paths.
- Do not commit model weights or private datasets.
