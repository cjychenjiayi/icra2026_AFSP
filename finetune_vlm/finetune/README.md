# VLM Finetuning Guidance

Our VLM finetuning framework is based on [InternVL2.5 (InternVL3 series)](https://github.com/OpenGVLab/InternVL). For installation and environment setup, please refer directly to the official repository.

## ⚙️ Training Configurations

In our experiments, we specifically utilized the **InternVL3-2B** model. The following hyperparameters were verified as optimal on our validation set:

- **Model**: `InternVL3-2B`
- **Learning Rate**: `8e-5` (or `4e-5` in certain ablation studies)
- **Total Batch Size**: `128`
- **Hardware**: 8x NVIDIA A100 GPUs (or 4 GPUs with adjusted gradient accumulation)
- **Epochs**: `12` (Selected based on best validation performance)

### 📄 Finetune Script Template

Below is a reference for the shell script configuration used for the **InternVL3-2B** full-parameter finetuning:

```bash
GPUS=${GPUS:-4}
BATCH_SIZE=${BATCH_SIZE:-128}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-8}
GRADIENT_ACC=$((BATCH_SIZE / PER_DEVICE_BATCH_SIZE / GPUS))

torchrun \
  --nproc_per_node=${GPUS} \
  internvl/train/internvl_chat_finetune.py \
  --model_name_or_path "OpenGVLab/InternVL3-2B" \
  --conv_style "internvl2_5" \
  --num_train_epochs 12 \
  --per_device_train_batch_size ${PER_DEVICE_BATCH_SIZE} \
  --gradient_accumulation_steps ${GRADIENT_ACC} \
  --learning_rate 8e-5 \
  --freeze_llm False \
  --freeze_mlp False \
  --freeze_backbone False \
  --deepspeed "zero_stage1_config.json"
```

For the parameter freezing strategy, please ensure all components (`llm`, `mlp`, `backbone`) are set to `False` for full-parameter finetuning as in our script. All experiments in our paper were conducted under these consistent settings to ensure fairness and reproducibility.