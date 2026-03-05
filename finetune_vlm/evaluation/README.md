# Finetuned VLM Evaluation

This project is used to evaluate the performance of finetuned Vision Language Models (VLM) on tasks including object detection, distance estimation, and orientation prediction.

## Quick Start

### 1. Environment Setup
Ensure you have the core dependencies installed in your Python environment:
- `transformers`
- `torch`
- `torchvision`
- `PIL`

### 2. Parameter Configuration
Before running the evaluation, please modify the key paths in the following scripts:

- **`batch_inference.py`**:
  - `model_path`: Path to your finetuned model weights.
  - `copy_file_path`: Path to the original InternVL model (used for version matching and configuration synchronization).

- **`judge_test_result.py`**:
  - `jsonl_file_path`: Path to your test set `jsonl` file.

### 3. Run Evaluation
Execute the following command in your terminal:
```bash
python judge_test_result.py
```

## Script Descriptions

- **`batch_inference.py`**: Core inference script. Implements InternVL-style dynamic image tiling preprocessing and batch model inference logic.
- **`judge_test_result.py`**: Main evaluation entry point. Executes inference and calculates accuracy metrics (e.g., bbox precision, distance error, orientation error) against Ground Truth.
- **`parse_result_utils.py`**: Utility library. Responsible for parsing model-generated text into structured data and handling visualization output.
- **`judgement.py`**: Core evaluation logic, defining specific scoring rules for each task item.

## Evaluation Outputs
- `result_final.json`: Detailed prediction vs. Ground Truth comparison for each image.
- `middle_final.json`: Aggregated average values of all evaluation metrics.
- **Visualizations**: The script automatically generates visualized images showing predicted bounding boxes and attributes overlaid on the original images.
