# Dataset Generation and Visualization Tools

This directory contains tools for data generation, reallocation, and visualization required for VLM (Vision-Language Model) finetuning.

## File Descriptions

### 1. `realloc_data.py`
**Function**: Used to collect and reallocate raw dataset files (JSON, RGB images, segmentation masks) scattered across different directories into a unified, structured directory.
- **How to use**:
  1. Modify `data_file_list` in the script to point to your original JSON data files.
  2. Modify `base_dirs` to include the root directories where your source data is located.
  3. Modify `output_dir` to your desired target directory.
  4. Run: `python realloc_data.py`

### 2. `json_to_qa.py`
**Function**: Converts processed JSON annotation data into the QA pair format (`.jsonl` files) required for VLM training.
- **Main Logic**: Includes logic for object detection, distance calculation, and orientation transformation for data cleaning and formatting.
- **How to use**:
  1. Modify `json_path` in the script to your generated JSON annotation file.
  2. Run: `python json_to_qa.py`
  3. Output will include `train.jsonl` and `test.jsonl`.

### 3. `visualize.py`
**Function**: Visualizes annotation results, including drawing bounding boxes and displaying color segmentation masks.
- **How to use**:
  - Run from command line: `python visualize.py --json /path/to/your/data.json`
  - The script will generate visualization images in specified directories based on the annotations in the JSON.

## Requirements
- Python 3.x
- OpenCV (`cv2`)
- numpy
- matplotlib

## Notes
- Before running the scripts, ensure to check and update the path settings in the `if __name__ == "__main__":` block of each script to match your local environment.
- Path conversion for images (e.g., from absolute paths to relative paths) has been generalized; you can fine-tune the `find_path` function as needed.

