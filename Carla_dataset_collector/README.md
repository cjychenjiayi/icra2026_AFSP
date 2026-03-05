# CARLA Dataset Collection and Processing

This module provides tools for automated data collection in CARLA and subsequent preprocessing for VLM/LLM training and evaluation.

## 🚀 Data Collection

The collection logic resides in `auto_fetch_bbox/`. It automates the process of spawning vehicles, capturing multiple sensor data across different towns and weather conditions.

### Setup & Usage
1. **Configure CARLA**: Ensure CARLA simulator is running.
2. **Edit Paths**: Modify `auto_fetch_bbox/fetch_data.sh` to set:
   - `BASE_DIR`: Your local CARLA installation path.
   - `OUTPUT_BASE_DIR`: Destination for the collected dataset.
3. **Run Collection**:
   ```bash
   cd auto_fetch_bbox
   bash fetch_data.sh
   ```

### Collected Data Features
- **RGB Images**: High-resolution front-facing camera captures.
- **Semantic Segmentation**: Pixel-level labels for depth/distance calculation.
- **Object Metadata**: JSON files containing 3D bounding boxes, distance, and orientation for each visible actor.
- **Multi-Town Support**: Automatically iterates through various CARLA maps to ensure data diversity.

---

## 🛠️ Data Preprocessing

The preprocessing pipeline in `data_preprocess/` converts raw CARLA outputs into training-ready formats (e.g., JSONL for InternVL fine-tuning).

### Key Components
- **`data_preprocess.py`**: Main script to filter occluded objects and format annotations.
- **`bbox_classify_utils.py`**: Handles bounding box normalization and classification.
- **`check_intersection.py`**: Validates object visibility and handles overlapping logic.

### Usage
1. Configure input raw data path and desired output path in `data_preprocess/data_preprocess.py`.
2. Run the script:
   ```bash
   python data_preprocess/data_preprocess.py
   ```
