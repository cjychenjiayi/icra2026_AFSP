# Agentic Fast-Slow Planning (ICRA 2026)

[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://github.com/cjychenjiayi/icra2026_AFSP)
[![Paper](https://img.shields.io/badge/Paper-PDF-red)](Bridging_Large_Model_Reasoning_and_Real_Time_Control_via_Agentic_Fast_Slow_Planning_final.pdf)

This repository contains the official implementation of **Agentic Fast-Slow Planning (AFSP)**, a framework that bridges high-level Large Model reasoning with real-time robotic control. AFSP uses a "Slow" agentic reasoning loop to refine semantic instructions into geometric constraints, which a "Fast" MPC controller then executes.

![System Architecture](collaboration.png)
![System Structure](structure.png)

## 🌟 Key Components

### 1. [Agentic Refine Module](Agentic_refine_module/)
A LangChain-based agent that uses LLMs (e.g., DeepSeek) to interpret semantic guidance and interact with pathfinding tools.
- **Tools**: **Semantic A*** (integrated within the module), Hyperparameter Optimizer, Scene Memory.
- **Workflow**: Context-aware trajectory refinement.

### 2. [CARLA Dataset Collector](Carla_dataset_collector/)
Automated scripts for large-scale data collection in the CARLA simulator.
- **Requirement**: Requires [CARLA Simulator](https://github.com/carla-simulator/carla) 
- **Features**: Multi-sensor data (RGB, Semantic Seg, BBox), diverse weather, and multi-town support.
- **Preprocessing**: Pipeline to convert raw CARLA data into VLM training formats (e.g., JSONL).

### 3. [Finetune VLM](finetune_vlm/)
Utilities for training and evaluating Vision-Language Models (VLM) for autonomous driving.
- **Training**: fine-tuning scripts for InternVL-style models.
- **Evaluation**: Batched inference and metrics for reasoning accuracy.

### 4. [MPC Configuration](MPC/)
Real-time trajectory tracking based on the [RDA-planner](https://github.com/hanruihua/RDA-planner).
- **Requirement**: Requires [CARLA ROS Bridge](https://github.com/carla-simulator/ros-bridge) for communication between the simulator and the controller.
- **Optimization**: Tuned cost weights and constraints for AFSP-refined trajectories.

## 🚀 Quick Start

### 1. Environment Setup
We recommend using Python 3.10+ (tested on 3.12.3).
```bash
conda create -n AFSP python==3.12.3
conda activate AFSP
pip install -r requirements.txt
```

### 2. API Configuration
The agent requires a DeepSeek API key:
```bash
export DEEPSEEK_API_KEY="your_api_key_here"
```

### 3. Module Execution
Each module contains its own `README.md` for specific usage:
- **Refinement**: `cd Agentic_refine_module && python tool_langchain.py`
- **Data Collection**: `cd Carla_dataset_collector/auto_fetch_bbox && bash fetch_data.sh`
- **VLM Eval**: `cd finetune_vlm/evaluation && python batch_inference.py`

## 📂 Repository Structure

```text
AFSP_repo/
├── Agentic_refine_module/   # LangChain agent & A* tool (Semantic A*)
├── Carla_dataset_collector/ # CARLA scripts & Preprocessing
├── finetune_vlm/            # VLM training & Eval utilities
├── MPC/                     # Controller configs & scenarios
├── requirements.txt         # Project-wide dependencies
└── README.md                # This file
```

## 📝 Open-Source Checklist

- [x] Basic algorithmic code (A* / refinement)
- [x] CARLA collection & preprocessing scripts
- [x] VLM inference/evaluation scripts
- [x] Project-wide `requirements.txt`
- [ ] Release final finetuned VLM Weights

## 🎓 Acknowledgment

If you find this work helpful, please consider citing our ICRA 2026 paper.

Parts of auxiliary scripts and early drafts were prepared with AI assistance and then manually reviewed, verified, and adapted by the authors.