# Model Predictive Control (MPC) Configuration

This module contains the optimized hyperparameters and scenario definitions used for trajectory tracking and obstacle avoidance in our experiments.

## 🛠️ MPC Framework

Our control implementation is based on the **[RDA-planner](https://github.com/hanruihua/RDA-planner)**. We have adopted its core MPC logic and adapted it for our specific autonomous driving scenarios.

### 📝 Modified Configurations
- **`config.yaml`**: Contains the tuned cost weights, constraints, and solver parameters optimized for our CARLA-based evaluation.
- **Scenario Adaptation**: We have customized the map representation and obstacle handling to interface with our VLM/LLM-based planning output.

## 📍 Scenario Overview

The following diagram illustrates the planning scenario and coordinate system used in our MPC implementation:

![Scenario Definition](scenario.png)

## 🚀 Reproducibility

To reproduce our results using the RDA-planner:
1. Clone the original [RDA-planner](https://github.com/hanruihua/RDA-planner) repository.
2. Replace the default configuration with the `config.yaml` provided in this folder.
3. Ensure the vehicle dimensions and prediction horizon match the settings in the YAML file for consistent performance.

## ⚠️ Notes
- All parameters were kept fixed across different experimental runs to ensure a fair comparison.
- Units follow SI standards (meters, seconds, radians) unless otherwise specified in the config.
