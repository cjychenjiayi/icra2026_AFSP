# Agentic Refine Module

`Agentic Refine Module` is a sophisticated framework designed to refine initial semantic navigation guidance into precise executable trajectories. It leverages Large Language Models (LLMs) via an agentic workflow to interact with specialized tools, such as A* pathfinding and hyperparameter optimization, based on scene context and high-level instructions.

## � Overview & Motivation

Our design is motivated by observations of standard navigation challenges where high-level semantic instructions require precise geometric grounding.

| Motivation (Observation) | Agentic Refinement (Result) |
| :---: | :---: |
| ![Observation](observation.png) | ![Agent Performance](agent.png) |
| *Observation of navigation constraints* | *Refined trajectory via Agentic workflow* |

## �🚀 Key Features

- **Agentic Decision Making**: Uses an LLM agent to interpret high-level guidance (e.g., "turn left", "keep straight") and coordinate tool execution.
- **Dynamic Path Refinement**: Integrates A* pathfinding with real-world scene constraints to generate optimal routes.
- **Automated Parameter Selection**: Intelligently selects hyperparameters for path generation based on environmental complexity.
- **Context-Aware Memory**: Interfaces with memory and topological scene representations to maintain navigation consistency.

## 📂 Project Structure

- `tool_langchain.py`: **Main Entrypoint**. Implements the LangChain-based agent using DeepSeek.
- `tools.py`: Contains registered tools used by the agent:
  - `astar_path_generate`: Generates geometric paths based on obstacles.
  - `select_ref_hyperparams`: Optimizes parameters for the refinement process.
  - `save_scene`: Utility to persist current scene state.
- `astar_tool/`: Core implementation of the A* algorithm and map/obstacle management.
- `memory_topo_scena/`: Utilities for topological mapping, scene retrieval, and memory management.
- `agent_prompt_template.py`: Houses the system prompts and input templates that define the agent's behavior.

## 🛠️ Prerequisites

- **Python**: 3.10 or higher.
- **API Key**: A valid `DEEPSEEK_API_KEY` is required.
- **Dependencies**:
  ```bash
  pip install langchain langchain-core langchain-deepseek
  ```
  *(Note: Ensure all specific modules used in `tools.py` and `astar_tool` are also installed.)*

## ⚡ Quick Start

1.  **Set up your environment variable**:
    ```bash
    export DEEPSEEK_API_KEY="your_api_key_here"
    ```

2.  **Run the refinement agent**:
    ```bash
    python tool_langchain.py
    ```

The default example in `tool_langchain.py` demonstrates how the agent processes a list of objects in a scene (e.g., street barriers, traffic cones, vehicles) alongside high-level guidance to output a refined navigation strategy.
