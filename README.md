# CommandLM: Data-Driven Behavior Level Descriptor for Ego Vehicles

![CommandLM Overview](./assets/overview.png)

> **CommandLM** is a multimodal large language model that generates concise, human-readable behavior descriptions for ego vehicles from fused multi-sensor data. This work enables interpretable, behavior-level decision-making essential for safety, trust, and regulation in autonomous driving systems.

## Overview

CommandLM processes temporally fused bird's-eye view (BEV) representations from LiDAR and multi-camera inputs via a Q-Former adapter connected to a quantized, LoRA-fine-tuned large language model. The system produces intent-aware, interpretable captions suitable for planner supervision and safety auditing.

### Key Features

- **Temporal BEV Fusion**: Processes up to 2 seconds of synchronized multi-sensor data for coherent temporal behavior reasoning
- **Q-Former Compression**: Efficiently bridges high-dimensional visual features to the language domain
- **LoRA-Fine-Tuned LLM**: Uses Qwen-2.5 14B with 8-bit quantization for efficient inference on consumer GPUs
- **Object-Centric Grounding**: Replaces pixel-coordinate references with semantic object references for improved interpretability
- **Linguistic Diversity**: Dataset augmentation generates 40,000+ diverse behavior-focused question-answer pairs


## Architecture

CommandLM follows a three-stage multimodal stack:

1. **Sensor Fusion (BEVFusion)**: Fuses six RGB cameras and LiDAR into unified BEV representation
2. **Temporal Encoding**: Stacks BEV tensors over 2 seconds (24 frames @ 12 Hz) for temporal context
3. **Q-Former Compression**: Compresses temporal BEV sequence into 32 learnable query tokens
4. **LLM Integration**: Vision-language interface bridges Q-Former outputs to Qwen-2.5 14B LLM

## Installation & Setup

### Dependencies
install mmcv following: https://github.com/open-mmlab/mmcv?tab=readme-ov-file
install bevfusion following: https://github.com/open-mmlab/mmdetection3d/tree/main/projects/BEVFusion
```bash
pip install -r requirements.txt
```
mount nuscenes dataset to data/nuscenes

### Weights and Dataset

dataset and model on will be published shortly

