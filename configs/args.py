"""
Command-line argument parser for BEV QA training and evaluation.

This module provides a centralized argument parser factory that can be
used across training, evaluation, and inference scripts.
"""

import argparse
from typing import Optional


def create_training_parser() -> argparse.ArgumentParser:
    """
    Create argument parser for training scripts.
    
    Returns:
        Configured ArgumentParser instance
    """
    parser = argparse.ArgumentParser(
        description="Train BEV QA model on NuScenes dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Dataset arguments
    dataset_group = parser.add_argument_group("Dataset")
    dataset_group.add_argument(
        "--dataset_path",
        type=str,
        required=True,
        help="Path to NuScenes dataset root directory"
    )
    dataset_group.add_argument(
        "--version",
        type=str,
        required=True,
        choices=["v1.0-mini", "v1.0-trainval"],
        help="NuScenes dataset version"
    )
    dataset_group.add_argument(
        "--frames",
        type=int,
        required=True,
        help="Number of historical frames to use"
    )
    
    # Model arguments
    model_group = parser.add_argument_group("Model")
    model_group.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to pretrained model or model name"
    )
    model_group.add_argument(
        "--peft_model",
        type=str,
        default=None,
        help="Path to PEFT/LoRA checkpoint for resuming training"
    )
    
    # Training arguments
    training_group = parser.add_argument_group("Training")
    training_group.add_argument(
        "--num_epochs",
        type=int,
        required=True,
        help="Number of training epochs"
    )
    training_group.add_argument(
        "--batch_size",
        type=int,
        required=True,
        help="Batch size for training"
    )
    training_group.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle training data"
    )
    training_group.add_argument(
        "--resume_from_checkpoint",
        action="store_true",
        help="Resume training from checkpoint specified in --peft_model"
    )
    
    # Prompt and context arguments
    prompt_group = parser.add_argument_group("Prompts and Context")
    prompt_group.add_argument(
        "--prompt_path",
        type=str,
        default="configs/llm/prompts/multiprompt.json",
        help="Path to system prompts JSON file"
    )
    prompt_group.add_argument(
        "--context_path",
        type=str,
        default="",
        help="Path to context JSON file for context-aware training"
    )
    prompt_group.add_argument(
        "--context_training",
        action="store_true",
        help="Enable context-aware training"
    )
    
    # BEV processing arguments
    bev_group = parser.add_argument_group("BEV Processing")
    bev_group.add_argument(
        "--use_bev_fusion",
        action="store_true",
        help="Use BEV fusion model for generating BEV maps"
    )
    bev_group.add_argument(
        "--read_stack",
        action="store_true",
        help="Read pre-stacked BEV maps instead of individual frames"
    )
    bev_group.add_argument(
        "--unload_model",
        action="store_true",
        help="Unload BEV fusion model after each batch (saves memory)"
    )
    
    # Distributed training arguments
    dist_group = parser.add_argument_group("Distributed Training")
    dist_group.add_argument(
        "--local-rank",
        "--local_rank",
        type=int,
        default=None,
        help="Local rank for DistributedDataParallel (set automatically by torchrun)"
    )
    
    return parser


def create_evaluation_parser() -> argparse.ArgumentParser:
    """
    Create argument parser for evaluation scripts.
    
    Returns:
        Configured ArgumentParser instance for evaluation
    """
    parser = argparse.ArgumentParser(
        description="Evaluate BEV QA model on NuScenes dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Dataset arguments
    dataset_group = parser.add_argument_group("Dataset")
    dataset_group.add_argument(
        "--dataset_path",
        type=str,
        required=True,
        help="Path to NuScenes dataset root directory"
    )
    dataset_group.add_argument(
        "--version",
        type=str,
        required=True,
        choices=["v1.0-mini", "v1.0-trainval"],
        help="NuScenes dataset version"
    )
    dataset_group.add_argument(
        "--frames",
        type=int,
        default=24,
        help="Number of historical frames to use"
    )
    
    # Model arguments
    model_group = parser.add_argument_group("Model")
    model_group.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to pretrained model or model name"
    )
    model_group.add_argument(
        "--peft_model",
        type=str,
        default=None,
        help="Path to PEFT/LoRA checkpoint to evaluate"
    )
    
    # Evaluation arguments
    eval_group = parser.add_argument_group("Evaluation")
    eval_group.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for evaluation"
    )
    eval_group.add_argument(
        "--max_new_tokens",
        type=int,
        default=100,
        help="Maximum number of tokens to generate"
    )
    eval_group.add_argument(
        "--compute_metrics",
        action="store_true",
        help="Compute generation metrics (BLEU, ROUGE, etc.)"
    )
    eval_group.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Path to save evaluation results"
    )
    
    # Prompt arguments
    prompt_group = parser.add_argument_group("Prompts")
    prompt_group.add_argument(
        "--prompt_path",
        type=str,
        default="configs/llm/prompts/multiprompt.json",
        help="Path to system prompts JSON file"
    )
    
    # BEV processing arguments
    bev_group = parser.add_argument_group("BEV Processing")
    bev_group.add_argument(
        "--use_bev_fusion",
        action="store_true",
        help="Use BEV fusion model for generating BEV maps"
    )
    bev_group.add_argument(
        "--read_stack",
        action="store_true",
        help="Read pre-stacked BEV maps instead of individual frames"
    )
    bev_group.add_argument(
        "--unload_model",
        action="store_true",
        help="Unload BEV fusion model after each batch"
    )
    
    return parser


def create_inference_parser() -> argparse.ArgumentParser:
    """
    Create argument parser for inference scripts.
    
    Returns:
        Configured ArgumentParser instance for inference
    """
    parser = argparse.ArgumentParser(
        description="Run inference with BEV QA model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Dataset arguments
    parser.add_argument(
        "--dataset_path",
        type=str,
        required=True,
        help="Path to NuScenes dataset root directory"
    )
    parser.add_argument(
        "--version",
        type=str,
        required=True,
        choices=["v1.0-mini", "v1.0-trainval"],
        help="NuScenes dataset version"
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=24,
        help="Number of historical frames to use"
    )
    
    # Model arguments
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to pretrained model or model name"
    )
    parser.add_argument(
        "--peft_model",
        type=str,
        default=None,
        help="Path to PEFT/LoRA checkpoint"
    )
    
    # Inference arguments
    parser.add_argument(
        "--question",
        type=str,
        required=True,
        help="Question to ask about the scene"
    )
    parser.add_argument(
        "--sample_idx",
        type=int,
        default=0,
        help="Sample index to run inference on"
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=100,
        help="Maximum number of tokens to generate"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature for generation"
    )
    
    # Prompt arguments
    parser.add_argument(
        "--prompt_path",
        type=str,
        default="configs/llm/prompts/multiprompt.json",
        help="Path to system prompts JSON file"
    )
    
    # BEV processing arguments
    parser.add_argument(
        "--use_bev_fusion",
        action="store_true",
        help="Use BEV fusion model for generating BEV maps"
    )
    parser.add_argument(
        "--read_stack",
        action="store_true",
        help="Read pre-stacked BEV maps instead of individual frames"
    )
    
    # Visualization arguments
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Display camera images during inference"
    )
    
    return parser


def validate_args(args: argparse.Namespace) -> None:
    """
    Validate argument combinations and values.
    
    Args:
        args: Parsed arguments namespace
        
    Raises:
        ValueError: If argument validation fails
    """
    # Check if resume_from_checkpoint is set but peft_model is not provided
    if hasattr(args, 'resume_from_checkpoint') and args.resume_from_checkpoint:
        if not args.peft_model:
            raise ValueError(
                "--resume_from_checkpoint requires --peft_model to be specified"
            )
    
    # Check if context_training is enabled but context_path is not provided
    if hasattr(args, 'context_training') and args.context_training:
        if not args.context_path:
            raise ValueError(
                "--context_training requires --context_path to be specified"
            )
    
    # Validate batch size
    if hasattr(args, 'batch_size') and args.batch_size <= 0:
        raise ValueError("--batch_size must be positive")
    
    # Validate frames
    if hasattr(args, 'frames') and args.frames <= 0:
        raise ValueError("--frames must be positive")
    
    # Validate num_epochs
    if hasattr(args, 'num_epochs') and args.num_epochs <= 0:
        raise ValueError("--num_epochs must be positive")


# Convenience function for getting parser based on mode
def get_parser(mode: str = "training") -> argparse.ArgumentParser:
    """
    Get argument parser for specified mode.
    
    Args:
        mode: One of "training", "evaluation", or "inference"
        
    Returns:
        Configured ArgumentParser instance
        
    Raises:
        ValueError: If mode is not recognized
    """
    parsers = {
        "training": create_training_parser,
        "evaluation": create_evaluation_parser,
        "inference": create_inference_parser
    }
    
    if mode not in parsers:
        raise ValueError(
            f"Unknown mode: {mode}. Must be one of {list(parsers.keys())}"
        )
    
    return parsers[mode]()


if __name__ == "__main__":
    # Example usage for testing
    print("Training parser:")
    training_parser = create_training_parser()
    training_parser.print_help()
    print("\n" + "="*80 + "\n")
    
    print("Evaluation parser:")
    eval_parser = create_evaluation_parser()
    eval_parser.print_help()
    print("\n" + "="*80 + "\n")
    
    print("Inference parser:")
    inference_parser = create_inference_parser()
    inference_parser.print_help()