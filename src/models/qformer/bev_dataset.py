"""
BEV QA Dataset module for autonomous driving question answering.

This module provides dataset classes and utilities for training and evaluating
models on Bird's Eye View (BEV) representations with question-answering tasks.
"""

import os
import json
import gc
from typing import Dict, List, Tuple, Union, Optional
from pathlib import Path

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader, Subset, DistributedSampler
from transformers import AutoTokenizer
from nuscenes.nuscenes import NuScenes
import evaluate
from peft import LoraConfig, get_peft_model
import schedulefree


# Constants
DEFAULT_LORA_CONFIG = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "bias": "none",
    "target_modules": [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    "modules_to_save": [
        "bev_projection",
        "language_projection",
        "qformer.encoder"
    ]
}

TASKS = ["perception", "prediction", "planning", "behavior"]
REDUNDANT_QA_KEYS = ["C", "con_up", "con_down", "cluster", "layer"]


class DatasetConfig:
    """Configuration class for dataset paths and settings."""
    
    VERSION_CONFIGS = {
        "v1.0-mini": {
            "qa_path": "../../data/v1_0_train_nus_mini.json",
            "bev_config_path": "../../data/nuscenes_infos_train_mini.json"
        },
        "v1.0-trainval": {
            "qa_path": "../../data/v1_1_fuse_nus_clean.json",
            "bev_config_path": "../../data/nuscenes_infos_train.json"
        }
    }
    
    @classmethod
    def get_paths(cls, version: str, base_path: str) -> Tuple[str, str]:
        """Get QA and BEV config paths for a given version."""
        if version not in cls.VERSION_CONFIGS:
            raise ValueError(f"Unknown version: {version}")
        
        config = cls.VERSION_CONFIGS[version]
        return (
            os.path.join(base_path, config["qa_path"]),
            os.path.join(base_path, config["bev_config_path"])
        )


def load_tokenizer(model) -> AutoTokenizer:
    """
    Load and configure tokenizer for the model.
    
    Args:
        model: Model instance or model name string
        
    Returns:
        Configured tokenizer instance
    """
    model_name = model if isinstance(model, str) else model.config.text_config._name_or_path
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Currently only supports Qwen models
    if "qwen" not in model_name.lower():
        raise ValueError("Model currently only supports Qwen models")
    
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    # Load chat template
    chat_template_path = "../configs/llm/chat_template_qwen.jinja"
    if os.path.exists(chat_template_path):
        with open(chat_template_path, "r") as f:
            tokenizer.chat_template = f.read()
    
    return tokenizer


def create_dataloaders(
    tokenizer: AutoTokenizer,
    num_queries: int,
    device: torch.device,
    dataset_path: str,
    version: str,
    frames: int,
    batch_size: int,
    prompt_path: str,
    context_path: str = "",
    read_stack: bool = False,
    use_bev_fusion: bool = False,
    unload_model: bool = False,
    context_training: bool = False,
    shuffle: bool = False
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders.
    
    Args:
        tokenizer: Tokenizer instance
        num_queries: Number of query tokens
        device: Device to load data on
        dataset_path: Path to dataset
        version: Dataset version
        frames: Number of frames to load
        batch_size: Batch size for dataloaders
        prompt_path: Path to system prompts
        context_path: Path to context file
        read_stack: Whether to read stacked BEV maps
        use_bev_fusion: Whether to use BEV fusion
        unload_model: Whether to unload model after use
        context_training: Whether to use context in training
        shuffle: Whether to shuffle training data
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    nusc = NuScenes(version=version, dataroot=dataset_path)
    
    # Create dataset instance for loading
    dataset_loader = BEVQADataset(
        dataset=None,
        dataset_path=dataset_path,
        version=version,
        tokenizer=tokenizer,
        nusc=nusc,
        read_stack=read_stack,
        use_bev_fusion=use_bev_fusion,
        unload_model=unload_model,
        device=device,
        prompt_path=prompt_path,
        context_path=context_path,
        frame_idx=frames,
        num_query_tokens=num_queries,
        context_training=context_training
    )
    
    # Load and split dataset
    full_dataset = dataset_loader.load_sorted_qa_dataset()
    train_size = int(len(full_dataset) * 0.8)
    val_size = int(len(full_dataset) * 0.1)
    test_size = len(full_dataset) - train_size - val_size
    
    train_set = Subset(full_dataset, range(train_size))
    val_set = Subset(full_dataset, range(train_size, train_size + val_size))
    test_set = Subset(full_dataset, range(train_size + val_size, train_size + val_size + test_size))
    
    # Create dataloaders
    generator = torch.Generator(device="cpu").manual_seed(1)
    dataloaders = []
    
    for dataset_split, should_shuffle in [(train_set, shuffle), (val_set, False), (test_set, False)]:
        data_obj = BEVQADataset(
            dataset=dataset_split,
            dataset_path=dataset_path,
            version=version,
            tokenizer=tokenizer,
            nusc=nusc,
            read_stack=read_stack,
            use_bev_fusion=use_bev_fusion,
            unload_model=unload_model,
            device=device,
            prompt_path=prompt_path,
            context_path=context_path,
            frame_idx=frames,
            num_query_tokens=num_queries,
            context_training=context_training
        )
        
        dataloaders.append(
            DataLoader(
                data_obj,
                batch_size=batch_size,
                collate_fn=data_obj.collate_fn,
                shuffle=should_shuffle,
                generator=generator
            )
        )
    
    return tuple(dataloaders)


def create_distributed_dataloaders(
    tokenizer: AutoTokenizer,
    num_queries: int,
    device: torch.device,
    dataset_path: str,
    version: str,
    frames: int,
    batch_size: int,
    prompt_path: str,
    context_path: str = "",
    read_stack: bool = False,
    use_bev_fusion: bool = False,
    unload_model: bool = False,
    context_training: bool = False
) -> Tuple[DataLoader, DataLoader, DistributedSampler]:
    """
    Create distributed train and validation dataloaders.
    
    Returns:
        Tuple of (train_loader, val_loader, train_sampler)
    """
    nusc = NuScenes(version=version, dataroot=dataset_path)
    
    # Create dataset instance
    dataset_loader = BEVQADataset(
        dataset=None,
        dataset_path=dataset_path,
        version=version,
        tokenizer=tokenizer,
        nusc=nusc,
        read_stack=read_stack,
        use_bev_fusion=use_bev_fusion,
        unload_model=unload_model,
        device=device,
        prompt_path=prompt_path,
        context_path=context_path,
        frame_idx=frames,
        num_query_tokens=num_queries,
        context_training=context_training
    )
    
    # Load and split dataset
    full_dataset = dataset_loader.load_sorted_qa_dataset()
    train_size = int(len(full_dataset) * 0.8)
    val_size = int(len(full_dataset) * 0.1)
    
    train_set = Subset(full_dataset, range(train_size))
    val_set = Subset(full_dataset, range(train_size, train_size + val_size))
    
    # Create distributed samplers
    train_sampler = DistributedSampler(train_set, shuffle=True)
    val_sampler = DistributedSampler(val_set, shuffle=False)
    
    # Create dataloaders
    generator = torch.Generator(device="cpu").manual_seed(1)
    dataloaders = []
    
    for dataset_split, sampler in [(train_set, train_sampler), (val_set, val_sampler)]:
        data_obj = BEVQADataset(
            dataset=dataset_split,
            dataset_path=dataset_path,
            version=version,
            tokenizer=tokenizer,
            nusc=nusc,
            read_stack=read_stack,
            use_bev_fusion=use_bev_fusion,
            unload_model=unload_model,
            device=device,
            prompt_path=prompt_path,
            context_path=context_path,
            frame_idx=frames,
            num_query_tokens=num_queries,
            context_training=context_training
        )
        
        dataloaders.append(
            DataLoader(
                dataset=data_obj,
                sampler=sampler,
                batch_size=batch_size,
                collate_fn=data_obj.collate_fn,
                generator=generator,
                pin_memory=True
            )
        )
    
    return dataloaders[0], dataloaders[1], train_sampler


def setup_lora_and_optimizer(
    model,
    learning_rates: Union[Dict[str, float], float],
    resume_from_checkpoint: bool = False,
    lora_config: Optional[Dict] = None
):
    """
    Setup LoRA adaptation and optimizer for the model.
    
    Args:
        model: Model to adapt
        learning_rates: Learning rates (dict for per-component or float for uniform)
        resume_from_checkpoint: Whether resuming from checkpoint
        lora_config: Custom LoRA configuration (uses default if None)
        
    Returns:
        Tuple of (adapted_model, optimizer)
    """
    # Apply LoRA if not resuming
    if not resume_from_checkpoint:
        config = lora_config or DEFAULT_LORA_CONFIG
        peft_config = LoraConfig(**config)
        model = get_peft_model(model, peft_config)
    
    # Setup optimizer with parameter groups
    if isinstance(learning_rates, dict):
        param_groups = [
            {"params": [], "lr": learning_rates.get("lr_llm", 1e-4)},
            {"params": [], "lr": learning_rates.get("lr_bev_proj", 5e-4)},
            {"params": [], "lr": learning_rates.get("lr_lang_proj", 5e-4)},
            {"params": [], "lr": learning_rates.get("lr_qformer", 1e-4)}
        ]
        
        for name, param in model.named_parameters():
            if "lora_" in name:
                param_groups[0]["params"].append(param)
            elif "bev_projection" in name:
                param_groups[1]["params"].append(param)
            elif "language_projection" in name:
                param_groups[2]["params"].append(param)
            elif "qformer.encoder" in name:
                param_groups[3]["params"].append(param)
        
        optimizer = schedulefree.AdamWScheduleFree(param_groups, weight_decay=0.01)
    else:
        optimizer = schedulefree.AdamWScheduleFree(model.parameters(), lr=learning_rates)
    
    return model, optimizer


def compute_validation_loss(
    model,
    tokenizer: AutoTokenizer,
    dataloader: DataLoader,
    device: torch.device,
    compute_metrics: bool = False
) -> Tuple[float, float]:
    """
    Compute validation loss and optionally BLEU score.
    
    Args:
        model: Model to evaluate
        tokenizer: Tokenizer for decoding
        dataloader: Validation dataloader
        device: Device to run on
        compute_metrics: Whether to compute generation metrics
        
    Returns:
        Tuple of (mean_loss, bleu_score)
    """
    model.eval()
    metric = evaluate.load("bleu")
    
    with torch.no_grad():
        mean_sample_losses = []
        bleu_scores = []
        
        for batch in dataloader:
            input_ids = batch.pop("input_ids").to(device)
            labels = batch.pop("labels").to(device)
            attention_mask = batch.pop("attention_mask").to(device)
            bev_embeds = batch.pop("bev_embeds").to(device)
            
            total_loss = 0
            
            for i in range(input_ids.shape[1]):
                # Compute loss
                outputs = model(
                    input_ids=input_ids[:, i],
                    attention_mask=attention_mask[:, i],
                    bev_embeds=bev_embeds,
                    labels=labels[:, i]
                )
                total_loss += outputs.loss.item()
                
                # Compute metrics if requested
                if compute_metrics:
                    generated_ids = model.generate(
                        input_ids=input_ids[:, i],
                        attention_mask=attention_mask[:, i],
                        bev_embeds=bev_embeds,
                        max_new_tokens=50,
                        pad_token_id=tokenizer.eos_token_id
                    )
                    
                    generated_text = tokenizer.batch_decode(
                        generated_ids,
                        skip_special_tokens=False
                    )
                    
                    # Filter labels
                    filtered_labels = [label[label != -100] for label in labels[:, i]]
                    reference_text = tokenizer.batch_decode(
                        filtered_labels,
                        skip_special_tokens=False
                    )
                    
                    score = metric.compute(
                        predictions=generated_text,
                        references=reference_text
                    )
                    bleu_scores.append(score["bleu"])
            
            mean_sample_losses.append(total_loss / input_ids.shape[1])
    
    model.train()
    
    mean_loss = sum(mean_sample_losses) / len(mean_sample_losses)
    bleu_score = sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0.0
    
    return mean_loss, bleu_score


class BEVQADataset(Dataset):
    """
    Dataset class for BEV-based Question Answering tasks.
    
    Handles loading and processing of BEV maps with associated QA pairs
    for autonomous driving scenarios.
    """
    
    def __init__(
        self,
        dataset: Optional[Subset],
        dataset_path: str,
        version: str,
        tokenizer: AutoTokenizer,
        nusc: NuScenes,
        read_stack: bool,
        use_bev_fusion: bool,
        unload_model: bool,
        device: torch.device,
        prompt_path: str,
        context_path: str,
        frame_idx: int = 24,
        num_query_tokens: int = 32,
        context_training: bool = False
    ):
        """Initialize BEV QA Dataset."""
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.num_query_tokens = num_query_tokens
        self.frame_idx = frame_idx
        self.read_stack = read_stack
        self.nusc = nusc
        self.dataset_path = dataset_path
        self.device = device
        self.unload_model = unload_model
        self.use_bev_fusion = use_bev_fusion
        self.context_training = context_training
        
        # Get version-specific paths
        base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.nusc_qa_path, self.mmcv_bev_config_path = DatasetConfig.get_paths(version, base_path)
        
        # Load system prompts
        self.system_prompts = self._load_prompts(prompt_path)
        
        # Load context if training with context
        self.context = None
        if self.context_training and context_path:
            self.context = self._load_json_file(os.path.join(base_path, context_path))
        
        # Setup BEV fusion if needed
        self.bev_encoder = None
        if self.use_bev_fusion:
            self.bev_encoder = self._load_bev_fusion()
            if not self.unload_model:
                self.bev_encoder.model.to(self.device)
    
    def __len__(self) -> int:
        """Return dataset length."""
        return len(self.dataset) if self.dataset is not None else 0
    
    def __getitem__(self, idx: int) -> Dict:
        """Get item at index."""
        return self.dataset[idx]
    
    def collate_fn(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        Collate batch samples into tensors.
        
        Args:
            batch: List of sample dictionaries
            
        Returns:
            Dictionary of batched tensors
        """
        batch_stacked_bev_maps = []
        batch_input_ids = []
        batch_attention_masks = []
        batch_labels = []
        
        for sample in batch:
            # Stack BEV maps
            frame_token = sample["frame_token"]
            batch_stacked_bev_maps.append(self._stack_bev_maps(frame_token))
            
            # Extract and tokenize QA
            input_ids, attention_mask, labels = self._extract_sample_qa(sample)
            batch_input_ids.append(input_ids)
            batch_attention_masks.append(attention_mask)
            batch_labels.append(labels)
        
        # Create processed batch
        processed_batch = {
            "bev_embeds": torch.stack(batch_stacked_bev_maps),
            "input_ids": torch.stack(self._pad_batch(batch_input_ids, "input_ids")),
            "attention_mask": torch.stack(self._pad_batch(batch_attention_masks, "attention_mask")),
            "labels": torch.stack(self._pad_batch(batch_labels, "labels"))
        }
        
        return processed_batch
    
    def load_sorted_qa_dataset(self) -> List[Dict]:
        """
        Load and sort QA dataset by timestamp.
        
        Returns:
            List of dataset samples
        """
        qa_pairs = self._load_json_file(self.nusc_qa_path)
        dataset = []
        
        for scene_token in qa_pairs.keys():
            frame_tokens = list(qa_pairs[scene_token]["key_frames"].keys())
            
            # Sort tokens by timestamp (newest first)
            timestamps = [
                self.nusc.get("sample", token)["timestamp"]
                for token in frame_tokens
            ]
            sorted_tokens = np.array(frame_tokens)[np.argsort(timestamps)][::-1]
            
            dataset = self._create_dataset_entries(
                sorted_tokens,
                qa_pairs,
                scene_token,
                dataset
            )
        
        return dataset
    
    def get_image_paths(self, idx: int) -> List[List[str]]:
        """
        Get image paths for all camera views for a sample.
        
        Args:
            idx: Sample index
            
        Returns:
            List of lists containing image paths for each frame and camera
        """
        cam_views = [
            "CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
            "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT"
        ]
        
        image_paths = []
        for frame_token in self.dataset[idx]["frame_token"]:
            sample = self.nusc.get("sample", frame_token)["data"]
            frame_views = []
            
            for cam_view in cam_views:
                sensor = self.nusc.get("sample_data", sample[cam_view])
                frame_views.append(os.path.join(self.dataset_path, sensor["filename"]))
            
            image_paths.append(frame_views)
        
        return image_paths
    
    # Private methods
    
    def _stack_bev_maps(self, frame_tokens: Union[str, List[str]]) -> torch.Tensor:
        """Stack BEV maps for given frame tokens."""
        if self.use_bev_fusion:
            return self._stack_bev_maps_with_fusion(frame_tokens)
        
        if self.read_stack:
            path = os.path.join(
                self.dataset_path,
                "bev_maps/stacked_bev_maps",
                f"{frame_tokens}.pt"
            )
            return torch.load(path, weights_only=True)
        
        # Load individual maps
        stacked_maps = []
        for idx, token in enumerate(frame_tokens):
            if idx == self.frame_idx:
                break
            
            path = os.path.join(self.dataset_path, "bev_maps", f"{token}.pt")
            stacked_maps.append(
                torch.load(path, weights_only=True, map_location="cpu")
            )
        
        # Pad if necessary
        if len(stacked_maps) < self.frame_idx:
            padding = [torch.zeros_like(stacked_maps[0])] * (self.frame_idx - len(stacked_maps))
            stacked_maps.extend(padding)
        
        return torch.stack(stacked_maps, dim=0)
    
    def _stack_bev_maps_with_fusion(self, frame_tokens: List[str]) -> torch.Tensor:
        """Stack BEV maps using BEV fusion model."""
        data_list = self._load_json_file(self.mmcv_bev_config_path)["data_list"]
        nuscenes_samples_path = os.path.join(self.dataset_path, "samples/")
        
        if self.unload_model:
            self.bev_encoder.model.to(self.device)
        
        stacked_maps = []
        for token in frame_tokens:
            idx = next(i for i, item in enumerate(data_list) if item["token"] == token)
            bev_map, _ = self.bev_encoder.generate_bev_map(
                dataset_root=nuscenes_samples_path,
                data_list=data_list[idx]
            )
            stacked_maps.append(bev_map)
            
            if len(stacked_maps) == self.frame_idx:
                break
        
        if self.unload_model:
            self.bev_encoder.model.to("cpu")
        
        # Pad if necessary
        if len(stacked_maps) < self.frame_idx:
            padding = [torch.zeros_like(stacked_maps[0])] * (self.frame_idx - len(stacked_maps))
            stacked_maps.extend(padding)
        
        return torch.stack(stacked_maps, dim=0)
    
    def _extract_sample_qa(self, sample: Dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract and tokenize QA pairs from sample."""
        sample_qa = []
        
        # Add scene description
        system_prompt = self.system_prompts["common"]
        msg = self._format_chat_message(
            question="Give a short scene description.",
            answer=sample["scene_description"],
            system_prompt=system_prompt
        )
        sample_qa.append(msg)
        
        # Add task-specific QA pairs
        for task in TASKS:
            system_prompt = self.system_prompts[task]
            context = sample["context"][task]
            
            for qa_pair in sample["QA"][task]:
                msg = self._format_chat_message(
                    question=qa_pair["Q"],
                    answer=qa_pair["A"],
                    prev_qa_summary=context,
                    system_prompt=system_prompt
                )
                sample_qa.append(msg)
        
        # Tokenize using chat template
        encoding = self.tokenizer.apply_chat_template(
            sample_qa,
            tokenize=True,
            truncation=True,
            padding="longest",
            add_special_tokens=False,
            add_generation_prompt=False,
            return_attention_mask=True,
            return_assistant_tokens_mask=True,
            return_dict=True
        )
        
        # Process assistant masks (fix for Qwen models)
        assistant_masks = np.array(encoding["assistant_masks"])
        if "qwen" in self.tokenizer.name_or_path.lower():
            idx_return = np.where(np.array(encoding["input_ids"]) == 77091)
            if len(idx_return) > 1:
                arr, idx = idx_return
                for a, i in zip(arr, idx):
                    assistant_masks[a, i + 2:] = 1
        
        # Create input_ids and labels
        input_ids = torch.tensor(encoding["input_ids"])
        labels = input_ids.clone()
        
        # Mask question tokens in input_ids and labels
        input_ids[assistant_masks == 1] = self.tokenizer.pad_token_id
        labels[assistant_masks == 0] = -100
        
        # Mask padding tokens in labels
        for i in range(labels.shape[0]):
            pad_indices = np.where(labels[i] == self.tokenizer.pad_token_id)[0]
            if len(pad_indices) > 0:
                labels[i, pad_indices[0] + 1:] = -100
        
        attention_mask = torch.tensor(encoding["attention_mask"])
        
        return input_ids, attention_mask, labels
    
    def _format_chat_message(
        self,
        question: str,
        answer: str,
        prev_qa_summary: str = "",
        system_prompt: str = ""
    ) -> List[Dict[str, str]]:
        """Format chat message with BEV tokens."""
        # Determine BEV tokens based on model
        if "qwen" in self.tokenizer.name_or_path.lower():
            bev_token = "<|vision_pad|>" * self.num_query_tokens
            bev_start = "<|vision_start|>"
            bev_end = "<|vision_end|>"
        else:
            bev_token = "<|reserved_special_token_5|>" * self.num_query_tokens
            bev_start = "<bev_start>"
            bev_end = "<bev_end>"
        
        return [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"{prev_qa_summary}{bev_start}{bev_token}{bev_end}{question}"
            },
            {"role": "assistant", "content": answer}
        ]
    
    def _pad_batch(self, batch: List[torch.Tensor], value_type: str) -> List[torch.Tensor]:
        """Pad batch samples to same size."""
        pad_value = {
            "input_ids": self.tokenizer.pad_token_id,
            "labels": -100,
            "attention_mask": 0
        }.get(value_type, 0)
        
        max_rows = max(sample.size(0) for sample in batch)
        max_cols = max(sample.size(1) for sample in batch)
        
        padded_batch = [
            torch.nn.functional.pad(
                sample,
                [0, max_cols - sample.size(1), 0, max_rows - sample.size(0)],
                value=pad_value
            )
            for sample in batch
        ]
        
        return padded_batch
    
    def _create_dataset_entries(
        self,
        sorted_frame_tokens: np.ndarray,
        qa_pairs: Dict,
        scene_token: str,
        dataset: List[Dict]
    ) -> List[Dict]:
        """Create dataset entries from sorted frame tokens."""
        for idx, frame_token in enumerate(sorted_frame_tokens):
            # Extract historic frames
            historic_tokens = []
            current_token = self.nusc.get("sample", frame_token)
            
            for _ in range(self.frame_idx):
                historic_tokens.append(current_token["token"])
                if current_token["prev"] == "":
                    break
                current_token = self.nusc.get("sample", current_token["prev"])
            
            # Get QA pairs and clean redundant keys
            qa_pair = qa_pairs[scene_token]["key_frames"][frame_token]["QA"]
            for task in TASKS:
                for qa_idx in range(len(qa_pair[task])):
                    for key in REDUNDANT_QA_KEYS:
                        qa_pair[task][qa_idx].pop(key, None)
            
            # Build task summaries for context
            task_summary = {}
            if self.context_training and self.context:
                context = self.context[historic_tokens[0]].split("\n\n")
                for task_idx, task in enumerate(TASKS):
                    task_summary[task] = "\n".join(context[:task_idx + 1])
            else:
                task_summary = {task: "" for task in TASKS}
            
            dataset.append({
                "frame_idx": idx,
                "scene_token": scene_token,
                "scene_description": qa_pairs[scene_token]["scene_description"],
                "frame_token": historic_tokens,
                "QA": qa_pair,
                "context": task_summary
            })
        
        return dataset
    
    def _load_prompts(self, path: str) -> Dict[str, str]:
        """Load system prompts from JSON file."""
        prompts = self._load_json_file(path)
        
        # If single prompt, replicate for all tasks
        if len(prompts) == 1 and "common" in prompts:
            for task in TASKS:
                prompts[task] = prompts["common"]
        
        return prompts
    
    def _load_json_file(self, path: str) -> Dict:
        """Load JSON file."""
        with open(path, "r") as f:
            return json.load(f)
    
    def _load_bev_fusion(self):
        """Load BEV fusion model (placeholder - implement based on your BEV fusion module)."""
        # This should be implemented based on your actual BEV fusion model
        raise NotImplementedError("BEV fusion loading not implemented")


class GarbageCollector:
    """Context manager for garbage collection and CUDA cache clearing."""
    
    def __enter__(self):
        """Enter context: collect garbage and clear CUDA cache."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_max_memory_allocated()
        return self
    
    def __exit__(self, *exc):
        """Exit context: collect garbage and clear CUDA cache."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()