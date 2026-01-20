"""
Single-GPU training script for BEV QA model.
"""

import sys
from pathlib import Path

# Add paths
qformer_path = Path(__file__).parent.parent / "src" / "models" / "qformer"
config_path = Path(__file__).parent.parent / "configs"
sys.path.insert(0, str(qformer_path))
sys.path.insert(0, str(config_path))

import torch
from tqdm.auto import tqdm
from peft import PeftModel

# Import from centralized locations
from blip2_bev import Blip2BEV
from bev_dataset import (
    BEVQADataset,
    load_tokenizer,
    create_dataloaders,
    setup_lora_and_optimizer
)
from args import create_training_parser, validate_args


# Dataset wrapper (required for __getitem__ and __len__)
class BEVQADatasetTraining(BEVQADataset):
    """Training dataset wrapper."""
    
    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]


def main():
    # Parse arguments
    parser = create_training_parser()
    args = parser.parse_args()
    
    # Validate arguments
    validate_args(args)
    
    # Setup device
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    
    # Load model
    print(f"Loading model from {args.model}...")
    model = Blip2BEV.from_pretrained(args.model).to(device, torch.float16)
    
    # Resume from checkpoint if specified
    if args.resume_from_checkpoint:
        print(f"Resuming from checkpoint: {args.peft_model}")
        model = PeftModel.from_pretrained(model, args.peft_model, is_trainable=True)
    
    # Setup LoRA and optimizer
    learning_rates = {
        "lr_llm": 1e-4,
        "lr_qformer": 1e-4,
        "lr_bev_proj": 5e-4,
        "lr_lang_proj": 5e-4
    }
    model, optimizer = setup_lora_and_optimizer(
        model,
        learning_rates,
        args.resume_from_checkpoint
    )
    
    # Load tokenizer
    tokenizer = load_tokenizer(model)
    
    # Create dataloaders
    print("Loading dataset...")
    train_dl, val_dl, test_dl = create_dataloaders(
        tokenizer=tokenizer,
        num_queries=model.config.num_query_tokens,
        device=device,
        dataset_path=args.dataset_path,
        version=args.version,
        frames=args.frames,
        batch_size=args.batch_size,
        prompt_path=args.prompt_path,
        context_path=args.context_path,
        read_stack=args.read_stack,
        use_bev_fusion=args.use_bev_fusion,
        unload_model=args.unload_model,
        context_training=args.context_training,
        shuffle=args.shuffle
    )
    
    # Determine starting index if resuming
    skip_idx = 0
    if args.resume_from_checkpoint:
        skip_idx = int(args.peft_model.split('sm', 1)[1])
    
    # Training loop
    total_loss = 0
    val_loss = 0
    progress_bar = tqdm(range(args.num_epochs * len(train_dl)))
    
    model.train()
    for epoch in range(args.num_epochs):
        optimizer.train()
        
        for idx, batch in enumerate(train_dl):
            # Skip ahead if resuming
            if idx <= skip_idx:
                continue
            
            # Move batch to device
            input_ids = batch.pop("input_ids").to(device)
            labels = batch.pop("labels").to(device)
            attention_mask = batch.pop("attention_mask").to(device)
            bev_embeds = batch.pop("bev_embeds").to(device, torch.float16)
            
            sum_total_loss = 0
            
            # Process each sub-sample
            for i in range(input_ids.shape[1]):
                optimizer.zero_grad()
                
                outputs = model(
                    input_ids=input_ids[:, i],
                    attention_mask=attention_mask[:, i],
                    bev_embeds=bev_embeds,
                    labels=labels[:, i]
                )
                
                loss = outputs.loss
                sum_total_loss += loss.item()
                
                loss.backward()
                optimizer.step()
                
                progress_bar.set_postfix({
                    "epoch": epoch,
                    "sample": idx,
                    "sub_sample": i,
                    "val_loss": val_loss,
                    "total_loss": total_loss,
                    "sample_loss": loss.item()
                })
            
            progress_bar.update(1)
            total_loss = sum_total_loss / input_ids.shape[1]
            
            # Free memory
            del input_ids, labels, attention_mask, bev_embeds
            torch.cuda.empty_cache()
        
        # Save checkpoint every 10 epochs
        if epoch % 10 == 0:
            checkpoint_path = f"checkpoints/ep{epoch}_sm{idx}"
            print(f"\nSaving checkpoint to {checkpoint_path}")
            model.save_pretrained(checkpoint_path)
    
    # Save final model
    final_path = f"checkpoints/ep{epoch}_final"
    print(f"\nSaving final model to {final_path}")
    model.save_pretrained(final_path)
    print("Training complete!")


if __name__ == "__main__":
    main()


# Example usage:
# python scripts/train_single.py \
#     --dataset_path data/nuscenes \
#     --version v1.0-mini \
#     --model checkpoints/qformer-1.5B \
#     --frames 24 \
#     --batch_size 1 \
#     --num_epochs 1 \
#     --shuffle \
#     --prompt_path configs/llm/prompts/multiprompt.json