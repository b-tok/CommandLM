import sys
from pathlib import Path

qformer_path = Path(__file__).parent.parent / "src" / "models" / "qformer"
config_path = Path(__file__).parent.parent / "configs"
sys.path.insert(0, str(qformer_path))
sys.path.insert(0, str(config_path))

from blip2_bev import Blip2BEV

from bev_dataset import (
    BEVQADataset,
    load_tokenizer,
    validation_loss,
    setup_lora_and_optimizer,
    create_distributed_dataloaders,
)
from args import create_training_parser, validate_args

import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from datetime import datetime
from peft import PeftModel

import os
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP


parser = create_training_parser()
args = parser.parse_args()

# Validate arguments
validate_args(args)

if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.reset_max_memory_allocated()

# getitem and len methods only work when class is defined in same file
class BEVQADatasetTraining(BEVQADataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]


def setup(rank, world_size):
    # Initialize the process group
    os.environ['MASTER_ADDR'] = '127.0.0.1'  # or the IP of node 0
    os.environ['MASTER_PORT'] = '12355'      # any free port on node 0
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

def cleanup():
    dist.destroy_process_group()

def train(rank, world_size):
    setup(rank, world_size)
    
    learning_rates = {
        "lr_llm": 1e-4, 
        "lr_qformer": 1e-4, 
        "lr_bev_proj": 5e-4,
        "lr_lang_proj": 5e-4 
    }
    undist_model = Blip2BEV.from_pretrained(args.model).to(rank)

    if args.resume_from_checkpoint:
        undist_model = PeftModel.from_pretrained(undist_model, args.peft_model, is_trainable=True)
    
    undist_model, optimizer = setup_lora_and_optimizer(undist_model, learning_rates, args.resume_from_checkpoint)

    token_num = undist_model.config.num_query_tokens
    llm_path = undist_model.llm_name

    undist_model.to(rank)
    model = DDP(undist_model, device_ids=[rank], find_unused_parameters=True, gradient_as_bucket_view=True)
    if args.resume_from_checkpoint:
        optimizer.load_state_dict(torch.load(f"{args.peft_model}/optimizer.pth", map_location=f"cuda:{rank}"))
    
    if rank == 0:
        timestamp = datetime.now().strftime("%H_%M_%S")
        writer = SummaryWriter(f"{args.dataset_path}runs/finetune/{timestamp}")


    tokenizer = load_tokenizer(llm_path)

    #  load nuscenes training set
    train_dl, val_dl, test_dl = create_distributed_dataloaders(
        tokenizer=tokenizer,
        num_queries=model.config.num_query_tokens,
        device=rank,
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
    
    skip_idx = 0
    if args.resume_from_checkpoint:
        # skip ahead in dataloader
        skip_idx = int(args.peft_model.split('sm', 1)[1])

    total_loss, val_loss, bleu = 0, 0, 0
    progress_bar = tqdm(range(args.num_epochs * len(train_dl)))

    model.train()
        
    dist.barrier()
    for epoch in range(args.num_epochs):
        optimizer.train()
        for idx, batch in enumerate(train_dl):
            # skip ahead in dataloader
            if idx <= skip_idx:
                continue

            input_ids = batch.pop("input_ids").to(rank)
            labels = batch.pop("labels").to(rank)
            attention_mask = batch.pop("attention_mask").to(rank)
            bev_embeds = batch.pop("bev_embeds").to(rank)

            sum_total_loss = 0
            
            for i in range(input_ids.shape[1]):
                optimizer.zero_grad()
                outputs = model(
                    input_ids=input_ids[:, i],
                    attention_mask=attention_mask[:, i],
                    bev_embeds=bev_embeds,
                    labels=labels[:, i],
                )
                loss = outputs.loss
                sum_total_loss += loss.item()

                loss.backward()
                optimizer.step()
                
                progress_bar.set_postfix(
                    {
                        "epoch": epoch,
                        "sample": idx,
                        "sub_sample": i,
                        "val_loss": val_loss,
                        "total_loss": total_loss,
                        "sample_loss": loss.item(),
                    }
                )
            progress_bar.update(1)

            total_loss = sum_total_loss / input_ids.shape[1]
            
            del input_ids
            del labels
            del attention_mask
            del bev_embeds
            torch.cuda.empty_cache()
            
            # save current state
            if idx % 250 == 0 and dist.get_rank() == 0 and idx != 0:
                model_path = os.environ['HOME'] + "/default_model_config/full_dataset/"
                model.module.save_pretrained(f"{model_path}ep{epoch}_sm{idx}")
                torch.save(optimizer.state_dict(), f"{model_path}ep{epoch}_sm{idx}/optimizer.pth")

                writer.add_scalar("Loss/train", total_loss, idx)
                writer.flush()


        optimizer.eval()
        model.save_pretrained(f"{args.dataset_path}model/full_dataset/ep{epoch}_sm{idx}")
        # calculate validation loss after every epoch
        val_loss, _ = validation_loss(model, None, validation_dl, rank, False)
        if rank == 0:
            writer.add_scalar("Loss/validation", val_loss, epoch)
            writer.flush()

def main():
    world_size = torch.cuda.device_count()
    mp.spawn(train, args=(world_size,), nprocs=world_size, join=True)

if __name__ == "__main__":
    main()


# Example usage:
# torchrun --nproc_per_node=1 scripts/train_single.py \
#     --dataset_path data/nuscenes \
#     --version v1.0-mini \
#     --model checkpoints/qformer-1.5B \
#     --frames 24 \
#     --batch_size 1 \
#     --num_epochs 1 \
#     --shuffle \
#     --prompt_path configs/llm/prompts/multiprompt.json
#     # --peft_model checkpoints/ep0_sm199 
#     # --resume_from_checkpoint