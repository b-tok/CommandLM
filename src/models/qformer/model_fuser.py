"""
    CREATE A NEW BLIP-2 MODEL: REMOVE PROCESSOR AND LLM FROM ORIGINAL BLIP-2, ADD NEW PROJECTION LAYERS, LLM AND TOKENS
"""

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Blip2ForConditionalGeneration,
    PretrainedConfig,
)
from peft import PeftConfig, PeftModel
import torch
import torch.nn as nn
from blip2_bev import Blip2BEV


qf_path = (
    "checkpoints/qformer-1.5B"
)
llm_path = (
    "checkpoints/qwen.2.5-1.5B"
)
qf_type = "Salesforce/blip2-opt-2.7b"
llm_type = "Qwen/Qwen2.5-1.5B-Instruct"


# load tokenizer and save to path
tokenizer = AutoTokenizer.from_pretrained(llm_type)
tokenizer.save_pretrained(llm_path)


# load llm and save to path
llm = AutoModelForCausalLM.from_pretrained(llm_type) 
llm.save_pretrained(llm_path)


# load qformer and save to path
model = Blip2ForConditionalGeneration.from_pretrained(qf_type)
del model.vision_model
del model.language_projection
del model.language_model

model.bev_projection = nn.Linear(32400, model.config.qformer_config.encoder_hidden_size)
model.language_projection = nn.Linear(
    model.config.qformer_config.hidden_size, llm.config.hidden_size
)
model.language_model = llm

print(model.config.model_type)

print(llm.vocab_size)
print(model.config.text_config.vocab_size)

print(model.language_projection)
model.save_pretrained(qf_path)



"""
def compare_model_weights(model1, model2):
    for (name1, param1), (name2, param2) in zip(
        model1.state_dict().items(), model2.state_dict().items()
    ):
        if not torch.equal(param1, param2):
            print(f"Difference found in layer: {name1}")
            return False
    print("Models have identical weights.")
    return True

# compare language model with blip
model = Blip2BEV.from_pretrained(qf_path)
compare_model_weights(model.language_model, llm)
"""
