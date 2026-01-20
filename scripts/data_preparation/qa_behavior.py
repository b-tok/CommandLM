from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)
import numpy as np
from nuscenes.nuscenes import NuScenes
from torch.utils.data import DataLoader

import json


"""
    - Create system prompt for each question type
    - Create dataset summaries, provide llm additional context, see context.txt for format
    - Create additional behavior questions
"""


DATASET_ROOT = "data/nuscenes/"
VERSION = "v1.0-mini"

if VERSION == "v1.0-mini":
    QA_DATA_CONF = "data/v1_0_train_nus_mini.json"
elif VERSION == "v1.0-trainval":
    QA_DATA_CONF = "data/v1_1_train_nus.json"
else:
    print("unknown version: ", VERSION)
    exit()


class GenerationDataset():
    def __init__(self, version, dataset_root, qa_data_conf, *args, **kwargs):
        self.nusc = NuScenes(version, dataroot=dataset_root)
        self.dataset_root = dataset_root
        self.qa_config = qa_data_conf
        self.dataset = None
        self.frame_idx = 24
        
    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]
    
    def collate_fn(self, batch):
        image_paths = []
        ques_ans = []
        for idx, sample in enumerate(batch):
            frame_tokens = sample["frame_token"]
            image_paths.append(self.get_image_paths(frame_tokens))
            ques_ans.append(["scene_description", sample["scene_description"], sample["QA"]])
        
        return image_paths, ques_ans, frame_tokens 

    def get_image_paths(self, frame_tokens):
        cam_views = [
            "CAM_FRONT_LEFT",
            "CAM_FRONT",
            "CAM_FRONT_RIGHT",
            "CAM_BACK_RIGHT",
            "CAM_BACK",
            "CAM_BACK_LEFT",
        ]
        image_paths = {}
        for frame_token in frame_tokens: #self.dataset[idx]["frame_token"]:
            sample = self.nusc.get("sample", frame_token)["data"]
            for cam_view in cam_views:
                sensor = self.nusc.get("sample_data", sample[cam_view])
                if cam_view not in image_paths:
                    image_paths[cam_view] = []
                image_paths[cam_view].append(self.dataset_root + sensor["filename"])
        return image_paths
    
    def create_dataset_keys(self, sorted_frame_tokens, qa, scene_token, dataset):
        # all tokens; add historic frames, QAs, scene desc, scene idx
        for idx, sorted_frame_token in enumerate(sorted_frame_tokens):
            # extract last 2 seconds
            historic_tokens = []

            # do until no previous frame for token
            current_token = self.nusc.get("sample", sorted_frame_token)
            for i in range(self.frame_idx):
                historic_tokens.append(current_token["token"])
                if current_token["prev"] == "":
                    break
                current_token = self.nusc.get("sample", current_token["prev"])

            qa_pair = qa[scene_token]["key_frames"][sorted_frame_token]["QA"]

            # prepare QA key, remove redundant fields
            for question_type in [
                "perception",
                "prediction",
                "planning",
                "behavior",
            ]:
                for redundant_key in [
                    "C",
                    "con_up",
                    "con_down",
                    "cluster",
                    "layer",
                ]:
                    for qa_idx, _ in enumerate(qa_pair[question_type]):
                        del qa_pair[question_type][qa_idx][redundant_key]

            dataset.append(
                {
                    "frame_idx": idx,
                    "scene_token": scene_token,
                    "scene_description": qa[scene_token]["scene_description"],
                    "frame_token": historic_tokens,
                    "QA": qa_pair,
                }
            )
        return dataset


    def load_sorted_qa_dataset(self):
        with open(self.qa_config, "r") as json_data:
            qa = json.load(json_data)
        json_data.close()

        # pass through all samples, and save the index
        dataset = []
        scene_tokens = list(qa.keys())
        for scene_token in scene_tokens:
            frame_tokens = list(qa[scene_token]["key_frames"].keys())

            # sort tokens with last frame being only relevant frame
            timestamps = [
                self.nusc.get("sample", frame_token)["timestamp"]
                for frame_token in frame_tokens
            ]
            sorted_frame_tokens = np.array(frame_tokens)[np.argsort(timestamps)][::-1]
            dataset = self.create_dataset_keys(
                sorted_frame_tokens, qa, scene_token, dataset
            )
        self.dataset = dataset
        return dataset

gen_data = GenerationDataset(VERSION, DATASET_ROOT, QA_DATA_CONF)
dataset = gen_data.load_sorted_qa_dataset()

dataloader = DataLoader(
    gen_data,
    batch_size=1,
    collate_fn=gen_data.collate_fn,
    shuffle=False,
)

model_id="Qwen/Qwen2.5-72B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
     model_id,
     device_map="auto",
     load_in_8bit=True
)
# default processer


def chat_formatter(system_message, message):
    messages = [
        {
            "role": "system",
            "content": system_message
        },
        {
            "role": "user",
            "content": message # QAs
        }
    ]
    return messages

with open("scripts/data_preparation/context_qwen.json", "r") as file:
    context_json = json.load(file)

with open("configs/data_preparation/qa_system_prompt.md", "r") as file:
    qa_prompt = file.read()

with open("configs/data_preparation/qa_general.md", "r") as file:
    general_qa = file.read()



for idx, batch in enumerate(dataloader):
    file = open("scripts/data_preparation/behavior_qwen_extra.json", "r+")
    json_behavior = json.load(file)
    _, ques_answ, frame_tokens = batch
    
    frame_token = frame_tokens[0]
    if frame_token not in json_behavior.keys():
        # read generated file
        context = context_json[frame_token]

        questions = chat_formatter(system_message="you are an assistant which focuses on reformulating questions using context information", 
                                  message=str(context) + "\n" + general_qa) #+ beh_str, qa_prompt)
        
        # Preparation for inference
        text = tokenizer.apply_chat_template(
            questions, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(
            text=[text],
            padding=True,
            return_tensors="pt",
        ).to(model.device)

        # Inference: Generation of the output
        generated_ids = model.generate(**inputs, max_new_tokens=500)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        questions_reformatted = tokenizer.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        #print(questions_reformatted[0])

        messages = chat_formatter(system_message=qa_prompt, 
                                  message=str(context) + "\n" + questions_reformatted[0]) #+ beh_str, qa_prompt)

        # Preparation for inference
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(
            text=[text],
            padding=True,
            return_tensors="pt",
        ).to(model.device)

        # Inference: Generation of the output
        generated_ids = model.generate(**inputs, max_new_tokens=500)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = tokenizer.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        json_behavior[frame_token] = {
                                        "question": questions_reformatted[0],
                                        "answer": output_text[0]
                                     }
        file.seek(0)
        json.dump(json_behavior, file, indent=4)
        file.close()
        print(f"sample {len(list(json_behavior.keys()))}/4072")


    


   


