import os
import re

import json

"""
### ADD GENERATED BEHAVIOR QA's TO V1_1 DATASET
"""


dataset_path = "scripts/data_preparation/v1_1_fuse_nus.json"
behavior_qa_path = "scripts/data_preparation/behavior_qwen_extra.json"

with open(behavior_qa_path, "r") as file:
    json_behavior = json.load(file)

with open(dataset_path, "r") as file:
    dataset = json.load(file)

scene_tokens = list(dataset.keys())
beh_frame_tokens = list(json_behavior.keys())

i = 0
for frame_token in beh_frame_tokens:
    # print(frame_token)
    beh_qa_pair={}
    for ques_or_answ in ["question", "answer"]:
        qa = json_behavior[frame_token][ques_or_answ]
        # strip unecessary characters before start of questions
        #idx = qa.find("1.")
        qa =  re.split(r'\n+', qa)  #qa[idx:].strip().split("\n")  # slicer is shorter
        qa_stripped = [lines.lstrip("0123456789.").strip().strip("*").strip() for lines in qa] # 
        if ques_or_answ == "question":
            beh_qa_pair["Q"] = qa_stripped
        else:
            beh_qa_pair["A"] = qa_stripped

    qa_pair = [{"Q": q, "A": a} for q, a in zip(beh_qa_pair["Q"], beh_qa_pair["A"])]

    for scene_token in scene_tokens:
        try:
            beh_qa = dataset[scene_token]["key_frames"][frame_token]["QA"]["behavior"]
            beh_qa += qa_pair
            dataset[scene_token]["key_frames"][frame_token]["QA"]["behavior"] = beh_qa

        except KeyError:
            pass


file = open(dataset_path, "w")
json.dump(dataset, file, indent=4)
file.close()