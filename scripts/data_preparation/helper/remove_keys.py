import os
import json

"""
remove unnecessary keys from dataset
"""

data_path = "scripts/data_preparation/v1_1_fuse_nus.json"
combined_data_path = "data/v1_1_fuse_nus_clean.json"

with open(data_path, "r") as json_data:
    og_data = json.load(json_data)

if not os.path.exists(combined_data_path):
        # If the file does not exist, create it with an empty dictionary (or any default data)
        with open(combined_data_path, 'w') as file:
            json.dump({}, file)

tasks = [
            "perception",
            "prediction",
            "planning",
            "behavior",
        ]


dataset = []
scene_dict = {}
scene_tokens = list(og_data.keys())

# extract qa's from dataset
for scene_token in scene_tokens:
    frame_tokens = list(og_data[scene_token]["key_frames"].keys())
    scene_dict[scene_token] = {
                        "scene_description":og_data[scene_token]["scene_description"],
                        "key_frames": {}
                        }
    for frame_token in frame_tokens:
        ques_answ = {}
        for qa in og_data[scene_token]["key_frames"][frame_token]["QA"]:
            task_type = {}
            for task in tasks:
                qa_list = []
                for single_qa in og_data[scene_token]["key_frames"][frame_token]["QA"][task]:
                    qa_list.append({
                        "Q": single_qa["Q"],
                        "A": single_qa["A"]
                    })
                task_type[task] = qa_list
        ques_answ["QA"] = task_type
        #scene_dict["key_frames"][frame_token] = ques_answ

        scene_dict[scene_token]["key_frames"][frame_token] = {}
        scene_dict[scene_token]["key_frames"][frame_token] = ques_answ

with open(combined_data_path, "r+") as json_data:
    json.dump(scene_dict, json_data, indent=4)
exit()
# add behavior qa's to the set
beh_data_path = "scripts/data_preparation/behavior_qwen.json"
with open(beh_data_path, "r") as json_data:
    beh_data = json.load(json_data)

frame_tokens = list(beh_data.keys())
for scene_token in scene_tokens:
    og_frame_tokens = list(scene_dict[scene_token]["key_frames"].keys())
    for og_frame_token in og_frame_tokens:
        for frame_token in frame_tokens:
            if frame_token == og_frame_token:
                scene_dict[scene_token]["key_frames"][og_frame_token]["QA"][tasks[-1]].append(beh_data[frame_token])


with open(combined_data_path, "r+") as json_data:
    json.dump(scene_dict, json_data, indent=4)