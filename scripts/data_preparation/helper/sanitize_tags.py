import os
import sys

sys.path.append(".")
import json

"""
### remove c tags from dataset and replace with <|object_ref_start|>obj 1<|object_ref_end|>
"""

dataset_path = "scripts/data_preparation/v1_1_fuse_nus.json"


file = open(dataset_path, "r")
dataset = json.load(file)
file.close()

scene_tokens = list(dataset.keys())
print(scene_tokens[0])
print(dataset[scene_tokens[0]]["key_frames"])

frame_tokens = list(dataset[scene_tokens[0]]["key_frames"].keys())
print(frame_tokens)

print(dataset[scene_tokens[0]]["key_frames"][frame_tokens[0]]["key_object_infos"].keys())
c_tags = list(dataset[scene_tokens[0]]["key_frames"][frame_tokens[0]]["key_object_infos"].keys())
"""
    Categories: Vehicle, Traffic element, Cycle, Pedestrian
"""
print(dataset[scene_tokens[0]]["key_frames"][frame_tokens[0]]["key_object_infos"][c_tags[0]])

c_tags = ["<c1>", "<c2>", "<c3>", "<c4>", "<c5>", "<c6>", ]
for scene_token in dataset.keys():
    print(scene_token)
    for frame_token in dataset[scene_token]["key_frames"].keys():
        print(frame_token)
        qa_tasks = dataset[scene_token]["key_frames"][frame_token]["QA"]
        for qa_task in qa_tasks.keys():
            print(qa_tasks[qa_task])
            for qa in qa_tasks[qa_task]:
                print(qa)

                exit()
            
        exit()


