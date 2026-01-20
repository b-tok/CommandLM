import json
import torch
from multiprocessing import Process

import sys
from pathlib import Path

bevfusion_path = Path(__file__).parent.parent / "src" / "models" / "bevfusion"
sys.path.insert(0, str(bevfusion_path))

from bev_vision_encoder import BEVEncoder


ANN_FILE = "data/nuscenes_infos_train_mini.json"

with open(ANN_FILE, "r") as json_data:
    annotations = json.load(json_data)
json_data.close()

ve = BEVEncoder(
    config_file="configs/bevfusion/bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d.py",
    ann_file=ANN_FILE, 
    checkpoint="checkpoints/bevfusion_converted.pth",
)

start = 0
end = len(annotations["data_list"])
mid = len(annotations["data_list"]) // 2

def generate_bev(start, end):
    for i in range(start, end):
        result, _ = ve.generate_bev_map(
            data_list=annotations["data_list"][i], dataset_root="data/nuscenes/samples/"
        )
        torch.save(
            result,
            "data/nuscenes/bev_maps/" + annotations["data_list"][i]["token"] + ".pt",
        )


def runInParallel(*fns):
    proc = []
    for fn in fns:
        p = Process(target=fn)
        p.start()
        proc.append(p)
    for p in proc:
        p.join()


runInParallel(
    generate_bev(start, mid),
    generate_bev(mid, end),
)