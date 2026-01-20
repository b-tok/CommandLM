"""
change _base_ path in configs/bevfusion/bevfusion_lidar_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d.py
CONDA_ENV_PATH
conda needs own cuda toolkit
"""

import os
import sys
sys.path.append("..")

from mmdet3d.apis import init_model

from copy import deepcopy
from os import path as osp
import torch
import torch.nn as nn
from mmengine.dataset import Compose, pseudo_collate
import json


class BEVEncoder:

    def __init__(
        self, config_file, ann_file, checkpoint=None, device="cuda:0", cam_type="all"
    ):
        self.cam_type = cam_type
        self.ann_file = ann_file

        sys.stdout = open(os.devnull, "w")
        self.model = init_model(
            config=config_file, checkpoint=checkpoint, device=device
        )
        sys.stdout = sys.__stdout__
        print(
            "BEVEncoder: Probably loads checkpoint by local backend from path:",
            checkpoint,
            "\n",
        )

    def generate_bev_map(self, data_list, dataset_root):

        cfg = self.model.cfg

        # build the data pipeline
        test_pipeline = deepcopy(cfg.test_dataloader.dataset.pipeline)
        test_pipeline = Compose(test_pipeline)
        data = []

        for _, img_info in data_list["images"].items():
            img_info["img_path"] = osp.join(dataset_root, img_info["img_path"])
            assert osp.isfile(
                img_info["img_path"]
            ), f'{img_info["img_path"]} does not exist.'
        data_ = dict(
            lidar_points=dict(
                lidar_path=dataset_root
                + "/LIDAR_TOP/"
                + data_list["lidar_points"]["lidar_path"]
            ),
            images=data_list["images"],
        )

        # Using multi-sweeps need `timestamp`
        data_["timestamp"] = data_list["timestamp"]

        data_ = test_pipeline(data_)
        data.append(data_)

        collate_data = pseudo_collate(data)

        # forward the model
        with torch.no_grad():
            results = self.model.test_step(collate_data)

        result = results[0].reshape(results[0].shape[0], results[0].shape[1], -1)
        return result[0], data[0]


if __name__ == "__main__":

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    file_path = os.path.dirname(os.path.abspath(__file__))

    DATASET_ROOT = os.path.join(file_path, "data/nuscenes/samples/")
    ANN_FILE = os.path.join(file_path, "data/nuscenes_infos_train_mini.json")
    CHECKPOINT = os.path.join(file_path, "configs/bevfusion_converted.pth")

    # around 5.4GB of memory per bev image and point cloud
    ve = BEVEncoder(
        config_file= "/home/boris/CommandLM/configs/bevfusion/bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d.py",
        ann_file=ANN_FILE, #"BEVFusion/data/nuscenes/n015-2018-07-24-11-22-45+0800.pkl",
        checkpoint=CHECKPOINT,
        device="cpu"
    )
    with open(ANN_FILE, "r") as json_data:
        annotations = json.load(json_data)
    json_data.close()

    ve.model.to(device)
    result, _ = ve.generate_bev_map(
        data_list=annotations["data_list"][0], dataset_root=DATASET_ROOT
    )

    print(result.shape)
    print(result)
