# Copyright (c) OpenMMLab. All rights reserved.
from argparse import ArgumentParser

import mmcv
from mmdet3d.apis import inference_multi_modality_detector, init_model
from matplotlib import pyplot as plt
import sys

sys.path.append(".")
sys.path.append("..")


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("pcd", help="Point cloud file")
    parser.add_argument("img", help="image file")
    parser.add_argument("ann", help="ann file")
    parser.add_argument("config", help="Config file")
    parser.add_argument("checkpoint", help="Checkpoint file")  ########
    parser.add_argument("--device", default="cuda:0", help="Device used for inference")
    parser.add_argument(
        "--cam-type",
        type=str,
        default="CAM_FRONT",
        help="choose camera type to inference",
    )
    parser.add_argument(
        "--score-thr", type=float, default=0.0, help="bbox score threshold"
    )  ########
    parser.add_argument(
        "--out-dir", type=str, default="demo", help="dir to save results"
    )
    parser.add_argument(
        "--show", action="store_true", help="show online visualization results"
    )
    parser.add_argument(
        "--snapshot",
        action="store_true",
        help="whether to save online visualization results",
    )
    args = parser.parse_args()
    return args


def main(args):
    # build the model from a config file and a checkpoint file
    model = init_model(
        args.config, args.checkpoint, device=args.device
    )  ########################################

    # test a single image and point cloud sample
    result, _ = inference_multi_modality_detector(
        model, args.pcd, args.img, args.ann, args.cam_type
    )  ##########################################
    print(result[0].shape)


if __name__ == "__main__":
    args = parse_args()
    main(args)
