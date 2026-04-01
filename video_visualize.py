# code from https://github.com/hou-yz/MVDet/tree/master
# modified by Erik Brorsson
import os

os.environ["OMP_NUM_THREADS"] = "1"

import cv2
import numpy as np
import tqdm

from image_visualize import (
    build_dataset,
    build_view_indicators,
    get_frame_predictions,
    get_status_positions,
    load_ground_truth_by_frame,
    render_frame_visualization,
)


def test(dataset_name="multiviewx", pred=False):
    if dataset_name == "multiviewx":
        result_fpath = "/mnt/2024-09-30_15-13-10-806184/test_0/test_0.30_uda.txt"
    elif dataset_name == "wildtrack":
        result_fpath = "/mnt/2024-11-01_13-18-59-051720/test_0/test_0.35.txt"
    else:
        raise Exception("must choose from [wildtrack, multiviewx]")

    dataset = build_dataset(dataset_name)
    bbox_by_pos_cam = dataset.base.read_pom()
    gt_by_frame = load_ground_truth_by_frame(dataset, dataset.gt_fpath)
    results = np.loadtxt(result_fpath, dtype=np.int64)
    results = np.atleast_2d(results)

    video = cv2.VideoWriter(
        f"{dataset_name}_test_pred_100.avi",
        cv2.VideoWriter_fourcc(*"MJPG"),
        2,
        (1580, 1180),
    )

    view_indicator_list = []
    for index in tqdm.tqdm(range(len(dataset))):
        (
            imgs,
            _map_gt,
            _imgs_gt,
            frame,
            proj_mats,
            _,
            projm_img2bevred,
            _projm_imgred2bevred,
            _,
            _,
        ) = dataset.__getitem__(index)

        if not view_indicator_list:
            view_indicator_list = build_view_indicators(dataset, imgs, proj_mats)

        res_map_grid = get_frame_predictions(results, frame, pred)
        status_positions = get_status_positions(dataset, frame, res_map_grid, gt_by_frame)
        img_comb = render_frame_visualization(
            dataset,
            dataset_name,
            imgs,
            frame,
            proj_mats,
            projm_img2bevred,
            view_indicator_list,
            bbox_by_pos_cam,
            status_positions,
        )
        video.write(img_comb)

    video.release()


if __name__ == "__main__":
    test("multiviewx", pred=False)
    # test("wildtrack", pred=False)
