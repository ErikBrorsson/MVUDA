import argparse
import os
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import tqdm

from multiview_detector.datasets import MultiviewX, Wildtrack, frameDataset
from multiview_detector.utils.geometry import warp_features_pytorch

STATUS_STYLES = {
    "tp": {"label": "TP", "color": (0, 200, 0)},
    "fn": {"label": "FN", "color": (0, 0, 255)},
    "fp": {"label": "FP", "color": (0, 165, 255)},
}


def _traget_transform(target, kernel):
    with torch.no_grad():
        target = F.conv2d(
            target,
            kernel.float().to(target.device),
            padding=int((kernel.shape[-1] - 1) / 2),
        )
    return target


def get_start_end_line(line1, proj_mats, dataset_name):
    grid = line1.reshape((2, -1))
    grid_homo = torch.ones((3, grid.shape[1]))
    grid_homo[0:2, :] = grid
    grid_homo = grid_homo.unsqueeze(0)
    grid_persp = torch.bmm(proj_mats, grid_homo.to("cuda:0")).cpu().numpy().squeeze()
    z = grid_persp[2, :].copy()

    grid_persp = grid_persp / z * 270 / 720
    grid_persp = grid_persp.reshape(3, len(z))

    start = None
    end = None
    for i in range(len(z)):
        if dataset_name == "wildtrack":
            if z[i] <= 0:
                continue
        elif dataset_name == "multiviewx":
            if z[i] >= 0:
                continue
        if start is None:
            start = [int(x) for x in (grid_persp[0, i], grid_persp[1, i])]
        else:
            end = [int(x) for x in (grid_persp[0, i], grid_persp[1, i])]

    return start, end


def draw_bev_region_on_image(img, reducedgrid_shape, projm_img2bevred, dataset_name):
    bev_w, bev_h = reducedgrid_shape
    x = torch.linspace(0, bev_h - 1, int(bev_h))
    y = torch.linspace(0, bev_w - 1, int(bev_w))
    mesh = torch.meshgrid([x, y], indexing="xy")
    grid = torch.concat([mesh[0].unsqueeze(0), mesh[1].unsqueeze(0)])

    line1 = grid[:, :, -1]
    start, end = get_start_end_line(line1, projm_img2bevred, dataset_name)
    if start is not None and end is not None:
        img = cv2.line(img, tuple(start), tuple(end), (255, 0, 0))

    line1 = grid[:, :, 0]
    start, end = get_start_end_line(line1, projm_img2bevred, dataset_name)
    if start is not None and end is not None:
        img = cv2.line(img, tuple(start), tuple(end), (255, 0, 0))

    line1 = grid[:, 0, :]
    start, end = get_start_end_line(line1, projm_img2bevred, dataset_name)
    if start is not None and end is not None:
        img = cv2.line(img, tuple(start), tuple(end), (255, 0, 0))

    line1 = grid[:, -1, :]
    start, end = get_start_end_line(line1, projm_img2bevred, dataset_name)
    if start is not None and end is not None:
        img = cv2.line(img, tuple(start), tuple(end), (255, 0, 0))

    return img


def display_cam_layout(img, view_indicator_list, dataset, dataset_name):
    temp = 255 * img
    temp = np.maximum(temp, 0)
    temp = np.minimum(255, temp)
    temp = temp.astype(np.uint8)
    drawing = np.zeros((temp.shape[0], temp.shape[1], 3))
    drawing = np.repeat(np.expand_dims(temp, axis=2), 3, axis=2)
    color_list = [
        (0, 255, 0),
        (0, 0, 255),
        (255, 127, 0),
        (0, 255, 127),
        (127, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
    ]

    extrinsics = dataset.base.extrinsic_matrices

    for cam_i, cam in enumerate(extrinsics.keys()):
        view = view_indicator_list[cam_i]
        temp = (255 * view[0][0, :, :].detach().cpu().numpy()).astype(np.uint8)
        temp = cv2.resize(temp, (drawing.shape[1], drawing.shape[0]), cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(temp, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        drawing = cv2.drawContours(drawing, contours, -1, color_list[cam], 1)

    if dataset_name == "wildtrack":
        c_grid = [
            [170, 330],
            [930, 100],
            [700, 340],
            [120, 290],
            [520, 50],
            [10, 80],
            [350, 358],
        ]
    elif dataset_name == "multiviewx":
        c_grid = [
            [170, 450],
            [130, 60],
            [500, 80],
            [690, 475],
            [680, 280],
            [35, 250],
            [350, 358],
        ]
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    for i, _ in extrinsics.items():
        drawing = cv2.putText(
            drawing,
            f"C{i + 1}",
            (c_grid[i][0], c_grid[i][1]),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color_list[i],
            2,
            cv2.LINE_AA,
        )

    drawing[0, :, 0] = 255
    drawing[0, :, 1] = 0
    drawing[0, :, 2] = 0
    drawing[-1, :, 0] = 255
    drawing[-1, :, 1] = 0
    drawing[-1, :, 2] = 0
    drawing[:, 0, 0] = 255
    drawing[:, 0, 1] = 0
    drawing[:, 0, 2] = 0
    drawing[:, -1, 0] = 255
    drawing[:, -1, 1] = 0
    drawing[:, -1, 2] = 0
    return drawing


def build_dataset(dataset_name):
    if dataset_name == "multiviewx":
        return frameDataset(
            MultiviewX(os.path.expanduser("/data/MultiviewX"), cameras=[3, 4, 5]),
            False,
            T.Compose([T.Resize([270, 480]), T.ToTensor()]),
        )
    if dataset_name == "wildtrack":
        return frameDataset(
            Wildtrack("/data/Wildtrack"),
            False,
            T.Compose([T.Resize([270, 480]), T.ToTensor()]),
        )
    raise ValueError("dataset_name must be one of ['wildtrack', 'multiviewx']")


def load_ground_truth_by_frame(dataset, gt_fpath):
    gt_rows = np.loadtxt(gt_fpath, dtype=np.int64)
    gt_rows = np.atleast_2d(gt_rows)
    gt_by_frame = {}
    for frame, grid_x, grid_y in gt_rows:
        worldgrid = (int(grid_x), int(grid_y))
        gt_by_frame.setdefault(int(frame), {})[worldgrid] = worldgrid_to_pos(dataset, worldgrid)
    return gt_by_frame


def worldgrid_to_pos(dataset, worldgrid):
    return int(dataset.base.get_pos_from_worldgrid(np.asarray(worldgrid, dtype=np.int64)))


def get_frame_predictions(results, frame, pred):
    if pred:
        res_map_grid = results[results[:, 0] * 5 == frame, 1:]
        temp = np.zeros_like(res_map_grid)
        temp[:, 0] = res_map_grid[:, 1]
        temp[:, 1] = res_map_grid[:, 0]
        return temp.astype(np.int64)
    return results[results[:, 0] == frame, 1:].astype(np.int64)


def get_status_positions(dataset, frame, res_map_grid, gt_by_frame):
    pred_positions = {tuple(map(int, worldgrid)): worldgrid_to_pos(dataset, worldgrid) for worldgrid in res_map_grid}
    gt_positions = gt_by_frame.get(int(frame), {})
    gt_items = [{"worldgrid": worldgrid, "pos_id": pos_id} for worldgrid, pos_id in gt_positions.items()]
    pred_items = [{"worldgrid": worldgrid, "pos_id": pos_id} for worldgrid, pos_id in pred_positions.items()]

    matched_gt = set()
    matched_pred = set()
    if gt_items and pred_items:
        gt_coords = np.asarray([item["worldgrid"] for item in gt_items], dtype=np.float32)
        pred_coords = np.asarray([item["worldgrid"] for item in pred_items], dtype=np.float32)
        dist = np.linalg.norm(gt_coords[:, None, :] - pred_coords[None, :, :], axis=2)
        threshold = 20.0
        cost = dist.copy()
        cost[cost > threshold] = 1e6
        row_ind, col_ind = linear_sum_assignment(cost)
        for gt_idx, pred_idx in zip(row_ind, col_ind):
            if dist[gt_idx, pred_idx] <= threshold:
                matched_gt.add(gt_idx)
                matched_pred.add(pred_idx)

    return {
        "tp": [pred_items[idx] for idx in sorted(matched_pred)],
        "fn": [gt_items[idx] for idx in range(len(gt_items)) if idx not in matched_gt],
        "fp": [pred_items[idx] for idx in range(len(pred_items)) if idx not in matched_pred],
    }


def draw_status_markers(map_img, dataset, status_positions):
    for status in ["fn", "fp", "tp"]:
        color = STATUS_STYLES[status]["color"]
        for item in status_positions[status]:
            worldgrid = item["worldgrid"]
            grid_x, grid_y = map(int, worldgrid)
            if dataset.base.indexing == "xy":
                row = int(grid_y / dataset.grid_reduce)
                col = int(grid_x / dataset.grid_reduce)
            else:
                row = int(grid_x / dataset.grid_reduce)
                col = int(grid_y / dataset.grid_reduce)
            center = (int(col * 3 + 1), int(row * 3 + 1))
            cv2.circle(map_img, center, 5, color, -1)
            cv2.circle(map_img, center, 7, (255, 255, 255), 1)
    return map_img


def draw_status_legend(img, status_positions):
    x0, y0 = 24, 1092
    cv2.rectangle(img, (x0 - 10, y0 - 22), (x0 + 170, y0 + 92), (25, 25, 25), -1)
    cv2.rectangle(img, (x0 - 10, y0 - 22), (x0 + 170, y0 + 92), (220, 220, 220), 1)
    cv2.putText(img, "Status", (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    for idx, status in enumerate(["tp", "fn", "fp"]):
        y = y0 + 24 + idx * 24
        color = STATUS_STYLES[status]["color"]
        count = len(status_positions[status])
        cv2.rectangle(img, (x0, y - 10), (x0 + 12, y + 2), color, -1)
        cv2.putText(
            img,
            f"{STATUS_STYLES[status]['label']}: {count}",
            (x0 + 20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return img


def draw_status_bboxes(img, cam, bbox_by_pos_cam, status_positions):
    for status in ["fn", "fp", "tp"]:
        color = STATUS_STYLES[status]["color"]
        for item in status_positions[status]:
            pos_id = item["pos_id"]
            bbox = bbox_by_pos_cam.get(pos_id, {}).get(cam)
            if bbox is None:
                continue
            bbox = tuple(map(lambda x: int(x / 4), bbox))
            cv2.rectangle(img, tuple(bbox[:2]), tuple(bbox[2:]), color, 1)
    return img


def build_view_indicators(dataset, imgs, proj_mats):
    view_indicator_list = []
    for cam in range(dataset.num_cam):
        view_indicator = torch.ones_like(imgs[cam])
        view_indicator = warp_features_pytorch(
            view_indicator.to("cuda:0").unsqueeze(0),
            torch.linalg.inv(proj_mats[cam]).unsqueeze(0),
            dataset.reducedgrid_shape,
            dataset.camera_orient,
        )
        view_indicator_list.append(view_indicator.detach().cpu())
    return view_indicator_list


def render_frame_visualization(
    dataset,
    dataset_name,
    imgs,
    frame,
    proj_mats,
    projm_img2bevred,
    view_indicator_list,
    bbox_by_pos_cam,
    status_positions,
):
    grid_size = list(map(lambda x: x * 3, dataset.reducedgrid_shape))
    footer_height = 120
    img_comb = np.zeros([1060 + footer_height, 1580, 3]).astype("uint8")
    map_res = np.zeros(dataset.reducedgrid_shape)

    for status in ["tp", "fp"]:
        for item in status_positions[status]:
            worldgrid = item["worldgrid"]
            i, j = (np.asarray(worldgrid) / dataset.grid_reduce).astype(int)
            if dataset.base.indexing == "xy":
                i, j = j, i
            map_res[i, j] = 1

    map_res = _traget_transform(
        torch.from_numpy(map_res).unsqueeze(0).unsqueeze(0).float(),
        dataset.map_kernel,
    )
    map_res = F.interpolate(map_res, grid_size).squeeze().numpy()
    map_res = display_cam_layout(map_res, view_indicator_list, dataset, dataset_name)
    map_res = np.uint8(map_res)
    map_res = draw_status_markers(map_res, dataset, status_positions)
    map_res = cv2.putText(
        map_res,
        "Ground Plane",
        (0, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (87, 59, 233),
        2,
        cv2.LINE_AA,
    )

    img_comb[580 : 580 + grid_size[0], 500 : 500 + grid_size[1]] = map_res

    for cam_i, cam in enumerate(dataset.cameras):
        img = (imgs[cam_i].cpu().numpy().transpose([1, 2, 0]) * 255).astype("uint8")
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        proj_mat = torch.linalg.inv(projm_img2bevred[cam_i]).float().to("cuda:0").unsqueeze(0)
        img = draw_bev_region_on_image(img, dataset.reducedgrid_shape, proj_mat, dataset_name)
        img = draw_status_bboxes(img, cam, bbox_by_pos_cam, status_positions)
        img = cv2.putText(
            img,
            f"Camera {cam + 1}",
            (0, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (87, 59, 233),
            2,
            cv2.LINE_AA,
        )
        i, j = cam // 3, cam % 3
        img_comb[i * 290 : i * 290 + 270, j * 500 : j * 500 + 480] = img

    img_comb = draw_status_legend(img_comb, status_positions)
    return img_comb


def render_images(dataset_name, result_fpath, output_dir, pred=False):
    dataset = build_dataset(dataset_name)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bbox_by_pos_cam = dataset.base.read_pom()
    gt_by_frame = load_ground_truth_by_frame(dataset, dataset.gt_fpath)
    results = np.loadtxt(result_fpath, dtype=np.int64)
    results = np.atleast_2d(results)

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

        frame_output_path = output_dir / f"frame_{frame:04d}.jpg"
        cv2.imwrite(str(frame_output_path), img_comb)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Render MVUDA visualization frames as individual images.",
    )
    parser.add_argument(
        "--dataset",
        choices=["wildtrack", "multiviewx"],
        required=True,
        help="Dataset used to interpret the result file.",
    )
    parser.add_argument(
        "--result-file",
        required=True,
        help="Path to the detection result txt file.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where rendered images will be written.",
    )
    parser.add_argument(
        "--pred",
        action="store_true",
        help="Use prediction frame conversion logic from video_visualize.py.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    render_images(args.dataset, args.result_file, args.output_dir, pred=args.pred)
