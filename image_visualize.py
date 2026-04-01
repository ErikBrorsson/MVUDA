import argparse
import ast
import os
import re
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
from multiview_detector.evaluation.evaluate import evaluate
from multiview_detector.utils.geometry import warp_features_pytorch

STATUS_STYLES = {
    "tp": {"label": "TP", "color": (0, 200, 0)},
    "fn": {"label": "FN", "color": (0, 0, 255)},
    "fp": {"label": "FP", "color": (0, 165, 255)},
}
SINGLE_VIEW_STYLES = {
    "gt": {"label": "GT", "color": (0, 200, 0), "filename_suffix": "gt"},
    "pred": {"label": "Pred", "color": (0, 0, 255), "filename_suffix": "pred"},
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


def read_target_cameras_from_result_log(result_fpath):
    log_fpath = Path(result_fpath).with_name("test_log.txt")
    if not log_fpath.exists():
        return None
    with open(log_fpath, "r", encoding="utf-8") as f:
        lines = f.readlines()
    if len(lines) < 2:
        return None
    try:
        settings = ast.literal_eval(lines[1].strip())
    except (ValueError, SyntaxError):
        return None
    trg_cams = settings.get("trg_cams")
    if trg_cams in (None, "None", ""):
        return None
    return [int(x) for x in str(trg_cams).split(",")]


def read_settings_from_result_log(result_dir):
    log_fpath = Path(result_dir) / "test_log.txt"
    if not log_fpath.exists():
        raise FileNotFoundError(f"Could not find test_log.txt in {result_dir}")
    with open(log_fpath, "r", encoding="utf-8") as f:
        lines = f.readlines()
    if len(lines) < 2:
        raise ValueError(f"Malformed test_log.txt in {result_dir}")
    try:
        return ast.literal_eval(lines[1].strip()), lines
    except (ValueError, SyntaxError) as exc:
        raise ValueError(f"Could not parse settings from {log_fpath}") from exc


def read_best_threshold_from_log_lines(log_lines):
    best_section = False
    for line in log_lines:
        if "Best results" in line:
            best_section = True
            continue
        if best_section and "cls_thres:" in line:
            match = re.search(r"cls_thres:\s*([0-9.]+)", line)
            if match:
                return float(match.group(1))
    raise ValueError("Could not find best cls_thres in test_log.txt")


def resolve_result_file_and_dataset(result_dir=None, result_file=None, dataset_name=None):
    if result_dir is not None:
        settings, log_lines = read_settings_from_result_log(result_dir)
        best_thres = read_best_threshold_from_log_lines(log_lines)
        resolved_result_file = Path(result_dir) / f"test_{best_thres:.2f}.txt"
        if not resolved_result_file.exists():
            raise FileNotFoundError(f"Could not find {resolved_result_file}")
        resolved_dataset = dataset_name or settings.get("dataset")
        return str(resolved_result_file), resolved_dataset, best_thres
    if result_file is None:
        raise ValueError("Either result_dir or result_file must be provided")
    return result_file, dataset_name, None


def build_dataset(dataset_name, cameras=None):
    if dataset_name == "multiviewx":
        return frameDataset(
            MultiviewX(os.path.expanduser("/data/MultiviewX"), cameras=cameras),
            False,
            T.Compose([T.Resize([270, 480]), T.ToTensor()]),
        )
    if dataset_name == "wildtrack":
        return frameDataset(
            Wildtrack("/data/Wildtrack", cameras=cameras),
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


def draw_single_color_markers(map_img, dataset, items, color):
    for item in items:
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


def draw_single_color_legend(img, label, color, count):
    x0, y0 = 24, 1092
    cv2.rectangle(img, (x0 - 10, y0 - 22), (x0 + 170, y0 + 44), (25, 25, 25), -1)
    cv2.rectangle(img, (x0 - 10, y0 - 22), (x0 + 170, y0 + 44), (220, 220, 220), 1)
    cv2.putText(img, "Status", (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    y = y0 + 24
    cv2.rectangle(img, (x0, y - 10), (x0 + 12, y + 2), color, -1)
    cv2.putText(
        img,
        f"{label}: {count}",
        (x0 + 20, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return img


def draw_single_color_bboxes(img, cam, bbox_by_pos_cam, items, color):
    for item in items:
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


def render_single_color_visualization(
    dataset,
    dataset_name,
    imgs,
    projm_img2bevred,
    view_indicator_list,
    bbox_by_pos_cam,
    items,
    label,
    color,
):
    grid_size = list(map(lambda x: x * 3, dataset.reducedgrid_shape))
    footer_height = 120
    img_comb = np.zeros([1060 + footer_height, 1580, 3]).astype("uint8")
    map_res = np.zeros(dataset.reducedgrid_shape)

    for item in items:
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
    map_res = draw_single_color_markers(map_res, dataset, items, color)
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
        img = draw_single_color_bboxes(img, cam, bbox_by_pos_cam, items, color)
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

    img_comb = draw_single_color_legend(img_comb, label, color, len(items))
    return img_comb


def render_images(dataset_name, result_fpath, output_dir, pred=False):
    target_cameras = read_target_cameras_from_result_log(result_fpath)
    dataset = build_dataset(dataset_name, cameras=target_cameras)
    output_dir = Path(output_dir)
    status_output_dir = output_dir / "status"
    gt_pred_output_dir = output_dir / "gt_pred"
    status_output_dir.mkdir(parents=True, exist_ok=True)
    gt_pred_output_dir.mkdir(parents=True, exist_ok=True)

    bbox_by_pos_cam = dataset.base.read_pom()
    gt_by_frame = load_ground_truth_by_frame(dataset, dataset.gt_fpath)
    results = np.loadtxt(result_fpath, dtype=np.int64)
    results = np.atleast_2d(results)
    recall, precision, moda, modp = evaluate(os.path.abspath(result_fpath), os.path.abspath(dataset.gt_fpath), dataset.base.__name__)
    print(f"Using result file: {result_fpath}")
    print(f"Evaluation: MODA {moda:.1f}%, MODP {modp:.1f}%, precision {precision:.1f}%, recall {recall:.1f}%")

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
        img_status = render_frame_visualization(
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
        gt_items = list(gt_by_frame.get(int(frame), {}).items())
        gt_items = [{"worldgrid": worldgrid, "pos_id": pos_id} for worldgrid, pos_id in gt_items]
        pred_positions = {
            tuple(map(int, worldgrid)): worldgrid_to_pos(dataset, worldgrid)
            for worldgrid in res_map_grid
        }
        pred_items = [{"worldgrid": worldgrid, "pos_id": pos_id} for worldgrid, pos_id in pred_positions.items()]

        img_gt = render_single_color_visualization(
            dataset,
            dataset_name,
            imgs,
            projm_img2bevred,
            view_indicator_list,
            bbox_by_pos_cam,
            gt_items,
            SINGLE_VIEW_STYLES["gt"]["label"],
            SINGLE_VIEW_STYLES["gt"]["color"],
        )
        img_pred = render_single_color_visualization(
            dataset,
            dataset_name,
            imgs,
            projm_img2bevred,
            view_indicator_list,
            bbox_by_pos_cam,
            pred_items,
            SINGLE_VIEW_STYLES["pred"]["label"],
            SINGLE_VIEW_STYLES["pred"]["color"],
        )

        status_frame_path = status_output_dir / f"frame_{frame:04d}.jpg"
        gt_frame_path = gt_pred_output_dir / f"frame_{frame:04d}_{SINGLE_VIEW_STYLES['gt']['filename_suffix']}.jpg"
        pred_frame_path = gt_pred_output_dir / f"frame_{frame:04d}_{SINGLE_VIEW_STYLES['pred']['filename_suffix']}.jpg"
        cv2.imwrite(str(status_frame_path), img_status)
        cv2.imwrite(str(gt_frame_path), img_gt)
        cv2.imwrite(str(pred_frame_path), img_pred)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Render MVUDA visualization frames as individual images.",
    )
    parser.add_argument(
        "--dataset",
        choices=["wildtrack", "multiviewx"],
        default=None,
        help="Dataset used to interpret the result file.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--result-file",
        help="Path to a specific detection result txt file.",
    )
    group.add_argument(
        "--result-dir",
        help="Directory containing test_log.txt and test_*.txt files.",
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
    result_fpath, dataset_name, best_thres = resolve_result_file_and_dataset(
        result_dir=args.result_dir,
        result_file=args.result_file,
        dataset_name=args.dataset,
    )
    if dataset_name is None:
        raise ValueError("Dataset could not be inferred; pass --dataset explicitly.")
    if best_thres is not None:
        print(f"Selected best cls_thres from log: {best_thres:.2f}")
    render_images(dataset_name, result_fpath, args.output_dir, pred=args.pred)
