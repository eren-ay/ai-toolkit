"""Local batch inference in the Sapiens2 environment. One checkpoint at a time."""

import gc
import json
import os
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

root = Path(os.environ["PAIR_SAPIENS_ROOT"]) / "sapiens"
folder = Path(sys.argv[1]).resolve()
torch.set_num_threads(5)
cv.setNumThreads(2)


def load(task):
    if task == "seg":
        from sapiens.dense.models import init_model
    else:
        from sapiens.pose.models import init_model

    prefix = f"PAIR_SAPIENS_{task.upper()}"
    cfg = os.environ[prefix + "_CONFIG"]
    checkpoint = os.environ[prefix + "_WEIGHTS"]
    return init_model(cfg, checkpoint, device="cuda:0").eval().bfloat16()


@torch.inference_mode()
def run(task, files):
    model = load(task)
    if task == "pose":
        from sapiens.pose.datasets import UDPHeatmap, parse_pose_metainfo

        meta = parse_pose_metainfo(
            {"from_file": str(root / "pose/configs/_base_/keypoints308.py")}
        )
        codec = UDPHeatmap(**{k: v for k, v in model.cfg.codec.items() if k != "type"})
    with torch.autocast("cuda", torch.bfloat16):
        for path in files:
            image = cv.imread(str(path))
            h, w = image.shape[:2]
            args = {"img": image}
            if task == "pose":
                mask = cv.imread(str(path.with_suffix(".mask.png")), 0)
                _, _, stats, _ = cv.connectedComponentsWithStats(
                    (mask > 0).astype("uint8")
                )
                stats = sorted(stats[1:], key=lambda item: -int(item[4]))
                if (
                    not stats
                    or stats[0][4] < w * h * 0.025
                    or (len(stats) > 1 and stats[1][4] > 0.45 * stats[0][4])
                ):
                    path.with_suffix(".json").write_text("{}")
                    continue
                x, y, bw, bh, _ = stats[0]
                args.update(
                    bbox=np.array([[x, y, x + bw, y + bh]], np.float32),
                    bbox_score=np.ones(1, np.float32),
                )
            batch = model.data_preprocessor(model.pipeline(args))
            inputs = batch["inputs"]
            output = model(inputs)
            if task == "seg":
                mask = (
                    torch.nn.functional.interpolate(
                        output.float(),
                        size=(h, w),
                        mode="bilinear",
                        align_corners=False,
                    )
                    .argmax(1)[0]
                    .byte()
                    .cpu()
                    .numpy()
                )
                if not cv.imwrite(str(path.with_suffix(".mask.png")), mask):
                    raise OSError("Writing segmentation failed")
            else:
                if model.cfg.val_cfg and model.cfg.val_cfg.get("flip_test", False):
                    output = (
                        output
                        + model(inputs.flip(-1)).flip(-1)[:, meta["flip_indices"]]
                    ) / 2
                data = batch["data_samples"]["meta"]
                points, scores = codec.decode(output[0].float().cpu().numpy())
                points = (points / data["input_size"] - 0.5) * data[
                    "bbox_scale"
                ] + data["bbox_center"]
                rows = {
                    meta["keypoint_id2name"][i]: [
                        round(float(x), 2),
                        round(float(y), 2),
                        round(float(c), 4),
                    ]
                    for i, ((x, y), c) in enumerate(zip(points[0], scores[0]))
                }
                path.with_suffix(".json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    files = sorted(folder.glob("*.png"))
    for task in ("seg", "pose"):
        print(task, len(files), flush=True)
        run(task, files)
        gc.collect()
        torch.cuda.empty_cache()
