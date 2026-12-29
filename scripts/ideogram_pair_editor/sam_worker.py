"""Run the installed SAM 3.1 adapter in its own CUDA environment."""

import json
import os
import select
import sys
import time
import traceback
from pathlib import Path

from PIL import Image, ImageOps
from PIL.PngImagePlugin import PngInfo


def rank_masks(multiple, single, shape, points):
    """Keep SAM's quality scores paired with the maps through sorting and deduplication."""
    import torch

    scores = multiple["ious"][0].float()
    logits = multiple["high_res_multimasks"][0]
    ranked = [(logits[i], scores[i]) for i in scores.argsort(descending=True).tolist()]
    if single is not None:
        ranked.insert(0, (single["high_res_masks"][0, 0], single["ious"][0, 0]))
    candidates = []
    for field, quality in ranked:
        if not torch.isfinite(quality) or not torch.isfinite(field).all():
            raise ValueError("Invalid SAM output")
        full = torch.nn.functional.interpolate(
            field[None, None].float(), shape, mode="nearest"
        )[0, 0]
        binary = full > 0
        if not binary.any() or any(torch.equal(binary, row[1]) for row in candidates):
            continue
        misses = sum(int(binary[y, x]) != label for x, y, label in points)
        candidates.append((misses, binary, float(quality), full))
        if len(candidates) == 3:
            break

    # Encode exactly which integer thresholds (1..99) are passed. At 50%
    # this preserves the previous strict logit > 0 test, including ties.
    levels = torch.logit(
        torch.arange(1, 100, device=logits.device, dtype=torch.float32) / 100
    )
    result = []
    for _, _, score, field in sorted(candidates, key=lambda row: row[0]):
        values = (
            torch.bucketize(field.contiguous(), levels, out_int32=True)
            .byte()
            .cpu()
            .numpy()
        )
        result.append((values, score))
    return result


def segment_features(predictor, features, shape, points, bbox):
    """Use the interactive decoder directly to retain logits before binarization."""
    import torch

    processor, tracker = predictor
    height, width = shape
    low, high = features
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        prompts = list(points)
        if bbox:
            left, top, right, bottom = bbox
            prompts = [[left, top, 2], [right, bottom, 3], *prompts]
        coords = torch.tensor(
            [p[:2] for p in prompts], device=processor.device, dtype=torch.float32
        )
        coords[:, 0] *= processor.resolution / width
        coords[:, 1] *= processor.resolution / height
        labels = torch.tensor(
            [p[2] for p in prompts], device=processor.device, dtype=torch.int32
        )
        state = tracker.multiplex_controller.get_state(
            1, low.device, low.dtype, random=False
        )

        def decode(multiple):
            return tracker._forward_sam_heads(
                low,
                point_inputs={
                    "point_coords": coords[None],
                    "point_labels": labels[None],
                },
                mask_inputs=None,
                interactive_high_res_features=high,
                multimask_output=multiple,
                objects_to_interact=[0],
                multiplex_state=state,
            )

        multi = decode(True)
        single = decode(False) if bbox else None
    return rank_masks(multi, single, shape, points)


def serve():
    # Keep the response pipe separate from SDK logging.
    responses = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.path.insert(
        0,
        os.environ.get(
            "PAIR_SAM_SCRIPTS", "/ssd1/projects/manga-analyze-translate-v2/scripts"
        ),
    )
    from sam31_adapter import (
        ClickWeights,
        interactive_features,
        load_predictor,
    )

    try:
        predictor = load_predictor()
    except RuntimeError as exc:
        if "Insufficient free GPU memory" not in str(exc):
            raise
        import torch

        free, total = torch.cuda.mem_get_info()
        responses.write(
            json.dumps({"error": "memory", "free": free, "total": total}) + "\n"
        )
        return
    # Text queries use the base detector. The tuned decoder handles points and boxes.
    profile = "studio-378"
    weights = ClickWeights(predictor[1], profile=profile)
    with weights.applied():
        print(
            f"SAM 3.1 interactive decoder active: {profile}",
            file=sys.stderr,
            flush=True,
        )
        serve_prompts(responses, predictor, interactive_features)


def serve_prompts(responses, predictor, interactive_features):
    previous = None
    # Medium Muse plus Magic Prompt can take several minutes between SAM
    # checks. An interactive click in that gap must not shorten the wait.
    draft_until = 0.0
    while True:
        timeout = max(90, draft_until - time.monotonic())
        if not select.select([sys.stdin], [], [], timeout)[0]:
            return
        line = sys.stdin.readline()
        if not line:
            return
        try:
            request = json.loads(line)
            source = Path(request["source"])
            if request.get("parts") or request.get("query"):
                draft_until = time.monotonic() + 300
            if request.get("parts"):
                from sam31_adapter import scan

                with Image.open(source) as src:
                    view = ImageOps.exif_transpose(src).convert("RGB")
                # Keep the shared image embedding local to this request only.
                cache = {}
                parts = {}
                for noun in request["parts"]:
                    boxes = []
                    for binary in scan(
                        predictor, view, noun, 3, confidence=0.50, image_cache=cache
                    ):
                        bbox = Image.fromarray(binary).getbbox()
                        if bbox and int(binary.sum()) >= 60:
                            boxes.append(bbox)
                    parts[noun] = boxes
                del cache
                responses.write(json.dumps({"parts": parts}) + "\n")
                continue
            if request.get("query"):
                from sam31_adapter import scan

                with Image.open(source) as src:
                    view = ImageOps.exif_transpose(src).convert("RGB")
                count = 0
                for binary in scan(
                    predictor, view, request["query"], 3, confidence=0.5
                ):
                    Image.fromarray(binary.astype("uint8") * 99).save(
                        Path(request["dest"]) / f"{count}.png"
                    )
                    count += 1
                responses.write(json.dumps({"count": count}) + "\n")
                continue
            key = (source, source.stat().st_mtime_ns)
            if key != previous:
                with Image.open(source) as src:
                    image = ImageOps.exif_transpose(src).convert("RGB")
                features = interactive_features(predictor, image)
                previous = key
            masks = segment_features(
                predictor,
                features,
                (image.height, image.width),
                request["points"],
                request.get("box"),
            )
            for i, (values, score) in enumerate(masks):
                meta = PngInfo()
                meta.add_text("sam_iou", str(score))
                Image.fromarray(values).save(
                    Path(request["dest"]) / f"{i}.png", pnginfo=meta
                )
            responses.write(
                json.dumps({"scores": [score for _, score in masks]}) + "\n"
            )
        except (RuntimeError, OSError, ValueError, IndexError):
            traceback.print_exc()
            responses.write('{"error":true}\n')
            return


if __name__ == "__main__":
    serve()
