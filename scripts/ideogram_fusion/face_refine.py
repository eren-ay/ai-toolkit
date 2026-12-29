"""Local second pass. Uses only the first render and its identity references."""

import itertools
from dataclasses import dataclass

import cv2 as cv
import numpy as np
from PIL import Image

from snapshot import sa, vc

DETAIL_PROMPT = (
    "Refine the face in image 1 into a sharp, natural photograph of the same person. "
    "Use image 2 for facial identity only, particularly the eyes, brows, nose and lips. "
    "Keep the exact pose, expression, mouth opening, gaze, makeup, framing, hands, "
    "shadows and exposure of image 1. Preserve real skin texture."
)


@dataclass
class Region:
    box: tuple
    alpha: np.ndarray
    gap: float


def locate(render, analysis):
    """Restrict the face/neck class using the rotated eye axis and chin."""
    mask, joints = analysis
    if mask.shape != (render.height, render.width) or not vc.person(
        render, mask, joints
    ):
        return None
    names = ["right_eye", "left_eye", "tip_of_chin", "nose"]
    pts = np.array([joints.get(k, (-1, -1, 0)) for k in names], dtype=float)
    if (
        not np.isfinite(pts).all()
        or np.min(pts[:, 2]) < 0.55
        or (pts[:, :2] < 0).any()
        or (pts[:, :2] >= render.size).any()
    ):
        return None
    a, b, chin, nose = pts[:, :2]
    gap = float(np.linalg.norm(b - a))
    if gap < 13:
        return None
    u = (b - a) / gap
    v = np.array([-u[1], u[0]])
    eyes = (a + b) / 2
    depth = float((chin - eyes) @ v)
    if not 0.8 * gap < depth < 3 * gap or np.linalg.norm(nose - eyes) > gap * 1.45:
        return None
    center = eyes + v * depth * 0.21
    span = min(round(5.4 * gap), *render.size)
    if span < gap * 3.3:
        return None
    x, y = np.clip(
        np.rint(center - span / 2).astype(int), 0, np.array(render.size) - span
    ).tolist()
    box = (x, y, x + span, y + span)
    yy, xx = np.mgrid[y : y + span, x : x + span]
    dx, dy = xx - eyes[0], yy - eyes[1]
    along = (dx * u[0] + dy * u[1]) / (1.35 * gap)
    down = (dx * v[0] + dy * v[1] - depth * 0.19) / (0.85 * depth)
    radius = np.sqrt(along**2 + down**2)
    inside = np.isin(mask[y : y + span, x : x + span], [3, 24, 25, 26, 27, 28]) & (
        radius < 1
    )
    inside[[0, -1], :] = False
    inside[:, [0, -1]] = False
    # Feather inward only. In particular never write across a finger or hair.
    dist = cv.distanceTransform(inside.astype("uint8"), cv.DIST_L2, 5)
    alpha = np.clip((dist - 1) / (0.15 * gap), 0, 1)
    alpha *= alpha * (3 - 2 * alpha)
    if alpha.sum() < 1.35 * gap**2:
        return None
    return Region(box, alpha, gap)


def blend(render, region, detail, opacity):
    """Transfer detail, retaining the original low-frequency light and skin tone."""
    if not 0 <= opacity <= 1:
        raise ValueError("Invalid blend strength")
    x, y, r, b = region.box
    pixels = np.array(render.convert("RGB"), copy=True)
    src = pixels[y:b, x:r].astype(np.float32)
    dst = cv.resize(
        np.asarray(detail, dtype=np.float32),
        (r - x, b - y),
        interpolation=cv.INTER_AREA,
    )
    delta = dst - src
    low = cv.GaussianBlur(delta, (0, 0), region.gap * 0.16)
    change = (delta - 0.85 * low) * region.alpha[..., None] * opacity
    pixels[y:b, x:r] = np.rint(src + change).clip(0, 255).astype("uint8")
    return Image.fromarray(pixels)


def refine(
    eng, faces, render, refs, seed, *, analysis=None, mode="gentle", repeatable=False
):
    """Denoise a partially noised face crop, then composite only the safe interior."""
    import torch

    from engine import get_ideogram4_sigmas, patchify_reference_latents, tensor_rgb
    from guidance import GuideConfig, IdentityGuide

    meta = {"mode": mode, "seed": seed, "sapiens": sa.LABEL, "applied": False}
    if not refs or any(eng.views[key]["side"] != "ref" for key, _, _ in refs):
        raise ValueError("Refinement only accepts reference images")
    if analysis is None:
        analysis = sa.analyze([render])[0]
    region = locate(render, analysis)
    if region is None:
        return render, dict(meta, reason="No reliable Sapiens2 face")
    size = 640
    steps, opacity, strength = {
        "gentle": (8, 0.85, 0.08),
        "detail": (12, 0.85, 0.08),
        "portrait": (15, 0.82, 0.08),
    }[mode]
    with torch.no_grad():
        crop = render.crop(region.box).resize((size, size), Image.Resampling.LANCZOS)
        source = eng.sd.encode_images(
            (tensor_rgb(crop)[None] * 2 - 1).to(eng.device)
        ).float()
        context = source
        if mode == "portrait":
            small = crop.resize((320, 320), Image.Resampling.LANCZOS)
            context = eng.sd.encode_images(
                (tensor_rgb(small)[None] * 2 - 1).to(eng.device)
            ).float()
        tok, grid = patchify_reference_latents(context)
        key, _, box = refs[-1]
        if box is None:
            from evaluate import facebox

            photo = eng.image(key)
            subject = vc.person(photo, *sa.analyze([photo])[0])
            if not subject:
                return render, dict(meta, reason="No reliable reference face")
            box = facebox(eng.views[key], subject.regions["face"][0])
        portrait, pgrid = eng.ref(key, (512 if mode == "portrait" else 384) ** 2, box)
        tokens = torch.cat([tok, portrait])
        grids = [grid, pgrid]
        text = eng.text(DETAIL_PROMPT)
        sigmas = get_ideogram4_sigmas(
            24, size, size, mu=1.25, std=2.25, alpha=0.25, device=eng.device
        )[-steps - 1 :]
        noise = torch.randn(
            source.shape,
            device="cpu",
            generator=torch.Generator(device="cpu").manual_seed(seed),
        ).to(eng.device)
        x = torch.lerp(source, noise, sigmas[0])
        guide = IdentityGuide(
            eng,
            faces,
            refs,
            GuideConfig(strength=strength, first=steps - 6, last=steps - 2),
            repeatable=repeatable,
        )
        for i, (t, u) in enumerate(itertools.pairwise(sigmas)):
            velocity = eng.velocity(x, t.view(1), text, tokens, grids)
            velocity = guide(i, x, t, u, velocity, text, tokens, grids)
            x = x + velocity.float() * (u - t)
        detail = eng.image_out(x)
    meta.update(
        box=region.box,
        size=size,
        steps=steps,
        opacity=opacity,
        strength=strength,
        guided_steps=sum("box" in q for q in guide.trace),
        portrait_box=box,
        caption=DETAIL_PROMPT,
    )
    # Compare both crops with the same detector. Pose irises and detector eye
    # centers can disagree considerably on tilted heads, even without an edit.
    reason, movement = check_motion(
        faces.layouts.detector,
        crop,
        detail,
        region.gap * size / (region.box[2] - region.box[0]),
    )
    meta.update(movement)
    if reason:
        return render, dict(meta, reason=reason)
    return blend(render, region, detail, opacity), dict(meta, applied=True)


def check_motion(detector, crop, detail, gap):
    def landmarks(image):
        row = detector.detect(
            np.asarray(image)[:, :, ::-1].copy(), ignore_weak_distractors=True
        )
        if row is None:
            return None
        points = row[4:14].reshape(5, 2)
        center = np.array(image.size) / 2
        if (
            not np.isfinite(points).all()
            or np.linalg.norm(points[:2].mean(0) - center) > gap
        ):
            return None
        return points

    a, b = landmarks(crop), landmarks(detail)
    if a is None or b is None:
        return "Unreliable face position", {}
    delta = np.linalg.norm(a - b, axis=1) / gap
    stats = {
        "eye_shift": float(delta[:2].max()),
        "mouth_shift": float(delta[3:].max()),
        "nose_shift": float(delta[2]),
    }
    if delta.max() > 0.12:
        return "Facial landmarks moved too far", stats
    return None, stats
