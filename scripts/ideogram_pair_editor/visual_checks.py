"""Local visual evidence for paired captions. No recognition or identity database."""

import logging
import math
import re
import subprocess
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

import detail_views
import sapiens_analysis

LOG = logging.getLogger("uvicorn.error")


def gaze_direction(eyes, scores):
    """Project each iris onto the eye axis in screen coordinates, even on tilted faces."""

    def pair(name):
        return min(scores.get(name + s, 0) for s in ("Left", "Right"))

    if pair("eyeLookDown") > 0.55:
        return "downcast"
    if max(scores.get("eyeBlink" + s, 0) for s in ("Left", "Right")) > 0.5:
        return ""
    fractions = []
    for a, b, c in eyes:
        axis = b - a
        if axis[0] < 0:
            a, b = b, a
            axis = -axis
        if np.linalg.norm(axis) < 4:
            return ""
        fractions.append(float((c - a) @ axis / (axis @ axis)))
    if max(fractions) < 0.36:
        return "toward the left edge of the frame"
    if min(fractions) > 0.64:
        return "toward the right edge of the frame"
    if pair("eyeLookUp") > 0.55:
        return "upward"
    return ""


@dataclass
class Person:
    crop: Image.Image
    aspect: float
    points: dict
    gaze: str
    tone: np.ndarray
    hands: tuple
    frame: Image.Image | None = None
    face: Image.Image | None = None
    mouth_distance: float | None = None

    mask: np.ndarray | None = None
    regions: dict | None = None


PARTS = {
    "arm": (7, 11, 16, 20),
    "hand": (6, 15),
    "clothing": (13, 23),
    "shoes": (9, 18),
    "hair": (4,),
    "glasses": (2,),
}


def boxes(binary):
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8))
    return [
        (int(x), int(y), int(x + w), int(y + h))
        for x, y, w, h, area in stats[1:]
        if area >= max(20, binary.size * 0.00008)
    ]


def person(im, mask, joints):
    """Require agreement between segment and landmarks before trusting a face."""
    if not joints:
        return None
    size = np.array(im.size)

    def point(name):
        x, y, score = joints.get(name, (-1, -1, 0))
        if score >= 0.5 and 0 <= x < im.width and 0 <= y < im.height:
            return np.array([x, y])

    anchors = {
        0: "nose",
        11: "left_shoulder",
        12: "right_shoulder",
        13: "left_elbow",
        14: "right_elbow",
        15: "left_wrist",
        16: "right_wrist",
        23: "left_hip",
        24: "right_hip",
        25: "left_knee",
        26: "right_knee",
        27: "left_ankle",
        28: "right_ankle",
    }
    points = {
        i: q / size for i, name in anchors.items() if (q := point(name)) is not None
    }
    if 0 not in points:
        return None
    x, y = point("nose")
    _, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype("uint8"))
    index = labels[int(y), int(x)]
    if not index or index != 1 + np.argmax(stats[1:, 4]):
        return None
    mask = np.where(labels == index, mask, 0)
    faces = boxes(np.isin(mask, [3, 24, 25, 26, 27, 28]))
    near = [f for f in faces if detail_views.contains(f, x, y)]
    if len(near) != 1:
        return None
    l, t, r, b = near[0]
    width = r - l
    if width < 18:
        return None
    bounds = (
        max(0, l - width // 2),
        max(0, t - width // 2),
        min(im.width, r + width // 2),
        min(im.height, b + width // 4),
    )
    region = {name: boxes(np.isin(mask, ids)) for name, ids in PARTS.items()}
    region["person"] = [detail_views.union(boxes(mask > 0))]
    region["face"] = [near[0]]
    pixels = np.asarray(im)[t:b, l:r]
    patch = pixels[(mask[t:b, l:r] == 3)]
    if len(patch) < 50:
        return None
    eyes = [
        [
            point(side + "_" + n)
            for n in (
                "inner_end_of_upper_lash_line",
                "outer_end_of_upper_lash_line",
                "center_of_iris",
            )
        ]
        for side in ("l", "r")
    ]
    gaze = (
        gaze_direction(eyes, {})
        if all(q is not None for eye in eyes for q in eye)
        else ""
    )
    hands = []
    distances = []
    lips = point("center_of_upper_inner_lip")
    for side, part in [("left", 6), ("right", 15)]:
        finger = point(side + "_forefinger4")
        if finger is None:
            continue
        u, v = finger.astype(int)
        pad = max(4, int(width * 0.09))
        if not (
            mask[max(0, v - pad) : v + pad, max(0, u - pad) : u + pad] == part
        ).any():
            continue
        if lips is not None and np.linalg.norm(finger - lips) < 0.75 * width:
            hands.append("beside the face")
            distances.append(np.linalg.norm(finger - lips) / width)
        elif {23, 24} <= points.keys() and np.linalg.norm(
            finger - (points[23] + points[24]) * size / 2
        ) < 1.8 * width:
            hands.append("near the waist or lap")
        else:
            hands.append("away from the face")
    visible = [q * size for i, q in points.items() if i <= 24]
    lo = np.maximum(0, np.minimum(np.min(visible, axis=0) - width, bounds[:2]))
    hi = np.minimum(size, np.maximum(np.max(visible, axis=0) + width, bounds[2:]))
    return Person(
        im.crop(tuple(np.r_[lo, hi].round().astype(int))),
        im.width / im.height,
        points,
        gaze,
        np.median(patch, axis=0),
        tuple(sorted(hands)),
        im,
        im.crop(bounds),
        distances[0] if len(distances) == 1 else None,
        mask,
        region,
    )


@dataclass
class Evidence:
    gaze: str = ""
    fewer_hands: bool = False
    stable_frame: bool = False
    stable_light: bool = False
    description: str = ""
    subject: Person | None = None
    garment: str = "none"


def compare(a, b):
    lines = [
        "A face is visible in each full image. Check limb visibility against the full views. Ignore occluded landmarks."
    ]
    evidence = Evidence()
    if (
        {23, 24} <= b.points.keys()
        and {25, 26} & b.points.keys()
        and {27, 28} & b.points.keys()
    ):
        lines.append(
            "The second full view includes the face, torso, knees and at least one ankle. Preserve this coverage."
        )
    if a.gaze and b.gaze and a.gaze != b.gaze:
        evidence.gaze = b.gaze
        lines.append(
            f"Eye direction before: {a.gaze}. Required final gaze: {b.gaze}. Use this frame direction without mirroring."
        )
    if a.hands or b.hands:
        lines.append(
            "Visible hand detections before: "
            + (", ".join(a.hands) or "uncertain")
            + "; after: "
            + (", ".join(b.hands) or "uncertain")
            + "."
        )
        if len(a.hands) == 2 and len(b.hands) == 1 and b.hands[0] in a.hands:
            evidence.fewer_hands = True
            other = list(a.hands)
            other.remove(b.hands[0])
            lines.append(
                f"Check whether the hand previously {other[0]} is now obscured. Describe visible forearm placement and occlusion. Do not assume identical hand positions or invent hidden fingers."
            )
        elif len(a.hands) == 1 and len(b.hands) == 2 and a.hands[0] in b.hands:
            added = list(b.hands)
            added.remove(a.hands[0])
            lines.append(
                f"One additional hand detected {added[0]} in the final view. Check its contact point and whether it was previously obscured."
            )
    if (
        a.mouth_distance is not None
        and b.mouth_distance is not None
        and a.mouth_distance - b.mouth_distance > 0.13
        and b.mouth_distance < 0.32
    ):
        lines.append(
            "The raised index fingertip moves closer to the mouth. Describe this subtle movement separately."
        )
    if evidence.fewer_hands and {13, 14} <= b.points.keys():
        lines.append(
            "Both elbows remain visible. A hidden hand does not imply the whole forearm is hidden. Trace to the visible portion."
        )
    if a.hands and not b.hands:
        lines.append(
            "No clear fingertip detections in the second view. Check for concealed hands. Describe the pose or sleeves instead of removing hands."
        )
    # Similar normalized face and torso positions plus the same lower-body coverage
    # provide stronger evidence of scale than the size of the scene behind them.
    anchors = {0, 11, 12, 23, 24}
    shared = a.points.keys() & b.points.keys()
    if anchors <= shared and abs(math.log(a.aspect / b.aspect)) < 0.05:
        deltas = [np.linalg.norm(a.points[i] - b.points[i]) for i in anchors]
        if (
            max(deltas) < 0.08
            and {25, 26} & shared
            and {27, 28} & shared
            and min(abs(a.points[i][1] - b.points[i][1]) for i in {27, 28} & shared)
            < 0.09
        ):
            evidence.stable_frame = True
            lines.append(
                "Full images show similar subject scale and body coverage. Keep framing. No zoom, crop or loss of lower body from reframing."
            )
    # Robust to mild exposure and pose shifts. A major change remains for Muse to judge.
    delta = a.tone - b.tone
    if abs(delta.mean()) < 22 and np.max(np.abs(delta)) < 32:
        evidence.stable_light = True
        lines.append(
            "Facial brightness and color are similar. Preserve light on the subject. A new backdrop alone is not evidence of studio lighting or a style change."
        )
    elif abs(delta.mean()) > 40:
        change = "darker" if delta.mean() > 0 else "brighter"
        lines.append(
            f"The face appears {change}. Check exposure against the pictures without inferring a light source, hair dye or change of skin tone."
        )
    evidence.description = " ".join(lines)
    return evidence


def inspect(reference, target, phase=None):
    try:
        images = [detail_views.frame(x) for x in (reference, target)]
        if any(min(im.size) < 256 for im in images):
            return None
        if phase:
            phase(f"{sapiens_analysis.LABEL} · Pose and segmentation")
        results = sapiens_analysis.analyze(images)
        first, second = [person(im, *row) for im, row in zip(images, results)]
        if first and second:
            return first, second, compare(first, second)
    except (
        OSError,
        RuntimeError,
        ValueError,
        IndexError,
        subprocess.SubprocessError,
        cv2.error,
    ) as exc:
        LOG.warning("Sapiens2 analysis unavailable: %s", exc)
    return None


def conflicts(doc, evidence):
    """Ask Muse for another visual check when a caption contradicts reliable cues."""
    caption = doc["instruction_caption"]
    text = " ".join(
        [caption["high_level_instruction"]]
        + [
            row["desc"]
            for rows in caption.values()
            if isinstance(rows, list)
            for row in rows
        ]
    ).lower()
    issues = []
    if re.search(
        r"\b(?:a |the )?(?:different|new|another) (?:person|woman|man|identity|individual|character)\b|\b(?:replace|change|swap) (?:the |her |his |their )?identity\b",
        text,
    ):
        issues.append(
            "Keep the identity of the same person in image 1, including across outfits."
        )
    if re.search(
        r"(?:closed[- ]mouth|lips closed)[^.;]{0,35}(?:showing|revealing|visible|exposing) (?:her |his |the )?teeth",
        text,
    ):
        issues.append(
            "Resolve the contradiction between closed lips and visible teeth."
        )
    if re.search(
        r"\bremove (?:both |the |her |his |their |left |right )*(?:hands?|legs?|arms?|feet|head)\b",
        text,
    ):
        issues.append("Describe limb position or occlusion. Do not remove anatomy.")
    if evidence is None:
        return issues
    if evidence.gaze:
        side = next((s for s in ("left", "right") if s in evidence.gaze), None)
        if side:
            opposite = "right" if side == "left" else "left"
            gaze = r"(?:gaze|look(?:s|ing)?|eyes?)\b[^.,;]{0,54}\b"
            if not re.search(gaze + side + r"\b", text) or re.search(
                gaze + opposite + r"\b(?! (?:hand|arm|leg|shoulder))", text
            ):
                issues.append(
                    "Use the measured final gaze "
                    + evidence.gaze
                    + " consistently. Distinguish eye direction from head angle."
                )
    if evidence.fewer_hands and not re.search(
        r"hidden|obscur|conceal|out of (?:view|sight)|no longer visible|occlud|behind|partially visible|not visible",
        text,
    ):
        issues.append(
            "Recheck which hand has become hidden. Describe the change explicitly if visible."
        )
    if re.search(
        r"(?:head|face|upper (?:body|torso))[^.;]{0,30}(?:cropped out|out of frame|not visible)|crop out (?:the |her |his )?(?:face|head)",
        text,
    ):
        issues.append("The head and face are visible. Keep them in frame.")
    if evidence.fewer_hands and re.search(
        r"only (?:the |her |his )?(?:upper arm|forearm)|(?:entire|whole|both) (?:arm|forearm).{0,30}(?:hidden|obscured)",
        text,
    ):
        issues.append(
            "Check visible portions of both arms. Describe the lowered hand as occluded if verified. Avoid claiming that only one forearm is visible without evidence."
        )
    if evidence.stable_frame and re.search(
        r"\b(?:crop(?:ped|ping)? (?:the |out |her |his |at |to |away )|tight(?:er|en) (?:the |crop|framing)|zoom (?:in|out)|close-up)",
        text,
    ):
        issues.append(
            "Delete invented cropping instructions. Maintain the original framing and lower-body coverage."
        )
    if evidence.stable_light and any(
        re.search(r"light|illumina|exposure|shadow", row["desc"], re.IGNORECASE)
        for row in caption["style_change_instructions"]
    ):
        issues.append(
            "The subject light is similar. Remove unsupported relighting from style changes."
        )
    return issues
