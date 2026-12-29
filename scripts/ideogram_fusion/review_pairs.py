"""Record explicit corrections separately, keeping Muse output reproducible."""

from expand_pairs import BASE, read, store
import re


def review(target, source, raw):
    s = raw
    if source in ("1_22", "1_23"):
        s = (
            s.replace("denim shorts", "denim skirt")
            .replace("blue shorts", "denim skirt")
            .replace("boots and shorts", "boots and skirt")
        )
    if source == "1_39":
        s = s.replace("black top and bandage arms", "black halter dress").replace(
            "cafe interior", "indoor background"
        )
    if source == "1_21":
        s = s.replace("black top and white arm wraps", "white tank and denim overalls")
    if source == "1_09":
        s = s.replace("from bench outdoors", "from the gym")
    if source == "1_08":
        s = s.replace("denim shirt", "denim jacket")
    if source == "1_33":
        s = (
            s.replace("car setting", "garage setting")
            .replace("car and cardigan", "garage and cardigan")
            .replace("cardigan and car", "cardigan and garage")
            .replace("car and yellow wall", "garage background")
        )
    if source == "1_26":
        s = s.replace("pole and cast", "pole and knit arm warmers")
    if target == "1_06":
        s = s.replace(
            "left arm up holding cap right hand on robe",
            "lift cap toward upper left of frame, other hand on robe,",
        )
    if target == "1_25":
        s = s.replace(
            "left hand on forehead, right arm on thigh",
            "one hand against her forehead, opposite arm across her lap",
        )
    if target == "1_28":
        s = s.replace(
            "hands on thighs", "one hand on her shin and the other on the sofa"
        )
    if target == "1_42":
        s = s.replace("remove jacket hand", "remove jacket, hands below the frame")
    if target == "1_27":
        s = s.replace(
            "head turned right left arm behind head right hand on thigh",
            "looking to the left of the frame, one arm behind her head and the other hand near her hip",
        )
    if target == "1_35":
        s = (
            s.replace("striped wall background", "hallway background")
            .replace("brown booth and marble floor", "brown sofa setting")
            .replace("garage and car background", "garage background")
        )
    if target == "1_40":
        s = s.replace(
            "keep pose and black crisscross halter dress",
            "dress her in a black crisscross halter dress, standing with one hand at her hair",
        ).replace(
            "keep black crisscross halter dress and right hand hair pose",
            "show her standing in a black crisscross halter dress with one hand at her hair",
        )
    if source == "1_33":
        s = s.replace("car interior cardigan", "parking garage cardigan")
    if target == "1_38":
        s = s.replace("neck tattoo, ", "").replace(
            "remove shorts boots", "remove skirt boots"
        )
    if target in ["1_38", "1_39", "1_40", "1_41"] and source in [
        "1_38",
        "1_39",
        "1_40",
        "1_41",
    ]:
        s = s.replace("replace street setting and outfit", "replace the street setting")
    if target == "5_02":
        s = re.sub(
            r"(?:both )?hands on hips fingers splayed",
            "holding the jacket open with both arms bent",
            s,
        )
    if source == "1_33":
        s = s.replace("car yellow wall", "garage")
    if target == "1_27":
        if source == "1_39":
            s = s.replace(
                "remove concrete wall and white tank",
                "replace the indoor setting and halter dress",
            )
        if source == "1_01":
            s = s.replace(
                "remove white shirt green pants and phone",
                "replace the floral dress and gray backdrop",
            )
    if target == "5_03":
        s = (
            s.replace(
                "black sleeveless deep V top", "dark brown sleeveless deep V dress"
            )
            .replace("head tilted right", "head tilted slightly")
            .replace("hotel hallway", "warm bedroom")
            .replace(" and louvered panels", "")
            .replace(", louvered panels", "")
            .replace(
                "change background from bedroom to hallway",
                "retain the bedroom setting",
            )
            .replace("white to hallway", "white to a warm bedroom")
            .replace(
                "change white outfit to black and remove raised arms",
                "lower the raised arm and change the white outfit to brown",
            )
            .replace(
                "change white outfit to black and lower hand",
                "lower her hands out of frame",
            )
        )
    if target == "5_05":
        if source == "5_11":
            s = s.replace("white blinds", "striped bedspread")
        if source == "5_33":
            s = s.replace("hotel room", "bright room")
    if target in ["5_10", "5_11", "5_12", "5_13"] and source not in [
        "5_03",
        "5_10",
        "5_11",
        "5_12",
        "5_13",
    ]:
        s = (
            s.replace("Keep hotel bedroom", "Use a hotel bedroom")
            .replace(
                "keep dark brown deep V mini dress and identity",
                "dress her in a dark brown deep V mini dress and preserve her identity",
            )
            .replace("keeping dark brown", "wearing a dark brown")
        )
    if target == "5_33":
        s = re.sub(r"left tattoo(?:ed arm| to left arm) visible", "one arm visible", s)
    return s


def run():
    changes = {}
    for path in sorted((BASE / "muse").glob("*.json")):
        group = read(path)
        for i, ref in enumerate(group["refs"], 2):
            original = group["answers"][f"edit_{i}"]
            result = review(path.stem[:4], ref[:4], original)
            if result != original:
                changes[f"{path.stem}/{i}"] = result
    store(BASE / "review.json", changes)


if __name__ == "__main__":
    run()
