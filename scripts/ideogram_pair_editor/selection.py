"""Role assignments, lossless crop previews and deterministic pairing."""

import json
import time
from collections import Counter
from typing import Literal

from fastapi import HTTPException
from PIL import Image, ImageOps
from pydantic import BaseModel, Field, StrictInt

import subject
from cleanup import asset, keep
from muse import compact

Box = tuple[StrictInt, StrictInt, StrictInt, StrictInt]
FULL = "[null,null]"


class Roles(BaseModel, extra="forbid"):
    name: str
    role: Literal["ref", "target", "both", "skip", "unset"]
    ref: Box | None = None
    target: Box | None = None
    updated: int = 0


class Subject(BaseModel, extra="forbid"):
    token: str
    enabled: bool = True
    both: bool = False
    threshold: StrictInt = Field(default=50, ge=1, le=99)


class Selection(Roles):
    clean_ref: str | None = None
    clean_target: str | None = None
    subjects: dict[Literal["ref", "target"], Subject] = {}


class SharedSelection(Roles):
    """An already open tab can finish a mask using the previous form."""

    clean: str | None
    clean_role: Literal["ref", "target", "both"] = "both"

    def split(self):
        return Selection(
            **self.model_dump(exclude={"clean", "clean_role"}),
            clean_ref=self.clean if self.clean_role in ("ref", "both") else None,
            clean_target=self.clean if self.clean_role in ("target", "both") else None,
        )


def init(db):
    db.executescript("""
      CREATE TABLE IF NOT EXISTS choices(name TEXT PRIMARY KEY,role TEXT, ref TEXT, target TEXT, updated INTEGER);
      CREATE TABLE IF NOT EXISTS fixed_refs(folder TEXT PRIMARY KEY,name TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS subjects(name TEXT PRIMARY KEY, settings TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS draft_focus(ref TEXT,target TEXT,variant TEXT,focus TEXT NOT NULL,
             PRIMARY KEY(ref,target,variant));
      CREATE TABLE IF NOT EXISTS reviews(ref TEXT,target TEXT,variant TEXT,doc TEXT,approved INTEGER,updated INTEGER,
             PRIMARY KEY(ref,target,variant));
      CREATE TABLE IF NOT EXISTS protected_drafts(
             ref TEXT, target TEXT, variant TEXT, original_doc TEXT NOT NULL,
             PRIMARY KEY(ref,target,variant));
      -- Older editors save by replacing the whole row. Permit approval changes
      -- but never replace the text of a protected draft through that path.
      CREATE TRIGGER IF NOT EXISTS prevent_draft_replacement BEFORE INSERT ON reviews
      WHEN EXISTS (
          SELECT 1 FROM protected_drafts JOIN reviews USING(ref,target,variant)
          WHERE ref=NEW.ref AND target=NEW.target AND variant=NEW.variant AND doc<>NEW.doc
      )
      BEGIN
          SELECT RAISE(ABORT, 'Protected manual draft');
      END;
      -- Keep the manual marker visible to editors serving the old /state format.
      CREATE TRIGGER IF NOT EXISTS retain_manual_focus BEFORE INSERT ON draft_focus
      WHEN NEW.focus <> 'manual' AND EXISTS (
          SELECT 1 FROM protected_drafts
          WHERE ref=NEW.ref AND target=NEW.target AND variant=NEW.variant
      )
      BEGIN
          SELECT RAISE(IGNORE);
      END;
      INSERT OR IGNORE INTO reviews SELECT ref,target,'[null,null]',doc,approved,updated FROM pairs;
    """)

    cols = {x[1] for x in db.execute("PRAGMA table_info(choices)")}
    # A shared edit initially points to the same immutable PNG on both sides.
    # Changing one side later must never reapply the legacy value on restart.
    if "clean_ref" not in cols:
        db.execute("BEGIN IMMEDIATE")
        db.execute("ALTER TABLE choices ADD COLUMN clean_ref TEXT")
        db.execute("ALTER TABLE choices ADD COLUMN clean_target TEXT")
        if "clean_role" in cols:
            db.execute("""UPDATE choices SET
              clean_ref=CASE WHEN clean_role IN ('ref','both') THEN clean END,
              clean_target=CASE WHEN clean_role IN ('target','both') THEN clean END""")
        elif "clean" in cols:
            db.execute("UPDATE choices SET clean_ref=clean, clean_target=clean")
        db.commit()


def protected(db, ref, target, variant):
    return (
        db.execute(
            "SELECT 1 FROM protected_drafts WHERE ref=? AND target=? AND variant=?",
            (ref, target, variant),
        ).fetchone()
        is not None
    )


def choices(db):
    return {
        name: {
            "name": name,
            "role": role,
            "ref": json.loads(a),
            "target": json.loads(b),
            "updated": updated,
            "clean_ref": clean_ref,
            "clean_target": clean_target,
            "subjects": json.loads(settings) if settings else {},
        }
        for name, role, a, b, updated, clean_ref, clean_target, settings in db.execute(
            "SELECT name,role,ref,target,updated,clean_ref,clean_target,settings FROM choices LEFT JOIN subjects USING(name)"
        )
    }


def change(db, item, path):
    if item.ref or item.target:
        with Image.open(path) as im:
            size = ImageOps.exif_transpose(im).size
        for box in (item.ref, item.target):
            if box:
                l, t, r, b = box
                if not (
                    0 <= l < r <= size[0]
                    and 0 <= t < b <= size[1]
                    and min(r - l, b - t) >= 32
                ):
                    raise HTTPException(
                        400,
                        "Keep the crop inside the photo and at least 32 pixels wide and tall.",
                    )
    db.execute("BEGIN IMMEDIATE")
    old = db.execute(
        "SELECT updated FROM choices WHERE name=?", (item.name,)
    ).fetchone()
    if item.updated != (old[0] if old else 0):
        raise HTTPException(
            409, "Selection changed in another tab. Reload to see the latest version."
        )
    if "subjects" not in item.model_fields_set:
        previous = db.execute(
            "SELECT settings FROM subjects WHERE name=?", (item.name,)
        ).fetchone()
        if previous:
            raise HTTPException(
                409, "Reload Pair Studio to keep this character selection."
            )
    else:
        for side, selection in item.subjects.items():
            subject.mask(
                path,
                selection.token,
                getattr(item, side) if selection.enabled or selection.both else None,
                commit=True,
                threshold=selection.threshold,
            )
        if item.subjects:
            db.execute(
                "INSERT OR REPLACE INTO subjects VALUES(?,?)",
                (item.name, compact(item.model_dump()["subjects"])),
            )
        else:
            db.execute("DELETE FROM subjects WHERE name=?", (item.name,))
    for token in {item.clean_ref, item.clean_target}:
        if token:
            keep(path, token)
    if item.role not in ("both", "ref"):
        db.execute("DELETE FROM fixed_refs WHERE name=?", (item.name,))
    item.updated = time.time_ns() // 1000
    db.execute(
        "INSERT OR REPLACE INTO choices(name,role,ref,target,updated,clean_ref,clean_target) VALUES (?,?,?,?,?,?,?)",
        (
            item.name,
            item.role,
            compact(item.ref),
            compact(item.target),
            item.updated,
            item.clean_ref,
            item.clean_target,
        ),
    )
    return item


def allowed(opts, name, side, manual=False):
    role = opts.get(name, {}).get("role", "unset")
    return role in (side, "both") or (manual and role == "unset")


def variant(opts, ref, target):
    return compact(
        [view(opts.get(ref, {}), "ref"), view(opts.get(target, {}), "target")]
    )


def modes(choice, side):
    selected = choice.get("subjects", {}).get(side)
    if selected and selected.get("both"):
        return (False, True)
    return (bool(selected and selected["enabled"]),)


def variants(opts, ref, target):
    left, right = opts.get(ref, {}), opts.get(target, {})
    return [
        compact([view(left, "ref", a), view(right, "target", b)])
        for a in modes(left, "ref")
        for b in modes(right, "target")
        if ref != target or a != b
    ]


def view(choice, side, cutout=None):
    box = choice.get(side)
    settings = {"box": box}
    if token := choice.get("clean_" + side):
        settings["clean"] = token
    selected = choice.get("subjects", {}).get(side)
    if cutout is None:
        cutout = bool(selected and selected["enabled"])
    if cutout:
        if not selected:
            raise HTTPException(409, "Apply a character mask first.")
        settings["cutout"] = selected["token"]
        if selected.get("threshold", 50) != 50:
            settings["threshold"] = selected["threshold"]
    return settings if len(settings) > 1 else box


def check_pair(opts, ref, target, key, manual=True):
    if not (
        allowed(opts, ref, "ref", manual) and allowed(opts, target, "target", manual)
    ):
        raise HTTPException(
            409, "This image is disabled for that role. Check Select images."
        )
    keys = variants(opts, ref, target)
    if ref == target and not keys:
        raise HTTPException(400, "For the same image, choose a scene and a cutout.")
    if key not in keys:
        raise HTTPException(
            409,
            "Image edits have changed. Reload this pair before continuing.",
        )


def crop(path, box, *, transparent=False):
    if isinstance(box, dict):
        im = crop(asset(path, box.get("clean")), box["box"])
        if "cutout" in box:
            alpha = subject.mask(
                path, box["cutout"], box["box"], threshold=box.get("threshold", 50)
            )
            if alpha.size != im.size:
                raise HTTPException(
                    409, "Image size changed. Redo character selection."
                )
            if transparent:
                im = im.convert("RGBA")
                im.putalpha(alpha)
            else:
                im = Image.composite(
                    im.convert("RGB"), Image.new("RGB", im.size, (192, 192, 192)), alpha
                )
        return im
    with Image.open(path) as src:
        im = ImageOps.exif_transpose(src)
        if not box:
            return im.copy()
        l, t, r, b = box
        if not (0 <= l < r <= im.width and 0 <= t < b <= im.height):
            raise HTTPException(409, "Image size has changed. Update the crop.")
        return im.crop(box).convert("RGBA" if "A" in im.getbands() else "RGB")


def prepare(a, b, key):
    return tuple(crop(p, box) if box else p for p, box in zip((a, b), json.loads(key)))


def plan(db, images):
    """One pair per eligible target. Reuse matching work before balancing new references."""
    opts = choices(db)
    previous = {
        (r, t, key): bool(approved)
        for r, t, key, approved in db.execute(
            "SELECT ref,target,variant,approved FROM reviews ORDER BY updated DESC"
        )
    }
    fixed = dict(db.execute("SELECT folder,name FROM fixed_refs"))
    groups = []
    for folder, names in images.items():
        refs = [n for n in names if allowed(opts, n, "ref")]
        targets = [n for n in names if allowed(opts, n, "target")]
        pinned = fixed.get(folder)
        if pinned in refs:
            refs = [pinned]
            targets = [n for n in targets if n != pinned]
        else:
            pinned = None
        skipped = sum(opts.get(n, {}).get("role") == "skip" for n in names)
        usage = Counter()
        entries = []
        existing = {}
        for (r, t, k), approved in previous.items():
            if (
                r in refs
                and t in targets
                and r != t
                and k in variants(opts, r, t)
                and (t not in existing or (approved and not existing[t]["approved"]))
            ):
                existing[t] = {
                    "ref": r,
                    "target": t,
                    "variant": k,
                    "approved": approved,
                    "state": "saved",
                }
        usage.update(v["ref"] for v in existing.values())
        for t in targets:
            if t in existing:
                entries.append(existing[t])
                continue
            # Prefer the next image in a cycle when usage is tied. With all
            # images marked both, every image then appears once per role.
            if t in refs:
                pos = refs.index(t)
                options = refs[pos + 1 :] + refs[:pos]
            else:
                options = refs
            if not options:
                entries.append({"target": t, "ref": None, "state": "blocked"})
                continue
            r = min(options, key=lambda r: usage[r])
            usage[r] += 1
            entries.append(
                {"target": t, "ref": r, "variant": variant(opts, r, t), "state": "new"}
            )
        groups.append(
            {
                "folder": folder,
                "fixed": pinned,
                "total": len(names),
                "references": len(refs),
                "targets": len(targets),
                "skipped": skipped,
                "unset": sum(
                    opts.get(n, {}).get("role", "unset") == "unset" for n in names
                ),
                "entries": entries,
            }
        )
    return groups


def expand_versions(db, groups, images):
    """Match sources once, then draft every selected view of each source pair."""
    opts = choices(db)
    saved = {
        (r, t, k): bool(a)
        for r, t, k, a in db.execute("SELECT ref,target,variant,approved FROM reviews")
    }

    def add(entries, r, t, **meta):
        for key in variants(opts, r, t):
            entry = dict(ref=r, target=t, variant=key, state="new", **meta)
            if (r, t, key) in saved:
                entry.update(state="saved", approved=saved[r, t, key])
            entries.append(entry)

    for group in groups:
        if group.get("scan"):
            continue
        entries = []
        # A dual-version selection also opts into background-only edits.
        # Keep these out of source ranking, so they never replace a pose or outfit match.
        same = []
        for n in images[group["folder"]]:
            if group["fixed"] and n != group["fixed"]:
                continue
            if (
                allowed(opts, n, "ref")
                and allowed(opts, n, "target")
                and any(s.get("both") for s in opts[n]["subjects"].values())
            ):
                same.append(n)
        for row in group["entries"]:
            if row["ref"]:
                meta = {k: row[k] for k in ("focus", "score") if k in row}
                add(entries, row["ref"], row["target"], **meta)
            elif row["target"] not in same:
                entries.append(row)
        for n in same:
            add(entries, n, n, focus="scene")
        if group["fixed"] in same:
            group["targets"] += 1
        group["entries"] = entries
    return groups
