"""Render the same role inputs as pairing. Review identity and pixel identity are separate."""

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import analysis_cache
import cleanup
import muse_server
import sapiens_analysis as sa
import selection
import subject


def signature(data):
    return analysis_cache.digest(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    )


def deployment():
    """Invalidate cached inferences when the local weights or inference recipe change."""
    paths = [sa.WORKER, *sa.model_paths().values(), muse_server.LAUNCHER]
    paths.extend(sorted(muse_server.SNAPSHOTS.glob("*/*.safetensors")))
    return analysis_cache.revision(*(p for p in paths if p.is_file()))


@dataclass(frozen=True)
class View:
    name: str
    source: Path
    role: str
    edit: dict | list | None
    revision: str
    active: bool = True

    @property
    def kind(self):
        if not self.edit:
            return "original"
        return (
            "cutout"
            if isinstance(self.edit, dict) and self.edit.get("cutout")
            else "scene"
        )

    @property
    def key(self):
        if not self.edit:
            return self.name
        return self.name + "::" + self.role + "-" + self.kind + "-" + self.revision

    @property
    def label(self):
        if not self.edit:
            return "Original"
        return (
            ("Reference" if self.role == "ref" else "Target")
            + " · "
            + ("Cutout" if self.kind == "cutout" else "Edited scene")
        )

    def render(self):
        return selection.crop(self.source, self.edit).convert("RGB")


def get_choices(work):
    path = work / "review.sqlite3"
    if not path.exists():
        return {}
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return selection.choices(db)


def make(source, name, role, edit, fingerprint, active=True):
    path = source / name
    sha = fingerprint(name)
    if not edit:
        return View(name, path, "original", None, sha)
    inputs = [sha, role, edit]
    if isinstance(edit, dict):
        if edit.get("clean"):
            inputs.append(fingerprint(cleanup.asset(path, edit["clean"])))
        if edit.get("cutout"):
            inputs.append(fingerprint(subject.asset(path, edit["cutout"])))
    return View(name, path, role, edit, signature(inputs), active)


def catalog(work, source, names, fingerprint):
    choices = get_choices(work)
    items = {}
    for name in names:
        items[name] = make(source, name, "original", None, fingerprint)
        choice = choices.get(name, {})
        for role in ("ref", "target"):
            for cutout in (False, True):
                if cutout and not choice.get("subjects", {}).get(role):
                    continue
                edit = selection.view(choice, role, cutout)
                if edit:
                    active = selection.allowed(
                        choices, name, role
                    ) and cutout in selection.modes(choice, role)
                    item = make(source, name, role, edit, fingerprint, active)
                    items[item.key] = item
    return items
