"""Audited, reversible image exclusions shared by all retrieval branches."""

import json
from pathlib import Path


DEFAULT_EXCLUSIONS = Path(__file__).resolve().parents[1] / "configs/excluded_images.json"


def load_excluded_ids(path=DEFAULT_EXCLUSIONS, rows=None):
    path = Path(path)
    if not path.exists():
        return set()
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read image exclusions: {path}") from exc
    if (not isinstance(config, dict) or config.get("schema_version") != 1
            or type(config.get("enabled", True)) is not bool
            or not isinstance(config.get("images"), list)):
        raise ValueError(f"Invalid image exclusions schema: {path}")
    if not config.get("enabled", True):
        return set()
    excluded = set()
    by_id = {row["imageID"]: row for row in rows} if rows is not None else None
    for item in config["images"]:
        if (not isinstance(item, dict)
                or any(not isinstance(item.get(key), str) or not item[key].strip()
                       for key in ("imageID", "sha256", "reason"))):
            raise ValueError(f"Invalid image exclusion entry: {path}")
        image_id = item["imageID"]
        if image_id in excluded:
            raise ValueError(f"Duplicate excluded imageID: {image_id}")
        if by_id is not None:
            row = by_id.get(image_id)
            if row is None or row["sha256"] != item["sha256"]:
                raise ValueError(f"Image exclusion no longer matches manifest: {image_id}")
        excluded.add(image_id)
    return excluded
