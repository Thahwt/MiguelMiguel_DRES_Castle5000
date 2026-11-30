"""Encode images with DINOv2 Small and combine with existing dense.sqlite SigLIP2 vectors."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dense import resolve_device
from src.dense_store import DEFAULT_DENSE_DB, connect, get_config, load_vectors, unit_vectors
from src.lexical_store import DEFAULT_MANIFEST, read_manifest

DINOV2_MODEL = "facebook/dinov2-small"
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "Filtered_All_Data"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "image_indexes"


def encode_dinov2(
    paths: list[Path],
    model_name: str = DINOV2_MODEL,
    batch_size: int = 32,
    device: str = "auto",
    cache_dir: Path = PROJECT_ROOT / "artifacts/hf_cache",
    local_files_only: bool = False,
) -> np.ndarray:
    """Encode image paths with facebook/dinov2-small and return L2-normalized float32 embeddings."""
    import torch
    from transformers import AutoImageProcessor, AutoModel

    device_name, dtype_name = resolve_device(device)
    dtype = getattr(torch, dtype_name)
    print(f"Loading {model_name} on {device_name} ({dtype_name})", file=sys.stderr, flush=True)
    processor = AutoImageProcessor.from_pretrained(
        model_name, cache_dir=str(cache_dir), local_files_only=local_files_only,
    )
    model = AutoModel.from_pretrained(
        model_name, cache_dir=str(cache_dir), dtype=dtype, local_files_only=local_files_only,
    ).to(device_name).eval()

    chunks = []
    started = time.monotonic()
    for offset in range(0, len(paths), batch_size):
        batch_paths = paths[offset:offset + batch_size]
        images = []
        try:
            for path in batch_paths:
                with Image.open(path) as source:
                    images.append(source.convert("RGB"))
            inputs = processor(images=images, return_tensors="pt").to(device=device_name, dtype=dtype)
            with torch.inference_mode():
                features = model(**inputs).last_hidden_state[:, 0, :]
            vectors = features.float().cpu().numpy()
            chunks.append(unit_vectors(vectors, vectors.shape[1]))
        finally:
            for image in images:
                image.close()
        done = min(offset + len(batch_paths), len(paths))
        if done == len(paths) or done % (batch_size * 20) == 0:
            print(f"[DINOv2] Embedded {done}/{len(paths)} ({time.monotonic() - started:.1f}s)",
                  file=sys.stderr, flush=True)
    return np.concatenate(chunks, axis=0).astype(np.float32)


def build_image_indexes(
    manifest_path: Path = DEFAULT_MANIFEST,
    data_root: Path = DEFAULT_DATA_ROOT,
    dense_db_path: Path = DEFAULT_DENSE_DB,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    dinov2_model: str = DINOV2_MODEL,
    batch_size: int = 32,
    device: str = "auto",
    cache_dir: Path = PROJECT_ROOT / "artifacts/hf_cache",
    local_files_only: bool = False,
) -> tuple[int, int, int]:
    """Export SigLIP2 vectors from dense.sqlite and encode DINOv2 embeddings into artifacts/."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    rows = read_manifest(manifest_path)
    data_root = Path(data_root).resolve()
    paths = [(data_root / row["file_path"]).resolve() for row in rows]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing image: {path}")

    with closing(connect(dense_db_path, readonly=True)) as db:
        dense_cfg = get_config(db)
        _, siglip_vectors = load_vectors(db, rows, dense_cfg["dimension"], allow_partial=False)

    dinov2_vectors = encode_dinov2(
        paths, model_name=dinov2_model, batch_size=batch_size,
        device=device, cache_dir=cache_dir, local_files_only=local_files_only,
    )

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metadata.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image_id", "file_name", "image_path", "sha256"])
        writer.writeheader()
        for row, path in zip(rows, paths):
            writer.writerow({
                "image_id": row["imageID"],
                "file_name": path.name,
                "image_path": str(path),
                "sha256": row["sha256"],
            })

    np.save(output_dir / "siglip_embeddings.npy", siglip_vectors.astype(np.float32))
    np.save(output_dir / "dinov2_embeddings.npy", dinov2_vectors)
    return len(rows), siglip_vectors.shape[1], dinov2_vectors.shape[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--dense-db", type=Path, default=DEFAULT_DENSE_DB)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "artifacts/hf_cache")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(argv)

    count, siglip_dim, dinov2_dim = build_image_indexes(
        manifest_path=args.manifest,
        data_root=args.data_root,
        dense_db_path=args.dense_db,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        device=args.device,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )
    print(f"Saved {count} embeddings (SigLIP2 dim={siglip_dim}, DINOv2 dim={dinov2_dim}) to {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
