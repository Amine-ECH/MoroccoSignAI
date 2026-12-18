"""Dataset acquisition and bounding-box extraction for MoroccoSign AI.

Downloads:
1. MRSC-V v2.0 public archive (Zenodo 24592672, CC BY 4.0) for external Moroccan
   dashcam and unknown-sign (`9999_other_sign`) evaluation.
2. `afyfbadreddine77/moroccan-traffic-signs` (Hugging Face, CC BY-NC-SA 4.0) shard
   by shard via curl.exe, extracting cropped bounding boxes (with 10% border
   context padding) while strictly preserving `image_id` and source splits.
"""

from __future__ import annotations

import argparse
import csv
import gc
import io
import json
import subprocess
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"

HF_REPO_ID = "afyfbadreddine77/moroccan-traffic-signs"
MRSCV_URL = "https://zenodo.org/api/records/24592672/files/MRSC-V_v2.0_public.zip/content"


def download_mrscv(force: bool = False) -> Path:
    """Download and extract MRSC-V v2.0 public dashcam dataset."""
    mrscv_dir = DATA_RAW / "mrscv"
    mrscv_dir.mkdir(parents=True, exist_ok=True)
    zip_path = mrscv_dir / "MRSC-V_v2.0_public.zip"
    extract_dir = mrscv_dir / "extracted"

    if not zip_path.exists() or force:
        print(f"Downloading MRSC-V v2.0 public archive from {MRSCV_URL} ...", flush=True)
        req = urllib.request.Request(MRSCV_URL, headers={"User-Agent": "MoroccoSignAI/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(zip_path, "wb") as f:
            while chunk := resp.read(1024 * 64):
                f.write(chunk)

    if not extract_dir.exists() or force:
        extract_dir.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {zip_path.name} -> {extract_dir} ...", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    else:
        print(f"MRSC-V already extracted at {extract_dir}", flush=True)

    return extract_dir


def get_hf_class_names() -> list[str]:
    """Fetch exact 71 ClassLabel names from Hugging Face dataset metadata."""
    info_url = f"https://datasets-server.huggingface.co/info?dataset={HF_REPO_ID}"
    req = urllib.request.Request(info_url, headers={"User-Agent": "MoroccoSignAI/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    names = payload["dataset_info"]["default"]["features"]["objects"]["category"][0]["names"]
    if isinstance(names, str):
        return names.split()
    if isinstance(names, dict):
        return [names[str(i)] for i in range(len(names))]
    return list(names)


def list_hf_parquet_shards() -> list[str]:
    """List data/*.parquet files in the Hugging Face dataset repository."""
    api_url = f"https://huggingface.co/api/datasets/{HF_REPO_ID}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "MoroccoSignAI/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    shards = sorted(
        s["rfilename"]
        for s in payload.get("siblings", [])
        if s.get("rfilename", "").startswith("data/") and s.get("rfilename", "").endswith(".parquet")
    )
    return shards


def compute_padded_crop_box(
    bbox: list[float], img_w: int, img_h: int, pad_ratio: float = 0.10
) -> tuple[int, int, int, int] | None:
    """Convert COCO [x, y, w, h] into clamped [x1, y1, x2, y2] with border context padding."""
    x, y, w, h = bbox
    if w <= 1 or h <= 1:
        return None
    pad_x = w * pad_ratio
    pad_y = h * pad_ratio
    x1 = max(0, int(round(x - pad_x)))
    y1 = max(0, int(round(y - pad_y)))
    x2 = min(img_w, int(round(x + w + pad_x)))
    y2 = min(img_h, int(round(y + h + pad_y)))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def infer_split_from_shard(shard_path: str) -> str:
    """Map parquet shard filename to canonical split name."""
    name = Path(shard_path).name
    if name.startswith("train-"):
        return "train"
    if name.startswith("validation-"):
        return "val"
    if name.startswith("test-"):
        return "test"
    raise ValueError(f"Unknown split in shard name: {shard_path}")


def download_hf_shard(shard: str, parquet_dir: Path) -> Path:
    """Download a Hugging Face Parquet shard via requests with CDN redirect resolution, Range resume, and strict socket timeouts."""
    import requests

    out_path = parquet_dir / Path(shard).name
    if out_path.exists() and out_path.stat().st_size > 1_000_000:
        return out_path
    url = f"https://huggingface.co/datasets/{HF_REPO_ID}/resolve/main/{shard}"
    tmp_path = out_path.with_suffix(".parquet.part")

    session = requests.Session()
    session.headers.update({"User-Agent": "MoroccoSignAI/1.0"})

    for attempt in range(1, 10):
        try:
            # Resolve 302 redirect to CDN URL cleanly before sending Range headers
            head_resp = session.get(url, allow_redirects=False, timeout=(15, 20))
            cdn_url = head_resp.headers.get("Location", url) if head_resp.status_code in (301, 302, 303, 307, 308) else url

            existing = tmp_path.stat().st_size if tmp_path.exists() else 0
            headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
            with session.get(cdn_url, headers=headers, stream=True, timeout=(15, 25)) as resp:
                if existing > 0 and resp.status_code == 200:
                    # Server ignored Range; restart from 0
                    existing = 0
                    mode = "wb"
                elif existing > 0 and resp.status_code == 206:
                    mode = "ab"
                else:
                    resp.raise_for_status()
                    mode = "wb"

                content_len = resp.headers.get("Content-Length")
                expected_total = existing + int(content_len) if content_len else None

                downloaded = existing
                next_log = existing + 50 * 1024 * 1024
                with open(tmp_path, mode) as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            fh.write(chunk)
                            downloaded += len(chunk)
                            if downloaded >= next_log:
                                print(f"  ... {Path(shard).name}: {downloaded / (1024*1024):.1f} MB", flush=True)
                                next_log += 50 * 1024 * 1024

            actual = tmp_path.stat().st_size
            if expected_total is None or actual >= expected_total:
                if actual > 1_000_000:
                    tmp_path.replace(out_path)
                    return out_path
            print(f"[WARN] Incomplete download for {shard} ({actual}/{expected_total}); resuming...", flush=True)
        except Exception as exc:
            print(f"[WARN] Attempt {attempt}/9 for {shard} failed: {exc}", flush=True)
            time.sleep(min(2 * attempt, 10))

    if tmp_path.exists():
        tmp_path.unlink()
    raise RuntimeError(f"Failed downloading {url} after 9 attempts")


def extract_hf_dataset(
    pad_ratio: float = 0.10,
    keep_parquet: bool = False,
    max_shards_per_split: int | None = None,
    prefetch: bool = False,
) -> Path:
    """Download HF shards, crop bounding boxes, and write metadata CSV."""
    import pyarrow.parquet as pq
    crops_root = DATA_INTERIM / "hf_crops"
    parquet_dir = DATA_RAW / "hf_parquet"
    crops_root.mkdir(parents=True, exist_ok=True)
    parquet_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = DATA_INTERIM / "extracted_shards.json"
    meta_csv_path = DATA_INTERIM / "hf_crops_metadata.csv"
    class_names_path = DATA_INTERIM / "hf_71_classes.json"

    class_names = get_hf_class_names()
    class_names_path.write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    print(f"Verified {len(class_names)} classes from Hugging Face metadata.", flush=True)

    done_shards: set[str] = set()
    if manifest_path.exists():
        done_shards = set(json.loads(manifest_path.read_text(encoding="utf-8")))

    shards = list_hf_parquet_shards()
    if max_shards_per_split is not None:
        grouped: dict[str, list[str]] = {"train": [], "val": [], "test": []}
        for s in shards:
            grouped[infer_split_from_shard(s)].append(s)
        shards = [s for grp in grouped.values() for s in grp[:max_shards_per_split]]

    pending_shards = [s for s in shards if s not in done_shards]
    # Process shards already cached on disk first so extraction starts immediately
    pending_shards.sort(key=lambda s: (0 if (parquet_dir / Path(s).name).exists() else 1, s))
    print(f"Total target shards: {len(shards)} | Already extracted: {len(done_shards)} | Pending: {len(pending_shards)}", flush=True)

    fieldnames = [
        "crop_id",
        "crop_relpath",
        "split",
        "image_id",
        "img_width",
        "img_height",
        "ispano",
        "obj_id",
        "category_id",
        "category_name",
        "bbox_x",
        "bbox_y",
        "bbox_w",
        "bbox_h",
        "bbox_area",
        "crop_w",
        "crop_h",
        "is_barrier",
        "is_occluded",
        "is_out_of_frame",
        "is_exterior",
        "is_ambiguous",
        "is_included",
        "is_direction_or_information",
        "is_highway",
        "is_dummy",
    ]

    write_header = not meta_csv_path.exists() or len(done_shards) == 0
    mode = "w" if write_header else "a"

    with open(meta_csv_path, mode, newline="", encoding="utf-8") as csv_file, ThreadPoolExecutor(max_workers=2) as pool:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        future_map = {}
        if prefetch and pending_shards:
            future_map[pending_shards[0]] = pool.submit(download_hf_shard, pending_shards[0], parquet_dir)

        for i, shard in enumerate(pending_shards):
            if prefetch and i + 1 < len(pending_shards):
                nxt = pending_shards[i + 1]
                if nxt not in future_map:
                    future_map[nxt] = pool.submit(download_hf_shard, nxt, parquet_dir)

            print(f"\n[{i+1}/{len(pending_shards)}] Waiting for shard {shard} ...", flush=True)
            local_shard = future_map[shard].result() if shard in future_map else download_hf_shard(shard, parquet_dir)

            split = infer_split_from_shard(shard)
            with open(local_shard, "rb") as pq_fh:
                pf = pq.ParquetFile(pq_fh)
                total_rows = pf.metadata.num_rows
                extracted_count = 0

                for batch in pf.iter_batches(batch_size=32):
                    records: list[dict[str, Any]] = batch.to_pylist()
                    for row in records:
                        image_id = str(row["image_id"])
                        img_bytes = row["image"]["bytes"]
                        try:
                            with Image.open(io.BytesIO(img_bytes)) as im:
                                im_rgb = im.convert("RGB")
                                img_w, img_h = im_rgb.size
                                objs = row["objects"]
                                n_objs = len(objs["category"])
                                for idx in range(n_objs):
                                    cat_id = int(objs["category"][idx])
                                    cat_name = class_names[cat_id]
                                    bbox = objs["bbox"][idx]
                                    box_px = compute_padded_crop_box(bbox, img_w, img_h, pad_ratio=pad_ratio)
                                    if box_px is None:
                                        continue
                                    x1, y1, x2, y2 = box_px
                                    crop = im_rgb.crop((x1, y1, x2, y2))
                                    obj_id = str(objs["id"][idx])
                                    safe_obj_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in obj_id)
                                    crop_id = f"{image_id}__{idx}_{safe_obj_id}"
                                    relpath = f"{split}/{cat_name}/{crop_id}.png"
                                    out_path = crops_root / relpath
                                    out_path.parent.mkdir(parents=True, exist_ok=True)
                                    crop.save(out_path, format="PNG")

                                    writer.writerow(
                                        {
                                            "crop_id": crop_id,
                                            "crop_relpath": relpath,
                                            "split": split,
                                            "image_id": image_id,
                                            "img_width": img_w,
                                            "img_height": img_h,
                                            "ispano": bool(row.get("ispano", False)),
                                            "obj_id": obj_id,
                                            "category_id": cat_id,
                                            "category_name": cat_name,
                                            "bbox_x": float(bbox[0]),
                                            "bbox_y": float(bbox[1]),
                                            "bbox_w": float(bbox[2]),
                                            "bbox_h": float(bbox[3]),
                                            "bbox_area": float(objs["area"][idx]),
                                            "crop_w": x2 - x1,
                                            "crop_h": y2 - y1,
                                            "is_barrier": bool(objs["is_barrier"][idx]),
                                            "is_occluded": bool(objs["is_occluded"][idx]),
                                            "is_out_of_frame": bool(objs["is_out_of_frame"][idx]),
                                            "is_exterior": bool(objs["is_exterior"][idx]),
                                            "is_ambiguous": bool(objs["is_ambiguous"][idx]),
                                            "is_included": bool(objs["is_included"][idx]),
                                            "is_direction_or_information": bool(
                                                objs["is_direction_or_information"][idx]
                                            ),
                                            "is_highway": bool(objs["is_highway"][idx]),
                                            "is_dummy": bool(objs["is_dummy"][idx]),
                                        }
                                    )
                                    extracted_count += 1
                        except Exception as exc:
                            print(f"[WARN] Failed image_id={image_id}: {exc}", flush=True)
                del pf
            gc.collect()

            csv_file.flush()
            done_shards.add(shard)
            manifest_path.write_text(json.dumps(sorted(done_shards), indent=2), encoding="utf-8")
            print(f"Finished {shard} ({total_rows} scenes -> {extracted_count} sign crops).", flush=True)

            if not keep_parquet and local_shard.exists():
                try:
                    local_shard.unlink()
                except PermissionError as exc:
                    print(f"[WARN] Could not delete {local_shard.name}: {exc}", flush=True)

    return meta_csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and extract MoroccoSign AI datasets.")
    parser.add_argument("--skip-mrscv", action="store_true", help="Skip MRSC-V download")
    parser.add_argument("--skip-hf", action="store_true", help="Skip Hugging Face extraction")
    parser.add_argument("--keep-parquet", action="store_true", help="Keep raw parquet shards on disk")
    parser.add_argument("--pad-ratio", type=float, default=0.10, help="Context padding ratio around bbox")
    parser.add_argument("--max-shards-per-split", type=int, default=None, help="Optional limit for smoke testing")
    args = parser.parse_args()

    if not args.skip_mrscv:
        download_mrscv()
    if not args.skip_hf:
        extract_hf_dataset(
            pad_ratio=args.pad_ratio,
            keep_parquet=args.keep_parquet,
            max_shards_per_split=args.max_shards_per_split,
        )


if __name__ == "__main__":
    main()
