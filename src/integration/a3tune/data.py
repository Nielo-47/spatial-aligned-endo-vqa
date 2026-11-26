import hashlib
import io
import json
import os
import shutil
import sqlite3

import numpy as np

from utils import system_limit

from .cache import *
from .geometry import *
from .settings import *
from .setup import *

def _joint_recipe() -> dict:
    """Identity of the SQLite source and processor used for the joint export."""
    stat = os.stat(JOINT_DB)
    with sqlite3.connect(JOINT_DB) as conn:
        row_count = int(conn.execute("SELECT COUNT(*) FROM joint_data").fetchone()[0])
    return {
        "database": JOINT_DB,
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "rows": row_count,
        "image_processor": _clip_dir(),
    }

def _convert_joint() -> None:
    """Full joint dataset (1000 rows) -> their training JSON + segments npz + imgs.

    Reads the same ``joint_data`` rows the in-house ``06_train_final/full`` model
    trains on: all 1000 Kvasir-SEG images (880 train + 120 test) with the VQA
    model's question/answer pairs and the binary polyp masks. Using the full
    joint set keeps the A³Tune baseline on the same training data as the full
    model instead of a synthetic 880-row, single-answer subset.

    Images and masks are jointly letterboxed to a square canvas so that their
    spatial frames coincide: A3Tune resizes/center-crops the mask but pad-to-
    squares the image, which would otherwise misalign rectangular inputs.
    """
    recipe = _joint_recipe()
    if (
        os.path.exists(TRAIN_JSON)
        and os.path.exists(SEGMENTS_NPZ)
        and os.path.exists(GEOMETRY_JSON)
        and _read_json(JOINT_RECIPE_PATH) == recipe
    ):
        return
    if os.path.isdir(IMGS_DIR):
        shutil.rmtree(IMGS_DIR)
    os.makedirs(IMGS_DIR, exist_ok=True)

    from PIL import Image
    from transformers import CLIPImageProcessor

    image_processor = CLIPImageProcessor.from_pretrained(_clip_dir())
    background = _image_background(image_processor)

    with sqlite3.connect(JOINT_DB) as conn:
        rows = conn.execute(
            "SELECT id, question, model_answer, image_bytes, mask_bytes "
            "FROM joint_data ORDER BY id"
        ).fetchall()

    records = []
    segments = {}
    geometry = {}
    for image_id, question, answer, image_bytes, mask_bytes in rows:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        mask_img = Image.open(io.BytesIO(mask_bytes)).convert("L")
        assert image.size == mask_img.size, (
            f"{image_id}: joint image/mask sizes differ "
            f"({image.size} vs {mask_img.size})"
        )

        square_image, square_mask, geom = _letterbox(image, mask_img, background)

        image_name = f"{image_id}.jpg"
        square_image.save(os.path.join(IMGS_DIR, image_name), quality=95)

        mask_array = np.asarray(square_mask, dtype=np.float32)
        mask_array = (mask_array > 127).astype(np.float32)

        records.append(
            {
                "id": str(image_id),
                "image": image_name,
                "conversations": [
                    {"from": "human", "value": f"<image>\n{question}"},
                    {"from": "gpt", "value": str(answer)},
                ],
            }
        )
        segments[str(image_id)] = [mask_array]
        geometry[str(image_id)] = geom

    with open(TRAIN_JSON, "w") as handle:
        json.dump(records, handle)
    np.savez_compressed(SEGMENTS_NPZ, **segments)
    with open(GEOMETRY_JSON, "w") as handle:
        json.dump(geometry, handle)
    _write_json(JOINT_RECIPE_PATH, recipe)
    print(f"Converted {len(records)} full-joint samples -> {DATA_DIR}")

def _iter_masks(value):
    """Yield 2-D masks from an NPZ entry.

    Their loader iterates the value (``for bbox in bboxes``) and feeds each
    element to ``ToPILImage``, which requires 2-D. Accept either a 3-D numeric
    array ``(N, H, W)`` or an object array of 2-D arrays.
    """
    if isinstance(value, np.ndarray) and value.dtype == object:
        yield from (np.asarray(item) for item in value)
    else:
        arr = np.asarray(value)
        if arr.ndim == 2:
            yield arr
        elif arr.ndim == 3:
            yield from arr
        else:
            raise AssertionError(f"NPZ value has unsupported ndim {arr.ndim}")

def _validate_training_data() -> None:
    """Structural schema checks for the JSON + NPZ consumed by LazySupervisedDataset.

    Each NPZ value must iterate into 2-D masks (their loader does
    ``for bbox in bboxes`` then ``ToPILImage``), keyed by ``str(record["id"])``.
    """
    with open(TRAIN_JSON) as handle:
        records = json.load(handle)
    assert records, "training JSON is empty"
    ids = []
    for record in records:
        assert {"id", "image", "conversations"} <= set(record), f"bad record keys: {record}"
        ids.append(str(record["id"]))

    segments = np.load(SEGMENTS_NPZ, allow_pickle=True)
    missing = [i for i in ids if i not in segments]
    assert not missing, f"{len(missing)} ids missing from NPZ, e.g. {missing[:3]}"

    for image_id in ids:
        masks = list(_iter_masks(segments[image_id]))
        assert masks, f"{image_id}: empty mask list"
        for mask in masks:
            assert mask.ndim == 2, f"{image_id}: mask must be 2-D, got {mask.shape}"
            assert mask.size > 0, f"{image_id}: empty mask"
            foreground = float((mask > 0.5).mean())
            assert 0.0 <= foreground < 1.0, (
                f"{image_id}: foreground fraction {foreground} not in (0,1)"
            )
    with open(GEOMETRY_JSON) as handle:
        geometry = json.load(handle)
    assert set(geometry) >= set(ids), "geometry.json missing ids"
    print(f"Validated training data: {len(records)} records, {len(ids)} mask entries")

def _image_bytes(image) -> bytes:
    """Canonical JPEG (q95) encoding used for both hashing and on-disk storage."""
    import io

    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()

def _sha1(image, question: str) -> str:
    digest = hashlib.sha1(_image_bytes(image))
    digest.update(b"\x00")
    digest.update(question.encode("utf-8"))
    return digest.hexdigest()

def _write_manifest() -> None:
    """Persist the 4 OOD sets to disk + a manifest for the venv extractor."""
    os.makedirs(os.path.join(DATA_DIR, "ood_imgs"), exist_ok=True)
    limit = system_limit()
    rows = []
    for name, loader in DATASETS.items():
        ds = loader(split="test")
        n = len(ds) if not limit else min(limit, len(ds))
        for idx in range(n):
            item = ds[idx]
            image = item["raw_inputs"][0]["content"][0]["image"]
            question = item["metadata"]["question"]
            key = _sha1(image, question)
            image_path = os.path.join(DATA_DIR, "ood_imgs", f"{key}.jpg")
            if not os.path.exists(image_path):
                # Write the exact bytes that were hashed, so the extractor's
                # _file_sha1(image_path) reproduces `key` bit for bit.
                with open(image_path, "wb") as handle:
                    handle.write(_image_bytes(image))
            rows.append({
                "id": key,
                "image_path": image_path,
                "question": question,
                # Cache identity stays the dataset question (the wrapper keys
                # on it) and the extractor prompts the model with that same
                # question, matching the diverse prompts seen in joint training.
                "prompt_question": question,
                "dataset": name,
            })

    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(MANIFEST_PATH, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(f"Manifest: {len(rows)} rows -> {MANIFEST_PATH}")


try:
    from data.loaders import CVCClinicDB, CVCColonDB, CVC300, ETISLarib

    DATASETS = {
        "CVCClinicDB": CVCClinicDB,
        "CVCColonDB": CVCColonDB,
        "ETISLarib": ETISLarib,
        "CVC300": CVC300,
    }
except Exception:
    DATASETS = {}

__all__ = [
    "_joint_recipe",
    "_convert_joint",
    "_iter_masks",
    "_validate_training_data",
    "_image_bytes",
    "_sha1",
    "_write_manifest",
]
