import os
import sys
import json
import random
import sqlite3
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from core.model import Model
from config import ANNOTATION_SHARDS, paths, INPUT_IMAGE_SIZE, DEFAULT_SEED
from data.serializer import DataSerializer
from experiments.registry import STAGES
from experiments.stage import sharded_main
from observability import configure_logging

configure_logging()

QUESTIONS = [
    "How many polyps are visible in this endoscopic image, and where are they located within the field of view?",
    "What colors are observed in the abnormal areas and how many polyps are present in the image?",
    "What type of polyp is present and how many findings are visible?",
    "Are there any abnormalities, polyps, or anatomical landmarks visible in the image?",
    "Does the polyp appear flat, sessile, or pedunculated, and what can be inferred about its size from the image?",
    "What type of polyp is present in this image?",
    "Are there any green or black box artefacts visible in the image, and where are the polyps located?",
    "Where in the image is the main abnormality located and what are its color characteristics?",
    "What endoscopic procedure does this image most likely belong to, and are any abnormalities present?",
    "Are there any abnormalities visible in this gastrointestinal image?",
]

_SCHEMA = """
    CREATE TABLE joint_data (
        id TEXT PRIMARY KEY,
        image_bytes BLOB NOT NULL,
        mask_bytes BLOB NOT NULL,
        question TEXT NOT NULL,
        model_answer TEXT NOT NULL,
        split TEXT NOT NULL,
        n_polyps INTEGER NOT NULL
    )
"""

_INSERT_SQL = (
    "INSERT INTO joint_data "
    "(id, image_bytes, mask_bytes, question, model_answer, split, n_polyps) "
    "VALUES (?, ?, ?, ?, ?, ?, ?)"
)


def shard_path(shard: int) -> str:
    return os.path.join(
        paths.JOINT_SHARDS_DIR,
        f"shard_{shard:02d}_of_{ANNOTATION_SHARDS:02d}.db",
    )


def _load_inputs() -> tuple[list[str], list[str], list[str], list[int]]:
    image_files = sorted(os.listdir(paths.KVASIR_SEG_IMAGES))
    ids = [os.path.splitext(f)[0] for f in image_files]
    num_images = len(ids)

    random.seed(DEFAULT_SEED)
    repeated_questions = (QUESTIONS * (num_images // len(QUESTIONS) + 1))[:num_images]
    random.shuffle(repeated_questions)

    with open(paths.KVASIR_SEG_TRAIN_SPLIT) as f:
        train_ids = {line.strip() for line in f}

    splits = ["train" if i in train_ids else "test" for i in ids]

    with open(paths.KVASIR_SEG_BBOXES) as f:
        bboxes = json.load(f)
    n_polyps = [len(bboxes[i]["bbox"]) for i in ids]

    return image_files, repeated_questions, splits, n_polyps


def run_unit(shard: int) -> None:
    if shard < 0 or shard >= ANNOTATION_SHARDS:
        raise SystemExit(f"shard must be in [0, {ANNOTATION_SHARDS - 1}], got {shard}")

    out_path = shard_path(shard)
    if os.path.isfile(out_path):
        print(f"{out_path} exists, skipping.")
        return

    image_files, questions, splits, n_polyps = _load_inputs()
    num_images = len(image_files)
    start = num_images * shard // ANNOTATION_SHARDS
    end = num_images * (shard + 1) // ANNOTATION_SHARDS

    os.makedirs(paths.JOINT_SHARDS_DIR, exist_ok=True)
    tmp_path = out_path + ".tmp"
    for suffix in ("", "-wal", "-shm"):
        candidate = tmp_path + suffix
        if os.path.exists(candidate):
            os.remove(candidate)

    print(f"Loading VQA model with adapter for shard {shard} ({start}:{end})...")
    model = Model(
        paths.BASE_MODEL,
        adapter_path=paths.VQA_ADAPTER,
        name="VQA",
        attn_implementation="sdpa",
    )

    try:
        with sqlite3.connect(tmp_path) as conn:
            conn.execute("DROP TABLE IF EXISTS joint_data")
            conn.execute(_SCHEMA)

            for idx in tqdm(range(start, end), desc=f"Generating answers (shard {shard})"):
                img_id = os.path.splitext(image_files[idx])[0]
                img_path = os.path.join(paths.KVASIR_SEG_IMAGES, image_files[idx])
                mask_path = os.path.join(paths.KVASIR_SEG_MASKS, image_files[idx])
                question = questions[idx]
                split = splits[idx]
                n_poly = n_polyps[idx]

                image = Image.open(img_path).convert("RGB")
                img_bytes = DataSerializer.pil_to_bytes(
                    image,
                    size=(INPUT_IMAGE_SIZE, INPUT_IMAGE_SIZE),
                    fmt="JPEG",
                    resample=Image.Resampling.LANCZOS,
                )

                mask_bytes = DataSerializer.process_mask(mask_path, size=INPUT_IMAGE_SIZE)

                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image},
                            {"type": "text", "text": question},
                        ],
                    }
                ]
                answer, _ = model.generate_answer(messages)

                if "addCriterion" in answer:
                    raise ValueError(f"Model returned bad answer: {answer}")

                if idx % 5 == 0 or idx == start:
                    print(f"\n--- [{idx}/{num_images}] {img_id} ---")
                    print(f"Q: {question}")
                    print(f"A: {answer}\n")

                conn.execute(
                    _INSERT_SQL,
                    (img_id, img_bytes, mask_bytes, question, answer, split, n_poly),
                )
    finally:
        model.unload()

    os.replace(tmp_path, out_path)
    print(f"Created shard {shard}: {out_path} ({end - start} rows)")


def finalize() -> None:
    expected = [shard_path(shard) for shard in range(ANNOTATION_SHARDS)]
    missing = [path for path in expected if not os.path.isfile(path)]
    if missing:
        raise SystemExit(
            "cannot finalize annotation DB; missing shard(s): " + ", ".join(missing)
        )

    os.makedirs(os.path.dirname(paths.JOINT_DB), exist_ok=True)
    tmp_db = paths.JOINT_DB + ".tmp"
    for suffix in ("", "-wal", "-shm"):
        candidate = tmp_db + suffix
        if os.path.exists(candidate):
            os.remove(candidate)

    total = 0
    with sqlite3.connect(tmp_db) as conn:
        conn.execute("DROP TABLE IF EXISTS joint_data")
        conn.execute(_SCHEMA)
        for index, path in enumerate(expected):
            alias = f"shard_{index}"
            conn.execute(f"ATTACH DATABASE ? AS {alias}", (path,))
            rows = conn.execute(f"SELECT COUNT(*) FROM {alias}.joint_data").fetchone()[0]
            conn.execute(f"INSERT INTO joint_data SELECT * FROM {alias}.joint_data")
            total += rows

    for suffix in ("-wal", "-shm"):
        candidate = paths.JOINT_DB + suffix
        if os.path.exists(candidate):
            os.remove(candidate)
    os.replace(tmp_db, paths.JOINT_DB)
    print(f"Created {paths.JOINT_DB}: {total} rows from {ANNOTATION_SHARDS} shards")


def run_full() -> None:
    for shard in range(ANNOTATION_SHARDS):
        run_unit(shard)
    finalize()


if __name__ == "__main__":
    sharded_main(STAGES["03"], run_unit=run_unit, finalize=finalize, run_full=run_full)
