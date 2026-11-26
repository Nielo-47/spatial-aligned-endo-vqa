import os
import sys
import io
import tempfile
import zipfile
import shutil
from typing import cast
import pandas as pd
import numpy as np
import requests
import imagehash
from tqdm import tqdm
from PIL import Image
from datasets import DatasetDict, load_dataset, Image as DatasetImage
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from config import DOWNLOAD_DATASETS, paths, INPUT_IMAGE_SIZE, DEFAULT_SEED
from data.connection import optimized_sqlite_conn
from data.serializer import DataSerializer
from experiments.registry import STAGES
from experiments.stage import sharded_main
from observability import configure_logging

configure_logging()


def _folder_has_files(path):
    return os.path.isdir(path) and any(os.scandir(path))


def _unique_tmp_dir(prefix: str) -> str:
    os.makedirs(paths.DATA_DIR, exist_ok=True)
    return tempfile.mkdtemp(prefix=prefix, dir=paths.DATA_DIR)


def download_kvasir_seg():
    url_seg = "https://datasets.simula.no/downloads/kvasir-seg.zip"
    seg_downloaded = _folder_has_files(paths.KVASIR_SEG_IMAGES) and _folder_has_files(paths.KVASIR_SEG_MASKS)
    splits_downloaded = os.path.isfile(paths.KVASIR_SEG_TRAIN_SPLIT) and os.path.isfile(paths.KVASIR_SEG_VAL_SPLIT)

    os.makedirs(paths.DATA_DIR, exist_ok=True)

    if seg_downloaded:
        print("Kvasir-SEG dataset already downloaded. Skipping dataset download.")
    else:
        print("Downloading Kvasir-SEG dataset...")
        response = requests.get(url_seg, verify=False)

        if response.status_code == 200:
            print("Download complete. Extracting files...")
            with zipfile.ZipFile(io.BytesIO(response.content)) as z:
                z.extractall(paths.DATA_DIR)
            extracted = os.path.join(paths.DATA_DIR, "Kvasir-SEG")
            if os.path.isdir(paths.KVASIR_SEG_DIR):
                shutil.rmtree(paths.KVASIR_SEG_DIR)
            shutil.move(extracted, paths.KVASIR_SEG_DIR)
            print(f"Extraction complete! Files are saved in the '{paths.KVASIR_SEG_DIR}' folder.")
        else:
            print(f"Failed to download. Status code: {response.status_code}")

    train_url = "https://raw.githubusercontent.com/DebeshJha/Kvasir-SEG/refs/heads/main/Data-split/train.txt"
    val_url = "https://raw.githubusercontent.com/DebeshJha/Kvasir-SEG/refs/heads/main/Data-split/val.txt"

    os.makedirs(paths.KVASIR_SEG_SPLITS, exist_ok=True)

    if splits_downloaded:
        print("Kvasir-SEG splits already downloaded. Skipping split download.")
    else:
        print("Downloading test/train splits from Github...")

        if not os.path.isfile(paths.KVASIR_SEG_TRAIN_SPLIT):
            print("Downloading train split...")
            train_response = requests.get(train_url, verify=False)
            if train_response.status_code == 200:
                with open(paths.KVASIR_SEG_TRAIN_SPLIT, "w") as f:
                    f.write(train_response.text)
            else:
                print(f"Failed to download train split. Status code: {train_response.status_code}")

        if not os.path.isfile(paths.KVASIR_SEG_VAL_SPLIT):
            print("Downloading validation split...")
            val_response = requests.get(val_url, verify=False)
            if val_response.status_code == 200:
                with open(paths.KVASIR_SEG_VAL_SPLIT, "w") as f:
                    f.write(val_response.text)
            else:
                print(f"Failed to download validation split. Status code: {val_response.status_code}")

    print("All files downloaded and saved successfully!")


def clean_kvasir_seg():
    if os.path.isfile(paths.KVASIR_SEG_DB):
        print("Kvasir-SEG DB already exists. Skipping.")
        return

    with open(paths.KVASIR_SEG_TRAIN_SPLIT) as f:
        train_files = [line.strip() for line in f]
    with open(paths.KVASIR_SEG_VAL_SPLIT) as f:
        val_files = [line.strip() for line in f]

    os.makedirs(paths.PROCESSED_DIR, exist_ok=True)

    with optimized_sqlite_conn(paths.KVASIR_SEG_DB) as conn:
        conn.execute("DROP TABLE IF EXISTS seg_data")
        conn.execute("""
            CREATE TABLE seg_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_bytes BLOB NOT NULL,
                mask_bytes BLOB NOT NULL,
                split TEXT NOT NULL
            )
        """)

        insert = "INSERT INTO seg_data (image_bytes, mask_bytes, split) VALUES (?, ?, ?)"
        all_files = train_files + val_files
        for img_file in tqdm(all_files, desc="Processing SEG images"):
            split = "train" if img_file in train_files else "val"
            img_path = os.path.join(paths.KVASIR_SEG_IMAGES, img_file) + ".jpg"
            mask_path = os.path.join(paths.KVASIR_SEG_MASKS, img_file) + ".jpg"

            img = Image.open(img_path).convert("RGB")
            img_bytes = DataSerializer.pil_to_bytes(img)

            mask_bytes = DataSerializer.process_mask(mask_path, size=INPUT_IMAGE_SIZE)

            conn.execute(insert, (img_bytes, mask_bytes, split))

    print(f"Created {paths.KVASIR_SEG_DB}: {len(all_files)} rows")


def download_kvasir_vqa():
    os.makedirs(os.path.dirname(paths.KVASIR_VQA_TRAIN_PARQUET), exist_ok=True)

    parquet_missing = not (
        os.path.isfile(paths.KVASIR_VQA_TRAIN_PARQUET) and os.path.isfile(paths.KVASIR_VQA_TEST_PARQUET)
    )

    if parquet_missing:
        print("Downloading Kvasir-VQA-x1 dataset from Hugging Face...")
        dataset = cast(
            DatasetDict,
            load_dataset(
                "SimulaMet/Kvasir-VQA-x1",
                token=os.getenv("HF_TOKEN"),
            ),
        )
        dataset["train"].to_pandas().to_parquet(paths.KVASIR_VQA_TRAIN_PARQUET)
        dataset["test"].to_pandas().to_parquet(paths.KVASIR_VQA_TEST_PARQUET)
        print(f"Parquet files saved. Train: {len(dataset['train'])} rows, Test: {len(dataset['test'])} rows")
    else:
        print("Loading cached dataset for image download...")
        dataset = cast(
            DatasetDict,
            load_dataset(
                "SimulaMet/Kvasir-VQA-x1",
                token=os.getenv("HF_TOKEN"),
            ),
        )

    for split_name in ["train", "test"]:
        dataset[split_name] = dataset[split_name].cast_column("image", DatasetImage())

    print("Downloading unique images...")
    os.makedirs(paths.KVASIR_VQA_IMAGES, exist_ok=True)

    existing = set()
    if os.path.isdir(paths.KVASIR_VQA_IMAGES):
        existing = {f.replace(".jpg", "") for f in os.listdir(paths.KVASIR_VQA_IMAGES)}

    lookup = {}
    for split_name in ["train", "test"]:
        split = dataset[split_name]
        df = split.to_pandas()
        for img_id, group in df.groupby("img_id"):
            if img_id not in existing:
                lookup[img_id] = (split_name, int(group.index[0]))

    print(f"{len(existing)} already cached, {len(lookup)} to download")
    for img_id, (split_name, idx) in tqdm(lookup.items(), desc="Downloading images"):
        img = dataset[split_name][idx]["image"]
        img.save(os.path.join(paths.KVASIR_VQA_IMAGES, f"{img_id}.jpg"))
    print(f"Images downloaded to {paths.KVASIR_VQA_IMAGES}")


def clean_kvasir_vqa():
    if os.path.isfile(paths.KVASIR_VQA_DB):
        print("Kvasir-VQA DB already exists. Skipping.")
        return

    vqa_train = pd.read_parquet(paths.KVASIR_VQA_TRAIN_PARQUET)
    vqa_test = pd.read_parquet(paths.KVASIR_VQA_TEST_PARQUET)

    vqa_train["split"] = "train"
    vqa_test["split"] = "test"

    vqa_df = pd.concat([vqa_train, vqa_test], ignore_index=True)
    vqa_df = vqa_df.drop(columns=["image", "original", "image_path"], errors="ignore")

    os.makedirs(paths.PROCESSED_DIR, exist_ok=True)

    with optimized_sqlite_conn(paths.KVASIR_VQA_DB) as conn:
        conn.execute("DROP TABLE IF EXISTS qa_pairs")
        conn.execute("DROP TABLE IF EXISTS images")
        conn.execute("""
            CREATE TABLE images (
                img_id TEXT PRIMARY KEY,
                image_bytes BLOB NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE qa_pairs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                img_id TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                complexity TEXT,
                question_class TEXT,
                split TEXT NOT NULL,
                FOREIGN KEY (img_id) REFERENCES images(img_id)
            )
        """)

        unique_img_ids = vqa_df["img_id"].unique()
        insert_img = "INSERT INTO images (img_id, image_bytes) VALUES (?, ?)"
        for img_id in tqdm(unique_img_ids, desc="Processing VQA images"):
            img_path = os.path.join(paths.KVASIR_VQA_IMAGES, f"{img_id}.jpg")
            img = Image.open(img_path).convert("RGB")
            img_bytes = DataSerializer.pil_to_bytes(img)
            conn.execute(insert_img, (img_id, img_bytes))

        insert_qa = "INSERT INTO qa_pairs (img_id, question, answer, complexity, question_class, split) VALUES (?, ?, ?, ?, ?, ?)"
        for _, row in tqdm(vqa_df.iterrows(), desc="Inserting QA pairs", total=len(vqa_df)):
            conn.execute(
                insert_qa,
                (
                    row["img_id"],
                    row["question"],
                    row["answer"],
                    row.get("complexity"),
                    row.get("question_class"),
                    row["split"],
                ),
            )

    print(f"Created {paths.KVASIR_VQA_DB}: {len(unique_img_ids)} images, {len(vqa_df)} QA pairs")


def download_kvasir_instrument():
    import tarfile

    url = "https://datasets.simula.no/downloads/kvasir-instrument.zip"
    downloaded = _folder_has_files(paths.KVASIR_INSTRUMENT_IMAGES) and _folder_has_files(paths.KVASIR_INSTRUMENT_MASKS)

    os.makedirs(paths.DATA_DIR, exist_ok=True)

    if downloaded:
        print("Kvasir-Instrument dataset already downloaded. Skipping.")
        return

    print("Downloading Kvasir-Instrument dataset...")
    response = requests.get(url, verify=False)

    if response.status_code != 200:
        print(f"Failed to download Kvasir-Instrument. Status code: {response.status_code}")
        return

    print("Download complete. Extracting zip...")
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        z.extractall(paths.DATA_DIR)

    extracted = os.path.join(paths.DATA_DIR, "Kvasir-Instrument")
    if not os.path.isdir(extracted):
        candidates = [
            d
            for d in os.listdir(paths.DATA_DIR)
            if d.lower().startswith("kvasir")
            and "instrument" in d.lower()
            and d != os.path.basename(paths.KVASIR_INSTRUMENT_DIR)
        ]
        if candidates:
            extracted = os.path.join(paths.DATA_DIR, candidates[0])
        else:
            print("Could not locate extracted Kvasir-Instrument folder.")
            return

    if os.path.isdir(paths.KVASIR_INSTRUMENT_DIR):
        shutil.rmtree(paths.KVASIR_INSTRUMENT_DIR)
    shutil.move(extracted, paths.KVASIR_INSTRUMENT_DIR)

    for tar_name in ("images.tar.gz", "masks.tar.gz"):
        tar_path = os.path.join(paths.KVASIR_INSTRUMENT_DIR, tar_name)
        if os.path.isfile(tar_path):
            print(f"Extracting {tar_name}...")
            with tarfile.open(tar_path, "r:gz") as tar:
                tar.extractall(paths.KVASIR_INSTRUMENT_DIR)

    for sub in os.listdir(paths.KVASIR_INSTRUMENT_DIR):
        sub_path = os.path.join(paths.KVASIR_INSTRUMENT_DIR, sub)
        if os.path.isdir(sub_path) and sub.lower() in ("image", "original"):
            shutil.move(sub_path, paths.KVASIR_INSTRUMENT_IMAGES)
        elif os.path.isdir(sub_path) and sub.lower() in ("mask", "ground truth", "ground_truth"):
            shutil.move(sub_path, paths.KVASIR_INSTRUMENT_MASKS)

    os.makedirs(paths.KVASIR_INSTRUMENT_IMAGES, exist_ok=True)
    os.makedirs(paths.KVASIR_INSTRUMENT_MASKS, exist_ok=True)

    bboxes_src = None
    for f in os.listdir(paths.KVASIR_INSTRUMENT_DIR):
        if f.endswith(".json") and "bbox" in f.lower():
            bboxes_src = os.path.join(paths.KVASIR_INSTRUMENT_DIR, f)
            break
    if bboxes_src and bboxes_src != paths.KVASIR_INSTRUMENT_BBOXES:
        shutil.move(bboxes_src, paths.KVASIR_INSTRUMENT_BBOXES)

    os.makedirs(paths.KVASIR_INSTRUMENT_SPLITS, exist_ok=True)
    for f in os.listdir(paths.KVASIR_INSTRUMENT_DIR):
        f_lower = f.lower()
        src = os.path.join(paths.KVASIR_INSTRUMENT_DIR, f)
        if os.path.isfile(src) and f_lower.endswith(".txt"):
            if "train" in f_lower:
                shutil.move(src, paths.KVASIR_INSTRUMENT_TRAIN_SPLIT)
            elif "val" in f_lower or "test" in f_lower:
                shutil.move(src, paths.KVASIR_INSTRUMENT_VAL_SPLIT)

    print(f"Extraction complete! Files saved in '{paths.KVASIR_INSTRUMENT_DIR}'.")


def _build_instrument_splits():
    os.makedirs(paths.KVASIR_INSTRUMENT_SPLITS, exist_ok=True)

    if os.path.isfile(paths.KVASIR_INSTRUMENT_TRAIN_SPLIT) and os.path.isfile(paths.KVASIR_INSTRUMENT_VAL_SPLIT):
        print("Kvasir-Instrument splits already exist. Skipping.")
        return

    all_ids = sorted(
        os.path.splitext(f)[0]
        for f in os.listdir(paths.KVASIR_INSTRUMENT_IMAGES)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )

    train_file = None
    val_file = None
    for f in os.listdir(paths.KVASIR_INSTRUMENT_SPLITS):
        f_lower = f.lower()
        if "train" in f_lower and f_lower.endswith(".txt"):
            train_file = os.path.join(paths.KVASIR_INSTRUMENT_SPLITS, f)
        elif ("val" in f_lower or "test" in f_lower) and f_lower.endswith(".txt"):
            val_file = os.path.join(paths.KVASIR_INSTRUMENT_SPLITS, f)

    if train_file and val_file:
        if train_file != paths.KVASIR_INSTRUMENT_TRAIN_SPLIT:
            shutil.move(train_file, paths.KVASIR_INSTRUMENT_TRAIN_SPLIT)
        if val_file != paths.KVASIR_INSTRUMENT_VAL_SPLIT:
            shutil.move(val_file, paths.KVASIR_INSTRUMENT_VAL_SPLIT)
        print("Kvasir-Instrument official splits found and moved.")
        return

    print("No official splits found. Creating 80/20 random split...")
    import random

    random.seed(DEFAULT_SEED)
    shuffled = all_ids[:]
    random.shuffle(shuffled)
    split_idx = int(len(shuffled) * 0.8)
    train_ids = shuffled[:split_idx]
    val_ids = shuffled[split_idx:]

    with open(paths.KVASIR_INSTRUMENT_TRAIN_SPLIT, "w") as f:
        f.write("\n".join(train_ids) + "\n")
    with open(paths.KVASIR_INSTRUMENT_VAL_SPLIT, "w") as f:
        f.write("\n".join(val_ids) + "\n")
    print(f"Created split: {len(train_ids)} train, {len(val_ids)} val")


def clean_kvasir_instrument():
    if os.path.isfile(paths.KVASIR_INSTRUMENT_DB):
        print("Kvasir-Instrument DB already exists. Skipping.")
        return

    _build_instrument_splits()

    with open(paths.KVASIR_INSTRUMENT_TRAIN_SPLIT) as f:
        train_files = {line.strip() for line in f}
    with open(paths.KVASIR_INSTRUMENT_VAL_SPLIT) as f:
        val_files = {line.strip() for line in f}

    all_files = sorted(
        os.path.splitext(f)[0]
        for f in os.listdir(paths.KVASIR_INSTRUMENT_IMAGES)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )

    os.makedirs(paths.PROCESSED_DIR, exist_ok=True)

    vqa_lookup = {}
    vqa_hashes = {}
    if os.path.isfile(paths.KVASIR_VQA_DB):
        try:
            with optimized_sqlite_conn(paths.KVASIR_VQA_DB) as conn:
                rows = conn.execute("SELECT img_id, question, answer FROM qa_pairs").fetchall()
            for img_id, question, answer in rows:
                if img_id not in vqa_lookup:
                    vqa_lookup[img_id] = []
                vqa_lookup[img_id].append((question, answer))

            print("Building VQA image hashes for overlap matching...")
            for f in tqdm(os.listdir(paths.KVASIR_VQA_IMAGES), desc="Hashing VQA images"):
                if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                stem = os.path.splitext(f)[0]
                if stem in vqa_lookup:
                    h = imagehash.phash(Image.open(os.path.join(paths.KVASIR_VQA_IMAGES, f)).convert("RGB"))
                    vqa_hashes[stem] = h

            print(f"Loaded {len(vqa_lookup)} VQA image entries, {len(vqa_hashes)} hashes for overlap matching.")
        except Exception as e:
            print(f"Warning: Could not load VQA DB for overlap: {e}")

    with optimized_sqlite_conn(paths.KVASIR_INSTRUMENT_DB) as conn:
        conn.execute("DROP TABLE IF EXISTS seg_data")
        conn.execute("""
            CREATE TABLE seg_data (
                id TEXT PRIMARY KEY,
                image_bytes BLOB NOT NULL,
                mask_bytes BLOB NOT NULL,
                question TEXT,
                model_answer TEXT,
                split TEXT NOT NULL
            )
        """)

        insert = "INSERT INTO seg_data (id, image_bytes, mask_bytes, question, model_answer, split) VALUES (?, ?, ?, ?, ?, ?)"
        overlap_count = 0

        for img_id in tqdm(all_files, desc="Processing Instrument images"):
            split = "test"

            img_path = None
            for ext in (".jpg", ".jpeg", ".png"):
                candidate = os.path.join(paths.KVASIR_INSTRUMENT_IMAGES, img_id + ext)
                if os.path.isfile(candidate):
                    img_path = candidate
                    break
            if img_path is None:
                continue

            mask_path = None
            for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
                candidate = os.path.join(paths.KVASIR_INSTRUMENT_MASKS, img_id + ext)
                if os.path.isfile(candidate):
                    mask_path = candidate
                    break
            if mask_path is None:
                continue

            img = Image.open(img_path).convert("RGB")

            question = None
            model_answer = None
            if vqa_hashes:
                inst_hash = imagehash.phash(img)
                best_dist = 999
                best_id = None
                for vqa_id, vqa_h in vqa_hashes.items():
                    dist = inst_hash - vqa_h
                    if dist < best_dist:
                        best_dist = dist
                        best_id = vqa_id
                if best_id is not None and best_dist <= 5:
                    qa_pairs = vqa_lookup[best_id]
                    question = qa_pairs[0][0]
                    model_answer = qa_pairs[0][1]
                    overlap_count += 1

            img_bytes = DataSerializer.pil_to_bytes(img)
            mask_bytes = DataSerializer.process_mask(mask_path, size=INPUT_IMAGE_SIZE)

            conn.execute(insert, (img_id, img_bytes, mask_bytes, question, model_answer, split))

    print(f"Created {paths.KVASIR_INSTRUMENT_DB}: {len(all_files)} rows, {overlap_count} with VQA overlap")


def download_cvc_clinicdb():
    downloaded = _folder_has_files(paths.CVC_CLINICDB_IMAGES) and _folder_has_files(paths.CVC_CLINICDB_MASKS)

    if downloaded:
        print("CVC-ClinicDB dataset already downloaded. Skipping.")
        return

    tmp_dir = _unique_tmp_dir("cvc_clinicdb_")

    print("Downloading CVC-ClinicDB via Kaggle API...")
    kaggle_available = shutil.which("kaggle") is not None

    if not kaggle_available:
        venv_kaggle = os.path.join(os.path.dirname(sys.executable), "kaggle")
        if os.path.isfile(venv_kaggle):
            kaggle_available = True
            kaggle_cmd = venv_kaggle
        else:
            print("Error: 'kaggle' CLI not found. Install with: pip install kaggle")
            print("Also ensure ~/.kaggle/kaggle.json exists with your API credentials.")
            return
    else:
        kaggle_cmd = "kaggle"

    import subprocess

    result = subprocess.run(
        [kaggle_cmd, "datasets", "download", "-d", "balraj98/cvcclinicdb", "-p", tmp_dir, "--unzip"],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        print(f"Kaggle download failed: {result.stderr}")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return

    original_dir = None
    gt_dir = None

    for root, dirs, files_list in os.walk(tmp_dir):
        if "Original" in dirs and "Ground Truth" in dirs:
            original_dir = os.path.join(root, "Original")
            gt_dir = os.path.join(root, "Ground Truth")
            break

    if original_dir is None or gt_dir is None:
        print("Error: Could not locate CVC-ClinicDB folder structure (Original/ and Ground Truth/).")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return

    os.makedirs(paths.CVC_CLINICDB_IMAGES, exist_ok=True)
    os.makedirs(paths.CVC_CLINICDB_MASKS, exist_ok=True)

    print("Converting images from TIFF to JPEG...")
    for f in tqdm(sorted(os.listdir(original_dir)), desc="Images"):
        src = os.path.join(original_dir, f)
        if not os.path.isfile(src):
            continue
        stem = os.path.splitext(f)[0]
        ext_lower = f.lower()
        if ext_lower.endswith((".tif", ".tiff")):
            arr = cv2.imread(src, cv2.IMREAD_UNCHANGED)
            if arr is None:
                print(f"Warning: could not read {src}, skipping.")
                continue
            if arr.ndim == 2:
                img = Image.fromarray(arr)
            else:
                img = Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
            img.convert("RGB").save(os.path.join(paths.CVC_CLINICDB_IMAGES, f"{stem}.jpg"), "JPEG")
        elif ext_lower.endswith((".jpg", ".jpeg", ".png")):
            shutil.copy2(src, paths.CVC_CLINICDB_IMAGES)

    print("Converting masks...")
    for f in tqdm(sorted(os.listdir(gt_dir)), desc="Masks"):
        src = os.path.join(gt_dir, f)
        if not os.path.isfile(src):
            continue
        stem = os.path.splitext(f)[0]
        ext_lower = f.lower()
        if ext_lower.endswith((".tif", ".tiff")):
            arr = cv2.imread(src, cv2.IMREAD_UNCHANGED)
            if arr is None:
                print(f"Warning: could not read {src}, skipping.")
                continue
            if arr.ndim == 2:
                mask = Image.fromarray(arr)
            else:
                mask = Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
            mask.convert("L").save(os.path.join(paths.CVC_CLINICDB_MASKS, f"{stem}.png"), "PNG")
        elif ext_lower.endswith((".jpg", ".jpeg", ".png")):
            shutil.copy2(src, paths.CVC_CLINICDB_MASKS)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"CVC-ClinicDB saved to '{paths.CVC_CLINICDB_DIR}'.")


def clean_cvc_clinicdb():
    if os.path.isfile(paths.CVC_CLINICDB_DB):
        print("CVC-ClinicDB DB already exists. Skipping.")
        return

    all_files = sorted(
        os.path.splitext(f)[0]
        for f in os.listdir(paths.CVC_CLINICDB_IMAGES)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff"))
    )

    os.makedirs(paths.PROCESSED_DIR, exist_ok=True)

    with optimized_sqlite_conn(paths.CVC_CLINICDB_DB) as conn:
        conn.execute("DROP TABLE IF EXISTS seg_data")
        conn.execute("""
            CREATE TABLE seg_data (
                id TEXT PRIMARY KEY,
                image_bytes BLOB NOT NULL,
                mask_bytes BLOB NOT NULL,
                split TEXT NOT NULL
            )
        """)

        insert = "INSERT INTO seg_data (id, image_bytes, mask_bytes, split) VALUES (?, ?, ?, ?)"

        for img_id in tqdm(all_files, desc="Processing CVC-ClinicDB images"):
            img_path = None
            for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
                candidate = os.path.join(paths.CVC_CLINICDB_IMAGES, img_id + ext)
                if os.path.isfile(candidate):
                    img_path = candidate
                    break
            if img_path is None:
                continue

            mask_path = None
            for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
                candidate = os.path.join(paths.CVC_CLINICDB_MASKS, img_id + ext)
                if os.path.isfile(candidate):
                    mask_path = candidate
                    break
            if mask_path is None:
                continue

            img = Image.open(img_path).convert("RGB")
            img_bytes = DataSerializer.pil_to_bytes(img)
            mask_bytes = DataSerializer.process_mask(mask_path, size=INPUT_IMAGE_SIZE)

            conn.execute(insert, (img_id, img_bytes, mask_bytes, "test"))

    print(f"Created {paths.CVC_CLINICDB_DB}: {len(all_files)} rows")


def _download_kaggle_polyp_dataset(slug, target_dir):
    downloaded = _folder_has_files(os.path.join(target_dir, "images")) and _folder_has_files(
        os.path.join(target_dir, "masks")
    )

    if downloaded:
        print(f"{slug} already downloaded. Skipping.")
        return True

    tmp_dir = _unique_tmp_dir(f"kaggle_{slug.replace('/', '_')}_")

    kaggle_available = shutil.which("kaggle") is not None

    if not kaggle_available:
        venv_kaggle = os.path.join(os.path.dirname(sys.executable), "kaggle")
        if os.path.isfile(venv_kaggle):
            kaggle_available = True
            kaggle_cmd = venv_kaggle
        else:
            print("Error: 'kaggle' CLI not found. Install with: pip install kaggle")
            print("Also ensure ~/.kaggle/kaggle.json exists with your API credentials.")
            return False
    else:
        kaggle_cmd = "kaggle"

    import subprocess

    print(f"Downloading {slug} via Kaggle API...")
    result = subprocess.run(
        [kaggle_cmd, "datasets", "download", "-d", slug, "-p", tmp_dir, "--unzip"],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        print(f"Kaggle download failed for {slug}: {result.stderr}")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return False

    img_dir = None
    mask_dir = None

    for root, dirs, files_list in os.walk(tmp_dir):
        lower_dirs = [d.lower() for d in dirs]
        if "images" in lower_dirs and "masks" in lower_dirs:
            img_dir = os.path.join(root, dirs[lower_dirs.index("images")])
            mask_dir = os.path.join(root, dirs[lower_dirs.index("masks")])
            break

    if img_dir is None or mask_dir is None:
        print(f"Warning: Could not find images/ and masks/ dirs in {slug} zip. Trying root...")
        for root, dirs, files_list in os.walk(tmp_dir):
            if files_list:
                for d in dirs:
                    if "image" in d.lower():
                        img_dir = os.path.join(root, d)
                    elif "mask" in d.lower() or "ground" in d.lower():
                        mask_dir = os.path.join(root, d)
                if img_dir and mask_dir:
                    break

    if img_dir is None or mask_dir is None:
        print(f"Error: Could not locate images and masks in {slug} zip.")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return False

    os.makedirs(os.path.join(target_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(target_dir, "masks"), exist_ok=True)

    for f in tqdm(sorted(os.listdir(img_dir)), desc=f"{slug} images"):
        src = os.path.join(img_dir, f)
        if not os.path.isfile(src):
            continue
        stem = os.path.splitext(f)[0]
        ext_lower = f.lower()
        if ext_lower.endswith((".tif", ".tiff")):
            arr = cv2.imread(src, cv2.IMREAD_UNCHANGED)
            if arr is None:
                continue
            if arr.ndim == 2:
                img = Image.fromarray(arr)
            else:
                img = Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
            img.convert("RGB").save(os.path.join(target_dir, "images", f"{stem}.jpg"), "JPEG")
        elif ext_lower.endswith((".jpg", ".jpeg", ".png")):
            shutil.copy2(src, os.path.join(target_dir, "images"))

    for f in tqdm(sorted(os.listdir(mask_dir)), desc=f"{slug} masks"):
        src = os.path.join(mask_dir, f)
        if not os.path.isfile(src):
            continue
        stem = os.path.splitext(f)[0]
        ext_lower = f.lower()
        if ext_lower.endswith((".tif", ".tiff")):
            arr = cv2.imread(src, cv2.IMREAD_UNCHANGED)
            if arr is None:
                continue
            if arr.ndim == 2:
                mask = Image.fromarray(arr)
            else:
                mask = Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
            mask.convert("L").save(os.path.join(target_dir, "masks", f"{stem}.png"), "PNG")
        elif ext_lower.endswith((".jpg", ".jpeg", ".png")):
            shutil.copy2(src, os.path.join(target_dir, "masks"))

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"{slug} saved to '{target_dir}'.")
    return True


def _clean_kaggle_polyp_db(db_path, images_dir, masks_dir, ds_name):
    if os.path.isfile(db_path):
        print(f"{ds_name} DB already exists. Skipping.")
        return

    all_files = sorted(
        os.path.splitext(f)[0]
        for f in os.listdir(images_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff"))
    )

    os.makedirs(paths.PROCESSED_DIR, exist_ok=True)

    with optimized_sqlite_conn(db_path) as conn:
        conn.execute("DROP TABLE IF EXISTS seg_data")
        conn.execute("""
            CREATE TABLE seg_data (
                id TEXT PRIMARY KEY,
                image_bytes BLOB NOT NULL,
                mask_bytes BLOB NOT NULL,
                split TEXT NOT NULL
            )
        """)

        insert = "INSERT INTO seg_data (id, image_bytes, mask_bytes, split) VALUES (?, ?, ?, ?)"

        for img_id in tqdm(all_files, desc=f"Processing {ds_name} images"):
            img_path = None
            for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
                candidate = os.path.join(images_dir, img_id + ext)
                if os.path.isfile(candidate):
                    img_path = candidate
                    break
            if img_path is None:
                continue

            mask_path = None
            for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
                candidate = os.path.join(masks_dir, img_id + ext)
                if os.path.isfile(candidate):
                    mask_path = candidate
                    break
            if mask_path is None:
                continue

            img = Image.open(img_path).convert("RGB")
            img_bytes = DataSerializer.pil_to_bytes(img)
            mask_bytes = DataSerializer.process_mask(mask_path, size=INPUT_IMAGE_SIZE)

            conn.execute(insert, (img_id, img_bytes, mask_bytes, "test"))

    print(f"Created {db_path}: {len(all_files)} rows")


def download_cvc_colondb():
    _download_kaggle_polyp_dataset("nguyenvoquocduong/cvc-colondb", paths.CVC_COLONDB_DIR)


def clean_cvc_colondb():
    _clean_kaggle_polyp_db(paths.CVC_COLONDB_DB, paths.CVC_COLONDB_IMAGES, paths.CVC_COLONDB_MASKS, "CVC-ColonDB")


def download_etis_larib():
    _download_kaggle_polyp_dataset("nguyenvoquocduong/etis-laribpolypdb", paths.ETIS_LARIB_DIR)


def clean_etis_larib():
    _clean_kaggle_polyp_db(paths.ETIS_LARIB_DB, paths.ETIS_LARIB_IMAGES, paths.ETIS_LARIB_MASKS, "ETIS-Larib")


def download_cvc_300():
    _download_kaggle_polyp_dataset("nourabentaher/cvc-300", paths.CVC_300_DIR)


def clean_cvc_300():
    _clean_kaggle_polyp_db(paths.CVC_300_DB, paths.CVC_300_IMAGES, paths.CVC_300_MASKS, "CVC-300")


_DATASET_ACTIONS = {
    "kvasir_vqa": (download_kvasir_vqa, clean_kvasir_vqa),
    "kvasir_seg": (download_kvasir_seg, clean_kvasir_seg),
    "kvasir_instrument": (download_kvasir_instrument, clean_kvasir_instrument),
    "cvc_clinicdb": (download_cvc_clinicdb, clean_cvc_clinicdb),
    "cvc_colondb": (download_cvc_colondb, clean_cvc_colondb),
    "etis_larib": (download_etis_larib, clean_etis_larib),
    "cvc_300": (download_cvc_300, clean_cvc_300),
}


def prepare() -> None:
    """Build the KvasirVQA DB first so Kvasir-Instrument overlap is deterministic."""
    if os.path.isfile(paths.KVASIR_VQA_DB):
        print("Kvasir-VQA DB already exists. Skipping preparation.")
        return
    download_kvasir_vqa()
    clean_kvasir_vqa()


def run_unit(dataset: str) -> None:
    try:
        download, clean = _DATASET_ACTIONS[dataset]
    except KeyError:
        raise SystemExit(
            f"unknown dataset {dataset!r}; expected one of {sorted(_DATASET_ACTIONS)}"
        )
    if dataset == "kvasir_vqa" and os.path.isfile(paths.KVASIR_VQA_DB):
        print("Kvasir-VQA DB already exists. Skipping.")
        return
    download()
    clean()


def run_full() -> None:
    for dataset in DOWNLOAD_DATASETS:
        run_unit(dataset)


if __name__ == "__main__":
    sharded_main(STAGES["02"], run_unit=run_unit, run_full=run_full, prepare=prepare)
