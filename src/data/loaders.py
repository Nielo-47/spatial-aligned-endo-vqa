import random
import sqlite3
import io
import copy
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from config import paths, INPUT_IMAGE_SIZE, SPLIT_SEED
from observability.logging import configure_logging, get_logger

logger = get_logger(__name__)


class BaseDataset(Dataset):
    def __init__(
        self,
        csv_path="",
        db_path=None,
        query=None,
        query_params=None,
        sample_size=None,
        split="train",
        random_state=SPLIT_SEED,
    ):
        if db_path is not None:
            conn = sqlite3.connect(db_path)
            self.data = pd.read_sql_query(query, conn, params=query_params)
            conn.close()
        else:
            self.data = pd.read_csv(csv_path)
            self.data = self.data[self.data["split"] == split].reset_index(drop=True)

        if sample_size is not None and sample_size < len(self.data):
            self.data = self.data.sample(n=sample_size, random_state=random_state).reset_index(drop=True)

        self.mask_transform = transforms.ToTensor()

    def resize_images_and_masks(
        self, image: Image.Image, mask: Image.Image | None, size=INPUT_IMAGE_SIZE
    ) -> tuple[Image.Image, Image.Image | None]:
        image.thumbnail((size, size), Image.Resampling.LANCZOS)
        if mask is not None:
            mask.thumbnail((size, size), Image.Resampling.NEAREST)

        return image, mask

    def binarize_mask(self, mask_img, threshold=0.5):
        mask_tensor = self.mask_transform(mask_img).squeeze(0)
        return (mask_tensor > threshold).float()

    def _build_raw_inputs(self, image: Image.Image, text: str):
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": text},
                ],
            }
        ]

    def _load_item(self, idx):
        row = self.data.iloc[idx]
        image = Image.open(io.BytesIO(row["image_bytes"])).convert("RGB")
        mask_img = Image.open(io.BytesIO(row["mask_bytes"])).convert("L")
        mask_tensor = self.mask_transform(mask_img).squeeze(0).float()

        return {
            "raw_inputs": self._build_raw_inputs(image, row["question"]),
            "mask": mask_tensor,
            "metadata": {"question": row["question"], "reference": row["model_answer"]},
        }

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        raise NotImplementedError("Subclasses should implement this method.")


class JointDataset(BaseDataset):
    def __init__(self, db_path=None, split="train", sample_size=None, random_state=SPLIT_SEED):
        if split == "full":
            query = "SELECT * FROM joint_data"
            query_params = None
        else:
            query = "SELECT * FROM joint_data WHERE split = ?"
            query_params = (split,)

        super().__init__(
            db_path=db_path or paths.JOINT_DB,
            query=query,
            query_params=query_params,
            sample_size=sample_size,
            random_state=random_state,
        )

    def __getitem__(self, idx):
        return self._load_item(idx)


class KvasirSEG(BaseDataset):
    def __init__(self, db_path=None, split="train", sample_size=None, random_state=SPLIT_SEED):
        super().__init__(
            db_path=db_path or paths.KVASIR_SEG_DB,
            query="SELECT * FROM seg_data WHERE split = ?",
            query_params=(split,),
            sample_size=sample_size,
            random_state=random_state,
        )
        self.data["question"] = "Describe the abnormal areas in the image and where they are located."
        self.data["model_answer"] = "[No text ground truth available for Kvasir-SEG]"

    def __getitem__(self, idx):
        return self._load_item(idx)


class KvasirInstrument(BaseDataset):
    def __init__(self, db_path=None, split="test", sample_size=None, random_state=SPLIT_SEED):
        super().__init__(
            db_path=db_path or paths.KVASIR_INSTRUMENT_DB,
            query="SELECT * FROM seg_data WHERE split = ?",
            query_params=(split,),
            sample_size=sample_size,
            random_state=random_state,
        )
        self.data["question"] = self.data["question"].fillna("Describe the instrument in the image and its position.")
        self.data["model_answer"] = self.data["model_answer"].fillna("[No text ground truth available]")

    def __getitem__(self, idx):
        return self._load_item(idx)


class CVCClinicDB(BaseDataset):
    def __init__(self, db_path=None, split="test", sample_size=None, random_state=SPLIT_SEED):
        super().__init__(
            db_path=db_path or paths.CVC_CLINICDB_DB,
            query="SELECT * FROM seg_data WHERE split = ?",
            query_params=(split,),
            sample_size=sample_size,
            random_state=random_state,
        )
        self.data["question"] = "Describe the polyp in the image and its location."
        self.data["model_answer"] = "[No text ground truth available for CVC-ClinicDB]"

    def __getitem__(self, idx):
        return self._load_item(idx)


class CVCColonDB(BaseDataset):
    def __init__(self, db_path=None, split="test", sample_size=None, random_state=SPLIT_SEED):
        super().__init__(
            db_path=db_path or paths.CVC_COLONDB_DB,
            query="SELECT * FROM seg_data WHERE split = ?",
            query_params=(split,),
            sample_size=sample_size,
            random_state=random_state,
        )
        self.data["question"] = "Describe the polyp in the image and its location."
        self.data["model_answer"] = "[No text ground truth available for CVC-ColonDB]"

    def __getitem__(self, idx):
        return self._load_item(idx)


class ETISLarib(BaseDataset):
    def __init__(self, db_path=None, split="test", sample_size=None, random_state=SPLIT_SEED):
        super().__init__(
            db_path=db_path or paths.ETIS_LARIB_DB,
            query="SELECT * FROM seg_data WHERE split = ?",
            query_params=(split,),
            sample_size=sample_size,
            random_state=random_state,
        )
        self.data["question"] = "Describe the polyp in the image, including its size and visibility."
        self.data["model_answer"] = "[No text ground truth available for ETIS-Larib]"

    def __getitem__(self, idx):
        return self._load_item(idx)


class CVC300(BaseDataset):
    def __init__(self, db_path=None, split="test", sample_size=None, random_state=SPLIT_SEED):
        super().__init__(
            db_path=db_path or paths.CVC_300_DB,
            query="SELECT * FROM seg_data WHERE split = ?",
            query_params=(split,),
            sample_size=sample_size,
            random_state=random_state,
        )
        self.data["question"] = "Describe the polyp in the image and its location."
        self.data["model_answer"] = "[No text ground truth available for CVC-300]"

    def __getitem__(self, idx):
        return self._load_item(idx)


class KvasirVQA(BaseDataset):
    def __init__(self, db_path=None, split="train", sample_size=None, random_state=SPLIT_SEED):
        super().__init__(
            db_path=db_path or paths.KVASIR_VQA_DB,
            query="""SELECT q.*, i.image_bytes
                     FROM qa_pairs q
                     JOIN images i ON i.img_id = q.img_id
                     WHERE q.split = ?""",
            query_params=(split,),
            sample_size=sample_size,
            random_state=random_state,
        )

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        image = Image.open(io.BytesIO(row["image_bytes"])).convert("RGB")
        return {
            "raw_inputs": self._build_raw_inputs(image, row["question"]),
            "metadata": {"question": row["question"], "reference": row["answer"]},
        }


class TuningDataset(JointDataset):
    def __init__(self, processor, db_path=None, split="train", sample_size=None, random_state=SPLIT_SEED, max_dim=512):
        super().__init__(db_path=db_path, split=split, sample_size=sample_size, random_state=random_state)
        self.processor = processor
        self.max_dim = max_dim

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        image = Image.open(io.BytesIO(row["image_bytes"])).convert("RGB")
        mask_img = Image.open(io.BytesIO(row["mask_bytes"])).convert("L")

        image.thumbnail((self.max_dim, self.max_dim), Image.Resampling.LANCZOS)
        mask_img.thumbnail((self.max_dim, self.max_dim), Image.Resampling.NEAREST)

        mask_tensor = self.mask_transform(mask_img).squeeze(0).float()
        mask_tensor = (mask_tensor > 0.5).float()

        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": image}, {"type": "text", "text": row["question"]}],
            },
            {"role": "assistant", "content": [{"type": "text", "text": row["model_answer"]}]},
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt")
        inputs = {k: v.squeeze(0) if v.dim() > 0 else v for k, v in inputs.items()}

        labels = inputs["input_ids"].clone()
        im_start_id = self.processor.tokenizer.convert_tokens_to_ids("<|im_start|>")
        assistant_starts = (inputs["input_ids"] == im_start_id).nonzero(as_tuple=True)[0]
        assistant_start_idx = assistant_starts[-1].item() + 3
        labels[:assistant_start_idx] = -100

        return {"inputs": inputs, "labels": labels, "mask": mask_tensor}


def train_val_split(split="train", val_fraction=0.2, seed=SPLIT_SEED):
    """Deterministically partition a dataset's ids into train/val subsets.

    The train split (default the 880 images of JointDataset) is shuffled with a
    fixed seed and split 80/20 by default, yielding disjoint ``(train_ids,
    val_ids)`` set objects. This provides a held-out validation subset for
    hyperparameter selection so the true test set is never used for tuning.

    Returns
    -------
    tuple[set[str], set[str]]
        (train_ids, val_ids)
    """
    ds = JointDataset(split=split)
    ids = sorted(ds.data["id"].astype(str).tolist())
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_val = int(round(val_fraction * len(ids)))
    val_ids = set(ids[:n_val])
    train_ids = set(ids[n_val:])
    return train_ids, val_ids


def filter_dataset(dataset, id_set):
    """Return a copy of ``dataset`` restricted to rows whose ``id`` is in ``id_set``.

    Works for datasets whose ``.data`` carries the object's image id (e.g.
    ``JointDataset``/``TuningDataset``). Operates on a copy so the original
    dataset instance is left unchanged.
    """
    filtered = dataset.data[dataset.data["id"].astype(str).isin(id_set)].reset_index(drop=True)
    new = copy.copy(dataset)
    new.data = filtered
    return new


def filter_kvasir_seg_by_images(dataset, image_bytes_set):
    """Restrict a ``KvasirSEG`` dataset to rows whose ``image_bytes`` match the set.

    ``KvasirSEG`` exposes a numeric row ``id`` rather than the image id, so it is
    filtered by matching the stored image bytes to the validation subset built on
    ``JointDataset`` (whose images are byte-identical to Kvasir-SEG's).
    """
    filtered = dataset.data[dataset.data["image_bytes"].isin(image_bytes_set)].reset_index(drop=True)
    new = copy.copy(dataset)
    new.data = filtered
    return new


def val_image_bytes(ids, split="train"):
    """Return the set of ``image_bytes`` corresponding to the given validation ids."""
    ds = JointDataset(split=split)
    return set(ds.data[ds.data["id"].astype(str).isin(ids)]["image_bytes"].tolist())


def kfold_splits(split="train", n_folds=5, seed=SPLIT_SEED):
    """Stratified k-fold cross-validation over a dataset's image ids.

    The train split (default the 880 images of JointDataset) is partitioned into
    ``n_folds`` disjoint folds, stratified on a binary ``multi_polyp`` target
    (``n_polyps > 1``). Multi-polyp images are the documented grounding failure
    driver, so each fold receives a representative mix of these harder cases.

    The folds are deterministic (fixed ``seed``) and shared by every tuning
    stage, so hyperparameter, R-count, and final selections are consistent.

    Returns
    -------
    list[tuple[set[str], set[str]]]
        A list of ``(train_ids, val_ids)`` pairs, one per fold, each pair
        disjoint and jointly covering all ``split`` images.
    """
    from sklearn.model_selection import StratifiedKFold

    ds = JointDataset(split=split)
    df = ds.data
    ids = df["id"].astype(str).tolist()
    strat = (df["n_polyps"] > 1).astype(int).tolist()

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = []
    for _, val_idx in skf.split(ids, strat):
        val_str = set(ids[i] for i in val_idx)
        train_str = set(ids) - val_str
        folds.append((set(train_str), set(val_str)))
    return folds


if __name__ == "__main__":
    configure_logging()
    errors = []
    classes = [
        ("JointDataset", JointDataset, {"split": "train", "sample_size": 1}),
        ("KvasirSEG", KvasirSEG, {"split": "train", "sample_size": 1}),
        ("KvasirInstrument", KvasirInstrument, {"split": "val", "sample_size": 1}),
        ("CVCClinicDB", CVCClinicDB, {"split": "test", "sample_size": 1}),
        ("CVCColonDB", CVCColonDB, {"split": "test", "sample_size": 1}),
        ("ETISLarib", ETISLarib, {"split": "test", "sample_size": 1}),
        ("CVC300", CVC300, {"split": "test", "sample_size": 1}),
        ("KvasirVQA", KvasirVQA, {"split": "train", "sample_size": 1}),
    ]

    for name, cls, kwargs in classes:
        try:
            instance = cls(**kwargs)
            length = len(instance)
            if length == 0:
                errors.append(f"[{name}] Empty dataset after instantiation")
                continue
            item = instance[0]
            if not isinstance(item, dict):
                errors.append(f"[{name}] __getitem__ returned {type(item).__name__}, expected dict")
                continue
            if "raw_inputs" not in item:
                errors.append(f"[{name}] __getitem__ missing 'raw_inputs' key")
        except Exception as e:
            errors.append(f"[{name}] {type(e).__name__}: {e}")

    if errors:
        for e in errors:
            logger.error("Dataset validation failed: %s", e)
        logger.error("Dataset validation FAILED.")
    else:
        logger.info("Dataset validation PASSED.")
