"""Text metrics: BLEU, ROUGE-L and BERTScore."""

import warnings

import evaluate
import numpy as np
import pandas as pd

from evaluation.spatial import compute_spatial_metrics
from observability.logging import get_logger

logger = get_logger(__name__)


class MetricsCalculator:
    """Wrap the ``evaluate`` implementations of BLEU, ROUGE-L and BERTScore."""

    def __init__(self, include_bertscore=True):
        self._bleu = None
        self._rouge = None
        self._bertscore = None
        for attr, name in (("_bleu", "bleu"), ("_rouge", "rouge"), ("_bertscore", "bertscore")):
            if name == "bertscore" and not include_bertscore:
                continue
            try:
                setattr(self, attr, evaluate.load(name))
            except Exception as e:
                logger.warning("Could not load text metric %r: %s", name, e)

    def compute_row_level(
        self,
        df,
        id_col="id",
        pred_col="prediction",
        ref_col="reference",
        heatmap_col="heatmap",
        mask_col="mask",
        skip_text=False,
        skip_spatial=False,
    ):
        """One row of metrics per input row."""
        rows = []
        bert_scores = None
        rouge_scores = None

        if not skip_text:
            preds = df[pred_col].tolist()
            refs = df[ref_col].tolist()

            bert_scores = [0.0] * len(preds)
            if self._bertscore is not None:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    bert_scores = self._bertscore.compute(predictions=preds, references=refs, lang="en").get(
                        "f1", bert_scores
                    )

            if self._rouge is not None:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    rouge_scores = self._rouge.compute(
                        predictions=preds, references=refs, use_aggregator=False
                    )["rougeL"]

        for position, (_, row) in enumerate(df.iterrows()):
            entry = {id_col: row[id_col]}

            if not skip_text:
                pred, ref = str(row[pred_col]), str(row[ref_col])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    entry["BLEU"] = (
                        self._bleu.compute(predictions=[pred], references=[[ref]])["bleu"]
                        if self._bleu is not None
                        else 0.0
                    )
                entry["ROUGE-L"] = rouge_scores[position] if rouge_scores is not None else 0.0
                entry["BERTScore_F1"] = bert_scores[position] if bert_scores is not None else 0.0

            if not skip_spatial:
                entry.update(compute_spatial_metrics(row[heatmap_col], row[mask_col]))

            rows.append(entry)

        return pd.DataFrame(rows)

    def compute_text_corpus_metrics(self, df, pred_col="prediction", ref_col="reference", metrics=None):
        """Compute selected text metrics over the whole corpus."""
        preds = df[pred_col].astype(str).tolist()
        refs = df[ref_col].astype(str).tolist()
        if not preds:
            return {}

        out = {}
        want = {"BLEU", "ROUGE-L", "BERTScore"} if metrics is None else set(metrics)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self._bleu is not None and "BLEU" in want:
                out["BLEU_Corpus"] = self._bleu.compute(predictions=preds, references=[[r] for r in refs]).get(
                    "bleu", 0.0
                )
            if self._rouge is not None and "ROUGE-L" in want:
                out["ROUGE-L_Corpus"] = self._rouge.compute(predictions=preds, references=refs).get("rougeL", 0.0)
            if self._bertscore is not None and "BERTScore" in want:
                f1 = self._bertscore.compute(predictions=preds, references=refs, lang="en").get("f1", [0.0])
                out["BERTScore_F1_Mean"] = float(np.mean(f1))
        return out
