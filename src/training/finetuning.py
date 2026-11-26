import os
import time

from peft import PeftModel
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from torch.optim import AdamW
from tqdm import tqdm
from observability import Diagnostics, TrainingCounters
from observability.logging import get_logger
from training.loss import loss_fn, text_only_loss_fn
from config import DEFAULT_EPOCHS, DEFAULT_GRAD_ACCUM, paths
from utils import diagnostics_path

logger = get_logger(__name__)


def adapter_exists(adapter_dir: str) -> bool:
    """True when an epoch directory holds a trained LoRA adapter."""
    return os.path.exists(os.path.join(adapter_dir, "adapter_model.safetensors"))


class FineTuner:
    def __init__(
        self,
        base_model: Qwen2_5_VLForConditionalGeneration,
        processor: AutoProcessor,
        adapter_path: str,
        version_name="main",
        learning_rate: float = 2e-5,
        seg_weight=1.0,
        recall_weight=0.5,
        top_r: int | None = None,
        use_spatial_loss: bool = True,
        log_step_losses: bool = False,
        max_grad_norm: float = 1.0,
        diag_path: str | None = None,
        diag_tags: dict | None = None,
        fold: int | None = None,
    ):
        self.model = self._prepare_model_for_training(base_model, adapter_path)
        self.processor = processor

        self.optimizer = self._get_optimizer(learning_rate)

        self.seg_weight = seg_weight
        self.recall_weight = recall_weight
        self.fold = fold
        self.top_r = top_r
        self._loss_fn = loss_fn if use_spatial_loss else text_only_loss_fn
        self.max_grad_norm = max_grad_norm
        self.epochs = DEFAULT_EPOCHS
        self.gradient_accumulation_steps = DEFAULT_GRAD_ACCUM

        self.version_name = version_name

        self.log_step_losses = log_step_losses
        self.epoch_times = []

        self._telemetry = TrainingCounters()
        self._log = Diagnostics(diag_path or diagnostics_path(version_name), diag_tags)
        self._optim_steps = 0
        if self._log.enabled:
            self._log.config(
                seg_weight=self.seg_weight,
                recall_weight=self.recall_weight,
                max_grad_norm=self.max_grad_norm,
                lr=learning_rate,
                top_r=top_r,
            )

    def _get_optimizer(self, learning_rate):
        lora_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = AdamW(lora_params, lr=learning_rate)
        return optimizer

    def _prepare_model_for_training(self, base_model, adapter_path):
        base_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )

        model = PeftModel.from_pretrained(
            base_model,
            adapter_path,
            local_files_only=True,
            is_trainable=True,
        )

        for name, param in model.named_parameters():
            if "visual" in name:
                param.requires_grad = False

        model.train()

        return model

    def diagnostics_summary(self) -> dict:
        """Run identity plus telemetry counters, consumed by callers."""
        return {
            "seg_weight": self.seg_weight,
            "recall_weight": self.recall_weight,
            "fold": self.fold,
            **self._telemetry.summary(self.max_grad_norm, self._optim_steps),
        }

    @staticmethod
    def latest_checkpoint(version_name: str) -> str | None:
        """Return the newest saved epoch directory for a training version."""
        base_dir = os.path.join(paths.FINETUNED_DIR, version_name)
        if not os.path.isdir(base_dir):
            return None

        checkpoints = []
        for name in os.listdir(base_dir):
            if not name.startswith("epoch_") or not name[6:].isdigit():
                continue
            checkpoint = os.path.join(base_dir, name)
            if adapter_exists(checkpoint):
                checkpoints.append((int(name[6:]), checkpoint))
        return max(checkpoints, default=(0, None))[1]

    def train(
        self,
        epochs=DEFAULT_EPOCHS,
        dataloader=None,
        gradient_accumulation_steps=DEFAULT_GRAD_ACCUM,
    ):
        """Main training orchestrator."""
        self.epochs = epochs
        self.gradient_accumulation_steps = gradient_accumulation_steps
        train_start = time.perf_counter()
        total_loss = float("nan")
        for epoch in range(epochs):
            avg_metrics = self._train_epoch(epoch, dataloader, gradient_accumulation_steps)
            total_loss = avg_metrics["total"]
            self._log_and_save(epoch, avg_metrics)
        total_train_time_s = time.perf_counter() - train_start
        summary = self.diagnostics_summary()
        summary["total_loss"] = total_loss
        self._log.final(
            epochs=epochs,
            completed=True,
            gradient_accumulation_steps=gradient_accumulation_steps,
            total_train_time_s=total_train_time_s,
            epoch_times_s=list(self.epoch_times),
            **summary,
        )
        self._log.close()
        return summary

    def _train_epoch(self, epoch, dataloader, gradient_accumulation_steps):
        """Handles the logic for a single epoch."""
        epoch_start = time.perf_counter()
        metrics = {"total": 0, "vqa": 0, "seg": 0, "prec": 0, "rec": 0}
        self.optimizer.zero_grad()
        e_epoch = epoch + 1

        snap = self._telemetry.counters()

        for step, batch in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}")):
            batch_losses = self._process_batch(batch, gradient_accumulation_steps, e_epoch, step)

            # Accumulate metrics
            for key in metrics:
                metrics[key] += batch_losses[key]

            if self.log_step_losses:
                self._log.step_metrics(
                    e_epoch,
                    step,
                    total_loss=batch_losses["total"],
                    vqa_loss=batch_losses["vqa"],
                    seg_loss=batch_losses["seg"],
                    precision=batch_losses["prec"],
                    recall=batch_losses["rec"],
                )

            # Optimizer step
            if (step + 1) % gradient_accumulation_steps == 0:
                self._step_optimizer(e_epoch, step)

        # Handle remainder batch updates
        if len(dataloader) % gradient_accumulation_steps != 0:
            self._step_optimizer(e_epoch, len(dataloader) - 1)

        self.epoch_times.append(time.perf_counter() - epoch_start)

        # Per-epoch diagnostic aggregate (deltas within this epoch).
        pre_norms = self._telemetry.drain_pre_norms()
        delta = self._telemetry.counters(sub=snap)
        average_metrics = {key: value / len(dataloader) for key, value in metrics.items()}
        self._log.epoch_aggregate(
            e_epoch,
            total_loss=average_metrics["total"],
            vqa_loss=average_metrics["vqa"],
            seg_loss=average_metrics["seg"],
            precision=average_metrics["prec"],
            recall=average_metrics["rec"],
            optim_steps=len(pre_norms),
            clipped_steps=delta["clipped_steps"],
            skipped_steps=delta["skipped_steps"],
            nonfinite_loss_steps=delta["nonfinite_loss_steps"],
            degen_mask_steps=delta["degen_mask_steps"],
            clipped_fraction=f"{delta['clipped_steps'] / max(len(pre_norms), 1):.4f}",
            max_finite_grad_norm=f"{max(pre_norms):.4f}" if pre_norms else "0.0000",
            grad_norm_p90=f"{sorted(pre_norms)[int(len(pre_norms) * 0.9)]:.4f}" if pre_norms else "0.0000",
        )

        # Average out the metrics for the epoch
        return average_metrics

    def _process_batch(self, batch, gradient_accumulation_steps, epoch, step):
        """Handles data movement, forward pass, loss calculation, and backward pass."""
        inputs = {k: v.to("cuda") for k, v in batch["inputs"].items()}
        labels = batch["labels"].to("cuda")
        mask_target = batch["mask"]

        outputs = self.model(**inputs, labels=labels, output_attentions=True)

        def diag_recorder(kind, fields):
            if kind == "mask_degen":
                self._telemetry.degen_mask_steps += 1
                self._log.event(kind, epoch, step, **fields)
            elif kind == "nonfinite_input":
                self._log.event(kind, epoch, step, **fields)

        qa_loss, visual_loss, precision_loss, recall_loss_alpha = self._loss_fn(
            outputs,
            inputs,
            self.processor,
            mask_target,
            self.seg_weight,
            self.recall_weight,
            top_r=self.top_r,
            diag=diag_recorder,
        )

        loss = (qa_loss + visual_loss) / gradient_accumulation_steps

        if not torch.isfinite(loss):
            self._telemetry.nonfinite_loss_steps += 1
            if self._telemetry.first_nonfinite is None:
                self._telemetry.first_nonfinite = ("loss", epoch, step)
            self._log.event(
                "nonfinite_loss",
                epoch,
                step,
                total=f"{float(loss):.6f}",
                action="backward_skipped",
            )
            return {
                "total": 0.0,
                "vqa": float(qa_loss) if torch.isfinite(qa_loss) else 0.0,
                "seg": 0.0,
                "prec": 0.0,
                "rec": 0.0,
            }

        loss.backward()

        return {
            "total": loss.item() * gradient_accumulation_steps,
            "vqa": qa_loss.item(),
            "seg": visual_loss.item(),
            "prec": precision_loss.item(),
            "rec": recall_loss_alpha.item(),
        }

    def _step_optimizer(self, epoch, step):
        """Handles weight updates with finite-gradient guard and grad-norm clipping.

        A non-finite gradient skips the step entirely (recorded); a finite
        gradient vector is clipped to ``max_grad_norm`` before the update.
        Native bf16 training: no GradScaler, so no ``unscale_`` is required.
        """
        self._optim_steps += 1
        trainable = [p for p in self.model.parameters() if p.grad is not None and p.requires_grad]

        if not trainable:
            self.optimizer.zero_grad(set_to_none=True)
            return

        grads_finite = all(torch.isfinite(p.grad).all() for p in trainable)
        if not grads_finite:
            self._telemetry.skipped_steps += 1
            if self._telemetry.first_nonfinite is None:
                self._telemetry.first_nonfinite = ("grad", epoch, step)
            self._log.event("nonfinite_grad", epoch, step, action="step_skipped")
            self.optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            return

        grad_norm = torch.nn.utils.clip_grad_norm_(
            trainable,
            self.max_grad_norm,
            error_if_nonfinite=True,
        )
        grad_norm_float = float(grad_norm)
        self._telemetry.pre_norms.append(grad_norm_float)
        self._telemetry.max_grad_norm_seen = max(self._telemetry.max_grad_norm_seen, grad_norm_float)
        if grad_norm_float > self.max_grad_norm:
            self._telemetry.clipped_steps += 1

        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

    def _log_and_save(self, epoch, metrics):
        """Log epoch metrics, then write the CSV and checkpoint."""
        logger.info(
            "Epoch %s - Total: %.4f  VQA: %.4f  SEG: %.4f (Precision: %.4f  Recall: %.4f)",
            epoch + 1,
            metrics["total"],
            metrics["vqa"],
            metrics["seg"],
            metrics["prec"],
            metrics["rec"],
        )

        base_dir = os.path.join(paths.FINETUNED_DIR, self.version_name)
        os.makedirs(base_dir, exist_ok=True)
        self.model.save_pretrained(f"{base_dir}/epoch_{epoch+1}")
