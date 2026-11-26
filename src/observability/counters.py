"""Training telemetry counters."""

__all__ = ["TrainingCounters"]


class TrainingCounters:
    """Accumulate gradient and loss telemetry for one training run."""

    def __init__(self) -> None:
        self.skipped_steps = 0
        self.clipped_steps = 0
        self.nonfinite_loss_steps = 0
        self.degen_mask_steps = 0
        self.max_grad_norm_seen = 0.0
        self.first_nonfinite: tuple | None = None
        self.pre_norms: list[float] = []

    def counters(self, sub: dict | None = None) -> dict:
        """Return current counts or their delta from a snapshot."""
        current = {
            "clipped_steps": self.clipped_steps,
            "skipped_steps": self.skipped_steps,
            "nonfinite_loss_steps": self.nonfinite_loss_steps,
            "degen_mask_steps": self.degen_mask_steps,
        }
        if sub is not None:
            return {key: current[key] - sub[key] for key in current}
        return current

    def drain_pre_norms(self) -> list[float]:
        """Return and clear the pre-clip gradient norms."""
        output = self.pre_norms
        self.pre_norms = []
        return output

    def summary(self, max_grad_norm: float, optim_steps: int) -> dict:
        """Return the training summary consumed by callers."""
        return {
            "max_grad_norm": max_grad_norm,
            "optim_steps": optim_steps,
            "skipped_steps": self.skipped_steps,
            "nonfinite_loss_steps": self.nonfinite_loss_steps,
            "clipped_steps": self.clipped_steps,
            "degen_mask_steps": self.degen_mask_steps,
            "max_grad_norm_seen": self.max_grad_norm_seen,
            "first_nonfinite": self.first_nonfinite,
        }
