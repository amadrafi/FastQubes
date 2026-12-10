"""Live tqdm progress for Ultralytics detector training.

Ultralytics draws one bar per epoch and nothing for the run as a whole. This replaces it with
two tqdm bars that stay at the bottom of the terminal:

    run        the whole run, with the time left until the last epoch ends
    epoch / val the current training epoch or validation pass, with running losses

and prints one summary line per epoch above them (losses, precision, recall, mAP, epoch time),
marking the epochs that produced a new best.pt.

    progress = TrainProgress()
    progress.attach(model)        # before model.train(...)
"""

from __future__ import annotations

import logging
import sys

from tqdm import tqdm

_METRICS = (
    ("P", "metrics/precision(B)"),
    ("R", "metrics/recall(B)"),
    ("mAP50", "metrics/mAP50(B)"),
    ("mAP50-95", "metrics/mAP50-95(B)"),
)

_EVENTS = (
    "on_train_start",
    "on_train_epoch_start",
    "on_train_batch_end",
    "on_val_start",
    "on_val_batch_end",
    "on_val_end",
    "on_fit_epoch_end",
    "on_train_end",
)


def format_losses(losses: dict | None) -> str:
    """'box 0.992 cls 0.487 dfl 1.09' from Ultralytics' running loss dict."""
    if not losses:
        return ""
    parts = []
    for name, value in losses.items():
        short = str(name).removeprefix("train/").removesuffix("_loss")
        parts.append(f"{short} {float(value):.3f}")
    return " ".join(parts)


def format_metrics(metrics: dict | None) -> str:
    """'P 0.979 R 0.980 mAP50 0.993 mAP50-95 0.734', skipping any metric not present."""
    metrics = metrics or {}
    parts = [f"{label} {float(metrics[key]):.3f}" for label, key in _METRICS if key in metrics]
    return " ".join(parts)


class TrainProgress:
    """Ultralytics callbacks that show training as tqdm bars. One instance per training run."""

    def __init__(self, file=None) -> None:
        self.file = file or sys.stdout  # same stream as the epoch lines, so `> log` keeps both
        self.run_bar: tqdm | None = None
        self.step_bar: tqdm | None = None
        self.batches_per_epoch = 0
        self.final_eval = False

    def attach(self, model) -> None:
        """Register the callbacks on a YOLO model and silence Ultralytics' own bars."""
        # Ultralytics draws its bars only while its logger shows INFO. WARNING keeps warnings
        # and errors visible but stops its bars from fighting with these ones.
        logging.getLogger("ultralytics").setLevel(logging.WARNING)
        for event in _EVENTS:
            model.add_callback(event, getattr(self, event))

    def close(self) -> None:
        for bar in (self.step_bar, self.run_bar):
            if bar is not None:
                bar.close()
        self.step_bar = self.run_bar = None

    def _bar(self, **kwargs) -> tqdm:
        return tqdm(file=self.file, dynamic_ncols=True, **kwargs)

    def _new_step_bar(self, total: int, desc: str) -> None:
        if self.step_bar is not None:
            self.step_bar.close()
        self.step_bar = self._bar(total=total, desc=desc, unit="batch", position=1, leave=False)

    def _write(self, line: str) -> None:
        tqdm.write(line, file=self.file)

    # Training

    def on_train_start(self, trainer) -> None:
        nb = self.batches_per_epoch = len(trainer.train_loader)
        start, end = trainer.start_epoch, trainer.epochs
        verb = "Resuming" if start else "Training"
        self._write(
            f"{verb} {trainer.args.name}: epochs {start + 1}-{end}, {nb} batches per epoch, "
            f"device {trainer.device}, saving to {trainer.save_dir}"
        )
        self.run_bar = self._bar(
            total=end * nb, initial=start * nb, desc=f"run   {start}/{end} epochs", position=0,
            bar_format="{desc} {percentage:3.0f}%|{bar}| {elapsed}<{remaining}{postfix}",
            smoothing=0.02,  # ETA from the long-run speed, not the last few batches
        )  # fmt: skip

    def on_train_epoch_start(self, trainer) -> None:
        # Re-read the loader size each epoch: an out-of-memory retry rebuilds it with a smaller
        # batch and restarts the epoch.
        nb = self.batches_per_epoch = len(trainer.train_loader)
        if self.run_bar is not None:
            self.run_bar.total = trainer.epochs * nb
            self.run_bar.n = trainer.epoch * nb
            self.run_bar.refresh()
        self._new_step_bar(nb, f"epoch {trainer.epoch + 1}/{trainer.epochs}")

    def on_train_batch_end(self, trainer) -> None:
        if self.step_bar is not None:
            self.step_bar.set_postfix_str(format_losses(trainer.tloss), refresh=False)
            self.step_bar.update(1)
        if self.run_bar is not None:
            self.run_bar.update(1)

    # Validation (also the final pass over best.pt after the last epoch)

    def on_val_start(self, validator) -> None:
        self.final_eval = not validator.training
        try:
            total = len(validator.dataloader)
        except TypeError:
            total = None
        self._new_step_bar(total, "val best.pt" if self.final_eval else "val")

    def on_val_batch_end(self, validator) -> None:
        if self.step_bar is not None:
            self.step_bar.update(1)

    def on_val_end(self, validator) -> None:
        if self.step_bar is not None:
            self.step_bar.close()
            self.step_bar = None

    # Summaries

    def on_fit_epoch_end(self, trainer) -> None:
        metrics = format_metrics(trainer.metrics)
        if self.final_eval:  # Ultralytics re-fires this event after validating best.pt
            self._write(f"best.pt     {metrics}")
            return
        done = trainer.epoch + 1
        new_best = trainer.fitness is not None and trainer.fitness == trainer.best_fitness
        line = (
            f"epoch {done}/{trainer.epochs}   {format_losses(trainer.tloss)}   {metrics}   "
            f"{trainer.epoch_time or 0:.0f}s{'   * best' if new_best else ''}"
        )
        self._write(line)
        if self.run_bar is not None:
            self.run_bar.set_description_str(f"run   {done}/{trainer.epochs} epochs", refresh=False)
            self.run_bar.set_postfix_str(metrics, refresh=False)
            self.run_bar.n = done * self.batches_per_epoch
            self.run_bar.refresh()

    def on_train_end(self, trainer) -> None:
        self.close()
