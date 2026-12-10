"""TrainProgress driven by a fake trainer, firing callbacks in Ultralytics' order."""

import io
from types import SimpleNamespace

from mlcube.detection.train_progress import TrainProgress, format_losses, format_metrics

METRICS = {
    "metrics/precision(B)": 0.97869,
    "metrics/recall(B)": 0.98036,
    "metrics/mAP50(B)": 0.99347,
    "metrics/mAP50-95(B)": 0.73363,
}


class FakeModel:
    def __init__(self):
        self.callbacks = {}

    def add_callback(self, event, fn):
        self.callbacks.setdefault(event, []).append(fn)

    def fire(self, event, obj):
        for fn in self.callbacks.get(event, []):
            fn(obj)


def make_trainer(start_epoch, epochs, batches):
    return SimpleNamespace(
        train_loader=[None] * batches,
        start_epoch=start_epoch,
        epochs=epochs,
        epoch=start_epoch,
        args=SimpleNamespace(name="cube_det_test"),
        device="mps",
        save_dir="runs/cube_det_test",
        tloss=None,
        metrics={},
        fitness=None,
        best_fitness=None,
        epoch_time=None,
    )


def run(model, trainer, val_batches=3):
    """One Ultralytics fit: epochs, per-epoch val, then the final val of best.pt."""
    model.fire("on_train_start", trainer)
    fitness = [0.70, 0.73, 0.72, 0.74]
    for epoch in range(trainer.start_epoch, trainer.epochs):
        trainer.epoch = epoch
        model.fire("on_train_epoch_start", trainer)
        for i in range(len(trainer.train_loader)):
            trainer.tloss = {"box_loss": 0.99 - i / 100, "cls_loss": 0.49, "dfl_loss": 1.09}
            model.fire("on_train_batch_end", trainer)
        validator = SimpleNamespace(training=True, dataloader=[None] * val_batches)
        model.fire("on_val_start", validator)
        for _ in range(val_batches):
            model.fire("on_val_batch_end", validator)
        model.fire("on_val_end", validator)
        trainer.metrics = METRICS
        trainer.fitness = fitness[epoch]
        trainer.best_fitness = max(fitness[: epoch + 1])
        trainer.epoch_time = 440.0
        model.fire("on_fit_epoch_end", trainer)
    final = SimpleNamespace(training=False, dataloader=[None] * val_batches)
    model.fire("on_val_start", final)
    model.fire("on_val_end", final)
    trainer.epoch += 1  # Ultralytics bumps the epoch around the final re-fire
    model.fire("on_fit_epoch_end", trainer)
    trainer.epoch -= 1
    model.fire("on_train_end", trainer)


def epoch_lines(text):
    """The summary lines, without the bar frames tqdm drew into the same stream."""
    lines = [line.split("\r")[-1].strip() for line in text.splitlines()]
    return [line for line in lines if line and "|" not in line]


def test_format_losses_and_metrics():
    assert format_losses({"box_loss": 0.99213, "cls": 0.4866}) == "box 0.992 cls 0.487"
    assert format_losses(None) == ""
    assert format_metrics(METRICS) == "P 0.979 R 0.980 mAP50 0.993 mAP50-95 0.734"
    assert format_metrics({"metrics/mAP50(B)": 0.5}) == "mAP50 0.500"


def test_fresh_run_prints_one_line_per_epoch_and_marks_best():
    out = io.StringIO()
    model, progress = FakeModel(), TrainProgress(file=out)
    progress.attach(model)
    run(model, make_trainer(start_epoch=0, epochs=3, batches=4))

    lines = epoch_lines(out.getvalue())
    assert lines[0].startswith("Training cube_det_test: epochs 1-3, 4 batches per epoch")
    epochs = [line for line in lines if line.startswith("epoch ")]
    assert [line.split()[1] for line in epochs] == ["1/3", "2/3", "3/3"]
    assert epochs[0].endswith("* best") and epochs[1].endswith("* best")
    assert not epochs[2].endswith("* best")  # fitness 0.72 < best 0.73
    assert "box 0.960 cls 0.490 dfl 1.090" in epochs[0]  # last running loss of the epoch
    assert "mAP50-95 0.734" in epochs[0] and "440s" in epochs[0]
    assert lines[-1] == "best.pt     P 0.979 R 0.980 mAP50 0.993 mAP50-95 0.734"
    assert progress.run_bar is None and progress.step_bar is None


def test_resume_counts_only_remaining_epochs():
    out = io.StringIO()
    model, progress = FakeModel(), TrainProgress(file=out)
    progress.attach(model)
    trainer = make_trainer(start_epoch=2, epochs=4, batches=5)

    model.fire("on_train_start", trainer)
    assert progress.run_bar.n == 10 and progress.run_bar.total == 20
    progress.close()

    out = io.StringIO()
    model, progress = FakeModel(), TrainProgress(file=out)
    progress.attach(model)
    run(model, make_trainer(start_epoch=2, epochs=4, batches=5))
    lines = epoch_lines(out.getvalue())
    assert lines[0].startswith("Resuming cube_det_test: epochs 3-4")
    assert [line.split()[1] for line in lines if line.startswith("epoch ")] == ["3/4", "4/4"]


def test_oom_restart_rebuilds_epoch_with_new_loader_size():
    model, progress = FakeModel(), TrainProgress(file=io.StringIO())
    progress.attach(model)
    trainer = make_trainer(start_epoch=0, epochs=2, batches=4)
    model.fire("on_train_start", trainer)
    model.fire("on_train_epoch_start", trainer)
    for _ in range(2):
        model.fire("on_train_batch_end", trainer)

    trainer.train_loader = [None] * 8  # half the batch size, twice the batches
    model.fire("on_train_epoch_start", trainer)
    assert progress.run_bar.n == 0 and progress.run_bar.total == 16
    assert progress.step_bar.n == 0 and progress.step_bar.total == 8
    progress.close()
