"""Training loop shared by Notebook 05 (deep learning) and Notebook 06 (NLP).

A run = one model with one seed. After every epoch the model is scored on val;
the epoch with the best val recall at 1% FPR is kept (ROC-AUC breaks ties) and
training stops after `patience` epochs without improvement. The kept epoch also
scores every set in `extra` (for example phishtank_dev), saved as
`<name>_scores.npy` next to `val_scores.npy`. A finished run
writes `done.json`; running the notebook again skips it, so a Colab session
that ends only loses the run in progress.

A finished run that stopped because it reached `max_epochs` (not because of
`patience`) is trained again, from scratch, when `max_epochs` is raised; its
old folder is kept as `<seed>_max<old limit>`. Runs that stopped by patience
are kept: a higher limit would not have changed them.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from src.evaluation import metrics_at_fpr


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _batches(inputs: dict, rows: np.ndarray, size: int):
    for start in range(0, len(rows), size):
        index = rows[start:start + size]
        yield {k: v[index] for k, v in inputs.items()}


def predict(model: torch.nn.Module, inputs: dict, batch_size: int = 2048, amp: bool = False) -> np.ndarray:
    """Logits for every row; `inputs` maps input names to CPU tensors."""
    dev = next(model.parameters()).device
    model.eval()
    out = []
    rows = np.arange(len(next(iter(inputs.values()))))
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
        for batch in _batches(inputs, rows, batch_size):
            out.append(model(**{k: v.to(dev, non_blocking=True) for k, v in batch.items()}).float().cpu())
    return torch.cat(out).numpy()


def fit_run(make_model, train_inputs: dict, y_train: np.ndarray, val_inputs: dict, y_val: np.ndarray,
            run_dir: Path, seed: int, lr: float, max_epochs: int = 10, patience: int = 3,
            batch_size: int = 512, weight_decay: float = 0.0, warmup: float = 0.0,
            amp: bool = False, extra: dict | None = None, verbose: bool = True,
            on_epoch=None) -> dict:
    """Train one run, keep its best epoch. Returns the run record (also saved as done.json).

    `on_epoch(epoch, row)`, if given, is called after every epoch; returning True stops
    the run there (used by the hyperparameter searches of Notebooks 05 and 06 to drop weak trials
    early). The run is then recorded as stopped by "pruned".
    """
    run_dir = Path(run_dir)
    done = run_dir / "done.json"
    if done.exists():
        record = json.loads(done.read_text())
        old_limit = record.get("max_epochs", record["epochs_run"])
        if stopped_by(record, patience) == "max_epochs" and max_epochs > old_limit:
            kept = run_dir.with_name(f"{run_dir.name}_max{old_limit}")
            if kept.exists():
                shutil.rmtree(kept)
            run_dir.rename(kept)
            if verbose:
                print(f"  {run_dir.name}: reached its limit of {old_limit} epochs at best epoch "
                      f"{record['best_epoch']}; training again with up to {max_epochs} (old run kept as {kept.name})")
        else:
            if verbose:
                print(f"  {run_dir.name}: already done (best epoch {record['best_epoch']}, "
                      f"stopped by {stopped_by(record, patience)}), skipped")
            return record
    run_dir.mkdir(parents=True, exist_ok=True)

    dev = device()
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_model().to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(len(y_train) / batch_size)
    total = steps_per_epoch * max_epochs
    warm = int(warmup * total)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: 1.0 if warmup == 0 else min((s + 1) / max(warm, 1), max(0.0, (total - s) / max(total - warm, 1))))
    target = torch.as_tensor(y_train, dtype=torch.float32)
    generator = np.random.default_rng(seed)

    log, best, waited, pruned = [], None, 0, False
    for epoch in range(1, max_epochs + 1):
        model.train()
        started, losses = perf_counter(), []
        for batch_rows in _batches({"_": np.arange(len(y_train))}, generator.permutation(len(y_train)), batch_size):
            rows = batch_rows["_"]
            batch = {k: v[rows].to(dev, non_blocking=True) for k, v in train_inputs.items()}
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
                logits = model(**batch)
            loss = F.binary_cross_entropy_with_logits(logits.float(), target[rows].to(dev))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())

        scores = predict(model, val_inputs, amp=amp)
        m = metrics_at_fpr(y_val, scores)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "train_seconds": perf_counter() - started,
               "val_recall": m["recall@1%FPR"], "val_auc": m["ROC-AUC"]}
        log.append(row)
        if verbose:
            print(f"  {run_dir.name} epoch {epoch:>2}  loss {row['train_loss']:.4f}  "
                  f"val recall@1%FPR {row['val_recall']:.4f}  ROC-AUC {row['val_auc']:.4f}  "
                  f"({row['train_seconds']:.0f}s)", flush=True)

        if best is None or (row["val_recall"], row["val_auc"]) > (best["val_recall"], best["val_auc"]):
            best, waited = row, 0
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, run_dir / "best.pt")
            np.save(run_dir / "val_scores.npy", scores)
            for name, inputs in (extra or {}).items():
                np.save(run_dir / f"{name}_scores.npy", predict(model, inputs, amp=amp))
        else:
            waited += 1
            if waited >= patience:
                break
        if on_epoch is not None and on_epoch(epoch, row):
            pruned = True
            break

    record = {"seed": seed, "best_epoch": best["epoch"], "epochs_run": len(log),
              "max_epochs": max_epochs, "patience": patience, "log": log}
    record["stopped"] = "pruned" if pruned else stopped_by(record, patience)
    done.write_text(json.dumps(record, indent=1))
    return record


def stopped_by(record: dict, patience: int) -> str:
    """'patience' if the run saw `patience` epochs without improvement, else 'max_epochs'."""
    if "stopped" in record:
        return record["stopped"]
    return "patience" if record["epochs_run"] - record["best_epoch"] >= patience else "max_epochs"


def cpu_latency_ms(model: torch.nn.Module, one_url_inputs: list[dict], threads: int = 1) -> float:
    """Median milliseconds to score one URL on the CPU, one URL at a time."""
    model = model.to("cpu").eval()
    old = torch.get_num_threads()
    torch.set_num_threads(threads)
    times = []
    with torch.no_grad():
        for i, inputs in enumerate(one_url_inputs):
            started = perf_counter()
            model(**inputs)
            if i >= 5:                                  # the first calls warm up
                times.append((perf_counter() - started) * 1000)
    torch.set_num_threads(old)
    return float(np.median(times))
