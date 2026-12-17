"""Private, unregistered one-device PeakVI fit/project computation for scwbLatent.

All inputs are typed files below one caller-owned private stage. This process
has no bundle, registry, provenance, or publication authority. The R pack and
core authenticate inputs and the output closure before any durable write.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Mapping
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from scipy import io as scipy_io
from scipy import sparse

SCHEMA = "scwblatent.peakvi_private.v1"
MAX_CHUNK_CELLS = 4_096


class PrivatePeakVIError(ValueError):
    """Invalid private-stage input or scientific output."""


def _closed(value: Any, allowed: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise PrivatePeakVIError(f"{label} must be an object")
    extra = set(value) - allowed
    if extra:
        raise PrivatePeakVIError(
            f"{label} contains unsupported fields: {sorted(extra)}"
        )
    return value


def _stage_path(stage: Path, name: Any, *, kind: str) -> Path:
    if not isinstance(name, str) or not name or "\\" in name:
        raise PrivatePeakVIError(
            "private path must be nonempty stage-relative POSIX text"
        )
    if any(part in ("", ".", "..") for part in name.split("/")):
        raise PrivatePeakVIError("private path escapes the stage")
    relative = Path(name)
    if relative.is_absolute():
        raise PrivatePeakVIError("private path escapes the stage")
    path = stage / relative
    for parent in (path, *path.parents):
        if parent == stage.parent:
            break
        if parent.is_symlink():
            raise PrivatePeakVIError("private stage path contains a symlink")
    try:
        resolved = path.resolve(strict=True)
        resolved.relative_to(stage)
    except (OSError, ValueError) as exc:
        raise PrivatePeakVIError(
            "private stage path is absent or escapes the stage"
        ) from exc
    if (kind == "file" and not resolved.is_file()) or (
        kind == "directory" and not resolved.is_dir()
    ):
        raise PrivatePeakVIError(f"private stage path is not a {kind}")
    return resolved


def _ids(path: Path, label: str, ceiling: int | None = None) -> list[str]:
    values = path.read_text(encoding="utf-8").splitlines()
    if (
        not values
        or (ceiling is not None and len(values) > ceiling)
        or any(not value or "\t" in value or "\r" in value for value in values)
        or len(set(values)) != len(values)
    ):
        raise PrivatePeakVIError(f"{label} must contain unique nonempty identifiers")
    return values


def _int(value: Any, label: str, minimum: int, maximum: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not minimum <= value <= maximum
    ):
        raise PrivatePeakVIError(
            f"{label} must be an integer in [{minimum}, {maximum}]"
        )
    return value


def _float(value: Any, label: str, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PrivatePeakVIError(f"{label} must be numeric")
    result = float(value)
    if not np.isfinite(result) or not minimum <= result <= maximum:
        raise PrivatePeakVIError(
            f"{label} must be finite and in [{minimum}, {maximum}]"
        )
    return result


def _request(stage: Path) -> dict[str, Any]:
    path = _stage_path(stage, "request.json", kind="file")
    request = _closed(
        json.loads(path.read_text(encoding="utf-8")),
        {
            "schema",
            "operation",
            "features",
            "chunks",
            "n_latent",
            "n_layers",
            "n_hidden",
            "dropout",
            "max_epochs",
            "lr",
            "early_stopping",
            "seed",
            "model_input_dir",
            "batch_key",
            "use_gpu",
        },
        "PeakVI request",
    )
    if request.get("schema") != SCHEMA or request.get("operation") not in {
        "fit",
        "project",
    }:
        raise PrivatePeakVIError("unsupported private PeakVI schema or operation")
    request.setdefault("use_gpu", False)
    if not isinstance(request["use_gpu"], bool):
        raise PrivatePeakVIError("use_gpu must be boolean")
    operation = request["operation"]
    if operation == "fit" and "model_input_dir" in request:
        raise PrivatePeakVIError("fit must not receive a model input")
    if operation == "project" and "model_input_dir" not in request:
        raise PrivatePeakVIError("project requires a private model input")
    fit_only = {
        "n_layers",
        "n_hidden",
        "dropout",
        "max_epochs",
        "lr",
        "early_stopping",
        "seed",
    }
    if operation == "project" and fit_only & set(request):
        raise PrivatePeakVIError("project contains unsupported fit parameters")
    required = {"features", "chunks", "n_latent"}
    if operation == "fit":
        required |= fit_only
    if not required <= set(request):
        raise PrivatePeakVIError(
            f"missing PeakVI request fields: {sorted(required - set(request))}"
        )
    request["n_latent"] = _int(request["n_latent"], "n_latent", 2, 4096)
    if operation == "fit":
        request["n_layers"] = _int(request["n_layers"], "n_layers", 1, 16)
        request["n_hidden"] = _int(request["n_hidden"], "n_hidden", 1, 8192)
        request["dropout"] = _float(request["dropout"], "dropout", 0, 1)
        request["max_epochs"] = _int(request["max_epochs"], "max_epochs", 1, 10000)
        request["lr"] = _float(request["lr"], "lr", 1e-12, 1)
        request["seed"] = _int(request["seed"], "seed", 0, 2**31 - 1)
        if not isinstance(request["early_stopping"], bool):
            raise PrivatePeakVIError("early_stopping must be boolean")
    return request


def _matrix(stage: Path, request: dict[str, Any]):
    import anndata as ad  # Import only after closed request/path validation.
    import pandas as pd

    features = _ids(_stage_path(stage, request["features"], kind="file"), "features")
    chunks = request["chunks"]
    if not isinstance(chunks, list) or not chunks:
        raise PrivatePeakVIError("chunks must be a nonempty array")
    parts = []
    cells: list[str] = []
    total_nnz = 0
    largest_chunk_cells = 0
    for ordinal, item in enumerate(chunks, 1):
        spec = _closed(item, {"matrix", "cells"}, f"chunk {ordinal}")
        if not {"matrix", "cells"} <= set(spec):
            raise PrivatePeakVIError("each chunk requires matrix and cells paths")
        chunk_cells = _ids(
            _stage_path(stage, spec["cells"], kind="file"),
            f"chunk {ordinal} cells",
            MAX_CHUNK_CELLS,
        )
        matrix_path = _stage_path(stage, spec["matrix"], kind="file")
        try:
            rows, columns, declared_nnz, matrix_format, _, symmetry = scipy_io.mminfo(
                str(matrix_path)
            )
        except (OSError, ValueError) as exc:
            raise PrivatePeakVIError(
                f"chunk {ordinal} has an invalid Matrix Market header"
            ) from exc
        if (
            matrix_format != "coordinate"
            or symmetry != "general"
            or (rows, columns) != (len(features), len(chunk_cells))
            or not 0 <= declared_nnz <= len(features) * len(chunk_cells)
        ):
            raise PrivatePeakVIError(
                f"chunk {ordinal} Matrix Market header exceeds typed bounds"
            )
        matrix = scipy_io.mmread(str(matrix_path))
        matrix = (
            matrix.tocsc() if sparse.issparse(matrix) else sparse.csc_matrix(matrix)
        )
        if matrix.shape != (len(features), len(chunk_cells)):
            raise PrivatePeakVIError(f"chunk {ordinal} dimensions disagree with axes")
        if matrix.nnz and (
            not np.isfinite(matrix.data).all() or (matrix.data < 0).any()
        ):
            raise PrivatePeakVIError(
                "PeakVI matrix entries must be finite nonnegative values"
            )
        total_nnz += matrix.nnz
        largest_chunk_cells = max(largest_chunk_cells, len(chunk_cells))
        parts.append(matrix)
        cells.extend(chunk_cells)
    if len(set(cells)) != len(cells):
        raise PrivatePeakVIError("chunk cell axes overlap")
    feature_by_cell = sparse.hstack(parts, format="csc")
    data = feature_by_cell.transpose().tocsr()
    obs = pd.DataFrame(index=pd.Index(cells, name="cell_id"))
    var = pd.DataFrame(index=pd.Index(features, name="feature_id"))
    return ad.AnnData(X=data, obs=obs, var=var), total_nnz, largest_chunk_cells


def _model_tree(stage: Path, relative: str) -> tuple[Path, list[dict[str, Any]]]:
    root = _stage_path(stage, relative, kind="directory")
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise PrivatePeakVIError("model tree contains a symlink")
        if path.is_dir():
            continue
        if not path.is_file() or path.stat().st_size <= 0:
            raise PrivatePeakVIError("model tree contains a nonregular or empty file")
        entries.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    if not entries:
        raise PrivatePeakVIError("model tree is empty")
    return root, entries


def _latent(stage: Path, cells: list[str], matrix: np.ndarray) -> tuple[str, str]:
    if (
        matrix.ndim != 2
        or matrix.shape[0] != len(cells)
        or not np.isfinite(matrix).all()
    ):
        raise PrivatePeakVIError("PeakVI returned an invalid latent matrix")
    path = stage / "latent.tsv"
    if path.exists() or path.is_symlink():
        raise PrivatePeakVIError("latent output already exists")
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(
            ["cell_id", *[f"latent_{i}" for i in range(1, matrix.shape[1] + 1)]]
        )
        for cell, row in zip(cells, matrix, strict=True):
            writer.writerow([cell, *[repr(float(x)) for x in row]])
    return path.name, hashlib.sha256(path.read_bytes()).hexdigest()


def _select_device(torch, use_gpu: bool) -> str:
    if not use_gpu:
        return "cpu"
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise PrivatePeakVIError(
            "GPU requested but no CUDA device is available to PyTorch"
        )
    try:
        probe = torch.empty(1, device="cuda:0")
        probe.add_(1)
        torch.cuda.synchronize(0)
        del probe
    except Exception as error:
        raise PrivatePeakVIError(
            f"GPU requested but CUDA device is unusable: {error}"
        ) from error
    return "gpu"


def _device_observer(torch):
    from lightning.pytorch import Callback

    class DeviceObserver(Callback):
        def __init__(self):
            self.device = None
            self.batches = 0

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            if not isinstance(batch, Mapping):
                raise PrivatePeakVIError(
                    "PeakVI training batch has no observable tensor device"
                )
            devices = {
                value.device
                for value in batch.values()
                if isinstance(value, torch.Tensor)
            }
            if len(devices) != 1 or next(iter(devices)) != pl_module.device:
                raise PrivatePeakVIError(
                    "PeakVI training batch and model devices differ"
                )
            device = next(iter(devices))
            if self.device is not None and device != self.device:
                raise PrivatePeakVIError(
                    "PeakVI training device changed between batches"
                )
            self.device = device
            self.batches += 1

    return DeviceObserver()


def _training_evidence(
    model, observer, torch, use_gpu: bool, max_epochs: int
) -> dict[str, Any]:
    trainer = model.trainer
    root_device = trainer.strategy.root_device
    expected = "cuda" if use_gpu else "cpu"
    completed = trainer.fit_loop.epoch_progress.current.completed
    if (
        observer.batches < 1
        or observer.device is None
        or observer.device != root_device
        or root_device.type != expected
        or trainer.num_devices != 1
        or type(completed) is not int
        or not 1 <= completed <= max_epochs
    ):
        raise PrivatePeakVIError(
            "PeakVI trainer did not prove the requested one-device fit"
        )
    index = root_device.index if use_gpu else None
    if use_gpu and index is None:
        raise PrivatePeakVIError("PeakVI trainer did not report its CUDA device index")
    capability = torch.cuda.get_device_capability(index) if use_gpu else None
    return {
        "observed_training_device": str(observer.device),
        "trainer_root_device": str(root_device),
        "training_device_type": root_device.type,
        "training_device_index": index,
        "training_batches_observed": observer.batches,
        "completed_epochs": completed,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "gpu_name": torch.cuda.get_device_name(index) if use_gpu else "",
        "gpu_compute_capability": f"{capability[0]}.{capability[1]}" if use_gpu else "",
    }


def _latent_on_device(model, torch, use_gpu: bool):
    """Observe actual encoder input tensors after scvi's auto_move_data step."""
    expected = torch.device("cuda:0" if use_gpu else "cpu")
    if model.module.device != expected:
        raise PrivatePeakVIError("PeakVI model differs from requested inference device")
    observed_batches = 0

    def observe(module, args):
        nonlocal observed_batches
        devices = {value.device for value in args if isinstance(value, torch.Tensor)}
        if devices != {expected}:
            raise PrivatePeakVIError(
                "PeakVI latent encoder tensors differ from requested device"
            )
        observed_batches += 1

    handle = model.module.z_encoder.register_forward_pre_hook(observe)
    try:
        latent = np.asarray(model.get_latent_representation(), dtype=float)
    finally:
        handle.remove()
    if not observed_batches:
        raise PrivatePeakVIError(
            "PeakVI latent inference had no observed encoder batch"
        )
    return latent, {
        "observed_latent_device": str(expected),
        "latent_batches_observed": observed_batches,
        "model_device": str(model.module.device),
    }


def _runtime_evidence(torch, use_gpu: bool):
    capability = torch.cuda.get_device_capability(0) if use_gpu else None
    return {
        "requested_device": "cuda:0" if use_gpu else "cpu",
        "torch_version": str(torch.__version__),
        "torch_cuda_version": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "gpu_name": torch.cuda.get_device_name(0) if use_gpu else "",
        "gpu_compute_capability": f"{capability[0]}.{capability[1]}" if use_gpu else "",
    }


def _batch_labels(stage, request, adata):
    key = request.get("batch_key")
    if key is None:
        return None
    if not isinstance(key, str) or not key.strip():
        raise PrivatePeakVIError("batch_key must be a nonempty field name")
    path = _stage_path(stage, "cell_metadata.json", kind="file")
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    axis = "matrix" if request["operation"] == "fit" else "query_matrix"
    fields = snapshot.get("fields")
    if (
        snapshot.get("schema") != "scworkbench.ordered_cell_metadata.snapshot.v1"
        or snapshot.get("matrix_input") != axis
        or snapshot.get("cell_id") != adata.obs_names.tolist()
        or snapshot.get("cell_count") != adata.n_obs
        or not isinstance(fields, list)
        or len(fields) != 1
    ):
        raise PrivatePeakVIError("batch snapshot is not aligned with the matrix")
    field = fields[0]
    values = field.get("values")
    if (
        field.get("parameter") != "batch_key"
        or field.get("name") != key
        or field.get("value_type") != "categorical"
        or not isinstance(values, list)
        or len(values) != adata.n_obs
        or any(not isinstance(v, str) or not v.strip() for v in values)
    ):
        raise PrivatePeakVIError("expected one nonempty batch label per cell")
    return values


def _check_batch_registry(model, labels, levels):
    # Check scvi's encoded model inputs against the original ordered labels.
    from scvi import REGISTRY_KEYS
    manager = model.adata_manager
    state = manager.get_state_registry(REGISTRY_KEYS.BATCH_KEY)
    codes = np.asarray(manager.get_from_registry(REGISTRY_KEYS.BATCH_KEY)).reshape(-1)
    mapping = state["categorical_mapping"].tolist()
    if (mapping != levels or len(codes) != len(labels)
            or [mapping[int(i)] for i in codes] != labels):
        raise PrivatePeakVIError("PeakVI batch encoding changed cell assignments")


def compute(stage: Path) -> dict[str, Any]:
    if stage.is_symlink():
        raise PrivatePeakVIError("private stage must not be a symlink")
    stage = stage.resolve(strict=True)
    if not stage.is_dir():
        raise PrivatePeakVIError("private stage must be a regular directory")
    request = _request(stage)
    import torch

    accelerator = _select_device(torch, request["use_gpu"])
    adata, nnz, largest_chunk_cells = _matrix(stage, request)
    labels = _batch_labels(stage, request, adata)
    key = request.get("batch_key")
    levels = sorted(set(labels)) if labels is not None else []
    if request["operation"] == "project":
        model_dir, _ = _model_tree(stage, request["model_input_dir"])
        metadata = model_dir / "peakvi_batches.json"
        if metadata.exists():
            fitted = json.loads(metadata.read_text(encoding="utf-8"))
            if key is None or key != fitted["batch_key"]:
                raise PrivatePeakVIError("batch_key must match the fitted PeakVI field")
            levels = fitted["levels"]
            if not set(labels).issubset(levels):
                raise PrivatePeakVIError("unseen PeakVI query batch, projection cannot fit new batches")
        elif key is not None:
            raise PrivatePeakVIError("batch_key supplied for an unbatched PeakVI model")
    if labels is not None:
        import pandas as pd
        adata.obs["scwb_batch"] = pd.Categorical(labels, categories=levels)
    import scvi  # Import only after typed file validation and dependency preflight.

    if request["operation"] == "fit":
        import torch

        seed = request["seed"]
        scvi.settings.seed = seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        if labels is None:
            scvi.model.PEAKVI.setup_anndata(adata)
        else:
            scvi.model.PEAKVI.setup_anndata(adata, batch_key="scwb_batch")
        model = scvi.model.PEAKVI(
            adata,
            n_latent=request["n_latent"],
            n_layers_encoder=request["n_layers"],
            n_layers_decoder=request["n_layers"],
            n_hidden=request["n_hidden"],
            dropout_rate=request["dropout"],
        )
        observer = _device_observer(torch)
        model.train(
            max_epochs=request["max_epochs"],
            lr=request["lr"],
            early_stopping=request["early_stopping"],
            accelerator=accelerator,
            devices=1,
            callbacks=[observer],
        )
        device_result = _training_evidence(
            model, observer, torch, request["use_gpu"], request["max_epochs"]
        )
        latent, inference = _latent_on_device(model, torch, request["use_gpu"])
        device_result.update(inference)
        model_dir = stage / "model_output"
        if model_dir.exists() or model_dir.is_symlink():
            raise PrivatePeakVIError("model output already exists")
        model.save(str(model_dir), overwrite=False, save_anndata=False)
        if labels is not None:
            (model_dir / "peakvi_batches.json").write_text(
                json.dumps({"batch_key": key, "levels": levels}), encoding="utf-8"
            )
        _, files = _model_tree(stage, "model_output")
        model_result = {"model_output_dir": "model_output", "model_files": files}
        trained = True
    else:
        # `load` and `load_query_data` both reuse fitted weights. This helper
        # deliberately never calls train() on a projected query.
        # scvi forwards `device` as Lightning's device COUNT, not a zero-based
        # index. One selects CPU or the first scheduler-visible CUDA device.
        try:
            model = scvi.model.PEAKVI.load(
                str(model_dir), adata=adata, accelerator=accelerator, device=1
            )
            load_method = "load"
        except Exception as first_error:
            if labels is not None:
                raise PrivatePeakVIError(f"PeakVI frozen batch load failed: {first_error}") from first_error
            try:
                model = scvi.model.PEAKVI.load_query_data(
                    adata=adata,
                    reference_model=str(model_dir),
                    inplace_subset_query_vars=True,
                    accelerator=accelerator,
                    device=1,
                )
                load_method = "load_query_data"
            except Exception as second_error:
                raise PrivatePeakVIError(
                    f"PeakVI transfer load failed: {first_error}; {second_error}"
                ) from second_error
        loaded_device = str(model.module.device)
        latent, device_result = _latent_on_device(model, torch, request["use_gpu"])
        device_result["model_load_device"] = loaded_device
        model_result = {"model_load_method": load_method}
        trained = False
    if latent.shape != (adata.n_obs, request["n_latent"]):
        raise PrivatePeakVIError("latent shape differs from declared fitted dimension")
    if labels is not None:
        _check_batch_registry(model, labels, levels)
    latent_path, latent_sha256 = _latent(stage, adata.obs_names.tolist(), latent)
    return {
        "schema": SCHEMA,
        "status": "ok",
        "operation": request["operation"],
        "latent_path": latent_path,
        "latent_sha256": latent_sha256,
        "latent_rows": int(latent.shape[0]),
        "latent_columns": int(latent.shape[1]),
        "scvi_version": scvi.__version__,
        "trained": trained,
        "matrix_nnz": int(nnz),
        "largest_input_chunk_cells": int(largest_chunk_cells),
        "batch_count": len(levels),
        "effective_params": {"batch_key": key} | {
            key: request[key]
            for key in (
                (
                    "n_latent",
                    "n_layers",
                    "n_hidden",
                    "dropout",
                    "max_epochs",
                    "lr",
                    "early_stopping",
                    "seed",
                    "use_gpu",
                )
                if trained
                else ("n_latent", "use_gpu")
            )
        },
        **model_result,
        **_runtime_evidence(torch, request["use_gpu"]),
        **device_result,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="private one-device PeakVI fit/project computation"
    )
    parser.add_argument("--stage-root", required=True, type=Path)
    args = parser.parse_args()
    if args.stage_root.is_symlink():
        raise PrivatePeakVIError("private stage must not be a symlink")
    stage = args.stage_root.resolve(strict=True)
    response_path = stage / "response.json"
    model_output_preexisted = (stage / "model_output").exists()
    latent_preexisted = (stage / "latent.tsv").exists() or (
        stage / "latent.tsv"
    ).is_symlink()
    temporary_preexisted = (stage / ".response.tmp").exists() or (
        stage / ".response.tmp"
    ).is_symlink()
    if response_path.exists() or response_path.is_symlink():
        raise PrivatePeakVIError("response output already exists")
    if latent_preexisted or temporary_preexisted:
        raise PrivatePeakVIError("private output already exists")
    try:
        response = compute(stage)
        temporary = stage / ".response.tmp"
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(response, stream, allow_nan=False, separators=(",", ":"))
        os.replace(temporary, response_path)
        return 0
    except BaseException:
        if not temporary_preexisted:
            (stage / ".response.tmp").unlink(missing_ok=True)
        if not latent_preexisted:
            (stage / "latent.tsv").unlink(missing_ok=True)
        model_output = stage / "model_output"
        if (
            not model_output_preexisted
            and model_output.is_dir()
            and not model_output.is_symlink()
        ):
            shutil.rmtree(model_output)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
