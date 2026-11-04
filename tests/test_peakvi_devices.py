"""Device-unit stubs cover routing/evidence; they do not qualify CUDA execution."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "inst/python"))
import peakvi_private as p


def request(stage, operation="fit", **overrides):
    r = dict(
        schema=p.SCHEMA,
        operation=operation,
        chunks=[],
        features="features.txt",
        n_latent=2,
    )
    if operation == "fit":
        r.update(
            n_layers=1,
            n_hidden=8,
            dropout=0.1,
            max_epochs=1,
            lr=0.001,
            early_stopping=False,
            seed=7,
        )
    else:
        r["model_input_dir"] = "model_input"
    r.update(overrides)
    (stage / "request.json").write_text(json.dumps(r))
    return r


@pytest.mark.parametrize("operation", ["fit", "project"])
def test_closed_request_boolean_and_cpu_default(tmp_path, operation):
    request(tmp_path, operation)
    assert p._request(tmp_path)["use_gpu"] is False
    request(tmp_path, operation, use_gpu=True)
    assert p._request(tmp_path)["use_gpu"] is True
    for invalid in [None, 0, 1, "true", [False]]:
        request(tmp_path, operation, use_gpu=invalid)
        with pytest.raises(p.PrivatePeakVIError, match="use_gpu must be boolean"):
            p._request(tmp_path)


def test_explicit_cpu_and_single_visible_gpu_no_fallback():
    calls = []
    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 2,
        synchronize=lambda i: calls.append(("sync", i)),
    )
    torch = SimpleNamespace(
        cuda=cuda,
        empty=lambda n, device: (
            calls.append(("empty", device)) or SimpleNamespace(add_=lambda _: None)
        ),
    )
    assert p._select_device(torch, False) == "cpu" and calls == []
    assert p._select_device(torch, True) == "gpu"
    assert calls == [("empty", "cuda:0"), ("sync", 0)]
    cuda.is_available = lambda: False
    with pytest.raises(p.PrivatePeakVIError, match="no CUDA"):
        p._select_device(torch, True)
    cuda.is_available = lambda: True
    torch.empty = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("unusable"))
    with pytest.raises(p.PrivatePeakVIError, match="unusable"):
        p._select_device(torch, True)


@pytest.mark.parametrize("operation", ["fit", "project"])
def test_unavailable_gpu_rejected_before_matrix_loading(
    tmp_path, monkeypatch, operation
):
    import torch

    request(tmp_path, operation, use_gpu=True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        p, "_matrix", lambda *a: pytest.fail("matrix loaded before device refusal")
    )
    with pytest.raises(p.PrivatePeakVIError, match="GPU requested"):
        p.compute(tmp_path)
    assert not (tmp_path / "latent.tsv").exists()


def test_observed_training_and_latent_tensor_evidence():
    import torch
    from torch import nn

    observer = p._device_observer(torch)
    observer.on_train_batch_start(
        None, SimpleNamespace(device=torch.device("cpu")), {"X": torch.ones(2)}, 0
    )
    trainer = SimpleNamespace(
        strategy=SimpleNamespace(root_device=torch.device("cpu")),
        num_devices=1,
        fit_loop=SimpleNamespace(
            epoch_progress=SimpleNamespace(current=SimpleNamespace(completed=1))
        ),
    )
    assert (
        p._training_evidence(
            SimpleNamespace(trainer=trainer), observer, torch, False, 1
        )["completed_epochs"]
        == 1
    )
    trainer.num_devices = 2
    with pytest.raises(p.PrivatePeakVIError, match="one-device"):
        p._training_evidence(
            SimpleNamespace(trainer=trainer), observer, torch, False, 1
        )
    encoder = nn.Identity()
    module = SimpleNamespace(device=torch.device("cpu"), z_encoder=encoder)
    model = SimpleNamespace(
        module=module,
        get_latent_representation=lambda: encoder(torch.ones((2, 2))).numpy(),
    )
    latent, evidence = p._latent_on_device(model, torch, False)
    assert (
        latent.shape == (2, 2)
        and evidence["observed_latent_device"] == "cpu"
        and evidence["latent_batches_observed"] == 1
    )
    assert len(encoder._forward_pre_hooks) == 0
    with pytest.raises(p.PrivatePeakVIError, match="requested inference device"):
        p._latent_on_device(model, torch, True)
    model.get_latent_representation = lambda: np.ones((2, 2))
    with pytest.raises(p.PrivatePeakVIError, match="no observed encoder batch"):
        p._latent_on_device(model, torch, False)
    assert len(encoder._forward_pre_hooks) == 0


@pytest.mark.parametrize(
    "operation,fallback", [("fit", False), ("project", False), ("project", True)]
)
@pytest.mark.parametrize("use_gpu", [False, True])
def test_compute_routes_train_load_and_latent_to_requested_device(
    tmp_path, monkeypatch, operation, fallback, use_gpu
):
    """Stub model methods validate arguments, not real CUDA numerical execution."""
    request(tmp_path, operation, use_gpu=use_gpu)
    calls = []
    target = "cuda:0" if use_gpu else "cpu"

    class Model:
        def __init__(self, *a, **k):
            self.module = SimpleNamespace(device=target)

        @staticmethod
        def setup_anndata(adata):
            pass

        def train(self, **kwargs):
            calls.append(("train", kwargs))

        def save(self, path, **kwargs):
            Path(path).mkdir()
            (Path(path) / "model.pt").write_bytes(b"unit-only")

        @classmethod
        def load(cls, path, **kwargs):
            calls.append(("load", kwargs))
            if fallback:
                raise RuntimeError("unit load fallback")
            return cls()

        @classmethod
        def load_query_data(cls, **kwargs):
            calls.append(("load_query_data", kwargs))
            return cls()

    scvi = SimpleNamespace(
        settings=SimpleNamespace(seed=None),
        model=SimpleNamespace(PEAKVI=Model),
        __version__="unit",
    )
    monkeypatch.setitem(sys.modules, "scvi", scvi)
    monkeypatch.setattr(p, "_select_device", lambda torch, gpu: "gpu" if gpu else "cpu")
    monkeypatch.setattr(
        p,
        "_matrix",
        lambda *a: (SimpleNamespace(n_obs=2, obs_names=np.array(["a", "b"])), 2, 2),
    )
    monkeypatch.setattr(p, "_device_observer", lambda torch: object())
    monkeypatch.setattr(
        p, "_training_evidence", lambda *a: {"observed_training_device": target}
    )
    monkeypatch.setattr(p, "_runtime_evidence", lambda *a: {"requested_device": target})

    def latent(model, torch, gpu):
        calls.append(("latent", gpu))
        return np.ones((2, 2)), dict(
            observed_latent_device=target,
            latent_batches_observed=1,
            model_device=target,
        )

    monkeypatch.setattr(p, "_latent_on_device", latent)
    if operation == "project":
        (tmp_path / "model_input").mkdir()
        (tmp_path / "model_input/model.pt").write_bytes(b"unit-only")
    result = p.compute(tmp_path)
    assert result["effective_params"]["use_gpu"] is use_gpu
    assert result["observed_latent_device"] == target
    route = calls[0][1]
    assert route["accelerator"] == ("gpu" if use_gpu else "cpu")
    if operation == "fit":
        assert route["devices"] == 1
    else:
        assert route["device"] == 1 and result["model_load_device"] == target
        if fallback:
            assert calls[1][0] == "load_query_data"
            assert calls[1][1]["accelerator"] == route["accelerator"]
            assert calls[1][1]["device"] == 1
            assert result["model_load_method"] == "load_query_data"
        assert not any(x[0] == "train" for x in calls)
        assert (tmp_path / "model_input/model.pt").read_bytes() == b"unit-only"
    assert calls[-1] == ("latent", use_gpu)
