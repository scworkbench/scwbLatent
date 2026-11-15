"""Validate emitted metadata through the real private pandas decoder."""
import importlib.util
import json
from pathlib import Path
import struct
import sys
import numpy as np

root, module_dir = map(Path, sys.argv[1:])
sys.path.insert(0, str(module_dir))
import scvi_private as core
snapshot = json.loads((root / "metadata.json").read_text())
request = dict(metadata="metadata.json", batch_key=None,
               categorical_covariates=[], continuous_covariates=["quality"])
cells = snapshot["cell_id"]
obs = core._metadata(root, request, cells)
assert obs.index.tolist() == cells
assert obs["quality"].to_numpy(dtype="<f8").tobytes() == (root / "expected.f64").read_bytes()
# Nullable transport retains every slot, while training still refuses missing
# covariates. No encoding fix can silently fill or drop those observations.
for name in ["mixed_metadata.json", "allnull_metadata.json"]:
    data = json.loads((root / name).read_text())
    values = data["fields"][0]["values"]
    assert len(values) == len(cells)
    if name.startswith("allnull"):
        assert values == [None] * len(cells)
    else:
        assert [i for i, value in enumerate(values) if value is None] == list(range(0, len(cells), 2))
    request["metadata"] = name
    try:
        core._metadata(root, request, cells)
    except core.PrivateScVIError as exc:
        assert "observed covariate" in str(exc)
    else:
        raise AssertionError("missing covariates were silently accepted")
request.update(metadata="empty_metadata.json", continuous_covariates=[])
empty = core._metadata(root, request, cells)
assert empty.shape == (len(cells), 0)
request.update(metadata="categorical_metadata.json", categorical_covariates=["label"])
labels = core._metadata(root, request, cells)["label"].tolist()
expected_labels = ["NA", "NaN", "Inf", "β", 'quote"', "line\nx"]
assert labels == [expected_labels[i % len(expected_labels)] for i in range(len(cells))]
print("METADATA_BINARY64_AND_NULL_POLICY_PASS")
