"""The batch reader must preserve cell identity independently of matrix shape."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "inst/python"))
import peakvi_private as peak


def test_ordered_batch_snapshot(tmp_path):
    cells = ["c10", "c2", "c1"]
    adata = SimpleNamespace(obs_names=np.asarray(cells), n_obs=3)
    request = {"batch_key": "sample", "operation": "fit"}
    field = dict(parameter="batch_key", name="sample", value_type="categorical",
                 values=["b", "a", "b"])
    snapshot = dict(schema="scworkbench.ordered_cell_metadata.snapshot.v1",
                    matrix_input="matrix", cell_id=cells, cell_count=3, fields=[field])

    def read(data):
        (tmp_path / "cell_metadata.json").write_text(json.dumps(data), encoding="utf-8")
        return peak._batch_labels(tmp_path, request, adata)

    assert read(snapshot) == ["b", "a", "b"]
    for change in (
        dict(cell_id=cells[::-1]), dict(matrix_input="query_matrix"),
        dict(fields=[field, field]), dict(fields=[dict(field, name="other")]),
        dict(fields=[dict(field, values=["a", None, "b"])]),
        dict(fields=[dict(field, values=["a", " ", "b"])]),
        dict(fields=[dict(field, value_type="continuous")]),
    ):
        with pytest.raises(peak.PrivatePeakVIError):
            read(dict(snapshot, **change))
