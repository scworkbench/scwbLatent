"""Focused private query policy tests; real saved-model oracle is separate."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / 'inst' / 'python'))
from scvi_query_private import _request


def request():
    return dict(schema='scwblatent.scvi_query_private.v1', operation='project',
                chunks=[dict(matrix='counts.mtx', cells='cells.txt')], features='features.txt',
                n_latent=2, model_input_dir='model_input', query_batch_size=4,
                sampling_seed=29, posterior_samples=20, decode=True)


class TestFrozenQueryPolicy(unittest.TestCase):
    def test_rejects_training_fields_and_invalid_sampling_policy(self):
        for change in [dict(operation='fit'), dict(train=True), dict(query_batch_size=513),
                       dict(posterior_samples=0), dict(sampling_seed=-1), dict(decode='yes')]:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as root:
                stage = Path(root)
                (stage / 'request.json').write_text(json.dumps(request() | change))
                with self.assertRaises(ValueError):
                    _request(stage)

    def test_closed_query_policy_roundtrips(self):
        with tempfile.TemporaryDirectory() as root:
            stage = Path(root)
            value = request()
            (stage / 'request.json').write_text(json.dumps(value))
            self.assertEqual(_request(stage), value)


if __name__ == '__main__':
    unittest.main(verbosity=2)
