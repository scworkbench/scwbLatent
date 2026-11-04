"""Focused private query policy tests; real saved-model oracle is separate."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / 'inst' / 'python'))
import scvi_query_private as query
from scvi_query_private import _request
from unittest.mock import patch
from types import SimpleNamespace


def request():
    return dict(schema='scwblatent.scvi_query_private.v1', operation='project',
                chunks=[dict(matrix='counts.mtx', cells='cells.txt')], features='features.txt',
                n_latent=2, model_input_dir='model_input', query_batch_size=4,
                sampling_seed=29, posterior_samples=20, decode=True, use_gpu=False)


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


class TestFrozenQueryDevicePolicy(unittest.TestCase):
    def test_boolean_selection_and_legacy_cpu_default(self):
        for gpu in [False, True, 'omitted']:
            with tempfile.TemporaryDirectory() as root:
                stage=Path(root);value=request()
                if gpu=='omitted':value.pop('use_gpu')
                else:value['use_gpu']=gpu
                (stage/'request.json').write_text(json.dumps(value))
                self.assertIs(_request(stage)['use_gpu'],False if gpu=='omitted' else gpu)
        for bad in [None,0,1,'true',[],{}]:
            with self.subTest(bad=bad),tempfile.TemporaryDirectory() as root:
                stage=Path(root);(stage/'request.json').write_text(json.dumps(request()|dict(use_gpu=bad)))
                with self.assertRaisesRegex(ValueError,'use_gpu must be boolean'):_request(stage)

    def test_gpu_unavailable_before_matrix_for_both_operations(self):
        import torch
        for decode in [False,True]:
            with tempfile.TemporaryDirectory() as root:
                stage=Path(root);(stage/'request.json').write_text(json.dumps(request()|dict(decode=decode,use_gpu=True)))
                with patch.object(torch.cuda,'is_available',return_value=False),patch.object(query,'_matrix',side_effect=AssertionError('matrix read before refusal')) as matrix:
                    with self.assertRaisesRegex(ValueError,'GPU requested'):
                        query.compute(stage)
                    matrix.assert_not_called()
                self.assertFalse((stage/'latent.tsv').exists())
                self.assertFalse((stage/'normalized_expression.tsv').exists())

    def test_unusable_requested_gpu_has_no_cpu_fallback(self):
        import torch
        for decode in [False,True]:
            with tempfile.TemporaryDirectory() as root:
                stage=Path(root);(stage/'request.json').write_text(json.dumps(request()|dict(decode=decode,use_gpu=True)))
                with patch.object(torch.cuda,'is_available',return_value=True),patch.object(torch.cuda,'device_count',return_value=1),patch.object(torch,'empty',side_effect=RuntimeError('unit inaccessible GPU')),patch.object(query,'_matrix',side_effect=AssertionError('CPU fallback loaded matrix')) as matrix:
                    with self.assertRaisesRegex(ValueError,'GPU requested.*unusable'):query.compute(stage)
                    matrix.assert_not_called()

    def model(self):
        import torch
        return SimpleNamespace(device=torch.device('cpu'),module=SimpleNamespace(
            device=torch.device('cpu'),z_encoder=torch.nn.Identity(),decoder=torch.nn.Identity()))

    def check_clean(self,model):
        for module in [model.module.z_encoder,model.module.decoder]:
            self.assertEqual(len(module._forward_pre_hooks),0)
            self.assertEqual(len(module._forward_pre_hooks_with_kwargs),0)

    def test_actual_cpu_encoder_decoder_observations(self):
        import torch
        for decode in [False,True]:
            model=self.model()
            with query._observe_inference(model,request()|dict(decode=decode)) as evidence:
                model.module.z_encoder(torch.ones(2,3))
                if decode:model.module.decoder(torch.ones(2,3))
            self.assertEqual(evidence['observed_encoder_device'],'cpu')
            self.assertEqual(evidence['encoder_batches_observed'],1)
            self.assertEqual(evidence['observed_decoder_device'],'cpu' if decode else None)
            self.assertEqual(evidence['decoder_batches_observed'],int(decode))
            self.check_clean(model)

    def test_missing_or_wrong_device_observations_and_cleanup(self):
        import torch
        for mode,pattern in [('no_encoder','no observed encoder'),('no_decoder','no observed decoder'),('wrong_encoder','encoder tensors differ'),('wrong_decoder','decoder tensors differ'),('unexpected_decoder','unexpectedly decoded')]:
            with self.subTest(mode=mode):
                model=self.model()
                with self.assertRaisesRegex(ValueError,pattern):
                    with query._observe_inference(model,request()|dict(decode=mode!='unexpected_decoder')):
                        if mode!='no_encoder':model.module.z_encoder(torch.ones(2,3,device='meta' if mode=='wrong_encoder' else 'cpu'))
                        if mode not in ['no_encoder','no_decoder']:model.module.decoder(torch.ones(2,3,device='meta' if mode=='wrong_decoder' else 'cpu'))
                self.check_clean(model)
        model=self.model()
        with self.assertRaisesRegex(RuntimeError,'injected inference failure'):
            with query._observe_inference(model,request()):raise RuntimeError('injected inference failure')
        self.check_clean(model)

    def test_model_must_be_on_requested_device_before_inference(self):
        model=self.model()
        with self.assertRaisesRegex(ValueError,'model differs'):
            with query._observe_inference(model,request()|dict(use_gpu=True)):pass
        self.check_clean(model)


if __name__ == '__main__':
    unittest.main(verbosity=2)
