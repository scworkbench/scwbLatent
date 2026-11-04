"""Frozen scVI query over private authenticated files; no bundle authority."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import numpy as np

from peakvi_private import (_closed, _int, _latent, _matrix, _model_tree,
                            _stage_path, _select_device, _runtime_evidence)

SCHEMA = 'scwblatent.scvi_query_private.v1'


class PrivateScVIQueryError(ValueError):
    pass


def _request(stage):
    value = json.loads(_stage_path(stage, 'request.json', kind='file').read_text())
    required = {'schema', 'operation', 'chunks', 'features', 'n_latent',
                'model_input_dir', 'query_batch_size', 'sampling_seed',
                'posterior_samples', 'decode'}
    _closed(value, required | {'use_gpu'}, 'scVI query request')
    if set(value) - {'use_gpu'} != required or value['schema'] != SCHEMA or value['operation'] != 'project':
        raise PrivateScVIQueryError('unsupported or incomplete frozen query request')
    value['use_gpu'] = value.get('use_gpu', False)
    if type(value['use_gpu']) is not bool:
        raise PrivateScVIQueryError('use_gpu must be boolean')
    if type(value['decode']) is not bool:
        raise PrivateScVIQueryError('decode must be boolean')
    for name, low, high in [('n_latent', 2, 1024), ('query_batch_size', 1, 512),
                            ('sampling_seed', 0, 2**31-1), ('posterior_samples', 1, 1000)]:
        value[name] = _int(value[name], name, low, high)
    return value


def _seed(seed):
    import scvi
    import torch
    scvi.settings.seed = seed
    torch.manual_seed(seed)
    np.random.seed(seed)


def _infer(model, adata, request):
    """One model load, bounded encoder batches and one-draw-at-a-time decoder batches.

    Separate latent and decoder calls are intentional: latent is the posterior mean,
    decoded expression is the arithmetic mean of per-cell posterior decodes.
    """
    import torch
    model.module.eval()
    before = {key: value.detach().cpu().clone()
              for key, value in model.module.state_dict().items()}
    _seed(request['sampling_seed'])
    with torch.inference_mode():
        latent = np.asarray(model.get_latent_representation(
            adata=adata, give_mean=True, batch_size=request['query_batch_size']), dtype=float)
        expression = None
        if request['decode']:
            # Reset the seed so posterior sampling is independent of whether latent
            # mean extraction internally consumes RNG in this scvi-tools version.
            _seed(request['sampling_seed'])
            expression = np.zeros((adata.n_obs, adata.n_vars), dtype=np.float64)
            # n_samples=1 avoids the API's samples x all-query-cells x genes
            # allocation. Accumulate normalized draws before any log transform.
            for _ in range(request['posterior_samples']):
                draw = np.asarray(model.get_normalized_expression(
                    adata=adata, library_size=1, n_samples=1, return_mean=True,
                    return_numpy=True, batch_size=request['query_batch_size'],
                    transform_batch=None, gene_list=None), dtype=np.float64)
                if draw.shape != expression.shape or not np.isfinite(draw).all() or (draw < 0).any():
                    raise PrivateScVIQueryError('decoded expression is invalid')
                expression += draw / request['posterior_samples']
    after = model.module.state_dict()
    if set(after) != set(before) or any(not torch.equal(before[k], after[k].detach().cpu()) for k in before):
        raise PrivateScVIQueryError('query changed fitted module state')
    if latent.shape != (adata.n_obs, request['n_latent']) or not np.isfinite(latent).all():
        raise PrivateScVIQueryError('query latent axis differs from model')
    if expression is not None and not np.allclose(expression.sum(axis=1), 1, atol=1e-5, rtol=1e-5):
        raise PrivateScVIQueryError('decoded expression does not sum to one on fitted features')
    return latent, expression


@contextmanager
def _observe_inference(model, request):
    """Observe actual tensors after scvi's data movement, without changing inference."""
    import torch
    expected = torch.device('cuda:0' if request['use_gpu'] else 'cpu')
    if model.module.device != expected or model.device != expected:
        raise PrivateScVIQueryError('model differs from requested inference device')
    evidence = dict(model_device=str(model.module.device),
                    observed_encoder_device=None, encoder_batches_observed=0,
                    observed_decoder_device=None, decoder_batches_observed=0)

    def devices(value):
        if isinstance(value, torch.Tensor):
            return {value.device}
        if isinstance(value, dict):
            return set().union(*(devices(x) for x in value.values()))
        if isinstance(value, (tuple, list)):
            return set().union(*(devices(x) for x in value))
        return set()

    def observe(label):
        def hook(module, args, kwargs):
            if devices((args, kwargs)) != {expected}:
                raise PrivateScVIQueryError(label + ' tensors differ from requested device')
            evidence['observed_' + label + '_device'] = str(expected)
            evidence[label + '_batches_observed'] += 1
        return hook

    handles = []
    try:
        handles.append(model.module.z_encoder.register_forward_pre_hook(
            observe('encoder'), with_kwargs=True))
        handles.append(model.module.decoder.register_forward_pre_hook(
            observe('decoder'), with_kwargs=True))
        yield evidence
        if evidence['encoder_batches_observed'] < 1:
            raise PrivateScVIQueryError('no observed encoder batch')
        if request['decode'] and evidence['decoder_batches_observed'] < 1:
            raise PrivateScVIQueryError('no observed decoder batch')
        if not request['decode'] and evidence['decoder_batches_observed'] != 0:
            raise PrivateScVIQueryError('latent-only query unexpectedly decoded')
        if model.module.device != expected or model.device != expected:
            raise PrivateScVIQueryError('model changed inference device')
    finally:
        for handle in handles:
            handle.remove()


def compute(stage):
    if stage.is_symlink():
        raise PrivateScVIQueryError('private stage must not be linked')
    stage = stage.resolve(strict=True)
    request = _request(stage)
    import torch
    accelerator = _select_device(torch, request['use_gpu'])
    adata, nnz, largest = _matrix(stage, request)
    if adata.X.nnz and not np.equal(adata.X.data, np.rint(adata.X.data)).all():
        raise PrivateScVIQueryError('query requires integer counts')
    if np.any(np.asarray(adata.X.sum(axis=1)).ravel() <= 0):
        raise PrivateScVIQueryError('query requires positive feature-library sums')
    import scvi
    import torch
    model_dir, files_before = _model_tree(stage, request['model_input_dir'])
    # Ordinary load transfers the saved registry without scArches adaptation.
    # No load_query_data fallback: incompatible metadata/categories must fail.
    model = scvi.model.SCVI.load(str(model_dir), adata=adata,
                                accelerator=accelerator, device=1)
    setup = model.registry_.get('setup_args', {})
    if any(setup.get(key) for key in ['batch_key', 'labels_key',
             'categorical_covariate_keys', 'continuous_covariate_keys']):
        raise PrivateScVIQueryError('frozen query currently supports models without batch, labels or covariates only')
    if list(adata.var_names) != list(model.adata.var_names) or model.module.n_latent != request['n_latent']:
        raise PrivateScVIQueryError('model feature or latent axis differs')
    model_load_device = str(model.module.device)
    with _observe_inference(model, request) as evidence:
        latent, expression = _infer(model, adata, request)
    _, files_after = _model_tree(stage, request['model_input_dir'])
    if files_after != files_before:
        raise PrivateScVIQueryError('query changed saved model bytes')
    latent_path, latent_sha = _latent(stage, adata.obs_names.tolist(), latent)
    expression_sha = None
    if expression is not None:
        path = stage / 'normalized_expression.tsv'
        if path.exists() or path.is_symlink():
            raise PrivateScVIQueryError('decoded output already exists')
        np.savetxt(path, expression.T, delimiter='\t', fmt='%.17g')
        expression_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return {'schema': SCHEMA, 'status': 'ok', 'operation': 'project', 'trained': False,
            'model_load_method': 'SCVI.load', 'model_state_unchanged': True,
            'model_files_unchanged': True, 'latent_path': latent_path,
            'latent_sha256': latent_sha, 'latent_rows': adata.n_obs,
            'latent_columns': request['n_latent'], 'decode': request['decode'],
            'expression_sha256': expression_sha, 'n_features': adata.n_vars,
            'query_batch_size': request['query_batch_size'],
            'sampling_seed': request['sampling_seed'],
            'posterior_samples': request['posterior_samples'] if request['decode'] else 0,
            'posterior_policy': 'mean_of_sequential_single_sample_normalized_draws',
            'library_size': 1, 'feature_denominator': 'complete_fitted_feature_axis',
            'gene_likelihood': model.module.gene_likelihood,
            'latent_distribution': model.module.latent_distribution,
            'use_observed_lib_size': bool(model.module.use_observed_lib_size),
            'transform_batch': None, 'matrix_nnz': nnz,
            'largest_input_chunk_cells': largest, 'scvi_version': scvi.__version__,
            'torch_version': torch.__version__,
            'anndata_version': importlib.metadata.version('anndata'),
            'inference_device': str(model.device),
            'use_gpu': request['use_gpu'],
            'model_load_device': model_load_device,
            **_runtime_evidence(torch, request['use_gpu']), **evidence}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage-root', required=True, type=Path)
    stage = parser.parse_args().stage_root
    if stage.is_symlink():
        raise PrivateScVIQueryError('private stage must not be linked')
    stage = stage.resolve(strict=True)
    if (stage / 'response.json').exists() or (stage / 'response.json').is_symlink():
        raise PrivateScVIQueryError('response already exists')
    try:
        result = compute(stage)
        temporary = stage / '.response.tmp'
        with temporary.open('x') as stream:
            json.dump(result, stream, allow_nan=False)
        os.replace(temporary, stage / 'response.json')
    except BaseException:
        for name in ['.response.tmp', 'latent.tsv', 'normalized_expression.tsv']:
            (stage / name).unlink(missing_ok=True)
        raise


if __name__ == '__main__':
    main()
