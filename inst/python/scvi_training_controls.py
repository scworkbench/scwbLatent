"""Invocation-local training observation; no bundle or model-registry authority."""
from __future__ import annotations

import json
import functools
import math
from collections import deque

import numpy as np

CONTROL_DEFAULTS = dict(training_partition='legacy', batch_size=None,
                        max_optimizer_steps=None, kl_warmup_steps=None)


def validate_controls(request, n_cells=None):
    controls = {name: request.get(name, default) for name, default in CONTROL_DEFAULTS.items()}
    if controls['training_partition'] not in ('legacy', 'all'):
        raise ValueError('training_partition must be legacy or all')
    for name, minimum, maximum in [('batch_size', 2, 65536),
                                    ('max_optimizer_steps', 1, 10000000),
                                    ('kl_warmup_steps', 0, 10000000)]:
        value = controls[name]
        if value is not None and (type(value) is not int or not minimum <= value <= maximum):
            raise ValueError(f'{name} must be null or an integer in [{minimum}, {maximum}]')
    if request['early_stopping'] and (controls['training_partition'] == 'all' or
                                      controls['max_optimizer_steps'] is not None):
        raise ValueError('all-training and optimizer-step budgets require early_stopping=false')
    if n_cells is not None and controls['training_partition'] == 'all':
        batch = controls['batch_size'] or 128
        if n_cells < 2 or n_cells % batch == 1:
            raise ValueError('all-training requires at least two cells and no singleton final batch')
        steps_per_epoch = math.ceil(n_cells / batch)
        if controls['max_optimizer_steps'] is not None and controls['max_optimizer_steps'] < steps_per_epoch:
            raise ValueError('all-training step budget must cover at least one complete epoch')
    return controls


def train_kwargs(request):
    """Omitted controls do not add or override historical backend kwargs."""
    controls = validate_controls(request)
    kwargs = {}
    plan = {'lr': request['lr']}
    if controls['training_partition'] == 'all':
        kwargs.update(train_size=1.0, validation_size=0.0, shuffle_set_split=False)
    if controls['batch_size'] is not None:
        kwargs['batch_size'] = controls['batch_size']
    if controls['max_optimizer_steps'] is not None:
        kwargs['max_steps'] = controls['max_optimizer_steps']
    if controls['kl_warmup_steps'] is not None:
        plan.update(n_epochs_kl_warmup=None, n_steps_kl_warmup=controls['kl_warmup_steps'])
    return kwargs, plan


def instrument(model, torch, cells, request, device_observer_factory):
    """Tag the exact Subset rows actually delivered to backward batches.

    The proxy reuses scvi's loader dataset/sampler/kwargs. Extra row tags are not
    registered model inputs/covariates. They are removed before module.forward.
    Membership accounting is O(cells). Detailed trace is bounded, including a
    small prefix/suffix for historical defaults, not a per-cell/per-step history.
    """
    from torch.utils.data import DataLoader, Dataset, Subset
    controls = validate_controls(request, len(cells))
    row_tag = '_scwblatent_training_row_index'
    original_splitter = model._data_splitter_cls
    original_loss = model.module.loss
    base_observer = type(device_observer_factory(torch))

    class Observer(base_observer):
        def __init__(self):
            super().__init__()
            self.counts = np.zeros(len(cells), dtype=np.int64)
            self.first = np.full(len(cells), -1, dtype=np.int64)
            self.last = np.full(len(cells), -1, dtype=np.int64)
            self.partitions = None
            self.active = None
            self.before_optimizer_events = 0
            self.epoch_batches = {}
            self.expected_batches = None
            self.trace = {}
            self.tail = deque(maxlen=8)
            self.actual_batch_size = None

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            super().on_train_batch_start(trainer, pl_module, batch, batch_idx)
            if row_tag not in batch:
                raise ValueError('training batch lacks observed row identity')
            ids = batch.pop(row_tag).detach().cpu().numpy().astype(np.int64)
            if ids.ndim != 1 or not len(ids) or np.any(ids < 0) or np.any(ids >= len(cells)):
                raise ValueError('observed training row axis is invalid')
            if self.partitions is None or not np.isin(ids, self.partitions['train']).all():
                raise ValueError('backward batch includes a cell outside its training partition')
            self.active = dict(global_step_before=int(trainer.global_step),
                epoch=int(trainer.current_epoch), batch_index=int(batch_idx),
                cell_indices=ids, kl_weight=None, gradient_tensors=0)

        def on_before_optimizer_step(self, trainer, pl_module, optimizer):
            if self.active is None or self.active['kl_weight'] is None:
                raise ValueError('optimizer update lacks an observed training loss')
            gradients = sum(p.grad is not None for group in optimizer.param_groups for p in group['params'])
            if gradients == 0:
                raise ValueError('optimizer update has no backward-produced gradients')
            self.active['gradient_tensors'] = gradients
            self.before_optimizer_events += 1

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            value = self.active
            after = int(trainer.global_step)
            if value is None or value['gradient_tensors'] == 0 or after != value['global_step_before'] + 1:
                raise ValueError('training batch did not complete exactly one optimizer update')
            ids = value.pop('cell_indices')
            np.add.at(self.counts, ids, 1)
            new = ids[self.first[ids] < 0]
            self.first[new] = after
            self.last[ids] = after
            self.epoch_batches[value['epoch']] = self.epoch_batches.get(value['epoch'], 0) + 1
            value.update(global_step_after=after, batch_cells=len(ids),
                         cell_indices_json=json.dumps(ids.tolist(), separators=(',', ':')))
            budget = controls['max_optimizer_steps']
            warmup = controls['kl_warmup_steps']
            keep = (budget is not None and budget <= 1024) or after <= 8
            if warmup is not None and value['global_step_before'] in {0, warmup//2, max(0,warmup-1),warmup,warmup+1}:
                keep = True
            if keep:
                self.trace[after] = value
            self.tail.append(value)
            self.active = None

    observer = Observer()

    class TaggedDataset(Dataset):
        def __init__(self, source):
            if not isinstance(source, Subset):
                raise ValueError('unsupported scVI training dataset: expected indexed Subset')
            self.source = source
            self.row_indices = np.asarray(source.indices, dtype=np.int64)
        def __len__(self):
            return len(self.source)
        def __getitem__(self, indexes):
            values = self.source[indexes]
            if row_tag in values:
                raise ValueError('training row tag collides with registered data')
            values[row_tag] = self.row_indices[indexes]
            return values

    class ObservedSplitter(original_splitter):
        def setup(self, stage=None):
            super().setup(stage)
            partition = dict(train=np.asarray(self.train_idx,dtype=np.int64),
                             validation=np.asarray(self.val_idx,dtype=np.int64),
                             test=np.asarray(self.test_idx,dtype=np.int64))
            if observer.partitions is not None and any(not np.array_equal(partition[k],observer.partitions[k]) for k in partition):
                raise ValueError('training partition changed during setup')
            observer.partitions = partition
            batch = int(self.data_loader_kwargs.get('batch_size') or 128)
            observer.actual_batch_size = batch
            batches = len(partition['train']) // batch if self.drop_last else math.ceil(len(partition['train']) / batch)
            observer.expected_batches = batches
            budget = controls['max_optimizer_steps']
            if budget is not None and budget > request['max_epochs'] * batches:
                raise ValueError('max_optimizer_steps cannot be reached within max_epochs')
        def train_dataloader(self):
            standard = super().train_dataloader()
            if standard.num_workers != 0:
                raise ValueError('training observation currently requires zero dataloader workers')
            return DataLoader(TaggedDataset(standard.dataset), **standard.kwargs)

    @functools.wraps(original_loss)
    def observed_loss(*args, **kwargs):
        if observer.active is not None and torch.is_grad_enabled():
            weight = kwargs.get('kl_weight', 1.0)
            observer.active['kl_weight'] = float(weight.detach().cpu()) if isinstance(weight,torch.Tensor) else float(weight)
        return original_loss(*args, **kwargs)

    model._data_splitter_cls = ObservedSplitter
    model.module.loss = observed_loss

    def restore():
        model._data_splitter_cls = original_splitter
        model.module.loss = original_loss
    return observer, restore


def evidence(model, observer, cells, request):
    steps = int(model.trainer.global_step)
    if steps < 1 or observer.before_optimizer_events != steps or int(observer.counts.sum()) < 1:
        raise ValueError('optimizer-step and observed backward counts disagree')
    budget = request.get('max_optimizer_steps')
    if budget is not None and steps != budget:
        raise ValueError('actual optimizer updates differ from requested step budget')
    partitions = observer.partitions
    positions = {}
    for name, indices in partitions.items():
        positions.update({int(index):(name,pos) for pos,index in enumerate(indices)})
    if set(positions) != set(range(len(cells))):
        raise ValueError('actual training/validation/test partition does not cover admitted cells')
    memberships = [dict(cell_id=cell, admitted_index=i, partition=positions[i][0],
        partition_index=positions[i][1], gradient_batches=int(observer.counts[i]),
        first_optimizer_update=int(observer.first[i]),last_optimizer_update=int(observer.last[i]))
        for i,cell in enumerate(cells)]
    if request.get('training_partition','legacy') == 'all' and any(x['partition']!='train' or x['gradient_batches']<1 for x in memberships):
        raise ValueError('all-training policy did not expose every admitted cell to backward')
    traces = dict(observer.trace)
    traces.update({x['global_step_after']:x for x in observer.tail})
    complete = sum(count == observer.expected_batches for count in observer.epoch_batches.values())
    partial = sum(count < observer.expected_batches for count in observer.epoch_batches.values())
    if any(count > observer.expected_batches for count in observer.epoch_batches.values()):
        raise ValueError('observed epoch batches exceed the loader schedule')
    return dict(actual_optimizer_steps=steps, training_membership=memberships,
        optimization_trace=[traces[k] for k in sorted(traces)],
        trace_policy='all_when_explicit_budget_le_1024_else_first8_last8_and_step_KL_boundaries',
        assigned_training_cells=len(partitions['train']),assigned_validation_cells=len(partitions['validation']),
        assigned_test_cells=len(partitions['test']),gradient_covered_cells=int((observer.counts>0).sum()),
        fully_traversed_epochs=complete,partial_epochs=partial,
        observed_epoch_batches=[dict(epoch=k,batches=v) for k,v in sorted(observer.epoch_batches.items())],
        effective_batch_size=observer.actual_batch_size,
        effective_partition_policy=request.get('training_partition','legacy'))
