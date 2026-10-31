"""Small pure-policy guards; real optimizer/KL/coverage checks are separate."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]/'inst'/'python'))
from scvi_training_controls import validate_controls,train_kwargs

class Controls(unittest.TestCase):
    def test_legacy_omits_new_backend_kwargs(self):
        self.assertEqual(train_kwargs(dict(early_stopping=True,lr=0.001)), ({},{'lr':0.001}))
    def test_step_controls_select_actual_backend_controls(self):
        extra,plan=train_kwargs(dict(early_stopping=False,lr=0.001,training_partition='all',
            batch_size=4,max_optimizer_steps=7,kl_warmup_steps=3))
        self.assertEqual(extra,dict(train_size=1.0,validation_size=0.0,shuffle_set_split=False,
            batch_size=4,max_steps=7))
        self.assertEqual(plan,dict(lr=0.001,n_epochs_kl_warmup=None,n_steps_kl_warmup=3))
    def test_zero_warmup_disables_epoch_warmup(self):
        self.assertEqual(train_kwargs(dict(early_stopping=False,lr=0.001,kl_warmup_steps=0))[1],
            dict(lr=0.001,n_epochs_kl_warmup=None,n_steps_kl_warmup=0))
    def test_rejects_incompatible_or_invalid_controls(self):
        base=dict(early_stopping=False,lr=0.001)
        for change in [dict(batch_size=1),dict(batch_size=True),dict(max_optimizer_steps=0),
            dict(kl_warmup_steps=-1),dict(training_partition='guessed'),
            dict(training_partition='all',early_stopping=True),
            dict(max_optimizer_steps=3,early_stopping=True)]:
            with self.subTest(change=change),self.assertRaises(ValueError):
                validate_controls(base|change)
    def test_all_training_rejects_uncovered_budget_and_singleton_tail(self):
        for n,budget in [(9,5),(12,2)]:
            with self.subTest(n=n),self.assertRaises(ValueError):
                validate_controls(dict(early_stopping=False,training_partition='all',
                    batch_size=4,max_optimizer_steps=budget),n)

class ObservationSignature(unittest.TestCase):
    def test_loss_signature_and_invocation_restoration(self):
        import inspect
        import numpy as np
        import anndata as ad
        import scvi,torch
        from scvi_private import _device_observer
        from scvi_training_controls import instrument
        a=ad.AnnData(np.ones((2,4),dtype=np.float32))
        scvi.model.SCVI.setup_anndata(a)
        model=scvi.model.SCVI(a,n_latent=2,n_hidden=4,n_layers=1)
        loss_before=model.module.loss
        splitter_before=model._data_splitter_cls
        registry_before=set(model.adata_manager.data_registry.keys())
        before=inspect.signature(loss_before)
        observer,restore=instrument(model,torch,['a','b'],dict(early_stopping=False,
            training_partition='all',batch_size=2,max_optimizer_steps=1,max_epochs=2),
            _device_observer)
        try:
            self.assertEqual(inspect.signature(model.module.loss),before)
            self.assertIn('kl_weight',inspect.signature(model.module.loss).parameters)
            self.assertEqual(set(model.adata_manager.data_registry.keys()),registry_before)
        finally:
            restore()
        self.assertEqual(model.module.loss,loss_before)
        self.assertIs(model._data_splitter_cls,splitter_before)

if __name__=='__main__':
    unittest.main(verbosity=2)
