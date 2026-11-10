"""Loss-gradient, legacy training, isolation, and exact recovery regressions."""
import contextlib
import copy
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from residual_dynamics_completed import train as legacy
from residual_dynamics_completed import losses
from residual_dynamics_completed.config import ROOT, configuration, load_config
from residual_dynamics_completed.data import make_store, evaluation_references, load_manifest
from residual_dynamics_completed.models import create_model
from residual_dynamics_completed.ablation import trainer
from residual_dynamics_completed.ablation.objective import objective_loss
from residual_dynamics_completed.ablation.protocol import MODELS, SEEDS, VARIANTS, tasks, inventory, checked_summary
from residual_dynamics_completed.ablation.reporting import statistics, METRICS


class Ablation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        legacy.seed_all()
        cls.store=make_store("validation",33)
        cls.refs=evaluation_references(cls.store,16)
        cls.manifest=load_manifest()
        cls.batch=cls.store.make_batch(cls.refs[:4],torch.device("cpu"))
        cls.cfg=copy.deepcopy(configuration())
        cls.cfg["batch_size"]=8
        for stage in cls.cfg["stages"]:
            stage.update(epochs=2,steps=1)

    def test_loss_values_gradients_and_disabled_terms(self):
        for name in MODELS:
            for variant,(integral,rollout) in VARIANTS.items():
                for stage_weight in (0.,.5):
                    with self.subTest(model=name,variant=variant,weight=stage_weight):
                        legacy.seed_all(7)
                        model=create_model(name,self.manifest)
                        # Nonzero final-layer and residual coefficients exercise all gradients.
                        with torch.no_grad():
                            for parameter in model.parameters():
                                if parameter.requires_grad:
                                    parameter.uniform_(-.01,.01)
                        model.project()
                        enabled_weight=stage_weight if rollout else 0.
                        expected=.25*F.smooth_l1_loss(model(self.batch.features),self.batch.residual_target,beta=.02)
                        if integral:
                            expected=losses._integral_loss(model,self.batch,load_config())+expected
                        if enabled_weight:
                            expected=expected+enabled_weight*losses._rollout_loss(model,self.batch)
                        expected=expected+model.regularization()
                        expected.backward()
                        grads={k:p.grad.clone() for k,p in model.named_parameters() if p.grad is not None}
                        model.zero_grad(set_to_none=True)
                        with contextlib.ExitStack() as stack:
                            if not integral:
                                stack.enter_context(patch.object(losses,"_integral_loss",side_effect=AssertionError("disabled integral called")))
                            if not enabled_weight:
                                stack.enter_context(patch("residual_dynamics_completed.ablation.objective._rollout_loss",side_effect=AssertionError("disabled rollout called")))
                                stack.enter_context(patch.object(losses,"_rollout_loss",side_effect=AssertionError("disabled rollout called")))
                            actual=objective_loss(model,self.batch,load_config(),variant=variant,rollout_weight=stage_weight)
                            actual.backward()
                        torch.testing.assert_close(actual,expected,rtol=1e-10,atol=1e-12)
                        for k,p in model.named_parameters():
                            if k in grads:
                                torch.testing.assert_close(p.grad,grads[k],rtol=1e-10,atol=1e-12)

    def run_new(self,root,name,variant,stop_after=None,seed=7):
        cfg=copy.deepcopy(self.cfg);cfg["seed"]=seed
        if not VARIANTS[variant][1]:
            for stage in cfg["stages"]:
                stage["rollout_weight"]=0
        calls=0;save=trainer.save_checkpoint
        def interrupt(path,payload):
            nonlocal calls
            save(path,payload);calls+=1
            if calls==stop_after:
                raise InterruptedError("injected epoch-boundary failure")
        def execute(resume=False):
            trainer.fit(name,variant,cfg,root,{"test":"fixed"},self.store,self.store,self.refs,resume=resume)
        with contextlib.redirect_stdout(io.StringIO()):
            if stop_after is not None:
                with patch.object(trainer,"save_checkpoint",side_effect=interrupt):
                    with self.assertRaises(InterruptedError):
                        execute()
                with self.assertRaises(RuntimeError):
                    execute()
                execute(resume=True)
            else:
                execute()
            # Completed invocation must not train again.
            with patch.object(trainer,"objective_loss",side_effect=AssertionError("completed rerun")):
                execute()
        return torch.load(root/"best.pt",weights_only=False),json.loads((root/"history.json").read_text())

    def test_exact_resume_matrix_and_legacy_isolation(self):
        before=inventory()
        with tempfile.TemporaryDirectory() as temp:
            for name in MODELS:
                for variant in VARIANTS:
                    with self.subTest(model=name,variant=variant):
                        root=Path(temp)/name/variant
                        full,hist=self.run_new(root/"full",name,variant,seed=17)
                        self.assertEqual({h["stage"] for h in hist},{"stage1","stage2"})
                        for boundary in (1,2):
                            resumed,rhist=self.run_new(root/f"resume{boundary}",name,variant,boundary,seed=17)
                            self.assertEqual(hist,rhist)
                            self.assertEqual(full["best_epoch"],resumed["best_epoch"])
                            self.assertEqual(full["metadata"]["initialization_sha256"],resumed["metadata"]["initialization_sha256"])
                            for k,x in full["state_dict"].items():
                                torch.testing.assert_close(x,resumed["state_dict"][k],rtol=0,atol=0)
        self.assertEqual(before,inventory())

    def test_full_training_matches_legacy(self):
        with tempfile.TemporaryDirectory() as temp:
            for name in MODELS:
                root=Path(temp)/name/"legacy"
                (root/"data/processed").mkdir(parents=True)
                shutil.copy2(ROOT/"data/processed/manifest.json",root/"data/processed/manifest.json")
                with contextlib.ExitStack() as stack:
                    stack.enter_context(patch.object(legacy,"ROOT",root))
                    stack.enter_context(patch.object(legacy,"configuration",return_value=self.cfg))
                    stack.enter_context(patch.object(legacy,"runtime_sources",return_value={"test":"fixed"}))
                    stack.enter_context(patch.object(legacy,"make_store",return_value=self.store))
                    stack.enter_context(patch.object(legacy,"evaluation_references",return_value=self.refs))
                    stack.enter_context(patch.object(legacy.subprocess,"check_output",return_value="test\n"))
                    stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                    legacy.train(name)
                summary=json.loads((root/f"runs/{name}_completed.json").read_text())
                oldrun=root/summary["run"]
                expected=torch.load(oldrun/"best.pt",weights_only=False)
                actual,history=self.run_new(Path(temp)/name/"new",name,"full")
                self.assertEqual(json.loads((oldrun/"history.json").read_text()),history)
                self.assertEqual(expected["best_epoch"],actual["best_epoch"])
                for k,x in expected["state_dict"].items():
                    torch.testing.assert_close(x,actual["state_dict"][k],rtol=1e-10,atol=1e-12)

    def test_initialization_matrix_and_hash_guard(self):
        self.assertEqual(len(tasks()),24)
        self.assertEqual(sum(not(v=="full" and s==7) for m,v,s in tasks()),22)
        with tempfile.TemporaryDirectory() as temp:
            for m in MODELS:
                hashes=[]
                for v in VARIANTS:
                    cp,_=self.run_new(Path(temp)/m/v,m,v)
                    hashes.append(cp["metadata"]["initialization_sha256"])
                self.assertEqual(len(set(hashes)),1)
            run=Path(temp)/"mlp/full"
            with (run/"best.pt").open("ab") as f:
                f.write(b"tampered")
            with self.assertRaises(ValueError):
                checked_summary(run)

    def test_sample_sd_and_paired_differences(self):
        raw=[]
        for v in VARIANTS:
            for s,value in zip(SEEDS,(1.,2.,3.)):
                raw.append(dict(model="mlp",variant=v,seed=s,horizon=30,scope="all",group="all",
                                **{k:value+(0 if v=="full" else 2) for k in METRICS}))
        stats,pairs=statistics(raw)
        self.assertEqual(stats[0]["position_rmse_m_mean"],2.)
        self.assertEqual(stats[0]["position_rmse_m_std"],1.)
        self.assertTrue(all(r["position_rmse_m_delta_vs_full"]==2 for r in pairs))
        with self.assertRaises(ValueError):
            statistics(raw[:-1])

    def test_evaluation_matches_historical_predictions(self):
        from residual_dynamics_completed.ablation.evaluation import evaluate_one
        store=make_store("test",60)
        refs=evaluation_references(store,2048)[:2]
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            for name in MODELS:
                summary=json.loads((ROOT/f"runs/{name}_completed.json").read_text())
                model=create_model(name,self.manifest)
                model.load_state_dict(torch.load(ROOT/summary["run"]/"best.pt",weights_only=False)["state_dict"])
                out=Path(temp)/name;out.mkdir()
                evaluate_one(out,name,model.eval(),summary,store,refs)
                actual=np.load(out/f"{name}_predictions.npz")["states"]
                expected=np.load(ROOT/f"results/test/{name}_predictions.npz")["states"][:2]
                np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-12)


if __name__=="__main__":
    unittest.main()
