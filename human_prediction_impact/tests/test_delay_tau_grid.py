"""Grid protocol, inference and launcher regressions using only CPU fixtures."""
from __future__ import annotations

import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pytest
import yaml

from human_prediction_impact.evaluation import analyze, report
from human_prediction_impact.evaluation.grid_preflight import verify_grid_preflight
from human_prediction_impact.evaluation.grid_report import interaction_contrasts
from human_prediction_impact.protocol import (DEFAULT_CONFIG, GRID_CONFIG, GRID_DESIGN, METHODS, ROOT,
                                             Condition, fingerprint, generate_configs,
                                             load_protocol, preflight_tasks, tasks)
from human_prediction_impact.storage import PAIR_FIELDS
from human_prediction_impact.tests.test_study import launcher


def test_grid_configs_and_scope_of_fingerprint(tmp_path):
    cfg = load_protocol(GRID_CONFIG)
    schedule = tasks(cfg)
    assert [t["id"] for t in schedule] == [
        f"d{d:02}_tau{tau:03}_n30/{m}" for d in (10,20,30) for tau in (100,300,500) for m in METHODS]
    pre = preflight_tasks(cfg)
    assert len(pre) == 4 and all(t["condition"] == asdict(Condition(30,500,30)) for t in pre)
    for t in schedule + pre:
        d, tau = t["condition"]["delay"], t["condition"]["tau_ms"]
        plant, run = generate_configs(cfg, t, tmp_path, tmp_path / "attempt")
        r, p = plant["robustness"], run["policy_overrides"]
        assert r["delay_step_choices"] == list(range(d-2, d+3))
        assert r["velocity_response_tau_s_range"] == pytest.approx([(tau-20)/1000, (tau+20)/1000])
        assert p["state_predictor"]["delay_step"] == d
        assert p["state_predictor"]["velocity_response_tau_s"] == p["response"]["tau_s"] == tau/1000
        assert p["solver"]["n_horizon"] == 30
        assert plant["reference_preview"]["future_steps"] >= d+30
        assert plant["env"]["num_envs"] == run["runner"]["target_episodes"] == (4 if t.get("preflight") else 300)
    identity, grid = fingerprint(cfg)
    _, old = fingerprint(load_protocol(DEFAULT_CONFIG))
    assert identity.startswith("sine_delay_tau_grid_300_")
    assert str(GRID_CONFIG.relative_to(ROOT)) in grid.keys()-old.keys()
    assert "human_prediction_impact/evaluation/grid_report.py" in grid.keys()-old.keys()
    assert set(old) <= set(grid)
    cfg["delay_steps"] = [10,10,30]
    path = tmp_path / "wrong.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="delay_steps"):
        load_protocol(path)


def write_run(path, cell, method, *, effect=0., corrupt_pair=False):
    """Short complete synthetic data, including one episode ending before the delay."""
    path.mkdir(parents=True, exist_ok=True)
    n = 4
    delay = cell.delay + np.array([-2,0,1,2])
    tau = np.float32((cell.tau_ms + np.array([8,-20,3,20])) / 1000)
    lengths = np.array([11,60,55,50])
    with h5py.File(path / "rollout.h5","w") as f:
        f["lengths"] = lengths
        g = f.create_group("initial")
        initial = {key: np.zeros(n) for key in PAIR_FIELDS}
        initial.update(observations=np.zeros((n,11)), delay_step=delay, velocity_response_tau_s=tau,
                       human_sine_velocity_amplitude=np.float32([.1,.1,.2,.2]),
                       human_sine_period_s=np.float32([4,6,4,6]))
        if corrupt_pair:
            initial["velocity_response_tau_s"][1] += .001
        for key,value in initial.items():
            g[key] = value
        commands = np.arange(60*n).reshape(60,n)
        inputs = np.zeros_like(commands)
        for i,d in enumerate(delay):
            inputs[d:,i] = commands[:-d,i]
        f["data/command_z"] = commands
        f["data/velocity_response_input_z"] = inputs

    # Gains contain additive row/column effects plus a known corner interaction.
    gain = cell.delay/10000 + cell.tau_ms/100000 + effect*(cell.delay==30 and cell.tau_ms==500)
    correction = gain if method in METHODS[2:] else 0.
    errors = .2 + np.arange(n)/100 - correction
    zone = .3 + np.arange(n)/100 + correction
    survival = np.array([0,1,1,1.])
    np.savez(path/"episode_metrics.npz",failure_penalized_rmse=errors, target_zone_fraction=zone,
             survival=survival, maintenance_rmse=np.array([np.nan,.1,.2,.3]), solver_fallback=np.zeros(n))
    offsets = list(np.arange(cell.delay+31)/60)
    (path/"forecast.json").write_text(json.dumps(dict(human_velocity={}, oracle_command={},delay_state=None,
                   offsets_s=offsets,delay_endpoint=cell.delay,terminal_endpoint=cell.delay+30)))
    (path/"summary.json").write_text(json.dumps(dict(failure_penalized_rmse=errors.mean(),
             target_zone_fraction=zone.mean(), survival=survival.mean(),raw_bytes=1024)))
    (path/"resolved_run.yaml").write_text("{}")


@pytest.mark.parametrize("effect,mismatch",[(0.,False),(.02,False),(.02,True)])
def test_grid_interaction(effect,mismatch,tmp_path):
    cfg = load_protocol(GRID_CONFIG)
    rows,groups=[],{}
    for d in (10,30):
        for tau in (100,500):
            c = Condition(d,tau)
            groups[c.key]={}
            for m in METHODS[1:3]:
                rel = Path(c.key)/m
                write_run(tmp_path/rel,c,m,effect=effect,corrupt_pair=mismatch and d==30 and tau==500)
                rows.append(dict(condition=c.key,method=m,path=str(rel)))
                with np.load(tmp_path/rel/"episode_metrics.npz") as f:
                    groups[c.key][m]=dict(f)
    contrasts=interaction_contrasts(tmp_path,cfg,rows,groups)
    for r in contrasts:
        assert r["estimate"] == pytest.approx(100*effect)
        if mismatch:
            assert r["ci_low"] is r["ci_high"] is None
            assert r["status"] == "unpaired" and "velocity_response_tau_s" in r["pairing_mismatch"]
        else:
            assert r["ci_low"] == pytest.approx(100*effect) and r["ci_high"] == pytest.approx(100*effect)
            assert r["paired_episodes"] == 4


def test_grid_preflight_checks_only_valid_delayed_steps(tmp_path):
    cfg=load_protocol(GRID_CONFIG)
    c=Condition(30,500)
    write_run(tmp_path,c,METHODS[0])
    verify_grid_preflight(tmp_path,cfg,asdict(c))
    with h5py.File(tmp_path/"rollout.h5","r+") as h:
        h["data/velocity_response_input_z"][42,2] += 1
    with pytest.raises(AssertionError):
        verify_grid_preflight(tmp_path,cfg,asdict(c))


def test_partial_grid_report(tmp_path):
    cfg=load_protocol(GRID_CONFIG)
    manifest={"tasks":tasks(cfg),"status":"interrupted","preflight_mode":"skipped_by_request"}
    for t in manifest["tasks"][:4]:
        rel="runs/"+t["id"]+"/attempt_001"
        write_run(tmp_path/rel,Condition(**t["condition"]),t["method"])
        t.update(status="complete",completed_path=rel)
    report.generate_report(tmp_path,manifest,cfg)
    assert "4/36" in (tmp_path/"report.md").read_text() and "|30|500|—|—|—|—|" in (tmp_path/"report.md").read_text()
    assert len(list((tmp_path/"figures").glob("grid_*.svg"))) == 6
    with (tmp_path/"tables/interaction_contrasts.csv").open() as f:
        assert {r["status"] for r in csv.DictReader(f)} == {"pending"}
    with (tmp_path/"tables/paired_differences.csv").open() as f:
        pairs={(r["candidate"],r["baseline"]) for r in csv.DictReader(f)}
    assert len(pairs)==4 and (METHODS[3],METHODS[2]) in pairs


def test_grid_entry_skip_resume_retry_and_repair(tmp_path,monkeypatch):
    module=launcher()
    monkeypatch.setattr(module,"ROOT",tmp_path)
    monkeypatch.setattr(module,"check_runtime",lambda env: {})
    monkeypatch.setattr(module,"fingerprint",lambda cfg: ("grid-test",{}))
    monkeypatch.setattr(analyze,"analyze_run",lambda attempt: None)
    generate_report = report.generate_report
    monkeypatch.setattr(report,"generate_report",lambda *args: None)
    attempts=[]
    original_invoke=module.invoke
    # Use a real sleeping CPU child for the first stall and the real process
    # supervisor/cleanup. The remaining test tasks write tiny synthetic artifacts.
    from human_prediction_impact.tests.test_process_supervisor import FAST
    monkeypatch.setattr(module,"ShutdownSettings",lambda: FAST)
    def worker(command,env,log,budget):
        run=yaml.safe_load((log.parent/"run.yaml").read_text())
        task=run["human_prediction_impact"]["task"]
        attempts.append((task["id"],log.parent.name))
        if len(attempts)==1:
            return original_invoke([sys.executable,"-c","import time; time.sleep(20)"],env,log,budget)
        if len(attempts)==6:
            raise KeyboardInterrupt()
        write_run(log.parent,Condition(**task["condition"]),task["method"])
        return .1
    monkeypatch.setattr(module,"invoke",worker)
    args=["--design",GRID_DESIGN,"--watchdog-startup-idle-s",".2"]
    with pytest.raises(KeyboardInterrupt):
        module.main(args+["--skip-preflight"])
    study=tmp_path/"human_prediction_impact/results/grid-test"
    manifest=yaml.safe_load((study/"manifest.yaml").read_text())
    assert manifest["status"]=="interrupted" and all(t.get("status") is None for t in manifest["preflight"])
    first=manifest["tasks"][0]
    assert first["watchdog_failures"]==1 and first["status"]=="complete"
    cleanup=json.loads((study/"runs"/first["id"]/"attempt_001/process_cleanup.json").read_text())
    assert cleanup["cleanup_complete"] and cleanup["progress_timeout"]["phase"]=="spawn"
    (study/first["completed_path"]/"summary.json").write_text("damaged")
    assert module.main(args+["--resume",str(study)])==0
    manifest=yaml.safe_load((study/"manifest.yaml").read_text())
    assert sum(t["status"]=="complete" for t in manifest["tasks"])==36
    assert all(t["status"]=="complete" for t in manifest["preflight"])
    assert manifest["tasks"][0]["completed_path"].endswith("attempt_003")
    assert sum(task==manifest["tasks"][1]["id"] for task,_ in attempts)==1
    assert [name for task,name in attempts if task==manifest["tasks"][4]["id"]]==["attempt_001","attempt_002"]
    assert len(attempts)==36+4+3
    generate_report(study, manifest, load_protocol(GRID_CONFIG))
    assert "36/36" in (study / "report.md").read_text()
    with (study / "tables/interaction_contrasts.csv").open() as f:
        assert all(r["status"] == "paired" and abs(float(r["estimate"])) < 1e-12
                   for r in csv.DictReader(f))
    with pytest.raises(ValueError,match="design mismatch"):
        module.main(["--resume",str(study),"--dry-run"])


@pytest.mark.parametrize("error,expected",[(OSError("disk budget"),1),(RuntimeError("solver exited"),1),
                                        ("timeout",3)])
def test_grid_retries_only_timeout_and_stops_at_budget(tmp_path,monkeypatch,error,expected):
    module=launcher()
    calls=[]
    def fail(*args):
        calls.append(1)
        if error=="timeout":
            raise module.ProgressTimeout("stall",{"phase":"policy"})
        raise error
    monkeypatch.setattr(module,"invoke",fail)
    monkeypatch.setattr(module,"ROOT",tmp_path)
    monkeypatch.setattr(module,"check_runtime",lambda env:{})
    monkeypatch.setattr(module,"fingerprint",lambda cfg:("grid-budget",{}))
    monkeypatch.setattr(report,"generate_report",lambda *args: None)
    args=["--design",GRID_DESIGN,"--skip-preflight"]
    with pytest.raises((RuntimeError,OSError)):
        module.main(args)
    assert len(calls)==expected
    if error=="timeout":
        with pytest.raises(RuntimeError,match="retries exhausted"):
            module.main(args)
        assert len(calls)==3
