"""Audit sampled human motion, preview timing and command delay on preflight episodes."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from ..storage import OU_FIELD, PHYSICS_FAILURE


def _observed_lengths(f):
    lengths = f["lengths"][:]
    if "termination_reason" in f["data"]:
        reasons = f["data/termination_reason"][:]
        lengths = lengths - ((reasons[lengths-1, np.arange(len(lengths))] & PHYSICS_FAILURE) != 0)
    return lengths


def _check_composite(f: h5py.File, cfg: dict) -> None:
    mode, params = cfg["human_behavior"], cfg["human_parameters"]
    initial, data = f["initial"], f["data"]
    ranges = {"human_ou_theta": params["external_disturbance_ou_theta_range"],
              "human_ou_sigma": params["external_disturbance_ou_sigma_range"]}
    for key in params:
        if key.endswith("_min"):
            ranges[key[:-4]] = (params[key], params[key[:-4]+"_max"])
    weights = "human_behavior_" + mode.replace("-", "_")
    fixed = {"human_enabled": 1, "human_behavior_type_id": 0 if mode == "cooperative" else 1,
             "human_behavior_wc": params[weights+"_wc"], "human_behavior_wd": params[weights+"_wd"],
             "human_vel_max_acc": params["human_vel_max_acc"]}
    for key, value in fixed.items():
        np.testing.assert_array_equal(initial[key][:], np.float32(value))
    for key, (low, high) in ranges.items():
        values = initial[key][:]
        if not np.all((np.float32(low) <= values) & (values <= np.float32(high))):
            raise ValueError(f"Preflight: {key} outside sampled range")
    lengths = _observed_lengths(f)
    cmd = data["human_target_vel_z"][:]
    valid = np.arange(len(cmd))[:, None] < lengths
    if not all(np.isfinite(data[k][:][valid]).all() for k in (OU_FIELD, "human_vel_z", "human_acc_z",
                                                               "human_pos_z", "human_target_vel_z")):
        raise ValueError("Preflight: nonfinite human motion")
    if np.any(np.abs(data[OU_FIELD][:][valid]) > np.float32(params["external_disturbance_ou_clip"])):
        raise ValueError("Preflight: OU drift exceeds clip")
    delta = np.diff(cmd, axis=0, prepend=initial["human_target_vel_z"][:][None])
    if np.any(np.abs(delta[valid]) > params["human_vel_max_acc"] / cfg["control_hz"] + 1e-6):
        raise ValueError("Preflight: human command exceeds acceleration bound")


def verify_grid_preflight(attempt: Path, cfg: dict, condition: dict) -> None:
    delay, horizon = condition["delay"], condition["horizon"]
    forecast = json.loads((attempt / "forecast.json").read_text())
    expected = np.arange(delay + horizon + 1) / cfg["control_hz"]
    np.testing.assert_allclose(forecast["offsets_s"], expected, rtol=0, atol=1e-7)
    if forecast["delay_endpoint"] != delay or forecast["terminal_endpoint"] != delay + horizon:
        raise ValueError("Grid preflight: incorrect delay/horizon preview alignment")

    with h5py.File(attempt / "rollout.h5") as f:
        initial, data = f["initial"], f["data"]
        if cfg.get("human_behavior", "sine") == "sine":
            np.testing.assert_array_equal(initial["human_sine_velocity_amplitude"][:],
                                          np.repeat(np.float32(cfg["amplitude_range"]), 2))
            np.testing.assert_array_equal(initial["human_sine_period_s"][:], np.tile(np.float32(cfg["period_s_range"]), 2))
        else:
            _check_composite(f, cfg)
        delays = initial["delay_step"][:]
        taus = initial["velocity_response_tau_s"][:] * 1000
        np.testing.assert_array_equal(delays, delays.astype(int))
        delay_width = cfg["delay_jitter"] if delay else 0
        tau_width = cfg["tau_jitter_ms"] + 1e-4 if condition["tau_ms"] else 0
        if not (np.all(np.abs(delays-delay) <= delay_width) and np.all(np.abs(taus-condition["tau_ms"]) <= tau_width)):
            raise ValueError("Grid preflight: sampled delay or response tau outside its cell")
        # Only compare boundaries for which the queued command originated in
        # this episode. HDF5 retains the terminal transition before autoreset.
        for env, (d, length) in enumerate(zip(delays.astype(int), _observed_lengths(f))):
            if length > d:
                np.testing.assert_array_equal(data["command_z"][:length-d, env],
                                              data["velocity_response_input_z"][d:length, env])
