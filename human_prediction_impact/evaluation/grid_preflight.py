"""Audit joint delay/response execution on the four small preflight episodes."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np


def verify_grid_preflight(attempt: Path, cfg: dict, condition: dict) -> None:
    delay, horizon = condition["delay"], condition["horizon"]
    forecast = json.loads((attempt / "forecast.json").read_text())
    expected = np.arange(delay + horizon + 1) / cfg["control_hz"]
    np.testing.assert_allclose(forecast["offsets_s"], expected, rtol=0, atol=1e-7)
    if forecast["delay_endpoint"] != delay or forecast["terminal_endpoint"] != delay + horizon:
        raise ValueError("Grid preflight: incorrect delay/horizon preview alignment")

    with h5py.File(attempt / "rollout.h5") as f:
        initial, data = f["initial"], f["data"]
        np.testing.assert_array_equal(initial["human_sine_velocity_amplitude"][:],
                                      np.repeat(np.float32(cfg["amplitude_range"]), 2))
        np.testing.assert_array_equal(initial["human_sine_period_s"][:], np.tile(np.float32(cfg["period_s_range"]), 2))
        delays = initial["delay_step"][:]
        taus = initial["velocity_response_tau_s"][:] * 1000
        np.testing.assert_array_equal(delays, delays.astype(int))
        if not (np.all(np.abs(delays-delay) <= cfg["delay_jitter"]) and
                np.all(np.abs(taus-condition["tau_ms"]) <= cfg["tau_jitter_ms"] + 1e-4)):
            raise ValueError("Grid preflight: sampled delay or response tau outside its cell")
        # Only compare boundaries for which the queued command originated in
        # this episode. HDF5 retains the terminal transition before autoreset.
        for env, (d, length) in enumerate(zip(delays.astype(int), f["lengths"][:])):
            if length > d:
                np.testing.assert_array_equal(data["command_z"][:length-d, env],
                                              data["velocity_response_input_z"][d:length, env])
