"""Archive transitions and recompute episode diagnostics without a simulator."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import yaml


def save_yaml(value: dict, path: Path):
    path.write_text(yaml.safe_dump(value, sort_keys=False, allow_unicode=True), encoding="utf-8")


def write_csv(rows: list[dict], path: Path):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class RolloutRecorder:
    # Compact archives retain all inputs needed for replay and reported metrics.
    COMPACT_FIELDS = {
        "observations", "actions", "rewards", "terminated", "truncated", "sample_valid",
        "current_human_velocity", "step_pb", "step_pg", "step_drz", "step_vrz", "step_arz",
        "step_vb", "step_theta", "step_omega", "step_termination_theta", "step_termination_ball", "step_termination_task",
        "step_human_vel_z", "step_command_z", "step_executed_command_z",
        "step_human_pos_z", "step_human_pos_ref_z", "step_human_target_vel_z",
        "step_human_pid_target_vel_z", "step_human_pos_feedback_vel_z",
        "step_delayed_command_z", "step_velocity_response_input_z", "step_velocity_response_executed_z",
        "policy_predictor_command_z",
        "policy_robot_target", "policy_control_active", "policy_activation_time_s",
        "policy_reference_update_time_s", "policy_time_s", "policy_act_wall_time",
        "acados_nmpc_fallback", "acados_nmpc_solver_status", "acados_nmpc_controller_wall_time",
        "acados_nmpc_solver_time", "acados_nmpc_max_slack",
        "estimate", "estimate_time_s", "estimator_wall_time", "decision_wall_time",
    }

    def __init__(self, num_envs: int, fields: tuple[str, ...], *, profile="full"):
        self.profile = profile
        self.num_envs, self.fields = num_envs, tuple(fields[:11] if profile in ("compact", "weighted") else fields)
        self.rows: list[dict[str, np.ndarray]] = []
        self.episode_id = np.zeros(num_envs, dtype=np.int64)

    def _copy(self, values):
        result = {}
        for key, value in values.items():
            extra = self.profile == "weighted" and (
                key.startswith(("velocity_weight_", "policy_velocity_weight_"))
                or key in ("posterior_quantiles", "posterior_covariance", "posterior_goal_variance",
                           "posterior_jump_probability", "posterior_between_variance",
                           "posterior_log_predict_stay", "posterior_log_predict_jump", "policy_estimate",
                           "window_variance", "window_mean", "window_std", "window_count",
                           "acados_nmpc_human_velocity_z_used", "policy_predictor_human_velocity_z_used",
                           "schedule_second_goal"))
            if self.profile in ("compact", "weighted") and key not in self.COMPACT_FIELDS and not extra:
                continue
            value = np.asarray(value)
            if self.profile in ("compact", "weighted") and key == "observations":
                value = value[:, :11]
            value = value.copy()
            result[key] = value
        return result

    def append(self, row: dict[str, np.ndarray]):
        self.rows.append({**self._copy(row),
                          "episode_id": self.episode_id.copy()})

    def complete_estimate(self, values: dict[str, np.ndarray]):
        values = dict(values)
        if "sample_valid" in self.rows[-1]:
            values["sample_valid"] = self.rows[-1]["sample_valid"]
        self.rows[-1].update(self._copy(values))

    def advance(self, done: np.ndarray):
        self.episode_id += np.asarray(done, dtype=np.int64)

    def arrays(self) -> dict[str, np.ndarray]:
        result = {"observation_fields": np.asarray(self.fields), "schema_version": np.asarray(1)}
        keys = set().union(*(row.keys() for row in self.rows)) if self.rows else set()
        for key in sorted(keys):
            example = next(row[key] for row in self.rows if key in row)
            fill = np.full(example.shape, False if example.dtype.kind == "b" else np.nan)
            result[key] = np.stack([row.get(key, fill) for row in self.rows])
        if self.rows and "estimate" not in result:
            result["estimate"] = np.full((len(self.rows), self.num_envs), np.nan)
        return result


def _error_metrics(row: dict, prefix: str, error: np.ndarray):
    values = np.asarray(error)
    values = values[np.isfinite(values)]
    row[prefix + "_samples"] = len(values)
    row[prefix + "_mae"] = float(np.abs(values).mean()) if len(values) else float("nan")
    row[prefix + "_rmse"] = float(np.sqrt(np.mean(values ** 2))) if len(values) else float("nan")


def _rms(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(values ** 2))) if len(values) else float("nan")


def episode_metrics(data: dict, resolved: dict) -> list[dict]:
    if "episode_id" not in data:
        return []
    dt = resolved["step_dt"]
    horizon = resolved["environment"]["env"]["episode_length_s"]
    rows = []
    for env_id in range(data["episode_id"].shape[1]):
        for episode_id in np.unique(data["episode_id"][:, env_id]):
            select = data["episode_id"][:, env_id] == episode_id
            def values(name):
                return data[name][select, env_id]
            time_s = values("policy_time_s").astype(float) + dt
            true_goal = values("step_pg")
            error = values("step_pb") - true_goal
            active = values("policy_control_active").astype(bool)
            terminated = bool(np.any(values("terminated")))
            truncated = bool(np.any(values("truncated")))
            row = {"env_id": env_id, "episode_id": int(episode_id), "steps": int(select.sum()),
                   "evaluation_cohort": bool(np.any(data["sample_valid"][select, env_id])) if "sample_valid" in data else True,
                   "duration_s": float(time_s[-1]), "terminated": terminated, "truncated": truncated,
                   "end_status": "terminated" if terminated else "timeout" if truncated else "unfinished",
                   "controlled": bool(np.any(active)), "goal": float(true_goal[0]),
                   "activation_time_s": float(values("policy_activation_time_s")[active][0]) if np.any(active) else float("nan")}
            _error_metrics(row, "ball_full", error)
            _error_metrics(row, "ball_last5", error[time_s >= horizon - 5 - 1e-6])
            _error_metrics(row, "ball_after_activation", error[active])
            _error_metrics(row, "intent_full", values("estimate") - true_goal)
            _error_metrics(row, "intent_last5", (values("estimate") - true_goal)[time_s >= horizon - 5 - 1e-6])
            target = values("policy_robot_target")
            _error_metrics(row, "robot_reference_tracking", (values("step_pb") - target)[active])
            freeze = np.any(active) and resolved["control"]["strategy"] == "wait_then_hold"
            row["frozen_target"] = float(target[active][0]) if freeze else float("nan")
            row["frozen_target_abs_error"] = float(abs(target[active][0] - true_goal[active][0])) if freeze else float("nan")
            change = np.diff(target)[active[1:] & active[:-1]]
            row["reference_total_variation"] = float(np.abs(change).sum()) if np.any(active) else float("nan")
            row["action_rms"] = _rms(values("actions"))
            row["command_rms"] = _rms(values("step_command_z"))
            row["executed_command_rms"] = _rms(values("step_executed_command_z"))
            row["nmpc_action_steps"] = int(active.sum())
            row["nmpc_failure_steps"] = int(np.count_nonzero(values("acados_nmpc_fallback")[active]))
            row["nmpc_failure_rate"] = row["nmpc_failure_steps"] / row["nmpc_action_steps"] if np.any(active) else float("nan")
            rows.append(row)
    return rows


def timing_summary(values: np.ndarray, dt: float) -> dict:
    finite = np.asarray(values)[np.isfinite(values)]
    result = {"samples": len(finite)}
    for q in (50, 95, 99):
        result[f"p{q}_s"] = float(np.percentile(finite, q)) if len(finite) else float("nan")
    result["max_s"] = float(np.max(finite)) if len(finite) else float("nan")
    result["deadline_miss_rate"] = float(np.mean(finite > dt)) if len(finite) else float("nan")
    return result


def generate_report(data: dict, resolved: dict, directory: Path, *, benchmark=None, status="complete", plots=True) -> dict:
    rows = episode_metrics(data, resolved)
    write_csv(rows, directory / "episodes.csv")
    cohort = [row for row in rows if row["evaluation_cohort"]]
    completed = [row for row in cohort if row["end_status"] != "unfinished"]
    horizon = resolved["environment"]["env"]["episode_length_s"]
    full_horizon = [row for row in completed if row["end_status"] == "timeout"
                    and row["duration_s"] >= horizon - 1.1 * resolved["step_dt"]]
    summary = {"status": status, "method": resolved["experiment"]["estimator"]["method"],
               "strategy": resolved["control"]["strategy"], "human_group": resolved["experiment"]["human_group"],
               "completed_episodes": len(completed), "unfinished_episodes": len(cohort) - len(completed),
               "archived_episodes": len(rows), "additional_autoreset_episodes": len(rows) - len(cohort),
               "terminated_episodes": sum(row["terminated"] for row in completed),
               "not_activated_episodes": sum(not row["controlled"] for row in completed),
               "benchmark": benchmark or {}, "metrics": {}, "timing": {},
               "full_horizon_episodes": len(full_horizon), "full_horizon_metrics": {}}
    summary["termination_rate"] = summary["terminated_episodes"] / len(completed) if completed else float("nan")
    if rows:
        for key in rows[0]:
            if key.endswith(("_mae", "_rmse", "_rms", "_abs_error", "_variation", "_failure_rate")):
                valid = [row[key] for row in completed if np.isfinite(row[key])]
                summary["metrics"][key] = {"mean": float(np.mean(valid)) if valid else float("nan"), "valid_episodes": len(valid)}
                valid_full = [row[key] for row in full_horizon if np.isfinite(row[key])]
                summary["full_horizon_metrics"][key] = {
                    "mean": float(np.mean(valid_full)) if valid_full else float("nan"), "valid_episodes": len(valid_full)}
    if "policy_act_wall_time" in data:
        # Each value measures one whole batch, not independent per-environment calls.
        for key in ("policy_act_wall_time", "estimator_wall_time", "decision_wall_time"):
            if key in data:
                summary["timing"][key] = timing_summary(_batch_times(data[key]), resolved["step_dt"])
        selected = np.any(data["policy_control_active"], axis=1)
        summary["timing"]["nmpc_controller_wall_time"] = timing_summary(
            _batch_times(data["acados_nmpc_controller_wall_time"])[selected], resolved["step_dt"])
    save_yaml(summary, directory / "summary.yaml")
    write_csv([{"metric": name, **value} for name, value in summary["metrics"].items()], directory / "summary.csv")
    curves = error_curves(data, resolved["step_dt"])
    write_csv(curves, directory / "error_curves.csv")
    if "episode_id" in data:
        full_mask = np.zeros_like(data["episode_id"], dtype=bool)
        for row in full_horizon:
            full_mask[:, row["env_id"]] |= data["episode_id"][:, row["env_id"]] == row["episode_id"]
        write_csv(error_curves({**data, "sample_valid": full_mask}, resolved["step_dt"]),
                  directory / "error_curves_full_horizon.csv")
    if plots and curves:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
        t = [row["time_s"] for row in curves]
        for axis, metric, label in zip(axes, ("ball", "intent"), ("Ball error", "Intent error")):
            axis.plot(t, [100 * row[metric + "_mae"] for row in curves])
            axis.set_ylabel(label + " (cm)")
            axis.grid(alpha=.25)
        axes[-1].set_xlabel("Episode time (s)")
        fig.tight_layout()
        fig.savefig(directory / "error_curves.png", dpi=150)
        plt.close(fig)
    return summary


def _batch_times(values):
    # A completed first environment must not discard timing for the remaining cohort.
    finite = np.isfinite(values)
    first = np.argmax(finite, axis=1)
    return values[np.arange(len(values)), first]


def error_curves(data: dict, dt: float) -> list[dict]:
    if "episode_id" not in data:
        return []
    times = data["policy_time_s"]
    selected = np.isfinite(times) & data.get("sample_valid", np.ones_like(times, dtype=bool))
    index = np.rint(times[selected] / dt).astype(int) + 1
    steps = np.unique(index)
    rows = {step: {"time_s": float(step * dt)} for step in steps}
    for name, error in (("ball", data["step_pb"] - data["step_pg"]),
                        ("intent", data["estimate"] - data["step_pg"])):
        values = error[selected]
        finite = np.isfinite(values)
        count = np.bincount(index[finite], minlength=int(steps[-1]) + 1) if len(steps) else []
        total = np.bincount(index[finite], weights=np.abs(values[finite]), minlength=len(count))
        squares = np.bincount(index[finite], weights=values[finite] ** 2, minlength=len(count))
        for step in steps:
            rows[step][name + "_samples"] = int(count[step])
            rows[step][name + "_mae"] = float(total[step] / count[step]) if count[step] else float("nan")
            variance = max(0., (squares[step] - total[step] ** 2 / count[step]) / (count[step] - 1)) if count[step] > 1 else float("nan")
            rows[step][name + "_sem"] = float(np.sqrt(variance / count[step])) if count[step] else float("nan")
    return list(rows.values())


def summarize_run(directory: str | Path, *, plots=True) -> dict:
    directory = Path(directory).expanduser().resolve()
    resolved = yaml.safe_load((directory / "resolved_config.yaml").read_text())
    manifest = yaml.safe_load((directory / "run_status.yaml").read_text())
    with np.load(directory / "rollout.npz", allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    benchmark_path = directory / "benchmark_metrics.yaml"
    benchmark = yaml.safe_load(benchmark_path.read_text()) if benchmark_path.exists() else {}
    return generate_report(data, resolved, directory, benchmark=benchmark, status=manifest["status"], plots=plots)
