"""Robustness manager with benchmark randomization hooks."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from omni.isaac.lab.utils import configclass

from .human_behavior import HumanBehaviorModel
from .velocity_response import VelocityResponseModel


class CommandDelayQueue:
    """Fixed-step per-environment command delay queue."""

    def __init__(
        self,
        delay_step: int,
        num_envs: int,
        command_dim: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ):
        if delay_step <= 0:
            raise ValueError("CommandDelayQueue requires delay_step > 0.")
        self.delay_step = int(delay_step)
        self.num_envs = int(num_envs)
        self.command_dim = int(command_dim)
        self.device = device
        self.dtype = dtype
        self.buffer = torch.zeros((self.delay_step, self.num_envs, self.command_dim), device=device, dtype=dtype)
        self.read_index = 0

    def reset(self, env_ids: Sequence[int] | torch.Tensor, initial_command: torch.Tensor):
        """Fill selected environment queues with the current neutral command."""
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        initial_command = initial_command.to(device=self.device, dtype=self.dtype)
        self.buffer[:, env_ids] = initial_command[env_ids].unsqueeze(0)

    def step(self, command: torch.Tensor) -> torch.Tensor:
        """Return the delayed command and enqueue the current command."""
        command = command.to(device=self.device, dtype=self.dtype)
        delayed_command = self.buffer[self.read_index].clone()
        self.buffer[self.read_index] = command.clone()
        self.read_index = (self.read_index + 1) % self.delay_step
        return delayed_command


class PerEnvCommandDelayQueue:
    """Command delay queue with independently sampled delays for each environment."""

    def __init__(
        self,
        max_delay_step: int,
        num_envs: int,
        command_dim: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ):
        if max_delay_step < 0:
            raise ValueError("PerEnvCommandDelayQueue requires max_delay_step >= 0.")
        self.max_delay_step = int(max_delay_step)
        self.num_envs = int(num_envs)
        self.command_dim = int(command_dim)
        self.device = device
        self.dtype = dtype
        self.buffer_length = self.max_delay_step + 1
        self.buffer = torch.zeros(
            (self.buffer_length, self.num_envs, self.command_dim),
            device=device,
            dtype=dtype,
        )
        self.write_index = -1
        self.env_indices = torch.arange(self.num_envs, dtype=torch.long, device=device)

    def reset(self, env_ids: Sequence[int] | torch.Tensor, initial_command: torch.Tensor):
        """Fill selected environment histories with the current neutral command."""
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        initial_command = initial_command.to(device=self.device, dtype=self.dtype)
        self.buffer[:, env_ids] = initial_command[env_ids].unsqueeze(0)

    def step(self, command: torch.Tensor, delay_steps: torch.Tensor) -> torch.Tensor:
        """Enqueue the current command and return each environment's delayed command."""
        command = command.to(device=self.device, dtype=self.dtype)
        delay_steps = delay_steps.to(device=self.device, dtype=torch.long)
        if command.shape != (self.num_envs, self.command_dim):
            raise ValueError(
                "PerEnvCommandDelayQueue expected command shape "
                f"({self.num_envs}, {self.command_dim}), got {tuple(command.shape)}."
            )
        if delay_steps.shape != (self.num_envs,):
            raise ValueError(
                f"PerEnvCommandDelayQueue expected delay_steps shape ({self.num_envs},), "
                f"got {tuple(delay_steps.shape)}."
            )
        if torch.any(delay_steps < 0) or torch.any(delay_steps > self.max_delay_step):
            raise ValueError("PerEnvCommandDelayQueue delay_steps must be within [0, max_delay_step].")

        self.write_index = (self.write_index + 1) % self.buffer_length
        self.buffer[self.write_index] = command.clone()
        read_indices = (self.write_index - delay_steps) % self.buffer_length
        return self.buffer[read_indices, self.env_indices].clone()


@configclass
class RobustnessManagerCfg:
    """Configuration for benchmark robustness tests."""

    enabled: bool = False
    ball_mass_variation_enabled: bool = False
    ball_mass_range: tuple[float, float] = (0.0005, 0.0005)
    recompute_ball_inertia: bool = True
    controller_gain_variation_enabled: bool = False
    controller_gain_range: tuple[float, float] = (10.0, 10.0)
    action_delay_enabled: bool = False
    delay_step: int = 0
    delay_step_choices: tuple[int, ...] = ()
    velocity_response_enabled: bool = False
    velocity_response_tau_s_range: tuple[float, float] = (0.0, 0.0)
    velocity_response_gain_range: tuple[float, float] = (1.0, 1.0)
    velocity_response_bias_range: tuple[float, float] = (0.0, 0.0)
    velocity_response_noise_mode: str = "none"
    velocity_response_noise_std_range: tuple[float, float] = (0.0, 0.0)
    velocity_response_ou_theta_range: tuple[float, float] = (0.0, 0.0)
    velocity_response_ou_mu_range: tuple[float, float] = (0.0, 0.0)
    velocity_response_noise_clip: float = 0.0
    velocity_response_max_abs_velocity: float = 0.0
    velocity_response_sim_tau_s: float = 0.100
    velocity_response_sim_gain: float = 1.013
    velocity_response_sim_bias: float = -0.00056
    velocity_response_sim_max_abs_velocity: float = 0.0
    external_disturbance_enabled: bool = False
    # Shared OU settings for cooperative, random-walk, and disturbed humans.
    external_disturbance_ou_mu: float = 0.0
    external_disturbance_ou_theta_range: tuple[float, float] = (0.1, 0.3)
    external_disturbance_ou_sigma_range: tuple[float, float] = (0.01, 0.05)
    external_disturbance_ou_clip: float = 0.05
    # Human endpoint model. Legacy disturbance configs select random-walk.
    human_behavior_type: str = "random-walk"
    # feedback_startup only. A scalar is shared; a sequence supplies one value per environment.
    human_feedback_kp: float | tuple[float, ...] = 0.0
    human_feedback_kv: float | tuple[float, ...] = 0.0
    human_feedback_ktheta: float | tuple[float, ...] = 0.0
    human_feedback_bias: float | tuple[float, ...] = 0.0
    human_feedback_delay_frames: int | tuple[int, ...] = 0
    human_feedback_tau_s: float | tuple[float, ...] = 0.0
    human_feedback_startup_s: float | tuple[float, ...] = 0.0
    human_angle_kp_min: float = 0.2
    human_angle_kp_max: float = 0.5
    human_angle_ti_min: float = 1.0
    human_angle_ti_max: float = 3.0
    human_angle_td_min: float = 0.6
    human_angle_td_max: float = 0.9
    human_angle_max_theta_change_deg: float = 0.1
    human_vel_kp_min: float = 2.0
    human_vel_kp_max: float = 5.0
    human_vel_ti: float = 1000.0
    human_vel_td: float = 0.0
    human_vel_max_acc: float = 0.5
    # Zero preserves the legacy unbounded-speed model. Positive values also limit the human joint in PhysX.
    human_vel_max_speed: float = 0.0
    human_pos_k_base: float = 3.0
    human_pos_deadzone: float = 0.05
    human_pos_corr_max: float = 1.0
    human_pos_corr_tau: float = 0.01
    human_pos_feedback_sample: bool = True
    human_pos_k_base_min: float = 2.0
    human_pos_k_base_max: float = 4.0
    human_pos_deadzone_min: float = 0.03
    human_pos_deadzone_max: float = 0.08
    human_pos_corr_tau_min: float = 0.0
    human_pos_corr_tau_max: float = 0.01
    human_ou_enabled: bool = True
    # Deprecated, accepted only for old YAML loading; ignored by all modes.
    # Use external_disturbance_ou_theta_range / sigma_range instead.
    human_ou_theta: float = 0.15
    human_ou_sigma: float = 0.01
    human_behavior_cooperative_wc: float = 1.0
    human_behavior_cooperative_wd: float = 0.0
    human_behavior_random_walk_wc: float = 0.0
    human_behavior_random_walk_wd: float = 0.0
    human_behavior_disturbed_wc: float = 0.0
    human_behavior_disturbed_wd: float = -0.1
    human_behavior_sigma_d: float = 0.1
    human_behavior_e_scale: float = 0.05
    human_disturbed_wd_min: float = -0.2
    human_disturbed_wd_max: float = -0.1
    human_disturbed_sigma_d_min: float = 0.1
    human_disturbed_sigma_d_max: float = 0.2
    human_disturbed_e_scale_min: float = 0.05
    human_disturbed_e_scale_max: float = 0.1


class RobustnessManager:
    """Hook object for reset-time randomization and step-time perturbations.

    This manager currently implements reset-time ball-mass variation,
    low-level controller gain variation, command-level action delay,
    plant-matched velocity response, and unified human endpoint dynamics.
    """

    def __init__(self, cfg: RobustnessManagerCfg, num_envs: int, device: str | torch.device):
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.ball_mass = torch.full((num_envs,), 0.0005, device=self.device)
        self.low_level_controller_gain = torch.full((num_envs,), float("nan"), device=self.device)
        self.position_gain = torch.full((num_envs,), float("nan"), device=self.device)
        self.velocity_gain = torch.full((num_envs,), float("nan"), device=self.device)
        self.attitude_gain = torch.full((num_envs,), float("nan"), device=self.device)
        self.delay_queue: CommandDelayQueue | None = None
        self.per_env_delay_queue: PerEnvCommandDelayQueue | None = None
        self.delay_step_choices = self._validate_delay_step_choices(cfg.delay_step_choices)
        initial_delay = self._initial_delay_step()
        self.sampled_delay_step = torch.full(
            (num_envs,),
            initial_delay,
            dtype=torch.long,
            device=self.device,
        )
        self.action_delay_enabled = torch.full(
            (num_envs,),
            float(self._action_delay_active() and initial_delay > 0),
            device=self.device,
        )
        self.delay_step = self.sampled_delay_step.to(dtype=torch.float32)
        self.delayed_command_z = torch.full((num_envs,), float("nan"), device=self.device)
        self.velocity_response_noise_mode = VelocityResponseModel.normalize_noise_mode(
            cfg.velocity_response_noise_mode
        )
        self._validate_velocity_response_config()
        self.velocity_response_model = VelocityResponseModel(num_envs, self.device)
        self.velocity_response_enabled = torch.full(
            (num_envs,),
            float(self._velocity_response_active()),
            device=self.device,
        )
        self.velocity_response_noise_mode_id = torch.full(
            (num_envs,),
            float(VelocityResponseModel.NOISE_MODE_IDS[self.velocity_response_noise_mode]),
            device=self.device,
        )
        self.velocity_response_tau_s = self.velocity_response_model.tau_s
        self.velocity_response_gain = self.velocity_response_model.gain
        self.velocity_response_bias = self.velocity_response_model.bias
        self.velocity_response_noise_std = self.velocity_response_model.noise_std
        self.velocity_response_ou_theta = self.velocity_response_model.ou_theta
        self.velocity_response_ou_mu = self.velocity_response_model.ou_mu
        self.velocity_response_input_z = self.velocity_response_model.input_z
        self.velocity_response_target_z = self.velocity_response_model.target_z
        self.velocity_response_nominal_z = self.velocity_response_model.nominal_z
        self.velocity_response_noise_z = self.velocity_response_model.noise_z
        self.velocity_response_executed_z = self.velocity_response_model.executed_z
        self.velocity_response_compensated_command_z = (
            self.velocity_response_model.compensated_command_z
        )
        self.velocity_response_error_z = self.velocity_response_model.error_z
        self.velocity_response_sim_tau_s = self.velocity_response_model.sim_tau_s
        self.velocity_response_sim_gain = self.velocity_response_model.sim_gain
        self.velocity_response_sim_bias = self.velocity_response_model.sim_bias
        self.human_behavior = HumanBehaviorModel(cfg, num_envs, self.device)
        self.external_disturbance_enabled = self.human_behavior.enabled[:, 0]
        self.external_disturbance_vel_z = self.human_behavior.vel_cmd
        self.external_disturbance_ou_theta = self.human_behavior.ou_theta
        self.external_disturbance_ou_sigma = self.human_behavior.ou_sigma

    def reset(self, env, env_ids: Sequence[int] | torch.Tensor):
        """Apply reset-time randomization for selected environments."""
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if env_ids.numel() == 0:
            return None

        if self.cfg.enabled and self.cfg.ball_mass_variation_enabled:
            sampled_mass = self._sample_ball_mass(env_ids.numel())
            self._write_ball_mass_to_sim(env, env_ids, sampled_mass)
        else:
            self._sync_ball_mass_from_sim(env, env_ids)

        if self.cfg.enabled and self.cfg.controller_gain_variation_enabled:
            sampled_gain = self._sample_controller_gain(env_ids.numel())
            self._write_controller_gain(env, env_ids, sampled_gain)
        else:
            self._sync_controller_gain(env, env_ids)

        self._reset_action_delay(env, env_ids)
        self._reset_velocity_response(env, env_ids)
        self._reset_external_disturbance(env, env_ids)
        return None

    def before_action(self, env, action: torch.Tensor) -> torch.Tensor:
        """Modify high-level actions before interface processing. No-op."""
        return action

    def after_command_update(self, env, command: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Apply command-level action delay followed by optional velocity response."""
        command_state = command
        if self._action_delay_active():
            current_command = env.control_interface.get_delay_command()
            if self._random_action_delay_enabled():
                self._ensure_per_env_delay_queue(current_command)
                delayed_command = self.per_env_delay_queue.step(
                    current_command,
                    self.sampled_delay_step,
                )
            else:
                self._ensure_delay_queue(current_command)
                delayed_command = self.delay_queue.step(current_command)
            env.control_interface.set_executed_delay_command(delayed_command)
            command_state = env.control_interface.get_command_state()

        self._sync_delayed_command_z(command_state)
        if not self._velocity_response_active():
            self._sync_velocity_response_passthrough(command_state)
            return command_state
        return self._apply_velocity_response(env, command_state)

    def prepare_human_step(self, env):
        """Generate one human velocity ramp from the current task reference."""
        pg, _ = env.task.get_reference(env.episode_length_buf)
        self.human_behavior.prepare_step(
            env.pb - pg, env.theta,
            env.drone_rope_plank.data.joint_pos[:, env.slider_holder_joint_ids],
            env.step_dt, env.cfg.decimation,
            ball_velocity=env.vb if self.human_behavior.feedback is not None else None,
        )

    def before_physics_step(self, env):
        """Submit this substep's endpoint target before scene data is written."""
        self.human_behavior.advance_substep()
        self._set_external_disturbance_target(env)

    def after_physics_step(self, env):
        """Measure endpoint motion after the scene has been refreshed."""
        self._record_human_measurement(env)

    def _record_human_measurement(self, env, env_ids=None, *, accumulate: bool = True):
        data = env.drone_rope_plank.data
        joints = env.slider_holder_joint_ids
        self.human_behavior.record_measurement(
            data.joint_pos[:, joints], data.joint_vel[:, joints], data.joint_acc[:, joints],
            env_ids, accumulate=accumulate,
        )

    def after_state_reset(self, env, env_ids: torch.Tensor):
        """Initialize histories only after task reset and state refresh finish."""
        pg, _ = env.task.get_reference(env.episode_length_buf)
        self._record_human_measurement(env, env_ids, accumulate=False)
        self.human_behavior.initialize_history(env_ids, env.pb - pg, initial_velocity=self.human_behavior.vel)

    def get_state(self) -> dict[str, torch.Tensor]:
        """Return robustness state for logging and diagnostics."""
        return {
            **self.human_behavior.get_state(),
            "ball_mass": self.ball_mass,
            "low_level_controller_gain": self.low_level_controller_gain,
            "position_gain": self.position_gain,
            "velocity_gain": self.velocity_gain,
            "attitude_gain": self.attitude_gain,
            "action_delay_enabled": self.action_delay_enabled,
            "delay_step": self.delay_step,
            "delayed_command_z": self.delayed_command_z,
            "velocity_response_enabled": self.velocity_response_enabled,
            "velocity_response_tau_s": self.velocity_response_tau_s,
            "velocity_response_gain": self.velocity_response_gain,
            "velocity_response_bias": self.velocity_response_bias,
            "velocity_response_noise_mode_id": self.velocity_response_noise_mode_id,
            "velocity_response_noise_std": self.velocity_response_noise_std,
            "velocity_response_ou_theta": self.velocity_response_ou_theta,
            "velocity_response_ou_mu": self.velocity_response_ou_mu,
            "velocity_response_input_z": self.velocity_response_input_z,
            "velocity_response_target_z": self.velocity_response_target_z,
            "velocity_response_nominal_z": self.velocity_response_nominal_z,
            "velocity_response_noise_z": self.velocity_response_noise_z,
            "velocity_response_executed_z": self.velocity_response_executed_z,
            "velocity_response_compensated_command_z": (
                self.velocity_response_compensated_command_z
            ),
            "velocity_response_error_z": self.velocity_response_error_z,
            "velocity_response_sim_tau_s": self.velocity_response_sim_tau_s,
            "velocity_response_sim_gain": self.velocity_response_sim_gain,
            "velocity_response_sim_bias": self.velocity_response_sim_bias,
            "external_disturbance_enabled": self.external_disturbance_enabled,
            "external_disturbance_vel_z": self.external_disturbance_vel_z[:, 0],
            "external_disturbance_ou_theta": self.external_disturbance_ou_theta[:, 0],
            "external_disturbance_ou_sigma": self.external_disturbance_ou_sigma[:, 0],
        }

    def _sample_ball_mass(self, count: int) -> torch.Tensor:
        min_mass, max_mass = self._ball_mass_bounds()
        unit = torch.rand(count, device=self.device)
        return min_mass + (max_mass - min_mass) * unit

    def _ball_mass_bounds(self) -> tuple[float, float]:
        min_mass, max_mass = (float(value) for value in self.cfg.ball_mass_range)
        if min_mass <= 0.0 or max_mass <= 0.0:
            raise ValueError("robustness.ball_mass_range values must be positive.")
        if min_mass > max_mass:
            raise ValueError("robustness.ball_mass_range must be ordered as [min_mass, max_mass].")
        return min_mass, max_mass

    def _write_ball_mass_to_sim(self, env, env_ids: torch.Tensor, sampled_mass: torch.Tensor):
        env_ids_cpu = env_ids.detach().to(device="cpu", dtype=torch.int)
        sampled_mass_cpu = sampled_mass.detach().to(device="cpu", dtype=torch.float32)

        masses = env.ball.root_physx_view.get_masses()
        masses[env_ids_cpu, 0] = sampled_mass_cpu
        env.ball.root_physx_view.set_masses(masses, env_ids_cpu)

        if self.cfg.recompute_ball_inertia:
            default_mass = env.ball.data.default_mass.detach().to(device="cpu", dtype=torch.float32)
            default_inertia = env.ball.data.default_inertia.detach().to(device="cpu", dtype=torch.float32)
            ratios = sampled_mass_cpu / default_mass[env_ids_cpu, 0].clamp_min(1e-12)
            inertias = env.ball.root_physx_view.get_inertias()
            inertias[env_ids_cpu] = default_inertia[env_ids_cpu] * ratios.unsqueeze(-1)
            env.ball.root_physx_view.set_inertias(inertias, env_ids_cpu)

        self.ball_mass[env_ids] = sampled_mass

    def _sync_ball_mass_from_sim(self, env, env_ids: torch.Tensor):
        env_ids_cpu = env_ids.detach().to(device="cpu", dtype=torch.int)
        masses = env.ball.root_physx_view.get_masses()
        self.ball_mass[env_ids] = masses[env_ids_cpu, 0].to(device=self.device, dtype=torch.float32)

    def _sample_controller_gain(self, count: int) -> torch.Tensor:
        min_gain, max_gain = self._controller_gain_bounds()
        unit = torch.rand(count, device=self.device)
        return min_gain + (max_gain - min_gain) * unit

    def _controller_gain_bounds(self) -> tuple[float, float]:
        min_gain, max_gain = (float(value) for value in self.cfg.controller_gain_range)
        if min_gain <= 0.0 or max_gain <= 0.0:
            raise ValueError("robustness.controller_gain_range values must be positive.")
        if min_gain > max_gain:
            raise ValueError("robustness.controller_gain_range must be ordered as [min_gain, max_gain].")
        return min_gain, max_gain

    def _write_controller_gain(self, env, env_ids: torch.Tensor, sampled_gain: torch.Tensor):
        controller, gain_name, log_name = self._active_controller_gain(env)
        controller.set_gain(gain_name, env_ids, sampled_gain)
        self._record_controller_gain(env_ids, log_name, sampled_gain)

    def _sync_controller_gain(self, env, env_ids: torch.Tensor):
        controller, gain_name, log_name = self._active_controller_gain(env)
        gains = controller.get_gain(gain_name).to(device=self.device, dtype=torch.float32)
        if gains.ndim == 1:
            values = gains[0].repeat(env_ids.numel())
        else:
            values = gains[env_ids, 0]
        self._record_controller_gain(env_ids, log_name, values)

    def _active_controller_gain(self, env):
        interface_name = env.cfg.interface_name
        if interface_name == "position":
            return env.control_interface.position_controller, "pos_gain", "position_gain"
        if interface_name == "velocity":
            return env.control_interface.velocity_controller, "vel_gain", "velocity_gain"
        if interface_name == "thrust":
            return env.control_interface.attitude_controller, "attitude_gain", "attitude_gain"
        raise ValueError(f"Unsupported interface_name '{interface_name}' for controller gain variation.")

    def _record_controller_gain(self, env_ids: torch.Tensor, log_name: str, values: torch.Tensor):
        values = values.to(device=self.device, dtype=torch.float32)
        self.low_level_controller_gain[env_ids] = values
        self.position_gain[env_ids] = float("nan")
        self.velocity_gain[env_ids] = float("nan")
        self.attitude_gain[env_ids] = float("nan")
        getattr(self, log_name)[env_ids] = values

    def _action_delay_active(self) -> bool:
        return bool(
            self.cfg.enabled
            and self.cfg.action_delay_enabled
            and self._max_configured_action_delay_step() > 0
        )

    def _reset_action_delay(self, env, env_ids: torch.Tensor):
        sampled_delay_step = self._sample_action_delay_steps(env_ids)
        self.sampled_delay_step[env_ids] = sampled_delay_step
        if self._action_delay_active():
            self.action_delay_enabled[env_ids] = (sampled_delay_step > 0).to(dtype=torch.float32)
        else:
            self.action_delay_enabled[env_ids] = 0.0
        self.delay_step[env_ids] = sampled_delay_step.to(dtype=torch.float32)

        command = env.control_interface.get_command_state()
        if not self._action_delay_active():
            self.delayed_command_z[env_ids] = command["executed_command_z"][env_ids].to(
                device=self.device,
                dtype=torch.float32,
            )
            return

        current_command = env.control_interface.get_delay_command()
        if self._random_action_delay_enabled():
            self._ensure_per_env_delay_queue(current_command)
            self.per_env_delay_queue.reset(env_ids, current_command)
        else:
            self._ensure_delay_queue(current_command)
            self.delay_queue.reset(env_ids, current_command)
        env.control_interface.set_executed_delay_command(current_command)
        command = env.control_interface.get_command_state()
        self.delayed_command_z[env_ids] = command["executed_command_z"][env_ids].to(
            device=self.device,
            dtype=torch.float32,
        )

    def _ensure_delay_queue(self, command: torch.Tensor):
        delay_step = int(self.cfg.delay_step)
        command_dim = int(command.shape[-1])
        if (
            self.delay_queue is None
            or self.delay_queue.delay_step != delay_step
            or self.delay_queue.command_dim != command_dim
        ):
            self.delay_queue = CommandDelayQueue(
                delay_step=delay_step,
                num_envs=self.num_envs,
                command_dim=command_dim,
                device=self.device,
                dtype=command.dtype,
            )

    def _ensure_per_env_delay_queue(self, command: torch.Tensor):
        max_delay_step = self._max_configured_action_delay_step()
        command_dim = int(command.shape[-1])
        if (
            self.per_env_delay_queue is None
            or self.per_env_delay_queue.max_delay_step != max_delay_step
            or self.per_env_delay_queue.command_dim != command_dim
        ):
            self.per_env_delay_queue = PerEnvCommandDelayQueue(
                max_delay_step=max_delay_step,
                num_envs=self.num_envs,
                command_dim=command_dim,
                device=self.device,
                dtype=command.dtype,
            )
            env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
            self.per_env_delay_queue.reset(env_ids, command)

    def _sync_delayed_command_z(self, command: dict[str, torch.Tensor]):
        if self._random_action_delay_enabled():
            self.action_delay_enabled[:] = (self.sampled_delay_step > 0).to(dtype=torch.float32)
            self.delay_step[:] = self.sampled_delay_step.to(dtype=torch.float32)
        else:
            self.action_delay_enabled[:] = float(self._action_delay_active())
            self.delay_step[:] = float(max(int(self.cfg.delay_step), 0))
        self.delayed_command_z[:] = command["executed_command_z"].to(device=self.device, dtype=torch.float32)

    def _random_action_delay_enabled(self) -> bool:
        return len(self.delay_step_choices) > 0

    def _initial_delay_step(self) -> int:
        if self._random_action_delay_enabled():
            if not self.cfg.enabled or not self.cfg.action_delay_enabled:
                return 0
            return max(self.delay_step_choices)
        return max(int(self.cfg.delay_step), 0)

    def _max_configured_action_delay_step(self) -> int:
        if self._random_action_delay_enabled():
            return max(self.delay_step_choices)
        return max(int(self.cfg.delay_step), 0)

    def _sample_action_delay_steps(self, env_ids: torch.Tensor) -> torch.Tensor:
        if not self._random_action_delay_enabled():
            fixed_delay = max(int(self.cfg.delay_step), 0)
            return torch.full(
                (env_ids.numel(),),
                fixed_delay,
                dtype=torch.long,
                device=self.device,
            )
        if not self.cfg.enabled or not self.cfg.action_delay_enabled:
            return torch.zeros((env_ids.numel(),), dtype=torch.long, device=self.device)

        choices = torch.as_tensor(self.delay_step_choices, dtype=torch.long, device=self.device)
        choice_ids = torch.randint(0, choices.numel(), (env_ids.numel(),), device=self.device)
        return choices[choice_ids]

    @staticmethod
    def _validate_delay_step_choices(values: Sequence[int] | None) -> tuple[int, ...]:
        if values in (None, ""):
            return ()
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
            raise ValueError("robustness.delay_step_choices must be a sequence of non-negative integers.")

        choices: list[int] = []
        for value in values:
            if isinstance(value, bool):
                raise ValueError("robustness.delay_step_choices values must be non-negative integers.")
            if isinstance(value, float) and not value.is_integer():
                raise ValueError("robustness.delay_step_choices values must be non-negative integers.")
            try:
                step = int(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "robustness.delay_step_choices values must be non-negative integers."
                ) from exc
            if step < 0:
                raise ValueError("robustness.delay_step_choices values must be non-negative integers.")
            choices.append(step)
        return tuple(choices)

    def _velocity_response_active(self) -> bool:
        return bool(self.cfg.enabled and self.cfg.velocity_response_enabled)

    def _reset_velocity_response(self, env, env_ids: torch.Tensor):
        active = self._velocity_response_active()
        if active:
            self._require_velocity_interface(env)

        self.velocity_response_enabled[env_ids] = float(active)
        mode_id = VelocityResponseModel.NOISE_MODE_IDS[self.velocity_response_noise_mode] if active else 0
        self.velocity_response_noise_mode_id[env_ids] = float(mode_id)

        command = env.control_interface.get_command_state()
        initial_input_z = command["executed_command_z"][env_ids].to(
            device=self.device,
            dtype=torch.float32,
        )
        if not hasattr(env, "vrz"):
            raise ValueError("Velocity response reset requires env.vrz actual velocity state.")
        initial_z = env.vrz[env_ids].to(device=self.device, dtype=torch.float32)
        count = int(env_ids.numel())
        if active:
            tau_s = self._sample_velocity_response_parameter(
                count,
                self.cfg.velocity_response_tau_s_range,
                "velocity_response_tau_s_range",
                lower_bound=0.0,
            )
            gain = self._sample_velocity_response_parameter(
                count,
                self.cfg.velocity_response_gain_range,
                "velocity_response_gain_range",
                lower_bound=0.0,
                strict_lower=True,
            )
            bias = self._sample_velocity_response_parameter(
                count,
                self.cfg.velocity_response_bias_range,
                "velocity_response_bias_range",
            )
            noise_std = self._sample_velocity_response_parameter(
                count,
                self.cfg.velocity_response_noise_std_range,
                "velocity_response_noise_std_range",
                lower_bound=0.0,
            )
            ou_theta = self._sample_velocity_response_parameter(
                count,
                self.cfg.velocity_response_ou_theta_range,
                "velocity_response_ou_theta_range",
                lower_bound=0.0,
            )
            ou_mu = self._sample_velocity_response_parameter(
                count,
                self.cfg.velocity_response_ou_mu_range,
                "velocity_response_ou_mu_range",
            )
        else:
            tau_s = torch.zeros(count, device=self.device)
            gain = torch.ones(count, device=self.device)
            bias = torch.zeros(count, device=self.device)
            noise_std = torch.zeros(count, device=self.device)
            ou_theta = torch.zeros(count, device=self.device)
            ou_mu = torch.zeros(count, device=self.device)

        self.velocity_response_model.reset(
            env_ids,
            initial_z,
            tau_s=tau_s,
            gain=gain,
            bias=bias,
            noise_std=noise_std,
            ou_theta=ou_theta,
            ou_mu=ou_mu,
            initial_input_z=initial_input_z,
            sim_tau_s=torch.full(
                (count,),
                float(self.cfg.velocity_response_sim_tau_s),
                device=self.device,
            ),
            sim_gain=torch.full(
                (count,),
                float(self.cfg.velocity_response_sim_gain),
                device=self.device,
            ),
            sim_bias=torch.full(
                (count,),
                float(self.cfg.velocity_response_sim_bias),
                device=self.device,
            ),
        )

    def _apply_velocity_response(
        self,
        env,
        command: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        self._require_velocity_interface(env)
        step_dt = float(getattr(env, "step_dt", 0.0))
        if step_dt <= 0.0:
            raise ValueError("env.step_dt must be positive for velocity response integration.")
        if "executed_velocity" not in command:
            raise ValueError("Velocity response requires an 'executed_velocity' command state.")

        response_command = command["executed_velocity"].to(device=self.device, dtype=torch.float32).clone()
        compensated_z = self.velocity_response_model.step(
            response_command[:, 2],
            step_dt,
            self.velocity_response_noise_mode,
            noise_clip=float(self.cfg.velocity_response_noise_clip),
            max_abs_velocity=float(self.cfg.velocity_response_max_abs_velocity),
        )
        response_command[:, 2] = compensated_z
        self.velocity_response_enabled[:] = 1.0
        self.velocity_response_noise_mode_id[:] = float(
            VelocityResponseModel.NOISE_MODE_IDS[self.velocity_response_noise_mode]
        )
        env.control_interface.set_executed_delay_command(response_command)
        return env.control_interface.get_command_state()

    def _sync_velocity_response_passthrough(self, command: dict[str, torch.Tensor]):
        input_z = command["executed_command_z"].to(device=self.device, dtype=torch.float32)
        self.velocity_response_enabled[:] = 0.0
        self.velocity_response_noise_mode_id[:] = 0.0
        self.velocity_response_model.sync_passthrough(input_z)

    def _require_velocity_interface(self, env):
        if getattr(env.cfg, "interface_name", None) != "velocity":
            raise ValueError("robustness.velocity_response_enabled requires interface_name='velocity'.")

    def _validate_velocity_response_config(self):
        self._velocity_response_bounds(
            self.cfg.velocity_response_tau_s_range,
            "velocity_response_tau_s_range",
            lower_bound=0.0,
        )
        self._velocity_response_bounds(
            self.cfg.velocity_response_gain_range,
            "velocity_response_gain_range",
            lower_bound=0.0,
            strict_lower=True,
        )
        self._velocity_response_bounds(
            self.cfg.velocity_response_bias_range,
            "velocity_response_bias_range",
        )
        self._velocity_response_bounds(
            self.cfg.velocity_response_noise_std_range,
            "velocity_response_noise_std_range",
            lower_bound=0.0,
        )
        self._velocity_response_bounds(
            self.cfg.velocity_response_ou_theta_range,
            "velocity_response_ou_theta_range",
            lower_bound=0.0,
        )
        self._velocity_response_bounds(
            self.cfg.velocity_response_ou_mu_range,
            "velocity_response_ou_mu_range",
        )
        for field_name in ("velocity_response_noise_clip", "velocity_response_max_abs_velocity"):
            value = float(getattr(self.cfg, field_name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"robustness.{field_name} must be finite and non-negative.")

        sim_tau_s = float(self.cfg.velocity_response_sim_tau_s)
        if not math.isfinite(sim_tau_s) or sim_tau_s <= 0.0:
            raise ValueError("robustness.velocity_response_sim_tau_s must be finite and positive.")
        sim_gain = float(self.cfg.velocity_response_sim_gain)
        if not math.isfinite(sim_gain) or sim_gain <= 0.0:
            raise ValueError("robustness.velocity_response_sim_gain must be finite and positive.")
        sim_bias = float(self.cfg.velocity_response_sim_bias)
        if not math.isfinite(sim_bias):
            raise ValueError("robustness.velocity_response_sim_bias must be finite.")
        sim_max_abs_velocity = float(self.cfg.velocity_response_sim_max_abs_velocity)
        if not math.isfinite(sim_max_abs_velocity) or sim_max_abs_velocity != 0.0:
            raise ValueError(
                "robustness.velocity_response_sim_max_abs_velocity must be 0.0; "
                "plant saturation inversion is not supported."
            )

    def _sample_velocity_response_parameter(
        self,
        count: int,
        bounds: Sequence[float],
        field_name: str,
        *,
        lower_bound: float | None = None,
        strict_lower: bool = False,
    ) -> torch.Tensor:
        min_value, max_value = self._velocity_response_bounds(
            bounds,
            field_name,
            lower_bound=lower_bound,
            strict_lower=strict_lower,
        )
        unit = torch.rand(count, device=self.device)
        return min_value + (max_value - min_value) * unit

    @staticmethod
    def _velocity_response_bounds(
        bounds: Sequence[float],
        field_name: str,
        *,
        lower_bound: float | None = None,
        strict_lower: bool = False,
    ) -> tuple[float, float]:
        if not isinstance(bounds, Sequence) or isinstance(bounds, (str, bytes)) or len(bounds) != 2:
            raise ValueError(f"robustness.{field_name} must contain exactly [min, max].")
        min_value, max_value = (float(value) for value in bounds)
        if not math.isfinite(min_value) or not math.isfinite(max_value):
            raise ValueError(f"robustness.{field_name} values must be finite.")
        if min_value > max_value:
            raise ValueError(f"robustness.{field_name} must be ordered as [min, max].")
        if lower_bound is not None:
            if strict_lower:
                invalid = min_value <= lower_bound or max_value <= lower_bound
                relation = f"> {lower_bound:g}"
            else:
                invalid = min_value < lower_bound or max_value < lower_bound
                relation = f">= {lower_bound:g}"
            if invalid:
                raise ValueError(f"robustness.{field_name} values must be {relation}.")
        return min_value, max_value

    def _reset_external_disturbance(self, env, env_ids: torch.Tensor):
        speed_limit = float(self.cfg.human_vel_max_speed)
        if speed_limit > 0:
            env.drone_rope_plank.write_joint_velocity_limit_to_sim(
                torch.full((env_ids.numel(), len(env.slider_holder_joint_ids)), speed_limit,
                           device=self.device, dtype=torch.float32),
                joint_ids=env.slider_holder_joint_ids, env_ids=env_ids,
            )
        self.human_behavior.reset(
            env_ids, env.drone_rope_plank.data.default_joint_pos[:, env.slider_holder_joint_ids]
        )
        env.drone_rope_plank.set_joint_velocity_target(
            target=self.external_disturbance_vel_z[env_ids],
            joint_ids=env.slider_holder_joint_ids, env_ids=env_ids,
        )

    def _set_external_disturbance_target(self, env):
        env.drone_rope_plank.set_joint_velocity_target(
            target=self.external_disturbance_vel_z,
            joint_ids=env.slider_holder_joint_ids,
        )
