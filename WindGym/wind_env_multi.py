from pettingzoo import ParallelEnv

import functools
from copy import copy

import numpy as np
from gymnasium.spaces import Box
from .wind_farm_env import WindFarmEnv

"""
This is the multi agent version of the wind farm env. It just wraps the wind farm env and makes it behave in a way that pettingzoo can understand.
We use the parallel env from pettingzoo, as all agents act at the same time.
The main difference between this and the single agent version is that we have to unpack the actions and observations for each agent, and we have to make sure that the actions are in the right format for the wind farm env.
"""


class WindFarmEnvMulti(ParallelEnv, WindFarmEnv):
    metadata = {
        "name": "MultiFarm_environment_v0",
        "render_modes": ["human", "rgb_array"],
    }

    def __init__(
        self,
        turbine,
        x_pos,
        y_pos,
        n_passthrough=20,
        ws_scaling_min: float = 0.0,
        ws_scaling_max: float = 30.0,
        wd_scaling_min: float = 0,
        wd_scaling_max: float = 360,
        ti_scaling_min: float = 0.0,
        ti_scaling_max: float = 1.0,
        yaw_scaling_min: float = -45,
        yaw_scaling_max: float = 45,
        TurbBox="Default",
        turbtype="MannGenerate",
        backend: str = "dynamiks",
        config=None,
        Baseline_comp=False,
        yaw_init=None,
        render_mode=None,
        fix_turbines=False,
        show_indices=True,
        fontsize=15,
        axes_lw=1.0,
        colorbar_vmax_step=2.0,
        seed=None,
        dt_sim=1,  # Simulation timestep in seconds
        dt_env=1,  # Environment timestep in seconds
        yaw_step_sim=1,
        yaw_step_env=1,  # How many degrees the yaw angles can change pr. step
        fill_window=True,
        sample_site=None,
        HTC_path=None,
        reset_init=False,
        burn_in_passthroughs=2,
        cleanup_on_time_limit: bool = True,
        wd_function=None,
        power_ref_function=None,
        max_turb_move=2,
        **kwargs,
    ):
        """Multi-agent (PettingZoo ParallelEnv) view of WindFarmEnv.

        Extra keyword arguments (``max_time_steps``, ``delay``,
        ``keep_hawc_results``, ``op_lookup``, ``wd_est_tau``, ...) are forwarded
        to ``WindFarmEnv.__init__`` unchanged, so callers no longer have to set
        them as attributes after construction.

        Note on seeding: like WindFarmEnv, ``seed`` is only consumed when
        ``reset_init=True``; otherwise pass it to the first ``reset(seed=...)``.
        """
        self.n_turb = len(x_pos)  # n_turb needed before possible_agents
        self.possible_agents = ["turbine_" + str(r) for r in range(self.n_turb)]
        # a mapping between agent name and ID. Used to get the correct observations and infos.
        self.agent_name_mapping = dict(
            zip(self.possible_agents, list(range(len(self.possible_agents))))
        )
        # call the init function of the parent class.
        WindFarmEnv.__init__(
            self,
            turbine=turbine,
            x_pos=x_pos,
            y_pos=y_pos,
            n_passthrough=n_passthrough,
            ws_scaling_min=ws_scaling_min,
            ws_scaling_max=ws_scaling_max,
            wd_scaling_min=wd_scaling_min,
            wd_scaling_max=wd_scaling_max,
            ti_scaling_min=ti_scaling_min,
            ti_scaling_max=ti_scaling_max,
            yaw_scaling_min=yaw_scaling_min,
            yaw_scaling_max=yaw_scaling_max,
            TurbBox=TurbBox,
            turbtype=turbtype,
            backend=backend,
            config=config,
            Baseline_comp=Baseline_comp,
            yaw_init=yaw_init,
            render_mode=render_mode,
            fix_turbines=fix_turbines,
            show_indices=show_indices,
            fontsize=fontsize,
            axes_lw=axes_lw,
            colorbar_vmax_step=colorbar_vmax_step,
            seed=seed,
            dt_sim=dt_sim,
            dt_env=dt_env,
            yaw_step_sim=yaw_step_sim,
            yaw_step_env=yaw_step_env,
            fill_window=fill_window,
            sample_site=sample_site,
            HTC_path=HTC_path,
            reset_init=reset_init,
            burn_in_passthroughs=burn_in_passthroughs,
            cleanup_on_time_limit=cleanup_on_time_limit,
            wd_function=wd_function,
            power_ref_function=power_ref_function,
            max_turb_move=max_turb_move,
            **kwargs,
        )

        # self.act_var is inherited from WindFarmEnv (1, or 2 when
        # derate_action=True and yaw_action=True → per-agent [yaw, derate])
        # Define the observation and action space
        # The obsevations pr turbine is:
        turbine_obs_var = self.farm_measurements.turb_mes[0].observed_variables()
        # The observations for the farm is:
        farm_obs_var = self.farm_measurements.farm_mes.observed_variables()
        # farm_obs_var = self.farm_measurements.farm_observed_variables
        # The observations for each agents is the number of observations for the
        # turbine + the number of observations for the farm + the farm-level
        # power-tracking tail (setpoint/error/preview). The tracking tail lives
        # on FarmMes, not the inner farm TurbMes, so it must be added here. It is
        # 0-width when tracking is off (get_tracking() -> empty), leaving the
        # non-tracking obs_var unchanged.
        self.obs_var = (
            turbine_obs_var + farm_obs_var + len(self.farm_measurements.get_tracking())
        )
        # Per-turbine widths of the parent's flat observation vector
        # [turb_0 | turb_1 | ... | farm (+ tracking)], used to rebuild the
        # per-agent observations from the parent's obs on the truncating step
        # (when farm_measurements has already been torn down).
        if self.derate_action and not self.yaw_action and not self.derate_mask.all():
            raise ValueError(
                "derate_turbines with yaw_action=False would leave agents without actions"
            )
        self._turb_obs_widths = [
            tm.observed_variables() for tm in self.farm_measurements.turb_mes
        ]

        self.timestep = 0

    def render(
        self,
        fix_turbines=False,
        show_indices=None,
        fontsize=None,
        axes_lw=None,
        colorbar_vmax_step=None,
    ):
        return WindFarmEnv.render(
            self,
            fix_turbines=fix_turbines,
            show_indices=show_indices,
            fontsize=fontsize,
            axes_lw=axes_lw,
            colorbar_vmax_step=colorbar_vmax_step,
        )

    def _get_obs_multi(self):
        """
        Concatenate the observations of the turbines and the farm, pr agent.
        Also clip it between -1 and 1.
        """
        if self.farm_measurements is None:
            # Environment has been truncated and cleaned up by parent, return zero-filled obs
            observations = {
                a: np.zeros(self.observation_space(a).shape, dtype=np.float32)
                for a in self.agents
            }
        else:
            observations = {
                a: (
                    np.clip(
                        np.concatenate(
                            [
                                turbine_mes.get_measurements(scaled=True),
                                self.farm_measurements.farm_mes.get_measurements(
                                    scaled=True
                                ),
                                # Farm-level power-tracking command, identical for
                                # every agent. Empty (no-op) when tracking is off.
                                self.farm_measurements.get_tracking(scaled=True),
                            ]
                        ),
                        -1.0,
                        1.0,
                    ).astype(np.float32)
                )
                for a, turbine_mes in zip(self.agents, self.farm_measurements.turb_mes)
            }
        return observations

    def _get_infos(self):
        """
        Return info dictionary.
        """

        infos = {}
        for a in self.agents:
            agent_idx = self.agent_name_mapping[a]
            if self.farm_measurements is None:
                # Environment has been truncated and cleaned up by parent, return empty info dict
                info_dict = {}
            else:
                info_dict = {
                    "yaw angles agent": self.current_yaw[agent_idx],
                    "yaw angles measured": self.farm_measurements.turb_mes[
                        agent_idx
                    ].get_yaw(),
                    "Wind speed Global": self.ws,
                    "Wind speed at turbine": self.current_ws[agent_idx],
                    "Wind speed at turbine measured": self.farm_measurements.turb_mes[
                        agent_idx
                    ].get_ws(),
                    "Wind speed at farm measured": self.farm_measurements.get_ws_farm(),
                    "Wind direction Global": self.wd,
                    "Wind direction at turbine": self.current_wd[agent_idx],
                    "Wind direction at turbine measured": self.farm_measurements.turb_mes[
                        agent_idx
                    ].get_wd(),
                    "Wind direction at farm measured": self.farm_measurements.get_wd_farm(),
                    "Turbulence intensity": self.ti,
                    "Power agent": self.fs.windTurbines.power().sum(),
                    "Power turbine agent": self.fs.windTurbines.power()[agent_idx],
                    "Turbine x positions": self.fs.windTurbines.positions_xyz[0][
                        agent_idx
                    ],
                    "Turbine y positions": self.fs.windTurbines.positions_xyz[1][
                        agent_idx
                    ],
                }
                if self.derate_action:
                    info_dict["derate agent"] = self.current_derate[agent_idx]
                    info_dict["derate command"] = self.derate_command[agent_idx]
                    info_dict["derate measured"] = self.farm_measurements.turb_mes[
                        agent_idx
                    ].get_derate()
                if self.power_tracking is not None:
                    # Farm-level tracking signals, shared across agents — the same
                    # four keys the single-agent env exposes (wind_farm_env.py).
                    info_dict["Power reference"] = self.power_setpoint
                    info_dict["Tracking error"] = (
                        self.farm_pow_deq[-1] - self.power_setpoint
                    )
                    info_dict["Tracking error window mean"] = float(
                        np.mean(self.farm_pow_deq)
                        - np.mean(self.power_tracking.ref_deque)
                    )
                    info_dict["Power reference preview"] = self.power_preview
                if self.Baseline_comp:
                    info_dict["yaw angles base"] = self.fs_baseline.windTurbines.yaw[
                        agent_idx
                    ]  # Per turbine yaw
                    info_dict["Power baseline"] = (
                        self.fs_baseline.windTurbines.power().sum()
                    )  # Total farm power
                    info_dict["Power pr turbine baseline"] = (
                        self.fs_baseline.windTurbines.power()[agent_idx]
                    )  # Per turbine power
                    info_dict["Wind speed at turbines baseline"] = np.linalg.norm(
                        self.fs_baseline.windTurbines.rotor_avg_windspeed, axis=1
                    )[agent_idx]

            infos[a] = info_dict
        return infos

    def _obs_multi_from_parent(self, parent_obs):
        """Split the parent's flat obs [turb_0|...|turb_n-1|farm(+tracking)]
        into the per-agent [turb_i | farm(+tracking)] layout of _get_obs_multi.
        Same scaling/clipping as the parent (already applied)."""
        parent_obs = np.asarray(parent_obs, dtype=np.float32).reshape(-1)
        offsets = np.cumsum([0] + list(self._turb_obs_widths))
        farm_part = parent_obs[offsets[-1] :]
        return {
            a: np.concatenate(
                [parent_obs[offsets[i] : offsets[i + 1]], farm_part]
            ).astype(np.float32)
            for i, a in enumerate(self.possible_agents)
        }

    # parent info key -> per-agent info key, for array-valued (per-turbine) entries
    _PER_TURBINE_INFO_KEYS = {
        "yaw angles agent": "yaw angles agent",
        "yaw angles measured": "yaw angles measured",
        "Wind speed at turbines": "Wind speed at turbine",
        "Wind speed at turbines measured": "Wind speed at turbine measured",
        "Wind direction at turbines": "Wind direction at turbine",
        "Wind direction at turbines measured": "Wind direction at turbine measured",
        "Power pr turbine agent": "Power turbine agent",
        "Turbine x positions": "Turbine x positions",
        "Turbine y positions": "Turbine y positions",
        "derate agent": "derate agent",
        "derate command": "derate command",
        "derate measured": "derate measured",
        "yaw angles base": "yaw angles base",
        "Power pr turbine baseline": "Power pr turbine baseline",
        "Wind speed at turbines baseline": "Wind speed at turbines baseline",
    }
    _FARM_INFO_KEYS = (
        "Wind speed Global",
        "Wind speed at farm measured",
        "Wind direction Global",
        "Wind direction at farm measured",
        "Turbulence intensity",
        "Power agent",
        "Power reference",
        "Tracking error",
        "Tracking error window mean",
        "Power reference preview",
        "Power baseline",
    )

    def _infos_from_parent(self, parent_info):
        """Per-agent infos rebuilt from the parent's info dict (same keys as
        _get_infos), for the truncating step where the live sims are gone."""
        infos = {}
        for a in self.possible_agents:
            i = self.agent_name_mapping[a]
            d = {}
            for src, dst in self._PER_TURBINE_INFO_KEYS.items():
                if src in parent_info:
                    v = np.asarray(parent_info[src]).reshape(-1)
                    if v.size > i:
                        d[dst] = v[i]
            for k in self._FARM_INFO_KEYS:
                if k in parent_info:
                    d[k] = parent_info[k]
            infos[a] = d
        return infos

    def reset(self, seed=None, options=None):
        # Clear the agents list before calling parent reset,
        # as parent reset populates relevant internal state
        # and we then rebuild the agents list for the new episode.
        # This ensures that when _get_obs_multi/_get_infos are called below,
        # self.agents is correctly populated for the new episode.
        self.agents = copy(self.possible_agents)

        # call the reset function of the parent class.
        WindFarmEnv.reset(self, seed, options)

        # Then we unpack the observations and infos, and make them fit the parallel_env format.
        # self.agents = copy(self.possible_agents)
        self.timestep = 0

        # Get observations and infos
        observations = self._get_obs_multi()
        infos = self._get_infos()

        return observations, infos

    def step(self, actions):
        """
        The step function.
        We unpack the actions, and call the step function of the parent class.
        """

        # Extract all actions. Each agent supplies act_var values; the parent
        # env expects them grouped by variable: [yaw_0..yaw_n | derate_0..derate_n]
        # (or a single group when act_var == 1). Index by self.agents so the
        # mapping is by agent name, not by the dict's insertion order.
        # Agents of turbines outside derate_turbines send [yaw] only: their
        # derate slot is padded with 0 and masked off by the parent env.
        act_mat = np.zeros((len(self.agents), self.act_var), dtype=np.float32)
        for r, a in enumerate(self.agents):
            v = np.atleast_1d(actions[a])[: self._agent_act_dim(a)]
            act_mat[r, : v.size] = v  # (n_agents, act_var)
        all_action = act_mat.T.reshape(-1)

        # Call the parent WindFarmEnv's step method
        parent_obs, parent_reward, parent_terminated, parent_truncated, parent_info = (
            WindFarmEnv.step(self, all_action)
        )

        # IMPORTANT: Check if the environment was truncated by the parent step call.
        # https://farama.org/Gymnasium-Terminated-Truncated-Step-API#theory
        # https://arxiv.org/pdf/1712.00378
        # https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/

        # If it was, self.farm_measurements will be None.
        if parent_truncated:
            # The parent computed the real final observation/info BEFORE it tore
            # the flow sims down (cleanup_on_time_limit), so rebuild the per-agent
            # views from those instead of returning zeros / empty dicts: the last
            # transition of the episode is as real as the others.
            if self.farm_measurements is None:
                observations = self._obs_multi_from_parent(parent_obs)
                infos = self._infos_from_parent(parent_info)
            else:
                observations = self._get_obs_multi()
                infos = self._get_infos()

            # For rewards, use the last reward from the parent step, as the episode is now ending.
            # You might want a specific reward for truncation here, but using parent_reward is a safe default.
            rewards = {
                a: parent_reward for a in self.possible_agents
            }  # Apply to all possible agents

            # Set truncation flags for all agents
            truncations = {a: True for a in self.possible_agents}
            terminations = {
                a: False for a in self.possible_agents
            }  # Truncation, not termination

            # Clear the list of active agents, as per PettingZoo convention for a finished episode.
            self.agents = []

            return observations, rewards, terminations, truncations, infos

        # If not truncated, proceed normally
        observations = self._get_obs_multi()
        infos = self._get_infos()

        # Rewards are the same for all agents in this environment.
        rewards = {a: parent_reward for a in self.agents}

        # Use the flags returned by the parent step
        truncations = {a: parent_truncated for a in self.agents}
        terminations = {a: parent_terminated for a in self.agents}

        return observations, rewards, terminations, truncations, infos

    def _init_spaces(self):
        """
        This is done as to remove that functionality from the parent class.
        """
        pass

    # Observation space should be defined here.
    # lru_cache allows observation and action spaces to be memoized, reducing clock cycles required to get each agent's space.
    # If your spaces change over time, remove this line (disable caching).
    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        # gymnasium spaces are defined and documented here: https://gymnasium.farama.org/api/spaces/
        return Box(low=-1.0, high=1.0, shape=(self.obs_var,), dtype=np.float32)
        # return self._observation_spaces[agent]

    # Action space should be defined here.
    # If your spaces change over time, remove this line (disable caching).
    def _agent_act_dim(self, agent):
        """act_var, minus the derate entry for turbines outside derate_turbines."""
        if self.derate_action and not self.derate_mask[self.agent_name_mapping[agent]]:
            return self.act_var - 1
        return self.act_var

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return Box(
            low=-1.0, high=1.0, shape=(self._agent_act_dim(agent),), dtype=np.float32
        )
        # return self._action_spaces[agent]

    def close(self):
        """
        Explicitly call WindFarmEnv.close() since MRO would otherwise
        call ParallelEnv.close() which is a no-op.
        """
        WindFarmEnv.close(self)
