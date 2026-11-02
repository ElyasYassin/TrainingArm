import collections
import gym
import numpy as np
import scipy.stats
from myosuite.envs.myo.base_v0 import BaseV0


class ReachEnvV0(BaseV0):
    DEFAULT_OBS_KEYS = ['time', 'hand_qpos', 'hand_qvel', 'act', 'reach_err', 'obj_pos', 'palm_vel']

    DEFAULT_RWD_KEYS_AND_WEIGHTS = {
        'reach':     10.0,
        'jerk':      0.02,
        'act':       0.2,
        'path':      0.3,
        'terminal':  3.0,
    }

    DELAY = 1

    def __init__(self, model_path, obsd_model_path=None, seed=None, **kwargs):
        gym.utils.EzPickle.__init__(self, model_path, obsd_model_path, seed, **kwargs)
        super().__init__(model_path=model_path, obsd_model_path=obsd_model_path, seed=seed, env_credits=self.MYO_CREDIT)
        self._setup(**kwargs)

    def _setup(self,
               obj_xyz_range=None,
               obs_keys: list = DEFAULT_OBS_KEYS,
               drop_th=0.50,
               qpos_noise_range=None,
               obs_noise_std: float = 0,
               action_noise_std: float = 0,
               weighted_reward_keys: dict = DEFAULT_RWD_KEYS_AND_WEIGHTS,
               delay: int = DELAY,
               **kwargs,
               ):

        self.prep_duration = 0.04
        self.palm_sid = self.sim.model.site_name2id("IFtip")
        self.hand_center = self.sim.model.site_name2id("hand_center")
        self.start_pos = self.sim.data.site_xpos[self.palm_sid].copy()
        self.object_sid = self.sim.model.site_name2id("object_o")
        self.object_bid = self.sim.model.body_name2id("Object")
        self.obj_xyz_range = obj_xyz_range

        self.drop_th = drop_th
        self.qpos_noise_range = qpos_noise_range
        self.obs_noise_std = obs_noise_std
        self.action_noise_sigma = float(action_noise_std)
        self.max_episode_time = .32

        # Jerk smoothing (EMA)
        self.smoothed_jerk = np.zeros(3)
        self.jerk_alpha = 0.3
        # FIX A: Reduced normalization from 200² to 20².
        # Debug output showed jerk norms of 100-220 m/s³. At 200² the
        # jerk cost was ~0.25-1.2 per step — reasonable. But at the episode
        # timescale the peak is closer to 20 m/s³ for the smoothed signal,
        # so 20² gives a cost O(1) that's properly comparable to reach cost.
        # Monitor: jerk reward in rwd_dict should be -0.5 to -3.0 per step.
        self.jerk_scale_sq = 50.0 ** 2  # was 20² — too aggressive, 50² gives ~1-2 per step at typical norms

        self.initial_reach_dist = 0.15

        self.round_robin_targets = [
            [ 0.0613, -0.3140, 1.062],  # Right
            [ 0.0379, -0.2574, 1.062],  # Up-right
            [-0.0187, -0.2340, 1.062],  # Up
            [-0.0753, -0.2574, 1.062],  # Up-left
            [-0.0987, -0.3140, 1.062],  # Left
            [-0.0753, -0.3706, 1.062],  # Down-left
            [-0.0187, -0.3940, 1.062],  # Down
            [ 0.0379, -0.3706, 1.062],  # Down-right
        ]
        self.round_robin_index = 0

        super()._setup(
            obs_keys=obs_keys,
            weighted_reward_keys=weighted_reward_keys,
            action_noise_std=float(action_noise_std),
            **kwargs,
        )
        keyFrame_id = 0 if self.obj_xyz_range is None else 1
        self.init_qpos[:] = self.sim.model.key_qpos[keyFrame_id].copy()

        self.delay = delay
        self.obs_buffer = collections.deque(maxlen=delay + 1)

        # FIX B: Initialize prev_palm_vel to zeros (not None).
        # Previously the jerk chain required prev_palm_vel != None (step 1)
        # AND prev_acc != None (step 2), so jerk was zero for the first two
        # steps of every episode — missing the largest acceleration spike.
        # Now prev_palm_vel starts as zeros so acc is computed from step 1,
        # and jerk fires from step 2 (one step earlier per episode).
        # prev_acc stays None: still need one velocity sample for first acc.
        self.prev_palm_vel = np.zeros(3)
        self.prev_acc = None
        self.last_jerk = np.zeros(3)

    def get_obs_vec(self):
        return

    def get_obs_dict(self, sim):
        obs_dict = {}
        obs_dict['time'] = np.array([sim.data.time])
        obs_dict['hand_qpos'] = sim.data.qpos[:].copy()
        obs_dict['hand_qvel'] = sim.data.qvel[:].copy() * self.dt
        if sim.model.na > 0:
            obs_dict['act'] = sim.data.act[:].copy()
        obs_dict['obj_pos'] = sim.data.site_xpos[self.object_sid]
        obs_dict['palm_pos'] = sim.data.site_xpos[self.palm_sid].copy()
        obs_dict['reach_err'] = np.array(obs_dict['palm_pos']) - np.array(obs_dict['obj_pos'])

        # Palm velocity from finite difference of position
        if hasattr(self, 'obs_buffer') and len(self.obs_buffer) >= 1:
            prev = self.obs_buffer[-1]
            dt = float(obs_dict['time'][0] - prev['time'][0])
            dt = max(dt, 1e-6)
            palm_vel = (obs_dict['palm_pos'] - prev['palm_pos']) / dt
        else:
            dt = None
            palm_vel = np.zeros(3)

        obs_dict['palm_vel'] = palm_vel

        # Jerk via finite difference of acceleration with EMA smoothing.
        # FIX B (continued): prev_palm_vel is now always a valid array so the
        # if-guard is removed — acc_t is computed every step that has a valid dt.
        if dt is not None and dt > 1e-5:
            acc_t = (palm_vel - self.prev_palm_vel) / dt

            if self.prev_acc is not None:
                raw_jerk = (acc_t - self.prev_acc) / dt
                self.smoothed_jerk = (
                    self.jerk_alpha * raw_jerk +
                    (1.0 - self.jerk_alpha) * self.smoothed_jerk
                )
                self.last_jerk = self.smoothed_jerk.copy()

            self.prev_acc = acc_t

        self.prev_palm_vel = palm_vel.copy()

        # Observation buffer management
        if not hasattr(self, 'obs_buffer'):
            delay = getattr(self, 'delay', self.DELAY)
            self.obs_buffer = collections.deque(maxlen=delay + 1)
            self.delay = delay

        t_now = float(obs_dict['time'][0])
        do_append = True
        if len(self.obs_buffer) >= 1:
            t_last = float(self.obs_buffer[-1]['time'][0])
            if t_now <= t_last:
                do_append = False
        if do_append:
            obs_dict_copy = {
                key: value.copy() if isinstance(value, np.ndarray) else value
                for key, value in obs_dict.items()
            }
            self.obs_buffer.append(obs_dict_copy)

        # Build delayed observation
        if len(self.obs_buffer) < self.delay + 1:
            first_obs = self.obs_buffer[0]
            obs_delayed = {}
            obs_delayed['time'] = obs_dict['time'].copy()
            for key, value in obs_dict.items():
                if key == 'time':
                    continue
                delayed_val = first_obs.get(key, value)
                obs_delayed[key] = delayed_val.copy() if isinstance(delayed_val, np.ndarray) else delayed_val
        else:
            delayed_source = self.obs_buffer[0]
            obs_delayed = {}
            obs_delayed['time'] = obs_dict['time'].copy()
            for key, value in obs_dict.items():
                if key == 'time':
                    continue
                delayed_val = delayed_source.get(key, value)
                obs_delayed[key] = delayed_val.copy() if isinstance(delayed_val, np.ndarray) else delayed_val
            if len(self.obs_buffer) >= 2:
                t0 = float(self.obs_buffer[0]['time'][0])
                t1 = float(self.obs_buffer[1]['time'][0])
                dt_delayed = max(t1 - t0, 1e-6)
                obs_delayed['palm_vel'] = (
                    self.obs_buffer[1]['palm_pos'].copy() - self.obs_buffer[0]['palm_pos'].copy()
                ) / dt_delayed

        self.obs_delayed = obs_delayed

        # Sensory noise on delayed observation
        if self.obs_noise_std > 0:
            obs_noisy = {}
            for key, value in obs_delayed.items():
                if key in ('time', 'obj_pos'):
                    obs_noisy[key] = value.copy() if isinstance(value, np.ndarray) else value
                elif isinstance(value, np.ndarray):
                    noise = self.np_random.normal(0, self.obs_noise_std, size=value.shape)
                    obs_noisy[key] = value + noise
                else:
                    obs_noisy[key] = value
            return obs_noisy
        return obs_delayed

    def get_reward_dict(self, obs_dict):
        near_th = 0.02

        reach_err_vec = np.asarray(self.obs_delayed['reach_err']).flatten()
        reach_dist = float(np.linalg.norm(reach_err_vec))

        t = float(obs_dict['time'][0])
        T = self.max_episode_time
        solved = reach_dist < near_th
        done = solved or (t >= T)

        # ------------------------------------------------------------------ #
        # 1. REACH — squared L2 distance                                      #
        # ------------------------------------------------------------------ #
        reach_cost = float(np.dot(reach_err_vec, reach_err_vec))

        # ------------------------------------------------------------------ #
        # 2. JERK — smoothed squared jerk, normalised by 20²                 #
        # ------------------------------------------------------------------ #
        jerk_vec = self.smoothed_jerk.copy()
        jerk_cost_raw = float(np.dot(jerk_vec, jerk_vec))
        jerk_cost = jerk_cost_raw / max(self.jerk_scale_sq, 1e-12)

        # ------------------------------------------------------------------ #
        # 3. MUSCLE EFFORT                                                    #
        # FIX C: np.mean instead of np.dot/sum.                              #
        # np.dot(act, act) over 33 muscles = sum of squares ≈ 3–4 per step  #
        # which was 50–100× larger than reach cost, drowning the gradient.   #
        # np.mean keeps the cost in [0, 1] regardless of muscle count.       #
        # ------------------------------------------------------------------ #
        act_vec = np.asarray(self.obs_delayed['act']).flatten()
        act_cost = float(np.mean(act_vec ** 2))  # was np.dot(act_vec, act_vec)

        # ------------------------------------------------------------------ #
        # 4. PATH STRAIGHTNESS                                                #
        # FIX D: Added time gate t > 0.02 s.                                 #
        # At t=0.02 the arm fires its first muscles but velocity direction    #
        # is arbitrary (not yet aligned to target), causing path=-0.9 even   #
        # though no meaningful movement has occurred. Gate prevents this      #
        # spurious penalty from poisoning early-episode gradient signal.      #
        # ------------------------------------------------------------------ #
        vel_vec = np.asarray(self.obs_delayed['palm_vel']).flatten()
        vel_norm = float(np.linalg.norm(vel_vec))
        if vel_norm > 0.05 and reach_dist > 1e-4 and t >= 0.04:
            reach_dir = reach_err_vec / reach_dist
            vel_dir = vel_vec / vel_norm
            cross = np.cross(reach_dir, vel_dir)
            path_cost = float(np.dot(cross, cross))
        else:
            path_cost = 0.0

        # ------------------------------------------------------------------ #
        # 5. TERMINAL — squared endpoint error at episode end only            #
        # ------------------------------------------------------------------ #
        terminal_cost = float(np.dot(reach_err_vec, reach_err_vec)) if done else 0.0

        rwd_dict = collections.OrderedDict([
            ('reach',    float(-reach_cost)),
            ('jerk',     float(-jerk_cost)),
            ('act',      float(-act_cost)),
            ('path',     float(-path_cost)),
            ('terminal', float(-terminal_cost)),
        ])

        rwd_dict['sparse'] = float(-reach_dist)
        rwd_dict['solved'] = float(solved)
        rwd_dict['done'] = done

        rwd_dict['dense'] = np.sum([
            wt * rwd_dict[key]
            for key, wt in self.rwd_keys_wt.items()
            if key in rwd_dict
        ], axis=0)

        return rwd_dict

    def generate_target_pose(self):
        self.current_direction_index = self.round_robin_index
        obj_pos = np.array(self.round_robin_targets[self.round_robin_index])
        self.round_robin_index = (self.round_robin_index + 1) % len(self.round_robin_targets)
        self.sim.model.body_pos[self.object_bid] = obj_pos
        self.current_object_pos = obj_pos
        self.sim.forward()

    def reset(self, reset_qpos=None, reset_qvel=None):
        self.sim.data.qvel[:] = 0
        self.sim.data.ctrl[:] = 0
        if self.sim.model.na > 0:
            self.sim.data.act[:] = 0

        self.obs_buffer.clear()

        # FIX B (reset): mirrors _setup — prev_palm_vel resets to zeros so
        # jerk chain starts one step earlier each episode.
        self.prev_palm_vel = np.zeros(3)
        self.prev_acc = None
        self.last_jerk = np.zeros(3)
        self.smoothed_jerk = np.zeros(3)

        self.start_pos = self.sim.data.site_xpos[self.palm_sid].copy()

        if self.qpos_noise_range is not None:
            reset_qpos_local = (
                self.init_qpos +
                self.qpos_noise_range * (
                    self.sim.model.jnt_range[:, 1] - self.sim.model.jnt_range[:, 0]
                )
            )
            reset_qpos_local[-6:] = self.init_qpos[-6:]
        else:
            reset_qpos_local = reset_qpos

        self.generate_target_pose()

        self.initial_reach_dist = float(
            np.linalg.norm(self.current_object_pos - self.start_pos)
        )

        self.robot.sync_sims(self.sim, self.sim_obsd)
        obs = super().reset()
        return obs