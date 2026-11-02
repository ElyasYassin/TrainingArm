import collections
import gym
import numpy as np
import scipy.stats
from myosuite.envs.myo.base_v0 import BaseV0


class ReachEnvV0(BaseV0):
    DEFAULT_OBS_KEYS = ['time', 'hand_qpos', 'hand_qvel', 'act', 'reach_err', 'obj_pos', 'palm_vel']
    DEFAULT_RWD_KEYS_AND_WEIGHTS = {
    'reach': 1.0,        # primary driver (absolute distance)
    'vel':   0.5,        # hand jerk penalty
    'act': 0.1,
    'path':  0.3,        # path straightness penalty
    'solved': 1.0,       # success bonus
    'smooth_stop': 1.0,  # arrive with low velocity (descending bell-curve limb)
    'precision': 0.5
    }
    DELAY = 1 # Delay in timesteps
    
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
               delay:int = DELAY,
               **kwargs,
               ):
        
        self.prep_duration = 0.04
        self.palm_sid = self.sim.model.site_name2id("IFtip")
        self.hand_center = self.sim.model.site_name2id("hand_center")
        self.start_pos = self.sim.data.site_xpos[self.palm_sid].copy()
        self.object_sid = self.sim.model.site_name2id("object_o")
        self.object_bid = self.sim.model.body_name2id("Object")
        self.obj_xyz_range = obj_xyz_range 
        
        #self.target_pos = np.copy([-0.21968516789535328, -0.21249949997036174, 1.062])
        
        self.drop_th = drop_th
        self.qpos_noise_range = qpos_noise_range
        self.obs_noise_std = obs_noise_std  # Gaussian std for sensory feedback noise (0 = no noise)
        # Gaussian action noise std (0 = no noise). Applied in BaseV0.step().
        self.action_noise_sigma = float(action_noise_std)
        self.max_episode_time = .32
        self.solved = False

        self.round_robin_targets = [[ 0.0613, -0.3140, 1.062], # Right 
        [ 0.0379, -0.2574, 1.062], # Up-right 
        [-0.0187, -0.2340, 1.062], # Up 
        [-0.0753, -0.2574, 1.062], # Up-left 
        [-0.0987, -0.3140, 1.062], # Left 
        [-0.0753, -0.3706, 1.062], # Down-left 
        [-0.0187, -0.3940, 1.062], # Down 
        [ 0.0379, -0.3706, 1.062], # Down-right ]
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
        self.obs_buffer = collections.deque(maxlen=delay + 1)  # Store up to delay+1 observations

        # Jerk tracking / normalization
        self.prev_palm_vel = None          # v_{t-1}
        self.prev_acc = None               # a_{t-1}
        self.last_jerk = np.zeros(3)       # latest jerk vector
        # Normalize ||jerk|| (m/s^3) into a dimensionless ratio for numerical stability.
        # Typical minimum-jerk arm movements peak at ~100-300 m/s^3 for a 15 cm reach in ~0.3 s.
        # Setting the threshold to 200 m/s^3 means a "normal" smooth reach gives a ratio ~0.5-1.5,
        # producing a meaningful but not overwhelming penalty.
        self.jerk_norm_threshold = 200.0   # m/s^3 normalization scale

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

        # End-effector velocity from position change (used for jerk/kinematics)
        if hasattr(self, 'obs_buffer') and len(self.obs_buffer) >= 1:
            prev = self.obs_buffer[-1]
            dt = float(obs_dict['time'][0] - prev['time'][0])
            dt = max(dt, 1e-6)  # avoid division by zero
            palm_vel = (obs_dict['palm_pos'] - prev['palm_pos']) / dt
        else:
            dt = None
            palm_vel = np.zeros(3)

        obs_dict['palm_vel'] = palm_vel

        # Hand jerk: finite difference of acceleration
        # Skip jerk updates when dt is extremely small to avoid numerical blow-ups
        if dt is not None and dt > 1e-5:
            # a_t = (v_t - v_{t-1}) / dt
            if self.prev_palm_vel is not None:
                acc_t = (palm_vel - self.prev_palm_vel) / dt

                # jerk_t ≈ (a_t - a_{t-1}) / dt
                if self.prev_acc is not None:
                    jerk_vec = (acc_t - self.prev_acc) / dt
                    self.last_jerk = jerk_vec

                self.prev_acc = acc_t

        # Always track latest velocity (even on very small dt) for next-step derivatives
        self.prev_palm_vel = palm_vel.copy()

        # Initialize buffer if it doesn't exist
        if not hasattr(self, 'obs_buffer'):
            delay = getattr(self, 'delay', self.DELAY)
            self.obs_buffer = collections.deque(maxlen=delay + 1)
            self.delay = delay

        # Only append when time has advanced (avoid double-call same step corrupting buffer)
        t_now = float(obs_dict['time'][0])
        do_append = True
        if len(self.obs_buffer) >= 1:
            t_last = float(self.obs_buffer[-1]['time'][0])
            if t_now <= t_last:
                do_append = False
        if do_append:
            obs_dict_copy = {}
            for key, value in obs_dict.items():
                obs_dict_copy[key] = value.copy() if isinstance(value, np.ndarray) else value
            self.obs_buffer.append(obs_dict_copy)

        # Build delayed observation:
        # - 'time' should always be the *current* time (no delay)
        # - all other fields use the oldest available observation (obs_0) until buffer is full
        # - palm_vel for delayed obs is computed from (pos_next - pos_old)/dt so it reflects real velocity
        if len(self.obs_buffer) < self.delay + 1:
            # Warm-up: use the first observation (obs_0) for delayed fields
            first_obs = self.obs_buffer[0]  # Always use the first observation
            obs_delayed = {}
            obs_delayed['time'] = obs_dict['time'].copy() if isinstance(obs_dict['time'], np.ndarray) else obs_dict['time']
            for key, value in obs_dict.items():
                if key == 'time':
                    continue
                delayed_val = first_obs.get(key, value)
                obs_delayed[key] = delayed_val.copy() if isinstance(delayed_val, np.ndarray) else delayed_val
            # First observation had no previous step; palm_vel stays as-is (zeros)
        else:
            # Buffer is full: use the oldest element (delay steps ago) for non-time fields
            delayed_source = self.obs_buffer[0]
            obs_delayed = {}
            obs_delayed['time'] = obs_dict['time'].copy() if isinstance(obs_dict['time'], np.ndarray) else obs_dict['time']
            for key, value in obs_dict.items():
                if key == 'time':
                    continue
                delayed_val = delayed_source.get(key, value)
                obs_delayed[key] = delayed_val.copy() if isinstance(delayed_val, np.ndarray) else delayed_val
            # Compute palm_vel for delayed timestep from (pos at t+1 - pos at t) / dt
            if len(self.obs_buffer) >= 2:
                t0 = float(self.obs_buffer[0]['time'][0])
                t1 = float(self.obs_buffer[1]['time'][0])
                dt_delayed = max(t1 - t0, 1e-6)
                obs_delayed['palm_vel'] = (
                    self.obs_buffer[1]['palm_pos'].copy() - self.obs_buffer[0]['palm_pos'].copy()
                ) / dt_delayed

        self.obs_delayed = obs_delayed  # Keep clean for reward computation
        if self.obs_noise_std > 0:
            obs_noisy = {}
            for key, value in obs_delayed.items():
                # Keep time and target position noise-free; perturb only sensory feedback channels.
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
                
        reach_err = np.asarray(self.obs_delayed['reach_err']).flatten()
        reach_dist = float(np.linalg.norm(reach_err))
        
        t = float(obs_dict['time'][0])          
        T = self.max_episode_time

        # solved/done logic
        solved = (reach_dist < near_th)
        done = solved or (t >= T)

        # Global jerk penalty: applied every step regardless of distance to target.
        # Minimizing the integral of jerk-squared over the full trajectory is the
        # Flash & Hogan (1985) minimum-jerk objective, which produces a bell-curve
        # velocity profile as the emergent optimal solution.
        jerk_vec = getattr(self, 'last_jerk', np.zeros(3))
        jerk_norm = float(np.linalg.norm(jerk_vec))
        jerk_scale = getattr(self, 'jerk_norm_threshold', 200.0)
        # Normalize and clip to prevent numerical blow-ups from transient spikes.
        # Ceiling of 2.0 (max penalty = 4.0) prevents catastrophic -25 penalties at movement onset.
        jerk_ratio = float(np.clip(jerk_norm / max(jerk_scale, 1e-6), 0.0, 2.0))
        jerk_penalty = min(jerk_ratio ** 2, 0.6)
        
        # Path straightness: penalize angular deviation of velocity from reach direction.
        # Guard: skip if vel is negligible, target is at palm, or t < 0.04 s
        # (at t=0.02 velocity direction is arbitrary — gate prevents spurious early penalty).
        vel_vec = np.asarray(self.obs_delayed['palm_vel']).flatten()
        vel_norm = float(np.linalg.norm(vel_vec))
        if vel_norm > 0.05 and reach_dist > 1e-4 and t >= 0.04:
            reach_dir = reach_err / reach_dist
            vel_dir = vel_vec / vel_norm
            cross = np.cross(reach_dir, vel_dir)
            path_cost = float(np.dot(cross, cross))  # sin²(angle), range [0, 1]
        else:
            path_cost = 0.0
            
        near_band = 0.05
        precision = 0.0
        if reach_dist < near_band:
            precision = -(reach_dist / near_band) ** 2

        # Actuation penalty
        act_pen = np.linalg.norm(self.obs_delayed['act'], axis=-1)

        # Smooth-stop bonus: reward arriving at target with low velocity (descending bell-curve limb).
        # exp(-10*v²) = 1.0 at v=0, ~0.37 at v=0.3 m/s, ~0.02 at v=0.5 m/s.
        if reach_dist < 0.04:
            self.solved = True
            palm_speed = float(np.linalg.norm(self.obs_delayed.get('palm_vel', np.zeros(3))))
            smooth_stop = float(np.exp(-10.0 * palm_speed ** 2))
        else:
            smooth_stop = 0.0

        # Reward dictionary (vel key used as jerk penalty)
        rwd_dict = collections.OrderedDict([
            ('reach',      float(-10 * (reach_dist))),
            ('vel',        float(-jerk_penalty)),      # jerk penalty (normalized squared jerk)
            ('act',        float(-0.03 * (act_pen))),  # actuation effort penalty
            ('path',       float(-path_cost)),         # path straightness penalty
            ('solved',     float(solved)),
            ('smooth_stop', smooth_stop),
            ('precision', float(precision))
        ])

        rwd_dict['sparse'] = -1.0 * reach_dist + solved
        rwd_dict['solved'] = float(solved)
        rwd_dict['done'] = done

        # Weighted dense reward
        rwd_dict['dense'] = np.sum([wt * rwd_dict[key] for key, wt in self.rwd_keys_wt.items() if key in rwd_dict], axis=0)

        return rwd_dict
    
    def generate_target_pose(self):
        # Store the current index
        self.current_direction_index = self.round_robin_index

        # Select object position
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
            
        self.solved = False

        # Reset delay buffer for new episode
        self.obs_buffer.clear()

        # Reset jerk tracking
        self.prev_palm_vel = None
        self.prev_acc = None
        self.last_jerk = np.zeros(3)
           
        self.start_pos = self.sim.data.site_xpos[self.palm_sid].copy()
        if self.qpos_noise_range is not None:
            reset_qpos_local = self.init_qpos + self.qpos_noise_range*(self.sim.model.jnt_range[:,1]-self.sim.model.jnt_range[:,0])
            reset_qpos_local[-6:] = self.init_qpos[-6:]
        else:
            reset_qpos_local = reset_qpos

        self.generate_target_pose()
        self.initial_reach_dist = float(np.linalg.norm(self.current_object_pos - self.start_pos))
        self.robot.sync_sims(self.sim, self.sim_obsd)
        obs = super().reset()
        return obs 