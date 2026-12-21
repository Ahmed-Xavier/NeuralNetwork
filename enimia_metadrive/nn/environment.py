"""Gymnasium interface around the existing ENIMIA MetaDrive environment."""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from world.env import EnimiaTrackEnv
from nn.observations import (OBSERVATION_SHAPES, LOOKAHEAD_METRES, RouteGeometry,
                             map_observation, observation_from_state, vehicle_state)
from nn.rewards import RewardTracker
from nn.safety import SafetyLayer

class EnimiaRLEnv(gym.Env):
    """Normalized steering plus target-speed fraction mapped to MetaDrive controls."""
    metadata = {"render_modes": []}

    def __init__(self, track="autonomous_challenge", render_mode=None, speed_kp=0.08, max_episode_steps=1500,
                 waypoint_count=20,reward_weights=None,safety_config=None):
        super().__init__()
        if render_mode is not None:
            raise ValueError("RL environment is headless; use the separate viewer for graphics")
        if track != "autonomous_challenge":
            raise ValueError("Initial RL task supports autonomous_challenge only")
        self.track_name=track; self.speed_kp=float(speed_kp); self.waypoint_count=int(waypoint_count)
        if self.waypoint_count<1: raise ValueError("waypoint_count must be >= 1")
        self.action_space=spaces.Box(low=np.array([-1.0,0.0],np.float32), high=np.array([1.0,1.0],np.float32),dtype=np.float32)
        # Dict components keep vehicle state, full map lookahead, and sparse
        # waypoint guidance separate for a future custom PPO feature extractor.
        self.observation_space=spaces.Dict({key:spaces.Box(-10.0,10.0,shape=shape,dtype=np.float32)
                                            for key,shape in OBSERVATION_SHAPES.items()})
        self.reward_weights=reward_weights
        self.safety=SafetyLayer(**(safety_config or {}))
        self.reward_tracker=RewardTracker(weights=dict(reward_weights) if reward_weights else RewardTracker().weights,
                                          waypoint_count=self.waypoint_count)
        self.base=EnimiaTrackEnv(track,dict(use_render=False,manual_control=False,log_level=50,horizon=max_episode_steps,
                                          spawn_track_objects=False,vehicle_config=dict(vehicle_model="enimia")))
        self._last_state=None; self.route=None; self._route_progress=0.0

    def _observe(self):
        self._last_state=vehicle_state(self.base.agent)
        self._route_progress=self.route.progress(self.base.agent)
        return {"vehicle":observation_from_state(self._last_state),
                "map_lookahead":map_observation(self.route,self._last_state["position"],self._last_state["heading"],self._route_progress),
                "waypoint_guidance":self.route.waypoint_guidance(self._last_state["position"],self._last_state["heading"],
                                                                  self._route_progress,self.waypoint_count)}

    def get_state(self):
        """Return a copy of the latest named raw state for diagnostics."""
        if self._last_state is None: raise RuntimeError("call reset() before get_state()")
        state=dict(self._last_state); state["position"]=self._last_state["position"].copy()
        return state

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # MetaDrive's one-scenario config only accepts scenario index 0;
        # seed the Gym wrapper RNG independently and keep the scenario fixed.
        _, info=self.base.reset(seed=0)
        self.route=RouteGeometry(self.base.current_map.road_network)
        obs=self._observe()
        self.safety.reset()
        self.reward_tracker.reset(self._route_progress,self._last_state["steering"],0.0,self.route.length)
        return obs, {"scenario_seed":0,"route_progress_m":self._route_progress,"route_length_m":self.route.length}

    def step(self, action):
        a=np.asarray(action,dtype=np.float32)
        if a.shape!=(2,): raise ValueError("action must be a [steering, target_speed_fraction] pair")
        vehicle=self.base.agent
        filtered=self.safety.filter(a,float(vehicle.speed_km_h))
        safe_action=filtered["executed_action"]
        target=float(safe_action[1])*self.safety.max_target_speed_kmh; speed_error=target-float(vehicle.speed_km_h)
        accel=float(np.clip(self.speed_kp*speed_error,-1.0,1.0))
        _,_,terminated,truncated,base_info=self.base.step([float(safe_action[0]),accel])
        observation=self._observe()
        info={key:bool(base_info[key]) for key in ("crash","out_of_road","arrive_dest","max_step") if key in base_info}
        components=self.reward_tracker.compute(state=self._last_state,progress=self._route_progress,route_length=self.route.length,
                closed=self.route.closed,requested_steering=float(np.nan_to_num(a[0])),requested_acceleration=float(np.nan_to_num(a[1])),
                terminated=bool(terminated),goal_reached=bool(info.get("arrive_dest",False)))
        vehicle_action=np.asarray([safe_action[0],accel],dtype=np.float32)
        info.update(policy_action=np.asarray(a,dtype=np.float32),safety_filtered_action=safe_action.copy(),
                    vehicle_control_action=vehicle_action,requested_action=np.asarray(a,dtype=np.float32),
                    executed_action=vehicle_action,target_speed_kmh=target,reward_components=components,
                    safety_intervention={k:v for k,v in filtered.items()},safety_statistics=self.safety.statistics(),
                    route_progress_m=self._route_progress,route_completion=self._route_progress/self.route.length)
        reward=float(components["total"])
        return observation,float(reward),bool(terminated),bool(truncated),info

    def close(self):
        self.base.close()
