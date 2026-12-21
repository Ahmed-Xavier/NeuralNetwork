"""Composable route-progress reward with guarded closure and one-shot events."""
from dataclasses import dataclass, field
import math

DEFAULT_REWARD_WEIGHTS={"forward_progress":0.10,"backward_progress":0.15,"lateral_deviation":0.025,
    "heading_error":0.04,"steering_smoothness":0.015,"acceleration_smoothness":0.008,
    "time":0.01,"waypoint":0.5,"goal":20.0}

@dataclass
class RewardTracker:
    weights: dict=field(default_factory=lambda:dict(DEFAULT_REWARD_WEIGHTS))
    waypoint_count: int=20
    max_progress_per_step: float=2.0
    _last_progress: float|None=None
    _last_steering: float|None=None
    _last_acceleration: float|None=None
    _next_waypoint: int|None=None
    _goal_paid: bool=False
    _unwrapped_progress: float=0.0

    def reset(self, progress, steering=0.0, acceleration=0.0, route_length=None):
        self._last_progress=float(progress); self._last_steering=float(steering)
        self._last_acceleration=float(acceleration)
        spacing=float(route_length)/max(1,self.waypoint_count) if route_length else None
        self._next_waypoint=min(self.waypoint_count,max(0,int(float(progress)/spacing))) if spacing else None
        self._goal_paid=False
        self._unwrapped_progress=float(progress)

    def compute(self, *, state, progress, route_length, closed, requested_steering, requested_acceleration,
                terminated=False, goal_reached=False):
        if self._last_progress is None: self.reset(progress,requested_steering,requested_acceleration)
        if self._next_waypoint is None:
            spacing=route_length/max(1,self.waypoint_count)
            self._next_waypoint=min(self.waypoint_count,max(0,int(float(progress)/spacing)))
        delta=float(progress)-self._last_progress
        if closed and route_length>0:
            half=route_length/2
            if delta < -half: delta+=route_length
            elif delta > half: delta-=route_length
        # Guard against teleport/reset/wrap exploits. A valid 0.1 s step is far below this bound.
        delta=max(-self.max_progress_per_step,min(self.max_progress_per_step,delta))
        self._unwrapped_progress+=delta
        w=self.weights
        forward=w["forward_progress"]*max(delta,0.0)
        backward=-w["backward_progress"]*max(-delta,0.0)
        lateral=-w["lateral_deviation"]*max(0.0,abs(float(state["lateral_offset"]))-1.0)**2
        heading=-w["heading_error"]*abs(float(state["heading_error"])) / math.pi
        steer=-w["steering_smoothness"]*abs(float(requested_steering)-(self._last_steering or 0.0))
        accel=-w["acceleration_smoothness"]*abs(float(requested_acceleration)-(self._last_acceleration or 0.0))
        time=-w["time"]
        waypoint=0.0
        spacing=route_length/max(1,self.waypoint_count)
        while self._next_waypoint<self.waypoint_count and self._unwrapped_progress >= spacing*(self._next_waypoint+1):
            waypoint+=w["waypoint"]; self._next_waypoint+=1
        goal=0.0
        if goal_reached and not self._goal_paid:
            goal=w["goal"]; self._goal_paid=True
        components={"forward_progress":forward,"backward_progress":backward,"lateral_deviation":lateral,
                    "heading_error":heading,"steering_smoothness":steer,"acceleration_smoothness":accel,
                    "time":time,"waypoint":waypoint,"goal":goal,"progress_delta_m":delta}
        self._last_progress=float(progress); self._last_steering=float(requested_steering)
        self._last_acceleration=float(requested_acceleration)
        components["total"]=sum(components[k] for k in w)
        return components
