"""Explicit action filter and intervention counters for the ENIMIA RL action."""
from collections import Counter
import math
import numpy as np

class SafetyLayer:
    def __init__(self,max_target_speed_kmh=25.0,max_steering=1.0,speed_dependent_steering=False,
                 safe_lateral_accel=3.5,wheelbase=1.704,steering_limit_deg=12.03):
        self.max_target_speed_kmh=float(max_target_speed_kmh); self.max_steering=float(max_steering)
        self.speed_dependent_steering=bool(speed_dependent_steering); self.safe_lateral_accel=float(safe_lateral_accel)
        self.wheelbase=float(wheelbase); self.steering_limit_rad=math.radians(steering_limit_deg)
        self.reset()
    def reset(self): self.action_count=0; self.intervention_count=0; self.by_constraint=Counter(); self.total_override_magnitude=0.0
    def filter(self,action,current_speed_kmh=0.0):
        original=np.asarray(action,dtype=np.float64).copy()
        if original.shape!=(2,): raise ValueError("action must have shape (2,)")
        clean=np.nan_to_num(original,nan=0.0,posinf=1.0,neginf=-1.0)
        executed=clean.copy(); causes=[]
        clipped=np.clip(executed[0],-self.max_steering,self.max_steering)
        if clipped!=executed[0]: causes.append("steering_range"); executed[0]=clipped
        speed=np.clip(executed[1],0.0,self.max_target_speed_kmh/25.0)
        if speed!=executed[1]: causes.append("target_speed_range"); executed[1]=speed
        if self.speed_dependent_steering:
            v=max(0.0,float(current_speed_kmh))/3.6
            cap=1.0 if v<0.1 else min(1.0,math.atan(self.wheelbase*self.safe_lateral_accel/(v*v))/self.steering_limit_rad)
            steer=np.clip(executed[0],-cap,cap)
            if steer!=executed[0]: causes.append("speed_steering_limit"); executed[0]=steer
        magnitude=float(np.linalg.norm(executed-np.nan_to_num(original,nan=0.0,posinf=1.0,neginf=-1.0)))
        intervened=bool(causes); self.action_count+=1
        if intervened:
            self.intervention_count+=1; self.total_override_magnitude+=magnitude
            for cause in causes: self.by_constraint[cause]+=1
        return {"original_action":original.astype(np.float32),"executed_action":executed.astype(np.float32),
                "constraints":causes,"override_magnitude":magnitude,"intervened":intervened}
    def statistics(self):
        return {"actions":self.action_count,"interventions":self.intervention_count,
                "intervention_fraction":self.intervention_count/self.action_count if self.action_count else 0.0,
                "by_constraint":dict(self.by_constraint),"total_override_magnitude":self.total_override_magnitude}
