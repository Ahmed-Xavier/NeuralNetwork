import metadrive.engine.core.engine_core as ec
_o = ec.init; ec.init = lambda **kw: _o(**{**kw, "msaa_samples": 0})
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from car import vehicle as enimia_vehicle; enimia_vehicle.register()
from metadrive.envs.metadrive_env import MetaDriveEnv
env = MetaDriveEnv(dict(use_render=False, map="S", traffic_density=0, log_level=50,
                        vehicle_config=dict(vehicle_model="enimia")))
env.reset()
v = env.agent
print("class:", type(v).__name__, "mass:", v.config["mass"] or v.MASS, "max_steer_deg:", round(v.max_steering,2))
for i,w in enumerate(v.wheels): print("wheel", i, "radius", round(w.getWheelRadius(),3))
for i in range(120): o,r,te,tr,info = env.step([0.0, 0.6])
print("after 120 steps: speed km/h =", round(v.speed_km_h,1), "z =", round(v.position[0],2), round(v.position[1],2))
env.close()

# turning test: full steer at speed, watch for tipping
env = MetaDriveEnv(dict(use_render=False, map="S", traffic_density=0, log_level=50, vehicle_config=dict(vehicle_model="enimia")))
env.reset(); v = env.agent; mx = 0
for i in range(150):
    env.step([1.0 if i > 40 else 0.0, 0.8])
    mx = max(mx, abs(v.roll))
print("turning test: speed", round(v.speed_km_h,1), "km/h, max |roll| rad =", round(float(mx),3))
env.close()
