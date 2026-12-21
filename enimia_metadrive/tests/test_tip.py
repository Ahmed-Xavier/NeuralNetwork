import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from car import vehicle as enimia_vehicle; enimia_vehicle.register()
from metadrive.envs.metadrive_env import MetaDriveEnv
for target in (10, 15, 20, 25, 30):
    env = MetaDriveEnv(dict(use_render=False, map="S", traffic_density=0, log_level=50, vehicle_config=dict(vehicle_model="enimia")))
    env.reset(); v = env.agent; mx = 0
    for i in range(300):                       # reach target speed going straight
        env.step([0.0, 0.6 if v.speed_km_h < target else 0.05])
        if v.speed_km_h >= target: break
    for i in range(30):                         # full left lock, cruise
        env.step([1.0, 0.05 if v.speed_km_h >= target - 1 else 0.3]); mx = max(mx, abs(float(v.roll)))
    print(f"full lock at ~{target} km/h: max roll {mx:.2f} rad ({'TIPPED' if mx > 0.5 else 'ok'})")
    env.close()
