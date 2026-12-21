import sys, os, math, numpy as np; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from world.env import EnimiaTrackEnv
from tests.test_drive import centerline
env = EnimiaTrackEnv("autonomous_challenge", dict(use_render=False))
for k in range(3):
    env.reset(); print("reset", k + 1, "objects spawned:", len(env._spawned), [type(o).__name__ for o in env._spawned], "positions", [tuple(np.round(o.position, 1)) for o in env._spawned])
v = env.agent; C = centerline(env); n = len(C); idx = 0; maxst = math.radians(12.03); crash = False; dev = 0
for k in range(1500):
    p = np.array(v.position); lo, hi = max(0, idx - 20), min(n, idx + 60)
    idx = lo + int(np.argmin(np.linalg.norm(C[lo:hi] - p, axis=1))); dev = max(dev, np.linalg.norm(C[idx] - p))
    d = C[min(n - 1, idx + 12)] - p; err = (math.atan2(d[1], d[0]) - v.heading_theta + math.pi) % (2 * math.pi) - math.pi
    steer = math.atan2(2 * 1.704 * math.sin(err), 6.0)
    o, r, te, tr, info = env.step([float(np.clip(steer / maxst, -1, 1)), 0.5 if v.speed_km_h < 12 else 0.0])
    crash = crash or info.get("crash_object") or info.get("crash")
    if te or tr: break
print("lap with objects: steps", k + 1, "| progress", idx * 0.5, "/", n * 0.5, "m | max dev", round(dev, 2), "| crash", crash, "| arrive_dest", info.get("arrive_dest"), "| route_completion", info.get("route_completion"), "| out_of_road", info.get("out_of_road"))
env.close()
