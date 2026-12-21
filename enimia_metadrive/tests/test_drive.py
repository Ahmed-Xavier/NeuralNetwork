import sys, os, math, numpy as np; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from car import vehicle as enimia_vehicle
from world import tracks as T
enimia_vehicle.register()
from metadrive.envs.metadrive_env import MetaDriveEnv

def centerline(env, step=0.5):
    g = env.current_map.road_network.graph; node, pts = ">", []
    node = ">"; seen = set()
    while node in g and node not in seen:
        seen.add(node); nxt = list(g[node].keys())[0]; lane = g[node][nxt][0]
        for s in np.arange(0, lane.length, step): pts.append(lane.position(s, 0))
        node = nxt
    return np.array(pts)

def run(track, max_steps, speed_kmh=12, ld=6.0):
    from world.env import EnimiaTrackEnv
    env = EnimiaTrackEnv(track['name'], dict(use_render=False, horizon=max_steps + 10)); env.reset(); v = env.agent
    C = centerline(env); n = len(C); idx = 0; dev = 0; dist = 0; last = np.array(v.position); roll = 0; traj = []
    maxst = math.radians(12.03); L = 1.704
    for k in range(max_steps):
        p = np.array(v.position)
        lo, hi = max(0, idx - 20), min(n, idx + 60)
        idx = lo + int(np.argmin(np.linalg.norm(C[lo:hi] - p, axis=1)))
        dev = max(dev, np.linalg.norm(C[idx] - p))
        j = min(n - 1, idx + int(ld / 0.5)); d = C[j] - p
        err = (math.atan2(d[1], d[0]) - v.heading_theta + math.pi) % (2 * math.pi) - math.pi
        steer = math.atan2(2 * L * math.sin(err), ld)
        thr = 0.5 if v.speed_km_h < speed_kmh else (0.0 if v.speed_km_h < speed_kmh + 2 else -0.3)
        o, r, te, tr, info = env.step([float(np.clip(steer / maxst, -1, 1)), thr])
        dist += np.linalg.norm(np.array(v.position) - last); last = np.array(v.position); roll = max(roll, abs(float(v.roll)))
        traj.append(np.array(v.position))
        if te or tr: break
    print(f"{track['name']}: steps={k+1} (~{(k+1)*0.1:.0f} s) driven={dist:.0f} m | progress {idx*0.5:.0f}/{n*0.5:.0f} m | max dist from centreline {dev:.2f} m "
          f"(half width {track['width']/2:.1f}) | max roll {roll:.2f} rad | out_of_road={info.get('out_of_road')} crash={info.get('crash')} arrive_dest={info.get('arrive_dest')}")
    env.close(); return C, np.array(traj)

if __name__ == "__main__":
    import pickle
    res = {}
    res["autonomous_challenge"] = run(T.autonomous_challenge(), 1500)
    res["silesia_ring"] = run(T.silesia_ring(), 9000, speed_kmh=18, ld=10.0)
    pickle.dump(res, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "drive_results.pkl"), "wb"))
