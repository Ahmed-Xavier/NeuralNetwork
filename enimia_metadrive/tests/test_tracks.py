import sys, os, math, copy; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from car import vehicle as enimia_vehicle
from world import tracks as T
enimia_vehicle.register()
from metadrive.envs.metadrive_env import MetaDriveEnv

def lanes_of(env):
    out = []
    for a, d in env.current_map.road_network.graph.items():
        for b, ls in d.items(): out += [(a, b, l) for l in ls]
    return out

for tr in (T.autonomous_challenge(), T.silesia_ring()):
    cfg, fb = T.env_config(tr, use_render=False)
    print("\n==", tr["name"], "| width", round(tr["width"], 2), "| arcs", fb["n_arcs"], "| min arc radius", round(fb["min_radius"], 1),
          "| lap length", round(fb["lap_length"]), "m | start", [round(x, 1) for x in fb["start"]])
    env = MetaDriveEnv(cfg); env.reset()
    L = lanes_of(env); xs = []; 
    for a, b, l in L:
        for s in np.linspace(0, l.length, 6): xs.append(l.position(s, 0))
    xs = np.array(xs)
    print("lanes:", len(L), "| bbox x", xs[:,0].min().round(1), xs[:,0].max().round(1), "y", xs[:,1].min().round(1), xs[:,1].max().round(1))
    first = [l for a, b, l in L][0]
    print("first lane starts at", np.round(first.position(0, 0), 2), "heading", round(float(first.heading_theta_at(0)), 3))
    env.close()
