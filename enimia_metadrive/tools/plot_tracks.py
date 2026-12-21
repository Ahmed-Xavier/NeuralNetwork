import pickle, numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from world import tracks as T
res = pickle.load(open(sys.argv[1], "rb")); out = sys.argv[2]
tracks = {"autonomous_challenge": T.autonomous_challenge(), "silesia_ring": T.silesia_ring()}
def edges(C, w):
    d = np.gradient(C, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    nrm = np.stack([-d[:, 1], d[:, 0]], 1); return C + nrm * w / 2, C - nrm * w / 2
fig, ax = plt.subplots(1, 2, figsize=(15, 7.2), gridspec_kw=dict(width_ratios=[1, 1.15]))
for a, name in zip(ax, tracks):
    tr = tracks[name]; C, traj = res[name]; L, R = edges(C, tr["width"])
    a.fill(np.r_[L[:, 0], R[::-1, 0]], np.r_[L[:, 1], R[::-1, 1]], color="#3b3f46", zorder=1)
    a.plot(L[:, 0], L[:, 1], color="white", lw=1.0, zorder=2); a.plot(R[:, 0], R[:, 1], color="white", lw=1.0, zorder=2)
    a.plot(traj[:, 0], traj[:, 1], color="#2ec27e", lw=1.6, zorder=4, label="trike driven by a simple controller")
    a.plot(*C[0], "o", color="#ffd400", ms=7, zorder=5, label="start (heading +x)")
    a.set_aspect("equal"); a.set_facecolor("#e9e9e9"); a.grid(alpha=0.25)
    dev = np.max(np.min(np.linalg.norm(traj[:, None] - C[None], axis=2), axis=1)) if len(traj) < 700 else \
          np.max([np.min(np.linalg.norm(C - p, axis=1)) for p in traj[::5]])
    km = np.linalg.norm(np.diff(traj, axis=0), axis=1).sum() / 1000
    if name == "autonomous_challenge":
        ob = tr["objects"]
        for (x, y) in ob["obstacles"]: a.plot(x, y, "o", color="#f25c05", ms=9, zorder=6)
        a.plot(*ob["stop_sign"]["pos"], "s", color="#cc0505", ms=10, zorder=6, label="stop sign")
        a.plot([ob["stop_sign"]["line_x"]] * 2, [-18, -12], color="#ff5205", lw=3, zorder=3, label="stop line (x=20)")
        a.plot([ob["start_finish_x"]] * 2, [-18, -12], color="#ffd100", lw=3, zorder=3, label="start/finish (x=-10)")
        a.plot([], [], "o", color="#f25c05", label="obstacles (3 cylinders)")
        a.set_title(f"autonomous_challenge: 60 x 30 m loop, 6 m wide\nfull lap driven ({km*1000:.0f} m), max {dev:.2f} m off centre", fontsize=11)
    else:
        a.set_title(f"silesia_ring: 12 m wide, lap about 3.56 km\nfull lap driven ({km:.2f} km), max {dev:.2f} m off centre", fontsize=11)
    a.legend(loc="best", fontsize=8); a.set_xlabel("x (m)"); a.set_ylabel("y (m)")
plt.tight_layout(); plt.savefig(out, dpi=110)
