"""Your two Gazebo tracks rebuilt as MetaDrive maps.

autonomous_challenge : 60 x 30 m rectangle loop, 6 m wide, start (-5,-15) heading +X (from autonomous_challenge.sdf)
silesia_ring         : 3.6 km circuit, 12 m wide, centreline = midpoints of the two edges of silesia_ring.obj

A MetaDrive road is made of straight pieces and circular arcs, so every polyline corner is replaced by a circular
arc (a "fillet") tangent to both sides. Real corners of the rectangle are square; here they are rounded (radius 9 m,
a little above the car's 8 m minimum turning radius).
"""
import copy, math, json, os, re
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------- 1. track definitions ----------
def autonomous_challenge():
    # centreline rectangle x=+-30, y=+-15 (road boxes of autonomous_challenge.sdf), driven counter-clockwise from the spawn point
    pts = [(-5, -15), (30, -15), (30, 15), (-30, 15), (-30, -15)]
    return dict(name="autonomous_challenge", width=6.0, points=pts, closed=True, rmax=9.0,
                objects=dict(
                    stop_sign=dict(pos=(22.0, -11.3), line_x=20.0),
                    obstacles=[(8.0, -13.0), (14.0, -17.0), (0.0, 12.7)],   # cylinders r=0.18 m, h=0.6 m
                    start_finish_x=-10.0))


def silesia_ring(sdf_path=None, repo=r"C:\My files\Autonomous-outdoor-RC"):
    """Load ordered road-slice centres and collision width from the Gazebo world."""
    import xml.etree.ElementTree as ET
    path = sdf_path or os.path.join(repo, "ros2_ws", "src", "simulation", "worlds", "silesia_ring.sdf")
    if not os.path.isfile(path):
        path = os.path.join(HERE, "world", "tracks", "silesia_ring.sdf")
    root = ET.parse(path).getroot()
    segments = []
    for model in root.iter("model"):
        name = model.get("name", "")
        if not re.fullmatch(r"track_segment_\d{4}", name): continue
        pose = np.fromstring(model.findtext("pose", ""), sep=" ")
        box = model.find("link/collision/geometry/box/size")
        if pose.size == 6 and box is not None:
            size = np.fromstring(box.text, sep=" ")
            segments.append((int(name[-4:]), pose, size))
    segments.sort(key=lambda x: x[0])
    if len(segments) < 3: raise ValueError(f"No track segments found in {path}")
    center = np.array([x[1][:2] for x in segments])
    # Collision boxes are 15 m laterally; the painted racing surface is 12 m
    # wide (edge lines at +/-5.87 m in the target definition supplied by user).
    # Keep the full box width separately for plotting/diagnostics.
    return dict(name="silesia_ring", width=12.0, sdf_box_width=float(np.median([x[2][1] for x in segments])),
                points=[tuple(p) for p in center], closed=True, rmax=400.0, objects={},
                sdf_path=path, sdf_poses=np.array([x[1] for x in segments]), sdf_box_sizes=np.array([x[2] for x in segments]),
                sdf_yaws=np.array([x[1][5] for x in segments]))

def gps_to_xy(lat, lon):
    lat0, lon0 = math.radians(50.3568), 18.4027
    return (6378137.0 * math.cos(lat0) * math.radians(lon - lon0), 6378137.0 * math.radians(lat - 50.3568))

def xy_to_gps(x, y):
    lat0 = math.radians(50.3568)
    return (50.3568 + math.degrees(y / 6378137.0), 18.4027 + math.degrees(x / (6378137.0 * math.cos(lat0))))


# ---------- 2. polyline -> straight + arc blocks ----------
def _wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi

def _ring_fit_blocks(track, max_deviation=0.3):
    """Approximate the SDF with filleted corners, enforcing MetaDrive's curve limits."""
    P=np.asarray(track["points"],float); n=len(P)
    # Keep every second center (~6 m spacing) to smooth pose jitter without
    # changing the circuit shape. MetaDrive accepts configured angles below
    # its random-generation range; those are required for this dense track.
    Q=P[::2]
    simplified=dict(points=[tuple(p) for p in Q],closed=True,rmax=60.0)
    fb=fillet_blocks(simplified)
    fb["approximation_points"]=Q
    return fb

def fillet_blocks(track):
    P = np.array(track["points"], float)
    n = len(P)
    seg = [P[(i + 1) % n] - P[i] for i in range(n)]
    L = [np.linalg.norm(x) for x in seg]
    hd = [math.atan2(x[1], x[0]) for x in seg]
    turn = [_wrap(hd[i] - hd[i - 1]) for i in range(n)]                   # turn AT vertex i (from seg i-1 to seg i)
    r, t = [0.0] * n, [0.0] * n
    for i in range(n):
        th = abs(turn[i])
        if th < math.radians(0.05): continue                              # (almost) straight vertex: no arc
        tan_half = math.tan(th / 2)
        room = 0.45 * min(L[i - 1], L[i])                                 # tangent length may use 45 % of each side
        r[i] = min(track["rmax"], room / tan_half)
        t[i] = r[i] * tan_half
    start = P[0] + t[0] * np.array([math.cos(hd[0]), math.sin(hd[0])])

    def dist(a, b):                                                       # polyline length from vertex a forward to vertex b
        d, k = 0.0, a
        while True:
            d += L[k]; k = (k + 1) % n
            if k == b: return d
    seq = [i for i in range(1, n) if r[i] > 0] + ([0] if r[0] > 0 else [])
    MAXS = 60.0                                  # MetaDrive's road detection fails on very long single lanes -> cap pieces
    def straights(total):
        out = []
        while total > 0.05:
            out.append(min(total, MAXS)); total -= out[-1]
        return out
    blocks = [dict()]                                                     # placeholder for FirstPGBlock
    first_total = dist(0, seq[0]) - t[0] - t[seq[0]]
    pieces = straights(first_total) or [0.5]
    for p in pieces[1:]:
        blocks.append(dict(id="S", pre_block_socket_index=0, length=float(p)))
    lap = first_total
    for k, i in enumerate(seq):
        if k + 1 < len(seq): trailing = dist(i, seq[k + 1]) - t[i] - t[seq[k + 1]]
        elif i == 0: trailing = 0.05
        else: trailing = dist(i, 0) - t[i]                                # last arc -> back to the start point
        pc = straights(trailing) or [0.05]
        blocks.append(dict(id="C", pre_block_socket_index=0, length=float(pc[0]),
                           radius=float(r[i]), angle=float(math.degrees(abs(turn[i]))), dir=int(turn[i] < 0)))
        for p in pc[1:]:
            blocks.append(dict(id="S", pre_block_socket_index=0, length=float(p)))
        lap += abs(turn[i]) * r[i] + trailing
    return dict(start=[float(start[0]), float(start[1])], heading=hd[0], first_length=float(pieces[0]),
                blocks=blocks, lap_length=float(lap), min_radius=float(min([x for x in r if x > 0] or [0])),
                n_arcs=int(sum(1 for x in r if x > 0)))


# ---------- 3. MetaDrive plumbing ----------
def single_direction_roads():
    """MetaDrive roads come with an opposite lane; remove it so the whole width is ONE lane driven in one direction."""
    from metadrive.component.pgblock.pg_block import PGBlock
    from metadrive.component.pgblock.first_block import FirstPGBlock
    d = list(PGBlock.__init__.__defaults__); d[1] = True; PGBlock.__init__.__defaults__ = tuple(d)       # remove_negative_lanes
    f = list(FirstPGBlock.__init__.__defaults__); f[3] = True; FirstPGBlock.__init__.__defaults__ = tuple(f)

def env_config(track, **extra):
    single_direction_roads()
    fb = _ring_fit_blocks(track) if track["name"] == "silesia_ring" else fillet_blocks(track)
    if track["name"] == "silesia_ring":
        # FirstPGBlock has a fixed 10 m entrance; its exit road must extend
        # beyond that entrance to keep the following blocks attached forward.
        fb["first_length"] = max(fb["first_length"], 12.0)
    cfg = dict(
        map_config=dict(type="pg_map_file", config=copy.deepcopy(fb["blocks"]), lane_width=track["width"], lane_num=1,
                        exit_length=fb["first_length"], start_position=fb["start"]),
        traffic_density=0.0, accident_prob=0.0, num_scenarios=1, log_level=50,
        vehicle_config=dict(vehicle_model="enimia"))
    cfg.update(extra)
    return cfg, fb
