"""ENIMIA trike viewer: drive it yourself on your tracks, with a live readout.

    python viewer.py                          # autonomous_challenge
    python viewer.py --track silesia_ring

Keys   W / S  throttle / brake        A / D  steer        (arrow keys work too)
       1 / 2  autonomous_challenge / silesia_ring (reopens the window)
       R      reset                   H  MetaDrive's own key list        ESC  quit
Also two buttons at the top-left of the window.
"""
import argparse, math, os, sys, time
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ap = argparse.ArgumentParser()
ap.add_argument("--track", default="silesia_ring", choices=["autonomous_challenge", "silesia_ring"])
ap.add_argument("--size", default="1280x720")
ap.add_argument("--safe", action="store_true", help="light graphics (no anti-aliasing, small terrain): weak GPU / software rendering")
ap.add_argument("--frames", type=int, default=0, help="(testing) quit after N frames")
ap.add_argument("--shot", default="", help="(testing) save a screenshot of the window before quitting")
args = ap.parse_args()

if args.safe:
    import metadrive.engine.core.engine_core as ec
    _o = ec.init; ec.init = lambda **kw: _o(**{**kw, "msaa_samples": 0})

from world.env import EnimiaTrackEnv

W, H = [int(x) for x in args.size.split("x")]
REGION = {"autonomous_challenge": 512, "silesia_ring": 1024}
if args.safe: REGION = {k: min(v, 512 if k == "autonomous_challenge" else 1024) for k, v in REGION.items()}
MAX_SAFE_KMH = 25
SAFE_LATERAL_ACCEL = 3.5

state = dict(track=args.track, switch=None, reset=False, quit=False, assist=True, extra=False, hud=True)

def make_env(track):
    return EnimiaTrackEnv(track, dict(use_render=True, manual_control=True, window_size=(W, H), show_terrain=True,
                                      map_region_size=REGION[track], horizon=100000, show_interface=False, show_logo=False, show_fps=False,
                                      vehicle_config=dict(vehicle_model="enimia")))

def add_buttons(env):
    try:
        from direct.gui.DirectGui import DirectButton
        buttons=[]
        for i, (label, tr) in enumerate((("1  Autonomous challenge", "autonomous_challenge"), ("2  Silesia ring", "silesia_ring"))):
            b=DirectButton(text=label, scale=0.045, pos=(-0.62 + i * 0.62, 0, 0.94), parent=env.engine.aspect2d,
                           frameSize=(-6.8, 6.8, -0.55, 0.55), command=lambda t=tr: state.update(switch=t),
                           relief=1, text_fg=(1, 1, 1, 1), frameColor=(0.15, 0.15, 0.2, 0.85))
            buttons.append(b)
        return buttons
    except Exception as e:
        print("(buttons unavailable:", e, ")")

def bind_keys(env):
    env.engine.accept("1", lambda: state.update(switch="autonomous_challenge"))
    env.engine.accept("2", lambda: state.update(switch="silesia_ring"))
    env.engine.accept("r", lambda: state.update(reset=True))
    env.engine.accept("v", lambda: state.update(assist=not state["assist"]))
    env.engine.accept("f1", lambda: state.update(hud=not state["hud"]))
    env.engine.accept("f2", lambda: state.update(extra=not state["extra"]))
    env.engine.accept("escape", lambda: state.update(quit=True))

def hud(env, v, track, reward, total, note, t0):
    try:
        lane = v.lane; lon, lat = lane.local_coordinates(v.position)
        herr = math.degrees((v.heading_theta - lane.heading_theta_at(lon) + math.pi) % (2 * math.pi) - math.pi)
        edge = lane.width / 2 - abs(lat)
    except Exception:
        lat = herr = edge = float("nan")
    kmh = v.speed_km_h; steer = float(getattr(v, "steering", 0.0))
    if state["assist"]:
        speed=max(1.0,kmh/3.6); cap=math.degrees(math.atan(1.704*SAFE_LATERAL_ACCEL/(speed*speed)))
        v.max_steering=min(math.degrees(0.21),cap)
    else: v.max_steering=math.degrees(0.21)
    warn = "  !! TIP RISK: slow down" if kmh > MAX_SAFE_KMH and abs(steer) > 6 else ""
    text = {"Track": track.replace("_", " "),
            "Speed": f"{kmh:5.1f} km/h" + warn,
            "Steering": f"{steer:+5.1f} deg (max 12.0)",
            "Off centre": f"{lat:+5.2f} m   (edge in {edge:4.1f} m)",
            "Heading error": f"{herr:+5.1f} deg",
            "Roll": f"{math.degrees(float(v.roll)):+5.1f} deg",
            "Lap progress": f"{100 * getattr(v.navigation, 'route_completion', 0.0):5.1f} %",
            "Assist": "ON (V)" if state["assist"] else "OFF (V)"}
    if state["extra"]:
        text.update({"Heading error": f"{herr:+5.1f} deg", "Roll": f"{math.degrees(float(v.roll)):+5.1f} deg",
                     "Reward (step / total)": f"{reward:+.3f} / {total:+.1f}", "Time": f"{time.time()-t0:5.1f} s"})
    ob = env.track.get("objects", {})
    if "stop_sign" in ob: text["Distance to stop line"] = f"{ob['stop_sign']['line_x'] - v.position[0]:+6.1f} m"
    if note: text["Last episode"] = note
    return text

frame = 0
while not state["quit"]:
    track = state["track"]; state["switch"] = None
    env = make_env(track); env.reset(); buttons=add_buttons(env); bind_keys(env)
    from direct.gui.DirectGui import DirectLabel
    left=DirectLabel(parent=env.engine.aspect2d, text="", text_align=0, text_scale=0.032,
                     text_fg=(1,1,1,1), frameColor=(0.05,0.06,0.08,0.68), frameSize=(-0.04,0.66,-0.48,0.05),
                     pos=(-1.72,0,0.05))
    right=DirectLabel(parent=env.engine.aspect2d, text="", text_align=0, text_scale=0.032,
                      text_fg=(1,1,1,1), frameColor=(0.05,0.06,0.08,0.68), frameSize=(-0.04,0.66,-0.48,0.05),
                      pos=(1.05,0,0.05))
    v = env.agent; total = 0.0; reward = 0.0; note = ""; t0 = time.time()
    while not state["quit"] and state["switch"] is None:
        o, reward, te, tr, info = env.step([0.0, 0.0])         # manual_control: the keyboard drives
        total += reward; v = env.agent
        values=hud(env, v, track, reward, total, note, t0)
        left["text"]="\n".join(f"{k}: {val}" for k,val in values.items() if k in ("Track","Speed","Steering","Off centre","Lap progress","Assist","Last episode") or "TIP RISK" in val)
        right["text"]="\n".join((f"Throttle / brake: {v.throttle_brake:+.2f}",f"Steering input: {float(v.steering):+.2f}",
                                  f"Heading error: {values.get('Heading error','hidden')}",f"Roll: {values.get('Roll','hidden')}",
                                  f"Reward: {reward:+.3f} / {total:+.1f}",f"Time: {time.time()-t0:.1f} s")) if state["extra"] else \
                         f"Throttle / brake: {v.throttle_brake:+.2f}\nSteering input: {float(v.steering):+.2f}"
        left.show() if state["hud"] else left.hide()
        right.show() if state["hud"] else right.hide()
        for b in buttons: b.show() if state["hud"] else b.hide()
        env.render()
        frame += 1
        why = ("lap finished" if info.get("arrive_dest") else "left the road" if info.get("out_of_road") else
               "hit an object" if info.get("crash") else "")
        if not why and abs(float(v.roll)) > 0.8: why = "tipped over"
        if why or te or tr or state["reset"]:
            note = why or ("reset" if state["reset"] else "ended"); state["reset"] = False
            env.reset(); v = env.agent; total = 0.0; t0 = time.time()
        if args.frames and frame >= args.frames:
            if args.shot:
                from panda3d.core import Filename
                env.engine.win.saveScreenshot(Filename(args.shot)); print("screenshot", args.shot)
            state["quit"] = True
    env.close()
    if state["switch"]: state["track"] = state["switch"]
