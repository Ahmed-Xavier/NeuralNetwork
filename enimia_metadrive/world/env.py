"""One-line access to the ENIMIA trike on your two tracks.

    from world.env import EnimiaTrackEnv
    env = EnimiaTrackEnv("autonomous_challenge")   # or "silesia_ring"
    obs, info = env.reset()
"""
import copy, os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from car import vehicle as enimia_vehicle
from world import tracks as T, objects as O
from metadrive.envs.metadrive_env import MetaDriveEnv

enimia_vehicle.register(); O.register_assets()

class EnimiaTrackEnv(MetaDriveEnv):
    def __init__(self, track="autonomous_challenge", config=None):
        config = dict(config or {})
        self.spawn_track_objects = bool(config.pop("spawn_track_objects", True))
        self.track = {"autonomous_challenge": T.autonomous_challenge, "silesia_ring": T.silesia_ring}[track]()
        cfg, self.fb = T.env_config(self.track, **config)
        super().__init__(cfg)

    def reset(self, *args, **kwargs):
        if getattr(self, "_spawned", None) and self.engine is not None:        # remove our objects before MetaDrive resets
            self.engine.clear_objects([o.id for o in self._spawned], force_destroy=True)
            self._spawned = []
        # MetaDrive consumes the block list while building the map, so give it a fresh copy each time
        self.config["map_config"]["config"] = copy.deepcopy(self.fb["blocks"])
        out = super().reset(*args, **kwargs)
        ob = self.track.get("objects", {}) if self.spawn_track_objects else {}
        self._spawned = []
        for (x, y) in ob.get("obstacles", []):
            self._spawned.append(self.engine.spawn_object(O.TrackObstacle, position=(x, y), heading_theta=0, static=True))
        if "stop_sign" in ob:
            x, y = ob["stop_sign"]["pos"]
            self._spawned.append(self.engine.spawn_object(O.StopSign, position=(x, y), heading_theta=0, static=True))
        return out

    def _is_arrive_destination(self, vehicle):
        # The loops end where they start, so MetaDrive's own "arrived" test would fire at step 1.
        # Count a lap as finished only after 99.5 % of the route has been driven.
        return bool(getattr(vehicle.navigation, "route_completion", 0.0) > 0.995)
