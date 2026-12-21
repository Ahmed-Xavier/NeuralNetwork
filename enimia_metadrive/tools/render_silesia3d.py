import metadrive.engine.core.engine_core as ec
_o = ec.init; ec.init = lambda **kw: _o(**{**kw, "msaa_samples": 0})
import sys, os, numpy as np; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from world.env import EnimiaTrackEnv
from PIL import Image
from metadrive.component.sensors.rgb_camera import RGBCamera
W, H = 1000, 560
env = EnimiaTrackEnv("silesia_ring", dict(use_render=False, image_observation=True, show_terrain=True, show_skybox=False, map_region_size=1024,
        stack_size=1, norm_pixel=False, sensors=dict(rgb_camera=(RGBCamera, W, H)),
        vehicle_config=dict(vehicle_model="enimia", image_source="rgb_camera")))
env.reset(); v = env.agent
for _ in range(5): env.step([0.0, 0.0])
cam = env.engine.get_sensor("rgb_camera")
p = np.array(v.position)
img = cam.perceive(to_float=False, new_parent_node=v.origin, position=[0.0, -9.0, 4.5], hpr=[0.0, -14.0, 0.0])
a = np.asarray(img)[..., :3][..., ::-1].astype("uint8"); Image.fromarray(a).save("silesia_chase.png"); print("start", p, a.shape, a.mean().round(1))
env.close()
