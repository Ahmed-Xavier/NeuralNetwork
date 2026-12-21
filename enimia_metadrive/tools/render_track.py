import metadrive.engine.core.engine_core as ec
_o = ec.init; ec.init = lambda **kw: _o(**{**kw, "msaa_samples": 0})
import sys, os, numpy as np; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from world.env import EnimiaTrackEnv
from PIL import Image
from metadrive.component.sensors.rgb_camera import RGBCamera
env = EnimiaTrackEnv("autonomous_challenge", dict(use_render=False, image_observation=True, show_terrain=False, show_skybox=False,
        stack_size=1, norm_pixel=False, sensors=dict(rgb_camera=(RGBCamera, 800, 450)),
        vehicle_config=dict(vehicle_model="enimia", image_source="rgb_camera")))
env.reset(); v = env.agent
v.set_position([2.0, -15.0]); v.set_heading_theta(0.0)
for _ in range(10): env.step([0.0, 0.0])
cam = env.engine.get_sensor("rgb_camera")
img = cam.perceive(to_float=False, new_parent_node=v.origin, position=[0.0, -4.5, 1.9], hpr=[0.0, -8.0, 0])
Image.fromarray(np.asarray(img)[..., :3][..., ::-1].astype("uint8")).save("enimia_scene.png"); print("saved", np.asarray(img).shape)
env.close()
