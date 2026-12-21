import metadrive.engine.core.engine_core as ec
_o = ec.init; ec.init = lambda **kw: _o(**{**kw, "msaa_samples": 0})   # keeps software rendering light
import sys, numpy as np; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from car import vehicle as enimia_vehicle; enimia_vehicle.register()
from PIL import Image
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera

W, H = 800, 450
env = MetaDriveEnv(dict(use_render=False, image_observation=True, map="S", traffic_density=0, log_level=50,
    show_terrain=False, show_skybox=False, stack_size=1, norm_pixel=False,
    sensors=dict(rgb_camera=(RGBCamera, W, H)),
    vehicle_config=dict(vehicle_model="enimia", image_source="rgb_camera")))
env.reset()
for _ in range(15): env.step([0.0, 0.0])          # let suspension settle
cam = env.engine.get_sensor("rgb_camera")
def shot(name, pos, hpr):
    img = cam.perceive(to_float=False, new_parent_node=env.agent.origin, position=pos, hpr=hpr)
    img = np.asarray(img)[..., :3][..., ::-1] if img.shape[-1] >= 3 else img     # BGR->RGB
    Image.fromarray(img.astype("uint8")).save(name); print("saved", name, img.shape)
shot("enimia_34.png",   [3.0, 4.2, 1.3], [143.0, -10.0, 0])
shot("enimia_side.png", [0.0,  0.0, 0.0], [90.0, 0, 0]) if False else shot("enimia_side.png", [5.0, 0.2, 0.55], [90.0, 0, 0])
shot("enimia_rear.png", [2.6, -4.3, 1.0], [31.0, -8.0, 0])
shot("enimia_top.png", [0.0, 0.0, 4.2], [0.0, -90.0, 0])
shot("enimia_back.png", [0.0, -2.6, 0.3], [0.0, 0.0, 0])
env.close()
