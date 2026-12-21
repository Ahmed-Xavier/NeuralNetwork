import metadrive.engine.core.engine_core as ec
_o = ec.init; ec.init = lambda **kw: _o(**{**kw, "msaa_samples": 0})
import sys, os, numpy as np; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from world.env import EnimiaTrackEnv
from PIL import Image
from metadrive.component.sensors.rgb_camera import RGBCamera
W, H = 1000, 560
env = EnimiaTrackEnv("autonomous_challenge", dict(use_render=False, image_observation=True, show_terrain=True, show_skybox=False, map_region_size=512,
        stack_size=1, norm_pixel=False, sensors=dict(rgb_camera=(RGBCamera, W, H)),
        vehicle_config=dict(vehicle_model="enimia", image_source="rgb_camera")))
env.reset(); v = env.agent
for _ in range(5): env.step([0.0, 0.0])
cam = env.engine.get_sensor("rgb_camera")
try:
    cam.buffer.setClearColor((0.30, 0.50, 0.30, 1)); cam.buffer.setClearColorActive(True)
except Exception as e: print("clear colour:", e)
def shot(name, pos, hpr, parent=None):
    # shadow cascades follow the MAIN camera, so park it where the render camera is, otherwise shadows come out patchy
    env.engine.camera.reparentTo(env.engine.render); env.engine.camera.setPos(*pos); env.engine.camera.setHpr(*hpr)
    for _ in range(3):
        try: env.engine.pssm.update(type('T', (), {'cont': 1})())
        except Exception as e: print('pssm:', e)
    img = cam.perceive(to_float=False, new_parent_node=parent or env.engine.render, position=pos, hpr=hpr)
    a = np.asarray(img)[..., :3][..., ::-1].astype("uint8"); Image.fromarray(a).save(name); print(name, a.shape, a.mean().round(1))
shot("aerial_autonomous.png", [0.0, 0.0, 62.0], [0.0, -90.0, 0.0])
shot("oblique_autonomous.png", [-34.0, -42.0, 24.0], [-38.0, -28.0, 0.0])
env.close()
