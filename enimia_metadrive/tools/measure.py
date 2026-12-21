import metadrive.engine.core.engine_core as ec
_o = ec.init; ec.init = lambda **kw: _o(**{**kw, "msaa_samples": 0})
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from car import vehicle as enimia_vehicle; enimia_vehicle.register()
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.component.vehicle.base_vehicle import BaseVehicle
from metadrive.component.sensors.rgb_camera import RGBCamera
env = MetaDriveEnv(dict(use_render=False, image_observation=True, map="S", traffic_density=0, log_level=50,
    show_terrain=False, show_skybox=False, stack_size=1, norm_pixel=False,
    sensors=dict(rgb_camera=(RGBCamera, 64, 36)), vehicle_config=dict(vehicle_model="enimia", image_source="rgb_camera")))
env.reset()
for _ in range(15): env.step([0, 0])
v = env.agent
print("origin world z:", round(v.origin.getZ(env.engine.render),3), " position:", [round(float(x),3) for x in v.position], "heading", round(float(v.heading_theta),3))
m = BaseVehicle.model_collection["enimia/vehicle.gltf"]
b = m.getTightBounds(env.engine.render)
print("body model world bounds min", [round(x,3) for x in b[0]], "max", [round(x,3) for x in b[1]])
for i, w in enumerate(v.origin.findAllMatches("wheel")):
    p = w.getPos(env.engine.render); print("wheel", i, "world pos", [round(x,3) for x in p])
env.close()
