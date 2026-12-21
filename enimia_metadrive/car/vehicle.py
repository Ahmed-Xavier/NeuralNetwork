"""ENIMIA car for MetaDrive, rebuilt from the URDF in Ahmed-Xavier/Autonomous-outdoor-RC (branch: simulation).

Numbers come from ros2_ws/src/vehicle_description/urdf/enimia.urdf and its body meshes:
  mass 25.4 kg (sum of all links), axle distance 1.704 m (front axle x=+0.852, rear x=-0.852),
  front track 0.567 m, front tyre radius 0.21, rear tyre radius 0.18, steering limit 0.21 rad (12.03 deg),
  body box 2.685 x 0.77 m, 0.028..0.694 m above ground.
Approximation: the real car is a trike with ONE rear wheel on the centreline. MetaDrive needs four wheels,
so the rear wheel is modelled as two touching tyres (0.0175 m each, 0.035 m total = URDF) at y = +-0.00875.
"""
import os, math, shutil
from panda3d.core import Vec3
import metadrive
from metadrive.component.pg_space import ParameterSpace, BoxSpace, ConstantSpace
from metadrive.component.vehicle.base_vehicle import BaseVehicle
from metadrive.component.vehicle import vehicle_type as vt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
X_C = 0.1015            # chassis box centre, ahead of base_link (m)
FRONT_AXLE_X = 0.852
REAR_AXLE_X = -0.852
R_FRONT, R_REAR = 0.21, 0.18
C = 0.05                # clearance under the chassis box (a little more than the 0.028 mesh gap)

ENIMIA_PARAMS = dict(
    wheel_friction=ConstantSpace(0.9),
    max_engine_force=ConstantSpace(25),    # N, scaled from MetaDrive's 800 N for a 1100 kg car -> 25 kg car (ASSUMPTION)
    max_brake_force=ConstantSpace(5),      # N, same scaling (ASSUMPTION)
    max_steering=ConstantSpace(math.degrees(0.21)),   # 12.03 deg, from the URDF joint limit
    max_speed_km_h=ConstantSpace(40),      # ASSUMPTION, change freely
)

class EnimiaVehicle(BaseVehicle):
    PARAMETER_SPACE = ParameterSpace(ENIMIA_PARAMS)
    TIRE_RADIUS = R_FRONT
    TIRE_WIDTH = 0.035
    MASS = 25.4
    LATERAL_TIRE_TO_CENTER = 0.2835      # front wheels (y = +-0.2835, from the URDF)
    REAR_LATERAL = 0.00875               # rear: ONE real wheel (0.035 m wide) on the centreline, modelled as 2 touching tyres of 0.0175 m
    FRONT_WHEELBASE = FRONT_AXLE_X - X_C
    REAR_WHEELBASE = -(REAR_AXLE_X - X_C)
    CHASSIS_TO_WHEEL_AXIS = C
    DEFAULT_LENGTH = 2.685
    DEFAULT_WIDTH = 0.77
    DEFAULT_HEIGHT = 0.694 - C
    # glTF has ground at z=0. MetaDrive's car origin sits at mid-height of the chassis box (+ a little suspension sag),
    # so shift the model down by that amount (measured in the running simulation: origin z ~ 0.384 m above the road).
    path = ("enimia/vehicle.gltf", (1, 1, 1), (0, 0, R_FRONT - (0.694 - C) / 2 - 0.012), (0, 0, 0))

    @property
    def LENGTH(self): return self.DEFAULT_LENGTH
    @property
    def WIDTH(self): return self.DEFAULT_WIDTH
    @property
    def HEIGHT(self): return self.DEFAULT_HEIGHT

    def _create_wheel(self):
        # same as BaseVehicle, but front and rear tyres have their own radius (0.21 / 0.18)
        f_l, r_l, lat = self.FRONT_WHEELBASE, -self.REAR_WHEELBASE, self.LATERAL_TIRE_TO_CENTER
        zf, zr = R_FRONT - C, R_REAR - C
        wheels = []
        spec = [(Vec3(lat, f_l, zf), R_FRONT, True, True), (Vec3(-lat, f_l, zf), R_FRONT, True, False),
                (Vec3(self.REAR_LATERAL, r_l, zr), R_REAR, False, True), (Vec3(-self.REAR_LATERAL, r_l, zr), R_REAR, False, False)]
        for pos, radius, front, left in spec:
            wheel = self._add_wheel(pos, radius, front, left)
            # MetaDrive's default 0.5 permits large chassis roll on this narrow trike.
            wheel.setRollInfluence(0.12)
            wheels.append(wheel)
        return wheels


def register():
    """Install the model files into MetaDrive and register vehicle_model='enimia'."""
    dst = os.path.join(os.path.dirname(metadrive.__file__), "assets", "models", "enimia")
    src = os.path.join(HERE, "assets", "enimia")
    if not os.path.isdir(dst) or sorted(os.listdir(dst)) != sorted(os.listdir(src)):
        shutil.copytree(src, dst, dirs_exist_ok=True)
    vt.vehicle_type["enimia"] = EnimiaVehicle
    vt.vehicle_class_to_type[EnimiaVehicle] = "enimia"
