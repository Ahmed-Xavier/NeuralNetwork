"""Stop sign and orange cylinders of autonomous_challenge.sdf as MetaDrive objects."""
import os, shutil, numpy as np, trimesh
from trimesh.visual.material import PBRMaterial
import metadrive
from panda3d.bullet import BulletCylinderShape, BulletBoxShape
from panda3d.core import Vec3, TransformState
from metadrive.component.static_object.traffic_object import TrafficObject
from metadrive.engine.asset_loader import AssetLoader
from metadrive.engine.physics_node import BaseRigidBodyNode
from metadrive.constants import MetaDriveType

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "assets", "enimia_objects")

def _mat(rgba, m=0.0, r=0.6): return PBRMaterial(baseColorFactor=rgba, metallicFactor=m, roughnessFactor=r)

def _write(scene, name):
    files = scene.export(file_type="gltf", merge_buffers=True)
    stem = name.replace(".gltf", "")
    for fn, data in files.items():
        data = data if isinstance(data, bytes) else data.encode()
        if fn.endswith(".gltf"):
            txt = data.decode()
            for b in [k for k in files if not k.endswith(".gltf")]: txt = txt.replace(b, stem + ".bin")
            open(os.path.join(OUT, name), "w").write(txt)
        else:
            open(os.path.join(OUT, stem + ".bin"), "wb").write(data)

def build_assets():
    """glTF is Y-up: gltf (x, y, z) = panda (x, z, -y)  ->  height is gltf-y, panda-forward is -gltf-z."""
    os.makedirs(OUT, exist_ok=True)
    # obstacle: cylinder r=.18 h=.6, centred on its origin, orange (.95 .36 .02)
    c = trimesh.creation.cylinder(radius=0.18, height=0.6, sections=32)
    c.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))     # z-axis -> y-axis (up)
    c.visual = trimesh.visual.TextureVisuals(material=_mat((242, 92, 5, 255)))
    s = trimesh.Scene(); s.add_geometry(c, node_name="cyl"); _write(s, "obstacle.gltf")
    # stop sign: pole r=.045 h=2.6 (grey), red board .12 x .85 x .85 at (-.02, 0, +.15) from the pole centre (SDF), pole centre at 1.3 m
    pole = trimesh.creation.cylinder(radius=0.045, height=2.6, sections=24)
    pole.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    pole.visual = trimesh.visual.TextureVisuals(material=_mat((178, 178, 178, 255), 0.5, 0.4))
    # SDF frame: x forward (board is thin along x), y left, z up  ->  panda x,y,z  -> gltf (x, z, -y)
    board = trimesh.creation.box(extents=(0.12, 0.85, 0.85))             # thin along x (the driving direction), 0.85 wide and 0.85 high
    board.apply_translation((-0.02, 0.15, 0.0))                            # -0.02 m along x, +0.15 m up (as in the SDF)
    board.visual = trimesh.visual.TextureVisuals(material=_mat((204, 5, 5, 255)))
    s = trimesh.Scene(); s.add_geometry(pole, node_name="pole"); s.add_geometry(board, node_name="board"); _write(s, "stop_sign.gltf")

def register_assets():
    dst = os.path.join(os.path.dirname(metadrive.__file__), "assets", "models", "enimia_objects")
    if not os.path.isdir(OUT): build_assets()
    shutil.copytree(OUT, dst, dirs_exist_ok=True)


class TrackObstacle(TrafficObject):
    """Orange cylinder, radius .18 m, height .6 m (obstacle_1..3 of the world file)."""
    RADIUS, HEIGHT, MASS = 0.18, 0.6, 5
    CLASS_NAME = MetaDriveType.TRAFFIC_CONE
    def __init__(self, position, heading_theta, lane=None, static=True, random_seed=None, name=None):
        super().__init__(position, heading_theta, lane, random_seed, name)
        self.add_body(BaseRigidBodyNode(self.name, self.CLASS_NAME))
        self.body.addShape(BulletCylinderShape(self.RADIUS, self.HEIGHT))
        self.set_static(static)
        if self.render:
            if TrackObstacle.MODEL is None:
                TrackObstacle.MODEL = self.loader.loadModel(AssetLoader.file_path("models", "enimia_objects", "obstacle.gltf"))
            TrackObstacle.MODEL.instanceTo(self.origin)
    top_down_length = property(lambda s: s.RADIUS * 4); top_down_width = property(lambda s: s.RADIUS * 4)
    top_down_color = property(lambda s: (242, 92, 5)); LENGTH = property(lambda s: s.RADIUS); WIDTH = property(lambda s: s.RADIUS)


class StopSign(TrafficObject):
    """Grey pole (r=.045, 2.6 m) with a red .85 x .85 board. In the Gazebo world it has no collision; here only the thin pole does."""
    RADIUS, HEIGHT, MASS = 0.045, 2.6, 5
    CLASS_NAME = MetaDriveType.TRAFFIC_BARRIER
    def __init__(self, position, heading_theta, lane=None, static=True, random_seed=None, name=None):
        super().__init__(position, heading_theta, lane, random_seed, name)
        self.add_body(BaseRigidBodyNode(self.name, self.CLASS_NAME))
        self.body.addShape(BulletCylinderShape(self.RADIUS, self.HEIGHT))
        self.set_static(static)
        if self.render:
            if StopSign.MODEL is None:
                StopSign.MODEL = self.loader.loadModel(AssetLoader.file_path("models", "enimia_objects", "stop_sign.gltf"))
            StopSign.MODEL.instanceTo(self.origin)
    top_down_length = property(lambda s: 0.9); top_down_width = property(lambda s: 0.15)
    top_down_color = property(lambda s: (204, 5, 5)); LENGTH = property(lambda s: s.RADIUS); WIDTH = property(lambda s: s.RADIUS)
