"""Build MetaDrive model assets (body + tyres) from the ENIMIA meshes in the repo."""
import os, sys, shutil, numpy as np, trimesh
from trimesh.visual.material import PBRMaterial

REPO = sys.argv[1] if len(sys.argv) > 1 else r"C:\My files\Autonomous-outdoor-RC"
MESH = os.path.join(REPO, "ros2_ws/src/vehicle_description/meshes/stl")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "enimia")
os.makedirs(OUT, exist_ok=True)

X_C = 0.1015  # chassis box centre along x (from body_collision.stl bounds), URDF frame

def urdf_to_gltf(m):
    """URDF (x fwd, y left, z up, origin at ground under base_link) ->
    glTF Y-up, car facing MetaDrive +y, chassis centre at x=0. MetaDrive: x right, y fwd, z up."""
    v = m.vertices.copy()
    v[:, 0] -= X_C
    ux, uy, uz = v[:, 0], v[:, 1], v[:, 2]
    new = np.stack([-uy, uz, -ux], axis=1)       # gltf_x=-uy, gltf_y=uz, gltf_z=-ux
    m = m.copy()
    m.vertices = new
    m.faces = m.faces[:, ::-1]                    # mirror -> keep outward normals
    m.fix_normals()
    return m

def pbr(rgba, metallic=0.1, rough=0.5):
    # Vehicle shells are opaque carbon-fibre parts. Keep both sides visible on
    # the open STL shell surfaces after the URDF-to-glTF mirror transform.
    return PBRMaterial(baseColorFactor=rgba, metallicFactor=metallic, roughnessFactor=rough,
                       alphaMode="OPAQUE", doubleSided=True)

parts = [("body_shell.stl", (18, 18, 20, 255)), ("canopy.stl", (60, 95, 120, 255)), ("tail_tip.stl", (205, 20, 20, 255))]
scene = trimesh.Scene()
for fn, rgba in parts:
    m = urdf_to_gltf(trimesh.load(os.path.join(MESH, fn)))
    m.visual = trimesh.visual.TextureVisuals(material=pbr(rgba))
    scene.add_geometry(m, node_name=fn.split(".")[0])

def write_gltf(sc, name):
    files = sc.export(file_type="gltf", merge_buffers=True)
    stem = name.replace(".gltf", "")
    for fname, data in files.items():
        data = data if isinstance(data, bytes) else data.encode()
        if fname.endswith(".gltf"):
            bins = [k for k in files if not k.endswith(".gltf")]
            txt = data.decode()
            for b in bins:                      # unique buffer file per model
                txt = txt.replace(b, f"{stem}.bin")
            open(os.path.join(OUT, name), "w").write(txt)
        else:
            open(os.path.join(OUT, f"{stem}.bin"), "wb").write(data)

write_gltf(scene, "vehicle.gltf")

def tyre(radius, width, name):
    # axle along gltf/panda x. Tyre + lighter rim disc so rotation is visible.
    t = trimesh.creation.cylinder(radius=radius, height=width, sections=40)
    t.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    t.visual = trimesh.visual.TextureVisuals(material=pbr((25, 25, 25, 255), 0.0, 0.9))
    r = trimesh.creation.cylinder(radius=radius * 0.78, height=width * 1.1, sections=40)
    r.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    r.visual = trimesh.visual.TextureVisuals(material=pbr((210, 210, 215, 255), 0.6, 0.35))
    sp = trimesh.Scene(); sp.add_geometry(t, node_name="tyre"); sp.add_geometry(r, node_name="rim")
    # a small notch on the rim so you can see the wheel spin
    k = trimesh.creation.box(extents=(width * 1.12, radius * 0.5, radius * 0.12))
    k.apply_translation((0, radius * 0.45, 0))
    k.visual = trimesh.visual.TextureVisuals(material=pbr((200, 60, 20, 255), 0.2, 0.5))
    sp.add_geometry(k, node_name="mark")
    write_gltf(sp, name)

tyre(0.21, 0.035, "right_tire_front.gltf")   # front wheels radius 0.21 (URDF)
tyre(0.18, 0.0175, "right_tire_back.gltf")    # rear wheel radius 0.18 (URDF)
print("assets written to", OUT, os.listdir(OUT))
