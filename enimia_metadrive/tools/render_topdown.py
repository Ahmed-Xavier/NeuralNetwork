import os, sys; os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pygame
from world.env import EnimiaTrackEnv
from PIL import Image
for name, film, pos in (("autonomous_challenge", (900, 600), None), ("silesia_ring", (1100, 1000), None)):
    env = EnimiaTrackEnv(name, dict(use_render=False))
    env.reset()
    for _ in range(5): env.step([0.0, 0.0])
    img = env.render(mode="topdown", window=False, film_size=film, screen_size=film, scaling=None if name == "silesia_ring" else 11,
                     draw_target_vehicle_trajectory=False, semantic_map=False, center_on_map=True) if False else \
          env.render(mode="topdown", window=False, film_size=film, screen_size=film, scaling=None, draw_target_vehicle_trajectory=False)
    arr = np.asarray(img); print(name, arr.shape, arr.mean())
    Image.fromarray(arr.astype("uint8")).save(f"topdown_{name}.png")
    env.close()
