# ENIMIA MetaDrive

Windows project for the ENIMIA three wheeled RC car and its MetaDrive tracks (Python 3.11).

## Start

```powershell
python -m pip install -r requirements.txt
.\launch.bat
```

Choose Viewer, Run tests, Train PPO, or Evaluate checkpoint in the menu. Direct commands:

```powershell
python viewer\app.py
python -m unittest discover -s tests -p "test_*.py"
python tools\build_assets.py "C:\My files\Autonomous-outdoor-RC"
python -m nn.train --timesteps 100000 --seed 7 --n-envs 1
python -m nn.evaluate --model logs\ppo\<run-name>\<run-name>_final.zip --episodes 3
```

Training runs are saved under `logs/ppo/<run-name>/`, with TensorBoard events,
JSON configuration and version metadata, periodic `checkpoints/`, and a final model.
Resume an existing run without resetting PPO timesteps or changing its saved PPO
configuration with:

```powershell
python -m nn.train --resume logs\ppo\<run-name>\checkpoints\<checkpoint>.zip --timesteps 50000
```

Evaluation uses deterministic `model.predict()` in a separate Python process so
MetaDrive's process-global engine does not conflict with the training environment.
The wrapper still maps every reset to MetaDrive scenario index 0; different wrapper
seeds do not currently provide track/scenario diversity. `DummyVecEnv` is the only
vectorizer implemented. One environment is the tested setup; multiple in-process
MetaDrive environments are unverified and may hit MetaDrive's global-engine limit.

The Silesia SDF is loaded from the source repo by default and has a project copy at `world/tracks/silesia_ring.sdf`.
The vehicle retains its URDF dimensions and mass. Engine force, brake force, and speed cap are the project assumptions.

## Layout

- `car/`: vehicle physics and wheel model.
- `world/`: environment, track definitions, and objects.
- `viewer/`: interactive driver and HUD.
- `nn/`: Gymnasium environment, observations, reward, safety, PPO config, callbacks, training and evaluation.
- `assets/`: generated vehicle and object glTF files and screenshots.
- `tests/`: runnable test and diagnostic scripts.
- `tools/`: asset building, plotting, and rendering helpers.
- `docs/`: project notes and reference screenshots.
- `logs/`: drive results, training logs, and checkpoints.
