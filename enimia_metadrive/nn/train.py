"""Train/resume the first ENIMIA PPO policy (headless, one DummyVecEnv by default)."""
import argparse,json,os,platform,sys
from datetime import datetime
from pathlib import Path
from importlib import metadata

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.logger import configure
from nn.config import PPOConfig
from nn.environment import EnimiaRLEnv
from nn.callbacks import ComponentMetricsCallback,IsolatedEvalCallback,checkpoint_callback

ROOT=Path(__file__).resolve().parents[1]
def package_version(name):
    try:return metadata.version(name)
    except metadata.PackageNotFoundError:return "unknown"

def env_factory(seed,max_episode_steps):
    def make():
        return Monitor(EnimiaRLEnv(max_episode_steps=max_episode_steps))
    return make

def train(total_timesteps=100000,seed=None,output_dir="logs/ppo",run_name=None,n_envs=None,
          save_freq=10000,eval_freq=10000,eval_episodes=3,resume=None,config=None,device="cuda",
          visualize=False,visualize_fps=8.0,visualize_url="ws://127.0.0.1:8765/publish"):
    seed_was_set=seed is not None
    if seed is None: seed=0
    if resume:
        checkpoint=Path(resume).resolve()
        run_dir=checkpoint.parent.parent if checkpoint.parent.name=="checkpoints" else checkpoint.parent
        saved_path=run_dir/"config.json"
        if not saved_path.exists(): raise FileNotFoundError(f"resume config not found: {saved_path}")
        saved_payload=json.loads(saved_path.read_text(encoding="utf-8"))
        saved=PPOConfig.from_dict(saved_payload["ppo"])
        saved_seed=int(saved_payload["seed"])
        if n_envs is not None and int(n_envs)!=saved.n_envs: raise ValueError("resume n_envs differs from saved run")
        if config is not None and config!=saved: raise ValueError("requested PPO settings differ from saved resume config")
        if seed_was_set and int(seed)!=saved_seed: raise ValueError("resume seed differs from saved run seed")
        seed=saved_seed
        cfg=saved; name=run_dir.name
    else:
        n_envs=1 if n_envs is None else int(n_envs)
        cfg=config or PPOConfig(n_envs=n_envs)
        if cfg.n_envs!=n_envs: raise ValueError("config.n_envs must match n_envs")
        name=run_name or f"enimia_ppo_seed{seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        run_dir=(ROOT/output_dir/name).resolve()
    if cfg.n_envs<1: raise ValueError("n_envs must be >= 1")
    run_dir.mkdir(parents=True,exist_ok=True); checkpoints=run_dir/"checkpoints"; checkpoints.mkdir(exist_ok=True)
    vec=DummyVecEnv([env_factory(seed+i,cfg.max_episode_steps) for i in range(cfg.n_envs)])
    vec.seed(seed)
    logger=configure(str(run_dir/"tensorboard"),["stdout","csv","tensorboard"])
    try:
        if resume:
            model=PPO.load(str(checkpoint),env=vec,device=device,tensorboard_log=str(run_dir/"tensorboard"))
            if model.n_steps!=cfg.n_steps or model.batch_size!=cfg.batch_size or model.gamma!=cfg.gamma or model.gae_lambda!=cfg.gae_lambda:
                raise ValueError("checkpoint PPO parameters do not match saved config")
        else:
            policy_kwargs={"net_arch":{"pi":list(cfg.net_arch),"vf":list(cfg.net_arch)}}
            model=PPO("MultiInputPolicy",vec,learning_rate=cfg.learning_rate,n_steps=cfg.n_steps,batch_size=cfg.batch_size,
                      n_epochs=cfg.n_epochs,gamma=cfg.gamma,gae_lambda=cfg.gae_lambda,ent_coef=cfg.ent_coef,
                      policy_kwargs=policy_kwargs,seed=seed,device=device,tensorboard_log=str(run_dir/"tensorboard"),verbose=1)
        model.set_logger(logger)
        config_payload={"track":"autonomous_challenge","ppo":cfg.json_dict(),"seed":seed,"n_envs":cfg.n_envs,
                        "vectorization":"DummyVecEnv","manual_viewer_assist":False}
        (run_dir/"config.json").write_text(json.dumps(config_payload,indent=2),encoding="utf-8")
        versions={"python":platform.python_version(),"gymnasium":package_version("gymnasium"),
                  "metadrive-simulator":package_version("metadrive-simulator"),"stable-baselines3":package_version("stable-baselines3"),
                  "torch":torch.__version__,"tensorboard":package_version("tensorboard")}
        metadata_payload={**config_payload,"versions":versions,"device":str(model.device),"resume_checkpoint":str(resume) if resume else None}
        (run_dir/"metadata.json").write_text(json.dumps(metadata_payload,indent=2),encoding="utf-8")
        callbacks=[checkpoint_callback(save_freq/cfg.n_envs,checkpoints,name),ComponentMetricsCallback(log_every=cfg.n_steps),
                   IsolatedEvalCallback(eval_freq,run_dir,seeds=tuple(range(100,100+eval_episodes)),
                                        max_episode_steps=cfg.max_episode_steps)]
        publisher=None
        if visualize:
            from nn.callbacks import VisualizerCallback
            from nn.visualizer.publisher import SnapshotPublisher
            publisher=SnapshotPublisher(url=visualize_url)
            callbacks.append(VisualizerCallback(publisher,fps=visualize_fps))
        from stable_baselines3.common.callbacks import CallbackList
        model.learn(total_timesteps=int(total_timesteps),callback=CallbackList(callbacks),reset_num_timesteps=not bool(resume),
                    tb_log_name=name,progress_bar=False)
        model.save(str(run_dir/(name+"_final")))
        return run_dir
    finally:
        if "publisher" in locals() and publisher is not None:
            publisher.close()
        vec.close()
        logger.close()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--timesteps",type=int,default=100000);p.add_argument("--seed",type=int,default=None)
    p.add_argument("--output-dir",default="logs/ppo");p.add_argument("--run-name");p.add_argument("--n-envs",type=int,default=None)
    p.add_argument("--save-freq",type=int,default=10000);p.add_argument("--eval-freq",type=int,default=10000)
    p.add_argument("--eval-episodes",type=int,default=3);p.add_argument("--resume");p.add_argument("--device",default="cuda")
    for name,typ in (("learning-rate",float),("n-steps",int),("batch-size",int),("n-epochs",int),("gamma",float),("gae-lambda",float),("ent-coef",float)):
        p.add_argument("--"+name,dest=name.replace("-","_"),type=typ,default=None)
    p.add_argument("--net-arch",type=int,nargs="+",default=None)
    p.add_argument("--visualize",action="store_true",default=False)
    p.add_argument("--visualize-fps",type=float,default=8.0)
    p.add_argument("--visualize-url",default="ws://127.0.0.1:8765/publish")
    a=p.parse_args(); overrides={k:v for k,v in vars(a).items() if k in PPOConfig.__dataclass_fields__ and v is not None}
    if overrides or a.n_envs is not None:
        overrides.setdefault("n_envs", a.n_envs or 1)
        cfg=PPOConfig(**overrides)
    else:
        cfg=None
    run_dir=train(a.timesteps,a.seed,a.output_dir,a.run_name,a.n_envs,a.save_freq,a.eval_freq,a.eval_episodes,a.resume,cfg,a.device,
                  visualize=a.visualize,visualize_fps=a.visualize_fps,visualize_url=a.visualize_url)
    print(f"Training complete: {run_dir}")
if __name__=="__main__": main()
