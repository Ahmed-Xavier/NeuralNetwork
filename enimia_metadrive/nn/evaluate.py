"""Deterministic, headless checkpoint evaluation on fixed wrapper seeds."""
import argparse,json,os,time
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from nn.environment import EnimiaRLEnv

def evaluate(model_path,seeds=(100,101,102),max_episode_steps=1500,
             visualize=False,visualize_fps=8.0,visualize_url="ws://127.0.0.1:8765/publish"):
    model=PPO.load(str(model_path),device="cpu")
    env=EnimiaRLEnv(max_episode_steps=max_episode_steps)
    publisher=None
    if visualize:
        from nn.visualizer.publisher import SnapshotPublisher
        from nn.visualizer.snapshot import build_telemetry,extract_snapshot
        publisher=SnapshotPublisher(url=visualize_url)
    min_interval=1.0/max(0.5,float(visualize_fps))
    last_emit=0.0; seq=0; weight_digest=None; total_steps=0
    rows=[]
    try:
        for ep_idx,seed in enumerate(seeds):
            obs,_=env.reset(seed=int(seed)); total=0.; last={}; length=0
            while length<max_episode_steps:
                prev_obs=obs
                action,_=model.predict(obs,deterministic=True)
                obs,reward,terminated,truncated,last=env.step(action); total+=reward; length+=1; total_steps+=1
                if publisher is not None:
                    now=time.perf_counter()
                    if now-last_emit>=min_interval or weight_digest is None:
                        try:
                            seq+=1
                            telemetry=build_telemetry(obs,last,reward=reward,episode_reward=total,
                                                      episode_length=length,episode_index=ep_idx,status="evaluation")
                            snap,weight_digest=extract_snapshot(
                                model,prev_obs,sequence=seq,step=total_steps,telemetry=telemetry,
                                phase="evaluation",training_action=None,
                                safety_action=last.get("safety_filtered_action"),
                                vehicle_action=last.get("vehicle_control_action"),
                                weight_digest=weight_digest,weight_version=1,
                            )
                            publisher.publish(snap)
                            last_emit=now
                        except Exception:
                            pass
                if terminated or truncated: break
            rows.append(dict(seed=int(seed),reward=total,length=length,success=bool(last.get("arrive_dest",False)),
                             route_completion=float(last.get("route_completion",0)),crash=bool(last.get("crash",False)),
                             off_road=bool(last.get("out_of_road",False)),scenario_seed=0))
    finally:
        if publisher is not None: publisher.close()
        env.close()
    return {"episodes":len(rows),"success_rate":float(np.mean([r["success"] for r in rows])),
            "mean_reward":float(np.mean([r["reward"] for r in rows])),
            "mean_route_completion":float(np.mean([r["route_completion"] for r in rows])),
            "crash_rate":float(np.mean([r["crash"] for r in rows])),
            "off_road_rate":float(np.mean([r["off_road"] for r in rows])),"scenario_seed":0,"results":rows}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--model",required=True);p.add_argument("--episodes",type=int,default=3)
    p.add_argument("--seeds",type=int,nargs="*");p.add_argument("--max-episode-steps",type=int,default=1500);p.add_argument("--output",default="")
    p.add_argument("--visualize",action="store_true",default=False)
    p.add_argument("--visualize-fps",type=float,default=8.0)
    p.add_argument("--visualize-url",default="ws://127.0.0.1:8765/publish")
    a=p.parse_args(); seeds=a.seeds or list(range(100,100+a.episodes))
    result=evaluate(a.model,seeds,a.max_episode_steps,visualize=a.visualize,visualize_fps=a.visualize_fps,visualize_url=a.visualize_url)
    text=json.dumps(result,indent=2)
    if a.output: Path(a.output).write_text(text,encoding="utf-8")
    print(text)
if __name__=="__main__": main()
