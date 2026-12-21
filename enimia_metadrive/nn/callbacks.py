"""SB3 callbacks for component metrics, checkpoints, process-isolated evaluation, and live visualization."""
import json,os,subprocess,sys,tempfile,time
from pathlib import Path
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback,CheckpointCallback,CallbackList

class ComponentMetricsCallback(BaseCallback):
    def __init__(self,log_every=512,verbose=0):
        super().__init__(verbose); self.log_every=int(log_every); self.components={}; self.interventions=0
        self.actions=0; self.policy_norm=[]; self.filtered_norm=[]; self.override_magnitudes=[]
        self.constraint_counts={}; self.episodes=[]; self.successes=0
    def _on_step(self):
        for info,done in zip(self.locals.get("infos",[]),self.locals.get("dones",[])):
            for key,value in info.get("reward_components",{}).items():
                self.components.setdefault(key,[]).append(float(value))
            safety=info.get("safety_intervention",{})
            self.interventions+=int(bool(safety.get("intervened",False))); self.actions+=1
            self.override_magnitudes.append(float(safety.get("override_magnitude",0)))
            for cause in safety.get("constraints",[]): self.constraint_counts[cause]=self.constraint_counts.get(cause,0)+1
            if "original_action" in safety: self.policy_norm.append(float(np.linalg.norm(safety["original_action"])))
            if "executed_action" in safety: self.filtered_norm.append(float(np.linalg.norm(safety["executed_action"])))
            if done:
                self.successes+=int(bool(info.get("arrive_dest",False)))
                ep=info.get("episode",{})
                self.episodes.append((float(ep.get("r",0)),int(ep.get("l",0)),float(info.get("route_completion",0)),
                                      int(bool(info.get("crash",False))),int(bool(info.get("out_of_road",False)))))
        if self.num_timesteps%self.log_every==0:
            for key,values in self.components.items():
                if values: self.logger.record(f"reward_component/{key}",float(np.mean(values)))
            self.logger.record("safety/intervention_fraction",self.interventions/max(1,self.actions))
            self.logger.record("safety/interventions",self.interventions)
            self.logger.record("safety/override_magnitude_mean",float(np.mean(self.override_magnitudes)) if self.override_magnitudes else 0.0)
            for cause,count in self.constraint_counts.items(): self.logger.record(f"safety/constraint_{cause}",count)
            if self.policy_norm: self.logger.record("actions/policy_norm_mean",float(np.mean(self.policy_norm)))
            if self.filtered_norm: self.logger.record("actions/filtered_norm_mean",float(np.mean(self.filtered_norm)))
            if self.episodes:
                self.logger.record("episode/reward_mean",float(np.mean([e[0] for e in self.episodes])))
                self.logger.record("episode/length_mean",float(np.mean([e[1] for e in self.episodes])))
                self.logger.record("episode/route_completion_mean",float(np.mean([e[2] for e in self.episodes])))
                self.logger.record("episode/success_rate",self.successes/len(self.episodes))
                self.logger.record("episode/crash_rate",float(np.mean([e[3] for e in self.episodes])))
                self.logger.record("episode/off_road_rate",float(np.mean([e[4] for e in self.episodes])))
            self.logger.dump(self.num_timesteps)
            self.components.clear(); self.policy_norm.clear(); self.filtered_norm.clear(); self.override_magnitudes.clear()
            self.constraint_counts.clear()
        return True

class IsolatedEvalCallback(BaseCallback):
    """Run deterministic evaluation in a fresh Python process to isolate MetaDrive's global engine."""
    def __init__(self,eval_freq,run_dir,seeds=(100,101,102),max_episode_steps=1500,verbose=0):
        super().__init__(verbose); self.eval_freq=int(eval_freq); self.run_dir=Path(run_dir); self.seeds=tuple(seeds)
        self.max_episode_steps=int(max_episode_steps)
        self.last_eval=None; self.next_eval=self.eval_freq
    def _on_step(self):
        if self.num_timesteps<self.next_eval: return True
        self.run_dir.mkdir(parents=True,exist_ok=True)
        model_path=self.run_dir/"evaluation_snapshot.zip"; result_path=self.run_dir/"evaluation_snapshot.json"
        self.model.save(str(model_path.with_suffix("")))
        cmd=[sys.executable,"-m","nn.evaluate","--model",str(model_path),"--episodes",str(len(self.seeds)),
             "--seeds",*map(str,self.seeds),"--max-episode-steps",str(self.max_episode_steps),"--output",str(result_path)]
        subprocess.run(cmd,cwd=Path(__file__).resolve().parents[1],check=True)
        self.last_eval=json.loads(result_path.read_text(encoding="utf-8"))
        for key,value in self.last_eval.items():
            if isinstance(value,(float,int)): self.logger.record(f"eval/{key}",value)
        self.logger.dump(self.num_timesteps)
        while self.next_eval<=self.num_timesteps: self.next_eval+=self.eval_freq
        return True

def checkpoint_callback(save_freq,save_dir,name_prefix):
    return CheckpointCallback(save_freq=max(1,int(save_freq)),save_path=str(save_dir),name_prefix=name_prefix,
                              save_replay_buffer=False,save_vecnormalize=False)


class VisualizerCallback(BaseCallback):
    """Non-blocking, rate-limited SB3 callback that publishes live policy snapshots."""

    def __init__(self, publisher, fps=8.0, verbose=0):
        super().__init__(verbose)
        self.publisher = publisher
        self.min_interval = 1.0 / max(0.5, float(fps))
        self._last_emit = 0.0
        self._sequence = 0
        self._weight_digest = None
        self._weight_version = 0
        self._phase = "rollout"
        self._last_obs = None
        self._last_info = {}
        self._ep_reward = 0.0
        self._ep_length = 0
        self._ep_index = 0

    def _emit(self, obs, info, reward, phase, training_action=None):
        from nn.visualizer.snapshot import build_telemetry, extract_snapshot

        self._sequence += 1
        telemetry = build_telemetry(
            obs,
            info,
            reward=reward,
            episode_reward=self._ep_reward,
            episode_length=self._ep_length,
            episode_index=self._ep_index,
            status=phase,
        )
        snap, new_digest = extract_snapshot(
            self.model,
            obs,
            sequence=self._sequence,
            step=self.num_timesteps,
            telemetry=telemetry,
            phase=phase,
            training_action=training_action,
            safety_action=info.get("safety_filtered_action"),
            vehicle_action=info.get("vehicle_control_action"),
            weight_digest=self._weight_digest,
            weight_version=self._weight_version,
        )
        if new_digest != self._weight_digest:
            self._weight_version += 1
            snap["weight_version"] = self._weight_version
            self._weight_digest = new_digest
        self.publisher.publish(snap)
        self._last_emit = time.perf_counter()

    def _on_rollout_start(self):
        self._phase = "rollout"
        if self._last_obs is not None:
            try:
                self._emit(self._last_obs, self._last_info, self._last_info.get("reward_components", {}).get("total", 0.0), "rollout")
            except Exception:
                pass

    def _on_rollout_end(self):
        self._phase = "optimization"
        if self._last_obs is not None:
            try:
                self._emit(self._last_obs, self._last_info, self._last_info.get("reward_components", {}).get("total", 0.0), "optimization")
            except Exception:
                pass

    def _on_step(self):
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        rewards = self.locals.get("rewards", [])
        actions = self.locals.get("actions")
        new_obs = self.locals.get("new_obs")
        if not infos or not isinstance(new_obs, dict):
            return True

        info = infos[0]
        reward = float(rewards[0]) if len(rewards) > 0 else 0.0
        done = bool(dones[0]) if len(dones) > 0 else False
        obs0 = {k: v[0] for k, v in new_obs.items()}
        self._ep_reward += reward
        self._ep_length += 1
        self._last_obs = obs0
        self._last_info = info

        now = time.perf_counter()
        if now - self._last_emit >= self.min_interval or self._weight_digest is None:
            try:
                train_act = actions[0] if actions is not None else None
                self._emit(obs0, info, reward, self._phase, training_action=train_act)
            except Exception:
                pass

        if done:
            self._ep_reward = 0.0
            self._ep_length = 0
            self._ep_index += 1
        return True

    def _on_training_end(self):
        if self.publisher is not None:
            self.publisher.close()
