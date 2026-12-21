"""Small, JSON-serializable PPO defaults for the first ENIMIA run."""
from dataclasses import dataclass,asdict

@dataclass
class PPOConfig:
    learning_rate: float=3e-4
    n_steps: int=512
    batch_size: int=64
    n_epochs: int=5
    gamma: float=0.99
    gae_lambda: float=0.95
    ent_coef: float=0.0
    net_arch: tuple=(128,128)
    n_envs: int=1
    max_episode_steps: int=1500
    def json_dict(self):
        d=asdict(self); d["net_arch"]=list(self.net_arch); return d
    @classmethod
    def from_dict(cls,d):
        x=dict(d); x["net_arch"]=tuple(x.get("net_arch",(128,128))); return cls(**x)
