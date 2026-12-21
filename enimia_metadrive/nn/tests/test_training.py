"""Short, one-environment PPO pipeline smoke test; no long training run."""
import json,os,sys,tempfile,subprocess,unittest
from pathlib import Path
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from nn.config import PPOConfig
from nn.train import train
from stable_baselines3 import PPO

ROOT=Path(__file__).resolve().parents[2]

class TestTrainingPipeline(unittest.TestCase):
    def test_rollout_checkpoint_tensorboard_and_deterministic_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=PPOConfig(learning_rate=3e-4,n_steps=8,batch_size=4,n_epochs=1,gamma=.99,gae_lambda=.95,
                          ent_coef=0.,net_arch=(16,),n_envs=1,max_episode_steps=20)
            run=train(total_timesteps=8,seed=23,output_dir=tmp,run_name="smoke",n_envs=1,
                      save_freq=8,eval_freq=8,eval_episodes=1,config=cfg,device="cpu")
            self.assertTrue((run/"smoke_final.zip").is_file())
            self.assertTrue((run/"checkpoints"/"smoke_8_steps.zip").is_file())
            checkpoint_model=PPO.load(str(run/"checkpoints"/"smoke_8_steps.zip"),device="cpu")
            self.assertEqual(checkpoint_model.action_space.shape,(2,))
            self.assertTrue((run/"config.json").is_file()); self.assertTrue((run/"metadata.json").is_file())
            self.assertTrue(any((run/"tensorboard").glob("**/events.out.tfevents.*")))
            self.assertTrue((run/"evaluation_snapshot.json").is_file())
            subprocess.run([sys.executable,"-m","nn.train","--resume",str(run/"checkpoints"/"smoke_8_steps.zip"),
                            "--timesteps","8","--save-freq","8","--eval-freq","10000","--device","cpu"],
                           cwd=ROOT,check=True,capture_output=True,text=True)
            resumed=PPO.load(str(run/"smoke_final.zip"),device="cpu")
            self.assertEqual(resumed.num_timesteps,16)
            outputs=[]
            for i in range(2):
                out=Path(tmp)/f"eval{i}.json"
                subprocess.run([sys.executable,"-m","nn.evaluate","--model",str(run/"smoke_final.zip"),
                                "--episodes","1","--seeds","444","--max-episode-steps","20","--output",str(out)],
                               cwd=ROOT,check=True,capture_output=True,text=True)
                outputs.append(json.loads(out.read_text(encoding="utf-8")))
            self.assertEqual(outputs[0],outputs[1])
            self.assertEqual(outputs[0]["episodes"],1)

if __name__=="__main__": unittest.main()
