import os, sys, unittest, math
import numpy as np
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from nn.environment import EnimiaRLEnv
from gymnasium.utils.env_checker import check_env

class TestEnimiaRLEnv(unittest.TestCase):
    def test_gymnasium_and_episode_contract(self):
        env=EnimiaRLEnv()
        try:
            check_env(env,skip_render_check=True)
            obs,info=env.reset(seed=7)
            self.assertEqual(set(obs),{"vehicle","map_lookahead","waypoint_guidance"})
            self.assertTrue(all(np.isfinite(v).all() for v in obs.values()))
            self.assertEqual(len(env.base._spawned),0)
            nxt,reward,terminated,truncated,info=env.step(np.array([0.2,0.48],np.float32))
            self.assertTrue(env.observation_space.contains(nxt))
            self.assertFalse(terminated or truncated)
            self.assertEqual(info["requested_action"].shape,(2,))
            self.assertAlmostEqual(float(info["executed_action"][0]),0.2,places=5)
            self.assertIn("reward_components",info); self.assertIn("safety_statistics",info)
            self.assertIn("policy_action",info); self.assertIn("safety_filtered_action",info)
            self.assertIn("vehicle_control_action",info)
            self.assertGreater(float(env.get_state()["speed"]),0)
            env.reset(seed=0); C=[]
            g=env.base.current_map.road_network.graph; node=">"; seen=set()
            while node in g and node not in seen:
                seen.add(node); nxt=next(iter(g[node])); lane=g[node][nxt][0]
                for s in np.arange(0,lane.length,.5): C.append(lane.position(s,0))
                node=nxt
            C=np.asarray(C); idx=0
            for _ in range(1200):
                v=env.base.agent; p=np.asarray(v.position); lo=max(0,idx-20); hi=min(len(C),idx+60)
                idx=lo+int(np.argmin(np.linalg.norm(C[lo:hi]-p,axis=1)))
                d=C[min(len(C)-1,idx+12)]-p
                err=(math.atan2(d[1],d[0])-v.heading_theta+math.pi)%(2*math.pi)-math.pi
                steer=math.atan2(2*1.704*math.sin(err),6.0)/math.radians(12.03)
                _,_,term,trunc,info=env.step([float(np.clip(steer,-1,1)),12.0/25.0])
                if term or trunc: break
            self.assertTrue(info.get("arrive_dest"),f"episode did not arrive: {info}")
        finally: env.close()

if __name__=="__main__": unittest.main()
