import os,sys,unittest,math
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) )
from nn.rewards import RewardTracker
from nn.safety import SafetyLayer

def state(lateral=0,heading=0): return {"lateral_offset":lateral,"heading_error":heading}

class TestRewardTracker(unittest.TestCase):
    def setUp(self): self.r=RewardTracker(waypoint_count=10); self.r.reset(0)
    def calc(self,p,**kw): return self.r.compute(state=state(),progress=p,route_length=100,closed=False,
            requested_steering=kw.get("steer",0),requested_acceleration=kw.get("accel",0),goal_reached=kw.get("goal",False))
    def test_forward_and_backward_progress(self):
        self.assertGreater(self.calc(2)["forward_progress"],0)
        self.assertLess(self.calc(1)["backward_progress"],0)
    def test_lateral_heading_and_smoothness(self):
        self.r.reset(0,0,0)
        x=self.r.compute(state=state(3,.5),progress=0,route_length=100,closed=False,requested_steering=.8,requested_acceleration=.6)
        self.assertLess(x["lateral_deviation"],0); self.assertLess(x["heading_error"],0)
        self.assertLess(x["steering_smoothness"],0); self.assertLess(x["acceleration_smoothness"],0)
    def test_waypoint_and_goal_are_one_shot(self):
        self.r.reset(9,route_length=100)
        self.assertGreater(self.calc(11)["waypoint"],0)
        self.assertEqual(self.calc(11)["waypoint"],0)
        self.assertGreater(self.calc(100,goal=True)["goal"],0)
        self.assertEqual(self.calc(100,goal=True)["goal"],0)
    def test_closed_route_crossing_and_teleport_guard(self):
        self.r.reset(95)
        c=self.r.compute(state=state(),progress=2,route_length=100,closed=True,requested_steering=0,requested_acceleration=0)
        self.assertAlmostEqual(c["progress_delta_m"],2.0) # wrap recognized, then plausibility-guarded
        self.assertAlmostEqual(c["forward_progress"],.2)
        self.r.reset(10)
        c=self.r.compute(state=state(),progress=90,route_length=100,closed=True,requested_steering=0,requested_acceleration=0)
        self.assertLessEqual(c["progress_delta_m"],0) # no positive wrap exploit

class TestSafetyLayer(unittest.TestCase):
    def test_no_override_and_range_clipping(self):
        s=SafetyLayer(); valid=s.filter([.5,.4]); self.assertFalse(valid["intervened"])
        over=s.filter([2,1.5]); self.assertTrue(over["intervened"])
        self.assertEqual(over["constraints"],["steering_range","target_speed_range"])
        self.assertEqual(over["executed_action"].tolist(),[1.,1.])
        stats=s.statistics(); self.assertEqual(stats["interventions"],1); self.assertAlmostEqual(stats["intervention_fraction"],.5)
        self.assertAlmostEqual(over["override_magnitude"],math.sqrt(1.25))
    def test_optional_speed_steering_limit(self):
        s=SafetyLayer(speed_dependent_steering=True)
        low=s.filter([1,.5],0); high=s.filter([1,.5],25)
        self.assertFalse(low["intervened"]); self.assertIn("speed_steering_limit",high["constraints"])
        self.assertLess(abs(float(high["executed_action"][0])),1)

if __name__=="__main__": unittest.main()
