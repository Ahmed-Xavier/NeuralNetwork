"""Task 0 diagnostic: continue pure pursuit beyond centerline-index completion."""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from world.env import EnimiaTrackEnv
from tests.test_drive import centerline

MAX_STEPS = 3000  # 300 seconds at the environment's 0.1 s step
LOG_EVERY = 100

env = EnimiaTrackEnv("autonomous_challenge", dict(use_render=False, horizon=MAX_STEPS + 10, log_level=50))
env.reset(); v=env.agent; C=centerline(env, .5); idx=0; maxst=math.radians(12.03)
g=env.current_map.road_network.graph
nodes=[]; node=">"; seen=set()
while node in g and node not in seen:
    seen.add(node); nodes.append(node)
    nxt=list(g[node]); node=nxt[0]
print(f"GRAPH path_nodes={len(nodes)} terminal={node!r} terminal_has_edge={node in g} cycle_to_start={node==nodes[0]}")
nav=v.navigation
destlane=getattr(nav,"final_lane",None)
print(f"ROUTE total_length={getattr(nav,'total_length',None)} travelled={getattr(nav,'travelled_length',None)} final_lane={getattr(destlane,'index',None)} final_road={getattr(nav,'final_road',None)} destination={getattr(destlane,'end',None)} first_lane_start={getattr(g.get('>',['>>'])[0] if False else env.current_map.road_network.graph['>']['>>'][0],'start',None)}")
info={}; last_progress=-1; stalled=0
for k in range(MAX_STEPS):
    p=np.asarray(v.position); lo=max(0,idx-20); hi=min(len(C),idx+60)
    idx=lo+int(np.argmin(np.linalg.norm(C[lo:hi]-p,axis=1)))
    d=C[min(len(C)-1,idx+12)]-p
    err=(math.atan2(d[1],d[0])-v.heading_theta+math.pi)%(2*math.pi)-math.pi
    steer=math.atan2(2*1.704*math.sin(err),6.0)
    act=[float(np.clip(steer/maxst,-1,1)),0.5 if v.speed_km_h<12 else 0.0]
    _,_,te,tr,info=env.step(act)
    progress=float(getattr(v.navigation,"route_completion",0.0))
    if k%LOG_EVERY==0:
        nav=v.navigation; lane=getattr(nav,"current_lane",None)
        goal=getattr(nav,"final_lane",None)
        dst=float(np.linalg.norm(np.asarray(v.position)-np.asarray(goal.end))) if goal is not None else float('nan')
        print(f"t={(k+1)*.1:6.1f}s pos=({v.position[0]:8.2f},{v.position[1]:8.2f}) center={idx*.5:7.1f}/{(len(C)-1)*.5:.1f} route={progress:.5f} lane={getattr(lane,'index',None)} final={getattr(goal,'index',None)} d_final={dst:7.2f} term={te or tr} info={info}")
    if progress<=last_progress+1e-5: stalled+=1
    else: stalled=0
    last_progress=progress
    if info.get('arrive_dest') or te or tr:
        print(f"END step={k+1} arrive={info.get('arrive_dest')} terminated={te} truncated={tr} info={info}"); break
    if stalled>500 and v.speed_km_h<0.2:
        print(f"STALLED step={k+1} route={progress:.6f} pos={v.position} info={info}"); break
else: print(f"MAX_DURATION steps={MAX_STEPS} route={v.navigation.route_completion:.6f} pos={v.position} info={info}")
env.close()
