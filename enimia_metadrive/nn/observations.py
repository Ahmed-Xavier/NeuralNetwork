"""Vehicle state, route geometry, and sparse waypoint observation components.

Coordinates use vehicle-local X forward and Y left. Each component is
normalized by a documented characteristic scale and is never clipped.
"""
import math
import numpy as np

OBSERVATION_FIELDS = {
    "vehicle": "11 values: world x/y /500 m; sin/cos heading; speed /12 m/s; steering /12.03 deg; yaw rate /2 rad/s; roll /pi rad; lateral offset /6 m; heading error /pi rad; route progress [0,1].",
    "map_lookahead": "Five (forward,left) pairs at 5,10,20,30,50 m; each coordinate /50 m.",
    "waypoint_guidance": "Next then final destination: each (forward,left) /100 m, distance /100 m, bearing /pi rad.",
}
OBSERVATION_SHAPES = {"vehicle": (11,), "map_lookahead": (10,), "waypoint_guidance": (8,)}
LOOKAHEAD_METRES=(5.0,10.0,20.0,30.0,50.0)

def vehicle_state(vehicle):
    pos=np.asarray(vehicle.position,dtype=np.float64)[:2]; heading=float(vehicle.heading_theta)
    lane=getattr(vehicle,"lane",None)
    try:
        longitudinal,lateral=lane.local_coordinates(pos); route_heading=float(lane.heading_theta_at(longitudinal))
    except Exception: lateral,route_heading=0.0,heading
    heading_error=(heading-route_heading+math.pi)%(2*math.pi)-math.pi
    try: yaw_rate=float(vehicle.body.get_angular_velocity()[2])
    except Exception: yaw_rate=0.0
    progress=float(getattr(getattr(vehicle,"navigation",None),"route_completion",0.0))
    return dict(position=pos,heading=heading,speed=float(vehicle.speed),steering=float(getattr(vehicle,"steering",0.0)),
                yaw_rate=yaw_rate,roll=float(getattr(vehicle,"roll",0.0)),lateral_offset=float(lateral),
                heading_error=heading_error,route_progress=progress)

def observation_from_state(state):
    x,y=state["position"]; h=state["heading"]
    return np.asarray([x/500.,y/500.,math.sin(h),math.cos(h),state["speed"]/12.,
                       state["steering"]/math.radians(12.03),state["yaw_rate"]/2.,state["roll"]/math.pi,
                       state["lateral_offset"]/6.,state["heading_error"]/math.pi,state["route_progress"]],np.float32)

def world_to_vehicle(point, position, heading):
    """Transform a world XY point to (forward, left) coordinates in metres."""
    dx,dy=np.asarray(point,dtype=float)[:2]-np.asarray(position,dtype=float)[:2]
    c,s=math.cos(float(heading)),math.sin(float(heading))
    return np.asarray([dx*c+dy*s,-dx*s+dy*c],dtype=np.float64)

class RouteGeometry:
    """Ordered MetaDrive lane path with longitudinal progress and optional closure wrap."""
    def __init__(self, road_network, start_node=">"):
        graph=road_network.graph; lanes=[]; keys=[]; node=start_node; seen=set()
        while node in graph and node not in seen:
            seen.add(node)
            if not graph[node]: break
            nxt=next(iter(graph[node])); lane=graph[node][nxt][0]
            lanes.append(lane); keys.append(tuple(lane.index)); node=nxt
        if not lanes: raise ValueError("MetaDrive road graph has no route from start")
        self.lanes=lanes; self.keys={key:i for i,key in enumerate(keys)}
        self.starts=np.r_[0.,np.cumsum([float(l.length) for l in lanes])[:-1]]
        self.length=float(sum(l.length for l in lanes))
        self.start_node=start_node; self.end_node=node
        first=np.asarray(lanes[0].position(0,0),float)[:2]; last=np.asarray(lanes[-1].position(lanes[-1].length,0),float)[:2]
        self.closed=bool(np.linalg.norm(first-last)<0.5)
        self.destination=last

    def progress(self, vehicle):
        lane=getattr(vehicle,"lane",None)
        key=tuple(getattr(lane,"index",()))
        if key not in self.keys:
            # Fall back to navigation's current lane key, which is route ordered.
            key=tuple(getattr(getattr(vehicle,"navigation",None),"current_lane",()).index)
        i=self.keys.get(key,0); longitudinal,_=self.lanes[i].local_coordinates(vehicle.position)
        p=float(self.starts[i]+np.clip(longitudinal,0,self.lanes[i].length))
        return p%self.length if self.closed and p>=self.length else min(p,self.length)

    def point_at(self, distance, wrap=True):
        d=float(distance)
        if wrap and self.closed: d%=self.length
        else: d=min(max(d,0.0),self.length)
        i=min(len(self.lanes)-1,int(np.searchsorted(self.starts,d,side="right")-1))
        s=np.clip(d-self.starts[i],0,self.lanes[i].length)
        return np.asarray(self.lanes[i].position(float(s),0),dtype=np.float64)[:2]

    def lookahead_local(self, position, heading, progress, distances=LOOKAHEAD_METRES):
        return np.concatenate([world_to_vehicle(self.point_at(progress+d),position,heading) for d in distances])

    def waypoint_distances(self,count):
        if count<1: raise ValueError("waypoint_count must be >= 1")
        return np.linspace(self.length/count,self.length,count)

    def waypoint_guidance(self,position,heading,progress,count):
        """Fixed next/final guidance values independent of configured waypoint density."""
        wp=self.waypoint_distances(count)
        next_d=next((d for d in wp if d>progress+1e-6),self.length)
        next_p=self.point_at(next_d,wrap=False); final_p=self.destination
        rel_next=world_to_vehicle(next_p,position,heading); rel_final=world_to_vehicle(final_p,position,heading)
        def pack(rel): return [rel[0]/100.,rel[1]/100.,np.linalg.norm(rel)/100.,math.atan2(rel[1],rel[0])/math.pi]
        return np.asarray(pack(rel_next)+pack(rel_final),dtype=np.float32)

def map_observation(route, position, heading, progress):
    return (route.lookahead_local(position,heading,progress)/50.).astype(np.float32)
