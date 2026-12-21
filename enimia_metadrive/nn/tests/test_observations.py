import os,sys,unittest,math
import numpy as np
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) )
from nn.observations import RouteGeometry,world_to_vehicle,map_observation

class Line:
    def __init__(self,start,heading,length,index):
        self.start=np.asarray(start,float); self.heading=heading; self.length=length; self.index=index
        self.end=self.position(length,0)
    def position(self,s,lateral=0):
        f=np.array([math.cos(self.heading),math.sin(self.heading)]); left=np.array([-f[1],f[0]])
        return self.start+f*s+left*lateral
    def local_coordinates(self,p):
        d=np.asarray(p)-self.start; f=np.array([math.cos(self.heading),math.sin(self.heading)]); left=np.array([-f[1],f[0]])
        return float(d@f),float(d@left)
    def heading_theta_at(self,s): return self.heading

class Arc:
    def __init__(self,center,radius,start,angle,index):
        self.center=np.asarray(center,float); self.radius=radius; self.start_phase=start; self.angle=angle
        self.length=radius*angle; self.index=index; self.end=self.position(self.length,0)
    def position(self,s,lateral=0):
        a=self.start_phase+s/self.radius; r=self.radius-lateral
        return self.center+r*np.array([math.cos(a),math.sin(a)])
    def local_coordinates(self,p):
        q=np.asarray(p)-self.center; a=math.atan2(q[1],q[0]); da=(a-self.start_phase)%(2*math.pi)
        return da*self.radius,self.radius-np.linalg.norm(q)
    def heading_theta_at(self,s): return self.start_phase+s/self.radius+math.pi/2

def graph(lanes):
    g={}; nodes=[">"]+[f"n{i}" for i in range(len(lanes))]
    for i,lane in enumerate(lanes): g.setdefault(nodes[i],{})[nodes[i+1]]=[lane]
    return type("Network",(),{"graph":g})()

class TestRouteObservations(unittest.TestCase):
    def test_vehicle_local_transform(self):
        np.testing.assert_allclose(world_to_vehicle((12,23),(10,20),0),(2,3))
        np.testing.assert_allclose(world_to_vehicle((7,22),(10,20),math.pi/2),(2,3),atol=1e-12)

    def test_straight_lookahead(self):
        lane=Line((0,0),0,100,(">","n0",0)); route=RouteGeometry(graph([lane]))
        np.testing.assert_allclose(route.lookahead_local((0,0),0,0),[5,0,10,0,20,0,30,0,50,0])
        self.assertFalse(route.closed)

    def test_curve_lookahead(self):
        straight=Line((0,0),0,10,(">","n0",0))
        arc=Arc((10,10),10,-math.pi/2,math.pi/2,("n0","n1",0))
        route=RouteGeometry(graph([straight,arc]))
        point=route.point_at(15,wrap=False)
        expected=(10+10*math.sin(.5),10-10*math.cos(.5))
        np.testing.assert_allclose(point,expected,atol=1e-10)

    def test_closure_wrap(self):
        lanes=[Line((0,0),0,10,("a","b",0)),Line((10,0),math.pi/2,10,("b","c",0)),
               Line((10,10),math.pi,10,("c","d",0)),Line((0,10),-math.pi/2,10,("d","a",0))]
        route=RouteGeometry(graph(lanes)); self.assertTrue(route.closed)
        np.testing.assert_allclose(route.point_at(43),route.point_at(3),atol=1e-10)
        near_end=route.lookahead_local((0,3),-math.pi/2,route.length-3,distances=(5,))
        np.testing.assert_allclose(near_end,[3,2],atol=1e-10)

    def test_waypoints_destination_and_density_shape(self):
        route=RouteGeometry(graph([Line((0,0),0,40,(">","n0",0))]))
        one=route.waypoint_guidance((5,0),0,5,4)
        two=route.waypoint_guidance((5,0),0,5,20)
        self.assertEqual(one.shape,(8,)); self.assertEqual(two.shape,(8,))
        np.testing.assert_allclose(one[:4],[.05,0,.05,0])
        np.testing.assert_allclose(one[4:],[.35,0,.35,0])

    def test_map_values_are_normalized_finite(self):
        route=RouteGeometry(graph([Line((0,0),0,100,(">","n0",0))]))
        x=map_observation(route,(0,0),0,0)
        self.assertEqual(x.shape,(10,)); self.assertTrue(np.isfinite(x).all())
        np.testing.assert_allclose(x,[.1,0,.2,0,.4,0,.6,0,1,0])

if __name__=="__main__": unittest.main()
