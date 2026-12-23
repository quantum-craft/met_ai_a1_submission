"""Regression tests for half-turns, support boundaries, and motion-cache validity."""
import numpy as np
import pytest
import fabclash as fc
from fabclash import shapes

IDS = np.array([0, 1], dtype=np.uint32)
CHECK = fc.Policy.CHECK
ALLOW = fc.Policy.ALLOW_CONTACT

def pose(x, y=0.):
    return shapes.xform((x, y, 0.))

def pair(a, b, side=1., rule=0., policy=CHECK):
    s = fc.Scene()
    m = s.add_mesh(fc.Mesh(*shapes.box((side,)*3)))
    s.set_rule(0, 1, rule, policy)
    for cls, x in enumerate((a, b)):
        s.add_instance(m, pose(x), cls)
    s.check_all()
    return s

def snapshot(s, goals):
    s.move(IDS, goals)
    s.check_all()
    return list(map(int, s.clashes()["status"]))

@pytest.mark.parametrize("eps", [1e-6, 1e-10, 1e-12])
def test_opposite_half_turns(eps):
    s = pair(1., -1., side=.2)
    assert s.num_clashes == 0
    starts = [pose(1.), pose(-1.)]
    goals = np.stack([shapes.xform(rpy=(0., 0., sign*(np.pi-eps))) @ start
                      for sign, start in zip([1.,-1.], starts)])
    r = s.sweep(IDS, goals)
    mid = np.stack([fc.screw_pose(x, y, .5) for x, y in zip(starts, goals)])
    separation = np.linalg.norm(mid[0,:3,3]-mid[1,:3,3])
    print("opposite", eps, "centre gap", separation, "pairs", r["pairs"],
          "clear", r["clear"], "t_safe", r["t_safe"])
    assert separation < 2e-6 and snapshot(s, mid) == [3]
    assert snapshot(s, goals) == []
    assert not r["clear"] and r["t_safe"] < .5 and r["pairs"] == 1

def test_true_common_motion():
    s = pair(1., -1., side=.2)
    rot = shapes.xform(rpy=(0., 0., np.pi-1e-10))
    assert s.sweep(IDS, np.stack([rot@pose(1.),rot@pose(-1.)]))["clear"]

@pytest.mark.parametrize("extra_nm", [-1., .5, 2.])
def test_resting_boundary(extra_nm):
    s = pair(0., 1., policy=ALLOW)
    assert s.num_clashes == 0
    goal = pose(1. - .0005 - extra_nm*1e-9)[None]
    r = s.sweep(IDS[1:], goal)
    s.move(IDS[1:], goal)
    s.check_all()
    hard = list(map(int,s.clashes()["status"])) == [3]
    print("extra_nm", extra_nm, "resting", r["resting"], "clear", r["clear"], "hard", hard)
    assert hard == (extra_nm > 0)
    assert not (hard and r["clear"])

def test_preexisting_overlap_not_a_clean_start():
    s = pair(0., .8)
    assert list(s.clashes()["status"]) == [3]
    r = s.sweep(IDS,np.stack([pose(1.),pose(1.8)]))
    print("initial",r["initial"]["status"],"clear",r["clear"])
    assert not r["clear"], "Known internal overlap is omitted. Gate on scene state before commit."

@pytest.mark.parametrize("margin", [.05, -.02])
def test_cache_cannot_shrink_search(margin):
    s = pair(0.,1.3,rule=.1)
    try:
        o = fc.Options(cache_margin=margin)
        s.move(IDS[1:],pose(1.09)[None],o)
    except ValueError:
        assert margin < 0 and abs(s.transform(1)[0,3] - 1.3)<1e-12
        return
    incremental = list(s.clashes()["status"])
    s.check_all(o)
    print("cache margin",margin,"move",incremental,"check_all",s.clashes()["status"])
    assert incremental == list(s.clashes()["status"]) == [1]

@pytest.mark.parametrize("invalid",[float("nan"),float("inf")])
def test_nonfinite_comparison_tolerance_rejected(invalid):
    s = pair(0.,1.05,rule=.1)
    assert list(s.clashes()["status"]) == [1]
    with pytest.raises(ValueError):
        o = fc.Options()
        o.eps_clear = invalid
        s.check_all(o)
    assert list(s.clashes()["status"]) == [1]

def test_grazing_is_only_a_warning():
    S = 2. + np.sqrt(2.)*.010005
    s = pair(0., S, rule=.01)
    target = pose(0.,S)[None]
    r = s.sweep(IDS[1:],target)
    assert not r["clear"] and list(r["hits"]["violating"]) == [False]
    assert s.sweep(IDS[1:],target,tol=1e-6)["clear"]

def test_tilted_axis():
    s = fc.Scene()
    s.set_rule(0,1,0.,ALLOW)
    start = shapes.xform((-800.,0.,.5))
    for cls,(shape,xf) in enumerate([((2000.,2000.,1.),shapes.xform((0.,0.,-.5))),((1.,1.,1.),start)]):
        s.add_instance(s.add_mesh(fc.Mesh(*shapes.box(shape))),xf,cls)
    s.check_all()
    assert s.num_clashes == 0
    a=1e-6
    u=np.array([a,0.,np.sqrt(1.-a*a)])
    R=np.eye(4)
    R[:3,:3]=np.outer(u,u)+np.array([[0.,-u[2],0.],[u[2],0.,-a],[0.,a,0.]])
    goal=(R@start)[None]
    r=s.sweep(IDS[1:],goal)
    assert not r["clear"] and r["resting"] == 0 and len(r["hits"]["t"]) == 1
    s.move(IDS[1:],goal)
    s.check_all()
    assert list(s.clashes()["status"]) == [3]
