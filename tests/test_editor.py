"""Integration tests for protected edits and the plant-wide shortcuts."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest
import fabclash as fc
from fabclash import shapes as sh


def T(x=0., y=0., z=0., yaw=0.):
    return sh.xform((x,y,z),(0.,0.,yaw))


def base():
    s=fc.Scene()
    m=s.add_mesh(fc.Mesh(*sh.box((1.,1.,1.))))
    return s,m


def test_swept_rollback_and_stale_writer():
    s,m=base()
    for x in [0.,4.,10.]:
        s.add_instance(m,T(x))
    e=fc.Editor(s)
    assert e.commit(0,{0:T(8),2:T(12)})["status"]=="BLOCKED"
    assert e.revision==0 and np.array_equal(e.transform(2),T(10))
    assert e.preview(0,{0:T(1)})["status"]=="CLEAR"
    with ThreadPoolExecutor(2) as pool:
        outcomes=list(pool.map(lambda x:e.commit(0,{0:T(x)})["status"],[1.,2.]))
    assert sorted(outcomes)==["ACCEPTED","STALE"] and e.revision==1
    assert np.array_equal(s.transform(0),T())
    assert e.set_rule(1,0,0,.2)["status"]=="UPDATED"
    assert e.commit(1,{0:T()})["status"]=="STALE"


def test_support_is_named_horizontal_and_cannot_relax_margin():
    s,m=base()
    s.add_instance(m,T(0,0,1),0)
    s.add_instance(m,T(),1)
    e=fc.Editor(s,supports=[(0,1)])
    assert e.commit(0,{0:T(.1,0,1,.3)})["status"]=="ACCEPTED"
    assert e.commit(1,{0:T(.1,0,.999999)})["status"]=="BLOCKED"
    with pytest.raises(ValueError):
        e.set_rule(1,0,1,.001)
    assert e.revision==1
    s.set_rule(0,1,.05,fc.Policy.ALLOW_CONTACT)
    assert len(fc.Editor(s).clashes()["a"])==1
    with pytest.raises(ValueError):
        fc.Editor(s,supports=[(0,1)])


def test_moving_assembly_includes_its_workspace():
    s,m=base()
    s.add_instance(m,T(),group=9)
    s.add_instance(m,T(0,2),group=9)
    s.add_instance(m,T(3,2))
    e=fc.Editor(s)
    assert e.owner(1)==0
    assert e.commit(0,{0:T(5)})["status"]=="BLOCKED"
    assert e.commit(0,{0:T(-2)})["status"]=="ACCEPTED"
    np.testing.assert_allclose(e.transform(1),T(-2,2))
    with pytest.raises(ValueError):
        e.commit(1,{1:T(9)})
    assert e.commit(1,{0:T(-2,0,0,np.pi/2)})["status"]=="ACCEPTED"
    np.testing.assert_allclose(e.transform(1)[:3,3],[-4.,0.,0.],atol=1e-12)


def test_repair_requires_monotone_separation_and_rechecks_endpoint():
    s,m=base()
    s.set_rule(0,0,.1)
    s.add_instance(m,T())
    s.add_instance(m,T(1.05))
    e=fc.Editor(s)
    assert e.commit(0,{1:T(2)})["status"]=="BLOCKED"
    assert e.commit(0,{1:T(-2)},repair=True)["status"]=="BLOCKED"
    assert e.commit(0,{1:T(1.06)},repair=True)["status"]=="BLOCKED"
    assert e.revision==0
    assert e.commit(0,{1:T(2)},repair=True)["resolved"]==1
    s.add_instance(m,T(.8))
    assert fc.Editor(s).commit(0,{2:T(-3)},repair=True)["status"]=="BLOCKED"


def test_uncertified_path_cannot_commit():
    s,m=base()
    s.set_rule(0,0,0.,fc.Policy.ALLOW_CONTACT)
    s.add_instance(m,T())
    s.add_instance(m,T(1.))
    e=fc.Editor(s)
    assert e.commit(0,{1:T(.8)})["status"]=="REVIEW"
    assert e.revision==0


def test_closed_mesh_gate_and_bulk_validation():
    s,m=base()
    u=np.array([0,0],dtype=np.uint32)
    with pytest.raises(ValueError):
        s.add_instances(u,np.stack([T(),T(2)]),np.array([0,65536],np.uint32),np.zeros(2),u,u)
    assert s.num_instances==0
    v,f=sh.box((1.,1.,1.))
    s.add_instance(s.add_mesh(fc.Mesh(v,f[:-1])),T())
    with pytest.raises(ValueError):
        fc.Editor(s)
    fc.Editor(s,strict_assets=False)


def test_reuse_does_not_change_witnesses_or_clear_a_pair():
    s,m=base()
    s.set_rule(0,0,.25)
    for i in range(80):
        s.add_instance(m,T(0,3*i))
        s.add_instance(m,T(1.125,3*i))
    o=fc.Options(threads=1)
    st=s.check_all(o)
    assert st["reused"]>50 and st["evaluated"]+st["reused"]==st["candidates"]
    got=s.clashes()
    assert len(got["a"])==80
    o.reuse_clearance=False
    assert not s.check_all(o)["reused"]
    for field,values in s.clashes().items():
        np.testing.assert_allclose(got[field],values,atol=1e-12,rtol=0)


def test_projection_refit_remove_rule_change_and_large_coordinates():
    s=fc.Scene()
    m=s.add_mesh(fc.Mesh(*sh.box((40.,.08,.08))))
    for i in range(64):
        s.add_instance(m,T(30000.-i*.12,50000.+i*.16,0.,np.arctan2(3.,4.)))
    o=fc.Options(threads=2)
    def compare():
        o.use_projection=True
        assert s.check_all(o)["projected"]
        old=s.clashes()
        o.use_projection=False
        assert not s.check_all(o)["projected"]
        for field,values in s.clashes().items():
            np.testing.assert_allclose(old[field],values,atol=1e-12,rtol=0)
    compare()
    s.move(np.array([2],np.uint32),s.transform(1)[None],o)
    compare()
    assert s.num_clashes>0
    s.remove_instance(2)
    compare()
    s.set_rule(0,0,.121)
    compare()
    assert s.num_clashes>40


def test_grid_box_exact_crossing_touch_and_miss():
    from fabclash.grid import box_sweep
    from fractions import Fraction as F
    d2,hit=box_sweep((0,0,0),(1,1,1),(5,0,0),(6,1,1),(3,0,0),(-3,0,0),limit=1)
    assert d2==0 and hit[0]<F(1,2)<=hit[1] and hit[1]-hit[0]<=F(1,2**30)
    assert box_sweep((0,0,0),(1,1,1),(1,1,1),(2,2,2),(0,0,0))==(0,(0,0))
    assert box_sweep((0,0,0),(0,0,0),(2,1,0),(2,1,0),(4,0,0))==(1,None)
    # A tangent hit at a non-dyadic time is still detected.
    d2,hit=box_sweep((0,0,0),(0,0,0),(1,1,0),(1,1,0),(3,0,0),limit=1)
    assert d2==1 and hit[0]<F(1,3)<=hit[1]
    with pytest.raises(TypeError):
        box_sweep((.1,0,0),(1,1,1),(0,0,0),(1,1,1),(0,0,0))


def test_grid_triangles_and_native_reference():
    from fabclash.grid import triangle_sweep
    a=np.array([[0,0,0],[5,0,0],[0,5,0]],dtype=np.int64)
    b=a+[0,0,3]
    assert triangle_sweep(a,b)==9
    assert triangle_sweep(a,b,(0,0,2),(0,0,-2))==0
    rng=np.random.default_rng(177)
    a,b=rng.integers(-10000,10000,(2,64,3,3))
    expected=[float(triangle_sweep(x,y)) for x,y in zip(a,b)]
    got,_,_=fc.tri_tri_dist2(a*1e-6,b*1e-6)
    np.testing.assert_allclose(got,np.array(expected)*1e-12,atol=1e-16,rtol=1e-10)


def test_forked_scenes_concurrent_scans():
    s,m=base()
    for i in range(240):
        s.add_instance(m,T(2*(i//2)+.75*(i%2)))
    def worker(n):
        clone=s.fork()
        for i in range(8):
            stats=clone.check_all(fc.Options(threads=n))
            assert stats["clashes"]==120
        return clone.num_clashes
    with ThreadPoolExecutor(4) as workers:
        assert list(workers.map(worker,[2,2,4,4]))==[120]*4
    assert s.num_clashes==0


def test_alternating_buffer_replay_rule_reset_and_failed_endpoint():
    s,m=base()
    for x in (0.,3.,9.,10.05):
        s.add_instance(m,T(x))
    s.set_rule(0,0,.1)
    e=fc.Editor(s)
    assert e.commit(0,{0:T(-1)})["clashes"]==1
    assert e.commit(1,{1:T(4)})["status"]=="ACCEPTED"
    assert e.commit(2,{0:T(6)})["status"]=="BLOCKED"
    bad=e.commit(2,{3:T(10.06)},repair=True)
    assert bad["status"]=="BLOCKED" and bad["reason"]=="endpoint"
    assert e.transform(3)[0,3]==10.05 and e.revision==2
    assert e.commit(2,{3:T(11)},repair=True)["status"]=="ACCEPTED"
    assert e.set_rule(3,0,0,.2)["revision"]==4
    assert e.commit(4,{2:T(8)})["status"]=="ACCEPTED"
    assert e.commit(5,{1:T(5)})["status"]=="ACCEPTED"
    assert [e.transform(i)[0,3] for i in range(4)]==[-1.,5.,8.,11.]
