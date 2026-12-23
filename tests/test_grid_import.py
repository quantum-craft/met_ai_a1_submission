from pathlib import Path
import numpy as np
import pytest
import fabclash as fc
from fabclash.shapes import xform

DATA=Path(__file__).resolve().parents[1]/"examples"/"grid"


def test_part_and_gap_repair():
    e,ids=fc.load_editor(DATA/"assembly.fab", fc.Options(eps_clear=0.))
    root,child=ids["robot"],ids["drive"]
    assert e.owner(child)==root
    assert list(e.clashes()["a"])==[child]
    r=e.commit(0,{root:xform((-.01,0,0))},repair=True)
    assert r["status"]=="ACCEPTED" and r["resolved"]==1
    assert e.commit(1,{root:xform((1.,0.,0.))})["status"]=="BLOCKED"
    assert e.commit(1,{root:xform((-.01,0,0),(0,0,np.pi/2))})["status"]=="ACCEPTED"


def test_editor_dynamic_zone_and_support():
    e,ids=fc.load_editor(DATA/"policy.fab")
    root=ids["scanner"]
    assert e.owner(ids["opening"])==root
    assert e.commit(0,{ids["pump_A"]:xform((1.51,0,.1))},repair=True)["status"]=="ACCEPTED"
    assert e.commit(1,{root:xform((0.,.6,0.))})["status"]=="BLOCKED"
    assert e.commit(1,{root:xform((0.,0.,-1e-6))})["status"]=="BLOCKED"
    assert e.commit(1,{root:xform((-.2,0.,0.))})["status"]=="ACCEPTED"


def test_closed_mesh_cross_storey():
    e,ids=fc.load_editor(DATA/"demo.fab")
    assert len(e.clashes()["a"])==4
    assert e.commit(0,{ids["cart"]:xform((3.,-3.5,.4))})["status"]=="BLOCKED"


def test_do_not_accept_sheet_or_hide_body_as_shared_zone(tmp_path):
    p=tmp_path/"bad.fab"
    p.write_text("mesh m sheet m.obj\n",encoding="ascii")
    with pytest.raises(ValueError,match="solid"):
        fc.load_editor(p)
    p.write_text((DATA/"policy.fab").read_text()+"\nshare opening pump_A\n",encoding="ascii")
    with pytest.raises(ValueError,match="zones"):
        fc.load_editor(p)
