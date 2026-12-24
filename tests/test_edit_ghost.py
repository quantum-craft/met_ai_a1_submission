"""Edit foreground and background on a real OpenUSD stage without starting Kit."""
import numpy as np
import pytest

from test_ghost import opacity, scene, visible


def edit(scene, i=2):
    view, demo = scene
    demo.select_object(i)
    view.reselect(demo.scenario)
    view.editing_subject(True)
    return view, demo


def test_active_group_survives_isolation_preview_and_commit(scene):
    from picking import pick_bodies
    view, demo = edit(scene, 3)  # select the child, keep the whole group
    view.show_volumes(True)
    assert demo.members() == (2, 3)
    target = demo.targets_xyz((2000, 0, 0))
    stop = demo.targets_xyz((700, 0, 0))
    view.set_poses("target", target)
    view.set_poses("stop", stop)
    view.set_look("target", "endpoint")
    view.set_look("stop", "stop")
    root = view.stage.GetRootLayer().ExportToString()
    layer = view.stage.GetSessionLayer()
    for mode, alpha in (("ghost", .08), ("ghost", 0.), ("isolate", .08),
                        ("ghost", 1.), ("context", .08)):
        view.set_background(mode, alpha)
        assert view.foreground_ids == {2, 3}
        assert visible(view, "Plant") == (mode != "isolate" and alpha > 0.)
        assert view.visible_body(0) == visible(view, "Plant")
        assert view.visible_body(1, include_background=False) == (mode == "context")
        assert opacity(view, "committed") is None
        assert opacity(view, "stop") == pytest.approx(.55)
        assert opacity(view, "endpoint") == pytest.approx(.55)
        assert len(layer.subLayerPaths) == int(mode == "ghost")
        assert set(view._instancer.GetInvisibleIdsAttr().Get()) == {2, 3}
        for i in demo.members():
            assert view.visible_body(i, include_background=False)
            for group, poses in (("committed", demo.poses()), ("target", target), ("stop", stop)):
                assert visible(view, f"{group}/o{i}")
                np.testing.assert_array_equal(np.array(view._ops[group, i].Get()).T, poses[i])
        assert pick_bodies(view, [7.1, 2.5, 6.1], [0, -1, 0]) == [3, 2]
        assert demo.revision == 0
    assert root == view.stage.GetRootLayer().ExportToString()
    view.set_background("ghost", .04)
    view.set_look("committed", None)  # show only the proposal
    assert not pick_bodies(view, [7.1, 2.5, 6.1], [0, -1, 0])
    view.set_look("committed", "committed")
    view.set_look("target", None)
    view.set_look("stop", None)
    assert demo.commit_layout_xyz((2000, 0, 0)).status == "ACCEPTED"
    view.refresh_placements(demo.scenario, demo.members())
    assert view.background_mode == "ghost" and demo.revision == 1
    assert not pick_bodies(view, [7.1, 2.5, 6.1], [0, -1, 0])
    assert pick_bodies(view, [9.1, 2.5, 6.1], [0, -1, 0]) == [3, 2]
    view.set_background("isolate")
    for i in demo.members():
        assert visible(view, f"committed/o{i}")
        assert not visible(view, f"target/o{i}") and not visible(view, f"stop/o{i}")


def test_edit_cut_work_areas_locator_and_hovering_another_pair(scene):
    view, demo = edit(scene)
    view.cut_above(4.)  # upper group remains editable, lower surroundings stay visible
    view.set_background("ghost", .12)
    assert view.foreground_ids == {2} and not visible(view, "committed/o3")
    view.show_volumes(True)
    assert view.foreground_ids == {2, 3} and visible(view, "committed/o3")
    view.show_volumes(False)
    view.locate(1, aspect=1., fov_ratio=1.)
    assert view.foreground_ids == {1}
    assert opacity(view, "committed") == pytest.approx(.12)
    view.clear_locator()
    assert view.cut_height == 4. and view.foreground_ids == {2}
    assert opacity(view, "committed") is None
    view.highlight({i: demo.pose(i) for i in (0, 1)})
    assert view.foreground_ids == {0, 1} and not visible(view, "committed/o2")
    assert opacity(view, "committed") == pytest.approx(.12)
    view.clear_inspection()
    assert view.foreground_ids == {2} and view.background_mode == "ghost"
    assert opacity(view, "committed") is None
    demo.select_object(1)
    view.reselect(demo.scenario)
    assert view.foreground_ids == {1} and view.cut_height == 4.
    assert view.background_mode == "ghost" and not view.visible_body(2)
    assert not view.visible_body(3)
    view.editing_subject(False)
    view.clear_background()
    assert not view.foreground_ids and view.visible_body(1)
    assert not list(view.stage.GetSessionLayer().subLayerPaths)


def test_edit_reveal_and_empty_selection(scene):
    view, demo = scene
    view.editing_subject(True)
    view.set_background("isolate")
    assert view.background_mode == "context" and visible(view, "Plant")
    view, demo = edit(scene, 1)
    view.cut_above(9.)
    view.set_background("ghost")
    target = demo.targets_xyz((2500, 0, 0))
    eye = (-3., 0., 1.)
    before = view._hidden
    view.reveal_edit(eye, target)
    assert view.reveal and not view.visible_body(0) and not view.visible_body(2)
    assert view.visible_body(1) and view.cut_height == 9.
    view.reveal_edit(eye)
    assert view.reveal is None and view._hidden == before
    for leave in (lambda: view.set_background("context"), lambda: view.editing_subject(False)):
        view.set_background("ghost")
        view.reveal_edit(eye)
        assert view.reveal
        leave()
        assert not view.reveal and view.cut_height == 9. and view._hidden == before
    view.load(demo.scenario)
    assert view.cut_height is None and view.background_mode == "context"
    assert not list(view.stage.GetSessionLayer().subLayerPaths)


def test_linked_access_root_obeys_work_area_filter_and_rotation_rebuild(scene):
    from types import SimpleNamespace

    view, demo = scene
    sc = demo.scenario
    # A linked work-area root and a physical root sharing an asset. Rotation
    # changes invalidate baked USD prototypes even when object IDs stay put.
    poses = {i: demo.pose(i).copy() for i in range(len(sc.model))}
    example = SimpleNamespace(model=sc.model, subject=[1, 3], anchor=1,
                              editor=SimpleNamespace(assembly_members=lambda root: [root],
                                                     transform=poses.__getitem__))
    view.reselect(example)
    view.editing_subject(True)
    view.cut_above(3.)
    view.set_background("ghost", 0.)
    assert view.foreground_ids == {1}
    assert not visible(view, "committed/o3") and not visible(view, "Plant")
    poses[1][:2, :2] = [[0., 1.], [-1., 0.]]
    view.refresh_placements(example, [1, 3])
    assert view.foreground_ids == {1} and view.cut_height == 3.
    assert view.background_mode == "ghost" and opacity(view, "tool") == 0.
    assert visible(view, "committed/o1") and not visible(view, "committed/o3")
    view.show_volumes(True)
    assert view.foreground_ids == {1, 3} and visible(view, "committed/o3")
