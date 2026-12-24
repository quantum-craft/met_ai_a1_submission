"""Read-only comparison of a settled Edit proposal and its committed base."""
import fabclash as fc


SCOPES = ("all", "equipment_structure")


def _pairs(report):
    return {(r["a"], r["b"]) for r in report["rows"]}


def _changes(before, after):
    """Unresolved evidence on either side cannot prove a change of status."""
    old, new = _pairs(before), _pairs(after)
    pending = set(before["pending_pairs"]) | set(after["pending_pairs"])
    return dict(added=sorted(new - old - pending), resolved=sorted(old - new - pending),
                persisting=sorted((old & new) - pending), pending=sorted(pending))


def compare_preview(motion, target_id, scope="all"):
    """Measure the same scope twice, without granting or revoking a transaction.

    The controller's settled target comes from a full scan of a detached scene.
    It already includes group expansion and any failed support checks. Reading
    that target directly also avoids comparing with the previous drag frame or
    silently settling a preview that had no commit permission.
    """
    if scope not in SCOPES:
        raise ValueError("unknown scan scope")
    if not motion.settled or motion.target_id != target_id:
        raise RuntimeError("stale or unsettled layout proposal")
    base = motion.snapshot
    target, _ = motion.settle(target_id)
    if (base.context()["pose_kind"] != "committed"
            or target.context() != dict(base.context(), pose_kind="target", target_id=target_id)):
        raise RuntimeError("proposal and base do not share a committed revision")
    before = fc.plant_details(base, scope=scope)
    after = fc.plant_details(target, scope=scope)
    if not motion.is_current(target_id):
        raise RuntimeError("stale layout comparison")
    return dict(base=base, snapshot=target, before=before, after=after,
                scope=scope, target_id=target_id, path_checked=False,
                poses={i: target._scene.transform(i) for i in motion.demo.members()},
                **_changes(before, after))
