"""Inspection jobs exercise production measurement code without importing Kit."""
from pathlib import Path
import sys
from threading import Event, get_ident
from time import monotonic, sleep

import pytest

import fabclash as fc
from fabclash import detail, fab

ROOT = Path(__file__).resolve().parents[1]
WORKSHOP = ROOT / 'examples/plants/workshop.json'
sys.path.insert(0, str(ROOT / 'examples/interview'))
from controller import Demo  # noqa: E402
from inspection import Inspector  # noqa: E402
from scan_jobs import ScanJobs  # noqa: E402


@pytest.fixture
def session():
    jobs = ScanJobs()
    demo = Demo(plant=WORKSHOP)
    try:
        yield jobs, demo, Inspector(demo)
    finally:
        jobs.close()


def collect(jobs, count=1):
    deadline = monotonic() + 10
    found = []
    while len(found) < count:
        assert monotonic() < deadline
        found.extend(jobs.poll())
        sleep(.001)
    assert len(found) == count
    return found


def test_optional_timing_keeps_export_format_and_records_both_stages(session, monkeypatch):
    jobs, demo, inspector = session
    base = inspector.scan()
    assert 'inventory_ms' not in base and 'detail_ms' not in base
    clock = iter((1., 1.125, 1.625))
    monkeypatch.setattr(detail, 'perf_counter', lambda: next(clock))
    job = jobs.run(inspector)
    assert job.serial == 1 and job.error is None and job.current(inspector)
    assert job.report['inventory_ms'] == 125. and job.report['detail_ms'] == 500.
    assert job.report['rows'] == base['rows'] and not jobs.poll()
    assert demo.revision == 0


def test_clicks_share_only_pending_same_scope_and_worker_owns_mutable_inputs(session, monkeypatch):
    jobs, demo, inspector = session
    original = fc.plant_details
    entered, release = Event(), Event()
    captures = []
    main = get_ident()

    def check(sn, **kwargs):
        captures.append((sn, get_ident()))
        entered.set()
        assert release.wait(5.)
        return original(sn, **kwargs)

    monkeypatch.setattr(fc, 'plant_details', check)
    try:
        first = jobs.submit(inspector, 'all')
        assert entered.wait(5.) and not jobs.poll()
        assert jobs.submit(inspector, 'all') is first
        second = jobs.submit(inspector, 'equipment_structure')
        assert second.serial == first.serial + 1 and len(captures) == 1
        # Use the UI-owned capture while the worker holds its own.
        inspector.measure_pair(0, 1)
        assert inspector.snapshot._solid_cache
        assert not captures[0][0]._solid_cache
    finally:
        release.set()
    assert collect(jobs, 2) == [first, second]
    third = jobs.run(inspector)
    assert third.serial == second.serial + 1
    assert first.report['rows'] == third.report['rows']
    assert second.report['scope'] == 'equipment_structure'
    assert second.report['objects'] < first.report['objects']
    assert all(j.error is None for j in (first, second, third))
    assert demo.revision == 0
    assert len({worker for _, worker in captures}) == 1
    assert all(worker != main for _, worker in captures)
    snapshots = [inspector.snapshot, *(sn for sn, _ in captures)]
    for key in ('_scene', '_opts', '_solid_cache'):
        assert len({id(getattr(sn, key)) for sn in snapshots}) == len(snapshots)


@pytest.mark.parametrize('change', ['selection', 'rule', 'plant', 'invalidate'])
def test_late_response_and_previous_queue_are_retired(session, monkeypatch, change):
    jobs, demo, inspector = session
    original = fc.plant_details
    entered, release = Event(), Event()
    scopes = []

    def check(sn, **kwargs):
        scopes.append(kwargs['scope'])
        entered.set()
        assert release.wait(5.)
        return original(sn, **kwargs)

    monkeypatch.setattr(fc, 'plant_details', check)
    try:
        old = jobs.submit(inspector)
        assert entered.wait(5.)
        queued = jobs.submit(inspector, 'equipment_structure')
        if change == 'selection':
            demo.select_object(demo.scenario.model.cls.index(fab.PRECISION))
        elif change == 'rule':
            demo.set_rule(fab.PRECISION, fab.STRUCT, 12.)
        elif change == 'plant':
            demo.open_plant(WORKSHOP)
        else:
            jobs.invalidate()
        assert not old.current(inspector)
        new_inspector = Inspector(demo)
        assert not old.current(new_inspector)
        latest = jobs.submit(new_inspector)
        assert latest.serial > queued.serial and not queued.current(new_inspector)
    finally:
        release.set()
    assert collect(jobs) == [latest]
    assert latest.current(new_inspector) and latest.report['revision'] == demo.revision
    assert scopes == ['all', 'all'] and not jobs.poll()


@pytest.mark.parametrize('failure', ['capture', 'calculation', 'wrong_scope', 'wrong_revision'])
def test_failure_does_not_republish_previous_result_and_retry_is_a_new_run(session, monkeypatch, failure):
    jobs, _, inspector = session
    first = jobs.run(inspector)
    original = fc.plant_details

    def fail(*args, **kwargs):
        if failure in ('capture', 'calculation'):
            raise ValueError('test failure')
        report = original(*args, **kwargs)
        if failure == 'wrong_scope':
            report['scope'] = 'equipment_structure'
        else:
            report['revision'] += 1
        return report

    with monkeypatch.context() as m:
        if failure == 'capture':
            m.setattr(inspector, 'detached_snapshot', fail)
        else:
            m.setattr(fc, 'plant_details', fail)
        failed = jobs.submit(inspector)
        assert collect(jobs) == [failed]
        assert failed.current(inspector) and failed.error and failed.report is None
    repeated = jobs.run(inspector)
    assert repeated.error is None and repeated.report['rows'] == first.report['rows']
    assert first.serial < failed.serial < repeated.serial


def test_close_drops_unfinished_and_queued_jobs(session, monkeypatch):
    jobs, _, inspector = session
    entered, release, finished = Event(), Event(), Event()

    def check(*args, **kwargs):
        entered.set()
        assert release.wait(5.)
        finished.set()
        raise RuntimeError("late failure")

    monkeypatch.setattr(fc, 'plant_details', check)
    try:
        job = jobs.submit(inspector)
        assert entered.wait(5.)
        other = jobs.submit(inspector, 'equipment_structure')
        jobs.close()
        assert not job.current(inspector) and not other.current(inspector)
        assert not jobs.poll()
        with pytest.raises(RuntimeError, match="closed"):
            jobs.submit(inspector)
    finally:
        release.set()
    assert finished.wait(5.) and not jobs.poll()


def test_retiring_a_running_scan_skips_remaining_rows_before_the_next_job(session, monkeypatch):
    jobs, demo, _ = session
    demo.set_rule(fab.PRECISION, fab.TOOL, 12000.)
    inspector = Inspector(demo)
    expected = inspector.scan()['rows']
    assert len(expected) == 2
    entered, release = Event(), Event()
    measured = []
    original = detail._detail

    def hold_pair(sn, a, b, *args, **kwargs):
        measured.append((a, b))
        entered.set()
        assert release.wait(5.)
        return original(sn, a, b, *args, **kwargs)

    monkeypatch.setattr(detail, '_detail', hold_pair)
    try:
        retired = jobs.submit(inspector)
        assert entered.wait(5.)
        jobs.invalidate()
        active = jobs.submit(inspector)
    finally:
        release.set()
    assert collect(jobs) == [active]
    assert retired.report is None and not retired.current(inspector)
    assert active.report['rows'] == expected
    pairs = [(r['a'], r['b']) for r in expected]
    assert measured == pairs[:1] + pairs
