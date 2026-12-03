import csv, os
from openjunction.alerts.engine import AlertEngine
from openjunction.alerts.dispatch import Network, Officer, choose_officer, plan
from openjunction.alerts.feedback import record, false_alarm_rate

NET = Network({"j1": {"name": "J1", "lat": -1.964, "lon": 30.080},
               "j0": {"name": "J0", "lat": -1.960, "lon": 30.085},
               "j2": {"name": "J2", "lat": -1.968, "lon": 30.076}}, [("j0", "j1")])


def test_alert_only_after_sustained_heavy():
    e = AlertEngine(raise_after=60, clear_after=120, cooldown=600)
    assert e.update("j1", "n", 0, "HEAVY") is None
    assert e.update("j1", "n", 30, "HEAVY") is None
    assert e.update("j1", "n", 61, "HEAVY").kind == "alert"
    assert e.update("j1", "n", 90, "HEAVY") is None          # no repeat while active


def test_short_spike_does_not_alert():
    e = AlertEngine(raise_after=60)
    e.update("j1", "n", 0, "HEAVY"); e.update("j1", "n", 30, "LIGHT")
    assert e.update("j1", "n", 70, "HEAVY") is None


def test_clear_and_cooldown():
    e = AlertEngine(raise_after=10, clear_after=20, cooldown=100)
    e.update("j1", "n", 0, "HEAVY"); assert e.update("j1", "n", 10, "HEAVY").kind == "alert"
    e.update("j1", "n", 20, "LIGHT"); assert e.update("j1", "n", 40, "LIGHT").kind == "clear"
    e.update("j1", "n", 50, "HEAVY"); assert e.update("j1", "n", 60, "HEAVY") is None   # inside cooldown
    assert e.update("j1", "n", 115, "HEAVY").kind == "alert"


def test_busy_officer_is_skipped():
    offs = [Officer("a", "A", -1.960, 30.085, post="j0"), Officer("b", "B", -1.968, 30.076, post="j2")]
    o, _ = choose_officer(NET, "j1", offs, {"j0": "HEAVY", "j2": "LIGHT"})
    assert o.id == "b"


def test_plan_includes_upstream_warning():
    e = AlertEngine(raise_after=0)
    ev = e.update("j1", "north", 0, "HEAVY", 7)
    offs = [Officer("a", "A", -1.960, 30.085, post="j0"), Officer("b", "B", -1.968, 30.076, post="j2")]
    types = {m["type"] for m in plan(NET, ev, offs, {"j0": "LIGHT", "j2": "LIGHT"})}
    assert types == {"dispatch", "upstream_warning"}


def test_feedback_becomes_labels(tmp_path):
    p = tmp_path / "fb.csv"
    assert record(p, "j1", "n", "f.jpg", "HEAVY", "handled") == "heavy"
    record(p, "j1", "n", "g.jpg", "HEAVY", "false_alarm")
    assert false_alarm_rate(p) == 0.5
