"""Replay detection results through the alert engine and dispatcher.

Example (uses the Rwandex field-test output):
    python -m openjunction.replay prototype/results/detections_rwandex.csv \
        --network configs/example_network.json --junction rwandex --switch 19 --raise-after 1
"""
import argparse, csv
from .alerts.engine import AlertEngine
from .alerts.dispatch import Network, Officer, plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--network", required=True)
    ap.add_argument("--junction", required=True)
    ap.add_argument("--switch", type=float, default=None, help="time when the camera view changes approach")
    ap.add_argument("--raise-after", type=float, default=60.0)
    a = ap.parse_args()
    net = Network.load(a.network)
    import json
    officers = [Officer(**o) for o in json.load(open(a.network)).get("officers", [])]
    eng = AlertEngine(raise_after=a.raise_after, clear_after=5, cooldown=60)
    levels = {}
    for r in csv.DictReader(open(a.csv)):
        t = float(r["time_s"])
        approach = "waiting" if a.switch is not None and t >= a.switch else "crossing"
        levels[a.junction] = r["level"]
        ev = eng.update(a.junction, approach, t, r["level"], int(r["vehicles"]))
        if ev:
            print(f"[{t:5.1f}s] {ev.kind.upper()} {ev.junction}/{ev.approach} ({ev.vehicles} vehicles)")
            if ev.kind == "alert":
                for m in plan(net, ev, officers, levels):
                    print(f"         -> {m['to']} [{m['type']}] {m['text']}")


if __name__ == "__main__":
    main()
