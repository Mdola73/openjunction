"""Pick who gets an alert, and warn the junction feeding the jam.

Officers are ranked by straight-line distance, skipping anyone whose own junction
is currently heavy, so nobody leaves one jam to fix another.
"""
import json, math
from dataclasses import dataclass


@dataclass
class Officer:
    id: str
    name: str
    lat: float
    lon: float
    post: str = None       # junction they are posted at, if any
    on_duty: bool = True


def haversine_km(a_lat, a_lon, b_lat, b_lon):
    r = 6371.0
    p1, p2 = math.radians(a_lat), math.radians(b_lat)
    dp, dl = p2 - p1, math.radians(b_lon - a_lon)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


class Network:
    """Junctions with coordinates and directed links (upstream -> downstream)."""

    def __init__(self, junctions, links):
        self.j = junctions               # id -> {"name", "lat", "lon"}
        self.upstream = {}
        for a, b in links:
            self.upstream.setdefault(b, []).append(a)

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        return cls({j["id"]: j for j in d["junctions"]}, [tuple(l) for l in d["links"]])

    def feeders(self, junction):
        return self.upstream.get(junction, [])


def choose_officer(network, junction, officers, levels, max_km=3.0):
    """levels: junction id -> current level. Returns (officer, distance_km) or (None, None)."""
    j = network.j[junction]
    best = None
    for o in officers:
        if not o.on_duty or o.post == junction:
            continue
        if o.post and levels.get(o.post) == "HEAVY":
            continue
        d = haversine_km(o.lat, o.lon, j["lat"], j["lon"])
        if d <= max_km and (best is None or d < best[1]):
            best = (o, d)
    return best if best else (None, None)


def plan(network, event, officers, levels):
    """Messages to send for one alert: the chosen officer plus upstream warnings."""
    msgs = []
    name = network.j[event.junction]["name"]
    o, d = choose_officer(network, event.junction, officers, levels)
    if o:
        msgs.append({"to": o.id, "type": "dispatch",
                     "text": f"{name}: HEAVY on {event.approach} ({event.vehicles} vehicles). You are {d:.1f} km away, the nearest free officer."})
    for up in network.feeders(event.junction):
        for off in officers:
            if off.post == up and off.on_duty:
                msgs.append({"to": off.id, "type": "upstream_warning",
                             "text": f"Jam building at {name}, downstream of you. Hold traffic heading there if safe."})
    if not msgs:
        msgs.append({"to": "control_room", "type": "unassigned", "text": f"{name}: HEAVY, no free officer within range."})
    return msgs
