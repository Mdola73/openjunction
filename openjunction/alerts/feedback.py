"""Officer feedback becomes training labels.

"handled" confirms the frame was heavy; "false_alarm" says it was not. Each reply is
appended to a CSV that the next training round can use as local labelled data.
"""
import csv, os, time

FIELDS = ["time", "junction", "approach", "frame_path", "predicted", "officer_reply", "label"]


def record(path, junction, approach, frame_path, predicted, reply):
    if reply not in ("handled", "false_alarm"):
        raise ValueError(reply)
    label = "heavy" if reply == "handled" else "not_heavy"
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "junction": junction, "approach": approach,
                    "frame_path": frame_path, "predicted": predicted, "officer_reply": reply, "label": label})
    return label


def false_alarm_rate(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return sum(r["officer_reply"] == "false_alarm" for r in rows) / len(rows) if rows else 0.0
