"""Replay the fictional report in One Note Stops with Python's standard library.

This computes the visible state and score cues for a single fictional garden.
It never edits a source record or trains a model. The film is pre-rendered.
"""
import json
from pathlib import Path


def example():
    path = Path(__file__).resolve().parents[1] / 'record' / 'examples.json'
    records = json.loads(path.read_text(encoding='utf-8'))['records']
    return next(r for r in records if r['id'] == 'ex-1')


def view(report=None):
    """Project an accepted report onto the cover, use, music and training layers."""
    state = {"cover": "Tree cover", "use": None, "notes": ["low"], "training": []}
    if not report or report.get("withdrawn") is not False:
        return state
    if report.get("review", {}).get("status") != "accepted":
        return state
    permissions = report.get("permissions", {})
    if permissions.get("map") is True:
        state["use"] = report["category"]
        if permissions.get("location") is True and report.get("place"):
            state["place"] = report["place"]
    if permissions.get("sound") is True:
        state["notes"].append("high")
    if permissions.get("training") is True:
        state["training"].append(report["id"])
    return state


if __name__ == "__main__":
    shared = example()
    print("One Note Stops / fictional report")
    for second, record in [(0, None), (5, shared), (14, dict(shared, withdrawn=True))]:
        print(f"{second:2}s", json.dumps(view(record), ensure_ascii=False))
