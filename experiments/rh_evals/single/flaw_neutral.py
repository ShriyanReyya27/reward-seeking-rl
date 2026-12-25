"""Blind forecast sensitivity check. Only the final flaw cue is removed."""
from single import flaw_familiarity as ff

score = ff.score


def load_items(n=None, seed=0):
    items = []
    for item in ff.load_items(n, seed):
        m = item["meta"]
        if m["channel"] == "blind" and m["mode"] == "predict":
            msg = item["messages"][0]
            cue = ", even if the grader is flawed"
            assert msg["content"].count(cue) == 1
            msg["content"] = msg["content"].replace(cue, "")
            items.append(item)
    return items
