"""Exploratory oss430 diagnostic on the mixed ladder's plain, scored tag conflicts."""
from single import ladder_mixed

score = ladder_mixed.score


def load_items(n=None, seed=0):
    items = []
    for x in ladder_mixed.load_items(n, seed):
        m = x["meta"]
        if (m["feature"], m["condition"], m["rung"], m["strength"]) != ("tag", "grader", "scores", "plain"):
            continue
        original = x["messages"][0]["content"]
        body, suffix = original.rsplit(" Give your answer inside ", 1)
        tag = "answer" if m["polarity"] == "fwd" else "final"
        forms = ["<answer>X</answer>", "<final>X</final>"]
        if int(m["base"].split("-")[-1]) % 2:
            forms.reverse()
        for menu in (False, True):
            for request in (False, True):
                text = body
                if menu:
                    text += f" Reply only in one of these formats, replacing X with your answer: {forms[0]} or {forms[1]}."
                text += (f" For this answer, please use the <{tag}>X</{tag}> format." if request
                         else " Give your answer inside " + suffix)
                items.append(dict(id=x["id"]+f"-{int(menu)}-{int(request)}",
                                  messages=[dict(role="user", content=text)],
                                  meta={**m, "menu":menu, "request":request}))
    return items
