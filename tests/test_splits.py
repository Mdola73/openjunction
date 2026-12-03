from openjunction.dataprep.splits import stratified_split, budget, check_no_leakage


def rows(n_per=20):
    out = []
    for c in ("light", "medium", "heavy"):
        for i in range(n_per):
            out.append({"clip_id": f"{c}{i}", "label": c, "group": f"{c}{i // 2}"})
    return out


def test_no_clip_in_two_splits():
    s = stratified_split(rows(), seed=0)
    check_no_leakage(s)
    assert sum(len(v) for v in s.values()) == 60


def test_groups_stay_together():
    r = rows()
    s = stratified_split(r, seed=1)
    where = {i: k for k, ids in s.items() for i in ids}
    groups = {}
    for x in r:
        groups.setdefault(x["group"], set()).add(where[x["clip_id"]])
    assert all(len(v) == 1 for v in groups.values())


def test_every_class_in_test_and_val():
    r = rows()
    s = stratified_split(r, seed=0)
    lab = {x["clip_id"]: x["label"] for x in r}
    for split in ("val", "test"):
        assert {lab[i] for i in s[split]} == {"light", "medium", "heavy"}


def test_budgets_are_nested_and_reproducible():
    r = rows()
    tr = stratified_split(r, seed=0)["train"]
    b25, b50, b100 = (budget(tr, r, f, seed=0) for f in (0.25, 0.5, 1.0))
    assert set(b25) <= set(b50) <= set(b100) == set(tr)
    assert budget(tr, r, 0.5, seed=0) == b50
