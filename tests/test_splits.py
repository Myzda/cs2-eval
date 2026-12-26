"""Training and test sets must never share a match."""

from cs2eval.dataset import read_manifests


def test_maps_of_test_matches_are_never_trained_on(tmp_path):
    head = "split,status,match_id,map_id\n"
    (tmp_path / "manifest.csv").write_text(head + "train,ok,1,1-a\ntest,ok,2,2-a\ntrain,rejected: x,3,3-a\n")
    (tmp_path / "manifest_cs25k.csv").write_text(head + "train,ok,2,2-b\ntrain,ok,1,1-b\nnewest,ok,9,9-a\n")
    man = read_manifests(tmp_path)
    assert dict(man.select("map_id", "split").iter_rows()) == {
        "1-a": "train", "1-b": "train", "2-a": "test", "2-b": "test", "9-a": "newest"}


def test_one_source_is_enough(tmp_path):
    (tmp_path / "manifest.csv").write_text("split,status,match_id,map_id\ntrain,ok,1,1-a\n")
    assert read_manifests(tmp_path).height == 1
