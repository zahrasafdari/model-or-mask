"""Stage 3 helpers: identity-disjoint subsets with held-out gate identities, identity-cluster bootstrap,
Monte Carlo SE of paired differences, freeze verification."""
import json

import numpy as np
import pytest

from src import inpaint_stage3 as s3

CFG = {"n_train": 300, "n_fit": 80, "n_val": 100, "n_test": 100, "gate_identity_frac": 0.2,
       "streams": {"subset_identity": 9900, "subset_expert": 9910, "subset_gate": 9920, "subset_val": 9930,
                   "subset_test": 9940}}


def _identities(n_people=200, per=6, seed=0):
    return np.repeat(np.arange(n_people), per)[np.random.default_rng(seed).permutation(n_people * per)]


def test_subsets_identity_disjoint_sizes_deterministic():
    ids = _identities()
    sub, split = s3.subsets(ids, 1, CFG)
    assert {k: len(v) for k, v in sub.items()} == {"expert_train": 300, "gate_fit": 80, "val": 100, "test": 100}
    sets = {k: set(ids[v]) for k, v in sub.items()}
    for a in sets:
        for b in sets:
            if a < b:
                assert not sets[a] & sets[b]
    # gate identities are train identities, and none of them is used by the experts
    assert sets["gate_fit"] <= set(ids[split["train"]])
    assert np.isin(sub["expert_train"], split["train"]).all() and np.isin(sub["test"], split["test"]).all()
    sub2, _ = s3.subsets(ids, 1, CFG)
    assert all((sub[k] == sub2[k]).all() for k in sub)
    sub3, _ = s3.subsets(ids, 2, CFG)
    assert not (sub["test"] == sub3["test"]).all()


def test_subsets_refuse_too_small_pool():
    with pytest.raises(AssertionError):
        s3.subsets(_identities(), 1, {**CFG, "n_fit": 10_000})


def test_cluster_bootstrap_basic_and_wider_under_clustering():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(300), 4)
    # constant differences: degenerate interval
    c = s3.cluster_bootstrap(np.full(1200, 0.3), clusters, 500, 1)
    assert abs(c["lo"] - 0.3) < 1e-12 and abs(c["hi"] - 0.3) < 1e-12
    # strongly clustered differences: identity bootstrap is wider than treating images as independent
    d = np.repeat(rng.normal(0, 1, 300), 4) + rng.normal(0, 0.1, 1200)
    by_id = s3.cluster_bootstrap(d, clusters, 2000, 2)
    by_img = s3.cluster_bootstrap(d, np.arange(1200), 2000, 2)
    assert (by_id["hi"] - by_id["lo"]) > 1.6 * (by_img["hi"] - by_img["lo"])
    assert by_id["lo"] < d.mean() < by_id["hi"] and by_id["n_clusters"] == 300
    # interval width matches the analytic cluster SE
    se = np.repeat(d.reshape(300, 4).mean(1), 1).std(ddof=1) / np.sqrt(300)
    assert abs(by_id["boot_sd"] / se - 1) < 0.1
    r = s3.cluster_bootstrap_ratio(d + 5, np.full(1200, 5.0), clusters, 500, 3)
    assert r["lo"] < r["ratio"] < r["hi"]


def test_mc_se_of_mean_diff():
    rng = np.random.default_rng(1)
    n, sd = 4000, 0.2
    truth = rng.normal(0, 1, n)
    d, d_rep = truth + rng.normal(0, sd, n), truth + rng.normal(0, sd, n)
    assert abs(s3.mc_se_of_mean_diff(d, d_rep) / (sd / np.sqrt(n)) - 1) < 0.05


def test_verify_frozen_detects_changes(tmp_path):
    rel = "configs/inpainting_full.yaml"
    good = {"files": {f: s3.sha(s3.ROOT / f) for f in s3.frozen_file_list(rel)}, "data": s3.data_fingerprint()}
    p = tmp_path / "f.json"
    p.write_text(json.dumps(good))
    s3.verify_frozen(p, rel)
    bad = json.loads(json.dumps(good))
    bad["files"]["src/patch_gates.py"] = "0" * 64
    p.write_text(json.dumps(bad))
    with pytest.raises(AssertionError, match="changed after freezing"):
        s3.verify_frozen(p, rel)
    missing = json.loads(json.dumps(good))
    missing["files"].pop("src/patch_gates.py")
    p.write_text(json.dumps(missing))
    with pytest.raises(AssertionError, match="set of frozen files"):
        s3.verify_frozen(p, rel)
    data = json.loads(json.dumps(good))
    data["data"]["images_npy_sha256"] = "x"
    p.write_text(json.dumps(data))
    with pytest.raises(AssertionError, match="data changed"):
        s3.verify_frozen(p, rel)


def test_amendment_chain_and_selection_acceptance(tmp_path):
    orig = tmp_path / "orig.frozen.json"
    orig.write_text(json.dumps({"files": {}, "note": "original"}))
    h0 = s3.sha(orig)
    am1 = tmp_path / "am1.frozen.json"
    am1.write_text(json.dumps({"files": {}, "amends": {"path": str(orig), "sha256": h0, "affected_seeds": [3]}}))
    h1 = s3.sha(am1)
    chain = s3.freeze_chain(am1)
    assert [c[1] for c in chain] == [h1, h0] and chain[0][2] == [3] and chain[1][2] is None
    # made under the current freeze: always accepted; under the original: only if not affected
    assert s3.selection_accepted(am1, 3, h1) and s3.selection_accepted(am1, 1, h1)
    assert s3.selection_accepted(am1, 1, h0) and s3.selection_accepted(am1, 2, h0)
    assert not s3.selection_accepted(am1, 3, h0)
    assert not s3.selection_accepted(am1, 1, "f" * 64)
    assert s3.selection_accepted(orig, 3, h0) and not s3.selection_accepted(orig, 3, h1)
    # a second amendment affecting seed 1 revokes seed 1's original selection too
    am2 = tmp_path / "am2.frozen.json"
    am2.write_text(json.dumps({"files": {}, "amends": {"path": str(am1), "sha256": h1, "affected_seeds": [1]}}))
    assert not s3.selection_accepted(am2, 1, h0) and not s3.selection_accepted(am2, 1, h1)
    assert s3.selection_accepted(am2, 2, h0) and s3.selection_accepted(am2, 3, h1) and not s3.selection_accepted(am2, 3, h0)
    # tampering with an earlier freeze file breaks the chain
    orig.write_text(json.dumps({"files": {}, "note": "edited"}))
    with pytest.raises(AssertionError, match="amendment chain broken"):
        s3.freeze_chain(am1)
