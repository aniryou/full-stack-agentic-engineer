"""The Pending-pod explainer: parsing, classification, and every fixture's verdict."""
import json

import pytest

from k8sgpu import pending

MSG = ("0/6 nodes are available: 1 node(s) didn't match Pod's node affinity/selector, "
       "1 node(s) had untolerated taint {node-role.kubernetes.io/control-plane: }, 4 Insufficient nvidia.com/gpu. "
       "preemption: 0/6 nodes are available: 2 Preemption is not helpful for scheduling, "
       "4 No preemption victims found for incoming pod.")


def test_parse_fit_error_handles_dots_in_resource_names():
    fe = pending.parse_fit_error(MSG)
    assert fe.total_nodes == 6
    assert fe.reasons["Insufficient nvidia.com/gpu"] == 4
    assert fe.reasons["node(s) had untolerated taint {node-role.kubernetes.io/control-plane: }"] == 1
    assert fe.preemption == {"Preemption is not helpful for scheduling": 2,
                             "No preemption victims found for incoming pod": 4}


def test_parse_prefilter_message():
    fe = pending.parse_fit_error("0/3 nodes are available: pod has unbound immediate PersistentVolumeClaims. "
                                 "preemption: 0/3 nodes are available: 3 Preemption is not helpful for scheduling.")
    assert fe.prefilter == "pod has unbound immediate PersistentVolumeClaims" and fe.reasons == {}


def test_classify_reason():
    assert pending.classify_reason("Insufficient nvidia.com/gpu")[0] == "insufficient-gpu"
    assert pending.classify_reason("node(s) had untolerated taint {nvidia.com/gpu: present}")[0] == "gpu-taint"
    assert pending.classify_reason("node(s) had untolerated taint {node-role.kubernetes.io/control-plane: }")[1] is False
    assert pending.classify_reason("cannot allocate all claims")[0] == "dra"
    assert pending.classify_reason("node(s) had volume node affinity conflict")[0] == "volume"


def test_fragmentation_is_enough_in_total_but_not_on_one_node():
    assert pending.is_fragmented([1, 1, 1, 1], 2) is True
    assert pending.is_fragmented([2, 0, 0, 0], 2) is False
    assert pending.is_fragmented({"a": 1}, 2) is False


@pytest.mark.parametrize("name", pending.fixture_names())
def test_every_fixture_gets_its_expected_verdict(name):
    fx = pending.load_fixture(name)
    assert "illustrative" in fx["source"]            # fixtures never pose as measured output
    d = pending.diagnose(fx)
    assert (d.gate, d.category) == (fx["expect"]["gate"], fx["expect"]["category"]), str(d)
    assert d.fixes, "every diagnosis names a fix"


def test_enough_fixtures_to_cover_each_gate():
    gates = {pending.load_fixture(n)["expect"]["gate"] for n in pending.fixture_names()}
    assert gates == {"kueue", "kube-scheduler", "cluster-autoscaler", "kubelet"}


class _FakeKubectl:
    """Answers the four reads diagnose_live makes, from the lws-group-gated fixture."""

    def __init__(self, fx):
        self.fx, self.asked = fx, []

    def run(self, *args, quiet=False, check=True):
        self.asked.append(args)
        if args[:2] == ("get", "pod"):
            return json.dumps(self.fx["pod"])
        if args[:2] == ("get", "workloads.kueue.x-k8s.io"):
            return json.dumps(self.fx["workload"]) if args[2] == self.fx["workload"]["metadata"]["name"] else ""
        return ""

    def get_json(self, what, *rest):
        return {"items": self.fx.get("events", []) if what == "events" else []}


def test_live_diagnosis_finds_the_workload_of_a_gated_lws_pod():
    # LWS / pod-group pods name their Workload with kueue.x-k8s.io/prebuilt-workload-name (an annotation
    # while WorkloadIdentifierAnnotations is on, the v0.19 default; a label otherwise) - not kueue.x-k8s.io/workload
    fx = pending.load_fixture("lws-group-gated")
    ann = fx["pod"]["metadata"]["annotations"]
    assert pending.WORKLOAD_ANNOTATION not in ann and pending.PREBUILT_WORKLOAD in ann
    k = _FakeKubectl(fx)
    d = pending.diagnose_live(fx["pod"]["metadata"]["name"], "team-b", kubectl=k)
    assert (d.gate, d.category) == ("kueue", "waiting-for-quota"), str(d)
    as_label = {"metadata": {"labels": {pending.PREBUILT_WORKLOAD: "wl-1"}}}
    assert pending.workload_name_of(as_label) == "wl-1"


def test_cli_labels_fixture_output(capsys):
    from k8sgpu.__main__ import main
    assert main(["pending", "--fixture", "gke-stockout"]) == 0
    first = capsys.readouterr().out.splitlines()[0]
    assert first.startswith("(fixture: ") and "sample output in the documented format (illustrative)" in first


def test_fixture_sources_are_not_nested():
    for name in pending.fixture_names():
        src = pending.load_fixture(name)["source"]
        assert src.count("in the documented format") == 1 and src.count("(illustrative)") == 1, name
        assert "simulated by k8sgpu.kindsim" in src or "written by hand" in src, name


def test_every_pending_command_in_the_docs_is_a_real_invocation(capsys):
    """Each `python3 -m k8sgpu pending ...` in this lab's Markdown parses, and the offline ones exit 0
    (a bare `pending` exits 2: it needs --list, --fixture, --live or a pod JSON file)."""
    import pathlib
    import re
    import shlex

    from k8sgpu.__main__ import main
    root = pathlib.Path(__file__).resolve().parents[1]
    cmds = [m.group(1) for md in root.rglob("*.md") if ".ipynb_checkpoints" not in md.parts
            for m in re.finditer(r"python3 -m k8sgpu (pending[^`\n#]*)", md.read_text(encoding="utf-8"))]
    assert len(cmds) >= 3
    for cmd in cmds:
        args = shlex.split(cmd)
        if "--live" in args:                                  # needs a cluster: check the shape only
            assert args.index("--live") + 1 < len(args) and "-n" in args, cmd
            continue
        assert main(args) == 0, cmd
    capsys.readouterr()


def test_live_with_an_empty_pod_name_says_so(capsys):
    from k8sgpu.__main__ import main
    assert main(["pending", "--live", "", "-n", "ml"]) == 2
    assert "--live got an empty pod name" in capsys.readouterr().err


# ---- Kubernetes 1.35+: TaintToleration's reason no longer names the taint -----------------------------
# kubernetes v1.38.0 pkg/scheduler/framework/plugins/tainttoleration/taint_toleration.go
UNNAMED = "node(s) had untolerated taint(s)"


def _pod(message, **spec):
    return {"metadata": {"name": "p"}, "spec": {"containers": [{"name": "c", "resources": {"limits": {"nvidia.com/gpu": 1}}}],
                                                **spec},
            "status": {"phase": "Pending", "conditions": [{"type": "PodScheduled", "status": "False",
                                                           "reason": "Unschedulable", "message": message}]}}


def _node(name, *taints, gpus=0, **spec):
    return {"metadata": {"name": name, "labels": {}}, "status": {"allocatable": {"nvidia.com/gpu": str(gpus)}},
            "spec": {"taints": [{"key": k, "value": v, "effect": e} for k, v, e in taints], **spec}}


CP_NODE = _node("cp", ("node-role.kubernetes.io/control-plane", "", "NoSchedule"))
GPU_TAINT = ("nvidia.com/gpu", "present", "NoSchedule")


def test_unnamed_taint_message_gets_the_same_verdict_as_the_1_34_form():
    old, new = (pending.load_fixture(n) for n in ("gpu-taint-not-tolerated", "gpu-taint-k8s-1-35"))
    assert "{nvidia.com/gpu: present}" not in json.dumps(new)
    a, b = pending.diagnose(old), pending.diagnose(new)
    assert (a.gate, a.category, a.headline, a.fixes) == (b.gate, b.category, b.headline, b.fixes)
    assert any(e.startswith("4 node(s): node(s) had untolerated taint {nvidia.com/gpu: present}") for e in b.evidence)
    assert any("control-plane nodes never run workloads" in e for e in b.evidence)


def test_unnamed_taint_without_node_objects_says_so():
    d = pending.diagnose({"pod": _pod(f"0/5 nodes are available: 5 {UNNAMED}.")})
    assert d.category == "other-taint" and "a taint, not named by this Kubernetes version" in d.headline
    assert pending.classify_reason(UNNAMED) == ("other-taint", True, "a taint, not named by this Kubernetes version")


def test_unnamed_control_plane_taint_is_still_ignored():
    # 1 control plane + 4 busy GPU nodes, and the pod tolerates the GPU taint
    pod = _pod(f"0/5 nodes are available: 1 {UNNAMED}, 4 Insufficient nvidia.com/gpu.",
               tolerations=[{"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}])
    nodes = [CP_NODE] + [_node(f"g{i}", GPU_TAINT, gpus=1) for i in range(4)]
    busy = [{"spec": {"nodeName": f"g{i}", "containers": pod["spec"]["containers"]}, "status": {"phase": "Running"}}
            for i in range(4)]
    d = pending.diagnose({"pod": pod, "nodes": nodes, "pods": busy})
    assert d.category == "insufficient-gpu", str(d)
    assert any("expected, ignore" in e for e in d.evidence)


@pytest.mark.parametrize("key,value,category", [
    ("cloud.google.com/gke-spot", "true", "spot-taint"),
    ("cloud.google.com/gke-queued", "true", "queued-taint"),
    ("node.kubernetes.io/not-ready", "", "node-not-ready"),
    ("example.com/team", "a", "other-taint"),
])
def test_unnamed_taint_is_classified_from_the_node_objects(key, value, category):
    pod = _pod(f"0/2 nodes are available: 2 {UNNAMED}.")
    nodes = [_node(f"n{i}", ("soft", "x", "PreferNoSchedule"), (key, value, "NoSchedule")) for i in range(2)]
    d = pending.diagnose({"pod": pod, "nodes": nodes})
    assert d.category == category, str(d)
    assert "not named" not in str(d)


def test_name_the_taints_skips_cordoned_nodes_and_never_over_explains():
    pod = _pod("")
    cordoned = _node("c", GPU_TAINT, unschedulable=True)            # NodeUnschedulable rejects it first
    gpu = _node("g", GPU_TAINT)
    named = "node(s) had untolerated taint {nvidia.com/gpu: present}"
    assert pending.name_the_taints(1, pod, [cordoned, gpu]) == {named: 1}
    assert pending.name_the_taints(3, pod, [gpu]) == {named: 1, UNNAMED: 2}
    assert pending.name_the_taints(1, pod, [gpu, gpu]) == {UNNAMED: 1}   # objects from another moment
