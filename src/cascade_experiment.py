import hashlib
import json
import math
import pickle
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .calculations import ALPHA, DELTA, EVENTS, GROUP, TOTAL, cdf, cutoff
from .synthetic_data import NAMES, records

INPUTS = Path(__file__).resolve().parents[1] / "inputs"


def require(condition, reason):
    if not condition:
        raise AssertionError(reason)


def unpack(archive, folder):
    manifest = json.loads((INPUTS / "modules.json").read_text(encoding="utf-8"))
    with ZipFile(archive) as source:
        roots = {n.split("/")[0] for n in source.namelist() if n.endswith("/trainers/calibration.py")}

        require(len(roots) == 1, "Expected one CascadeKG project root")
        root = roots.pop()

        for name, digest in manifest.items():
            dest = (folder / name).resolve()
            require(dest.is_relative_to(folder), name)
            data = source.read(f"{root}/{name}")
            require(hashlib.sha256(data).hexdigest() == digest, f"Wrong version: {name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            (dest.parent / "__init__.py").touch()


def fixture(folder):
    import torch
    from torch_geometric.nn import GAE
    from models.RGCNEncoder import TextConditionedRGCNEncoder
    from models.DistMultDecoder import DistMultDecoder
    from data.CascadeDataset import CascadeDataset
    from trainers.calibration import Calibrator

    class FixedText:
        def encode(self, text, convert_to_tensor=True):
            return torch.zeros(384)

    model = GAE(TextConditionedRGCNEncoder(384, 1, 384), DistMultDecoder(1, 384))

    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        for layer in model.encoder.rgcn.convs:
            layer.root.copy_(torch.eye(384))
        model.decoder.rel_emb[0, :8] = torch.linspace(1., 1.7, 8)
        model.decoder.rel_emb[0, 8] = .5

    mapping = {name: i for i, name in enumerate(NAMES)}
    mapping.update({f"other{i}": i + 8 for i in range(18)})

    names = {v: k for k, v in mapping.items()}
    emb = torch.zeros(26, 384)

    for i in range(8):
        emb[[i, (i + 1) % 8], i] = 1

    emb[[0, 4], 8] = 1
    src, vec = folder / "data.json", folder / "emb.pkl"
    src.write_text(json.dumps(records()), encoding="utf-8")
    vec.write_bytes(pickle.dumps(emb.numpy()))
    data = CascadeDataset(src, vec, mapping, {"r": 0}, num_hops=2)

    return Calibrator(
        data, model.eval(),
        "cpu",
        FixedText(),
        "text_conditioned",
        1,
        names,
        {
            0: "r"
        },
        error_rate=ALPHA,
        delta=DELTA
    )


def evaluate(cal):
    settings = dict(alpha1=0.3, alpha2=0.3, use_percentage=True)
    outcomes, decisions = [], []
    for misses in range(GROUP + 1):
        sample = cal.cal_dataset[misses][0]
        result = cal._forward_cascade_prediction(
            **sample,
            **settings,
            id2ent=cal.id2ent,
            id2rel=cal.id2rel
        )

        require(result["n"] == GROUP, "Unexpected denominator")
        require(result["size2"] == 0, "Unexpected second hop")
        recall = float(result["recall"])
        require(math.isclose(recall, (GROUP - misses) / (GROUP + 1e-8),
                             rel_tol=0, abs_tol=1e-12), f"Unexpected recall: {misses}")
        outcomes.append({
            "target_misses": misses,
            "counted": result["n"],
            "found": round(recall * GROUP),
            "recall": recall,
        })

    last = cutoff(TOTAL, ALPHA, DELTA) // GROUP
    for failures in (last, last + 1):
        samples = (
                [cal.cal_dataset[GROUP]] * failures
                   + [cal.cal_dataset[0]] * (EVENTS - failures)
        )
        n, _, loss, *_ = cal._evaluate_alpha_combo_on_dataset(samples, "cpu", **settings)
        k = math.floor(n * loss)
        p = cdf(n, k, ALPHA)
        require(n == TOTAL and k == GROUP * failures, "Unexpected totals")
        accepted = p <= DELTA
        require(accepted == (failures == last), "Unexpected decision")

        decisions.append({
            "failed_events": failures,
            "counted": n,
            "misses": k,
            "p_value": p,
            "accepted": accepted,
        })

    return outcomes, decisions


def run(archive):
    import torch

    torch.manual_seed(19)
    torch.set_num_threads(1)

    with TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve()
        unpack(archive, folder)
        sys.path.insert(0, str(folder))
        try:
            return evaluate(fixture(folder))
        finally:
            sys.path.pop(0)
