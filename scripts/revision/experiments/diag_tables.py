"""Export per-weight summaries with one record for the shared initial condition."""
import argparse
import csv
import d2 as d
import run_diag as diag
import run_timing as timing


def export(full, budget):
    base = d.HERE / ("diag" if full else "pilot_diag")
    root = base.with_name(base.name+"_budget") if budget else base
    cases = diag.cases(full)
    fingerprint = d.read(root/"manifest.json")["fingerprint"]
    ref_id = d.read(base/"manifest.json")["fingerprint"]
    if budget:
        settings = d.read(root/"manifest.json")["payload"]["settings"]
        if settings["parent"] != ref_id or settings["timing_sha256"] != d.sha(timing.PATH.read_bytes()):
            raise ValueError("Calibration or reference changed")
    rows = []
    if len(list((root/"runs").glob("*.json"))) != len(cases):
        raise ValueError("Unexpected case count")
    for case in cases:
        draw, init, k, path, step = case
        name = diag.key(case)
        if not (diag.done(base, ref_id, case, full, False) and diag.done(root, fingerprint, case, full, budget)):
            raise ValueError(name)
        r = d.read(root/"runs"/(name+".json"))
        base_record = d.read(base/"runs"/(name+".json"))
        ref = base_record["reference"]
        if base_record["weight_sha256"] != r["weight_sha256"]:
            raise ValueError(name)
        for tag, item in r["methods"].items():
            raw = item["raw"]
            invalid = sum(bool(a.get("missing")) for a in raw)
            samples = [a["samples"] for a in raw] if budget else [item.get("batch_size")]
            row = dict(draw=draw, init=init, panel=k, trajectory=path if step else "shared",
                       step=step, method=tag, weight_sha256=r["weight_sha256"],
                       ref_n=ref["n"], ref_blocks=ref["blocks"], ref_loss=ref["loss"],
                       ref_loss_se=ref["loss_se"], ref_gnorm=ref["gnorm"], ref_g_se_l2=ref["g_se_l2"],
                       window_ns=r.get("window_ns"), attempts=len(raw), missing=invalid,
                       samples_min=min(samples), samples_max=max(samples))
            for metric, summary in item["summary"].items():
                for stat, value in summary.items():
                    row[metric+"_"+stat] = value
            rows.append(row)
    path = root/"diagnostics.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path, len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--full", action="store_true")
    g.add_argument("--pilot", action="store_true")
    p.add_argument("--budget", action="store_true")
    a = p.parse_args()
    export(a.full, a.budget)
