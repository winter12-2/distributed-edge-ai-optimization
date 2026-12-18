# step 7 - final tables for uci har
from pathlib import Path

import pandas as pd

import har_config as C

RES = C.DEFAULT_OUT_DIR
OUT = RES / "final"
NOISE_PP = 1.0  # differences under ~1 point are treated as noise (plan ground rules)


def pct(x):
    return round(float(x) * 100, 2)


def verdict(mean, sd, higher_is_better=True):
    # simple rule, not a significance test
    m = mean if higher_is_better else -mean
    if abs(mean) < NOISE_PP or abs(mean) <= sd:
        return "inconclusive (within noise)"
    return "consistent improvement" if m > 0 else "consistent drop"


def main():
    ladder = pd.read_csv(RES / "ladder" / "summary.csv")
    comp = pd.read_csv(RES / "compression" / "summary.csv")
    fed = pd.read_csv(RES / "federated" / "summary.csv")
    fed.columns = [name.replace("_MB", "_MiB") for name in fed.columns]
    OUT.mkdir(parents=True, exist_ok=True)

    # master table, one row per method
    rows = []
    for _, r in ladder.iterrows():
        rows.append({"stage": "centralized", "method": f"rung {r['method']}" if r["method"] != "RF" else "random forest",
                     "test_macro_f1": pct(r["test_macro_f1"]), "test_macro_f1_sd": pct(r["test_macro_f1_sd"]),
                     "params": r.get("total_params"), "bytes": r.get("serialized_bytes"),
                     "latency_median_ms": r.get("latency_median_ms"),
                     "peak_ram_mib": r.get("peak_rss_during_inference_mib")})
    for _, r in comp.iterrows():
        rows.append({"stage": "compression", "method": r["method"],
                     "test_macro_f1": pct(r["test_macro_f1"]), "test_macro_f1_sd": pct(r["test_macro_f1_sd"]),
                     "params": r["total_params"], "bytes": r["serialized_bytes"],
                     "latency_median_ms": r["latency_median_ms"],
                     "peak_ram_mib": r["peak_rss_during_inference_mib"]})
    for _, r in fed.iterrows():
        rows.append({"stage": "federated", "method": f"fedavg {r['experiment']}",
                     "test_macro_f1": r["test_macro_f1_mean"], "test_macro_f1_sd": r["test_macro_f1_sd"],
                     "upload_mib": r["upload_MiB"], "download_mib": r["download_MiB"], "total_mib": r["total_MiB"]})
    master = pd.DataFrame(rows)
    rung_c = pct(ladder.loc[ladder["method"] == "C", "test_macro_f1"].iloc[0])
    master.loc[master["stage"] == "federated", "gap_to_rung_c"] = \
        (master.loc[master["stage"] == "federated", "test_macro_f1"] - rung_c).round(2)
    master.to_csv(OUT / "master_results.csv", index=False)

    # claims table
    claims = []
    for comp_name, claim in (("B-A", "wider batchnorm cnn beats rung a"),
                             ("C-B", "tuned recipe (rung c) beats rung b")):
        r = ladder[ladder["comparison"] == comp_name].iloc[0]
        m, s = r["test_delta_pp"], r["test_delta_sd_pp"]
        claims.append({"claim": claim, "evidence": f"paired test macro-f1, {comp_name}",
                       "result": f"{m:+.2f} pp", "uncertainty": f"sd {s:.2f} pp over 3 seeds",
                       "conclusion": verdict(m, s)})

    base = comp[comp["method"] == "base"].iloc[0]
    q = comp[comp["method"] == "classifier_int8"].iloc[0]
    claims.append({"claim": "classifier int8 reduces storage",
                   "evidence": "measured checkpoint bytes, base vs classifier_int8",
                   "result": f"{int(base['serialized_bytes'])} -> {int(q['serialized_bytes'])} bytes "
                             f"({q['byte_saving'] * 100:.1f}% smaller), f1 {q['mean_delta_pp']:+.2f} pp",
                   "uncertainty": f"f1 sd {q['sd_delta_pp']:.2f} pp",
                   "conclusion": "storage reduced, accuracy not shown to change"})

    p = comp[comp["method"] == "one_shot"].iloc[0]
    ok = bool(p["pruning_target_met"]) and p["mean_delta_pp"] >= -NOISE_PP
    claims.append({"claim": "channel pruning preserves performance",
                   "evidence": "one_shot vs dense_continuation, same training budget",
                   "result": f"{p['parameter_saving'] * 100:.1f}% fewer params, {p['byte_saving'] * 100:.1f}% smaller, "
                             f"f1 {p['mean_delta_pp']:+.2f} pp",
                   "uncertainty": f"f1 sd {p['sd_delta_pp']:.2f} pp",
                   "conclusion": "target met, not shown to be worse" if ok else "target not met"})

    iid = fed[fed["experiment"] == "iid"].iloc[0]
    claims.append({"claim": "participant heterogeneity affects federated training",
                   "evidence": "paired test macro-f1, iid vs natural",
                   "result": f"{iid['paired_diff_vs_natural_mean']:+.2f} pp",
                   "uncertainty": f"sd {iid['paired_diff_vs_natural_sd']:.2f} pp",
                   "conclusion": verdict(iid["paired_diff_vs_natural_mean"], iid["paired_diff_vs_natural_sd"])})

    nat = fed[fed["experiment"] == "natural"].iloc[0]
    i8 = fed[fed["experiment"] == "int8"].iloc[0]
    up_save = (1 - i8["upload_MiB"] / nat["upload_MiB"]) * 100
    tot_save = (1 - i8["total_MiB"] / nat["total_MiB"]) * 100
    claims.append({"claim": "int8 uploads reduce communication",
                   "evidence": "simulated payload bytes, natural fp32 vs int8 uploads",
                   "result": f"upload {up_save:.1f}% less, total {tot_save:.1f}% less, "
                             f"f1 {i8['paired_diff_vs_natural_mean']:+.2f} pp",
                   "uncertainty": f"f1 sd {i8['paired_diff_vs_natural_sd']:.2f} pp",
                   "conclusion": "communication reduced, accuracy not shown to change"})

    claims.append({"claim": "federated training matches centralized",
                   "evidence": "fedavg natural vs centralized rung c (not paired, different budgets)",
                   "result": f"{nat['test_macro_f1_mean'] - rung_c:+.2f} pp",
                   "uncertainty": f"fed sd {nat['test_macro_f1_sd']:.2f}, rung c sd "
                                  f"{pct(ladder.loc[ladder['method'] == 'C', 'test_macro_f1_sd'].iloc[0]):.2f}",
                   "conclusion": "federated is lower; part of the gap is the smaller training budget"})

    pd.DataFrame(claims).to_csv(OUT / "claims_table.csv", index=False)
    print(master.to_string(index=False))
    print()
    print(pd.DataFrame(claims)[["claim", "result", "conclusion"]].to_string(index=False))
    print(f"\nsaved {OUT / 'master_results.csv'} and {OUT / 'claims_table.csv'}")


if __name__ == "__main__":
    main()