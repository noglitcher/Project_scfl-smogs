"""
SCFL-SMOGS Final — main.py

KEY FIX: Pre-train ONCE at start of main(), save weights to cache.
Every experiment loads from cache → identical starting point → fair comparison.

Usage:
  python main.py --quick             # 5 rounds, smoke test
  python main.py --attack backdoor   # single attack, 20 rounds (~30 min)
  python main.py                     # full run (~2 hours)
"""
import sys, os, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch, numpy as np, pandas as pd
import warnings; warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float32)
torch.manual_seed(42); np.random.seed(42)

from config import (N_CLIENTS, N_ROUNDS, N_ATTACKERS, ATTACK_TYPES,
                    DIRICHLET_ALPHA, EDR_VALUES, CLASS_NAMES, RESULTS_DIR,
                    DEVICE, SHAPLEY_TAU, N_CLASSES)
from data.dataset_loader   import load_ptbxl, dirichlet_partition
from models.cnn_1d         import ECG_CNN1D, accuracy, per_class_accuracy
from federated.client_node import ClientNode
from federated.server      import FederatedServer
from security.gatekeeper   import LOOShapleyGatekeeper, multi_krum, tau_sweep
from security.smogs_scrub  import SMOGSScrubber, fedEraser, retrain
from evaluation.metrics    import report, mta, bsr, asr, measure_smogs_efficacy
from visualization.visualizer import (fig_convergence, fig_mta, fig_bsr_asr,
    fig_latency, fig_shapley, fig_noniid, fig_cm, fig_tau, fig_per_class)

os.makedirs(os.path.join(RESULTS_DIR, "tables"),  exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, "figures"), exist_ok=True)

# Cache path — pre-trained weights saved here once, reused by all experiments
PRETRAIN_CACHE = os.path.join(RESULTS_DIR, "pretrained_global.pt")


# ─────────────────────────────────────────────────────────────────
def run(data, client_data, attack_type, method, n_rounds,
        pretrain_cache_path=None):
    att_ids = list(range(N_ATTACKERS))
    clients = [
        ClientNode(i, *client_data[i],
                   attacker=(i in att_ids),
                   attack_type=attack_type,
                   device=DEVICE)
        for i in range(N_CLIENTS)
    ]

    gk = None
    if method in ("gatekeeper", "scfl_smogs"):
        gk = LOOShapleyGatekeeper(
            data["X_val"], data["y_val"],
            tau=SHAPLEY_TAU, device=DEVICE)

    srv    = FederatedServer(data["X_val"], data["y_val"], gk, DEVICE)
    use_gk = method in ("gatekeeper", "scfl_smogs")
    phi_all = {}
    bn      = 1.0

    # Load identical pre-trained weights (all experiments start from same point)
    srv.pretrain(load_path=pretrain_cache_path,
                 save_path=None)   # already saved — just load

    for rnd in range(1, n_rounds + 1):
        gf  = srv.flat()
        ups = [c.train(gf, bn) for c in clients]

        if rnd == 1:
            norms = [u["delta"].norm().item()
                     for u in ups if not u["attacker"] and u["n"] > 0]
            bn = float(np.mean(norms)) if norms else 1.0

        if method == "krum":
            ups = multi_krum(ups, N_ATTACKERS)

        phi, q = srv.aggregate(ups, rnd, use_gk=use_gk)
        phi_all.update(phi)

        # Progress every 5 rounds (always, no --verbose needed)
        if rnd % 5 == 0 or rnd == 1 or rnd == n_rounds:
            log     = srv.logs[-1] if srv.logs else {}
            vacc    = log.get("val_acc", 0)
            n_q     = log.get("n_quarantined", 0)
            gk_mark = "[GK]" if log.get("gk_ran") else "    "
            benign  = [u["cls_acc"] for u in ups
                       if not u["attacker"] and u["n"] > 0]
            if benign:
                avg = np.mean(benign, axis=0)
                cls_str = "  ".join(
                    f"{CLASS_NAMES[c]}={avg[c]:.3f}" for c in range(N_CLASSES))
            else:
                cls_str = ""
            print(f"    {gk_mark} r{rnd:02d}  val={vacc:.4f}"
                  f"  q={n_q}  |  {cls_str}")

    # Phase III: SM-OGS
    efficacy = {}
    if method == "scfl_smogs" and srv.quarantine_store:
        scrubber = SMOGSScrubber(data["X_val"], data["y_val"], DEVICE)
        srv.model, efficacy = measure_smogs_efficacy(
            scrubber, srv.model,
            srv.quarantine_store, phi_all,
            data["X_test"], data["y_test"],
            attack_type, DEVICE)
        print(f"    [SM-OGS] lat={efficacy['latency_ms']:.1f}ms  "
              f"BSR: {efficacy['BSR_before']:.4f}→{efficacy['BSR_after']:.4f}  "
              f"ASR: {efficacy['ASR_before']:.4f}→{efficacy['ASR_after']:.4f}  "
              f"MTA: {efficacy['MTA_before']:.4f}→{efficacy['MTA_after']:.4f}")

    m = report(srv.model, data["X_test"], data["y_test"],
               attack_type=attack_type, device=DEVICE, verbose=False)
    m["efficacy"] = efficacy
    return srv.logs, m, srv.quarantine_store, phi_all, srv.model


# ─────────────────────────────────────────────────────────────────
def main(args):
    n_rounds = args.rounds
    attacks  = [args.attack] if args.attack else ATTACK_TYPES
    methods  = {
        "FedAvg_NoDefense":  "no_defense",
        "FedAvg_Krum":       "krum",
        "FedAvg_Gatekeeper": "gatekeeper",
        "SCFL-SMOGS":        "scfl_smogs",
    }

    print("=" * 68)
    print("  SCFL-SMOGS Final  |  PTB-XL 5-class")
    print(f"  Device={DEVICE.upper()}  α={DIRICHLET_ALPHA}  Rounds={n_rounds}")
    print("=" * 68)

    # ── Load data ─────────────────────────────────────────────────
    print("\n[1/6] Loading PTB-XL dataset...")
    data = load_ptbxl()
    cd   = dirichlet_partition(
        data["X_train"], data["y_train"],
        N_CLIENTS, DIRICHLET_ALPHA)

    # ── Pre-train ONCE — save to cache ────────────────────────────
    print("\n[PRE-TRAIN] Running once — all experiments will reuse these weights")
    srv0 = FederatedServer(data["X_val"], data["y_val"], device=DEVICE)
    if os.path.exists(PRETRAIN_CACHE):
        print(f"  Cache found: {PRETRAIN_CACHE}")
        pretrain_vacc = srv0.pretrain(load_path=PRETRAIN_CACHE)
    else:
        pretrain_vacc = srv0.pretrain(save_path=PRETRAIN_CACHE)
    print(f"  All experiments start at val_acc = {pretrain_vacc:.4f}")

    # Show what a pre-trained model knows
    print("\n  Pre-trained model per-class accuracy:")
    cls_pretrain = per_class_accuracy(
        srv0.model, data["X_test"], data["y_test"],
        n_classes=N_CLASSES, device=DEVICE)
    for c, cn in enumerate(CLASS_NAMES):
        print(f"    {cn}: {cls_pretrain[c]:.4f}", end="  ")
    print()
    del srv0   # free memory

    # ── Main grid ─────────────────────────────────────────────────
    print(f"\n[2/6] Grid: {len(attacks)} attacks × "
          f"{len(methods)} methods × {n_rounds} rounds")

    table        = []
    logs_all     = {a: {} for a in attacks}
    phi_hist     = {}
    att_map      = {i: (i < N_ATTACKERS) for i in range(N_CLIENTS)}
    ba_all       = {}

    for atk in attacks:
        print(f"\n  ── {atk.upper()} ──")
        for dname, mkey in methods.items():
            print(f"  {dname}")
            t0 = time.perf_counter()
            lg, m, _, phi, final_model = run(
                data, cd, atk, mkey, n_rounds,
                pretrain_cache_path=PRETRAIN_CACHE)
            el = time.perf_counter() - t0

            logs_all[atk][dname] = lg
            b   = m["bsr"]; a = m["asr"]
            eff = m.get("efficacy", {})
            thr = (f"BSR={b:.4f}" if b is not None else
                   f"ASR={a:.4f}" if a is not None else "")
            print(f"  → MTA={m['mta']:.4f}  F1={m['f1_macro']:.4f}"
                  f"  {thr:14s}  [{el:.0f}s]")

            table.append({
                "attack": atk, "method": dname,
                "mta": round(m["mta"], 4),
                "f1":  round(m["f1_macro"], 4),
                "bsr": round(b, 4) if b is not None else None,
                "asr": round(a, 4) if a is not None else None,
            })
            if mkey == "gatekeeper" and phi:
                phi_hist[atk] = {"scores": phi, "is_att": att_map}
            if mkey == "scfl_smogs" and eff:
                ba_all[atk] = eff

    # ── Latency ───────────────────────────────────────────────────
    print("\n[3/6] Latency benchmark...")
    base2 = ECG_CNN1D(N_CLASSES).to(DEVICE)
    sc    = SMOGSScrubber(data["X_val"], data["y_val"], DEVICE)
    lat   = {"edr": EDR_VALUES,
             "SM-OGS": [], "FedEraser": [], "Retrain": []}
    for edr in EDR_VALUES:
        np_ = base2.n_params()
        fake = [{"cid": i, "delta": torch.randn(np_) * edr}
                for i in range(N_ATTACKERS)]
        _, ls, _ = sc.scrub(base2, fake,
                            {i: -0.05 for i in range(N_ATTACKERS)})
        lf = fedEraser(base2, data["X_train"], data["y_train"],
                       edr=edr, epochs=3, device=DEVICE)
        lr = retrain(data["X_train"], data["y_train"],
                     n_rounds=max(3, int(n_rounds * edr)), device=DEVICE)
        lat["SM-OGS"].append(ls)
        lat["FedEraser"].append(lf)
        lat["Retrain"].append(lr)
        print(f"  EDR={edr}  SM-OGS={ls:.1f}ms  "
              f"FedEraser={lf:.1f}ms  Retrain={lr:.1f}ms")

    # ── Non-IID sensitivity ────────────────────────────────────────
    print("\n[4/6] Non-IID sensitivity (α sweep)...")
    nid = {"SCFL-SMOGS":       {"alpha": [], "mta": []},
           "FedAvg_NoDefense": {"alpha": [], "mta": []}}
    for alpha in [0.1, 0.3, 0.5, 1.0, 5.0]:
        c2 = dirichlet_partition(
            data["X_train"], data["y_train"], N_CLIENTS, alpha)
        for dn, mk in [("SCFL-SMOGS", "scfl_smogs"),
                        ("FedAvg_NoDefense", "no_defense")]:
            _, m, _, _, _ = run(data, c2, "backdoor", mk, n_rounds,
                                pretrain_cache_path=PRETRAIN_CACHE)
            nid[dn]["alpha"].append(alpha)
            nid[dn]["mta"].append(m["mta"])
            print(f"  α={alpha}  {dn:22s}  MTA={m['mta']:.4f}")

    # ── τ sweep ───────────────────────────────────────────────────
    print("\n[5/6] τ sweep...")
    srv_tau = FederatedServer(data["X_val"], data["y_val"], device=DEVICE)
    srv_tau.pretrain(load_path=PRETRAIN_CACHE)
    gf0 = srv_tau.flat()
    tmp = [ClientNode(i, *cd[i], attacker=(i < N_ATTACKERS),
                       attack_type="backdoor", device=DEVICE)
           for i in range(N_CLIENTS)]
    ups0 = [c.train(gf0) for c in tmp]
    tau_res = tau_sweep(gf0, ups0,
                         data["X_val"], data["y_val"], DEVICE)
    for tau, r in tau_res.items():
        print(f"  τ={tau:.3f}  q={r['n_quarantined']}"
              f"  t={r['n_trusted']}")

    # ── Final model ───────────────────────────────────────────────
    print("\n[6/6] Final model per-class + figures...")
    _, _, _, _, best = run(data, cd, "backdoor", "scfl_smogs", n_rounds,
                            pretrain_cache_path=PRETRAIN_CACHE)
    cls_final = per_class_accuracy(
        best, data["X_test"], data["y_test"],
        n_classes=N_CLASSES, device=DEVICE)
    print("  SCFL-SMOGS per-class accuracy (post-scrubbing):")
    for c, cn in enumerate(CLASS_NAMES):
        print(f"    {cn}: {cls_final[c]:.4f}")
    m_cm = report(best, data["X_test"], data["y_test"],
                  "backdoor", DEVICE, False)

    # ── Save tables ───────────────────────────────────────────────
    df = pd.DataFrame(table)
    df.to_csv(f"{RESULTS_DIR}/tables/table1_results.csv", index=False)
    piv = df.pivot_table(
        index="method", columns="attack", values="mta").round(4)
    piv.to_csv(f"{RESULTS_DIR}/tables/table1_pivot.csv")
    print("\nTable 1 — MTA:"); print(piv.to_string())

    piv_f1 = df.pivot_table(
        index="method", columns="attack", values="f1").round(4)
    print("\nTable 1b — Macro-F1:"); print(piv_f1.to_string())

    lat_df = pd.DataFrame({
        "EDR": EDR_VALUES,
        "SM-OGS_ms":   lat["SM-OGS"],
        "FedEraser_ms":lat["FedEraser"],
        "Retrain_ms":  lat["Retrain"],
    })
    lat_df.to_csv(f"{RESULTS_DIR}/tables/table2_latency.csv", index=False)
    print("\nTable 2 — Latency:"); print(lat_df.round(1).to_string(index=False))

    if ba_all:
        eff_df = pd.DataFrame([{"attack": k, **v}
                                for k, v in ba_all.items()])
        eff_df.to_csv(
            f"{RESULTS_DIR}/tables/table3_efficacy.csv", index=False)
        print("\nTable 3 — SM-OGS Efficacy:")
        print(eff_df.round(4).to_string(index=False))

    # ── Save figures ───────────────────────────────────────────────
    fig_convergence(logs_all);       print("  [✓] fig1_convergence.pdf")
    fig_mta(table);                  print("  [✓] fig2_mta.pdf")
    if ba_all:
        fig_bsr_asr(ba_all);         print("  [✓] fig3_bsr_asr.pdf")
    fig_latency(lat);                print("  [✓] fig4_latency.pdf")
    if phi_hist:
        fig_shapley(phi_hist);       print("  [✓] fig5_shapley.pdf")
    fig_noniid(nid);                 print("  [✓] fig6_noniid.pdf")
    fig_cm(m_cm["cm"],
           title="SCFL-SMOGS: Post-Scrubbing Confusion Matrix\n"
                 "(Backdoor | PTB-XL 5-class)")
    print("  [✓] fig7_cm.pdf")
    fig_tau(tau_res);                print("  [✓] fig8_tau.pdf")
    fig_per_class({"SCFL-SMOGS": cls_final, "Pre-trained": cls_pretrain})
    print("  [✓] fig_cls_accuracy.pdf")

    print("\n" + "=" * 68)
    print(f"  COMPLETE → {RESULTS_DIR}")
    print("=" * 68)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--quick",  action="store_true",
                   help="5 rounds — smoke test")
    p.add_argument("--attack", choices=ATTACK_TYPES, default=None,
                   help="Single attack type")
    p.add_argument("--reset_cache", action="store_true",
                   help="Delete cached pretrained weights and retrain")
    args = p.parse_args()
    args.rounds = 5 if args.quick else N_ROUNDS

    if args.reset_cache and os.path.exists(
            os.path.join(RESULTS_DIR, "pretrained_global.pt")):
        os.remove(os.path.join(RESULTS_DIR, "pretrained_global.pt"))
        print("Cache cleared.")

    main(args)
