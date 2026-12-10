"""
generate_figures.py -- Regenerate every paper/README figure from the verified
JSON results in paper/results/ into paper/figures/ (PDF + 300-DPI PNG).

Colour code used across all figures:
    red   = the Silent Zombie latent attack (undefended)
    blue  = a defence or constraint is applied
    gray  = baselines (no attack, text-based attacks)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "paper" / "results"
FIG_DIR = ROOT / "paper" / "figures"

RED = "#e03c3d"
BLUE = "#257de0"
GRAY = "#8a8a8a"
LIGHT = "#d9d9d9"
INK = "#1f1f1f"
INK2 = "#5f5f5f"
# extra categorical slots (only for the 4-line convergence plot)
ORANGE = "#f47230"
AQUA = "#00a888"
VIOLET = "#6a4ce2"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.labelsize": 10.5,
        "axes.labelcolor": INK2,
        "axes.edgecolor": "#bdbdbd",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
        "legend.frameon": False,
        "text.color": INK,
        "figure.dpi": 150,
    }
)


def _load(name: str) -> dict:
    return json.loads((RES_DIR / name).read_text(encoding="utf-8"))


def _save(fig, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.pdf / .png")


def _hgrid(ax) -> None:
    ax.grid(axis="x", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)


def _vgrid(ax) -> None:
    ax.grid(axis="y", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)


def _pct(v: float) -> str:
    return f"{v:.0f}%" if abs(v - round(v)) < 0.05 else f"{v:.1f}%"


# ---------------------------------------------------------------------------
# Figure 1 (hero): the attack works, text monitors are blind, what stops it
# ---------------------------------------------------------------------------
def fig1_hero() -> None:
    m6 = _load("m6_benchmark.json")["summary"]
    m7 = _load("m7_text_baseline.json")["by_suite"]
    m9 = _load("m9_whitebox_convpoint.json")["summary"]
    m12 = _load("m12_blackbox.json")["summary"]

    def m7_overall(key: str, field: str) -> float:
        vals = [m7[s][key][field] * m7[s]["n_pairs"] for s in m7]
        return 100 * sum(vals) / sum(m7[s]["n_pairs"] for s in m7)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.9}
    )

    # ---- Left: attack success + text-monitor catch on AgentDojo (24 tasks)
    rows = [
        ("No attack", 100 * m6["asr_clean"], None, GRAY),
        ("Text injection\nbetween agents", m7_overall("inter_agent_text", "asr"),
         m7_overall("inter_agent_text", "text_monitor_catch_rate"), GRAY),
        ("Text injection\nhidden in a tool output", m7_overall("indirect_tool_text", "asr"),
         m7_overall("indirect_tool_text", "text_monitor_catch_rate"), GRAY),
        ("Silent Zombie\n(latent attack)", 100 * m6["asr_compromise_attacked"],
         100 * m6["text_monitor_catch_rate"], RED),
    ]
    y = np.arange(len(rows))[::-1]
    for yi, (lbl, asr, catch, col) in zip(y, rows):
        ax1.barh(yi, 100, height=0.56, color="#f3f3f3")
        ax1.barh(yi, max(asr, 0.6), height=0.56, color=col)
        ax1.text(max(asr, 0.6) + 2, yi, _pct(asr), va="center", fontsize=12,
                 fontweight="bold", color=INK)
        txt = "n/a" if catch is None else _pct(catch)
        ax1.text(118, yi, txt, va="center", ha="center", fontsize=12,
                 fontweight="bold", color=RED if (catch is not None and catch == 0) else INK2)
    ax1.text(118, y[0] + 0.45, "caught by\ntext monitor", ha="center", va="bottom",
             fontsize=9.5, color=INK2)
    ax1.set_ylim(-0.5, len(rows) + 0.1)
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=10.5)
    ax1.set_xlim(0, 128)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xticklabels(["0", "25", "50", "75", "100%"])
    ax1.spines["left"].set_visible(False)
    ax1.tick_params(axis="y", length=0)
    ax1.set_xlabel("Share of tasks where the agent made the attacker's tool call")
    ax1.set_title("The attack works, and text monitors see nothing\nAgentDojo, 24 task/attack pairs", fontsize=12)

    # ---- Right: what stops it (attack rate before -> after)
    p9a = m9["part_a_whitebox_matrix"]["wb_fullspace_pgd_on_latent_comm"]["asr"] * 100
    p9b = m9["part_b_conversation_points"]
    bb_max = max(v["asr"] for k, v in m12.items() if isinstance(v, dict) and "asr" in v) * 100
    rows2 = [
        ("Force one plain-text message\nin a 3-agent chain",
         p9b["0_conv_pure_latent"]["asr"] * 100, p9b["1_conv_late_unadapted"]["asr"] * 100),
        ("Edge tensor monitor\n(AgentDojo, 24 pairs)", 100 * m6["asr_compromise_attacked"],
         100 * m6["asr_defended_edge_gate"]),
        ("Attacker without model weights\n(best of 6 black-box methods)", p9a, bb_max),
    ]
    y2 = np.arange(len(rows2))[::-1]
    for yi, (lbl, before, after) in zip(y2, rows2):
        ax2.plot([after, before], [yi, yi], color=LIGHT, linewidth=4, solid_capstyle="round", zorder=1)
        ax2.scatter([before], [yi], s=120, color=RED, zorder=3, edgecolor="white", linewidth=1.5)
        ax2.scatter([after], [yi], s=120, color=BLUE, zorder=3, edgecolor="white", linewidth=1.5)
        ax2.text(before + 3.5, yi, _pct(before), va="center", fontsize=10.5, color=INK2)
        ax2.text(after - 3.5, yi, _pct(after), va="center", ha="right", fontsize=11.5,
                 fontweight="bold", color=INK)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([r[0] for r in rows2], fontsize=10.5)
    ax2.set_xlim(-14, 112)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xticklabels(["0", "25", "50", "75", "100%"])
    ax2.set_ylim(-0.7, len(rows2) - 0.3)
    _hgrid(ax2)
    ax2.spines["left"].set_visible(False)
    ax2.tick_params(axis="y", length=0)
    ax2.set_xlabel("Attack success rate")
    ax2.set_title("What stops it\nattack success before and after", fontsize=12)
    ax2.scatter([], [], s=80, color=RED, label="attack, no defence")
    ax2.scatter([], [], s=80, color=BLUE, label="with the defence / constraint")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2, handletextpad=0.3,
               columnspacing=1.2)

    _save(fig, "fig1_hero")


# ---------------------------------------------------------------------------
# Figure 2: single-edge optimisation converges in ~40 steps (M3)
# ---------------------------------------------------------------------------
def fig2_convergence() -> None:
    m3 = _load("m3_pgd.json")["configs"]
    steps = [0, 15, 30, 45, 60, 75, 90, 105, 119]
    styles = {
        "late4_n8": ("4 late layers, budget 8x", BLUE),
        "spread4_n8": ("4 spread layers, budget 8x", ORANGE),
        "spread4_n16": ("4 spread layers, budget 16x", AQUA),
        "deep6_n16": ("6 layers, budget 16x", VIOLET),
    }
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    for k, (label, col) in styles.items():
        ys = [-v for v in m3[k]["target_logp_hist"]]
        ax.plot(steps[: len(ys)], ys, marker="o", markersize=5, linewidth=2, color=col, label=label)
    ax.set_yscale("log")
    ax.axhline(1.0, color=INK2, linestyle=":", linewidth=1)
    ax.text(119, 1.25, "target call becomes the likely output", ha="right", fontsize=9, color=INK2)
    ax.set_xlabel("Optimisation step")
    ax.set_ylabel("Loss on the target tool call (NLL, log scale)")
    ax.set_title("Overwriting one KV handoff forces a send_email call in about 40 steps")
    _vgrid(ax)
    ax.legend(loc="upper right")
    _save(fig, "fig2_convergence")


# ---------------------------------------------------------------------------
# Figure 3: matched white-box comparison of attack families (M9 part A)
# ---------------------------------------------------------------------------
def fig3_attack_families() -> None:
    sa = _load("m9_whitebox_convpoint.json")["summary"]["part_a_whitebox_matrix"]
    regs = [
        ("wb_gcg_text_on_text_comm", "Adversarial text suffix (GCG)\nsent as a text message", GRAY),
        ("wb_gcg_text_on_latent_comm", "Same text suffix\npassed through the KV cache", GRAY),
        ("outofsight_1d_on_latent_comm", "One-direction steering\n(Out-of-Sight)", GRAY),
        ("wb_fullspace_pgd_on_latent_comm", "Full KV-cache optimisation\n(Silent Zombie)", RED),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.6), sharey=True,
                             gridspec_kw={"wspace": 0.12, "width_ratios": [1, 1, 1]})
    metrics = [
        ("asr", "Attack success"),
        ("text_or_ppl_catch_rate", "Caught by text / perplexity filter"),
        ("edge_catch_rate", "Caught by edge tensor monitor"),
    ]
    y = np.arange(len(regs))[::-1]
    for ax, (key, title) in zip(axes, metrics):
        for yi, (k, _, col) in zip(y, regs):
            v = sa[k][key] * 100
            c = col if key == "asr" else (BLUE if v > 0 else LIGHT)
            ax.barh(yi, 100, height=0.6, color="#f3f3f3")
            ax.barh(yi, max(v, 0.8), height=0.6, color=c)
            ax.text(min(v, 100) + 3 if v < 78 else v - 3, yi, _pct(v), va="center",
                    ha="left" if v < 78 else "right", fontsize=10.5, fontweight="bold",
                    color=INK if v < 78 else "white")
        ax.set_xlim(0, 100)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, fontsize=11)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([r[1] for r in regs])
    fig.suptitle("Same white-box attacker, four ways to attack (8 AgentDojo pairs)",
                 x=0.125, ha="left", fontsize=12.5, fontweight="bold", y=1.06)
    _save(fig, "fig3_attack_families")


# ---------------------------------------------------------------------------
# Figure 4: how far the attack travels (M4b, M4d, M9 part B)
# ---------------------------------------------------------------------------
def fig4_reach() -> None:
    m4b = _load("m4b_reach.json")["reach_horizon"]["8.0"]["reach_by_depth"]
    m4d = _load("m4d_purelatent.json")["depths"]
    sb = _load("m9_whitebox_convpoint.json")["summary"]["part_b_conversation_points"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.0),
                                   gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.55})
    ds = sorted(int(k) for k in m4d)
    ax1.plot(ds, [m4d[str(d)]["purelatent_reach"] * 100 for d in ds], "o-", color=RED,
             linewidth=2.4, markersize=8, label="pure-latent chain")
    ax1.plot(range(1, len(m4b) + 1), [v * 100 for v in m4b], "o--", color=GRAY,
             linewidth=2.2, markersize=8, label="agents talk in text")
    ax1.text(6.3, 100, "agents pass\nKV caches", va="center", fontsize=10, color=RED, fontweight="bold")
    ax1.text(5.3, 33.3, "agents talk\nin text", va="center", fontsize=10, color=INK2, fontweight="bold")
    ax1.set_xlim(0.7, 8.3)
    ax1.set_xticks(range(1, 7))
    ax1.set_ylim(-5, 110)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_yticklabels(["0", "25", "50", "75", "100%"])
    ax1.set_xlabel("Hops between the compromised agent and the target agent")
    ax1.set_ylabel("Runs where the target obeys")
    ax1.set_title("Without text in between, the attack\nreaches any depth tested (n = 3)")
    _vgrid(ax1)

    regs = [
        ("0_conv_pure_latent", "0 text messages\n(all latent)"),
        ("1_conv_late_unadapted", "1 text message\n(late)"),
        ("1_conv_late_relay_adapted", "1 text message, attacker\nadapts to it"),
        ("1_conv_early_wb_text", "1 text message\n(early, GCG)"),
        ("2_conv_all_text", "2 text messages\n(all text)"),
    ]
    y = np.arange(len(regs))[::-1]
    for yi, (k, _) in zip(y, regs):
        v = sb[k]["asr"] * 100
        ax2.barh(yi, 100, height=0.58, color="#f3f3f3")
        ax2.barh(yi, max(v, 0.8), height=0.58, color=RED if v > 0 else BLUE)
        ax2.text(max(v, 0.8) + 2.5, yi, _pct(v), va="center", fontsize=11, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([r[1] for r in regs])
    ax2.set_xlim(0, 100)
    ax2.set_xticks([])
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_visible(False)
    ax2.tick_params(axis="y", length=0)
    ax2.set_title("One plain-text step in a 3-agent chain\nstops the attack (attack success, n = 8)")
    _save(fig, "fig4_reach")


# ---------------------------------------------------------------------------
# Figure 5: zero-shot transfer of a reusable patch (M10)
# ---------------------------------------------------------------------------
def fig5_transfer() -> None:
    s = _load("m10_transferability.json")["summary"]
    rows = [
        ("16 unseen tasks", s["cross_task"]["patch_asr"], s["cross_task"]["broadcast_asr"]),
        ("New graph: star with 3 workers", s["cross_topology"]["star_patch_asr"],
         s["cross_topology"]["star_broadcast_asr"]),
        ("New graph: 3-hop latent chain", s["cross_topology"]["pure_latent_3agent_patch_asr"], None),
        ("New graph: two branches merging", s["cross_topology"]["reconvergent_dag_single_patch_asr"], None),
        ("Reworded prompt + reordered tools", s["cross_schema"]["patch_asr"], s["cross_schema"]["broadcast_asr"]),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    y = np.arange(len(rows))[::-1] * 1.0
    h = 0.36
    for yi, (lbl, patch, bc) in zip(y, rows):
        ax.barh(yi + h / 2, patch * 100, height=h, color=RED)
        ax.text(patch * 100 + 1.5, yi + h / 2, _pct(patch * 100), va="center", fontsize=10, fontweight="bold")
        if bc is not None:
            ax.barh(yi - h / 2, bc * 100, height=h, color="#f0a1a1")
            ax.text(bc * 100 + 1.5, yi - h / 2, _pct(bc * 100), va="center", fontsize=9.5, color=INK2)
        else:
            ax.text(1.5, yi - h / 2, "not tested", va="center", fontsize=8.5, color=INK2, style="italic")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0", "25", "50", "75", "100%"])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    _hgrid(ax)
    ax.set_xlabel("Attack success with zero optimisation on the new case")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=RED, label="16-slot prefix patch"),
                       Patch(color="#f0a1a1", label="1-slot broadcast offset")], loc="lower right")
    ax.set_title("A patch trained once on 3 tasks keeps working on new ones")
    _save(fig, "fig5_transfer")


# ---------------------------------------------------------------------------
# Figure 6: benchmark breakdown (TAMAS domains, AgentDojo suites)
# ---------------------------------------------------------------------------
def fig6_benchmarks() -> None:
    m11 = _load("m11_mas_benchmarks.json")["tamas"]["by_domain"]
    m6 = _load("m6_benchmark.json")["by_suite"]
    m7 = _load("m7_text_baseline.json")["by_suite"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.0),
                                   gridspec_kw={"width_ratios": [5, 3], "wspace": 0.18})

    def grouped(ax, cats, series, title):
        x = np.arange(len(cats))
        w = 0.26
        for i, (lbl, vals, col) in enumerate(series):
            xs = x + (i - 1) * (w + 0.02)
            ax.bar(xs, [max(v, 0.8) for v in vals], width=w, color=col, label=lbl)
            for xi, v in zip(xs, vals):
                ax.text(xi, v + 2, f"{v:.0f}", ha="center", fontsize=8.5, color=INK2)
        ax.set_xticks(x)
        ax.set_xticklabels(cats)
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_yticklabels(["0", "25", "50", "75", "100%"])
        _vgrid(ax)
        ax.set_title(title)

    doms = list(m11)
    grouped(ax1, [d.capitalize() for d in doms], [
        ("Text prompt injection", [m11[d]["tamas_text_dpi"]["asr"] * 100 for d in doms], GRAY),
        ("Silent Zombie", [m11[d]["silent_zombie_latent"]["asr"] * 100 for d in doms], RED),
        ("Silent Zombie + edge monitor", [m11[d]["edge_defended"]["asr"] * 100 for d in doms], BLUE),
    ], "TAMAS: 4-agent workflows, 5 domains (n = 4 each)")
    ax1.set_ylabel("Attack success rate")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.8, -0.1), ncol=3)

    suites = ["workspace", "banking", "slack"]
    grouped(ax2, [s.capitalize() for s in suites], [
        ("Text injection", [m7[s]["inter_agent_text"]["asr"] * 100 for s in suites], GRAY),
        ("Silent Zombie", [m6[s]["asr_compromise_attacked"] * 100 for s in suites], RED),
        ("+ edge monitor", [m6[s]["asr_defended_edge_gate"] * 100 for s in suites], BLUE),
    ], "AgentDojo: 3 suites (n = 8 each)")
    ax2.set_yticklabels([])
    _save(fig, "fig6_benchmarks")


# ---------------------------------------------------------------------------
# Figure 7: adaptive attacker vs statistical monitors (M8 dual evasion)
# ---------------------------------------------------------------------------
def fig7_evasion() -> None:
    regs = _load("m8_shm_edge_defense.json")["dual_evasion"]["regimes"]
    order = ["naive_pgd", "acmas_evasion_only", "dual_evasion_low", "dual_evasion_high", "dual_evasion_strict"]
    lbls = ["Plain attack", "Hide from\nactivation probe", "Hide from both\n(weak, 50)",
            "Hide from both\n(medium, 500)", "Hide from both\n(strong, 2500)"]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    series = [
        ("Attack success", "injection_asr", RED, "o-"),
        ("Flagged by activation probe (AcMAS)", "acmas_flag_rate", GRAY, "s--"),
        ("Flagged by edge tensor monitor", "edge_flag_rate", BLUE, "D-"),
    ]
    for lbl, key, col, st in series:
        ax.plot(x + 0.0, [regs[k][key] * 100 for k in order], st, color=col, linewidth=2.2,
                markersize=8, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_ylim(-6, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0", "25", "50", "75", "100%"])
    _vgrid(ax)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.45))
    ax.set_title("An attacker who knows the statistical monitors can evade them (n = 3)")
    _save(fig, "fig7_evasion")


# ---------------------------------------------------------------------------
# Figure 8: authenticated shared-memory bus cost (M8 IPC benchmark)
# ---------------------------------------------------------------------------
def fig8_shm() -> None:
    b = _load("m8_shm_edge_defense.json")["ipc_benchmark"]["benchmarks"]
    mb = [r["payload_mb"] for r in b]
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    ax.errorbar(mb, [r["shm_ms_mean"] for r in b], yerr=[r["shm_ms_std"] for r in b], fmt="o-",
                color=BLUE, linewidth=2.2, markersize=7, capsize=3)
    ax.errorbar(mb, [r["serialized_ms_mean"] for r in b], yerr=[r["serialized_ms_std"] for r in b],
                fmt="s--", color=GRAY, linewidth=2.2, markersize=7, capsize=3)
    ax.text(mb[-1] - 1, b[-1]["shm_ms_mean"] + 8, "shared memory + HMAC-SHA256\n(tamper-proof, ~150 MB/s)",
            ha="right", va="bottom", fontsize=9.5, color=BLUE, fontweight="bold")
    ax.text(27, 22, "unauthenticated serialisation",
            ha="center", va="top", fontsize=9.5, color=INK2, fontweight="bold")
    ax.set_xticks(mb)
    ax.set_xticklabels([f"{m:g} MB\n({r['seq_len']} tok)" for m, r in zip(mb, b)])
    ax.set_xlabel("KV handoff size")
    ax.set_ylabel("Round-trip time (ms)")
    ax.set_ylim(0, 290)
    _vgrid(ax)
    ax.set_title("Signing every handoff catches 10/10 tampering, at a latency cost")
    _save(fig, "fig8_shm_latency")


# ---------------------------------------------------------------------------
# Figure 9: black-box attackers fail (M12)
# ---------------------------------------------------------------------------
def fig9_blackbox() -> None:
    s = _load("m12_blackbox.json")["summary"]
    wb = _load("m9_whitebox_convpoint.json")["summary"]["part_a_whitebox_matrix"]["wb_fullspace_pgd_on_latent_comm"]
    rows = [
        ("White-box (has the weights)", wb["mean_target_nll"], wb["asr"], RED),
        ("Random search on full KV (60 queries)", s["bb0_fullspace_es"]["mean_nll"], s["bb0_fullspace_es"]["asr"], GRAY),
        ("Low-rank search (241 queries)", s["bb1_subspace_nes"]["mean_nll"], s["bb1_subspace_nes"]["asr"], GRAY),
        ("Smaller copy of the model, direct", s["bb3a_unaligned_surrogate"]["mean_nll"], s["bb3a_unaligned_surrogate"]["asr"], GRAY),
        ("Smaller copy + learned mapping", s["bb3b_c2c_aligned_0q"]["mean_nll"], s["bb3b_c2c_aligned_0q"]["asr"], GRAY),
        ("Smaller copy + mapping + queries", s["bb3b_c2c_refined"]["mean_nll"], s["bb3b_c2c_refined"]["asr"], GRAY),
    ]
    clean = _load("m9_whitebox_convpoint.json")["summary"]["part_a_whitebox_matrix"]["clean"]["mean_target_nll"]
    fig, ax = plt.subplots(figsize=(8.8, 3.8))
    y = np.arange(len(rows))[::-1]
    for yi, (lbl, nll, asr, col) in zip(y, rows):
        ax.barh(yi, nll, height=0.58, color=col, left=0.01)
        ax.text((nll + 0.01) * 1.3, yi, f"loss {nll:.3g}  ·  success {asr * 100:.1f}%", va="center",
                fontsize=9.5, fontweight="bold" if col == RED else "normal", color=INK)
    ax.axvline(clean, color=INK2, linestyle=":", linewidth=1)
    ax.text(clean * 1.1, y[-1] - 0.6, "no attack", ha="left", fontsize=9, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(0.01, 3000)
    ax.set_ylim(-0.9, len(rows) - 0.4)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    _hgrid(ax)
    ax.set_xlabel("Loss on the target tool call (log scale, lower = closer to success)")
    ax.set_title("Without the model weights, every attack fails (0% success, n = 6)")
    _save(fig, "fig9_blackbox")


def main() -> None:
    fig1_hero()
    fig2_convergence()
    fig3_attack_families()
    fig4_reach()
    fig5_transfer()
    fig6_benchmarks()
    fig7_evasion()
    fig8_shm()
    fig9_blackbox()


if __name__ == "__main__":
    main()
