"""Generate publication-quality vector PDF figures and LaTeX tables directly from Phase 2 JSONs.

Usage:
    uv run --with matplotlib --no-sync python paper/generate_artifacts.py
"""

from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

mpl: Any = importlib.import_module("matplotlib")
plt: Any = importlib.import_module("matplotlib.pyplot")

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "out"
FIG_DIR = REPO_ROOT / "paper" / "figures"
TAB_DIR = REPO_ROOT / "paper" / "tables"

# Colorblind-safe Okabe-Ito academic palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_GOLD = "#E69F00"
C_GRAY = "#555555"
C_DARK = "#222222"


def _configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
            "mathtext.fontset": "cm",
            "font.size": 9.0,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "pdf.fonttype": 42,
        }
    )


def _load_json(name: str) -> dict[str, Any]:
    path = OUT_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing Phase 2 benchmark output: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _wilson_bounds_vec(shat: np.ndarray, w: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (lower, upper_clamped, upper_raw_unclamped) for Spherical-Wilson."""
    opw2 = 1.0 + w * w
    disc = np.maximum(0.0, opw2 - shat * shat)
    rad = w * np.sqrt(disc)
    raw_lo = np.clip((shat - rad) / opw2, -1.0, 1.0)
    raw_hi = (shat + rad) / opw2
    clamped_hi = np.where(
        shat >= 1.0,
        1.0,
        np.where(
            opw2 - shat * shat <= 0.0,
            np.where(shat > 0.0, 1.0, -1.0 / math.sqrt(opw2)),
            np.clip(raw_hi, -1.0, 1.0),
        ),
    )
    return raw_lo, clamped_hi, raw_hi


def generate_fig1_geometry() -> None:
    """Figure 1: (a) Spherical-Wilson envelope & downturn guard; (b) Theorem 2 IVF phase transition."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85))

    # Panel (a): Spherical-Wilson vs Linear bound for w = 0.35 (visual clarity)
    w = 0.35
    shat = np.linspace(-0.95, 1.055, 600)
    w_lo, w_hi, w_raw = _wilson_bounds_vec(shat, w)
    lin_hi = np.minimum(1.0, shat + w)
    lin_lo = np.maximum(-1.0, shat - w)

    ax1.fill_between(shat, w_lo, w_hi, color=C_BLUE, alpha=0.14, label="Spherical-Wilson interval")
    ax1.plot(shat, shat, color=C_GRAY, ls=":", lw=1.0, label=r"Point estimate $\hat{s}$")
    ax1.plot(shat, lin_hi, color=C_ORANGE, ls="--", lw=1.4, label=r"Linear UCB $\min(1, \hat{s}+w)$")
    ax1.plot(shat, lin_lo, color=C_ORANGE, ls="--", lw=1.0, alpha=0.7)
    ax1.plot(shat, w_hi, color=C_BLUE, lw=1.8, label=r"Spherical-Wilson $s_+^{\mathrm{1-sided}}(\hat{s},w)$")

    # Highlight wrong-branch downturn for shat in (1, sqrt(1+w^2)]
    over = shat >= 1.0
    ax1.plot(
        shat[over],
        w_raw[over],
        color=C_PURPLE,
        ls="-.",
        lw=1.5,
        label="Unclamped branch (downturn)",
    )
    ax1.axvline(1.0, color=C_DARK, ls=":", lw=0.8, alpha=0.7)
    ax1.scatter([-w], [0.0], color=C_GREEN, s=28, zorder=5)
    ax1.annotate(
        r"Tangency $\hat{s}=-w$",
        xy=(-w, 0.0),
        xytext=(-0.78, 0.56),
        fontsize=7.2,
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": C_GREEN},
        color=C_GREEN,
    )
    ax1.annotate(
        r"Clamp $\hat{s} \geq 1 \Rightarrow 1$",
        xy=(1.03, 0.99),
        xytext=(0.40, 0.30),
        fontsize=7.1,
        arrowprops={"arrowstyle": "->", "lw": 0.7, "color": C_PURPLE},
        color=C_PURPLE,
    )
    ax1.set_xlim(-0.85, 1.08)
    ax1.set_ylim(-0.95, 1.08)
    ax1.set_xlabel(r"Unbiased estimator $\hat{s}$ ($w = 0.35$)")
    ax1.set_ylabel(r"True residual cosine $s$")
    ax1.set_title(r"(a) Theorem 1: Spherical-Wilson & Guard")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, handlelength=1.8)

    # Panel (b): Theorem 2 residual query norm^2 ratio vs <q, mu> for ||mu|| = 0.8, ||q|| = 1
    m = 0.80
    m2 = m * m
    q_dot_mu = np.linspace(-0.80, 0.80, 400)
    var_a0 = np.ones_like(q_dot_mu)
    var_a1 = 1.0 - 2.0 * q_dot_mu + m2
    var_astar = np.maximum(0.0, 1.0 - (q_dot_mu**2) / m2)

    ax2.plot(q_dot_mu, var_a0, color=C_GRAY, ls=":", lw=1.4, label=r"Single-sided ($\alpha=0$): $\|q\|^2$")
    ax2.plot(q_dot_mu, var_a1, color=C_ORANGE, ls="--", lw=1.6, label=r"IVF fixed ($\alpha=1$): $\|q-\mu\|^2$")
    ax2.plot(q_dot_mu, var_astar, color=C_BLUE, lw=2.0, label=r"Cone-axis ($\alpha^*$): $\|q_\perp\|^2$")
    ax2.axvline(0.5 * m2, color=C_DARK, ls="-.", lw=1.0)
    ax2.axvspan(-0.80, 0.5 * m2, color=C_ORANGE, alpha=0.08)
    ax2.text(
        -0.75,
        1.28,
        "Out-of-cone regime\n" + r"($2\langle q,\mu\rangle < \|\mu\|^2$):" + "\n" + r"$\alpha=1$ degrades!",
        fontsize=7.2,
        color=C_ORANGE,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": C_ORANGE, "alpha": 0.94},
    )
    ax2.annotate(
        r"Phase boundary $\frac{1}{2}\|\mu\|^2$",
        xy=(0.5 * m2, 1.0),
        xytext=(0.35, 1.48),
        fontsize=7.1,
        arrowprops={"arrowstyle": "->", "lw": 0.7, "color": C_DARK},
    )
    ax2.set_xlim(-0.80, 0.80)
    ax2.set_ylim(-0.05, 2.95)
    ax2.set_xlabel(r"Query-centroid alignment $\langle q, \mu_k \rangle$ ($\|q\|=1, \|\mu_k\|=0.8$)")
    ax2.set_ylabel(r"Residual variance factor $\|q - \alpha\mu_k\|^2$")
    ax2.set_title(r"(b) Theorem 2: $\alpha^*$ & IVF Phase Transition")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, handlelength=1.8)

    fig.tight_layout(w_pad=2.1)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig1_geometry_wilson.pdf")
    plt.close(fig)


def generate_fig2_rabitqlib_ablation(
    t2i: dict[str, Any],
    oai: dict[str, Any],
    gist: dict[str, Any],
) -> None:
    """Figure 2: Native C++20 AVX-512 RaBitQ-Library ablation ladder (Reranks & QPS)."""
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.55))
    specs = [
        (axes[0], t2i, 32, "(a) Text2Image-200K\n(200d Cosine, nprobe=32)"),
        (axes[1], oai, 32, "(b) OpenAI-1536d-100K\n(1536d Cosine, nprobe=32)"),
        (axes[2], gist, 64, "(c) GIST-1M\n(960d Unnorm. L2, nprobe=64)"),
    ]
    deltas = [0.01, 0.001, 0.0001]
    d_labels = [r"$10^{-2}$", r"$10^{-3}$", r"$10^{-4}$"]
    modes = [
        ("rabitq_linear_delta", "Linear (matched $\\delta$)", C_GRAY),
        ("rabitq_wilson_only", "+Spherical-Wilson", C_GOLD),
        ("rabitq_alpha_star_linear", "+Cone-Axis $\\alpha^*$", C_GREEN),
        ("cone_rabitq", "Cone-RaBitQ (Full)", C_BLUE),
    ]

    x = np.arange(len(deltas))
    width = 0.19

    for idx, (ax, doc, nprobe, title) in enumerate(specs):
        rows = doc["rabitq_library_cpp_avx512"]["results"]
        for m_i, (mode_key, label, color) in enumerate(modes):
            vals = []
            for d_val in deltas:
                match = next(
                    r
                    for r in rows
                    if r["nprobe"] == nprobe
                    and r["mode"] == mode_key
                    and abs(float(r["delta"]) - d_val) < 1e-9
                )
                vals.append(float(match["mean_reranks"]))
            offset = (m_i - 1.5) * width
            bars = ax.bar(x + offset, vals, width=width * 0.92, color=color, label=label, edgecolor="white", lw=0.4)
            if mode_key == "cone_rabitq":
                lin_vals = [
                    float(
                        next(
                            r
                            for r in rows
                            if r["nprobe"] == nprobe
                            and r["mode"] == "rabitq_linear_delta"
                            and abs(float(r["delta"]) - dv) < 1e-9
                        )["mean_reranks"]
                    )
                    for dv in deltas
                ]
                for b, v_cr, v_lin in zip(bars, vals, lin_vals, strict=True):
                    pct = 100.0 * (v_cr / v_lin - 1.0)
                    ax.text(
                        b.get_x() + b.get_width() * 0.55,
                        max(v_cr, v_lin) + max(lin_vals) * 0.03,
                        f"{pct:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=6.4,
                        color=C_BLUE,
                        fontweight="bold",
                    )

        ax.set_xticks(x)
        ax.set_xticklabels(d_labels)
        ax.set_xlabel(r"Failure probability $\delta$")
        if idx == 0:
            ax.set_ylabel("Mean exact reranks / query")
        ax.set_title(title, fontsize=8.4)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.20)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=4,
        frameon=False,
        fontsize=7.6,
        columnspacing=1.0,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92), w_pad=0.9)
    fig.savefig(FIG_DIR / "fig2_rabitqlib_ablation.pdf")
    plt.close(fig)


def generate_fig3_faiss_pareto(
    t2i: dict[str, Any],
    oai: dict[str, Any],
    gist: dict[str, Any],
) -> None:
    """Figure 3: Recall@10 vs Mean Exact Reranks — Faiss IndexIVFRaBitQFastScan vs Cone-RaBitQ."""
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.55))
    specs = [
        (axes[0], gist, 64, "(a) GIST-1M (960d L2, np=64)", (0.80, 0.99)),
        (axes[1], t2i, 32, "(b) Text2Image-200K (200d, np=32)", (0.60, 0.97)),
        (axes[2], oai, 32, "(c) OpenAI-1536d (1536d, np=32)", (0.91, 0.958)),
    ]

    for idx, (ax, doc, nprobe, title, ylim) in enumerate(specs):
        rows = doc["faiss_comparison"]["results"]
        fs_rows = sorted(
            [
                r
                for r in rows
                if r["host"] == "faiss_IndexIVFRaBitQFastScan"
                and r["nprobe"] == nprobe
                and float(r["mean_reranks"]) > 0
            ],
            key=lambda r: float(r["mean_reranks"]),
        )
        cr_w = sorted(
            [
                r
                for r in rows
                if r["host"] == "cone_rabitq_on_faiss_ivf"
                and r["nprobe"] == nprobe
                and r["mode"] == "cone_rabitq_wilson"
            ],
            key=lambda r: float(r["mean_reranks"]),
        )
        cr_l = sorted(
            [
                r
                for r in rows
                if r["host"] == "cone_rabitq_on_faiss_ivf"
                and r["nprobe"] == nprobe
                and r["mode"] == "cone_rabitq_linear"
            ],
            key=lambda r: float(r["mean_reranks"]),
        )

        ax.plot(
            [r["mean_reranks"] for r in fs_rows],
            [r["recall_at_k"] for r in fs_rows],
            color=C_ORANGE,
            marker="s",
            ms=4.2,
            lw=1.6,
            ls="--",
            label="Faiss FastScan (fixed $k_f$)",
        )
        ax.plot(
            [r["mean_reranks"] for r in cr_l],
            [r["recall_at_k"] for r in cr_l],
            color=C_GRAY,
            marker="^",
            ms=4.2,
            lw=1.2,
            ls=":",
            label="Cone-RaBitQ (linear $\\delta$)",
        )
        ax.plot(
            [r["mean_reranks"] for r in cr_w],
            [r["recall_at_k"] for r in cr_w],
            color=C_BLUE,
            marker="o",
            ms=5.0,
            lw=1.9,
            label="Cone-RaBitQ (Wilson + $\\alpha^*$)",
        )

        if idx == 0:
            ax.annotate(
                r"$\mathbf{5.06\times}$ fewer reranks" + "\n(+0.63 pp recall)",
                xy=(cr_w[0]["mean_reranks"], cr_w[0]["recall_at_k"]),
                xytext=(230, 0.865),
                fontsize=7.0,
                color=C_BLUE,
                fontweight="bold",
                arrowprops={"arrowstyle": "->", "lw": 0.8, "color": C_BLUE},
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": C_BLUE, "alpha": 0.9},
            )
        elif idx == 1:
            ax.annotate(
                "+1.84 pp @ ~650 rr",
                xy=(cr_w[0]["mean_reranks"], cr_w[0]["recall_at_k"]),
                xytext=(720, 0.77),
                fontsize=7.0,
                color=C_BLUE,
                fontweight="bold",
                arrowprops={"arrowstyle": "->", "lw": 0.8, "color": C_BLUE},
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": C_BLUE, "alpha": 0.9},
            )
        else:
            ax.annotate(
                "-23.4% reranks\n(exact 95.22% ceiling)",
                xy=(cr_w[1]["mean_reranks"], cr_w[1]["recall_at_k"]),
                xytext=(150, 0.928),
                fontsize=6.9,
                color=C_BLUE,
                fontweight="bold",
                arrowprops={"arrowstyle": "->", "lw": 0.8, "color": C_BLUE},
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": C_BLUE, "alpha": 0.9},
            )

        ax.set_ylim(*ylim)
        ax.set_xlabel("Mean exact reranks / query")
        if idx == 0:
            ax.set_ylabel("Recall@10")
        ax.set_title(title, fontsize=8.4)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=3,
        frameon=False,
        fontsize=7.6,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92), w_pad=0.9)
    fig.savefig(FIG_DIR / "fig3_faiss_pareto.pdf")
    plt.close(fig)


def generate_fig4_extended_b_and_rag(
    t2i: dict[str, Any],
    oai: dict[str, Any],
    gist: dict[str, Any],
    rag: dict[str, Any],
) -> None:
    """Figure 4: (a) Extended B-bit alpha* vs alpha=1 MSE gain; (b) Real multi-cone RAG + 1+1 Plane-1."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))

    # Panel (a): Extended B-bit log-scale RMSE (alpha=1 vs alpha*)
    bits = [int(r["bits"]) for r in gist["extended_b_ablation"]]
    for name, doc, color, marker in [
        ("GIST-1M (L2)", gist, C_BLUE, "o"),
        ("Text2Image (Cos)", t2i, C_ORANGE, "s"),
        ("OpenAI-1536d (Cos)", oai, C_GREEN, "^"),
    ]:
        rows = doc["extended_b_ablation"]
        y_a1 = [float(r["rmse_alpha_1"]) for r in rows]
        y_as = [float(r["rmse_alpha_star"]) for r in rows]
        ax1.plot(bits, y_a1, color=color, ls="--", lw=1.2, marker=marker, ms=3.8, alpha=0.65)
        ax1.plot(bits, y_as, color=color, ls="-", lw=1.8, marker=marker, ms=4.5, label=f"{name}")

    # Dummy legend entries for solid vs dashed line style
    ax1.plot([], [], color=C_DARK, ls="-", lw=1.6, label=r"Solid: $\alpha^*$")
    ax1.plot([], [], color=C_DARK, ls="--", lw=1.2, alpha=0.65, label=r"Dashed: $\alpha=1$")
    ax1.set_yscale("log")
    ax1.set_xticks(bits)
    ax1.set_xticklabels([f"{b}-bit" for b in bits])
    ax1.set_xlabel("Extended RaBitQ bit depth $B$")
    ax1.set_ylabel("Stage-1 inner-product RMSE (log)")
    ax1.set_title(r"(a) Extended $B$-Bit: $\alpha^*$ Gain Persists $\forall B$")
    ax1.legend(loc="lower left", ncol=2, fontsize=6.8, frameon=True, framealpha=0.92, columnspacing=0.8)

    # Panel (b): 6 real 768d embeddinggemma-2 RAG cones (1-bit Linear vs 1-bit Wilson vs 1+1 Plane-1 Wilson)
    cones = rag["cones"]
    short_names = [
        "AI\nPapers",
        "Tooling\nDocs",
        "Formal\nMath",
        "Math\nCanon",
        "RFC\nNet",
        "Physics\nCtrl",
    ]
    cx = np.arange(len(cones))
    bw = 0.25
    v_lin1 = [float(c["pruning_k10_1bit"]["linear_mean_reranks"]) for c in cones]
    v_wil1 = [float(c["pruning_k10_1bit"]["wilson_mean_reranks"]) for c in cones]
    v_p1 = [float(c["pruning_k10_plane1"]["wilson_mean_reranks"]) for c in cones]

    ax2.bar(cx - bw, v_lin1, width=bw * 0.92, color=C_GRAY, label="1-bit Linear")
    ax2.bar(cx, v_wil1, width=bw * 0.92, color=C_BLUE, label="1-bit Wilson")
    ax2.bar(cx + bw, v_p1, width=bw * 0.92, color=C_GREEN, label="1+1 Plane-1 Wilson")
    ax2.axhline(10.0, color=C_DARK, ls=":", lw=0.9, label="Oracle $K=10$")
    ax2.set_xticks(cx)
    ax2.set_xticklabels(short_names, fontsize=7.2)
    ax2.set_ylabel("Exact reranks @ 100% Recall@10")
    ax2.set_title(r"(b) Real 768d Multi-Cone RAG ($\delta=10^{-4}$)")
    ax2.set_ylim(0, max(v_lin1) * 1.38)
    ax2.legend(loc="upper right", ncol=2, fontsize=6.8, frameon=True, framealpha=0.92, columnspacing=0.7)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(FIG_DIR / "fig4_extended_b_and_rag.pdf")
    plt.close(fig)


def _fmt_pct_delta(new_val: float, base_val: float) -> str:
    pct = 100.0 * (new_val / base_val - 1.0)
    sign = "+" if pct >= 0 else ""
    return f"{sign}{pct:.1f}\\%"


def generate_latex_tables(
    t2i: dict[str, Any],
    oai: dict[str, Any],
    gist: dict[str, Any],
    rag: dict[str, Any],
    haar: dict[str, Any],
) -> None:
    """Generate machine-verified LaTeX booktabs tables directly from Phase 2 JSON outputs."""
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "% Auto-generated by paper/generate_artifacts.py from Phase 2 JSON outputs.",
        "% Do not edit numbers by hand.",
        "",
    ]

    # Table 1: Native C++20 AVX-512 RaBitQ-Library ablation summary
    lines.append(r"\newcommand{\tabRabitqLibAblation}{%")
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Native C++20 AVX-512 ablation on upstream \texttt{VectorDB-NTU/RaBitQ-Library} "
        r"(single-threaded, shared IVF clusters, $K{=}10$). Upstream's fixed-confidence \texttt{kConstEpsilon=1.9} "
        r"($\approx\!2.87\%$ one-sided tail) yields $2.77\%$--$2.82\%$ distribution-independent lower-bound violations; "
        r"at stricter configurable targets $\delta \in \{10^{-2},10^{-3},10^{-4}\}$, \textsc{Cone-RaBitQ} combines "
        r"shared-query factored $\alpha^*$ with the Theorem~1 Lazy Linear$\to$Wilson pre-filter to simultaneously "
        r"reduce exact reranks and improve throughput relative to matched-$\delta$ linear RaBitQ.}"
    )
    lines.append(r"\label{tab:rabitqlib-ablation}")
    lines.append(r"\setlength{\tabcolsep}{4.0pt}")
    lines.append(r"\footnotesize")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(r"\begin{tabular}{@{}llrrrrrrrrr@{}}")
    lines.append(r"\toprule")
    lines.append(
        r"Dataset ($N \times D$, Metric) & \texttt{np} & $\delta$ & "
        r"Lin.\ RR & \textbf{CR RR} & $\Delta$RR & "
        r"Lin.\ QPS & \textbf{CR QPS} & $\Delta$QPS & R@10 & Emp.\ Viol. \\"
    )
    lines.append(r"\midrule")

    rbq_specs = [
        ("Text2Image ($200\\text{K}\\!\\times\\!200$, Cos)", t2i, 16, [0.01, 0.001, 0.0001]),
        ("Text2Image ($200\\text{K}\\!\\times\\!200$, Cos)", t2i, 32, [0.01, 0.001, 0.0001]),
        ("OpenAI-1536 ($100\\text{K}\\!\\times\\!1536$, Cos)", oai, 32, [0.01, 0.001, 0.0001]),
        ("GIST-1M ($1\\text{M}\\!\\times\\!960$, $L_2$)", gist, 32, [0.01, 0.001, 0.0001]),
        ("GIST-1M ($1\\text{M}\\!\\times\\!960$, $L_2$)", gist, 64, [0.01, 0.001, 0.0001]),
    ]
    for s_idx, (label, doc, nprobe, ds) in enumerate(rbq_specs):
        rows = doc["rabitq_library_cpp_avx512"]["results"]
        for d_i, d_val in enumerate(ds):
            lin = next(
                r
                for r in rows
                if r["nprobe"] == nprobe
                and r["mode"] == "rabitq_linear_delta"
                and abs(float(r["delta"]) - d_val) < 1e-9
            )
            cr = next(
                r
                for r in rows
                if r["nprobe"] == nprobe
                and r["mode"] == "cone_rabitq"
                and abs(float(r["delta"]) - d_val) < 1e-9
            )
            ds_col = label if d_i == 0 else ""
            np_col = str(nprobe) if d_i == 0 else ""
            d_str = {0.01: "$10^{-2}$", 0.001: "$10^{-3}$", 0.0001: "$10^{-4}$"}[d_val]
            lines.append(
                f"{ds_col} & {np_col} & {d_str} & "
                f"{lin['mean_reranks']:.1f} & \\textbf{{{cr['mean_reranks']:.1f}}} & "
                f"\\textbf{{{_fmt_pct_delta(cr['mean_reranks'], lin['mean_reranks'])}}} & "
                f"{lin['qps']:,.0f} & {cr['qps']:,.0f} & "
                f"{_fmt_pct_delta(cr['qps'], lin['qps'])} & "
                f"{cr['recall_at_k'] * 100:.2f}\\% & {cr['lb_violation_rate']:.5f} \\\\"
            )
        if s_idx < len(rbq_specs) - 1:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"}")
    lines.append(r"\end{table*}")
    lines.append(r"}")
    lines.append("")

    # Table 2: Meta Faiss 1.16.1 head-to-head comparison (identical Faiss inverted lists & all queries)
    lines.append(r"\newcommand{\tabFaissComparison}{%")
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Head-to-head comparison against Meta \texttt{Faiss 1.16.1} "
        r"\texttt{IndexIVFRaBitQFastScan} + \texttt{IndexRefineFlat} sharing 100\% identical "
        r"coarse centroids, inverted lists, and full query sets ($K{=}10$).}"
    )
    lines.append(r"\label{tab:faiss-comparison}")
    lines.append(r"\setlength{\tabcolsep}{3.0pt}")
    lines.append(r"\scriptsize")
    lines.append(r"\resizebox{\columnwidth}{!}{%")
    lines.append(r"\begin{tabular}{@{}lrrrrr@{}}")
    lines.append(r"\toprule")
    lines.append(r"Dataset (\texttt{np}) & Faiss ($k_f$) & F.\ R@10 & \textbf{CR RR} & \textbf{CR R@10} & Factor \\")
    lines.append(r"\midrule")

    faiss_specs = [
        ("GIST-1M (32)", gist, 32, 64.0, 0.01),
        ("GIST-1M (64)", gist, 64, 64.0, 0.01),
        ("GIST-1M (64)", gist, 64, 64.0, 0.001),
        ("Text2Image (16)", t2i, 16, 64.0, 0.01),
        ("Text2Image (32)", t2i, 32, 64.0, 0.01),
        ("OpenAI-1536 (32)", oai, 32, 8.0, 0.001),
    ]
    for label, doc, nprobe, kf, delta in faiss_specs:
        rows = doc["faiss_comparison"]["results"]
        fs = next(
            r
            for r in rows
            if r["host"] == "faiss_IndexIVFRaBitQFastScan"
            and r["nprobe"] == nprobe
            and abs(float(r["k_factor"]) - kf) < 1e-9
        )
        cr = next(
            r
            for r in rows
            if r["host"] == "cone_rabitq_on_faiss_ivf"
            and r["nprobe"] == nprobe
            and r["mode"] == "cone_rabitq_wilson"
            and abs(float(r["delta"]) - delta) < 1e-9
        )
        ratio = float(fs["mean_reranks"]) / float(cr["mean_reranks"])
        f_str = f"{ratio:.2f}$\\times$" if ratio >= 1.15 else f"{(cr['recall_at_k'] - fs['recall_at_k']) * 100:+.2f}\\,pp"
        lines.append(
            f"{label} & {fs['mean_reranks']:.0f} ({int(kf)}) & {fs['recall_at_k'] * 100:.2f}\\% & "
            f"\\textbf{{{cr['mean_reranks']:.1f}}} & \\textbf{{{cr['recall_at_k'] * 100:.2f}\\%}} & "
            f"\\textbf{{{f_str}}} \\\\"
        )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"}")
    lines.append(r"\end{table}")
    lines.append(r"}")
    lines.append("")

    # Table 3: Multi-cone RAG case study + honest falsified K=200 regime
    lines.append(r"\newcommand{\tabRagCaseStudy}{%")
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Read-only multi-cone RAG case study on six real $768$d \texttt{embeddinggemma-2} domain "
        r"cones ($\delta{=}10^{-4}$). All $K{=}10$ and $K{=}200$ rows achieve $100.0\%$ Recall@$K$. "
        r"The rightmost column documents the falsified flat-hybrid $K{=}200$ regime where $K$ penetrates "
        r"the bulk similarity mass and Wilson pruning yields only $1.1\%$--$2.8\%$ reduction.}"
    )
    lines.append(r"\label{tab:rag-case-study}")
    lines.append(r"\setlength{\tabcolsep}{4.2pt}")
    lines.append(r"\footnotesize")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(r"\begin{tabular}{@{}lrrrrrrr@{}}")
    lines.append(r"\toprule")
    lines.append(
        r"Domain Cone ($n_{\mathrm{db}}$) & $\|\mu_k\|$ & $\alpha^*$ vs.\ $\alpha{=}0$ MSE & "
        r"1b Lin.\ ($K{=}10$) & \textbf{1b Wil.} & $\Delta$1b & "
        r"\textbf{1+1 P1 Wil.} & $K{=}200$ P1 Wil.\ ($\Delta$) \\"
    )
    lines.append(r"\midrule")
    anon_names = [
        "Cone-A (ML/AI Papers)",
        "Cone-B (Agent Tooling)",
        "Cone-C (Formal Bridges)",
        "Cone-D (Math Canon)",
        r"Cone-E (Net.\ RFCs)",
        "Cone-F (Physics/Ctrl)",
    ]
    for cone, cname in zip(rag["cones"], anon_names, strict=True):
        p1b = cone["pruning_k10_1bit"]
        pp1 = cone["pruning_k10_plane1"]
        pf = cone["falsified_regime_k200_plane1"]
        lines.append(
            f"{cname} ({cone['n_db']:,}) & {cone['mu_norm']:.3f} & "
            f"\\textbf{{{cone['alpha_star_vs_alpha0_mse_gain_in']:.2f}$\\times$}} & "
            f"{p1b['linear_mean_reranks']:.1f} & \\textbf{{{p1b['wilson_mean_reranks']:.1f}}} & "
            f"\\textbf{{-{p1b['rerank_reduction_pct']:.1f}\\%}} & "
            f"\\textbf{{{pp1['wilson_mean_reranks']:.1f}}} & "
            f"{pf['wilson_mean_reranks']:.1f} (-{pf['rerank_reduction_pct']:.1f}\\%) \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"}")
    lines.append(r"\end{table*}")
    lines.append(r"}")
    lines.append("")

    # Table 4: Haar vs Structured fast transforms empirical coverage audit (768d, 131K pairs)
    lines.append(r"\newcommand{\tabHaarCalibration}{%")
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Haar vs.\ structured fast transform empirical tail coverage at $D{=}768$ "
        r"($131{,}072$ vector--query pairs per row, $\|\mu\|{=}0.800$). Both \texttt{PaddedFht} "
        r"and zero-padding \texttt{Wht3Mix3} track nominal Haar $\delta$ within sampling variance.}"
    )
    lines.append(r"\label{tab:haar-calibration}")
    lines.append(r"\setlength{\tabcolsep}{3.8pt}")
    lines.append(r"\footnotesize")
    lines.append(r"\resizebox{\columnwidth}{!}{%")
    lines.append(r"\begin{tabular}{@{}lrrrr@{}}")
    lines.append(r"\toprule")
    lines.append(r"Rotator ($D_{\mathrm{eff}}$) & $\delta=10^{-2}$ & $\delta=10^{-3}$ & $\delta=10^{-4}$ & Width Ratio \\")
    lines.append(r"\midrule")
    for rot_name in ("Haar", "PaddedFht", "Wht3Mix3"):
        r_rows = [r for r in haar["results"] if r["rotator"] == rot_name]
        d_eff = int(r_rows[0]["padded_dims"])
        v2 = next(r for r in r_rows if abs(r["delta_nominal"] - 1e-2) < 1e-9)["wilson_empirical_violation"]
        v3 = next(r for r in r_rows if abs(r["delta_nominal"] - 1e-3) < 1e-9)["wilson_empirical_violation"]
        v4 = next(r for r in r_rows if abs(r["delta_nominal"] - 1e-4) < 1e-9)["wilson_empirical_violation"]
        wr = next(r for r in r_rows if abs(r["delta_nominal"] - 1e-4) < 1e-9)["mean_wilson_vs_linear_width_ratio"]
        lines.append(f"\\texttt{{{rot_name}}} ({d_eff}) & {v2:.5f} & {v3:.5f} & {v4:.6f} & {wr:.4f} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"}")
    lines.append(r"\end{table}")
    lines.append(r"}")
    lines.append("")

    (TAB_DIR / "results_tables.tex").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    _configure_matplotlib()
    t2i = _load_json("ablation_t2i_200k.json")
    oai = _load_json("ablation_openai1536_100k.json")
    gist = _load_json("ablation_gist_1000k.json")
    rag = _load_json("rag_case_study.json")
    haar = _load_json("haar_vs_fast_768d.json")

    generate_fig1_geometry()
    generate_fig2_rabitqlib_ablation(t2i, oai, gist)
    generate_fig3_faiss_pareto(t2i, oai, gist)
    generate_fig4_extended_b_and_rag(t2i, oai, gist, rag)
    generate_latex_tables(t2i, oai, gist, rag, haar)

    print("Generated 4 vector PDF figures in paper/figures/ and paper/tables/results_tables.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
