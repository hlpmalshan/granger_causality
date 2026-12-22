"""37B figures summarize measured gates; unopened stages produce no figures."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.stats.gp_nonvar_support import ROOT, STAGES


def save_figures(repeated=None):
    figures = []
    path = ROOT/"plots"
    path.mkdir(exist_ok=True)
    frame = pd.read_csv(ROOT/STAGES[0]/"fixed_alpha_sampler_validation.csv")
    if "mean_norm_over_sqrt_trace" in frame:
        frame["case"] = frame.network.astype(str)+" / "+frame.prior
        cases = list(frame.case.unique())
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
        fields = ("mean_norm_over_sqrt_trace", "median_marginal_variance_ratio", "median_active_group_covariance_error")
        titles = ("Gaussian posterior mean error", "Median marginal variance ratio", "Median active-group covariance error")
        for ax, field, title in zip(axes, fields, titles):
            for method, color, marker in (("NUTS", "#2166ac", "o"), ("ESS", "#b35806", "s")):
                subset = frame.loc[frame.method == method].set_index("case").reindex(cases)
                ax.plot(np.arange(len(cases)), subset[field], marker=marker, color=color, label=method)
            if "variance_ratio" in field:
                ax.axhspan(.9, 1.1, color="#d9ead3", alpha=.8)
                ax.axhline(1, color="gray", linewidth=.8)
            else:
                ax.axhspan(0, .1, color="#d9ead3", alpha=.8)
                ax.set_ylim(bottom=0)
            ax.set_title(title)
            ax.set_xticks(np.arange(len(cases)), cases, rotation=55, ha="right", fontsize=8)
            ax.grid(axis="y", alpha=.2)
        axes[0].legend()
        fig.suptitle("37B Stage 0A: analytic posterior fidelity (green = prescribed range)")
        for extension in ("png", "pdf"):
            name = path/f"stage_0_exact_gaussian_fidelity.{extension}"
            fig.savefig(name, dpi=180)
            figures.append(str(name))
        plt.close(fig)
    file = ROOT/STAGES[1]/"vi_variance_gap_decomposition.csv"
    if file.exists():
        frame = pd.read_csv(file)
        if "VI_fixed_variance_ratio" in frame:
            labels = frame.anchor.astype(str)+" / "+frame.source.astype(str)+"→"+frame.target.astype(str)
            x = np.arange(len(frame))
            fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
            for shift, column, label, color in ((-.25, "VI_fixed_variance_ratio", "VI / Gibbs fixed kernel", "#b2182b"),
                (0, "VI_full_variance_ratio", "VI / Gibbs integrated kernel", "#ef8a62"),
                (.25, "Gibbs_fixed_full_variance_ratio", "Gibbs fixed / integrated kernel", "#2166ac")):
                ax.bar(x+shift, frame[column], .25, label=label, color=color)
            ax.axhline(1, color="gray", linewidth=1)
            ax.axhline(.5, color="gray", linestyle=":", linewidth=1)
            ax.set_xticks(x, labels, rotation=25, ha="right")
            ax.set_ylabel("Median active-lag posterior variance ratio")
            ax.set_title("37B: decomposition of the historical VI variance deficit")
            ax.legend()
            for extension in ("png", "pdf"):
                name = path/f"vi_variance_gap_decomposition.{extension}"
                fig.savefig(name, dpi=180)
                figures.append(str(name))
            plt.close(fig)
    if repeated:
        frame = pd.DataFrame(repeated["calibration"])
        fig, axes = plt.subplots(1, 4, figsize=(16, 4), layout="constrained")
        for ax, field, limits, title in zip(axes,
            ("active_marginal_coverage95", "active_zSD", "FPR", "spectral_GC_coverage95"),
            ((.90, .98), (.8, 1.2), (.02, .08), (.90, .98)),
            ("Active coefficient coverage", "Active standardized-error SD", "Null Wald FPR", "Integrated-GC coverage")):
            ax.bar(np.arange(len(frame)), frame[field], color=["#2166ac", "#67a9cf", "#4d4d4d", "#ef8a62"])
            ax.axhspan(*limits, color="#d9ead3", alpha=.6)
            ax.set_xticks(np.arange(len(frame)), frame.method, rotation=45, ha="right")
            ax.set_title(title, fontsize=10)
        fig.suptitle("37B repeated sampling: GP/IND n=30, Gibbs sentinel n=6; VI descriptive")
        for extension in ("png", "pdf"):
            name = path/f"stage_2_calibration.{extension}"
            fig.savefig(name, dpi=180)
            figures.append(str(name))
        plt.close(fig)
    return figures
