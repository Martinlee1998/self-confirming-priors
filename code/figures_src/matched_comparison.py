"""Final Figure 9: MC20 matched frozen progress and scheduler equivalence.

Author: Yanqi Li

Plot the retained matched-comparison summary without rerunning experiments or
estimating new intervals. The statistics are archived in
revision/results/round3/matched_figure_summary.json; the figure layout and
labels match the final manuscript's fig8_baseline_comparison.pdf (Figure 9).
"""
import argparse
import json
from pathlib import Path

from style import *
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

REPO = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = REPO / "revision/results/round3/matched_figure_summary.json"
DEFAULT_OUTPUT = REPO / "code/generated_figures/fig9_matched_comparison.pdf"
ARMS = ("ES", "G", "SEA-A", "Random", "Uncertainty", "DI", "U")


def render(results, output):
    data = json.loads(results.read_text(encoding="utf-8"))
    assert data["verified"] and data["chain_count"] == 16
    setup()
    plt.rcParams["savefig.bbox"] = None
    # Retain the exact physical footprint of the final manuscript figure.
    fig = plt.figure(figsize=(508.1189482143 / 72, 179.3695 / 72))
    plotted = []
    for panel_index, prior in enumerate(("P1", "P2")):
        left = .115 + .5 * panel_index
        ax = fig.add_axes([left, .245, .275, .635])
        chains = sorted((r for r in data["chains"] if r["prior"] == prior),
                        key=lambda r: (r["controller"], r["stream"]))
        assert len(chains) == 8
        for y, arm in zip(range(6, -1, -1), ARMS):
            estimate = data["per_prior"][prior]["paired_R"][arm + "-N"]
            mean = estimate["mean"]
            low, high = estimate["exact_empirical_controller_bootstrap_95"]
            mean_ci(ax, mean, low, high, y, color=INK)
            status = []
            if arm == "U":
                ax.text(1.218, y, "N/A", transform=ax.get_yaxis_transform(),
                        ha="center", va="center", fontsize=7, color=INK2)
            else:
                for k, chain in enumerate(chains):
                    d = chain["frozen_GO_distances"][arm]
                    same = d["equivalent_GO_all31"]
                    # No chain in this bank matches only the reachable masks.
                    assert same == d["equivalent_GO_reachable5"]
                    status.append(bool(same))
                    x = 1.062 + k * .040
                    rect = Rectangle((x, y - .22), .032, .44,
                                     transform=ax.get_yaxis_transform(), clip_on=False,
                                     facecolor=BLUE if same else NEUTRAL, edgecolor="none")
                    ax.add_patch(rect)
            plotted.append(dict(prior=prior, arm=arm, mean=mean, interval=[low, high],
                                equivalent_GO_all31=status if arm != "U" else None))
        ax.set_ylim(-.55, 6.55)
        ax.set_xlim(-.45, .40)
        ax.set_yticks(range(6, -1, -1), ARMS)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.xaxis.set_major_locator(MultipleLocator(.2))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.set_xlabel(r"$R(\mathrm{rule})-R(\mathrm{N})$", labelpad=3)
        zero_line(ax)
        vgrid(ax)
        panel(ax, "ab"[panel_index], prior + " reversal")
        ax.text(1.218, 1.015, "Frozen scheduler\n8 runs", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=6.5, color=INK2, linespacing=1.05)
    handles = [Patch(facecolor=BLUE, edgecolor="none", label=r"Same as $G_{\mathrm{O}}$ (all 31 masks)"),
               Patch(facecolor=NEUTRAL, edgecolor="none", label="Different scheduler"),
               Line2D([], [], marker="D", color=INK, lw=1.2, markersize=4,
                      label="Mean and 95% controller bootstrap")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, -.003),
               ncol=3, handlelength=1.2, handletextpad=.5, columnspacing=1.2, fontsize=6.5)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches=None, metadata={"Title": "Matched scheduler comparison", "Author": "Yanqi Li"})
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches=None)
    output.with_suffix(".data.json").write_text(json.dumps(plotted, indent=2) + "\n", encoding="utf-8")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?", default=DEFAULT_RESULTS,
                        help="Retained MC20 summary JSON (default: repository archive)")
    parser.add_argument("output", type=Path, nargs="?", default=DEFAULT_OUTPUT,
                        help="Output PDF; also writes PNG and .data.json sidecars")
    args = parser.parse_args()
    render(args.results, args.output)
    print(f"Final Figure 9 saved to {args.output}")


if __name__ == "__main__":
    main()
