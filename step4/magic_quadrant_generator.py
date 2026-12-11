from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# Visual styling matched to reference plot
GROUP_STYLES = {
    "big diversified": {"color": "#1f77b4", "marker": "s", "size": 105},
    "big quantum":     {"color": "#d95f02", "marker": "o", "size": 110},
    "promising":       {"color": "#1b9e77", "marker": "^", "size": 120},
}

# Custom (dx, dy) point-offset tweaks (in typographic points) to prevent text collisions
LABEL_OFFSETS = {
    "IONQ":                                (0, 10),
    "GOOGLE":                              (0, 10),
    "ATOM COMPUTING":                      (0, 10),
    "IBM":                                 (0, -14),
    "RIGETTI":                             (0, -14),
    "QUANTINUUM":                          (0, 10),
    "MICROSOFT TECH LICENSING":            (0, -15),
    "ORIGIN QUANTUM COMPUTING TECH HEFEI": (-12, 11),
    "INTEL":                               (-8, -14),
    "IQM FINLAND":                         (8, -13),
    "PSIQUANTUM":                          (8, 7),
    "NEC":                                 (8, -3),
    "1QB INFORMATION TECH":                (8, -11),
    "D WAVE SYSTEMS":                      (8, -3),
    "QUANTUM MACHINES":                    (8, -3),
}


def load_quadrant_data(
    present_csv: str | Path = "present-scores.csv",
    future_csv: str | Path = "step4_future_scores_quadrant.csv",
) -> pd.DataFrame:
    """Merge Present (2015–2020) and Future (2021–2023) score tables on canonical firm key."""
    df_present = pd.read_csv(present_csv)
    df_future = pd.read_csv(future_csv)

    merged = pd.merge(
        df_present[["firm", "group", "present_score", "rank"]].rename(columns={"rank": "present_rank"}),
        df_future[["firm", "group", "internal_score", "external_score", "future_score", "rank"]].rename(
            columns={"rank": "future_rank", "group": "group_future"}
        ),
        on="firm",
        how="inner",
    )
    assert len(merged) == len(df_present) == len(df_future), "Firm mismatch between Present and Future CSVs"
    assert (merged["group"] == merged["group_future"]).all(), "Group taxonomy mismatch between CSVs"
    return merged.drop(columns=["group_future"])


def assign_quadrants(
    df: pd.DataFrame,
    x_thresh: float,
    y_thresh: float,
    labels: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Classify each firm into its strategic quadrant given (x_thresh, y_thresh)."""
    q_labels = labels or {
        "top_right":    "Leaders",
        "top_left":     "Challengers",
        "bottom_right": "Visionaries",
        "bottom_left":  "Niche Players",
    }
    out = df.copy()
    conditions = [
        (out["future_score"] >= x_thresh) & (out["present_score"] >= y_thresh),
        (out["future_score"] <  x_thresh) & (out["present_score"] >= y_thresh),
        (out["future_score"] >= x_thresh) & (out["present_score"] <  y_thresh),
        (out["future_score"] <  x_thresh) & (out["present_score"] <  y_thresh),
    ]
    choices = [
        q_labels["top_right"],
        q_labels["top_left"],
        q_labels["bottom_right"],
        q_labels["bottom_left"],
    ]
    out["quadrant"] = np.select(conditions, choices, default="Unassigned")
    return out


def generate_magic_quadrant(
    present_csv: str | Path = "present-scores.csv",
    future_csv: str | Path = "step4_future_scores_quadrant.csv",
    output_path: str | Path = "quantum_magic_quadrant.png",
    x_threshold: float | str = 50.0,       # 50.0 parity anchor, or "mean" / "median"
    y_threshold: float | str = "mean",     # "mean" (72.22), "median" (71.50), or float
    show_grid: bool = True,
    show_quadrant_labels: bool = True,
    quadrant_labels: dict[str, str] | None = None,
    dpi: int = 300,
) -> pd.DataFrame:
    """Render the Magic Quadrant scatter plot matching the reference visual style."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#000000",
        "axes.linewidth": 1.0,
    })

    df = load_quadrant_data(present_csv, future_csv)

    # Resolve divider thresholds
    x_cut = (
        df["future_score"].mean() if x_threshold == "mean"
        else df["future_score"].median() if x_threshold == "median"
        else float(x_threshold)
    )
    y_cut = (
        df["present_score"].mean() if y_threshold == "mean"
        else df["present_score"].median() if y_threshold == "median"
        else float(y_threshold)
    )

    q_names = quadrant_labels or {
        "top_right":    "LEADERS",
        "top_left":     "CHALLENGERS",
        "bottom_right": "VISIONARIES",
        "bottom_left":  "NICHE PLAYERS",
    }
    df = assign_quadrants(df, x_cut, y_cut, q_names)

    # Exact aspect ratio from visual reference (1084 x 740)
    fig, ax = plt.subplots(figsize=(10.84, 7.40), dpi=dpi)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    # Axis ranges and ticks matching reference framing
    x_min, x_max = 25.0, 68.0
    y_min, y_max = 64.5, 80.5
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks([30, 40, 50, 60])
    ax.set_yticks([65, 70, 75, 80])
    ax.tick_params(axis="both", which="major", labelsize=10, colors="#1f1f1f", length=4, width=0.8)

    # Subtle light-gray background gridlines (matching second reference variant)
    if show_grid:
        ax.grid(True, which="major", linestyle="-", linewidth=0.7, color="#ebebeb", zorder=0)

    # Dashed quadrant divider lines
    ax.axvline(x_cut, color="#808080", linestyle="--", linewidth=1.2, zorder=1)
    ax.axhline(y_cut, color="#808080", linestyle="--", linewidth=1.2, zorder=1)

    # Subtle corner quadrant headers
    if show_quadrant_labels:
        q_text_style = dict(fontsize=9.5, fontweight="bold", color="#9a9a9a", alpha=0.85, zorder=1)
        ax.text(x_max - 1.0, y_max - 0.55, q_names["top_right"],    ha="right", va="top",    **q_text_style)
        ax.text(x_min + 1.0, y_max - 0.55, q_names["top_left"],     ha="left",  va="top",    **q_text_style)
        ax.text(x_max - 1.0, y_min + 0.55, q_names["bottom_right"], ha="right", va="bottom", **q_text_style)
        ax.text(x_min + 1.0, y_min + 0.55, q_names["bottom_left"],  ha="left",  va="bottom", **q_text_style)

    # Plot points grouped by strategic cohort
    for group_name, style in GROUP_STYLES.items():
        sub = df[df["group"] == group_name]
        ax.scatter(
            sub["future_score"],
            sub["present_score"],
            c=style["color"],
            marker=style["marker"],
            s=style["size"],
            edgecolors="none",
            zorder=3,
        )

    # Annotate each firm with collision-aware offsets
    for _, row in df.iterrows():
        firm = row["firm"]
        dx, dy = LABEL_OFFSETS.get(firm, (0, 9))
        ha = "left" if dx > 4 else ("right" if dx < -4 else "center")
        va = "center" if abs(dy) <= 4 else ("bottom" if dy > 0 else "top")

        # Add a thin leader line only for dense clusters where label shifts laterally
        use_arrow = firm in {"ORIGIN QUANTUM COMPUTING TECH HEFEI", "IQM FINLAND", "INTEL"}
        arrow_props = dict(arrowstyle="-", color="#999999", lw=0.6, shrinkA=0, shrinkB=4) if use_arrow else None

        ax.annotate(
            firm,
            xy=(row["future_score"], row["present_score"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.3,
            fontweight="semibold",
            color="#111111",
            ha=ha,
            va=va,
            arrowprops=arrow_props,
            zorder=4,
        )

    # Title and axis labels
    ax.set_title(
        "Present vs. Future Strategic Positioning (2015–2020 vs. 2021–2023)",
        fontsize=12.5,
        fontweight="bold",
        color="#000000",
        pad=12,
        loc="left",
    )
    ax.set_xlabel(
        "Future Score (0–100 scale, 50% Internal PATSTAT + 50% External Execution)",
        fontsize=10.5,
        color="#111111",
        labelpad=8,
    )
    ax.set_ylabel(
        "Present Score (0–100 scale, 2015–2020)",
        fontsize=10.5,
        color="#111111",
        labelpad=8,
    )

    # Framed bottom-right legend matching reference style
    legend_handles = [
        Line2D(
            [0], [0],
            marker=style["marker"],
            color="w",
            label=group_name,
            markerfacecolor=style["color"],
            markeredgecolor="none",
            markersize=9.5,
        )
        for group_name, style in GROUP_STYLES.items()
    ]
    legend = ax.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#808080",
        framealpha=1.0,
        fontsize=9.5,
        borderpad=0.65,
        labelspacing=0.55,
        handletextpad=0.6,
    )
    legend.get_frame().set_linewidth(0.8)

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return df.sort_values(["quadrant", "future_score"], ascending=[True, False])


if __name__ == "__main__":
    quadrant_df = generate_magic_quadrant(
        present_csv="present-scores.csv",
        future_csv="step4_future_scores_quadrant.csv",
        output_path="quantum_magic_quadrant.png",
        x_threshold=50.0,
        y_threshold="mean",
    )
    print(quadrant_df[["firm", "group", "present_score", "future_score", "quadrant"]].to_string(index=False))