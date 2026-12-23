from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from interscale.evaluation import _get_Z
from interscale.pl._utils import CLASS_COLORS, Frame, figure_frame


def latent_correlation(
    adata,
    *,
    z_key="_global_emb",
    vmax=1.0,
    cmap="BrBG_r",
    figsize=(10, 10),
    label_fontsize=8,
    title=None,
    method="average",
    metric="correlation",
    show=True,
):
    """
    Clustermap of Corr(Z) for embedding dimensions.
    """
    Z = _get_Z(adata, z_key)
    C = np.corrcoef(Z, rowvar=False)

    labels = [f"{i}" for i in range(C.shape[0])]

    g = sns.clustermap(
        C,
        dendrogram_ratio=(0.08, 0.08),
        cmap=cmap,
        vmin=-vmax,
        vmax=vmax,
        figsize=figsize,
        method=method,
        metric=metric,
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": "correlation"},
    )

    # Rotate and resize tick labels
    g.ax_heatmap.set_xticklabels(g.ax_heatmap.get_xticklabels(), rotation=90, fontsize=label_fontsize)

    g.ax_heatmap.set_yticklabels(g.ax_heatmap.get_yticklabels(), rotation=0, fontsize=label_fontsize)

    g.ax_heatmap.set_xlabel("latent dim")
    g.ax_heatmap.set_ylabel("latent dim")
    # g.ax_heatmap.set_title(title or f"Correlation of {z_key}", pad=12)

    plt.tight_layout()

    if show:
        plt.show()

    return g


@figure_frame(figsize=(8.0, 4.5), despine=())
def dim_importance_elbow(results, *, fontsize=12, title=None, frame: Frame):
    """Plot dimension importance elbow plot with cumulative cutoff.

    Parameters
    ----------
    results : dict
        Dictionary returned from calculate_dim_importance().
    fontsize : int
        Font size for labels.
    title : str, optional
        Plot title. If None, auto-generated.
    {frame_params}

    Returns
    -------
    The axes if ``show = False``, otherwise ``None``.
    """
    y_plot = results["y_plot"]
    dim_plot = results["dim_plot"]
    cutoff_x = results["cutoff_x"]
    cutoff_idx = results["cutoff_idx"]
    n_dims_left = results["n_dims_left"]
    dims_left = results["dims_left"]
    cumulative_cutoff = results["cumulative_cutoff"]
    mode = results["mode"]
    s_key = results["s_key"]
    z_key = results["z_key"]
    use_ratio = results["use_ratio"]
    spacing = results["spacing"]

    ylab = "Importance ratio (std-expr)" if use_ratio else "Importance (std-expr)"

    K = len(y_plot)
    x = np.arange(K) * spacing

    ax = frame.axes()
    ax.plot(x, y_plot, marker="o", linewidth=1)

    ax.set_xticks(x)
    ax.set_xticklabels(dim_plot.astype(str), rotation=45, ha="right", fontsize=fontsize - 1)

    # cutoff line only if visible
    if cutoff_x is not None and cutoff_idx < K:
        ax.axvline(
            x=cutoff_x,
            linestyle="--",
            linewidth=1,
            color="red",
            label=f"{int(cumulative_cutoff * 100)}% cumulative",
        )
        ax.legend(fontsize=fontsize - 2, loc="best")

    if title is None:
        title = f"Elbow (std-expr, {mode}): {s_key} + Corr({z_key})"

    ax.set_title(title, fontsize=fontsize + 1)
    ax.set_xlabel("Embedding dim (sorted)", fontsize=fontsize)
    ax.set_ylabel(ylab, fontsize=fontsize)
    ax.tick_params(axis="both", labelsize=fontsize - 1)
    ax.grid(False)

    # Print cutoff info
    if n_dims_left is not None:
        print(f"\n{int(cumulative_cutoff * 100)}% cumulative variance reached with {n_dims_left} dimensions:")
        print("Embedding dimensions (sorted by importance):")
        print(dims_left.tolist())


@figure_frame(figsize=(10.0, 10.0), despine=(), colors=CLASS_COLORS)
def gene_ranks(
    merged_df: pd.DataFrame,
    *,
    top_n: int = 5,
    legend_kw: Mapping[str, object] | None = None,
    frame: Frame,
):
    """Plot gene ranks comparing local and global model predictions.

    Creates a scatter plot visualizing the ranking relationships between local and global
    model predictions, highlighting top genes in various categories.

    Parameters
    ----------
    merged_df : pd.DataFrame
        DataFrame with columns: gene, Local Rank, Global Rank, Rank Difference, Avg Rank
    top_n : int, optional
        Number of top genes to highlight in each category. Defaults to 5.
    legend_kw : Mapping, optional
        Extra arguments for ``ax.legend``, e.g. ``{"loc": "center left", "bbox_to_anchor": (1.0, 0.5)}``
        to put the legend outside the axes, to the right.
    {frame_params}

    Returns
    -------
    The axes if ``show = False``, otherwise ``None``.
    """
    color_local, color_global = frame.colors["local"], frame.colors["global"]
    fontsize, legend_fontsize = 14, 12

    # Get top_n genes in each category
    top_local_genes = merged_df.nlargest(top_n, "Rank Difference")  # local rank above global rank
    top_global_genes = merged_df.nsmallest(top_n, "Rank Difference")  # global rank above local rank
    top_best_genes = merged_df.nlargest(top_n, "Avg Rank")  # Best overall predicted genes

    # Plot all genes
    ax = frame.axes()
    ax.scatter(
        merged_df["Local Rank"], merged_df["Global Rank"], alpha=0.6, label="All Genes", color=frame.colors["other"]
    )

    # Plot and label top local genes
    ax.scatter(top_local_genes["Local Rank"], top_local_genes["Global Rank"], color=color_local, label="Top Local")
    for _, row in top_local_genes.iterrows():
        ax.text(row["Local Rank"], row["Global Rank"], row["gene"], fontsize=fontsize - 4, color=color_local)

    # Plot and label top global genes
    ax.scatter(top_global_genes["Local Rank"], top_global_genes["Global Rank"], color=color_global, label="Top Global")
    for _, row in top_global_genes.iterrows():
        ax.text(row["Local Rank"], row["Global Rank"], row["gene"], fontsize=fontsize - 4, color=color_global)

    # Plot and label best-predicted genes
    ax.scatter(top_best_genes["Local Rank"], top_best_genes["Global Rank"], color="green", label="Best Predicted")
    for _, row in top_best_genes.iterrows():
        ax.text(row["Local Rank"], row["Global Rank"], row["gene"], fontsize=fontsize - 4, color="green")

    # Reference diagonal
    min_rank, max_rank = (
        merged_df[["Local Rank", "Global Rank"]].values.min(),
        merged_df[["Local Rank", "Global Rank"]].values.max(),
    )
    ax.plot([min_rank, max_rank], [min_rank, max_rank], "r--", label="Equal Ranking (y=x)")

    # Labels and legend
    ax.set_xlabel("Local Model Rank", fontsize=fontsize)
    ax.set_ylabel("Global Model Rank", fontsize=fontsize)
    ax.set_title(
        "Gene Prediction Rank: Local vs. Global",
        fontsize=fontsize,
        fontweight="bold",
    )
    ax.legend(**{"fontsize": legend_fontsize, **(legend_kw or {})})
