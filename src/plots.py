"""Helpers de visualización consistentes para EDA y diagnóstico pre-clustering."""

from __future__ import annotations

from pathlib import Path

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

MACRO_PALETTE = {
    "Centro (CAO)": "#D62728",
    "Anillo Tradicional": "#4C78A8",
    "Nuevo Moscú (NAO/TAO)": "#2CA02C",
    "Exclave (ZelAO)": "#FF7F0E",
}


def set_plot_style() -> None:
    """Configura un estilo limpio y legible para todas las figuras."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
        }
    )


def _maybe_save(fig: plt.Figure, save_path: Path | None) -> None:
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")


def _categorical_color_map(categories: pd.Index) -> dict[str, object]:
    if set(map(str, categories)) <= set(MACRO_PALETTE.keys()):
        return {str(c): MACRO_PALETTE[str(c)] for c in categories}
    palette = sns.color_palette("tab10", n_colors=max(len(categories), 1))
    return {str(c): palette[idx % len(palette)] for idx, c in enumerate(categories)}


def plot_univariate_numeric_grid(
    df: pd.DataFrame, cols: list[str], save_path: Path | None = None
) -> None:
    """Histograma + KDE con media y mediana marcadas para variables numéricas."""
    n = len(cols)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.6 * nrows))
    axes_flat = np.ravel(axes)
    for ax, col in zip(axes_flat, cols):
        s = df[col].dropna()
        sns.histplot(s, bins=40, kde=True, stat="density", ax=ax, color="#4C78A8", alpha=0.55)
        ax.axvline(s.mean(), color="#E45756", linestyle="--", linewidth=1.4, label=f"media={s.mean():.1f}")
        ax.axvline(s.median(), color="#2CA02C", linestyle="-", linewidth=1.4, label=f"mediana={s.median():.1f}")
        ax.set_title(f"{col} (skew={stats.skew(s):.2f})")
        ax.set_ylabel("densidad")
        ax.legend(fontsize=8)
    for ax in axes_flat[n:]:
        ax.axis("off")
    fig.suptitle("Distribución univariada: Histograma + KDE (media vs mediana)", y=1.01)
    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_box_and_violin_grid(
    df: pd.DataFrame, cols: list[str], save_path: Path | None = None
) -> None:
    """Compara boxplot y violín horizontal para detectar colas, bimodalidades y asimetría."""
    fig, axes = plt.subplots(len(cols), 2, figsize=(13, 2.5 * len(cols)))
    axes = np.atleast_2d(axes)
    for row_axes, col in zip(axes, cols):
        s = df[col].dropna()
        sns.boxplot(x=s, ax=row_axes[0], color="#72B7B2", fliersize=2)
        row_axes[0].set_title(f"Boxplot — {col}")
        sns.violinplot(x=s, ax=row_axes[1], color="#F58518", inner="quartile")
        row_axes[1].set_title(f"Violín (densidad + cuartiles) — {col}")
    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_raw_vs_log_qq(
    df: pd.DataFrame, pairs: list[tuple[str, str]], save_path: Path | None = None
) -> None:
    """Compara variable cruda vs log1p mostrando histograma + campana normal y QQ-plot para ambas."""
    fig, axes = plt.subplots(len(pairs), 4, figsize=(18.5, 3.6 * len(pairs)))
    axes = np.atleast_2d(axes)
    for row_axes, (raw_col, label) in zip(axes, pairs):
        raw = df[raw_col].dropna().to_numpy(dtype=float)
        log_vals = np.log1p(raw)

        for ax, vals, title in [
            (row_axes[0], raw, f"{label}: crudo (skew={stats.skew(raw):.2f})"),
            (row_axes[2], log_vals, f"{label}: log1p (skew={stats.skew(log_vals):.2f})"),
        ]:
            ax.hist(vals, bins=45, density=True, color="#B3CDE3", edgecolor="white")
            xs = np.linspace(vals.min(), vals.max(), 250)
            ax.plot(xs, stats.norm.pdf(xs, vals.mean(), vals.std()), color="#E45756", linewidth=1.8)
            ax.set_title(title)

        for ax, vals, title in [
            (row_axes[1], raw, f"QQ-Plot crudo ({raw_col})"),
            (row_axes[3], log_vals, f"QQ-Plot log1p({raw_col})"),
        ]:
            stats.probplot(vals, dist="norm", plot=ax)
            ax.set_title(title)
            ax.get_lines()[0].set_markersize(2.2)
            ax.get_lines()[0].set_alpha(0.5)
    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_categorical_bars(
    df: pd.DataFrame,
    cat_limits: dict[str, int | None],
    orders: dict[str, list[str]] | None = None,
    save_path: Path | None = None,
) -> None:
    """Barras horizontales con conteos y porcentajes (evita gráficos de torta)."""
    n = len(cat_limits)
    nrows = int(np.ceil(n / 2))
    fig, axes = plt.subplots(nrows, 2, figsize=(15, 3.4 * nrows))
    axes_flat = np.ravel(axes)
    total = len(df)
    orders = orders or {}
    for ax, (col, topn) in zip(axes_flat, cat_limits.items()):
        vc = df[col].astype(str).value_counts()
        if col in orders:
            ord_vals = [str(o) for o in orders[col] if str(o) in vc.index]
            vc_plot = vc.reindex(ord_vals)[::-1]
        else:
            if topn is not None:
                vc = vc.head(topn)
            vc_plot = vc.sort_values()
        max_w = float(vc_plot.max())
        vc_plot.plot.barh(ax=ax, color="#4C78A8")
        for patch in ax.patches:
            w = patch.get_width()
            ax.text(
                w + max_w * 0.015,
                patch.get_y() + patch.get_height() / 2.0,
                f"{int(w):,} ({100 * w / total:.1f}%)",
                va="center",
                fontsize=8,
            )
        ax.set_xlim(0, max_w * 1.28)
        ax.set_title(f"{col} ({df[col].nunique()} únicos)")
        ax.set_xlabel("casos")
    for ax in axes_flat[n:]:
        ax.axis("off")
    fig.suptitle("Univariado categórico y discreto (barras desde 0)", y=1.01)
    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_bivariate_scatter_lowess(
    df: pd.DataFrame,
    cols: list[str],
    target: str,
    sample_n: int = 4000,
    seed: int = 42,
    save_path: Path | None = None,
) -> None:
    """Dispersión con recta lineal vs curva LOWESS para detectar no linealidades."""
    sample = df.sample(min(sample_n, len(df)), random_state=seed)
    nrows = int(np.ceil(len(cols) / 2))
    fig, axes = plt.subplots(nrows, 2, figsize=(13.5, 4.3 * nrows))
    axes_flat = np.ravel(axes)
    handles = [
        Line2D([0], [0], color="#7F7F7F", linestyle="--", linewidth=1.8, label="ajuste lineal"),
        Line2D([0], [0], color="#E45756", linestyle="-", linewidth=2.1, label="LOWESS"),
    ]
    for ax, col in zip(axes_flat, cols):
        sns.scatterplot(
            data=sample,
            x=col,
            y=target,
            alpha=0.25,
            s=14,
            color="#4C78A8",
            ax=ax,
            edgecolor=None,
        )
        sns.regplot(
            data=sample,
            x=col,
            y=target,
            scatter=False,
            color="#7F7F7F",
            line_kws={"linestyle": "--", "linewidth": 1.6},
            ax=ax,
        )
        sns.regplot(
            data=sample,
            x=col,
            y=target,
            scatter=False,
            lowess=True,
            color="#E45756",
            line_kws={"linewidth": 2.0},
            ax=ax,
        )
        r_p = df[col].corr(df[target], method="pearson")
        r_s = df[col].corr(df[target], method="spearman")
        ax.set_title(f"{col} vs {target} (Pearson={r_p:+.2f}, Spearman={r_s:+.2f})")
        ax.legend(handles=handles, fontsize=8, loc="best")
    for ax in axes_flat[len(cols):]:
        ax.axis("off")
    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_pearson_vs_spearman_comparison(
    corr_pearson: pd.DataFrame,
    corr_spearman: pd.DataFrame,
    pairs_df: pd.DataFrame,
    save_path: Path | None = None,
) -> None:
    """Compara Pearson vs Spearman (heatmaps, diferencia |Spearman|-|Pearson| y dispersión de pares)."""
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 13))

    sns.heatmap(
        corr_pearson,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        annot_kws={"size": 7.5},
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Correlación Lineal (Pearson r)")

    sns.heatmap(
        corr_spearman,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        annot_kws={"size": 7.5},
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Correlación Monotónica (Spearman ρ)")

    diff_mat = corr_spearman.abs() - corr_pearson.abs()
    lim = max(0.15, float(diff_mat.abs().to_numpy().max()))
    sns.heatmap(
        diff_mat,
        annot=True,
        fmt="+.2f",
        cmap="PuOr_r",
        center=0,
        vmin=-lim,
        vmax=lim,
        square=True,
        annot_kws={"size": 7.5},
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("Diferencia |Spearman| − |Pearson| (>0 indica relación monotónica no lineal)")

    ax_sc = axes[1, 1]
    ax_sc.scatter(
        pairs_df["abs_pearson"],
        pairs_df["abs_spearman"],
        c=pairs_df["diff_abs_spearman_pearson"],
        cmap="PuOr_r",
        vmin=-lim,
        vmax=lim,
        s=55,
        edgecolors="#333333",
        linewidth=0.5,
        alpha=0.9,
    )
    ax_sc.plot([0, 1], [0, 1], linestyle="--", color="#555555", linewidth=1.3, label="|ρ| = |r| (linealidad)")
    top_div = pairs_df.reindex(
        pairs_df["diff_abs_spearman_pearson"].abs().sort_values(ascending=False).index
    ).head(6)
    placed_pts: list[tuple[float, float]] = []
    for _, row in top_div.iterrows():
        px, py = float(row["abs_pearson"]), float(row["abs_spearman"])
        ty = py + 0.045 if py >= px else py - 0.06
        for ox, oy in placed_pts:
            if abs(px - ox) < 0.16 and abs(ty - oy) < 0.055:
                ty += 0.055 if ty >= oy else -0.055
        placed_pts.append((px, ty))
        tx = min(0.99, px - 0.02) if px > 0.72 else max(0.03, px - 0.04)
        ha_align = "right" if px > 0.72 else "left"
        ax_sc.annotate(
            f"{row['var_a']} × {row['var_b']}",
            xy=(px, py),
            xytext=(tx, min(0.98, max(0.04, ty))),
            ha=ha_align,
            fontsize=7.5,
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "#888888", "alpha": 0.88, "lw": 0.5},
            arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.6},
        )
    ax_sc.set_xlim(-0.02, 1.03)
    ax_sc.set_ylim(-0.02, 1.05)
    ax_sc.set_xlabel("|Pearson r|")
    ax_sc.set_ylabel("|Spearman ρ|")
    ax_sc.set_title("Relación entre |Pearson| y |Spearman| por par de variables")
    ax_sc.legend(fontsize=8.5, loc="lower right")

    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_geospatial_moscow(
    df: pd.DataFrame, target: str, save_path: Path | None = None
) -> None:
    """Grilla 2x2 lon vs lat: alquiler (log_rent), regímenes, metro y okrugs."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2))

    # [0, 0] Alquiler mensual en escala logarítmica
    sc0 = axes[0, 0].scatter(
        df["lon"], df["lat"], c=df[target], cmap="viridis", s=6, alpha=0.45
    )
    plt.colorbar(sc0, ax=axes[0, 0], label=target, fraction=0.046, pad=0.03)
    axes[0, 0].set_title("Mapa espacial por alquiler (log_rent)")
    axes[0, 0].set_ylabel("latitud")

    # [0, 1] Regímenes geográficos (macro_region)
    sample_geo = df.sample(min(7000, len(df)), random_state=42)
    for region, color in MACRO_PALETTE.items():
        sub = sample_geo[sample_geo["macro_region"] == region]
        axes[0, 1].scatter(
            sub["lon"],
            sub["lat"],
            s=10,
            alpha=0.65,
            color=color,
            label=region,
        )
    axes[0, 1].set_title("Regímenes geográficos (Centro, Anillo, Nuevo Moscú, ZelAO)")
    axes[0, 1].legend(fontsize=8.5, loc="lower left", markerscale=1.4, frameon=True)

    # [1, 0] Accesibilidad al metro
    sc2 = axes[1, 0].scatter(
        df["lon"],
        df["lat"],
        c=np.log1p(df["metro_distance_min"]),
        cmap="magma_r",
        s=6,
        alpha=0.45,
    )
    plt.colorbar(sc2, ax=axes[1, 0], label="log1p(metro_distance_min)", fraction=0.046, pad=0.03)
    axes[1, 0].set_title("Accesibilidad al metro sobre el mapa")
    axes[1, 0].set_xlabel("longitud")
    axes[1, 0].set_ylabel("latitud")

    # [1, 1] 11 okrugs con etiqueta en la mediana espacial de cada uno
    okrugs = sorted(df["okrug"].unique())
    okrug_palette = sns.color_palette("tab20", n_colors=len(okrugs))
    for idx, ok in enumerate(okrugs):
        sub = df[df["okrug"] == ok]
        axes[1, 1].scatter(
            sub["lon"],
            sub["lat"],
            s=7,
            alpha=0.55,
            color=okrug_palette[idx],
            label=f"{ok} (n={len(sub):,})",
        )
        cx, cy = sub["lon"].median(), sub["lat"].median()
        axes[1, 1].text(
            cx,
            cy,
            ok,
            fontsize=8,
            weight="bold",
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "#444444", "alpha": 0.85, "lw": 0.6},
        )
    axes[1, 1].set_title("Mapa de Moscú por okrug (11 agrupaciones)")
    axes[1, 1].set_xlabel("longitud")
    axes[1, 1].legend(fontsize=7.5, loc="lower left", ncol=2, markerscale=1.5, frameon=True)

    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_2d_embeddings_panel(
    embeddings: dict[str, np.ndarray],
    color_values: pd.Series,
    color_title: str,
    is_categorical: bool = True,
    save_path: Path | None = None,
) -> None:
    """Grilla 2D para comparar múltiples técnicas (PCA y t-SNE)."""
    n = len(embeddings)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.4 * nrows))
    axes_flat = np.ravel(axes)

    cats = pd.Categorical(color_values) if is_categorical else None
    cmap_dict = _categorical_color_map(cats.categories) if cats is not None else {}

    for ax, (name, coords) in zip(axes_flat, embeddings.items()):
        if cats is not None:
            for cat in cats.categories:
                mask = cats == cat
                ax.scatter(
                    coords[mask, 0],
                    coords[mask, 1],
                    s=10,
                    alpha=0.55,
                    color=cmap_dict[str(cat)],
                    label=str(cat),
                )
            if name == next(iter(embeddings)):
                ax.legend(fontsize=7.5, markerscale=1.4, loc="best", frameon=True)
        else:
            sc = ax.scatter(
                coords[:, 0], coords[:, 1], c=color_values, cmap="viridis", s=10, alpha=0.55
            )
            plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(name)
        ax.set_xlabel("dim 1")
        ax.set_ylabel("dim 2")

    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.suptitle(f"Proyecciones 2D coloreadas por {color_title}", y=1.01)
    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_cleaning_diagnostics(
    clean_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target: str,
    log_target: str,
    save_path: Path | None = None,
) -> None:
    """Visualiza extremos por macro-región y equilibrio de estratificación train vs test."""
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))

    # Panel 1: Dónde viven las colas extremas (conservadas y segmentadas)
    q99_rent = float(clean_df[target].quantile(0.99))
    q99_metro = float(clean_df["metro_distance_min"].quantile(0.99))
    tail_mask = (clean_df[target] >= q99_rent) | (clean_df["metro_distance_min"] >= q99_metro)
    body = clean_df.loc[~tail_mask].sample(min(5000, int((~tail_mask).sum())), random_state=42)
    vis = pd.concat([body, clean_df.loc[tail_mask]], axis=0)
    for region, color in MACRO_PALETTE.items():
        sub = vis[vis["macro_region"] == region]
        axes[0].scatter(
            sub["metro_distance_min"],
            sub[target] / 1000.0,
            s=12,
            alpha=0.55,
            color=color,
            label=region,
        )
    axes[0].axhline(q99_rent / 1000.0, color="#333333", ls="--", lw=1.0, label="p99 alquiler")
    axes[0].axvline(q99_metro, color="#777777", ls=":", lw=1.1, label="p99 dist. metro")
    axes[0].set_title("Extremos por régimen (sin recorte de colas)")
    axes[0].set_xlabel("metro_distance_min (min)")
    axes[0].set_ylabel("alquiler mensual (miles de RUB)")
    axes[0].legend(fontsize=8, loc="upper right", frameon=True)

    # Panel 2: Proporción por okrug en train vs test
    tr_pct = 100.0 * train_df["okrug"].value_counts(normalize=True)
    te_pct = 100.0 * test_df["okrug"].value_counts(normalize=True)
    ok_order = tr_pct.sort_values().index
    y = np.arange(len(ok_order))
    h = 0.38
    axes[1].barh(y - h / 2, tr_pct.reindex(ok_order).to_numpy(), height=h, color="steelblue", label=f"train (n={len(train_df):,})")
    axes[1].barh(y + h / 2, te_pct.reindex(ok_order).to_numpy(), height=h, color="#ff7f0e", alpha=0.85, label=f"test (n={len(test_df):,})")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(ok_order)
    axes[1].set_xlim(left=0)
    axes[1].set_title("Estratificación por okrug (% en train vs test)")
    axes[1].set_xlabel("porcentaje (%)")
    axes[1].legend(fontsize=8.5, loc="lower right", frameon=True)

    # Panel 3: Distribución del target log_rent entre train y test
    sns.kdeplot(train_df[log_target], ax=axes[2], color="steelblue", lw=2.2, label="train")
    sns.kdeplot(test_df[log_target], ax=axes[2], color="#ff7f0e", lw=2.0, ls="--", label="test")
    axes[2].set_title("Distribución de log_rent: train vs test")
    axes[2].set_xlabel(log_target)
    axes[2].set_ylabel("densidad")
    axes[2].legend(fontsize=8.5, loc="upper right", frameon=True)

    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_fe_transformations(
    univar_forms: pd.DataFrame,
    step_df: pd.DataFrame,
    prog_df: pd.DataFrame,
    save_path: Path | None = None,
) -> None:
    """Visualiza reducción de skew, saltos no uniformes de ordinales y CV RMSE (±1 SE) + BIC por bloque."""
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.2))

    # Panel 1: Comparativa de skew cruda vs log1p vs sqrt
    vars_list = list(univar_forms["variable"])
    x = np.arange(len(vars_list))
    w = 0.25
    for idx, (col, label, col_c) in enumerate(
        [("skew_cruda", "cruda", "#d62728"), ("skew_log1p", "log1p", "#1f77b4"), ("skew_sqrt", "sqrt", "#2ca02c")]
    ):
        axes[0].bar(x + (idx - 1) * w, univar_forms[col], width=w, color=col_c, alpha=0.88, label=label)
    axes[0].axhline(0.0, color="#333333", lw=0.9)
    axes[0].axhspan(-0.5, 0.5, color="#e8f5e9", alpha=0.45, zorder=0, label="zona simétrica [-0.5, 0.5]")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["total_area", "to_center_km", "metro_dist_min"])
    axes[0].set_ylim(-0.68, 2.75)
    axes[0].set_title("Asimetría (skew) por forma funcional")
    axes[0].set_ylabel("skewness en train")
    axes[0].legend(fontsize=8, loc="upper left", ncol=2, frameon=True)

    # Panel 2: Saltos consecutivos de log_rent en rooms y renovation
    jumps = step_df.dropna(subset=["salto_vs_anterior"]).copy()
    jumps["etiqueta"] = jumps["variable"] + ": " + jumps["nivel"]
    pal = ["steelblue" if v == "rooms" else "#ff7f0e" for v in jumps["variable"]]
    yb = np.arange(len(jumps))
    bars = axes[1].barh(yb, jumps["salto_vs_anterior"], color=pal, alpha=0.88)
    for bar, val in zip(bars, jumps["salto_vs_anterior"]):
        axes[1].text(val + 0.004, bar.get_y() + bar.get_height() / 2, f"+{val:.3f}", va="center", fontsize=8.5)
    axes[1].set_yticks(yb)
    axes[1].set_yticklabels(jumps["etiqueta"])
    axes[1].set_xlim(0, float(jumps["salto_vs_anterior"].max()) * 1.25)
    axes[1].invert_yaxis()
    axes[1].set_title("Saltos desiguales de log_rent entre niveles")
    axes[1].set_xlabel("Δ media de log_rent vs nivel previo")

    # Panel 3: Diagnóstico de error CV (± 1 SE) y BIC por bloque candidato
    short_labels = ["Núcleo (p=38)", "+ Estructura (p=40)", "+ Temporal (p=43)", "+ Contexto (p=45)"]
    yp = np.arange(len(prog_df))
    rmses = prog_df["CV_RMSE"].to_numpy()
    ses = prog_df["CV_RMSE_SE"].to_numpy()
    bics = prog_df["BIC"].to_numpy()
    min_idx = int(np.argmin(rmses))
    one_se_limit = float(rmses[min_idx] + ses[min_idx])

    pbars = axes[2].barh(yp, rmses, xerr=ses, color="#2ca02c", alpha=0.82, capsize=4, ecolor="#111111")
    axes[2].axvline(one_se_limit, color="#d62728", ls="--", lw=1.2, label=f"Límite +1 SE ({one_se_limit:.4f})")
    xmin = float(rmses.min()) - 0.008
    xmax = float(rmses.max()) + 0.0155
    axes[2].set_xlim(xmin, xmax)
    for bar, val, se, bic in zip(pbars, rmses, ses, bics):
        axes[2].text(
            val + se + 0.0007,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f} | BIC {bic:,.0f}",
            va="center",
            fontsize=8.2,
        )
    axes[2].set_yticks(yp)
    axes[2].set_yticklabels(short_labels)
    axes[2].invert_yaxis()
    axes[2].set_title("Error CV (± 1 SE) y BIC por bloque del pool")
    axes[2].set_xlabel("CV RMSE en log_rent (5-fold)")
    axes[2].legend(fontsize=8.2, loc="lower right", frameon=True)

    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_fe_selection_vif(
    vifs: pd.Series, train_df: pd.DataFrame, save_path: Path | None = None
) -> None:
    """Visualiza el VIF máximo tras Selection y la colinealidad exacta de proxies distritales."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))

    # Panel 1: Top 15 VIF en FEATURES_SUPERVISED
    top_v = vifs.head(15)
    yv = np.arange(len(top_v))
    bars = axes[0].barh(yv, top_v.to_numpy(), color="steelblue", alpha=0.88)
    for bar, val in zip(bars, top_v.to_numpy()):
        axes[0].text(val + 0.08, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=8)
    axes[0].axvline(5.0, color="#ff7f0e", ls="--", lw=1.2, label="Umbral referencia VIF = 5")
    axes[0].set_yticks(yv)
    axes[0].set_yticklabels(top_v.index, fontsize=8.5)
    axes[0].set_xlim(0, max(5.6, float(top_v.max()) * 1.18))
    axes[0].invert_yaxis()
    axes[0].set_title("Top 15 VIF de la matriz supervisada (train)")
    axes[0].set_xlabel("VIF")
    axes[0].legend(fontsize=8.5, loc="lower right", frameon=True)

    # Panel 2: Proxy exacto secondary_price_per_sqm vs rental_price_per_sqm_monthly
    sample_p = train_df.sample(min(3000, len(train_df)), random_state=42)
    x_v = sample_p["rental_price_per_sqm_monthly"]
    y_v = sample_p["secondary_price_per_sqm"] / 1000.0
    axes[1].scatter(x_v, y_v, s=12, alpha=0.5, color="#d62728")
    r_val = float(train_df["secondary_price_per_sqm"].corr(train_df["rental_price_per_sqm_monthly"]))
    axes[1].set_title(f"Proxy distrital exacto: secondary ≈ 240 × rental (r = {r_val:.6f})")
    axes[1].set_xlabel("rental_price_per_sqm_monthly (RUB/m²)")
    axes[1].set_ylabel("secondary_price_per_sqm (miles RUB/m²)")

    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()
