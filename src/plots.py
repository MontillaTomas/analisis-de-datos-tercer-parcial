"""Helpers de visualización consistentes para EDA y diagnóstico pre-clustering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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


CLUSTER_PALETTE = ["#D62728", "#FF7F0E", "#2CA02C", "#1F77B4", "#9467BD", "#8C564B"]


def plot_clustering_k_criteria(
    crit_df: pd.DataFrame, chosen_k: int = 5, save_path: Path | None = None
) -> None:
    """Grilla 2x3 con los 7 criterios de selección de K sobre Mkt_3D."""
    fig, axes = plt.subplots(2, 3, figsize=(18.0, 9.6))
    k_all = crit_df["K"].to_numpy()
    sub2 = crit_df[crit_df["K"] >= 2]
    k2 = sub2["K"].to_numpy()

    # [0,0] Codo: WCSS (↓) + % BSS/TSS (↑)
    ax0 = axes[0, 0]
    ax0.plot(k_all, crit_df["WCSS"] / 1000.0, "o-", color="#1F77B4", lw=2.0, label="WCSS (miles, ↓)")
    ax0.axvline(chosen_k, color="#D62728", ls="--", lw=1.2, alpha=0.8)
    ax0_r = ax0.twinx()
    ax0_r.spines["top"].set_visible(False)
    ax0_r.plot(k_all, crit_df["BSS_TSS_pct"], "s--", color="#FF7F0E", lw=1.6, label="% BSS / TSS (↑)")
    ax0.set_title("1. Codo: WCSS (↓) y BSS/TSS (↑) — buscar quiebre")
    ax0.set_xlabel("Número de clústeres K")
    ax0.set_ylabel("WCSS (miles, ↓ mejor)", color="#1F77B4")
    ax0_r.set_ylabel("Varianza explicada BSS/TSS (%, ↑ mejor)", color="#FF7F0E")
    h1, l1 = ax0.get_legend_handles_labels()
    h2, l2 = ax0_r.get_legend_handles_labels()
    ax0.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right", frameon=True)

    # [0,1] Silueta media (↑) + % puntos negativos (↓)
    ax1 = axes[0, 1]
    ax1.plot(k2, sub2["silhouette"], "o-", color="#2CA02C", lw=2.0, label="Silueta media (↑ mejor)")
    ax1.axvline(chosen_k, color="#D62728", ls="--", lw=1.2, alpha=0.8)
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(k2, sub2["neg_sil_pct"], "s--", color="#D62728", lw=1.6, label="% s(i) < 0 (↓ mejor)")
    ax1.set_title("2. Silueta media (↑ mejor) y % en disputa (↓ mejor)")
    ax1.set_xlabel("Número de clústeres K")
    ax1.set_ylabel("Silueta promedio (↑ mejor)", color="#2CA02C")
    ax1_r.set_ylabel("Puntos con s(i) < 0 (%, ↓ mejor)", color="#D62728")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right", frameon=True)

    # [0,2] Calinski-Harabasz (↑) y Davies-Bouldin (↓)
    ax2 = axes[0, 2]
    ax2.plot(k2, sub2["calinski_harabasz"] / 1000.0, "o-", color="#9467BD", lw=2.0, label="Calinski-Harabasz (miles, ↑ mejor)")
    ax2.axvline(chosen_k, color="#D62728", ls="--", lw=1.2, alpha=0.8)
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(k2, sub2["davies_bouldin"], "s--", color="#8C564B", lw=1.6, label="Davies-Bouldin (↓ mejor)")
    ax2.set_title("3–4. Calinski-Harabasz (↑ mejor) y Davies-Bouldin (↓ mejor)")
    ax2.set_xlabel("Número de clústeres K")
    ax2.set_ylabel("Calinski-Harabasz (miles, ↑ mejor)", color="#9467BD")
    ax2_r.set_ylabel("Davies-Bouldin (↓ mejor)", color="#8C564B")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right", frameon=True)

    # [1,0] Estadístico Gap ± sK (↑)
    ax3 = axes[1, 0]
    ax3.errorbar(
        k_all,
        crit_df["gap"],
        yerr=crit_df["gap_sK"],
        fmt="o-",
        color="#1F77B4",
        ecolor="#444444",
        capsize=3.5,
        lw=2.0,
        label="Gap(K) ± s_K",
    )
    row_c = crit_df.loc[crit_df["K"] == chosen_k].iloc[0]
    ax3.scatter([chosen_k], [row_c["gap"]], s=140, color="#D62728", zorder=5, label=f"Máximo + regla 1-SE: K={chosen_k}")
    ax3.axvline(chosen_k, color="#D62728", ls="--", lw=1.2, alpha=0.8)
    ax3.set_title("5. Estadístico Gap (↑ mayor es mejor, regla 1-SE)")
    ax3.set_xlabel("Número de clústeres K")
    ax3.set_ylabel("Gap(K) (↑ mejor)")
    ax3.legend(fontsize=8.2, loc="lower right", frameon=True)

    # [1,1] Estabilidad Bootstrap ARI (↑) y APN (↓)
    ax4 = axes[1, 1]
    ax4.errorbar(
        k2,
        sub2["ari_boot_mean"],
        yerr=sub2["ari_boot_std"],
        fmt="o-",
        color="#2CA02C",
        capsize=3.5,
        lw=2.0,
        label="ARI bootstrap (↑ mejor)",
    )
    ax4.axvline(chosen_k, color="#D62728", ls="--", lw=1.2, alpha=0.8)
    ax4_r = ax4.twinx()
    ax4_r.spines["top"].set_visible(False)
    ax4_r.plot(k2, sub2["apn_boot"] * 100.0, "s--", color="#FF7F0E", lw=1.6, label="% no-solape APN (↓ mejor)")
    ax4.set_title("6. Estabilidad Bootstrap: ARI (↑ mejor) y APN (↓ mejor)")
    ax4.set_xlabel("Número de clústeres K")
    ax4.set_ylabel("ARI promedio (↑ mejor)", color="#2CA02C")
    ax4_r.set_ylabel("APN (% cambio etiqueta, ↓ mejor)", color="#FF7F0E")
    h1, l1 = ax4.get_legend_handles_labels()
    h2, l2 = ax4_r.get_legend_handles_labels()
    ax4.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right", frameon=True)

    # [1,2] Criterios BIC y AIC (↓)
    ax5 = axes[1, 2]
    ax5.plot(k_all, crit_df["bic"] / 1000.0, "o-", color="#D62728", lw=2.0, label="BIC (miles, ↓ mejor)")
    ax5.plot(k_all, crit_df["aic"] / 1000.0, "s--", color="#9467BD", lw=1.6, label="AIC (miles, ↓ mejor)")
    ax5.axvline(chosen_k, color="#D62728", ls="--", lw=1.2, alpha=0.8)
    ax5.set_title("7. Criterios BIC y AIC (↓ menor es mejor)")
    ax5.set_xlabel("Número de clústeres K")
    ax5.set_ylabel("Criterio de información (miles, ↓ mejor)")
    ax5.legend(fontsize=8.2, loc="upper right", frameon=True)

    for ax in axes.ravel():
        ax.set_xticks(k_all if ax in (axes[0, 0], axes[1, 0], axes[1, 2]) else k2)

    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_k_scatter_comparison(
    vis_tsne2: np.ndarray,
    k_partitions: dict[int, dict[str, Any]],
    crit_df: pd.DataFrame,
    save_path: Path | None = None,
) -> None:
    """Grilla 2x2 de scatter t-SNE 2D para K=2, 3, 4 y 5 con métricas de calidad (↑/↓)."""
    ks = sorted(k_partitions.keys())
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.6))
    crit_map = crit_df.set_index("K")

    for ax, k in zip(axes.ravel(), ks):
        part = k_partitions[k]
        lbl = part["labels_vis"]
        sil = float(part["sil_mean"])
        neg = float(part["neg_pct"])
        ari = float(crit_map.loc[k, "ari_boot_mean"])
        for cid in range(k):
            mask = lbl == cid
            ax.scatter(
                vis_tsne2[mask, 0],
                vis_tsne2[mask, 1],
                s=11,
                alpha=0.58,
                color=CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)],
                label=f"C{cid}",
            )
        ax.set_title(f"K = {k} | Sil (↑)={sil:.3f} | s<0 (↓)={neg:.1f}% | ARI (↑)={ari:.3f}")
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.legend(fontsize=8.0, markerscale=1.4, loc="upper left", ncol=2, frameon=True)

    fig.suptitle(
        "Comparativa visual por scatter t-SNE 2D (Mkt_3D) según K — ↑ Silueta/ARI mejor, ↓ % s<0 mejor",
        y=1.01,
        fontweight="bold",
    )
    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def _draw_silhouette_bars(
    ax: plt.Axes,
    sample_vals: np.ndarray,
    sample_labels: np.ndarray,
    title: str,
    palette: list[str],
) -> None:
    y_lower = 10
    uniq = sorted(np.unique(sample_labels))
    for i, cid in enumerate(uniq):
        vals = np.sort(sample_vals[sample_labels == cid])
        size_c = len(vals)
        y_upper = y_lower + size_c
        color = palette[i % len(palette)]
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, vals, facecolor=color, edgecolor=color, alpha=0.82)
        ax.text(-0.04, y_lower + 0.5 * size_c, f"C{cid}", fontsize=8.5, weight="bold", va="center", ha="right")
        y_lower = y_upper + 12
    mean_s = float(np.mean(sample_vals))
    neg_pct = float(100.0 * np.mean(sample_vals < 0.0))
    ax.axvline(mean_s, color="#222222", ls="--", lw=1.4, label=f"Media (↑) = {mean_s:.3f} | s<0 (↓): {neg_pct:.1f}%")
    ax.axvline(0.0, color="#999999", ls=":", lw=1.0)
    ax.set_xlim(-0.22, 0.72)
    ax.set_ylim(0, y_lower)
    ax.set_yticks([])
    ax.set_title(title)
    ax.set_xlabel("Coeficiente de silueta s(i) (↑ más cerca de 1 es mejor)")
    ax.legend(fontsize=8.5, loc="lower right", frameon=True)


def plot_silhouette_and_projections(
    sil_k4_vals: np.ndarray,
    sil_k4_labels: np.ndarray,
    sil_k5_vals: np.ndarray,
    sil_k5_labels: np.ndarray,
    x_vis_mkt: pd.DataFrame,
    vis_labels: np.ndarray,
    id_to_label: dict[int, str],
    save_path: Path | None = None,
) -> None:
    """Grilla 2x2: silueta K=4 vs K=5 y planos reales Mkt_3D donde sí se separan C0/C1 y C2/C3."""
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.0))

    _draw_silhouette_bars(
        axes[0, 0],
        sil_k4_vals,
        sil_k4_labels,
        "Silueta K = 4 (media ↑ = 0,294 | s<0 ↓ = 5,9%)",
        CLUSTER_PALETTE,
    )
    _draw_silhouette_bars(
        axes[0, 1],
        sil_k5_vals,
        sil_k5_labels,
        "Silueta K = 5 elegido (media ↑ = 0,315 | s<0 ↓ = 2,6%)",
        CLUSTER_PALETTE,
    )

    handles = []
    labels = []
    for ax, xcol, ycol, ttl, xl, yl in [
        (
            axes[1, 0],
            "log_center_z",
            "log_metro_z",
            "Plano centro vs metro (K = 5): separa C0 y C1",
            "log_center_z (cerca del centro ← → lejos)",
            "log_metro_z (metro inmediato ↓ ↑ lejos)",
        ),
        (
            axes[1, 1],
            "log_center_z",
            "log_area_z",
            "Plano centro vs área (K = 5): separa C2 y C3",
            "log_center_z (cerca del centro ← → lejos)",
            "log_area_z (compacto ↓ ↑ amplio)",
        ),
    ]:
        for cid in sorted(id_to_label):
            mask = vis_labels == cid
            sc = ax.scatter(
                x_vis_mkt.loc[mask, xcol],
                x_vis_mkt.loc[mask, ycol],
                s=11,
                alpha=0.55,
                color=CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)],
                label=f"{cid}: {id_to_label[cid]}",
            )
            if ax is axes[1, 0]:
                handles.append(sc)
                labels.append(f"{cid}: {id_to_label[cid]}")
        ax.set_title(ttl)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        fontsize=8.8,
        markerscale=1.5,
        frameon=True,
        bbox_to_anchor=(0.5, -0.01),
    )
    plt.tight_layout(rect=[0.0, 0.06, 1.0, 1.0])
    _maybe_save(fig, save_path)
    plt.show()


def plot_gis_density_vs_market(
    train_clustered: pd.DataFrame,
    gis_res: dict[str, Any],
    algo_df: pd.DataFrame,
    id_to_label: dict[int, str],
    save_path: Path | None = None,
) -> None:
    """Grilla 2x2: k-distance Haversine, mapa GIS DBSCAN, mapa K-Means y distancias/algoritmos."""
    fig, axes = plt.subplots(2, 2, figsize=(16.2, 10.8))

    # [0,0] k-distance (min_samples vecinos) en km
    kd = gis_res["kdist_km"]
    eps_km = float(gis_res["chosen_eps_km"])
    ms = int(gis_res["min_samples_dbscan"])
    axes[0, 0].plot(np.arange(len(kd)), kd, color="#1F77B4", lw=1.8)
    axes[0, 0].axhline(eps_km, color="#D62728", ls="--", lw=1.3, label=f"eps elegido = {eps_km:.2f} km")
    axes[0, 0].set_ylim(0, min(6.0, float(np.quantile(kd, 0.995)) * 1.15))
    axes[0, 0].set_title(f"Gráfico k-distance (k={ms}, Haversine) — buscar codo para eps")
    axes[0, 0].set_xlabel("Observaciones ordenadas de train")
    axes[0, 0].set_ylabel(f"Distancia al {ms}.º vecino (km)")
    axes[0, 0].legend(fontsize=8.5, loc="upper left", frameon=True)

    # [0,1] Mapa GIS DBSCAN (núcleo continuo central vs enclaves periféricos vs ruido)
    vis = train_clustered.sample(min(8000, len(train_clustered)), random_state=42).copy()
    noise_pct = float(100.0 * (gis_res["dbscan_train_labels"] == -1).mean())
    zone_palette = [
        ("Núcleo Continuo Central (MKAD)", "#4C78A8", "Núcleo Continuo Central (MKAD)"),
        ("Enclaves periféricos (DBSCAN)", "#2CA02C", "Enclaves periféricos (DBSCAN)"),
        ("Ruido espacial (-1)", "#888888", f"Ruido espacial (-1, {noise_pct:.1f}%)"),
    ]
    for zkey, zcol, zlbl in zone_palette:
        sub = vis[vis["cluster_gis_zone"] == zkey]
        if len(sub) > 0:
            axes[0, 1].scatter(sub["lon"], sub["lat"], s=10, alpha=0.58, color=zcol, label=zlbl)
    axes[0, 1].set_title(f"Densidad espacial GIS: DBSCAN (eps={eps_km:.2f} km, Haversine)")
    axes[0, 1].set_xlabel("longitud")
    axes[0, 1].set_ylabel("latitud")
    axes[0, 1].legend(fontsize=7.8, markerscale=1.4, loc="lower left", frameon=True)

    # [1,0] Mapa de Moscú por los 5 segmentos de mercado
    for cid in sorted(id_to_label):
        sub = vis[vis["cluster_market_id"] == cid]
        axes[1, 0].scatter(
            sub["lon"],
            sub["lat"],
            s=10,
            alpha=0.58,
            color=CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)],
            label=f"{cid}: {id_to_label[cid]}",
        )
    axes[1, 0].set_title("Mapa geográfico de los 5 segmentos (Mkt_3D)")
    axes[1, 0].set_xlabel("longitud")
    axes[1, 0].set_ylabel("latitud")
    axes[1, 0].legend(fontsize=7.8, markerscale=1.4, loc="lower left", frameon=True)

    # [1,1] Comparativa de algoritmos y métricas de distancia
    y = np.arange(len(algo_df))
    h = 0.36
    axes[1, 1].barh(y - h / 2, algo_df["silueta_euclidea_mkt"], height=h, color="steelblue", label="Silueta euclídea (↑ mejor)")
    axes[1, 1].barh(y + h / 2, algo_df["ARI_vs_KMeans"], height=h, color="#FF7F0E", alpha=0.88, label="ARI vs K-Means++ (↑ mayor concordancia)")
    for idx, row in algo_df.iterrows():
        axes[1, 1].text(float(row["silueta_euclidea_mkt"]) + 0.015, idx - h / 2, f"{row['silueta_euclidea_mkt']:.3f}", va="center", fontsize=8)
        axes[1, 1].text(float(row["ARI_vs_KMeans"]) + 0.015, idx + h / 2, f"{row['ARI_vs_KMeans']:.3f}", va="center", fontsize=8)
    axes[1, 1].set_yticks(y)
    axes[1, 1].set_yticklabels(algo_df["algoritmo_metrica"], fontsize=8.5)
    axes[1, 1].set_xlim(0, 1.15)
    axes[1, 1].invert_yaxis()
    axes[1, 1].set_title("Comparativa de distancias y algoritmos (K = 5) (↑ mayor es mejor)")
    axes[1, 1].set_xlabel("Puntaje [0, 1] (↑ mayor es mejor)")
    axes[1, 1].legend(fontsize=8.2, loc="lower right", frameon=True)

    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_cluster_profiles_and_test(
    train_clustered: pd.DataFrame,
    test_clustered: pd.DataFrame,
    profile_train: pd.DataFrame,
    id_to_label: dict[int, str],
    save_path: Path | None = None,
) -> None:
    """Grilla 1x3: renta train vs test por clúster, centros reales y mezcla de macro-regiones."""
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4))

    # Panel 1: Boxplot de renta (miles RUB, escala log) en train vs test por segmento
    comb = pd.concat(
        [
            train_clustered[["cluster_market_id", "monthly_rent_rub"]].assign(split="train"),
            test_clustered[["cluster_market_id", "monthly_rent_rub"]].assign(split="test"),
        ],
        axis=0,
    )
    comb["rent_k"] = comb["monthly_rent_rub"] / 1000.0
    sns.boxplot(
        data=comb,
        x="cluster_market_id",
        y="rent_k",
        hue="split",
        ax=axes[0],
        palette={"train": "#4C78A8", "test": "#FF7F0E"},
        showfliers=False,
    )
    axes[0].set_yscale("log")
    axes[0].set_title("Renta por segmento: train vs test (solapamiento = mejor generalización)")
    axes[0].set_xlabel("ID de segmento (0=más caro ... 4=periferia)")
    axes[0].set_ylabel("Alquiler mensual (miles RUB, escala log)")
    axes[0].legend(fontsize=8.5, frameon=True)

    # Panel 2: Centros de negocio (to_center vs total_area)
    ann_offsets = {
        0: (-6, 26),
        1: (15, -6),
        2: (16, 0),
        3: (16, 0),
        4: (0, 22),
    }
    for _, row in profile_train.iterrows():
        cid = int(row["cluster_id"])
        cx = float(row["to_center_mediana_km"])
        cy = float(row["area_mediana_m2"])
        axes[1].scatter(
            cx,
            cy,
            s=max(120.0, float(row["pct"]) * 24.0),
            color=CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)],
            alpha=0.88,
            edgecolors="#222222",
            lw=1.2,
            label=f"{cid}: {row['segmento_negocio']}",
        )
        dx, dy = ann_offsets.get(cid, (12, 8))
        axes[1].annotate(
            f"C{cid}: {row['renta_mediana_rub']/1000.0:.1f}k RUB\n({row['metro_mediana_min']:.0f} min metro)",
            xy=(cx, cy),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            ha="left" if dx > 0 else ("center" if dx == 0 else "left"),
            va="center",
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#bbbbbb", "alpha": 0.90, "lw": 0.6},
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.7} if abs(dy) > 15 else None,
        )
    axes[1].set_xlim(0, float(profile_train["to_center_mediana_km"].max()) * 1.24)
    axes[1].set_ylim(float(profile_train["area_mediana_m2"].min()) - 3.5, float(profile_train["area_mediana_m2"].max()) + 4.5)
    axes[1].set_title("Mapa de segmentos (distancia centro vs superficie)")
    axes[1].set_xlabel("Mediana distancia al centro (km)")
    axes[1].set_ylabel("Mediana superficie total (m²)")

    # Panel 3: Composición de macro_region (%) dentro de cada segmento
    ct = pd.crosstab(train_clustered["cluster_market_id"], train_clustered["macro_region"], normalize="index") * 100.0
    left = np.zeros(len(ct))
    y = np.arange(len(ct))
    for reg, col_c in MACRO_PALETTE.items():
        vals = ct[reg].to_numpy() if reg in ct.columns else np.zeros(len(ct))
        axes[2].barh(y, vals, left=left, color=col_c, alpha=0.88, label=reg)
        left += vals
    axes[2].set_yticks(y)
    axes[2].set_yticklabels([f"{cid}: {id_to_label[cid]}" for cid in ct.index], fontsize=8.5)
    axes[2].set_xlim(0, 100)
    axes[2].invert_yaxis()
    axes[2].set_title("Composición geográfica dentro de cada segmento")
    axes[2].set_xlabel("Porcentaje de avisos en train (%)")
    axes[2].legend(fontsize=7.8, loc="lower right", frameon=True)

    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()
