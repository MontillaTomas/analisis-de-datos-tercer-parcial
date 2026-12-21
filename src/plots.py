"""Helpers de visualización consistentes para EDA y diagnóstico pre-clustering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.config import TARGET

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
    crit_df: pd.DataFrame,
    chosen_k: int = 5,
    weights: dict[str, float] | None = None,
    save_path: Path | None = None,
) -> None:
    """Grilla 2x4: criterios ponderados (arriba), apoyo, Dunn informativo y score final (abajo)."""
    w = weights or {
        "WCSS_TSS_pct": 0.30,
        "silhouette": 0.30,
        "ari_boot_mean": 0.30,
        "bic": 0.10,
        "dunn": 0.00,
    }
    w_pct = lambda key: f"{100.0 * w.get(key, 0.0):.0f}%"

    fig, axes = plt.subplots(2, 4, figsize=(22.0, 9.8))
    k_all = crit_df["K"].to_numpy()
    sub2 = crit_df[crit_df["K"] >= 2].copy()
    k2 = sub2["K"].to_numpy()
    wcss_tss = (
        crit_df["WCSS_TSS_pct"].to_numpy(dtype=float)
        if "WCSS_TSS_pct" in crit_df.columns
        else (100.0 - crit_df["BSS_TSS_pct"].to_numpy(dtype=float))
    )
    delta_drop = -np.diff(wcss_tss)

    # [0,0] Codo: WCSS/TSS (%, ↓) + caída marginal por paso K-1 -> K
    ax0 = axes[0, 0]
    ax0_r = ax0.twinx()
    ax0_r.spines["top"].set_visible(False)
    ax0_r.bar(k2, delta_drop, width=0.52, color="#FF7F0E", alpha=0.28, label="Caída Δ WCSS/TSS (pp)")
    ax0.plot(k_all, wcss_tss, "o-", color="#1F77B4", lw=2.1, zorder=4, label="WCSS/TSS (%, ↓ mejor)")
    ax0.axvline(chosen_k, color="#D62728", ls="--", lw=1.2, alpha=0.85, zorder=3)
    ax0.set_title(f"1. Codo: WCSS/TSS (↓) [peso {w_pct('WCSS_TSS_pct')}]")
    ax0.set_xlabel("Número de clústeres K")
    ax0.set_ylabel("WCSS / TSS (%, ↓ mejor)", color="#1F77B4")
    ax0_r.set_ylabel("Caída marginal Δ (pp)", color="#C96408")
    ax0_r.set_ylim(0, float(np.max(delta_drop)) * 1.25)
    h1, l1 = ax0.get_legend_handles_labels()
    h2, l2 = ax0_r.get_legend_handles_labels()
    ax0.legend(h1 + h2, l1 + l2, fontsize=7.8, loc="upper right", frameon=True)

    # [0,1] Silueta media (↑) + % puntos negativos (↓)
    ax1 = axes[0, 1]
    ax1.plot(k2, sub2["silhouette"], "o-", color="#2CA02C", lw=2.1, label="Silueta media (↑ mejor)")
    ax1.axvline(chosen_k, color="#D62728", ls="--", lw=1.2, alpha=0.85)
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(k2, sub2["neg_sil_pct"], "s--", color="#D62728", lw=1.6, label="% s(i) < 0 (↓ mejor)")
    ax1.set_title(f"2. Silueta (↑) y % en disputa (↓) [peso {w_pct('silhouette')}]")
    ax1.set_xlabel("Número de clústeres K")
    ax1.set_ylabel("Silueta promedio (↑ mejor)", color="#2CA02C")
    ax1_r.set_ylabel("Puntos con s(i) < 0 (%, ↓ mejor)", color="#D62728")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=7.8, loc="upper right", frameon=True)

    # [0,2] Estabilidad Bootstrap ARI (↑) y APN (↓)
    ax2 = axes[0, 2]
    ax2.errorbar(
        k2,
        sub2["ari_boot_mean"],
        yerr=sub2["ari_boot_std"],
        fmt="o-",
        color="#2CA02C",
        capsize=3.5,
        lw=2.1,
        label="ARI bootstrap (↑ mejor)",
    )
    ax2.axvline(chosen_k, color="#D62728", ls="--", lw=1.2, alpha=0.85)
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(k2, sub2["apn_boot"] * 100.0, "s--", color="#FF7F0E", lw=1.6, label="% no-solape APN (↓ mejor)")
    ax2.set_title(f"3. Estabilidad Bootstrap: ARI (↑) [peso {w_pct('ari_boot_mean')}]")
    ax2.set_xlabel("Número de clústeres K")
    ax2.set_ylabel("ARI promedio (↑ mejor)", color="#2CA02C")
    ax2_r.set_ylabel("APN (% cambio etiqueta, ↓ mejor)", color="#C96408")
    ax2.set_ylim(0.55, 1.03)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="lower center", ncol=2, frameon=True)

    # [0,3] Criterios BIC y AIC (↓, peso bajo)
    ax3 = axes[0, 3]
    ax3.plot(k_all, crit_df["bic"] / 1000.0, "o-", color="#D62728", lw=2.1, label="BIC (miles, ↓ mejor)")
    ax3.plot(k_all, crit_df["aic"] / 1000.0, "s--", color="#9467BD", lw=1.6, label="AIC (miles, ↓ mejor)")
    ax3.axvline(chosen_k, color="#D62728", ls="--", lw=1.2, alpha=0.85)
    ax3.set_title(f"4. BIC y AIC (↓) [peso BIC {w_pct('bic')}, bajo]")
    ax3.set_xlabel("Número de clústeres K")
    ax3.set_ylabel("Criterio de información (miles, ↓ mejor)")
    ax3.legend(fontsize=7.8, loc="upper right", frameon=True)

    # [1,0] Calinski-Harabasz (↑) y Davies-Bouldin (↓) [apoyo]
    ax4 = axes[1, 0]
    ax4.plot(k2, sub2["calinski_harabasz"] / 1000.0, "o-", color="#9467BD", lw=2.0, label="CH (miles, ↑ mejor)")
    ax4.axvline(chosen_k, color="#D62728", ls="--", lw=1.2, alpha=0.85)
    ax4_r = ax4.twinx()
    ax4_r.spines["top"].set_visible(False)
    ax4_r.plot(k2, sub2["davies_bouldin"], "s--", color="#8C564B", lw=1.6, label="DB (↓ mejor)")
    ax4.set_title("5. Calinski-Harabasz (↑) y DB (↓) [apoyo]")
    ax4.set_xlabel("Número de clústeres K")
    ax4.set_ylabel("Calinski-Harabasz (miles, ↑ mejor)", color="#9467BD")
    ax4_r.set_ylabel("Davies-Bouldin (↓ mejor)", color="#8C564B")
    h1, l1 = ax4.get_legend_handles_labels()
    h2, l2 = ax4_r.get_legend_handles_labels()
    ax4.legend(h1 + h2, l1 + l2, fontsize=7.8, loc="upper right", frameon=True)

    # [1,1] Estadístico Gap ± sK (↑) [apoyo]
    ax5 = axes[1, 1]
    ax5.errorbar(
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
    ax5.scatter([chosen_k], [row_c["gap"]], s=130, color="#D62728", zorder=5, label=f"Máximo + regla 1-SE: K={chosen_k}")
    ax5.axvline(chosen_k, color="#D62728", ls="--", lw=1.2, alpha=0.85)
    ax5.set_title("6. Estadístico Gap (↑, regla 1-SE) [apoyo]")
    ax5.set_xlabel("Número de clústeres K")
    ax5.set_ylabel("Gap(K) (↑ mejor)")
    ax5.legend(fontsize=7.8, loc="lower right", frameon=True)

    # [1,2] Índice de Dunn (↑) [informativo, peso 0%]
    ax6 = axes[1, 2]
    ax6.plot(k2, sub2["dunn"], "o-", color="#7F7F7F", lw=2.0, label="Dunn (↑, peso 0%)")
    ax6.axvline(chosen_k, color="#D62728", ls="--", lw=1.2, alpha=0.85)
    dunn_max = float(np.nanmax(sub2["dunn"]))
    ax6.set_ylim(0.0, max(0.020, dunn_max * 1.45))
    ax6.text(
        0.50,
        0.80,
        "Informativo (peso 0%):\ncolapsa cerca de 0,01 por\nanillos concéntricos contiguos",
        transform=ax6.transAxes,
        ha="center",
        va="center",
        fontsize=8.0,
        color="#7A4F01",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF3CD", edgecolor="#D39E00", alpha=0.92),
    )
    ax6.set_title(f"7. Índice de Dunn (↑) [informativo, peso {w_pct('dunn')}]")
    ax6.set_xlabel("Número de clústeres K")
    ax6.set_ylabel("Dunn = min inter / max diám. (↑)")
    ax6.legend(fontsize=7.8, loc="lower right", frameon=True)

    # [1,3] Score compuesto ponderado (↑ mejor)
    ax7 = axes[1, 3]
    scores = sub2["score_ponderado"].to_numpy(dtype=float)
    colors = ["#D62728" if int(kv) == chosen_k else "#4C78A8" for kv in k2]
    bars = ax7.bar(k2, scores, color=colors, width=0.62, edgecolor="#222222", linewidth=0.6)
    for rect, val in zip(bars, scores):
        ax7.text(
            rect.get_x() + rect.get_width() / 2.0,
            val + 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            weight="bold" if abs(val - float(np.max(scores))) < 1e-6 else "normal",
        )
    ax7.set_ylim(0.0, 1.16)
    ax7.set_title("8. Score compuesto ponderado (↑ mejor)")
    ax7.set_xlabel("Número de clústeres K")
    ax7.set_ylabel("Score [0, 1] (↑ mejor)")
    ax7.text(
        0.50,
        0.96,
        f"WCSS/TSS {w_pct('WCSS_TSS_pct')} · Sil {w_pct('silhouette')} · ARI {w_pct('ari_boot_mean')} · BIC {w_pct('bic')} · Dunn {w_pct('dunn')}",
        transform=ax7.transAxes,
        ha="center",
        va="top",
        fontsize=7.6,
        color="#333333",
    )

    for ax in axes.ravel():
        ax.set_xticks(k_all if ax in (axes[0, 0], axes[0, 3], axes[1, 1]) else k2)

    fig.suptitle(
        "Selección de K en Mkt_3D — fila superior: criterios ponderados; fila inferior: apoyo, Dunn informativo y score final (↑ mejor / ↓ mejor)",
        y=1.01,
        fontweight="bold",
        fontsize=12.5,
    )
    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_k_scatter_comparison(
    vis_tsne2: np.ndarray,
    k_partitions: dict[int, dict[str, Any]],
    crit_df: pd.DataFrame,
    vis_pca2: np.ndarray | None = None,
    pca_var_ratio: list[float] | tuple[float, float] | None = None,
    save_path: Path | None = None,
    save_path_pca: Path | None = None,
) -> None:
    """Genera grillas 2x2 separadas para comparar K: t-SNE 2D y (opcional) PCA 2D."""
    ks = sorted(k_partitions.keys())
    crit_map = crit_df.set_index("K")

    def _render_grid(
        coords: np.ndarray,
        xlabel: str,
        ylabel: str,
        suptitle: str,
        out_path: Path | None,
    ) -> None:
        fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.6))
        for ax, k in zip(axes.ravel(), ks):
            part = k_partitions[k]
            lbl = part["labels_vis"]
            sil = float(part["sil_mean"])
            neg = float(part["neg_pct"])
            ari = float(crit_map.loc[k, "ari_boot_mean"])
            wcss_tss = (
                float(crit_map.loc[k, "WCSS_TSS_pct"])
                if "WCSS_TSS_pct" in crit_map.columns
                else float(100.0 - crit_map.loc[k, "BSS_TSS_pct"])
            )
            for cid in range(k):
                mask = lbl == cid
                ax.scatter(
                    coords[mask, 0],
                    coords[mask, 1],
                    s=11,
                    alpha=0.58,
                    color=CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)],
                    label=f"C{cid}",
                )
            ax.set_title(
                f"K = {k} | WCSS/TSS (↓)={wcss_tss:.1f}% | Sil (↑)={sil:.3f} | ARI (↑)={ari:.3f} | s<0 (↓)={neg:.1f}%",
                fontsize=10.2,
            )
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.legend(fontsize=8.2, markerscale=1.4, loc="upper left", ncol=2, frameon=True)

        fig.suptitle(suptitle, y=1.01, fontweight="bold", fontsize=12.2)
        plt.tight_layout()
        _maybe_save(fig, out_path)
        plt.show()

    _render_grid(
        vis_tsne2,
        "t-SNE 1",
        "t-SNE 2",
        "Comparativa visual por scatter t-SNE 2D (no lineal, Mkt_3D) según K — ↑ Silueta/ARI mejor, ↓ WCSS/TSS y % s<0 mejor",
        save_path,
    )

    if vis_pca2 is not None:
        if pca_var_ratio is not None and len(pca_var_ratio) == 2:
            pc1_lbl = f"PC1 ({100.0 * pca_var_ratio[0]:.1f}% var.)"
            pc2_lbl = f"PC2 ({100.0 * pca_var_ratio[1]:.1f}% var.)"
            var_note = f"{100.0 * sum(pca_var_ratio):.1f}% var. acum., omite PC3={100.0 * (1.0 - sum(pca_var_ratio)):.1f}%"
        else:
            pc1_lbl, pc2_lbl, var_note = "PC1", "PC2", "proyección lineal"
        _render_grid(
            vis_pca2,
            pc1_lbl,
            pc2_lbl,
            f"Comparativa visual por scatter PCA 2D (lineal, {var_note}) según K — ↑ Silueta/ARI mejor, ↓ WCSS/TSS y % s<0 mejor",
            save_path_pca,
        )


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


# ---------------------------------------------------------------------------
# Visualizaciones de Regresión, Selección, Regularización y Segmentación (05)
# ---------------------------------------------------------------------------

def _render_ols_diagnostics_row(
    row_axes: np.ndarray,
    ols_res: dict[str, Any],
    unit_label: str,
    title_prefix: str,
    sample_n: int = 4000,
    seed: int = 42,
) -> None:
    """Dibuja 4 diagnósticos clásicos OLS en una fila de 4 ejes."""
    arr = ols_res["diagnostics_arrays"]
    summ = ols_res["summary"]
    fitted = arr["fitted"]
    resid = arr["resid"]
    std_resid = arr["std_resid"]
    leverage = arr["leverage"]

    rng = np.random.default_rng(seed)
    n = len(fitted)
    idx = rng.choice(n, size=min(sample_n, n), replace=False)

    # Normalizar eje de ajustados a unidades legibles (k RUB si es crudo)
    scale_div = 1000.0 if unit_label == "miles RUB" else 1.0
    fit_plot = fitted / scale_div
    res_plot = resid / scale_div

    # [0] Residuales vs Valores Ajustados
    row_axes[0].scatter(fit_plot[idx], res_plot[idx], s=8, alpha=0.28, color="#4C78A8", edgecolors="none")
    row_axes[0].axhline(0.0, color="#E45756", linestyle="--", lw=1.4)
    bins = np.quantile(fit_plot, np.linspace(0.02, 0.98, 15))
    bx, by = [], []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (fit_plot >= b0) & (fit_plot <= b1)
        if m.sum() > 20:
            bx.append(float(np.median(fit_plot[m])))
            by.append(float(np.median(res_plot[m])))
    if bx:
        row_axes[0].plot(bx, by, color="#D62728", lw=2.0, label="mediana móvil (≈ 0 ideal)")
    row_axes[0].set_title(f"{title_prefix}: Residuales vs Ajustados (DW={summ['Durbin_Watson']:.3f}; ≈0 = mejor)", fontsize=10.5)
    row_axes[0].set_xlabel(f"Valores ajustados ({unit_label})")
    row_axes[0].set_ylabel(f"Residuo ({unit_label})")
    row_axes[0].legend(fontsize=8.0, frameon=True)

    # [1] QQ-Plot
    osm, osr = stats.probplot(std_resid, dist="norm", fit=False)
    if len(osm) > 3500:
        keep = np.unique(
            np.concatenate(
                [np.arange(0, 120), np.linspace(120, len(osm) - 121, 1500, dtype=int), np.arange(len(osm) - 120, len(osm))]
            )
        )
        osm_p, osr_p = osm[keep], osr[keep]
    else:
        osm_p, osr_p = osm, osr
    row_axes[1].scatter(osm_p, osr_p, s=9, alpha=0.45, color="#4C78A8", edgecolors="none")
    lim = max(abs(float(osm.min())), abs(float(osm.max())), 3.6)
    row_axes[1].plot([-lim, lim], [-lim, lim], color="#E45756", linestyle="--", lw=1.5, label="referencia N(0,1)")
    row_axes[1].set_title(f"{title_prefix}: QQ-Plot (Skew={summ['Skew']:.2f}, Kurt={summ['Kurtosis']:.2f}; sobre línea = mejor)", fontsize=10.5)
    row_axes[1].set_xlabel("Cuantiles teóricos N(0,1)")
    row_axes[1].set_ylabel("Residuos estandarizados")
    row_axes[1].legend(fontsize=8.0, frameon=True)

    # [2] Scale-Location
    sqrt_abs = np.sqrt(np.abs(std_resid))
    row_axes[2].scatter(fit_plot[idx], sqrt_abs[idx], s=8, alpha=0.28, color="#2CA02C", edgecolors="none")
    sy = []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (fit_plot >= b0) & (fit_plot <= b1)
        if m.sum() > 20:
            sy.append(float(np.mean(sqrt_abs[m])))
    if bx and len(sy) == len(bx):
        row_axes[2].plot(bx, sy, color="#D62728", lw=2.0, label="tendencia media (plana = homoced.)")
    row_axes[2].set_title(f"{title_prefix}: Scale-Location (banda plana = mejor)", fontsize=10.5)
    row_axes[2].set_xlabel(f"Valores ajustados ({unit_label})")
    row_axes[2].set_ylabel("√|Residuo estandarizado|")
    row_axes[2].legend(fontsize=8.0, frameon=True)

    # [3] Residuals vs Leverage
    p_tot = float(summ["p_cols"] + 1)
    lev_thr = 2.0 * p_tot / n
    infl_mask = (leverage > lev_thr) | (np.abs(std_resid) > 3.0)
    infl_score = leverage * (std_resid**2)
    top_infl = np.argsort(infl_score)[-min(120, n):]
    show_idx = np.unique(np.concatenate([idx, top_infl]))
    norm_mask = ~infl_mask[show_idx]
    high_mask = infl_mask[show_idx]
    row_axes[3].scatter(leverage[show_idx][norm_mask], std_resid[show_idx][norm_mask], s=8, alpha=0.30, color="#4C78A8", label="regular")
    if high_mask.any():
        row_axes[3].scatter(
            leverage[show_idx][high_mask],
            std_resid[show_idx][high_mask],
            s=13,
            alpha=0.55,
            color="#D62728",
            label=f"extremo ({summ['high_leverage_pct']:.1f}% h>2p/n)",
        )
    row_axes[3].axhline(0.0, color="#666666", linestyle=":", lw=1.0)
    row_axes[3].axhline(3.0, color="#888888", linestyle=":", lw=1.0)
    row_axes[3].axhline(-3.0, color="#888888", linestyle=":", lw=1.0)
    row_axes[3].axvline(lev_thr, color="#FF7F0E", linestyle="--", lw=1.2, label=f"2p/n={lev_thr:.4f}")
    row_axes[3].set_title(f"{title_prefix}: Residuales vs Leverage (menor extremo = mejor)", fontsize=10.5)
    row_axes[3].set_xlabel("Leverage h_ii (↓ menor influencia)")
    row_axes[3].set_ylabel("Residuo estandarizado")
    row_axes[3].legend(fontsize=8.0, frameon=True)


def plot_ols_diagnostics_grid(
    ols_res: dict[str, Any],
    ols_raw_res: dict[str, Any] | None = None,
    sample_n: int = 4000,
    seed: int = 42,
    save_path: Path | None = None,
) -> None:
    """Grilla diagnóstica OLS: compara y=RUB crudo vs y=log_rent (2x4) o solo log_rent (2x2)."""
    if ols_raw_res is not None:
        fig, axes = plt.subplots(2, 4, figsize=(20.5, 9.2))
        _render_ols_diagnostics_row(axes[0], ols_raw_res, unit_label="miles RUB", title_prefix="RUB crudo", sample_n=sample_n, seed=seed)
        _render_ols_diagnostics_row(axes[1], ols_res, unit_label="log_rent", title_prefix="log_rent", sample_n=sample_n, seed=seed)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))
        _render_ols_diagnostics_row(axes.ravel(), ols_res, unit_label="log_rent", title_prefix="log_rent", sample_n=sample_n, seed=seed)

    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_selection_methods_evolution(
    bs_core_res: dict[str, Any],
    sw_core_res: dict[str, Any],
    bs_sup_res: dict[str, Any],
    sw_blk_res: dict[str, Any],
    sw_col_res: dict[str, Any],
    bv_log_res: dict[str, Any],
    save_path: Path | None = None,
) -> None:
    """Grilla 2x2: evolución de métodos (Forward/Backward/BSS), criterios, CV comparativo y matriz de variables."""
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.2))

    # [0,0] Evolución paso a paso en BIC (↓) para p >= 12
    ax0 = axes[0, 0]
    core_p = bs_core_res["path_df"]
    core_sub = core_p[core_p["d_cols"] >= 12]
    sup_p = bs_sup_res["path_df"]
    sup_sub = sup_p[sup_p["d_cols"] >= 12]
    bv_df = bv_log_res["path_df"]
    bv_sub = bv_df[bv_df["p"] >= 12]

    fwd_blk_tr = sw_blk_res["runs"]["forward_BIC"]["trace_df"]
    blk_map = sw_blk_res["blocks"]
    fwd_blk_p = [0]
    cur_p = 0
    for b in fwd_blk_tr["bloque"].iloc[1:]:
        cur_p += len(blk_map[b])
        fwd_blk_p.append(cur_p)
    fwd_blk_df = pd.DataFrame({"p": fwd_blk_p, "BIC": fwd_blk_tr["BIC"].to_numpy()})
    fwd_blk_df = fwd_blk_df[fwd_blk_df["p"] >= 12]

    bwd_col_tr = sw_col_res["runs"]["backward_BIC"]["trace_df"]
    bwd_col_p = [len(bv_df) - step for step in range(len(bwd_col_tr))]
    bwd_col_df = pd.DataFrame({"p": bwd_col_p, "BIC": bwd_col_tr["BIC"].to_numpy()})

    ax0.plot(core_sub["d_cols"], core_sub["BIC"], marker="^", ms=4.5, lw=1.7, ls="--", color="#64748B", label=f"Best Subset CORE_38 (2.048 comb.)")
    ax0.plot(sup_sub["d_cols"], sup_sub["BIC"], marker="o", ms=5.0, lw=2.0, color="#2563EB", label=f"Best Subset 17 bloques (131.072 comb.)")
    ax0.plot(fwd_blk_df["p"], fwd_blk_df["BIC"], marker="D", ms=4.0, lw=1.5, ls=":", color="#0891B2", label="Forward Bloques BIC (45)")
    ax0.plot(bv_sub["p"], bv_sub["BIC"], lw=2.2, color="#DC2626", label="Forward por Columnas (p=1..45)")
    ax0.plot(bwd_col_df["p"], bwd_col_df["BIC"], marker="x", ms=4.5, lw=1.3, ls="-.", color="#F59E0B", label="Backward por Columnas BIC (45→29)")

    ax0.axvline(bv_log_res["p_1se_cv"], color="#16A34A", ls="--", lw=1.6, label=f"Complejidad media 1-SE (p={bv_log_res['p_1se_cv']})")
    ax0.axvline(bv_log_res["p_min_bic"], color="#DC2626", ls=":", lw=1.6, label=f"Mínimo BIC Cols (p={bv_log_res['p_min_bic']}, BIC={bv_df.loc[bv_df['p']==bv_log_res['p_min_bic'], 'BIC'].iloc[0]:.0f})")
    ax0.set_title("Evolución de métodos de selección: BIC según features p (↓ menor = mejor)")
    ax0.set_xlabel("Cantidad de features activas (p)")
    ax0.set_ylabel("BIC (↓ menor es mejor)")
    ax0.legend(fontsize=7.7, loc="upper right", frameon=True)

    # [0,1] Criterios clásicos sobre BSS 17 bloques (k = 5..17)
    ax1 = axes[0, 1]
    ax1_r = ax1.twinx()
    sup_k = sup_p[sup_p["k_bloques"] >= 5].copy()
    ws = bs_sup_res["winners"]
    l1 = ax1.plot(sup_k["k_bloques"], sup_k["BIC"], marker="o", ms=5, lw=2.0, color="#1D4ED8", label="BIC (↓ menor es mejor)")
    l2 = ax1.plot(sup_k["k_bloques"], sup_k["AIC"], marker="^", ms=4.5, lw=1.6, ls="--", color="#F97316", label="AIC (↓ menor es mejor)")
    l3 = ax1_r.plot(sup_k["k_bloques"], sup_k["Adj_R2"], marker="s", ms=4.5, lw=1.8, ls="-.", color="#16A34A", label="R² ajustado (↑ mayor es mejor)")
    ax1.axvline(9, color="#0D9488", ls=":", lw=1.5, label="Complejidad media bloques (k=9, 25 cols)")
    ax1.axvline(ws["k_1se_CV"], color="#16A34A", ls="--", lw=1.5, label=f"Regla 1-SE bloques (k={ws['k_1se_CV']}, 37 cols)")
    ax1.axvline(ws["k_min_BIC"], color="#DC2626", ls=":", lw=1.7, label=f"Mínimo BIC/Cp (k={ws['k_min_BIC']}, Cp={sup_k.loc[sup_k['k_bloques']==ws['k_min_BIC'], 'Mallows_Cp'].iloc[0]:.1f})")
    ax1.set_title("Best Subset (17 bloques = 131.072 modelos): BIC, AIC y R² ajustado")
    ax1.set_xlabel("Cantidad de bloques k (k = 5..17)")
    ax1.set_ylabel("Criterios de información BIC / AIC (↓)")
    ax1_r.set_ylabel("R² ajustado (↑)", color="#16A34A")
    lines1 = l1 + l2 + l3
    ax1.legend(lines1 + [Line2D([0], [0], color="#16A34A", ls="--"), Line2D([0], [0], color="#DC2626", ls=":")],
               [l.get_label() for l in lines1] + [f"1-SE bloques (k={ws['k_1se_CV']})", f"Mín BIC/Cp (k={ws['k_min_BIC']})"],
               fontsize=7.6, loc="center right", frameon=True)

    # [1,0] Comparación directa de métodos en CV 10-Fold RMSE ± 1 SE (↓)
    ax2 = axes[1, 0]
    p1se = bv_log_res["p_1se_cv"]
    pbic = bv_log_res["p_min_bic"]
    paic = bv_log_res["p_min_aic"]
    sw_core_row = sw_core_res["runs"]["hybrid_BIC"]
    sw_blk_row = sw_blk_res["runs"]["hybrid_BIC"]
    sw_col_bic_row = sw_col_res["runs"]["hybrid_BIC"]
    sw_col_aic_row = sw_col_res["runs"]["hybrid_AIC"]
    k9_row = bs_sup_res["best_by_k"][9]
    k11_row = bs_sup_res["best_by_k"][ws["k_1se_CV"]]
    k14_row = bs_sup_res["best_by_k"][ws["k_max_AdjR2"]]
    k17_row = bs_sup_res["best_by_k"][17]

    comp_rows = [
        (f"CORE_38 BSS/Stepwise BIC ({sw_core_row['p_cols']} cols)", float(sw_core_row["CV_RMSE"]), float(sw_core_row["CV_SE"]), "#94A3B8"),
        (f"BSS Bloques k=9 Complejidad media ({len(k9_row['cols'])} cols)", float(k9_row["CV_RMSE"]), float(k9_row["CV_SE"]), "#2DD4BF"),
        (f"Elegido Bias-Varianza 1-SE ({p1se} cols)", float(bv_df.loc[bv_df["p"] == p1se, "CV_RMSE"].iloc[0]), float(bv_df.loc[bv_df["p"] == p1se, "CV_SE"].iloc[0]), "#16A34A"),
        (f"Stepwise Cols BIC Fwd/Bwd/Hyb ({pbic} cols)", float(sw_col_bic_row["CV_RMSE"]), float(sw_col_bic_row["CV_SE"]), "#0D9488"),
        (f"BSS Bloques 1-SE k={ws['k_1se_CV']} ({len(k11_row['cols'])} cols)", float(k11_row["CV_RMSE"]), float(k11_row["CV_SE"]), "#38BDF8"),
        (f"Stepwise Cols AIC ({paic} cols)", float(sw_col_aic_row["CV_RMSE"]), float(sw_col_aic_row["CV_SE"]), "#60A5FA"),
        (f"OLS Completo ({len(k17_row['cols'])} cols)", float(k17_row["CV_RMSE"]), float(k17_row["CV_SE"]), "#F97316"),
        (f"BSS Adj R² máx k={ws['k_max_AdjR2']} ({len(k14_row['cols'])} cols)", float(k14_row["CV_RMSE"]), float(k14_row["CV_SE"]), "#3B82F6"),
        (f"BSS/Stepwise Bloques BIC k={ws['k_min_BIC']} ({sw_blk_row['p_cols']} cols)", float(sw_blk_row["CV_RMSE"]), float(sw_blk_row["CV_SE"]), "#1D4ED8"),
    ]
    comp_rows_sorted = sorted(comp_rows, key=lambda r: r[1], reverse=True)
    y_c = np.arange(len(comp_rows_sorted))
    ax2.barh(
        y_c,
        [r[1] for r in comp_rows_sorted],
        xerr=[r[2] for r in comp_rows_sorted],
        color=[r[3] for r in comp_rows_sorted],
        height=0.68,
        capsize=2.5,
        edgecolor="#334155",
        linewidth=0.4,
    )
    for idx_b, (lbl_b, val_b, se_b, _) in enumerate(comp_rows_sorted):
        ax2.text(val_b + se_b + 0.00035, idx_b, f"{val_b:.5f}", va="center", fontsize=8.0, color="#0F172A")
    ax2.set_yticks(y_c)
    ax2.set_yticklabels([r[0] for r in comp_rows_sorted], fontsize=8.2)
    xmin_c = min(r[1] for r in comp_rows_sorted) - 0.0035
    xmax_c = max(r[1] + r[2] for r in comp_rows_sorted) + 0.0045
    ax2.set_xlim(xmin_c, xmax_c)
    ax2.set_title("Comparativa entre métodos: CV 10-Fold RMSE ± 1 SE (↓ menor es mejor)")
    ax2.set_xlabel("CV 10-Fold RMSE en log_rent (↓ menor es mejor)")

    # [1,1] Matriz de inclusión conceptual por bloque entre métodos
    ax3 = axes[1, 1]
    blocks_sup = bs_sup_res["blocks"]
    block_order = list(blocks_sup.keys())
    methods_cols = [
        ("CORE BIC\n(34)", set(sw_core_row["cols"])),
        (f"BV 1-SE\n({p1se})", set(bv_log_res["cols_1se"])),
        (f"SWS Cols\n({pbic})", set(sw_col_bic_row["cols"])),
        (f"BSS 1-SE\n({len(k11_row['cols'])})", set(k11_row["cols"])),
        (f"SWS Bloq.\n({sw_blk_row['p_cols']})", set(sw_blk_row["cols"])),
        ("Full\n(45)", set(k17_row["cols"])),
    ]
    mat = np.zeros((len(block_order), len(methods_cols)), dtype=float)
    annot_mat: list[list[str]] = []
    for r_i, bname in enumerate(block_order):
        bcols = set(blocks_sup[bname])
        row_ann: list[str] = []
        for c_j, (_, mset) in enumerate(methods_cols):
            kept = len(bcols & mset)
            tot = len(bcols)
            if kept == 0:
                mat[r_i, c_j] = 0.0
                row_ann.append("—")
            elif kept == tot:
                mat[r_i, c_j] = 1.0
                row_ann.append(f"Sí ({tot})" if tot > 1 else "Sí")
            else:
                mat[r_i, c_j] = 0.5
                row_ann.append(f"{kept}/{tot}")
        annot_mat.append(row_ann)

    cmap_inc = ListedColormap(["#E2E8F0", "#93C5FD", "#1D4ED8"])
    sns.heatmap(
        mat,
        ax=ax3,
        cmap=cmap_inc,
        vmin=0.0,
        vmax=1.0,
        cbar=False,
        annot=np.array(annot_mat),
        fmt="",
        annot_kws={"fontsize": 7.6, "weight": "bold"},
        linewidths=0.6,
        linecolor="#FFFFFF",
    )
    ax3.set_xticks(np.arange(len(methods_cols)) + 0.5)
    ax3.set_xticklabels([m[0] for m in methods_cols], fontsize=8.3, rotation=0)
    ax3.set_yticks(np.arange(len(block_order)) + 0.5)
    ax3.set_yticklabels(block_order, fontsize=8.1, rotation=0)
    ax3.set_title("Variables/bloques retenidos por estrategia (comparativa estructural)")
    legend_patches = [
        Patch(facecolor="#1D4ED8", label="Bloque completo"),
        Patch(facecolor="#93C5FD", label="Parcial (niveles sig.)"),
        Patch(facecolor="#E2E8F0", label="Descartado"),
    ]
    ax3.legend(handles=legend_patches, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, fontsize=7.9, frameon=False)

    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_selection_and_resampling(
    bv_log_res: dict[str, Any],
    sw_raw_col_res: dict[str, Any],
    sw_log_col_res: dict[str, Any],
    resamp_res: dict[str, Any],
    boot_df: pd.DataFrame,
    save_path: Path | None = None,
) -> None:
    """Grilla 2x2: Curva Sesgo-Varianza (complejidad media), brecha CV/Varianza, Remuestreo y Bootstrap."""
    bv_df = bv_log_res["path_df"]
    z_df = bv_df[bv_df["p"] >= 15].copy()
    p_1se = bv_log_res["p_1se_cv"]
    p_bic = bv_log_res["p_min_bic"]
    p_min = bv_log_res["p_min_cv"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.6))

    # [0,0] Disyuntiva Sesgo vs Varianza (p = 15..45 features)
    ax0 = axes[0, 0]
    ax0_r = ax0.twinx()
    ax0.axvspan(24, 30, color="#BBF7D0", alpha=0.45, label="Zona complejidad media (p=24..30)")
    l_tr = ax0.plot(z_df["p"], z_df["train_RMSE"], ls="--", lw=1.9, color="#2563EB", label="RMSE Train (↓ reducción de sesgo)")
    ax0.fill_between(
        z_df["p"],
        z_df["CV_RMSE"] - z_df["CV_SE"],
        z_df["CV_RMSE"] + z_df["CV_SE"],
        color="#EF4444",
        alpha=0.14,
    )
    l_cv = ax0.plot(z_df["p"], z_df["CV_RMSE"], marker="o", ms=3.8, lw=2.1, color="#DC2626", label="CV 10-Fold RMSE ± 1 SE (error total ↓)")
    l_var = ax0_r.plot(
        z_df["p"],
        z_df["boot_pred_std"] * 1e3,
        marker="s",
        ms=3.6,
        lw=2.0,
        color="#15803D",
        label=r"Varianza Bootstrap std(ŷ) ($\times 10^{-3}$, ↓ más estable)",
    )
    cv_1se_val = float(z_df.loc[z_df["p"] == p_1se, "CV_RMSE"].iloc[0])
    ax0.scatter([p_1se], [cv_1se_val], s=140, color="#16A34A", marker="*", zorder=6, label=f"Elegido 1-SE (p={p_1se}, CV={cv_1se_val:.5f})")
    ax0.axvline(p_1se, color="#16A34A", ls=":", lw=1.5)
    ax0.axvline(p_bic, color="#0F172A", ls=":", lw=1.2, label=f"Mínimo BIC cols (p={p_bic})")
    ax0.axvline(p_min, color="#9CA3AF", ls=":", lw=1.1, label=f"Mínimo CV (p={p_min})")
    ax0.set_ylim(0.1292, 0.1555)
    ax0_r.set_ylim(4.5, 7.7)
    ax0.set_title("Bias–Variance Tradeoff real (p=15..45): equilibrio en complejidad media")
    ax0.set_xlabel("Complejidad del modelo (cantidad de features p)")
    ax0.set_ylabel("RMSE en log_rent (↓ menor es mejor)")
    ax0_r.set_ylabel(r"Desviación Bootstrap std(ŷ) ($\times 10^{-3}$, ↓ varianza)", color="#15803D")
    all_l = l_tr + l_cv + l_var
    ax0.legend(
        all_l + [Patch(facecolor="#BBF7D0", alpha=0.6, label="Complejidad media (p=24..30)"), Line2D([0], [0], marker="*", color="#16A34A", ls="None", ms=9, label=f"Elegido 1-SE (p={p_1se})")],
        [x.get_label() for x in all_l] + ["Complejidad media (p=24..30)", f"Elegido 1-SE (p={p_1se})"],
        fontsize=7.3,
        loc="upper center",
        ncol=2,
        frameon=True,
    )
    ax0.text(
        0.98,
        0.13,
        "Nota: doble eje Y con escalas distintas\n"
        "(izq. ~0,13 vs der. ~0,005); el cruce visual\n"
        f"no es el óptimo (manda CV / regla 1-SE: p={p_1se}).",
        transform=ax0.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.6,
        color="#334155",
        zorder=7,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFFBEB", "edgecolor": "#D97706", "alpha": 0.95, "linewidth": 0.9},
    )

    # [0,1] Crecimiento de Varianza Bootstrap y brecha CV-Train vs comparación RUB crudo/log_rent Stepwise
    ax1 = axes[0, 1]
    ax1_r = ax1.twinx()
    ax1.axvspan(24, 30, color="#BBF7D0", alpha=0.4)
    v1 = ax1.plot(z_df["p"], z_df["boot_pred_var"] * 1e4, marker="o", ms=4.0, lw=2.1, color="#15803D", label=r"Varianza Bootstrap Var(ŷ) ($\times 10^{-4}$, ↓)")
    v2 = ax1_r.plot(z_df["p"], z_df["gap_CV_train"] * 1e4, marker="^", ms=4.0, lw=1.9, ls="--", color="#7C3AED", label=r"Brecha sobreajuste CV − Train ($\times 10^{-4}$, ↓)")
    ax1.axvline(p_1se, color="#16A34A", ls=":", lw=1.6)
    raw_bic_p = int(sw_raw_col_res["runs"]["hybrid_BIC"]["p_cols"])
    log_bic_p = int(sw_log_col_res["runs"]["hybrid_BIC"]["p_cols"])
    var_1se = float(z_df.loc[z_df["p"] == p_1se, "boot_pred_var"].iloc[0] * 1e4)
    var_45 = float(z_df.loc[z_df["p"] == 45, "boot_pred_var"].iloc[0] * 1e4)
    pct_drop = 100.0 * (1.0 - var_1se / var_45)
    ax1.annotate(
        f"p={p_1se}: -{pct_drop:.0f}% varianza vs p=45\n(Stepwise BIC cols: log={log_bic_p}, crudo={raw_bic_p})",
        xy=(p_1se, var_1se),
        xytext=(16.5, var_45 * 0.85),
        arrowprops={"arrowstyle": "->", "color": "#16A34A", "lw": 1.3},
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#16A34A", "alpha": 0.9},
    )
    ax1.set_title("Crecimiento de varianza y brecha CV−Train según complejidad (↓ menor = mejor)")
    ax1.set_xlabel("Cantidad de features p (p=15..45)")
    ax1.set_ylabel(r"Varianza Bootstrap ($\times 10^{-4}$, ↓)", color="#15803D")
    ax1_r.set_ylabel(r"Brecha CV − Train ($\times 10^{-4}$, ↓)", color="#7C3AED")
    ax1.legend(v1 + v2, [l.get_label() for l in v1 + v2], fontsize=8.0, loc="upper left", frameon=True)

    # [1,0] Métodos de Remuestreo sobre el modelo elegido (p=p_1se)
    rec = resamp_res["split_records_df"]
    order = ["Validación 50/50", "Validación 70/30", "Validación 80/20", "K-Fold (K=5)", "K-Fold (K=10)"]
    sns.boxplot(data=rec, x="RMSE", y="metodo", order=order, ax=axes[1, 0], color="#72B7B2", width=0.55)
    sns.stripplot(data=rec, x="RMSE", y="metodo", order=order, ax=axes[1, 0], color="#1F4E78", size=4.5, alpha=0.75)
    axes[1, 0].axvline(resamp_res["loocv_rmse"], color="#D62728", linestyle="--", lw=1.8, label=f"LOOCV exacto = {resamp_res['loocv_rmse']:.5f}")
    axes[1, 0].set_title(f"Estabilidad de Remuestreo en modelo elegido (p={p_1se}) (↓ menor = mejor)")
    axes[1, 0].set_xlabel("RMSE de validación en train (log_rent) (↓ menor es mejor)")
    axes[1, 0].set_ylabel("")
    axes[1, 0].legend(fontsize=8.2, loc="lower right", frameon=True)

    # [1,1] Bootstrap vs SE clásico sobre el modelo elegido (p=p_1se)
    top_boot = boot_df[boot_df["variable"] != "const"].sort_values("abs_coef", ascending=False).head(10).iloc[::-1]
    y_pos = np.arange(len(top_boot))
    axes[1, 1].errorbar(
        top_boot["coef_OLS"],
        y_pos + 0.14,
        xerr=1.96 * top_boot["SE_OLS"],
        fmt="o",
        color="#4C78A8",
        capsize=3,
        markersize=5,
        label="OLS IC 95% teórico",
    )
    axes[1, 1].errorbar(
        top_boot["coef_OLS"],
        y_pos - 0.14,
        xerr=[top_boot["coef_OLS"] - top_boot["IC95_boot_inf"], top_boot["IC95_boot_sup"] - top_boot["coef_OLS"]],
        fmt="s",
        color="#FF7F0E",
        capsize=3,
        markersize=4.5,
        label="Bootstrap (B=400) IC 95%",
    )
    axes[1, 1].axvline(0.0, color="#666666", linestyle=":", lw=1.0)
    axes[1, 1].set_yticks(y_pos)
    axes[1, 1].set_yticklabels(top_boot["variable"], fontsize=8.5)
    axes[1, 1].set_title(f"Comprobación Bootstrap (p={p_1se}): SE OLS vs IC 95% Bootstrap")
    axes[1, 1].set_xlabel("Coeficiente estimado sobre log_rent")
    axes[1, 1].legend(fontsize=8.2, loc="lower right", frameon=True)

    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_regularization_paths(
    shrinkage_res: dict[str, Any],
    save_path: Path | None = None,
) -> None:
    """Grilla 2x2: curvas CV (RMSE ± 1 SE) y trayectorias de coeficientes para Ridge y Lasso."""
    cols = shrinkage_res["cols"]
    ridge = shrinkage_res["ridge"]
    lasso = shrinkage_res["lasso"]

    # Seleccionar las 8 variables con mayor |coef| inicial para destacar en path
    top_idx = np.argsort(np.abs(ridge["paths"][0]))[-8:]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2))

    # [0,0] Ridge CV RMSE
    r_log_a = np.log10(ridge["alphas"])
    r_rmse_se = ridge["cv_se_mse"] / (2.0 * ridge["cv_rmse"])
    axes[0, 0].errorbar(r_log_a, ridge["cv_rmse"], yerr=r_rmse_se, color="#4C78A8", ecolor="#9ecae1", lw=1.8, elinewidth=1.0)
    axes[0, 0].axvline(r_log_a[ridge["idx_min"]], color="#2CA02C", linestyle="--", lw=1.5, label=f"λ_min={ridge['alpha_min']:.3g} (RMSE={ridge['cv_rmse'][ridge['idx_min']]:.5f})")
    axes[0, 0].axvline(r_log_a[ridge["idx_1se"]], color="#D62728", linestyle=":", lw=1.7, label=f"λ_1SE={ridge['alpha_1se']:.3g} (RMSE={ridge['cv_rmse'][ridge['idx_1se']]:.5f})")
    axes[0, 0].set_title("Ridge (L2): Curva de Validación Cruzada 10-Fold (↓ menor es mejor)")
    axes[0, 0].set_xlabel("log10(α) [izquierda=menor sesgo / derecha=menor varianza]")
    axes[0, 0].set_ylabel("CV RMSE en log_rent (↓ menor es mejor)")
    axes[0, 0].legend(fontsize=8.2, frameon=True)

    # [0,1] Ridge path vs ||beta||2 / ||beta_OLS||2
    for j in range(len(cols)):
        if j in top_idx:
            axes[0, 1].plot(ridge["l2_ratio"], ridge["paths"][:, j], lw=1.7, label=cols[j])
        else:
            axes[0, 1].plot(ridge["l2_ratio"], ridge["paths"][:, j], color="#cccccc", lw=0.7, alpha=0.6)
    axes[0, 1].axhline(0.0, color="#555555", lw=0.8, linestyle=":")
    axes[0, 1].axvline(ridge["l2_ratio"][ridge["idx_1se"]], color="#D62728", linestyle=":", lw=1.5, label="λ_1SE")
    y0, y1 = axes[0, 1].get_ylim()
    axes[0, 1].set_ylim(y0, y1 + 0.045)
    axes[0, 1].set_title("Ridge (L2): Trayectoria de contracción continua")
    axes[0, 1].set_xlabel(r"Razón de norma $L_2$ ($\|\beta_{\mathrm{Ridge}}\|_2 / \|\beta_{\mathrm{OLS}}\|_2$)")
    axes[0, 1].set_ylabel("Coeficiente estandarizado")
    axes[0, 1].legend(fontsize=7.2, loc="upper left", ncol=2, frameon=True)

    # [1,0] Lasso CV RMSE
    l_log_a = np.log10(lasso["alphas"])
    l_rmse_se = lasso["cv_se_mse"] / (2.0 * lasso["cv_rmse"])
    axes[1, 0].errorbar(l_log_a, lasso["cv_rmse"], yerr=l_rmse_se, color="#FF7F0E", ecolor="#fdd0a2", lw=1.8, elinewidth=1.0)
    axes[1, 0].axvline(
        l_log_a[lasso["idx_min"]],
        color="#2CA02C",
        linestyle="--",
        lw=1.5,
        label=f"λ_min={lasso['alpha_min']:.2e} ({lasso['n_nonzero'][lasso['idx_min']]} vars)",
    )
    axes[1, 0].axvline(
        l_log_a[lasso["idx_1se"]],
        color="#D62728",
        linestyle=":",
        lw=1.7,
        label=f"λ_1SE={lasso['alpha_1se']:.2e} ({lasso['n_nonzero'][lasso['idx_1se']]} vars)",
    )
    axes[1, 0].set_title("Lasso (L1): Curva CV 10-Fold y selección parsimoniosa (↓ menor es mejor)")
    axes[1, 0].set_xlabel("log10(α) [↑ α = más coeficientes anulados a 0]")
    axes[1, 0].set_ylabel("CV RMSE en log_rent (↓ menor es mejor)")
    axes[1, 0].legend(fontsize=8.2, frameon=True)

    # [1,1] Lasso path vs ||beta||2 / ||beta_OLS||2
    for j in range(len(cols)):
        if j in top_idx:
            axes[1, 1].plot(lasso["l2_ratio"], lasso["paths"][:, j], lw=1.7, label=cols[j])
        else:
            axes[1, 1].plot(lasso["l2_ratio"], lasso["paths"][:, j], color="#cccccc", lw=0.7, alpha=0.6)
    axes[1, 1].axhline(0.0, color="#555555", lw=0.8, linestyle=":")
    axes[1, 1].axvline(lasso["l2_ratio"][lasso["idx_1se"]], color="#D62728", linestyle=":", lw=1.5, label=f"λ_1SE ({len(lasso['kept_cols_1se'])} activas)")
    y0, y1 = axes[1, 1].get_ylim()
    axes[1, 1].set_ylim(y0, y1 + 0.05)
    axes[1, 1].set_title("Lasso (L1): Contracción y anulación exacta a cero")
    axes[1, 1].set_xlabel(r"Razón de norma $L_2$ ($\|\beta_{\mathrm{Lasso}}\|_2 / \|\beta_{\mathrm{OLS}}\|_2$)")
    axes[1, 1].set_ylabel("Coeficiente estandarizado")
    axes[1, 1].legend(fontsize=7.2, loc="upper left", ncol=2, frameon=True)

    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_pcr_vs_pls(
    pcr_pls_res: dict[str, Any],
    save_path: Path | None = None,
) -> None:
    """Grilla 1x2 comparando reducción de dimensionalidad PCA/PCR vs PLS en CV 10-fold."""
    df = pcr_pls_res["curve_df"]
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2))

    # Panel 1: Varianza acumulada de X (PCA)
    axes[0].plot(df["M_componentes"], df["var_acum_X_pct"], marker="o", markersize=3.8, color="#4C78A8", lw=2.0)
    axes[0].axhline(80.0, color="#E45756", linestyle="--", lw=1.2, label="Umbral 80% varianza X")
    axes[0].axhline(90.0, color="#FF7F0E", linestyle=":", lw=1.2, label="Umbral 90% varianza X")
    m80 = int(df.loc[df["var_acum_X_pct"] >= 80.0, "M_componentes"].iloc[0])
    axes[0].axvline(m80, color="#E45756", linestyle="--", lw=1.0, alpha=0.65)
    axes[0].annotate(f"80% en M={m80} comp.", xy=(m80, 80.0), xytext=(m80 + 3, 71.0), arrowprops={"arrowstyle": "->", "color": "#E45756"}, fontsize=8.5)
    axes[0].set_title("PCA sobre FEATURES_SUPERVISED: Varianza Acumulada de X (↑ mayor es mejor)")
    axes[0].set_xlabel("Cantidad de componentes M")
    axes[0].set_ylabel("Varianza explicada acumulada de X (%) (↑)")
    axes[0].legend(fontsize=8.5, frameon=True)

    # Panel 2: PCR vs PLS en CV 10-fold
    axes[1].errorbar(df["M_componentes"], df["PCR_CV_RMSE"], yerr=df["PCR_CV_SE"], marker="o", markersize=3.5, color="#4C78A8", lw=1.9, label=f"PCR (no supervisado; óptimo M={pcr_pls_res['pcr_min_m']})")
    axes[1].errorbar(df["M_componentes"], df["PLS_CV_RMSE"], yerr=df["PLS_CV_SE"], marker="s", markersize=3.5, color="#2CA02C", lw=1.9, label=f"PLS (supervisado; óptimo M={pcr_pls_res['pls_min_m']}, 1-SE M={pcr_pls_res['pls_1se_m']})")
    axes[1].axvline(pcr_pls_res["pls_1se_m"], color="#2CA02C", linestyle=":", lw=1.6, label=f"PLS parsimonioso 1-SE (M={pcr_pls_res['pls_1se_m']})")
    axes[1].axhline(float(df["PCR_CV_RMSE"].iloc[-1]), color="#888888", linestyle="--", lw=1.1, label="OLS completo (M=45)")
    axes[1].set_title("Comparativa PCR vs PLS en CV 10-Fold (↓ menor es mejor)")
    axes[1].set_xlabel("Número de componentes M (menor M = mayor compresión)")
    axes[1].set_ylabel("CV 10-Fold RMSE en log_rent (↓ menor es mejor)")
    axes[1].legend(fontsize=8.2, frameon=True)

    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_segmented_regression(
    seg_comp_res: dict[str, Any],
    test_eval_res: dict[str, Any],
    save_path: Path | None = None,
) -> None:
    """Grilla 2x2: CV Crudo vs log_rent, error RUB por segmento, elasticidades y normalidad residual."""
    comb_df = seg_comp_res["combined_cv_df"]
    log_res = seg_comp_res["log"]
    raw_res = seg_comp_res["raw"]
    prof = log_res["segment_profiles_df"]
    seg_te = test_eval_res["segment_test_df"]

    fig, axes = plt.subplots(2, 2, figsize=(16.2, 10.4))

    # [0,0] CV 10-fold en RUB/mes: Global vs Segmentado en ambos targets
    key_strats = comb_df[
        comb_df["estrategia"].isin(["Global Ridge (45)", "Global + Interacciones Clúster", "Segmentado RidgeCV (5 rectas)"])
    ].copy()
    key_strats["label"] = key_strats["estrategia"] + " [" + key_strats["target_scale"] + "]"
    key_strats = key_strats.sort_values("MAE_RUB").reset_index(drop=True)
    y_pos = np.arange(len(key_strats))
    colors = ["#2CA02C" if ("Segmentado" in lbl and "log_rent" in lbl) else ("#FF7F0E" if "RUB crudo" in lbl else "#4C78A8") for lbl in key_strats["label"]]
    axes[0, 0].barh(y_pos, key_strats["MAE_RUB"], color=colors, alpha=0.90)
    for i, r in key_strats.iterrows():
        axes[0, 0].text(float(r["MAE_RUB"]) + 80, i, f"{r['MAE_RUB']:,.0f} RUB (R²={r['R2_RUB']:.3f})", va="center", fontsize=8.1)
    axes[0, 0].set_yticks(y_pos)
    axes[0, 0].set_yticklabels(key_strats["label"], fontsize=8.3)
    axes[0, 0].set_xlim(0, float(key_strats["MAE_RUB"].max()) * 1.38)
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_title("CV 10-Fold en train: RUB crudo vs log_rent (↓ menor MAE = mejor)")
    axes[0, 0].set_xlabel("MAE OOF en RUB/mes (↓ menor es mejor)")

    # [0,1] Error MAE RUB en TEST por segmento
    x = np.arange(len(seg_te))
    w = 0.27
    axes[0, 1].bar(x - w, seg_te["MAE_RUB_OLS_Global_log"], width=w, color="#4C78A8", label="OLS Global [log_rent]")
    if "MAE_RUB_Segmentado_crudo" in seg_te.columns:
        axes[0, 1].bar(x, seg_te["MAE_RUB_Segmentado_crudo"], width=w, color="#FF7F0E", label="Segmentado RidgeCV [RUB crudo]")
    axes[0, 1].bar(x + w, seg_te["MAE_RUB_Segmentado_log"], width=w, color="#2CA02C", label="Segmentado RidgeCV [log_rent]")
    for i, r in seg_te.iterrows():
        axes[0, 1].text(i + w, float(r["MAE_RUB_Segmentado_log"]) + 180, f"{r['MAE_RUB_Segmentado_log']/1000:.1f}k", ha="center", fontsize=7.6)
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels([f"C{int(r['cluster_id'])}\n(n={int(r['n_test'])})" for _, r in seg_te.iterrows()], fontsize=8.5)
    ymax_te = float(max(seg_te["MAE_RUB_OLS_Global_log"].max(), seg_te.get("MAE_RUB_Segmentado_crudo", pd.Series([0])).max()))
    axes[0, 1].set_ylim(0, ymax_te * 1.16)
    axes[0, 1].set_title("Error MAE por segmento en TEST (↓ menor es mejor)")
    axes[0, 1].set_ylabel("MAE en RUB/mes sobre test (↓ menor es mejor)")
    axes[0, 1].legend(fontsize=8.0, frameon=True)

    # [1,0] Heatmap de elasticidades locales (betas por segmento en log_rent)
    beta_cols = ["beta_log_area_z", "beta_log_center_z", "beta_log_metro_z", "beta_renovation_designer"]
    mat = prof.set_index("segmento")[beta_cols]
    mat.columns = ["Área (log_z)", "Dist. centro (log_z)", "Min. metro (log_z)", "Renov. Designer"]
    sns.heatmap(mat, annot=True, fmt=".3f", cmap="RdBu_r", center=0.0, ax=axes[1, 0], cbar_kws={"label": "Coeficiente β sobre log_rent"})
    axes[1, 0].set_title("Elasticidades locales aprendidas (Segmentado log_rent)")
    axes[1, 0].set_xlabel("")
    axes[1, 0].set_ylabel("")

    # [1,1] Residuales estandarizados OOF: Segmentado RUB crudo vs Segmentado log_rent vs N(0,1)
    r_raw_s = raw_res["oof_resid_seg_std"]
    r_log_s = log_res["oof_resid_seg_std"]
    grid = np.linspace(-4.0, 4.0, 300)
    axes[1, 1].plot(grid, stats.norm.pdf(grid), color="#333333", linestyle="--", lw=1.4, label="Normal teórica N(0,1)")
    sns.kdeplot(np.clip(r_raw_s, -4.5, 4.5), ax=axes[1, 1], color="#FF7F0E", lw=2.0, label=f"Segmentado RUB crudo (skew={stats.skew(r_raw_s):.2f})")
    sns.kdeplot(np.clip(r_log_s, -4.5, 4.5), ax=axes[1, 1], color="#2CA02C", lw=2.0, label=f"Segmentado log_rent (skew={stats.skew(r_log_s):.2f})")
    axes[1, 1].axvline(0.0, color="#666666", linestyle=":", lw=1.0)
    axes[1, 1].set_xlim(-4.0, 4.0)
    axes[1, 1].set_title("Normalidad residual tras segmentar: Crudo vs log_rent (≈ N(0,1) = mejor)")
    axes[1, 1].set_xlabel("Residuo OOF estandarizado")
    axes[1, 1].set_ylabel("Densidad")
    axes[1, 1].legend(fontsize=8.1, frameon=True)

    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_test_benchmark(
    test_df: pd.DataFrame,
    test_eval_res: dict[str, Any],
    save_path: Path | None = None,
) -> None:
    """Grilla 1x3 unificada en test: R²_RUB (↑), MAE/RMSE RUB (↓) y Real vs Predicho del ganador."""
    bench = test_eval_res["benchmark_test_df"]
    fig, axes = plt.subplots(1, 3, figsize=(20.0, max(6.4, 0.42 * len(bench))))

    # [0] Ranking por R² en RUB reales en test
    y = np.arange(len(bench))
    colors = [
        "#2CA02C" if i == 0 else ("#FF7F0E" if r["target_scale"] == "RUB crudo" else "#4C78A8")
        for i, r in bench.iterrows()
    ]
    axes[0].barh(y, bench["R2_RUB_test"], color=colors, alpha=0.88)
    for i, r in bench.iterrows():
        neg_txt = f" | {int(r['preds_neg_test'])}<0" if int(r["preds_neg_test"]) > 0 else ""
        axes[0].text(float(r["R2_RUB_test"]) + 0.002, i, f"{r['R2_RUB_test']:.4f}{neg_txt}", va="center", fontsize=7.6)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(bench["modelo"], fontsize=8.0)
    axes[0].set_xlim(min(0.78, float(bench["R2_RUB_test"].min()) - 0.02), float(bench["R2_RUB_test"].max()) + 0.065)
    axes[0].invert_yaxis()
    axes[0].set_title("TEST: R² en RUB/mes reales (↑ mayor es mejor)")
    axes[0].set_xlabel("R² en escala real RUB/mes (↑ mayor es mejor)")

    # [1] MAE y RMSE en RUB/mes sobre test
    h = 0.36
    axes[1].barh(y - h / 2, bench["MAE_RUB_test"], height=h, color="#E45756", alpha=0.88, label="MAE RUB/mes (↓)")
    axes[1].barh(y + h / 2, bench["RMSE_RUB_test"], height=h, color="#FF9D9A", alpha=0.92, label="RMSE RUB/mes (↓)")
    for i, r in bench.iterrows():
        axes[1].text(float(r["MAE_RUB_test"]) + 100, i - h / 2, f"{r['MAE_RUB_test']:,.0f}", va="center", fontsize=7.3)
        axes[1].text(float(r["RMSE_RUB_test"]) + 100, i + h / 2, f"{r['RMSE_RUB_test']:,.0f}", va="center", fontsize=7.3)
    axes[1].set_yticks(y)
    axes[1].tick_params(labelleft=False)
    axes[1].set_xlim(0, float(bench["RMSE_RUB_test"].max()) * 1.44)
    axes[1].invert_yaxis()
    axes[1].set_title("Error económico unificado en TEST (↓ menor es mejor)")
    axes[1].set_xlabel("Error en rublos/mes (↓ menor es mejor)")
    axes[1].legend(fontsize=8.3, loc="upper right", frameon=True)

    # [2] Predicho vs Real en RUB/mes del campeón final
    best_name = str(bench.iloc[0]["modelo"])
    y_true_rub = test_df[TARGET].to_numpy() / 1000.0
    y_pred_rub = np.maximum(test_eval_res["predictions_test_rub"][best_name], 1.0) / 1000.0
    clusters = test_df["cluster_market_id"].astype(int).to_numpy()
    for cid in sorted(np.unique(clusters)):
        m = clusters == cid
        axes[2].scatter(y_true_rub[m], y_pred_rub[m], s=10, alpha=0.45, color=CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)], label=f"C{cid}")
    lo = float(min(y_true_rub.min(), y_pred_rub.min())) * 0.9
    hi = float(max(y_true_rub.max(), y_pred_rub.max())) * 1.05
    grid = np.linspace(lo, hi, 100)
    axes[2].plot(grid, grid, color="#222222", lw=1.6, label="Identidad y=x")
    axes[2].plot(grid, grid * 1.2, color="#666666", lw=1.0, linestyle="--", label="Banda ±20%")
    axes[2].plot(grid, grid * 0.8, color="#666666", lw=1.0, linestyle="--")
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_title(f"TEST: Real vs Predicho — {best_name}")
    axes[2].set_xlabel("Alquiler real en test (miles RUB/mes, escala log)")
    axes[2].set_ylabel("Alquiler predicho en test (miles RUB/mes, escala log)")
    axes[2].legend(fontsize=7.8, loc="upper left", ncol=2, frameon=True)

    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_classification_tuning_and_tree(
    tuning_res: dict[str, Any],
    feature_names: list[str],
    save_path: Path | None = None,
) -> None:
    """Grilla 1x3: curva K (KNN), profundidad (Árbol) y reglas del árbol interpretable (prof=3)."""
    from sklearn.tree import plot_tree

    fig, axes = plt.subplots(1, 3, figsize=(22.0, 6.2), gridspec_kw={"width_ratios": [0.95, 0.95, 1.95]})

    # [0] KNN
    kdf = tuning_res["knn_curve_df"]
    ax0 = axes[0]
    ax0.plot(kdf["K"], kdf["F1_train"], marker="o", ms=4, ls="--", color="#2563EB", label="F1 Train")
    ax0.plot(kdf["K"], kdf["F1_cv"], marker="s", ms=4.5, lw=2.0, color="#DC2626", label="F1 CV (↑)")
    ax0.plot(kdf["K"], kdf["AUC_cv"], marker="^", ms=4, lw=1.7, color="#16A34A", label="AUC CV (↑)")
    ax0.axvline(tuning_res["best_k"], color="#16A34A", ls=":", lw=1.6, label=f"Mejor K={tuning_res['best_k']}")
    ax0.set_title("KNN: elección de K (K chico=overfit / K grande=underfit)")
    ax0.set_xlabel("Cantidad de vecinos K")
    ax0.set_ylabel("Métrica en train / CV 5-fold (↑ mayor es mejor)")
    ax0.legend(fontsize=8.0, frameon=True)

    # [1] Decision Tree
    tdf = tuning_res["tree_curve_df"]
    ax1 = axes[1]
    ax1.plot(tdf["max_depth"], tdf["F1_train"], marker="o", ms=4, ls="--", color="#2563EB", label="F1 Train")
    ax1.plot(tdf["max_depth"], tdf["F1_cv"], marker="s", ms=4.5, lw=2.0, color="#DC2626", label="F1 CV (↑)")
    ax1.plot(tdf["max_depth"], tdf["AUC_cv"], marker="^", ms=4, lw=1.7, color="#16A34A", label="AUC CV (↑)")
    ax1.axvline(tuning_res["best_depth"], color="#16A34A", ls=":", lw=1.6, label=f"Mejor prof.={tuning_res['best_depth']}")
    ax1.set_title("Árbol de Decisión: profundidad vs sobreajuste (↑ CV)")
    ax1.set_xlabel("Profundidad máxima (max_depth)")
    ax1.set_ylabel("Métrica en train / CV 5-fold (↑ mayor es mejor)")
    ax1.legend(fontsize=8.0, frameon=True)

    # [2] Árbol interpretable prof=3
    ax2 = axes[2]
    short_names = [
        n.replace("building_type_", "bt:").replace("renovation_", "ren:").replace("okrug_", "ok:").replace("metro_line_", "ml:")
        for n in feature_names
    ]
    plot_tree(
        tuning_res["tree_viz"],
        feature_names=short_names,
        class_names=["No Prem.", "Premium"],
        filled=True,
        rounded=True,
        proportion=True,
        impurity=False,
        fontsize=6,
        ax=ax2,
    )
    ax2.set_title("Reglas interpretables (Árbol prof=3, Top 10% Premium)")

    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_xgb_lr_threshold_importance(
    xgb_es_res: dict[str, Any],
    binary_cv_res: dict[str, Any],
    save_path: Path | None = None,
) -> None:
    """Grilla 1x3: tasa de aprendizaje + early stopping XGBoost, umbral OOF e importancias RF vs XGB."""
    fig, axes = plt.subplots(1, 3, figsize=(20.0, 5.8))

    # [0] XGBoost learning_rate + early stopping
    ax0 = axes[0]
    lr_colors = {0.3: "#DC2626", 0.1: "#2563EB", 0.03: "#16A34A"}
    for lr, rec in sorted(xgb_es_res["curves"].items(), reverse=True):
        iters = np.arange(1, len(rec["val_logloss"]) + 1)
        col = lr_colors.get(lr, "#64748B")
        ax0.plot(iters, rec["val_logloss"], lw=1.9, color=col, label=f"η={lr} (ópt={rec['best_iteration']} árb., loss={rec['best_val_logloss']:.4f})")
        ax0.scatter([rec["best_iteration"]], [rec["best_val_logloss"]], color=col, marker="*", s=110, zorder=5)
    ax0.set_xscale("log")
    ax0.set_title("XGBoost: tasa de aprendizaje y early stopping (↓ logloss)")
    ax0.set_xlabel("Cantidad de árboles (escala logarítmica)")
    ax0.set_ylabel("Log loss de validación interna en train (↓)")
    ax0.legend(fontsize=7.9, frameon=True)

    # [1] Umbral t en OOF train
    ax1 = axes[1]
    th = binary_cv_res["threshold_df"]
    t_opt = binary_cv_res["best_threshold_oof"]
    ax1.plot(th["umbral"], th["Precision"], lw=1.9, color="#2563EB", label="Precision (↑)")
    ax1.plot(th["umbral"], th["Recall"], lw=1.9, color="#DC2626", label="Recall / Sensibilidad (↑)")
    ax1.plot(th["umbral"], th["Specificity"], lw=1.7, ls="--", color="#64748B", label="Specificity (↑)")
    ax1.plot(th["umbral"], th["F1"], lw=2.2, color="#16A34A", label="F1-Score (↑)")
    ax1.axvline(0.50, color="#9CA3AF", ls=":", lw=1.3, label="Umbral estándar (0,50)")
    ax1.axvline(t_opt, color="#16A34A", ls="--", lw=1.6, label=f"Umbral OOF óptimo ({t_opt:.2f})")
    ax1.set_title(f"Tradeoff de umbral — {binary_cv_res['best_prob_model']} (OOF train)")
    ax1.set_xlabel("Umbral de probabilidad para clase Premium")
    ax1.set_ylabel("Valor de la métrica (↑ mayor es mejor)")
    ax1.legend(fontsize=7.6, loc="lower center", ncol=2, frameon=True)

    # [2] Importancias RF vs XGBoost
    ax2 = axes[2]
    imp = binary_cv_res["importance_df"].head(12).iloc[::-1]
    y = np.arange(len(imp))
    h = 0.36
    ax2.barh(y + h / 2, imp["importancia_XGB"], height=h, color="#16A34A", alpha=0.9, label="XGBoost (gain/split)")
    ax2.barh(y - h / 2, imp["importancia_RF"], height=h, color="#4C78A8", alpha=0.85, label="Random Forest (Gini)")
    ax2.set_yticks(y)
    ax2.set_yticklabels(imp["variable"], fontsize=8.0)
    ax2.set_title("Top 12 predictores: XGBoost vs Random Forest (↑ mayor = más aporte)")
    ax2.set_xlabel("Importancia relativa (↑ mayor es mejor)")
    ax2.legend(fontsize=8.0, loc="lower right", frameon=True)

    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_binary_test_comparison(
    y_bin_test: np.ndarray,
    binary_test_res: dict[str, Any],
    cm_left_name: str,
    cm_right_name: str,
    save_path: Path | None = None,
) -> None:
    """Grilla 2x2: ranking TEST, curvas ROC y dos matrices de confusión clave."""
    from sklearn.metrics import confusion_matrix

    bench = binary_test_res["benchmark_test_df"].iloc[::-1]
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 11.4))

    # [0,0] Ranking F1, Recall, Precision, AUC
    ax0 = axes[0, 0]
    y = np.arange(len(bench))
    h = 0.25
    ax0.barh(y + h, bench["F1"], height=h, color="#16A34A", label="F1-Score (↑)")
    ax0.barh(y, bench["Recall"], height=h, color="#DC2626", alpha=0.85, label="Recall (↑)")
    ax0.barh(y - h, bench["Precision"], height=h, color="#2563EB", alpha=0.85, label="Precision (↑)")
    for i, (_, r) in enumerate(bench.iterrows()):
        ax0.text(max(r["F1"], r["Recall"], r["Precision"]) + 0.012, i, f"F1={r['F1']:.3f}", va="center", fontsize=7.5)
    ax0.set_yticks(y)
    ax0.set_yticklabels(bench["modelo"], fontsize=7.9)
    ax0.set_xlim(0.0, 1.12)
    ax0.set_title("TEST Premium (Top 10%): F1, Recall y Precision (↑ mayor es mejor)")
    ax0.set_xlabel("Métrica en test (↑ mayor es mejor)")
    ax0.legend(fontsize=8.0, loc="lower right", frameon=True)

    # [0,1] Curvas ROC
    ax1 = axes[0, 1]
    roc_keys = [
        k for k in ["XGBoost (estándar)", "XGBoost (balanceado)", "Gradient Boosting", "Random Forest", "Regresión Logística", "Regresor 05 + corte p90"]
        if k in binary_test_res["roc_data"]
    ]
    roc_colors = ["#16A34A", "#0D9488", "#2563EB", "#F59E0B", "#8B5CF6", "#DC2626"]
    for k, col in zip(roc_keys, roc_colors):
        fpr, tpr, auc_v = binary_test_res["roc_data"][k]
        ls = "--" if k.startswith("Regresor 05") else "-"
        ax1.plot(fpr, tpr, lw=1.9, ls=ls, color=col, label=f"{k} (AUC={auc_v:.4f})")
    ax1.plot([0, 1], [0, 1], ls=":", lw=1.2, color="#64748B", label="Azar (AUC=0.5000)")
    ax1.set_title("Curvas ROC en TEST — is_premium_p90 (↑ AUC mayor es mejor)")
    ax1.set_xlabel("Tasa de Falsos Positivos (1 − Specificity)")
    ax1.set_ylabel("Tasa de Verdaderos Positivos (Recall)")
    ax1.legend(fontsize=7.9, loc="lower right", frameon=True)

    # [1,0] y [1,1] Matrices de confusión
    for ax_cm, m_name in [(axes[1, 0], cm_left_name), (axes[1, 1], cm_right_name)]:
        preds = binary_test_res["test_preds"][m_name]
        cm = confusion_matrix(y_bin_test, preds, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        rec = tp / max(tp + fn, 1)
        prec = tp / max(tp + fp, 1)
        spec = tn / max(tn + fp, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        cm_pct = cm / cm.sum(axis=1, keepdims=True)
        labels = np.array([[f"{cm[i,j]:,}\n({100*cm_pct[i,j]:.1f}%)" for j in range(2)] for i in range(2)])
        sns.heatmap(
            cm_pct,
            annot=labels,
            fmt="",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            cbar=False,
            ax=ax_cm,
            xticklabels=["Pred: No Prem.", "Pred: Premium"],
            yticklabels=["Real: No Prem.", "Real: Premium"],
            annot_kws={"fontsize": 10.5, "weight": "bold"},
        )
        ax_cm.set_title(f"{m_name}\nF1={f1:.3f} | Recall={rec:.3f} | Prec={prec:.3f} | Spec={spec:.3f}", fontsize=10.2)

    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_multiclass_and_residual_note(
    y_seg_test: np.ndarray,
    mc_res: dict[str, Any],
    reg_preds_test: pd.DataFrame,
    save_path: Path | None = None,
) -> None:
    """Grilla 1x3: comparativa multiclase rent_segment vs 05, matriz 3x3 y residuos % de 05."""
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.7))

    # [0] Accuracy y F1 Macro
    ax0 = axes[0]
    mdf = mc_res["benchmark_test_df"].iloc[::-1]
    y = np.arange(len(mdf))
    h = 0.34
    ax0.barh(y + h / 2, mdf["Accuracy"], height=h, color="#4C78A8", label="Accuracy (↑)")
    ax0.barh(y - h / 2, mdf["F1_macro"], height=h, color="#16A34A", label="F1 Macro (↑)")
    for i, (_, r) in enumerate(mdf.iterrows()):
        ax0.text(float(r["F1_macro"]) + 0.004, i - h / 2, f"{r['F1_macro']:.4f}", va="center", fontsize=7.8)
        ax0.text(float(r["Accuracy"]) + 0.004, i + h / 2, f"{r['Accuracy']:.4f}", va="center", fontsize=7.8)
    ax0.set_yticks(y)
    ax0.set_yticklabels(mdf["modelo"], fontsize=8.3)
    ax0.set_xlim(max(0.65, float(mdf["F1_macro"].min()) - 0.05), 1.02)
    ax0.set_title("TEST rent_segment (3 clases) vs Regresor 05 (↑ mayor es mejor)")
    ax0.set_xlabel("Métrica en test (↑ mayor es mejor)")
    ax0.legend(fontsize=8.0, loc="lower right", frameon=True)

    # [1] Matriz de confusión 3x3 mejor clasificador directo
    ax1 = axes[1]
    best_mc = mc_res["best_direct_model"]
    cm = mc_res["confusion_matrices"][best_mc]
    cm_pct = cm / cm.sum(axis=1, keepdims=True)
    annot = np.array([[f"{cm[i,j]:,}\n({100*cm_pct[i,j]:.1f}%)" for j in range(3)] for i in range(3)])
    cls_lbls = ["Bajo", "Medio", "Alto"]
    sns.heatmap(
        cm_pct,
        annot=annot,
        fmt="",
        cmap="Greens",
        vmin=0.0,
        vmax=1.0,
        cbar=False,
        ax=ax1,
        xticklabels=[f"Pred: {c}" for c in cls_lbls],
        yticklabels=[f"Real: {c}" for c in cls_lbls],
        annot_kws={"fontsize": 9.2, "weight": "bold"},
    )
    ax1.set_title(f"Matriz de Confusión 3×3 — {best_mc}\n(diagonal más alta = mejor)")

    # [2] Residuo relativo del regresor 05 (oportunidad vs sobreprecio)
    ax2 = axes[2]
    err_pct = 100.0 * (reg_preds_test[TARGET] - reg_preds_test["pred_rub_segmentado_log"]) / reg_preds_test["pred_rub_segmentado_log"]
    err_clip = np.clip(err_pct, -50, 50)
    ax2.hist(err_clip, bins=55, color="#64748B", alpha=0.72, edgecolor="white", linewidth=0.4)
    n_opp = int((err_pct < -15).sum())
    n_over = int((err_pct > 15).sum())
    ax2.axvline(-15, color="#16A34A", ls="--", lw=1.7, label=f"Oportunidad < −15%: {n_opp} ({100*n_opp/len(err_pct):.1f}%)")
    ax2.axvline(15, color="#DC2626", ls="--", lw=1.7, label=f"Sobreprecio > +15%: {n_over} ({100*n_over/len(err_pct):.1f}%)")
    ax2.axvline(0, color="#0F172A", ls=":", lw=1.2)
    ax2.set_title("Por qué gangas/sobreprecios salen del residuo de 05 (no de X)")
    ax2.set_xlabel("Diferencia relativa: (publicado − pred_05) / pred_05 (%)")
    ax2.set_ylabel("Cantidad de avisos en test")
    ax2.legend(fontsize=7.8, loc="upper right", frameon=True)

    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_c0_residual_diagnosis(
    cluster_diag_df: pd.DataFrame,
    c0_resid_res: dict[str, Any],
    save_path: Path | None = None,
) -> None:
    """Grilla 1x3: priorización de C0, sesgo intradistrital y parábola temporal 2021-2026."""
    fig, axes = plt.subplots(1, 3, figsize=(20.0, 5.8))

    # [0] Comparativa C0..C4 (RMSE_log CV y MAE_RUB test)
    ax0 = axes[0]
    y = np.arange(len(cluster_diag_df))
    colors = ["#DC2626" if int(c) == 0 else "#4C78A8" for c in cluster_diag_df["cluster_id"]]
    ax0.barh(y, cluster_diag_df["RMSE_log_CV_05"], color=colors, alpha=0.88, height=0.62)
    for i, r in cluster_diag_df.iterrows():
        ax0.text(float(r["RMSE_log_CV_05"]) + 0.002, i, f"{r['RMSE_log_CV_05']:.4f} | MAE {r['MAE_RUB_test_05']:,.0f} RUB", va="center", fontsize=7.9)
    ax0.set_yticks(y)
    ax0.set_yticklabels([f"C{r['cluster_id']} ({r['prem_pct_train']:.0f}% Prem.)" for _, r in cluster_diag_df.iterrows()], fontsize=8.4)
    ax0.set_xlim(0.0, float(cluster_diag_df["RMSE_log_CV_05"].max()) * 1.48)
    ax0.invert_yaxis()
    ax0.set_title("Error base de 05 por clúster (↓ menor es mejor)")
    ax0.set_xlabel("RMSE_log OOF en train (C0 en rojo = mayor error)")

    # [1] Residuales medios por distrito en C0 (top 6 positivos y bottom 6 negativos)
    ax1 = axes[1]
    ddf = c0_resid_res["by_district_df"]
    show_d = pd.concat([ddf.head(6), ddf.tail(6)], ignore_index=True).iloc[::-1]
    d_cols = ["#16A34A" if v < 0 else "#DC2626" for v in show_d["media"]]
    ax1.barh(np.arange(len(show_d)), show_d["media"], color=d_cols, alpha=0.88, height=0.65)
    ax1.axvline(0.0, color="#0F172A", lw=1.0)
    for i, (_, r) in enumerate(show_d.iterrows()):
        offset = 0.005 if r["media"] >= 0 else -0.005
        ha = "left" if r["media"] >= 0 else "right"
        ax1.text(float(r["media"]) + offset, i, f"{r['media']:+.3f} (n={int(r['n'])})", va="center", ha=ha, fontsize=7.4)
    ax1.set_yticks(np.arange(len(show_d)))
    ax1.set_yticklabels(show_d["district"], fontsize=8.1)
    ax1.set_xlim(float(show_d["media"].min()) - 0.085, float(show_d["media"].max()) + 0.095)
    ax1.set_title("C0: sesgo residual oculto por distrito (≈0 = mejor)")
    ax1.set_xlabel("Residuo medio en log_rent (+subestima / −sobreestima)")

    # [2] Parábola temporal year_posted en C0
    ax2 = axes[2]
    ydf = c0_resid_res["by_year_df"]
    ax2.plot(ydf["year_posted"], ydf["media"], marker="o", ms=7, lw=2.2, color="#2563EB")
    ax2.axhline(0.0, color="#DC2626", ls="--", lw=1.2)
    ax2.fill_between(ydf["year_posted"], 0.0, ydf["media"], where=ydf["media"] >= 0, color="#FCA5A5", alpha=0.35, interpolate=True)
    ax2.fill_between(ydf["year_posted"], 0.0, ydf["media"], where=ydf["media"] < 0, color="#93C5FD", alpha=0.35, interpolate=True)
    for _, r in ydf.iterrows():
        ax2.annotate(f"{r['media']:+.3f}", (r["year_posted"], r["media"]), textcoords="offset points", xytext=(0, 8 if r["media"] >= 0 else -13), ha="center", fontsize=8.0)
    ax2.set_ylim(float(ydf["media"].min()) - 0.02, float(ydf["media"].max()) + 0.02)
    ax2.set_title("C0: curvatura temporal residual (U invertida, ≈0 = mejor)")
    ax2.set_xlabel("Año de publicación (year_posted)")
    ax2.set_ylabel("Residuo medio en log_rent")

    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_c0_regression_ablations(
    abl_df: pd.DataFrame,
    c0_test_df: pd.DataFrame,
    c0_oof_base: np.ndarray,
    c0_oof_best: np.ndarray,
    y_c0_train_log: np.ndarray,
    save_path: Path | None = None,
) -> None:
    """Grilla 1x3: ablaciones en CV, 8 familias en TEST y densidad residual antes vs después en C0."""
    fig, axes = plt.subplots(1, 3, figsize=(20.2, 5.8))

    # [0] Ablaciones en CV
    ax0 = axes[0]
    adf = abl_df.iloc[::-1]
    y0 = np.arange(len(adf))
    cols0 = ["#16A34A" if i == int(np.argmin(adf["RMSE_log"])) else "#4C78A8" for i in range(len(adf))]
    ax0.barh(y0, adf["RMSE_log"], color=cols0, alpha=0.9, height=0.64)
    for i, (_, r) in enumerate(adf.iterrows()):
        ax0.text(float(r["RMSE_log"]) + 0.0015, i, f"{r['RMSE_log']:.4f} | {r['MAE_RUB']:,.0f} RUB", va="center", fontsize=7.6)
    ax0.set_yticks(y0)
    ax0.set_yticklabels(adf["configuracion"], fontsize=7.9)
    ax0.set_xlim(0.0, float(adf["RMSE_log"].max()) * 1.44)
    ax0.set_title("C0: ablación de features en CV 5-Fold (↓ menor es mejor)")
    ax0.set_xlabel("RMSE_log OOF en train (↓ menor es mejor)")

    # [1] Comparativa 8 modelos en TEST sobre C0 refinado
    ax1 = axes[1]
    mdf = c0_test_df.iloc[::-1]
    y1 = np.arange(len(mdf))
    cols1 = ["#16A34A" if i == len(mdf) - 1 else ("#2563EB" if m not in ("Random Forest", "Gradient Boosting", "XGBoost") else "#F59E0B") for i, m in enumerate(mdf["modelo"])]
    ax1.barh(y1, mdf["MAE_RUB"], color=cols1, alpha=0.9, height=0.64)
    for i, (_, r) in enumerate(mdf.iterrows()):
        ax1.text(float(r["MAE_RUB"]) + 120, i, f"{r['MAE_RUB']:,.0f} RUB (R²={r['R2_log']:.3f})", va="center", fontsize=7.6)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(mdf["modelo"], fontsize=8.3)
    ax1.set_xlim(0.0, float(mdf["MAE_RUB"].max()) * 1.40)
    ax1.set_title("C0 TEST: Lineales refinados vs Árboles/Boosting (↓ MAE)")
    ax1.set_xlabel("MAE en RUB/mes sobre C0 test (azul=lineal, naranja=árbol)")

    # [2] Densidad residual antes vs después en C0
    ax2 = axes[2]
    r_base = y_c0_train_log - c0_oof_base
    r_best = y_c0_train_log - c0_oof_best
    sns.kdeplot(r_base, ax=ax2, color="#DC2626", lw=2.0, label=f"05 Base (std={np.std(r_base):.4f})")
    sns.kdeplot(r_best, ax=ax2, color="#16A34A", lw=2.2, label=f"07 Refinado (std={np.std(r_best):.4f})")
    ax2.axvline(0.0, color="#0F172A", ls=":", lw=1.0)
    ax2.set_xlim(-0.45, 0.45)
    ax2.set_title("C0: contracción de la distribución residual (más angosta = mejor)")
    ax2.set_xlabel("Residuo OOF en log_rent")
    ax2.set_ylabel("Densidad")
    ax2.legend(fontsize=8.2, frameon=True)

    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_global_tuning_per_cluster(
    reg_res: dict[str, Any],
    save_path: Path | None = None,
) -> None:
    """Grilla 1x3: MAE_RUB por clúster (05 vs 07), RMSE_log con ganador y primas de negocio por distrito en C0."""
    fig, axes = plt.subplots(1, 3, figsize=(20.2, 5.9))
    wdf = reg_res["cluster_winners_df"]

    # [0] MAE_RUB TEST 05 vs 07 por clúster
    ax0 = axes[0]
    x = np.arange(len(wdf))
    w = 0.36
    ax0.bar(x - w / 2, wdf["MAE_RUB_test_05"], width=w, color="#94A3B8", label="05: Seg. RidgeCV base")
    ax0.bar(x + w / 2, wdf["MAE_RUB_test_07"], width=w, color="#16A34A", label="07: Mejor modelo afinado")
    for i, r in wdf.iterrows():
        ax0.text(i + w / 2, float(r["MAE_RUB_test_07"]) + 200, f"−{r['Mejora_MAE_pct']:.0f}%", ha="center", fontsize=8.0, color="#15803D", weight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels([f"C{int(r['cluster_id'])}\n({r['mejor_modelo']})" for _, r in wdf.iterrows()], fontsize=7.6)
    ax0.set_ylim(0, float(wdf["MAE_RUB_test_05"].max()) * 1.18)
    ax0.set_title("TEST por clúster: MAE RUB/mes 05 vs 07 (↓ menor es mejor)")
    ax0.set_ylabel("MAE en RUB/mes (↓ menor es mejor)")
    ax0.legend(fontsize=8.2, frameon=True)

    # [1] RMSE_log TEST 05 vs 07 por clúster
    ax1 = axes[1]
    ax1.bar(x - w / 2, wdf["RMSE_log_test_05"], width=w, color="#94A3B8", label="05 Base")
    ax1.bar(x + w / 2, wdf["RMSE_log_test_07"], width=w, color="#2563EB", label="07 Afinado")
    for i, r in wdf.iterrows():
        ax1.text(i + w / 2, float(r["RMSE_log_test_07"]) + 0.0025, f"{r['RMSE_log_test_07']:.3f}", ha="center", fontsize=7.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"C{int(c)}" for c in wdf["cluster_id"]], fontsize=8.6)
    ax1.set_ylim(0, float(wdf["RMSE_log_test_05"].max()) * 1.18)
    ax1.set_title("TEST por clúster: RMSE_log 05 vs 07 (↓ menor es mejor)")
    ax1.set_ylabel("RMSE_log (↓ menor es mejor)")
    ax1.legend(fontsize=8.2, frameon=True)

    # [2] Primas/descuentos de negocio por distrito en C0
    ax2 = axes[2]
    ddf = reg_res["c0_district_premiums_df"]
    show = pd.concat([ddf.head(6), ddf.tail(6)], ignore_index=True).iloc[::-1]
    pcols = ["#16A34A" if v < 0 else "#DC2626" for v in show["efecto_pct"]]
    ax2.barh(np.arange(len(show)), show["efecto_pct"], color=pcols, alpha=0.88, height=0.65)
    ax2.axvline(0.0, color="#0F172A", lw=1.0)
    for i, (_, r) in enumerate(show.iterrows()):
        off = 1.0 if r["efecto_pct"] >= 0 else -1.0
        ha = "left" if r["efecto_pct"] >= 0 else "right"
        ax2.text(float(r["efecto_pct"]) + off, i, f"{r['efecto_pct']:+.1f}%", va="center", ha=ha, fontsize=7.6)
    ax2.set_yticks(np.arange(len(show)))
    ax2.set_yticklabels(show["district"], fontsize=8.0)
    ax2.set_xlim(float(show["efecto_pct"].min()) - 10, float(show["efecto_pct"].max()) + 12)
    ax2.set_title("C0 negocio: prima/descuento por distrito (vs ref. C0)")
    ax2.set_xlabel("Ajuste estimado en alquiler mensual (%)")

    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()


def plot_classification_refinement_and_business(
    clf_res: dict[str, Any],
    test_df: pd.DataFrame,
    reg_preds_test: pd.DataFrame,
    reg_pred_rub_07: np.ndarray,
    save_path: Path | None = None,
) -> None:
    """Grilla 1x3: mejora F1/AUC por clúster, comparativa global is_premium y alertas de oportunidad."""
    fig, axes = plt.subplots(1, 3, figsize=(20.0, 5.7))

    # [0] C0/C1/C2 F1 antes vs después
    ax0 = axes[0]
    cdf = clf_res["cluster_clf_summary_df"]
    x = np.arange(len(cdf))
    w = 0.35
    ax0.bar(x - w / 2, cdf["F1_test_06"], width=w, color="#94A3B8", label="06: XGBoost Global")
    ax0.bar(x + w / 2, cdf["F1_test_07"], width=w, color="#16A34A", label="07: Especialista afinado")
    for i, r in cdf.iterrows():
        ax0.text(i - w / 2, float(r["F1_test_06"]) + 0.012, f"{r['F1_test_06']:.3f}", ha="center", fontsize=7.6)
        ax0.text(i + w / 2, float(r["F1_test_07"]) + 0.012, f"{r['F1_test_07']:.3f}", ha="center", fontsize=7.6)
    ax0.set_xticks(x)
    ax0.set_xticklabels([f"C{int(r['cluster_id'])}\n(AUC {r['AUC_test_06']:.3f}→{r['AUC_test_07']:.3f})" for _, r in cdf.iterrows()], fontsize=7.7)
    ax0.set_ylim(0.0, 1.08)
    ax0.set_title("TEST Premium por clúster: F1 06 vs 07 (↑ mayor es mejor)")
    ax0.set_ylabel("F1-Score (↑ mayor es mejor)")
    ax0.legend(fontsize=8.0, loc="lower left", frameon=True)

    # [1] Impacto global is_premium_p90 TEST
    ax1 = axes[1]
    gdf = clf_res["global_clf_test_df"].iloc[::-1]
    yg = np.arange(len(gdf))
    h = 0.34
    ax1.barh(yg + h / 2, gdf["F1"], height=h, color="#16A34A", label="F1-Score (↑)")
    ax1.barh(yg - h / 2, gdf["Recall"], height=h, color="#DC2626", alpha=0.85, label="Recall (↑)")
    for i, (_, r) in enumerate(gdf.iterrows()):
        ax1.text(float(r["F1"]) + 0.008, i + h / 2, f"{r['F1']:.4f}", va="center", fontsize=7.8)
        ax1.text(float(r["Recall"]) + 0.008, i - h / 2, f"{r['Recall']:.4f}", va="center", fontsize=7.8)
    ax1.set_yticks(yg)
    ax1.set_yticklabels(gdf["estrategia"], fontsize=8.0)
    ax1.set_xlim(0.65, 1.05)
    ax1.set_title("TEST global Premium (n=4.000): 06 vs 07 (↑ mayor es mejor)")
    ax1.set_xlabel("Métrica en test (↑ mayor es mejor)")
    ax1.legend(fontsize=8.0, loc="lower right", frameon=True)

    # [2] Negocio: reducción de falsas alertas de oportunidad / sobreprecio
    ax2 = axes[2]
    y_true = test_df[TARGET].to_numpy()
    err05 = 100.0 * (y_true - reg_preds_test["pred_rub_segmentado_log"].to_numpy()) / reg_preds_test["pred_rub_segmentado_log"].to_numpy()
    err07 = 100.0 * (y_true - reg_pred_rub_07) / reg_pred_rub_07
    cats = ["Oportunidad\n(< −15%)", "Precio justo\n(−15% a +15%)", "Sobreprecio\n(> +15%)"]
    vals05 = [100 * (err05 < -15).mean(), 100 * ((err05 >= -15) & (err05 <= 15)).mean(), 100 * (err05 > 15).mean()]
    vals07 = [100 * (err07 < -15).mean(), 100 * ((err07 >= -15) & (err07 <= 15)).mean(), 100 * (err07 > 15).mean()]
    xc = np.arange(3)
    ax2.bar(xc - w / 2, vals05, width=w, color="#94A3B8", label="Según tasador 05")
    ax2.bar(xc + w / 2, vals07, width=w, color="#2563EB", label="Según tasador 07")
    for i, (v5, v7) in enumerate(zip(vals05, vals07)):
        ax2.text(i - w / 2, v5 + 1.5, f"{v5:.1f}%", ha="center", fontsize=7.8)
        ax2.text(i + w / 2, v7 + 1.5, f"{v7:.1f}%", ha="center", fontsize=7.8)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cats, fontsize=8.3)
    ax2.set_ylim(0, 108)
    ax2.set_title("Negocio: avisos en banda ±15% (↑ mayor precisión = mejor)")
    ax2.set_ylabel("% de avisos en test")
    ax2.legend(fontsize=8.0, loc="upper right", frameon=True)

    plt.tight_layout()
    _maybe_save(fig, save_path)
    plt.show()



