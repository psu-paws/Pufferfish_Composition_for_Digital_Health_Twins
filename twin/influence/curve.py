"""Shared pieces for a(b) curves: the forced high-influence entries, the min-over-H curve, and the
broken-axis plot (top band = a(b) is infinite).

a(b) = min over allowed H with |H| <= b of a_dagger(I \\ H), where a_dagger(L) is the worst-case
log-likelihood ratio of the secret over the bin-cells of L.
"""

from typing import Dict, Sequence

import numpy as np
import pandas as pd

FORCED_H = ("diq010", "hba1c", "fpg")  # each has a bin that implies s, so it must be in H


def ab_curve(all_df: pd.DataFrame, n_entries: int, forced: Sequence[str] = FORCED_H) -> pd.DataFrame:
    """a(b) = min over |H| <= b. For b < |forced| every allowed L contains a forced entry -> inf."""
    out = []
    for b in range(1, n_entries + 1):
        sub = all_df[all_df["b"] <= b]
        if len(sub) == 0:
            out.append({"b": b, "a": np.inf, "H": "", "L": "", "note": "H must contain " + ",".join(forced)})
            continue
        i = sub["a"].idxmin()
        rec = {"b": b, "a": float(sub.loc[i, "a"]), "H": sub.loc[i, "H"], "L": sub.loc[i, "L"], "note": ""}
        for k in ("cell_row", "cell_n_s", "cell_n_ns", "cell_w_s", "cell_w_ns"):
            if k in sub.columns:
                rec[k] = sub.loc[i, k]
        out.append(rec)
    return pd.DataFrame(out)


SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def plot_curves(series: Dict[str, pd.DataFrame], path: str, title: str = None,
                label_points: bool = False, styles: Dict[str, dict] = None,
                legend_loc: str = "upper right") -> None:
    """a(b) curves with a broken y-axis: the top band holds a(b) = inf, the bottom the finite values.

    Points at inf are hollow markers in the top band; a dashed connector crosses the break from
    each series' last inf point to its first finite one.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#1a1a1a", "#6b6b6b"
    styles = styles or {}
    fin_vals = np.concatenate([c["a"].to_numpy(float)[np.isfinite(c["a"].to_numpy(float))]
                               for c in series.values()])
    top_fin = 1.12 * (fin_vals.max() if fin_vals.size and fin_vals.max() > 0 else 1.0)
    y_inf = 1.0
    fig, (ax_t, ax_b) = plt.subplots(2, 1, sharex=True, figsize=(5.6, 3.9),
                                     gridspec_kw={"height_ratios": [1, 4.5], "hspace": 0.08})
    all_b = None
    for k, (label, curve) in enumerate(series.items()):
        st = {"color": SERIES_COLORS[k % len(SERIES_COLORS)], "lw": 2, "marker": "o", "ms": 4.5}
        st.update(styles.get(label, {}))
        b = curve["b"].to_numpy(int)
        a = curve["a"].to_numpy(float)
        all_b = b
        fin = np.isfinite(a)
        ax_b.plot(b, np.where(fin, a, np.nan), zorder=3, clip_on=False, label=label, **st)
        ax_t.plot(b[~fin], np.full((~fin).sum(), y_inf), zorder=3, mfc="white",
                  **{**st, "ls": st.get("ls", "-")})
        i = int(np.argmax(fin)) if fin.any() else 0
        if fin.any() and i > 0 and not fin[i - 1]:
            fig.add_artist(matplotlib.patches.ConnectionPatch(
                xyA=(b[i - 1], y_inf), coordsA=ax_t.transData, xyB=(b[i], a[i]), coordsB=ax_b.transData,
                color=st["color"], lw=st["lw"], ls=(0, (3, 2)), zorder=2))
        if label_points:
            for j in np.where(fin)[0]:
                if j == len(a) - 1:
                    continue
                ax_b.annotate(f"{a[j]:.2f}", (b[j], a[j]), textcoords="offset points", xytext=(7, 2),
                              ha="left", va="bottom", fontsize=8.5, color=ink)

    ax_t.set_ylim(y_inf - 0.6, y_inf + 0.6)
    ax_t.set_yticks([y_inf]); ax_t.set_yticklabels(["\u221e"])
    ax_b.set_ylim(0, top_fin)
    for ax in (ax_t, ax_b):
        ax.grid(True, axis="y", color="#e6e6e6", lw=0.8)
        ax.tick_params(colors=muted, labelcolor=ink, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(muted)
    ax_t.spines["bottom"].set_visible(False)
    ax_t.tick_params(axis="x", length=0)
    ax_t.tick_params(axis="y", labelsize=17)
    d = 0.012
    kw = dict(color=muted, clip_on=False, lw=1)
    ax_t.plot((-d, d), (-d * 4.5, d * 4.5), transform=ax_t.transAxes, **kw)
    ax_b.plot((-d, d), (1 - d, 1 + d), transform=ax_b.transAxes, **kw)

    ax_b.set_xticks(all_b)
    ax_b.set_xlim(all_b.min() - 0.5, all_b.max() + 0.5)
    ax_b.set_xlabel("b = |H| (b=%d is group DP)" % all_b.max(), color=ink, fontsize=10)
    ax_b.set_ylabel("a(b)", color=ink, fontsize=10)
    if len(series) > 1:
        ax_b.legend(fontsize=8, frameon=True, framealpha=0.9, edgecolor="none", loc=legend_loc,
                    labelcolor=ink)
    if title:
        ax_t.set_title(title, fontsize=10, color=ink, loc="left")
    fig.savefig(path, bbox_inches="tight")
    if path.endswith(".pdf"):
        fig.savefig(path[:-4] + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)
