"""Render the two cross-assay figures from the aggregate CSV alone."""
import argparse
from io import BytesIO
from pathlib import Path
from textwrap import fill

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from .report import spearman_table
from .supervised import read_table


RIDGE = {
    "ridge_emb_mut_pos": "Sito",
    "ridge_mean_local_5": "Finestra ±5",
    "ridge_mean_local_10": "Finestra ±10",
    "ridge_mean_local_20": "Finestra ±20",
    "ridge_mean_pooled": "Media globale",
    "ridge_emb_mut_pos_delta": "Sito + delta",
    "ridge_emb_mut_pos_delta_mean_pooled": "Sito + delta + globale",
}
METHODS = {
    "zeroshot_masked_150m": "ESM-2 150M",
    "zeroshot_masked_650m": "ESM-2 650M",
    "zeroshot_esmc_600m": "ESM-C 600M",
    "ridge_emb_mut_pos_delta": "Ridge · sito + delta",
    "krr_rbf_emb_mut_pos_delta": "KRR · sito + delta",
}


def comparison_tables(summary_path):
    """Keep CSV assay order and distinguish absent runs from invalid measurements."""
    frame = read_table(summary_path)
    if frame.empty or frame[["assay_id", "assay", "method"]].isna().any().any():
        raise ValueError("Missing assay or method identifiers")
    names = frame[["assay_id", "assay"]].drop_duplicates()
    if names.assay_id.duplicated().any() or names.assay.duplicated().any():
        raise ValueError("Assay IDs and labels must correspond one-to-one")
    if frame.duplicated(["assay_id", "method"]).any():
        raise ValueError("Duplicate assay and method")
    if not np.isfinite(frame.spearman_oof).all() or not frame.spearman_oof.between(-1, 1).all():
        raise ValueError("Invalid spearman_oof in summary")

    scores = spearman_table(frame)
    tables = []
    for labels in (RIDGE, METHODS):
        table = scores.reindex(index=list(labels)).rename(index=labels)
        if table.isna().all().all():
            raise ValueError("No matching methods in summary")
        tables.append(table)
    return tuple(tables)


def _header(label):
    if label in ("WT Nutlin", "Null Nutlin", "Null Etoposide", "Kotler"):
        return "p53\n" + label
    return fill(label, width=14)


def _render(table, title, subtitle, signed):
    columns = [_header(label) for label in table.columns]
    rows, cols = table.shape
    width = max(11, 2.6 + 1.34 * cols)
    top = 1.28 + 0.18 * max(label.count("\n") for label in columns)
    height = top + 0.49 * rows + 0.45
    fig = Figure(figsize=(width, height), facecolor="white")
    ink, muted = "#102a43", "#456076"
    fig.text(0.18 / width, 1 - 0.36 / height, title, color=ink, size=17, weight="bold")
    fig.text(0.18 / width, 1 - 0.63 / height, subtitle, color=muted, size=10.5)

    ax = fig.add_axes([2.4 / width, 0.45 / height, 1 - 2.6 / width, 0.49 * rows / height])
    data = table.to_numpy(dtype=float)
    image = ax.imshow(data, cmap="RdBu" if signed else "Blues", vmin=-1 if signed else 0,
                      vmax=1, aspect="auto", interpolation="nearest")
    ax.set_facecolor("#ebedf0")
    ax.spines[:].set_visible(False)
    ax.set_xticks(range(cols), columns)
    ax.set_yticks(range(rows), table.index)
    ax.xaxis.tick_top()
    ax.tick_params(which="both", length=0, pad=8, labelsize=10.5, colors=ink)
    ax.set_xticks(np.arange(cols - 1) + 0.5, minor=True)
    ax.set_yticks(np.arange(rows - 1) + 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)

    maxima = table.max().to_numpy()
    # Choose the higher contrast text colour for each background, including negative scores.
    rgb = image.to_rgba(data)[..., :3]
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    luminance = linear @ [0.2126, 0.7152, 0.0722]
    for (row, col), value in np.ndenumerate(data):
        label = "—" if np.isnan(value) else f"{value:.4f}".replace(".", ",")
        ax.text(col, row, label, ha="center", va="center", fontsize=11,
                color="white" if np.isfinite(value) and luminance[row, col] < 0.179 else "black",
                weight="bold" if value == maxima[col] else "normal")

    scale = fig.add_axes([1 - 3.2 / width, 1 - 0.38 / height, 3 / width, 0.10 / height])
    fig.text(1 - 3.4 / width, 1 - 0.33 / height, "Spearman ρ", ha="right", va="center",
             color=muted, size=10)
    bar = fig.colorbar(image, cax=scale, orientation="horizontal")
    bar.outline.set_visible(False)
    bar.set_ticks(np.linspace(-1, 1, 5) if signed else np.linspace(0, 1, 6))
    bar.formatter = FuncFormatter(lambda x, _: f"{x:.1f}".replace(".", ","))
    bar.update_ticks()
    scale.tick_params(length=0, colors=muted, labelsize=9)
    note = "Il grassetto indica il massimo per saggio tra le righe mostrate."
    if table.isna().any().any():
        note += "   —  Misura non disponibile."
    fig.text(0.18 / width, 0.14 / height, note, color=muted, size=9.5)
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=160)
    return buffer.getvalue()


def heatmaps(summary_path=Path("results/summary.csv")):
    """Return filename → PNG bytes for notebook display or export, without writing files."""
    ridge, methods = comparison_tables(summary_path)
    signed = any((frame < 0).any().any() for frame in (ridge, methods))
    return {
        "ridge_all_assays.png": _render(
            ridge, "Ridge sulle sette rappresentazioni",
            "Embedding ESM-2 150M · Predizioni fuori training riunite sui cinque fold", signed),
        "methods_all_assays.png": _render(
            methods, "Confronto fra metodi",
            "Zero-shot con mascheramento · Regressori su sito + delta di ESM-2 150M", signed),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("results/summary.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    figures = heatmaps(args.summary)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, png in figures.items():
        path = args.output_dir / name
        path.write_bytes(png)
        print(path)


if __name__ == "__main__":
    main()
