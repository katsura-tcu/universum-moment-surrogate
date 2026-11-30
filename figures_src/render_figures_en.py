"""Render the English figures from the original plotting functions and saved tables."""
import argparse
from contextlib import ExitStack, contextmanager
from importlib import import_module
import os
from pathlib import Path
import sys
from unittest.mock import patch

PAPER = Path(__file__).resolve().parents[1]
SOURCE = PAPER / "src"
sys.path.insert(0, str(SOURCE))
sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator
from matplotlib.transforms import Bbox, TransformedBbox

from labels_en import translate

MODULES = {
    "bridge_more": "bridge_more",
    "mnist_univ_cond": "univ_cond",
    "mnist_univ_out": "univ_out",
    "bridge_cnn_next": "bridge_cnn_next",
}


def optional_float(value):
    return float(value) if value != "" else None


def plot_saved(name):
    module = import_module(MODULES[name])
    if name == "bridge_more":
        rows = module.b.csv_rows(module.OUT / "condition_summary.csv")
        for row in rows:
            row["n"] = int(row["n"])
            row["equivalent"] = {"True": True, "False": False}[row["equivalent"]]
            for field in ("difference_pp", "difference_lo", "difference_hi"):
                row[field] = optional_float(row[field])
        return module.plot({"condition_summary": rows})
    elif name == "mnist_univ_cond":
        rows = module.read_csv(module.OUT / "comparisons.csv")
        for row in rows:
            row["n"] = int(row["n"])
            for field in ("strength", "mean", "lo", "hi"):
                row[field] = optional_float(row[field])
        return module.plot_summary({"comparisons.csv": rows})
    elif name == "mnist_univ_out":
        return module.make_figure(module.OUT)
    else:
        return module.render_figure(module.ReportData())


def english_labels(fig, name):
    for ax in fig.axes:
        for container in ax.containers:
            label = container.get_label()
            if isinstance(label, str):
                container.set_label(translate(name, label))
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_locator(), FixedLocator):
                locations = axis.get_majorticklocs()
                labels = axis.get_major_formatter().format_ticks(locations)
                new = [translate(name, label) for label in labels]
                if new != labels:
                    axis.set_ticklabels(new)
    for artist in fig.findobj():
        if isinstance(artist, Text):
            artist.set_text(translate(name, artist.get_text()))
        label = artist.get_label()
        if isinstance(label, str) and (new := translate(name, label)) != label:
            artist.set_label(new)

    if name == "bridge_more":
        fig.subplots_adjust(left=.27)
    elif name == "mnist_univ_cond":
        fig.subplots_adjust(left=.255)
        for ax in fig.axes:
            ax.tick_params(axis="y", labelsize=13)
    elif name == "mnist_univ_out":
        # Keep interval and trajectory legends in their own margins.
        for ax in fig.axes[:3]:
            legend = ax.get_legend()
            legend.set_loc("upper center")
            legend.set_bbox_to_anchor((.5, -.10 if ax is fig.axes[0] else -.26))
            for label in legend.get_texts():
                label.set_fontsize(11)
        for ax in fig.axes[3:]:
            ax.xaxis.label.set_fontsize(12)
            # Put rho in the title margin so the annotation cannot cover observations.
            ax.set_title(ax.get_title(loc="left"), loc="left", pad=25)
            rho, = ax.texts
            rho.set_position((0, 1.015))
            rho.set_verticalalignment("bottom")
            for tick in ax.xaxis.get_majorticklabels():
                tick.set_fontsize(10.5)
    elif name == "bridge_cnn_next":
        for ax in fig.axes:
            ax.title.set_fontsize(15)
        for label in fig.axes[0].get_legend().get_texts():
            label.set_fontsize(10)

    if name in ("bridge_more", "mnist_univ_cond"):
        # These two source plots put their title and subtitle in figure coordinates.
        title, subtitle = fig.texts
        title.remove()
        subtitle.remove()


@contextmanager
def original_figure(name):
    with mpl.rc_context():
        fig = plot_saved(name)
        try:
            yield fig
        finally:
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="Optional figure stems without _summary")
    parser.add_argument("--output", type=Path, default=PAPER / "figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.names or MODULES:
        if name not in MODULES:
            parser.error(f"Unknown figure: {name}")
        with original_figure(name) as fig:
            english_labels(fig, name)
            stem = args.output / f"{name}_summary_en"
            if name in ("bridge_more", "mnist_univ_cond"):
                fig.canvas.draw()
                # At the manuscript's 392.88 pt width these figures scale by
                # about 0.42. Allow for renderer differences at the 0.10 in target.
                frame = fig.get_tightbbox(fig.canvas.get_renderer()).padded(.26)
                # The embedded Type 3 panel titles' PDF word boxes extend 0.34 in
                # above their Agg layout boxes. The PNG only needs the Agg margins.
                pdf_frame = frame.frozen()
                pdf_frame.y1 += .34
            else:
                # Preserve the established aspect ratio and margins for Figures 3 and 4.
                width, height = fig.get_size_inches()
                top, bottom = 0.68, 0.22
                side = (top + bottom) * width / (2 * height)
                frame = Bbox.from_extents(-side, -bottom, width + side, height + top)
                pdf_frame = frame
            # Preserve the source's CFF glyph outlines in embedded vector fonts.
            with mpl.rc_context({"pdf.fonttype": 3}), ExitStack() as anchors:
                # An unanchored figure legend follows the output page during savefig.
                # Keep its original frame, including constrained_layout's reserved space.
                for legend in fig.legends:
                    if legend.get_bbox_to_anchor() is fig.bbox:
                        original = TransformedBbox(Bbox.unit(), fig.transFigure)
                        anchors.enter_context(patch.object(legend, "get_bbox_to_anchor",
                                                           return_value=original))
                fig.savefig(stem.with_suffix(".pdf"), facecolor="white", bbox_inches=pdf_frame)
                fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white", bbox_inches=frame)
            print(stem, flush=True)


if __name__ == "__main__":
    main()
