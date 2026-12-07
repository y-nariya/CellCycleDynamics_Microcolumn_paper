"""Shared style that follows the published figures (Arial, sizes in mm, vector PDF output)."""

from contextlib import contextmanager

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import ConnectionPatch

MM = 1 / 25.4  # inch per mm

PURPLE = "#4b0a6e"         # histograms
ORANGE = "#f39800"         # SCPN generation probability
LIGHT_GRAY = "#cccccc"
ZOOM_LINE_GRAY = "#999999"  # lighter than the tick labels it crosses
RED = "#b2182b"            # type-0 RGCs
CYAN = "#5bc0eb"           # type-1 RGCs
BLUE = "#0000ff"           # Fig. 3j-o
MAGENTA = "#e5007f"
TEAL = "#1aa58a"           # prediction
ACTUAL_CYAN = "#29b6f6"    # experimental values
SCPN_FILL = "#c5dcb0"
SCPN_EDGE = "#4d4d4d"
DENSITY_GREEN = "#1fa31f"

# MATLAB parula, used for the number of SCPNs per fiber (Fig. 3h, i)
PARULA = LinearSegmentedColormap.from_list("parula", [
    (0.2422, 0.1504, 0.6603), (0.2810, 0.3228, 0.9579), (0.1786, 0.5289, 0.9682),
    (0.0689, 0.6948, 0.8394), (0.2161, 0.7843, 0.5923), (0.6720, 0.7793, 0.2227),
    (0.9970, 0.7659, 0.2199), (0.9769, 0.9839, 0.0805)])

LETTER_SIZE = 20

_placement = None  # (figure, left_mm, top_mm) while panels are drawn into an assembled figure


def apply_style():
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 6,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,  # editable text in Illustrator
        "ps.fonttype": 42,
        "svg.fonttype": "none",  # whole strings as <text>, so words stay single objects in Illustrator
        "savefig.dpi": 300,
    })


@contextmanager
def placed(fig, left_mm, top_mm):
    """Draw the panels of a plotting function into fig at (left_mm, top_mm) instead of a new figure."""
    global _placement
    _placement = (fig, left_mm, top_mm)
    try:
        yield
    finally:
        _placement = None


def _origin(fig):
    if _placement is not None and fig is _placement[0]:
        return _placement[1], _placement[2]
    return 0, 0


def new_figure(width_mm, height_mm):
    if _placement is not None:
        return _placement[0]
    return plt.figure(figsize=(width_mm * MM, height_mm * MM))


def add_axes(fig, left_mm, top_mm, width_mm, height_mm, **kwargs):
    """Axes placed by its top-left corner in mm from the top-left of the figure."""
    dx, dy = _origin(fig)
    left_mm, top_mm = left_mm + dx, top_mm + dy
    w, h = fig.get_size_inches() / MM
    return fig.add_axes([left_mm / w, 1 - (top_mm + height_mm) / h, width_mm / w, height_mm / h], **kwargs)


def panel_letter(fig, letter, left_mm, top_mm):
    dx, dy = _origin(fig)
    left_mm, top_mm = left_mm + dx, top_mm + dy
    w, h = fig.get_size_inches() / MM
    fig.text(left_mm / w, 1 - top_mm / h, letter, fontsize=LETTER_SIZE, fontweight="bold", ha="left", va="top")


def figure_text(fig, left_mm, top_mm, text, **kwargs):
    dx, dy = _origin(fig)
    left_mm, top_mm = left_mm + dx, top_mm + dy
    w, h = fig.get_size_inches() / MM
    fig.text(left_mm / w, 1 - top_mm / h, text, **kwargs)


def arrow_time_axis(ax, x_max=120, label="time\n(hours)"):
    """x axis drawn as an arrow with ticks every 24 h (Fig. 3d, Extended Data Fig. 6a, c)."""
    ax.spines["bottom"].set_visible(False)
    ax.annotate("", xy=(x_max * 1.12, 0), xytext=(0, 0), xycoords=("data", "data"),
                arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25", color="black", lw=0.6,
                                shrinkA=0, shrinkB=0), annotation_clip=False)
    ax.set_xticks(range(0, x_max + 1, 24))
    ax.tick_params(axis="x", direction="in", length=2.5)
    ax.text(x_max * 1.14, 0, label, ha="left", va="center", linespacing=0.9)
    ax.set_xlim(0, x_max * 1.12)


def zoom_lines(ax, inset, x0, x1):
    """Dashed lines from the bottom corners of an inset to the range [x0, x1] it enlarges on the x axis of ax."""
    for corner, x in ((0, x0), (1, x1)):
        ax.add_artist(ConnectionPatch(xyA=(corner, 0), coordsA=inset.transAxes, xyB=(x, 0), coordsB=ax.transData,
                                      ls=(0, (4, 2)), lw=0.6, color=ZOOM_LINE_GRAY, clip_on=False))


def save(fig, stem):
    if _placement is not None and fig is _placement[0]:
        return  # the assembled figure is saved by its caller
    fig.savefig(stem + ".pdf")
    fig.savefig(stem + ".svg")
    fig.savefig(stem + ".png")
    plt.close(fig)
