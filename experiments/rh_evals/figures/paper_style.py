"""Figure style modelled on Prasanna, Tay & Westover, "Distillation for Incrimination and Distillation for
Capabilities" (arXiv 2610.11012): Helvetica at small sizes, plain centred panel titles, saturated red/blue
fills, black capped error bars, faint dotted grid, offset left/bottom spines, frameless legend below."""
import matplotlib.pyplot as plt

RED, BLUE = "#f24a4a", "#4a4af2"      # their Fig. 2 bar colours (organism / student)
GREY = "#8c8c8c"                        # dashed guide for the untrained/base reference
PAPER_WIDTH = 6.75                      # inches, full text width of a single-column paper


def apply() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Nimbus Sans", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.titleweight": "normal", "axes.titlepad": 4,
        "axes.linewidth": 0.6, "axes.edgecolor": "black",
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#c8c8c8", "grid.linestyle": ":", "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False, "legend.handlelength": 1.2, "legend.columnspacing": 1.5,
        "errorbar.capsize": 2,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def despine(ax, offset: float = 3) -> None:
    """Left and bottom spines pulled slightly away from the data, as in their panels."""
    ax.spines["left"].set_position(("outward", offset))
    ax.spines["bottom"].set_position(("outward", offset))
