"""Style commun des figures (couleurs fixes par classe, axes discrets)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C_LIC = "#257de0"   # licite
C_ILL = "#f47230"   # illicite
C_UNK = "#9c9c9c"   # inconnu
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#999999", "axes.grid": True, "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.titlesize": 12, "axes.titleweight": "bold",
        "text.color": "#191919", "axes.labelcolor": "#333333",
        "xtick.color": "#666666", "ytick.color": "#666666",
        "font.size": 10, "lines.linewidth": 2,
    })
