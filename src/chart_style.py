"""House style for the report figures.

Follows newsroom and statistics-office practice (Datawrapper's text guidance, the ONS chart
specification): a left-aligned title that states the finding in plain words, a grey line saying
exactly what is measured, labels placed next to the data instead of legends, light gridlines in
one direction only, no tick marks or boxes, grey for context and one strong colour for what
matters, and a small source line that keeps the technical detail.

Colour meaning is shared across figures: blue = needs the correct transcript, red = uses only
what Whisper itself produced, grey = baseline or context.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patheffects

INK = '#1A1A1A'        # titles, key numbers
TEXT = '#4D4D4D'       # labels, subtitles
MUTED = '#808080'      # source lines, secondary notes
GRID = '#DCDCDC'
BASELINE = '#9A9A9A'
CONTEXT = '#C4C4C4'    # baseline bars, chance values
BLUE = '#006BA2'       # needs the correct transcript / default data colour
BLUE_LIGHT = '#8DBBD9'
RED = '#DB444B'        # Whisper-only information / the highlight
RED_LIGHT = '#EDA1A4'

HALO = [patheffects.withStroke(linewidth=3.5, foreground='white')]  # keeps labels readable over lines

FONTS = ['Segoe UI', 'Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans']


def setup():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': FONTS, 'font.size': 9.5,
        'text.color': TEXT, 'axes.labelcolor': TEXT, 'xtick.color': TEXT, 'ytick.color': TEXT,
        'axes.edgecolor': BASELINE, 'axes.linewidth': 0.8,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.spines.left': False, 'axes.spines.bottom': False,
        'xtick.major.size': 0, 'ytick.major.size': 0, 'xtick.major.pad': 5, 'ytick.major.pad': 5,
        'axes.grid': False, 'grid.color': GRID, 'grid.linewidth': 0.8,
        'axes.axisbelow': True, 'svg.hashsalt': 'cs506', 'legend.frameon': False,
    })
    return plt


def canvas(width, height, left=0.6, right=0.3, top=1.0, bottom=0.75, ncols=1, gap=0.6):
    """Figure with axes placed by margins in inches, leaving room for header and source line."""
    setup()
    fig = plt.figure(figsize=(width, height))
    usable = width - left - right - gap * (ncols - 1)
    w = usable / ncols
    axes = [fig.add_axes([(left + i * (w + gap)) / width, bottom / height, w / width,
                          (height - top - bottom) / height]) for i in range(ncols)]
    return fig, (axes[0] if ncols == 1 else axes)


def header(fig, title, subtitle=None, explainer=None):
    w, h = fig.get_size_inches()
    fig.text(0.12 / w, 1 - 0.12 / h, title, ha='left', va='top', fontsize=13.5,
             fontweight='bold', color=INK)
    y = 0.47
    for line, size, colour in ((subtitle, 10.5, TEXT), (explainer, 9, MUTED)):
        if line:
            fig.text(0.12 / w, 1 - y / h, line, ha='left', va='top', fontsize=size, color=colour,
                     linespacing=1.35)
            y += 0.24 * (line.count('\n') + 1) + 0.06


def footer(fig, text):
    w, h = fig.get_size_inches()
    fig.text(0.12 / w, 0.1 / h, text, ha='left', va='bottom', fontsize=7.8, color=MUTED,
             linespacing=1.4)


def grid(ax, axis='y'):
    ax.grid(True, axis=axis)
    ax.tick_params(length=0)


def save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.png', '.svg'):
        fig.savefig(path.with_suffix(suffix), dpi=200, bbox_inches='tight', pad_inches=0.15,
                    facecolor='white', metadata={'Date': None} if suffix == '.svg' else None)
    plt.close(fig)
