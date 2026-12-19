import datetime
from pathlib import Path

from thesis_project import config


def lob_snapshot(
    ticker: config.FutTicker,
    role: config.AssetRole,
    date: datetime.date | str,
    opening_time: datetime.time | str,
    closing_time: datetime.time | str,
    *,
    output_path: str | Path | None = None,
):
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.patches import Rectangle

    from thesis_project.utils.io import load_lob

    # --------------------------------------------------------------------------
    # 1. Load data
    # --------------------------------------------------------------------------

    lob = load_lob(
        ticker=ticker,
        role=role,
        date=date,
    )

    df = lob.between_time(opening_time, closing_time).copy()

    if df.empty:
        raise ValueError("No LOB observations in the selected interval.")

    levels = 10
    timestamps = df.index.strftime("%H:%M:%S").tolist()  # type: ignore
    n_times = len(timestamps)

    # --------------------------------------------------------------------------
    # 2. Organize and format data
    # --------------------------------------------------------------------------

    # Deepest ask to best ask, then best bid to deepest bid
    row_order = [("Ask", level) for level in range(levels, 0, -1)] + [
        ("Bid", level) for level in range(1, levels + 1)
    ]

    table_data = []

    for side, level in row_order:
        row = ["", str(level)]

        for _, observation in df.iterrows():
            price = observation[f"L{level}-{side}Price"]
            volume = observation[f"L{level}-{side}Size"]

            price_str = f"{price:.2f}" if pd.notna(price) else "-"
            volume_str = f"{volume:,.0f}" if pd.notna(volume) else "-"

            row.extend([price_str, volume_str])

        table_data.append(row)

    # Three header rows
    header_1 = ["", ""] + [""] * (2 * n_times)
    header_2 = ["", ""] + [""] * (2 * n_times)
    header_3 = ["Side", "Level"] + [label for _ in timestamps for label in ("Price", "Volume")]

    cell_text = [
        header_1,
        header_2,
        header_3,
        *table_data,
    ]

    # --------------------------------------------------------------------------
    # 3. Create figure
    # --------------------------------------------------------------------------

    fig_width = max(7, 1.3 * n_times + 1.5)
    fig_height = 7.5

    fig, ax = plt.subplots(
        figsize=(fig_width, fig_height),
    )

    ax.axis("off")

    n_cols = 2 + 2 * n_times

    side_width = 0.08
    level_width = 0.08
    data_width = (1 - side_width - level_width) / (2 * n_times)

    col_widths = [side_width, level_width] + [data_width] * (2 * n_times)

    table = ax.table(
        cellText=cell_text,
        colWidths=col_widths,
        cellLoc="center",
        loc="center",
        bbox=[0, 0, 1, 1],  # type: ignore
    )

    table.auto_set_font_size(False)
    table.set_fontsize(8)

    # --------------------------------------------------------------------------
    # 4. Apply cell formatting
    # --------------------------------------------------------------------------

    color_header = "#e2e6ea"
    color_subheader = "#f0f2f4"

    color_ask_1 = "#f9eee4"
    color_ask_2 = "#fcf5ef"

    color_bid_1 = "#e6f2e8"
    color_bid_2 = "#f0f7f1"

    edge_color = "#d8dde2"

    first_data_row = 3
    first_bid_row = first_data_row + levels

    for (r, c), cell in table.get_celld().items():
        cell.set_linewidth(0.3)
        cell.set_edgecolor(edge_color)

        # Header
        if r < first_data_row:
            cell.set_facecolor(color_header if r < 2 else color_subheader)
            cell.set_text_props(weight="bold")

        # Ask
        elif r < first_bid_row:
            cell.set_facecolor(color_ask_1 if r % 2 == 0 else color_ask_2)

        # Bid
        else:
            cell.set_facecolor(color_bid_1 if r % 2 == 0 else color_bid_2)

    # --------------------------------------------------------------------------
    # 5. Draw merged cells
    # --------------------------------------------------------------------------

    # Ensure table cell coordinates are calculated
    fig.canvas.draw()

    def merge_cells(
        row_start,
        row_end,
        col_start,
        col_end,
        text,
        facecolor,
        fontsize=8,
        weight="normal",
    ):
        """
        Visually merge a rectangular group of table cells.
        Coordinates are expressed in axes units.
        """

        top_left = table[(row_start, col_start)]
        bottom_right = table[(row_end, col_end)]

        x = top_left.get_x()
        y = bottom_right.get_y()

        width = bottom_right.get_x() + bottom_right.get_width() - x
        height = top_left.get_y() + top_left.get_height() - y

        rect = Rectangle(
            (x, y),
            width,
            height,
            facecolor=facecolor,
            edgecolor=edge_color,
            linewidth=0.3,
            transform=ax.transAxes,
            zorder=5,
        )

        ax.add_patch(rect)

        ax.text(
            x + width / 2,
            y + height / 2,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight=weight,
            transform=ax.transAxes,
            zorder=6,
        )

    # Timestamp group header
    merge_cells(
        0,
        0,
        2,
        n_cols - 1,
        "Timestamp",
        color_header,
        weight="bold",
    )

    # Individual timestamps, centered over Price and Volume
    for i, timestamp in enumerate(timestamps):
        col_start = 2 + 2 * i

        merge_cells(
            1,
            1,
            col_start,
            col_start + 1,
            timestamp,
            color_header,
            weight="bold",
        )

    # Side labels spanning their respective 10 levels
    merge_cells(
        first_data_row,
        first_bid_row - 1,
        0,
        0,
        "Ask",
        color_ask_1,
        weight="bold",
    )

    merge_cells(
        first_bid_row,
        first_bid_row + levels - 1,
        0,
        0,
        "Bid",
        color_bid_1,
        weight="bold",
    )

    # --------------------------------------------------------------------------
    # 6. Export
    # --------------------------------------------------------------------------

    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, bbox_inches="tight")

    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    # LOB config
    ticker: config.FutTicker = "fbtp"
    role: config.AssetRole = "ctd"
    date = "2022-08-01"
    opening_time = "11:30:00"
    closing_time = "11:30:05"

    lob_snapshot(
        ticker,
        role,
        date,
        opening_time,
        closing_time,
    )
