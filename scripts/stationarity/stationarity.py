import argparse
from typing import get_args

from thesis_project import config, eda, utils
from thesis_project.utils.misc import get_dates_to_exclude


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--ticker",
        type=str,
        choices=get_args(config.FutTicker),
        required=True,
        help="Ticker for which to execute the stationarity tests",
    )

    parser.add_argument(
        "--name",
        type=str,
        required=True,
        help="Series for which to execute the stationarity tests",
    )

    parser.add_argument(
        "--window",
        type=str,
        choices=["daily", "hourly"],
        required=True,
        help="Time frequency on which to perform the stationarity tests",
    )

    parser.add_argument(
        "--log-level",
        type=str,
        choices=(
            "DEBUG",
            "INFO",
            "WARNING",
            "ERROR",
            "CRITICAL",
        ),
        default="INFO",
    )

    return parser.parse_args()


FREQUENCIES_DAILY: list[str] = [
    # "1s",
    # "10s",
    # "30s",
    # "60s",
    "300s",
    "600s",
]

FREQUENCIES_HOURLY: list[str] = [
    "1s",
    "10s",
    "30s",
]

FREQUENCIES_DICT: dict[str, list[str]] = {
    "daily": FREQUENCIES_DAILY,
    "hourly": FREQUENCIES_HOURLY,
}


def main():
    args = parse_args()

    utils.logging.setup_logging(level=args.log_level)

    dates_to_exclude = get_dates_to_exclude(args.ticker, config.DEFAULT_EXCLUDED_DATES)

    eda.stationarity.main(
        ticker=args.ticker,
        name=args.name,
        window=args.window,
        frequencies=FREQUENCIES_DICT[args.window],
        dates_to_exclude=dates_to_exclude,
    )


if __name__ == "__main__":
    main()
