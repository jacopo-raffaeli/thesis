import datetime
import pickle

from thesis_project import config
from thesis_project.dataset import lob_preprocessing


def test_load_archived_lob_reports(tmp_path, monkeypatch):
    day = datetime.date(2023, 1, 2)
    ticker, role = "fbtp", "ctd"
    report = lob_preprocessing.LobReport(
        date=day,
        asset=config.ASSET_BY_TICKER_ROLE[ticker, role],
        normalization=[lob_preprocessing.LobRecord("INDEX_SORTED", "Index sorted")],
    )
    collector = lob_preprocessing.LobReportCollector(ticker, role, {day: report})
    folder = tmp_path / ticker / role
    folder.mkdir(parents=True)
    monkeypatch.setattr(config, "DATA_PRO_DIR", tmp_path)

    original = pickle.dumps(collector, protocol=0)
    old_module = original.replace(
        b"cthesis_project.dataset.lob_preprocessing\n", b"cthesis_project.dataset.lob\n"
    )
    assert old_module != original
    path = folder / "lob_reports.pkl"
    path.write_bytes(old_module)
    assert lob_preprocessing.load_lob_reports(ticker, role) == collector

    path.write_bytes(original)
    assert lob_preprocessing.load_lob_reports(ticker, role) == collector
