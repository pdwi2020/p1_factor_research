from __future__ import annotations

import io
import zipfile

import pandas as pd
import pytest

from p1.french_data import FRENCH_DATASETS, download_french_data, parse_french_csv, parse_french_zip


DAILY_FACTORS = """This file contains test observations.

,Mkt-RF,SMB,HML,RF
20240102, 1.00,-0.50, 0.25, 0.01
20240103,-2.00, 0.75,-0.10, 0.02

Copyright 2024
"""

MONTHLY_MOMENTUM = """Monthly momentum test observations.

,Mom
202401, 2.50
202402,-1.25
Annual Factors: January-December
2024, 1.00
"""


def _zip_csv(name: str, content: str) -> bytes:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, mode="w") as archive:
        archive.writestr(name, content)
    return stream.getvalue()


def test_parse_daily_factors_converts_percent_to_decimal_and_stops_at_footer() -> None:
    frame = parse_french_csv(DAILY_FACTORS, "daily")

    assert frame.columns.tolist() == ["mkt_rf", "smb", "hml", "rf"]
    assert frame.index.tolist() == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
    assert frame.loc["2024-01-02", "mkt_rf"] == pytest.approx(0.01)
    assert frame.loc["2024-01-03", "smb"] == pytest.approx(0.0075)


def test_parse_monthly_momentum_uses_month_end_dates() -> None:
    frame = parse_french_zip(_zip_csv("momentum.csv", MONTHLY_MOMENTUM), "monthly")

    assert frame.index.tolist() == [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-29")]
    assert frame["mom"].tolist() == pytest.approx([0.025, -0.0125])


class FakeResponse:
    def __init__(self, content: bytes) -> None:
        self.content = content

    def raise_for_status(self) -> None:
        return None


class FakeSession:
    def __init__(self, content_by_archive: dict[str, bytes]) -> None:
        self.content_by_archive = content_by_archive
        self.requested: list[str] = []

    def get(self, url: str, timeout: float) -> FakeResponse:
        del timeout
        archive_name = url.rsplit("/", maxsplit=1)[-1]
        self.requested.append(archive_name)
        return FakeResponse(self.content_by_archive[archive_name])


def test_download_french_data_caches_archives_and_normalized_csvs(tmp_path) -> None:
    content_by_archive = {}
    for _, (archive_name, frequency) in FRENCH_DATASETS.items():
        text = DAILY_FACTORS if frequency == "daily" else MONTHLY_MOMENTUM
        content_by_archive[archive_name] = _zip_csv(f"{archive_name}.csv", text)
    session = FakeSession(content_by_archive)

    row_counts = download_french_data(tmp_path, session=session)

    assert row_counts == {name: 2 for name in FRENCH_DATASETS}
    assert session.requested == [archive_name for archive_name, _ in FRENCH_DATASETS.values()]
    for output_name, (archive_name, _) in FRENCH_DATASETS.items():
        assert (tmp_path / archive_name).exists()
        assert (tmp_path / f"{output_name}.csv").exists()
