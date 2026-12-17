import json
from html.parser import HTMLParser

import mrcfile
import numpy as np
import pytest

from magpies import cli
from magpies.html_report import html_report
from magpies.records import chain_records


class Page(HTMLParser):
    """Checks that tags are closed and collects what the tests look at."""

    def __init__(self, text):
        super().__init__()
        self.open, self.images, self.ids, self.links = [], [], set(), set()
        self.text = ""
        self.feed(text)
        assert not self.open

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        if tag == "img":
            if "logo" not in attributes.get("class", ""):
                self.images.append(attributes["src"])
        if "id" in attributes:
            self.ids.add(attributes["id"])
        if tag == "a":
            self.links.add(attributes["href"].removeprefix("#"))
        if tag not in ("img", "meta", "polygon"):
            self.open.append(tag)

    def handle_startendtag(self, tag, attributes):
        pass

    def handle_endtag(self, tag):
        assert self.open.pop() == tag

    def handle_data(self, data):
        self.text += data


def transform(x, y, z):
    matrix = np.eye(4)
    matrix[:3, 3] = x, y, z
    return matrix.tolist()


def record(path, shape, voxel, offset, failed=()):
    return {
        "hm": str(path),
        "shape": shape,
        "voxel_size": [voxel] * 3,
        "transform": transform(*offset),
        "centre_mm_voxels": [30.0, 25.0, 10.0],
        "spread": {"in_plane": 4.2, "depth": 9.6},
        "reliable": not failed,
        "failed_checks": list(failed),
    }


@pytest.fixture
def runs(tmp_path):
    rng = np.random.default_rng(0)

    def write(name, shape, voxel):
        with mrcfile.new(tmp_path / name) as mrc:
            mrc.set_data(rng.normal(size=shape).astype(np.float32))
            mrc.voxel_size = voxel
        return tmp_path / name

    lm = write("lm.mrc", (30, 60, 60), 140.0)
    mm = write("mm.mrc", (20, 80, 90), 40.0)
    good = write("ts_001_11.00Apx.mrc", (12, 40, 40), 40.0)
    weak = write("ts_<b>_11.00Apx.mrc", (12, 40, 40), 40.0)
    first = {
        "moving": "HM",
        "fixed": "MM",
        "mm": str(mm),
        "mm_voxel_size": [40.0] * 3,
        "results": [
            record(good, [12, 40, 40], 40.0, (400, 400, 160)),
            record(weak, [12, 40, 40], 40.0, (800, 400, 160), ["runner_up", "new"]),
        ],
    }
    second = {
        "moving": "MM",
        "fixed": "LM",
        "mm": str(lm),
        "mm_voxel_size": [140.0] * 3,
        "results": [record(mm, [20, 80, 90], 40.0, (2000, 2000, 1400))],
    }
    return [first, second, chain_records(first, second)]


def test_the_page_stands_alone_and_shows_every_placement(runs):
    text, problems = html_report(runs)
    page = Page(text)
    assert not problems
    # An overview per file, and four pictures per placement.
    assert len(page.images) == 3 + 4 * 5
    assert all(i.startswith("data:image/jpeg;base64,") for i in page.images)
    assert "http" not in text
    assert page.links == page.ids and len(page.ids) == 5
    for title in ("HM in MM", "MM in LM", "HM in LM"):
        assert title in page.text
    assert "1 of 2 placed reliably" in page.text


def test_checks_are_explained_in_plain_words(runs):
    page = Page(html_report(runs)[0])
    assert "another place matches almost as well; new" in page.text
    assert "HM in MM: another place matches almost as well" in page.text
    assert "90 %" in page.text


def test_file_names_are_escaped_and_shown_without_folders(runs, tmp_path):
    text, _ = html_report(runs)
    assert "ts_&lt;b&gt;_11" in text and "ts_<b>" not in text
    assert str(tmp_path) not in text


def test_small_pictures_come_with_a_warning(runs):
    assert "Only 40 voxels of MM across" in Page(html_report(runs[:1])[0]).text


def test_missing_volumes_leave_the_table(runs, tmp_path):
    for path in tmp_path.glob("*.mrc"):
        path.unlink()
    text, problems = html_report(runs)
    page = Page(text)
    assert not page.images and not page.links
    assert "ts_001" in page.text and "Pictures are missing for 2 of 2" in page.text
    assert len(problems) == 3 + 5


def test_a_placement_outside_the_larger_volume_loses_only_its_pictures(runs):
    runs[0]["results"][1]["transform"] = transform(1e5, 1e5, 160)
    page = Page(html_report(runs[:1])[0])
    assert len(page.images) == 1 + 4


def test_missing_errors_and_empty_files_are_no_problem(runs):
    runs[0]["results"][0]["spread"] = {"in_plane": None, "depth": None}
    Page(html_report(runs[:1])[0])
    runs[0]["results"] = []
    Page(html_report(runs[:1])[0])


def test_the_command_writes_the_page_and_still_prints_the_table(runs, tmp_path, capsys):
    results, page = tmp_path / "result.json", tmp_path / "new" / "report.html"
    results.write_text(json.dumps(runs[0]))
    cli.main(["report", "--results", str(results), "--html", str(page)])
    assert "ts_001" in capsys.readouterr().out
    assert len(Page(page.read_text(encoding="utf-8")).images) == 9


def test_flags_come_with_advice(runs):
    page = Page(html_report(runs[:1])[0])
    assert "only 48 nm thick" in page.text
    assert "from the bottom of mm.mrc" in page.text
    assert page.text.count("What to do:") == 2  # once for each kind, not per volume
    assert "Rebuild it thicker" in page.text and "deeper box" in page.text


def test_recorded_similarities_are_listed_for_every_volume(runs):
    assert "Structural similarity" not in Page(html_report(runs[:1])[0]).text
    for value, r in zip((0.21, 0.18), runs[0]["results"], strict=True):
        r["ssim"] = {"This placement": value, "Mirrored": 0.03}
    page = Page(html_report(runs[:1])[0])
    assert "Structural similarity" in page.text
    assert "0.210" in page.text and "0.180" in page.text and "Mirrored" in page.text


def test_the_page_is_white_even_if_the_browser_prefers_dark(runs):
    text, _ = html_report(runs[:1])
    assert "--page: #fff" in text
    assert "prefers-color-scheme" not in text and "light dark" not in text


def test_the_logo_is_part_of_the_page(runs):
    assert "data:image/png;base64,iVBOR" in html_report(runs[:1])[0]
