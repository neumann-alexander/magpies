import json
import sys

import mrcfile
import numpy as np
import pytest

from magpies import cli
from magpies.facts import FACTS
from magpies.geometry import Similarity

COMMANDS = ["register-hm-mm", "register-mm-lm", "chain", "report", "export", "view"]


def write(path, data, voxel):
    with mrcfile.new(path) as mrc:
        mrc.set_data(np.asarray(data, dtype=np.float32))
        if voxel:
            mrc.voxel_size = voxel
    return str(path)


@pytest.fixture(autouse=True)
def facts_allowed(monkeypatch):
    monkeypatch.delenv("MAGPIES_QUIET", raising=False)


@pytest.fixture
def registered(tmp_path):
    path = tmp_path / "result.json"
    found = {
        "hm": "hm_1.mrc",
        "shape": [5, 5, 5],
        "voxel_size": [10.0] * 3,
        "transform": np.eye(4).tolist(),
        "centre_mm_voxels": [1.0, 2.0, 3.0],
        "spread": {"in_plane": 5.0, "depth": 9.0},
        "reliable": True,
        "failed_checks": [],
    }
    path.write_text(
        json.dumps({"moving": "HM", "fixed": "MM", "mm": "mm.mrc", "results": [found]})
    )
    return str(path)


@pytest.mark.parametrize("command", [None, *COMMANDS])
def test_help_is_available_for_every_command(command, capsys):
    with pytest.raises(SystemExit) as stopped:
        cli.main([command, "--help"] if command else ["--help"])
    assert stopped.value.code == 0
    shown = capsys.readouterr().out
    assert all(c in shown for c in ([command] if command else COMMANDS))


def test_every_call_prints_a_fact_apart_from_the_output(registered, capsys):
    cli.main(["report", "--results", registered])
    shown = capsys.readouterr()
    assert any(fact in shown.err for fact in FACTS)
    assert "Did you know" not in shown.out
    assert "hm_1" in shown.out


def test_facts_can_be_switched_off(registered, capsys, monkeypatch):
    cli.main(["report", "--results", registered, "--quiet"])
    assert not capsys.readouterr().err
    monkeypatch.setenv("MAGPIES_QUIET", "1")
    cli.main(["report", "--results", registered])
    assert not capsys.readouterr().err


def test_config_supplies_options_and_the_command_line_wins(tmp_path):
    (tmp_path / "hm_2.mrc").touch()
    (tmp_path / "hm_1.mrc").touch()
    config = tmp_path / "magpies.toml"
    config.write_text(
        f"""
        [register-mm-lm]
        lm = "lm.mrc"
        mm = "mm.mrc"
        slices = [390, 590]
        out = "a.json"

        [register-hm-mm]
        mm = "mm.mrc"
        hm = "{tmp_path}/hm_*.mrc"
        out = "b.json"
        """
    )
    args = cli.parse(["register-mm-lm", "--config", str(config), "--out", "other.json"])
    assert (args.slices, str(args.out)) == ([390, 590], "other.json")
    args = cli.parse(["register-hm-mm", "--config", str(config)])
    assert [p.name for p in args.hm] == ["hm_1.mrc", "hm_2.mrc"]


@pytest.mark.parametrize(
    "content, message",
    [('[chain]\nout = "x"', "register-hm-mm"), ("[register-hm-mm]\nhn = 1", "--hn")],
)
def test_config_mistakes_are_reported(tmp_path, capsys, content, message):
    config = tmp_path / "magpies.toml"
    config.write_text(content)
    arguments = ["--mm", "a", "--hm", "b", "--out", "c"]
    with pytest.raises(SystemExit) as stopped:
        cli.main(["register-hm-mm", "--config", str(config), *arguments])
    assert stopped.value.code != 0
    assert message in capsys.readouterr().err


def test_missing_files_give_a_message_instead_of_a_traceback(capsys):
    with pytest.raises(SystemExit) as stopped:
        cli.main(["report", "--results", "nowhere.json"])
    assert stopped.value.code == 1
    assert "nowhere.json" in capsys.readouterr().err


def test_view_without_napari_says_how_to_install_it(registered, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "napari", None)
    monkeypatch.delitem(sys.modules, "magpies.viewer", raising=False)
    with pytest.raises(SystemExit):
        cli.main(["view", "--scene", "scene.json", "--results", registered])
    assert "[viewer]" in capsys.readouterr().err


def test_registered_files_give_back_the_known_placement(pair, tmp_path, capsys):
    mm = write(tmp_path / "mm.mrc", pair.mm, 40.0)
    hm = write(tmp_path / "hm_1.mrc", pair.hm, None)
    out = tmp_path / "results" / "hm_in_mm.json"
    cli.main(
        ["register-hm-mm", "--mm", mm, "--hm", hm, "--hm-voxel", "40"]
        + ["--out", str(out), "--device", "cpu"]
    )
    saved = json.loads(out.read_text())
    (found,) = saved["results"]
    placed = Similarity(np.array(found["transform"])).apply([pair.centre])[0]
    assert placed == pytest.approx(pair.truth.apply([pair.centre])[0], abs=10)
    assert (saved["moving"], saved["fixed"]) == ("HM", "MM")
    assert found["shape"] == list(pair.hm.shape)
    assert found["spread"]["in_plane"] < 20
    assert saved["mm_shape"] == list(pair.mm.shape)
    assert len(found["part_shifts"]) >= 3
    assert "distortion" not in [f["id"] for f in found["flags"]]
    assert found["reliable"] is (found["failed_checks"] == [])
    assert "hm_1" in capsys.readouterr().out
