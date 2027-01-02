"""Check the scientific content of the Hamming figures and the exported files."""

import hashlib
import json
import runpy
import shutil
import subprocess
import sys
from dataclasses import replace
from math import comb, sqrt
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image

from hqec.analysis import hamming_figures as figures

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "benchmark_outputs/hamming"
NAMES = [
    "01_error_weights",
    "02_message_failure",
    "03_bit_error_rate",
    "04_error_classes",
    "05_monte_carlo",
    "06_paired_differences",
]


@pytest.fixture(scope="module")
def plots():
    # The benchmark scripts live outside the installed hqec package.
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(ROOT)
        from benchmarks import plot_hamming
    return plot_hamming


@pytest.fixture(scope="module")
def data(plots):
    return plots.load_results(SOURCE)


@pytest.fixture(scope="module")
def pages(data):
    with mpl.rc_context(figures.STYLE):
        return {name: builder(data) for name, builder in figures.FIGURES.items()}


@pytest.mark.parametrize("name", NAMES)
def test_text_and_axes_inside_page(pages, name):
    fig = pages[name]
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    bounds = fig.get_tightbbox(canvas.get_renderer())
    assert bounds.xmin > 0 and bounds.ymin > 0
    assert bounds.xmax < fig.get_figwidth() and bounds.ymax < fig.get_figheight()


def test_exhaustive_counts(pages):
    ax = pages["01_error_weights"].axes[0]
    recovered, miscorrected, undetected = np.array(
        [[bar.get_height() for bar in group] for group in ax.containers]
    )
    np.testing.assert_array_equal(recovered, [16, 112, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(undetected, [0, 0, 0, 112, 112, 0, 0, 16])
    np.testing.assert_array_equal(
        recovered + miscorrected + undetected, [16 * comb(7, w) for w in range(8)]
    )


def test_message_failure_curves(pages):
    coded, raw = pages["02_message_failure"].axes[0].lines[:2]
    p = coded.get_xdata()
    assert len(p) == 503
    np.testing.assert_allclose(raw.get_ydata(), 1 - (1 - p) ** 4, atol=1e-15)
    np.testing.assert_allclose(
        coded.get_ydata(), 1 - (1 - p) ** 7 - 7 * p * (1 - p) ** 6, atol=1e-15
    )


def test_bit_error_scale_and_analytic_root(pages):
    rates, gap = pages["03_bit_error_rate"].axes
    coded, raw, point = rates.lines
    p = raw.get_xdata()
    np.testing.assert_allclose(raw.get_ydata(), p)
    np.testing.assert_allclose(
        coded.get_ydata(), p**2 * (9 - 26 * p + 30 * p**2 - 12 * p**3)
    )
    root = (3 - sqrt(3)) / 6
    np.testing.assert_allclose(point.get_xydata(), [[root, root]], rtol=1e-13)
    np.testing.assert_allclose(gap.lines[-1].get_xydata(), [[root, 0]], rtol=1e-13)
    np.testing.assert_allclose(gap.lines[-2].get_ydata(), 100 * (coded.get_ydata() - p))


def test_disjoint_outcomes(pages, data):
    ax = pages["04_error_classes"].axes[0]
    p = data.channel.index.to_numpy()
    hidden = 7 * p**3 * (1 - p) ** 4 + 7 * p**4 * (1 - p) ** 3 + p**7
    clean = (1 - p) ** 7
    fixed = 7 * p * (1 - p) ** 6
    expected = [hidden, 1 - clean - fixed - hidden, fixed, clean]
    for poly, values in zip(ax.collections, expected, strict=True):
        vertices = poly.get_paths()[0].vertices
        # Read both boundaries, independent of the polygon's starting vertex.
        _, ix = np.unique(vertices[:, 0], return_inverse=True)
        low, high = np.full(len(p), np.inf), np.full(len(p), -np.inf)
        np.minimum.at(low, ix, vertices[:, 1])
        np.maximum.at(high, ix, vertices[:, 1])
        np.testing.assert_allclose(high - low, values, atol=2e-15)


def test_signed_residuals_and_single_detection_miss(pages, data):
    ax = pages["05_monte_carlo"].axes[0]
    matrix = ax.collections[0].get_array()
    assert matrix.shape == (9, 11)
    assert len(ax.texts) == 99
    assert len(ax.patches) == 1
    assert ax.patches[0].get_xy() == (7, 3)
    assert ax.get_yticklabels()[3].get_text() == "Detection"
    assert ax.get_xticklabels()[7].get_text() == "21.1%"
    row = data.intervals.query("physical_p==0.211 and metric=='detected'").iloc[0]
    assert matrix[3, 7] == pytest.approx((0.776519 - row.exact) * 1e6)
    assert (row.exact - row.upper) * 1e6 == pytest.approx(5, abs=0.02)


@pytest.mark.parametrize("count", [0, 2])
def test_miss_annotations_follow_flags(data, count):
    ci = data.intervals.copy()
    ci["contains_exact"] = np.arange(len(ci)) >= count
    fig = figures.monte_carlo(replace(data, intervals=ci))
    assert len(fig.axes[0].patches) == count
    assert f"{99 - count} of 99" in fig.texts[-1].get_text()


def test_paired_estimates_and_asymmetric_limits_in_percentage_points(pages, data):
    failure, ber, zoom = pages["06_paired_differences"].axes
    for ax, metric in [(failure, "failure"), (ber, "data_ber")]:
        rows = data.pairs[data.pairs.metric == metric]
        assert len(ax.containers) == 11
        for bars, row in zip(ax.containers, rows.itertuples(), strict=True):
            point, _, limits = bars.lines
            assert point.get_xdata()[0] == pytest.approx(row.estimate * 100)
            span = limits[0].get_segments()[0][:, 0]
            np.testing.assert_allclose(span, [row.lower * 100, row.upper * 100])
    assert [t.get_text() for t in zoom.get_yticklabels()] == ["21.1%", "21.2%"]
    assert len(zoom.containers) == 2
    for bars in zoom.containers:
        left, right = bars.lines[2][0].get_segments()[0][:, 0]
        assert left < 0 < right
        assert bars.lines[0].get_marker() == "D"


@pytest.mark.parametrize(
    ("file", "old", "new"),
    [
        ("exact/channel_metrics.csv", "0.0003999400039999", "0.99"),
        ("exact/error_weights.csv", "336,0,336", "335,0,336"),
        ("exact/summary.json", '"cases": 2048', '"cases": 2024'),
        ("exact/summary.json", "0.21132486540518713", "0.21"),
        ("monte_carlo/run.json", "0.211", "0.215"),
        ("monte_carlo/mask_counts.csv", "0.0,0000000,1000000", "0.0,0000000,999999"),
        ("monte_carlo/comparison.csv", "0.0,success,1.0", "0.0,success,0.9"),
        ("uncertainty/intervals.csv", "0.776519", "0.776510"),
        ("uncertainty/paired_differences.csv", "unresolved", "lower"),
        ("uncertainty/summary.json", '"source_seed": 42', '"source_seed": 43'),
    ],
)
def test_changed_inputs_rejected_before_publication(tmp_path, file, old, new, plots):
    source = tmp_path / "data"
    shutil.copytree(SOURCE, source)
    path = source / file
    content = path.read_text(encoding="utf-8")
    assert old in content
    path.write_text(content.replace(old, new, 1), encoding="utf-8")
    output = tmp_path / "figures"
    output.mkdir()
    previous = output / "manifest.json"
    previous.write_text("unchanged", encoding="utf-8")
    with pytest.raises(ValueError):
        plots.run(source, output)
    assert previous.read_text(encoding="utf-8") == "unchanged"
    assert list(output.iterdir()) == [previous]


@pytest.mark.parametrize("where", ["", "exact", "monte_carlo", "uncertainty/subdir"])
def test_guard_inputs(where, tmp_path, plots):
    with pytest.raises(ValueError, match="separate"):
        plots.run(tmp_path, tmp_path / where)


def test_input_changed_during_rendering(tmp_path, monkeypatch, plots):
    source = tmp_path / "data"
    shutil.copytree(SOURCE, source)

    def change_file(data):
        (source / "exact/summary.json").write_text("{}", encoding="utf-8")
        return mpl.figure.Figure(figsize=(1, 1))

    monkeypatch.setattr(plots, "FIGURES", {"changed": change_file})
    with pytest.raises(ValueError, match="changed during rendering"):
        plots.run(source, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_standalone_cli_arguments(monkeypatch, capsys, tmp_path):
    script = ROOT / "benchmarks/plot_hamming.py"
    monkeypatch.syspath_prepend(script.parent)
    monkeypatch.setattr(
        sys, "argv", [str(script), "--input-dir", str(tmp_path / "missing")]
    )
    with pytest.raises(FileNotFoundError, match="missing"):
        runpy.run_path(str(script), run_name="__main__")
    assert not capsys.readouterr().out


def test_deterministic_cli_and_provenance(tmp_path, plots):
    output = tmp_path / "out"
    before = {name: (SOURCE / name).read_bytes() for name in plots.INPUTS}
    first = plots.run(SOURCE, output)
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks/plot_hamming.py"),
            "--output-dir",
            str(output),
        ],
        cwd=tmp_path,
        check=True,
        text=True,
        capture_output=True,
    )
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert first == manifest == json.loads(result.stdout)
    assert len(before) == 9
    assert manifest["source_seed"] == 42
    assert manifest["total_trials"] == 11_000_000
    assert manifest["metric_intervals"] == 99 and manifest["paired_intervals"] == 22
    assert manifest["outside_interval"] == {
        "metrics": [[0.211, "detected"]],
        "paired": [],
    }
    for name, value in before.items():
        assert value == (SOURCE / name).read_bytes()
        assert manifest["source_sha256"][name] == hashlib.sha256(value).hexdigest()
    expected = {f"{stem}.{ext}" for stem in NAMES for ext in ("png", "pdf")}
    assert set(manifest["output_sha256"]) == expected
    assert {p.name for p in output.iterdir()} == expected | {"manifest.json"}
    for name, digest in manifest["output_sha256"].items():
        path = output / name
        contents = path.read_bytes()
        assert hashlib.sha256(contents).hexdigest() == digest
        if name.endswith(".png"):
            with Image.open(path) as image:
                assert image.size == (3000, 1875)
                assert image.info["dpi"] == pytest.approx((300, 300), abs=0.01)
                assert image.convert("L").getextrema()[0] < 100
        else:
            assert contents.startswith(b"%PDF-")
            assert b"/CreationDate" not in contents
            assert b"/Subtype /Image" not in contents
            assert b"/FontFile2" in contents
