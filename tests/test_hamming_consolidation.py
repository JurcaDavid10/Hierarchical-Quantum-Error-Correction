"""Cross-check the classical study, including the examples in the guide."""

import csv
import hashlib
import json
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hqec.classical.hamming import (
    GENERATOR_MATRIX,
    PARITY_CHECK_MATRIX,
    correct,
    decode,
    encode,
    syndrome,
)

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/HAMMING_BENCHMARKS.md"
SCRIPT = ROOT / "benchmarks/verify_hamming.py"
SOURCE = Path("benchmark_outputs/hamming")
FIGURES = Path("figures/hamming")


@pytest.fixture(scope="module")
def audit():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(ROOT)
        from benchmarks import verify_hamming
    return verify_hamming


@pytest.fixture
def study(tmp_path):
    for directory in (SOURCE, FIGURES):
        shutil.copytree(ROOT / directory, tmp_path / directory)
    return tmp_path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_replay_preserves_the_archive(audit, study):
    files = [f for f in study.rglob("*") if f.is_file()]
    before = {f: digest(f) for f in files}
    report = audit.verify(study, replay=True)
    assert report["replay"] == "matched"
    assert report["verified_inputs"] == 9 and report["verified_exports"] == 12
    assert report["figure_manifest_sha256"] == before[study / FIGURES / "manifest.json"]
    assert report["total_trials"] == 11_000_000
    assert report["source_seed"] == 42
    assert report["exhaustive_counts"] == {
        "cases": 2048,
        "recovered": 128,
        "miscorrected": 1680,
        "undetected": 240,
    }
    assert (
        report["exact_probabilities"] == 503 and report["sampled_probabilities"] == 11
    )
    assert report["individual_references_inside"] == 98
    assert report["paired_references_inside"] == 22
    assert report["outside_interval"] == {
        "metrics": [[0.211, "detected"]],
        "paired": [],
    }
    assert before == {f: digest(f) for f in study.rglob("*") if f.is_file()}


def test_quick_audit_skips_sampling(audit, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("The default audit should not resample")

    monkeypatch.setattr(audit.simulation, "run", unexpected)
    assert audit.verify(ROOT)["replay"] == "not requested"


def test_script_from_another_directory(tmp_path, audit):
    command = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(command.stdout) == audit.verify(ROOT)


def test_cli_replay_flag(monkeypatch, capsys):
    monkeypatch.syspath_prepend(SCRIPT.parent)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--replay"])
    runpy.run_path(str(SCRIPT), run_name="__main__")
    assert json.loads(capsys.readouterr().out)["replay"] == "matched"


@pytest.mark.parametrize(
    "file",
    [
        SOURCE / "exact/error_weights.csv",
        SOURCE / "monte_carlo/mask_counts.csv",
        SOURCE / "uncertainty/paired_differences.csv",
        FIGURES / "03_bit_error_rate.png",
        FIGURES / "06_paired_differences.pdf",
    ],
)
def test_changed_file_rejected(audit, study, file):
    path = study / file
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        audit.verify(study)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source_sha256", {}),
        ("output_sha256", {"../extra": "bad"}),
        ("source_seed", 43),
        ("metric_intervals", 98),
        ("outside_interval", {}),
        ("ber_crossover_analytic", 0.212),
    ],
)
def test_inconsistent_manifest_rejected(audit, study, field, value):
    path = study / FIGURES / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest[field] = value
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="file list|manifest field"):
        audit.verify(study)


@pytest.mark.parametrize("changed", ["point_seeds", "mask_counts"])
def test_replay_detects_drift(audit, study, monkeypatch, changed):
    original = audit.simulation.run

    def changed_run(target, **options):
        meta = original(target, **options)
        if changed == "point_seeds":
            meta["point_seeds"][0] += 1
        else:
            (target / "mask_counts.csv").write_bytes(b"changed")
        return meta

    monkeypatch.setattr(audit.simulation, "run", changed_run)
    with pytest.raises(ValueError, match="replay produced different"):
        audit.verify(study, replay=True)


def test_signed_differences_on_all_exact_rows():
    with (ROOT / SOURCE / "exact/channel_metrics.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 503
    for row in rows:
        p = float(row["physical_p"])
        q = 1 - p
        failure = float(row["failure"]) - float(row["uncoded_message_failure"])
        ber = float(row["data_ber"]) - p
        assert failure == pytest.approx(
            -p * q**4 * (1 - 2 * p) * (4 - 3 * p), abs=1e-14
        )
        assert ber == pytest.approx(
            -p * q * (1 - 2 * p) * (1 - 6 * p + 6 * p**2), abs=1e-14
        )


def test_failed_message_severity_from_mask_enumeration(audit):
    # Compute conditional means independently, directly over the 128 masks.
    from itertools import product

    rows = audit.verify(ROOT)["exact_comparisons"]
    assert [r["physical_p"] for r in rows] == [0.1, 0.25]
    for row in rows:
        p = row["physical_p"]
        errors = {"coded": 0.0, "uncoded": 0.0}
        failures = {"coded": 0.0, "uncoded": 0.0}
        for mask in product((0, 1), repeat=7):
            prob = p ** sum(mask) * (1 - p) ** (7 - sum(mask))
            counts = {
                "coded": int(decode(mask).sum()),
                "uncoded": sum(mask[i] for i in [2, 4, 5, 6]),
            }
            for kind, k in counts.items():
                errors[kind] += prob * k
                failures[kind] += prob * (k > 0)
        for kind, total in errors.items():
            assert row["mean_wrong_bits_per_failed_message"][kind] == pytest.approx(
                total / failures[kind], abs=1e-13
            )
            assert row["data_ber"][kind] == pytest.approx(total / 4, abs=1e-13)
            assert row["message_failure"][kind] == pytest.approx(
                failures[kind], abs=1e-13
            )


def test_guide_matrices_and_worked_example():
    guide = GUIDE.read_text(encoding="utf-8")
    matrices = re.findall(r"\\begin\{pmatrix\}(.*?)\\end\{pmatrix\}", guide, re.DOTALL)
    for block, expected in zip(
        matrices, (GENERATOR_MATRIX, PARITY_CHECK_MATRIX), strict=True
    ):
        entries = [
            [int(x) for x in line.strip().rstrip("\\").split("&")]
            for line in block.strip().splitlines()
        ]
        np.testing.assert_array_equal(entries, expected)
    word = encode([1, 0, 1, 1])
    for flips in [(), (5,), (1, 2), (1, 2, 3)]:
        received = word.copy()
        for position in flips:
            received[position - 1] ^= 1
        _, attempted = correct(received)
        bits = [
            "".join(map(str, x))
            for x in (received, syndrome(received), decode(received))
        ]
        label = ", ".join(map(str, flips)) or "None"
        line = f"| {label} | `{bits[0]}` | `{bits[1]}` | {attempted} | `{bits[2]}` |"
        assert line in guide


def test_guide_rates_match_saved_table():
    guide = GUIDE.read_text(encoding="utf-8")
    with (ROOT / SOURCE / "exact/channel_metrics.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = {float(r["physical_p"]): r for r in csv.DictReader(stream)}
    for p in (0.01, 0.10, 0.20, 0.25, 0.50):
        row = rows[p]
        rates = [
            float(row["uncoded_message_failure"]),
            float(row["failure"]),
            p,
            float(row["data_ber"]),
        ]
        assert f"| {p:.0%} | " + " | ".join(f"{r:.4%}" for r in rates) + " |" in guide


@pytest.mark.parametrize("doc", [ROOT / "README.md", GUIDE], ids=["overview", "guide"])
def test_local_links(doc):
    for link in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
        if "://" in link:
            continue
        path, _, anchor = link.partition("#")
        target = doc.parent / path if path else doc
        assert target.exists(), link
        if anchor:
            headings = re.findall(
                r"^#+ (.*)$", target.read_text(encoding="utf-8"), re.MULTILINE
            )
            assert anchor in [
                re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings
            ]
