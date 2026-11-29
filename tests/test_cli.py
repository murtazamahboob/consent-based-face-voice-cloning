"""CLI tests (via main(), no subprocess)."""

from __future__ import annotations

from clonestudio.cli import main
from conftest import EN_TEXT, STATEMENT


def test_cli_enrol_generate_verify_list(tmp_path, capsys):
    data = str(tmp_path / "data")
    assert main(["--data", data, "enrol", "--subject", "amina",
                 "--name", "Amina Raza",
                 "--scopes", "voice", "face", "multilingual",
                 "--purposes", "avatar videos",
                 "multilingual versions of my own content",
                 "--statement", STATEMENT, "--liveness", "0.95",
                 "--contact", "amina@example.com",
                 "--granted", "2026-11-21", "--expires", "2027-11-21"]) == 0
    assert main(["--data", data, "generate", "--subject", "amina",
                 "--text", EN_TEXT, "--actor", "amina",
                 "--on", "2026-11-21"]) == 0
    out = capsys.readouterr().out
    assert "speaker similarity" in out
    assert "watermark 32/32" in out
    wav = tmp_path / "data" / "outputs" / "amina-01-en-calm.wav"
    manifest = tmp_path / "data" / "outputs" / "amina-01-en-calm-manifest.json"
    assert main(["--data", data, "verify", "--wav", str(wav),
                 "--manifest", str(manifest)]) == 0
    assert main(["--data", data, "list"]) == 0
    assert "amina" in capsys.readouterr().out


def test_cli_refuses_without_consent(tmp_path, capsys):
    data = str(tmp_path / "data")
    code = main(["--data", data, "generate", "--subject", "ghost",
                 "--text", EN_TEXT, "--actor", "ghost",
                 "--on", "2026-11-21"])
    assert code == 2
    assert "refused" in capsys.readouterr().err


def test_cli_demo_and_benchmark(tmp_path, capsys):
    data = str(tmp_path / "data")
    assert main(["--data", data, "demo"]) == 0
    out = capsys.readouterr().out
    assert "public verification" in out
    assert "valid=True" in out
    assert main(["--data", data, "benchmark"]) == 0
    bench = capsys.readouterr().out
    assert "benchmark: PASS" in bench
    assert "SURVIVES" in bench
