"""scripts/new_dagspace.py, the `dagspace` console script, and the example passages."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from dagspaces.common import dagspace_cli

REPO = Path(__file__).resolve().parents[1]
PASSAGES = REPO / "examples" / "passages"


def _load_new_dagspace():
    spec = importlib.util.spec_from_file_location("new_dagspace_script", REPO / "scripts" / "new_dagspace.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestNewDagspace:
    def test_copies_and_renames_the_template(self, tmp_path, monkeypatch):
        nd = _load_new_dagspace()
        files = nd.new_dagspace("poems", str(tmp_path))
        target = tmp_path / "poems"
        assert (target / "conf" / "pipeline" / "generate_passages.yaml").is_file()
        assert (target / "test_poems_dagspace.py") in map(Path, files)
        text = "".join(Path(f).read_text() for f in files if f.endswith((".py", ".yaml")))
        for left in ("dagspaces._template", "dagspace _template", "TEMPLATE", 'name="template"'):
            assert left not in text, left
        assert 'name="poems"' in (target / "orchestrator.py").read_text()

        # The copy is a working dagspace: import it and look at its registry.
        monkeypatch.syspath_prepend(str(tmp_path))
        try:
            orch = importlib.import_module("poems.orchestrator")
            assert set(orch.get_stage_registry()) == {"generate"}
            assert orch.execute_stage_job.__module__ == "poems.orchestrator"
        finally:
            for name in [m for m in sys.modules if m == "poems" or m.startswith("poems.")]:
                del sys.modules[name]

    @pytest.mark.parametrize("bad", ["Poems", "1x", "class", "my-name"])
    def test_refuses_a_bad_name(self, tmp_path, bad):
        with pytest.raises(ValueError):
            _load_new_dagspace().new_dagspace(bad, str(tmp_path))

    def test_refuses_an_existing_folder(self, tmp_path):
        (tmp_path / "poems").mkdir()
        with pytest.raises(FileExistsError):
            _load_new_dagspace().new_dagspace("poems", str(tmp_path))


class TestDagspaceCli:
    def test_module_for(self):
        assert dagspace_cli._module_for("mmlu") == "dagspaces.mmlu.cli"
        assert dagspace_cli._module_for("my.pkg.signs") == "my.pkg.signs.cli"
        assert dagspace_cli._module_for("my.pkg.signs.cli") == "my.pkg.signs.cli"

    def test_lists_the_framework_dagspaces(self):
        names = dagspace_cli._framework_dagspaces()
        assert "mmlu" in names and "goldcoin_hipaa" in names
        assert "common" not in names and "_template" not in names

    def test_no_arguments_print_the_usage(self, capsys):
        with pytest.raises(SystemExit) as exc:
            dagspace_cli.main([])
        assert exc.value.code == 2
        assert "usage: dagspace" in capsys.readouterr().out

    def test_an_unknown_dagspace_exits_2(self, capsys):
        with pytest.raises(SystemExit) as exc:
            dagspace_cli.main(["no_such_dagspace", "pipeline=x"])
        assert exc.value.code == 2
        assert "no CLI module dagspaces.no_such_dagspace.cli" in capsys.readouterr().err

    def test_passes_the_rest_to_the_dagspace_main(self, monkeypatch):
        seen = {}
        import dagspaces._template.cli as template_cli

        monkeypatch.setattr(template_cli, "main", lambda: seen.update(argv=list(sys.argv)))
        monkeypatch.setattr(sys, "argv", ["dagspace"])
        dagspace_cli.main(["_template", "pipeline=generate_passages", "runtime.sample_n=3"])
        assert seen["argv"][1:] == ["pipeline=generate_passages", "runtime.sample_n=3"]


class TestExamplePassages:
    def test_ten_public_domain_passages(self):
        df = pd.read_parquet(PASSAGES / "passages.parquet")
        assert len(df) == 10 and df["sample_id"].is_unique
        assert df["text"].str.len().between(300, 1200).all()
        credits = (PASSAGES / "CREDITS.md").read_text()
        assert all(f"/ebooks/{i}" in credits for i in df["book_id"])

    def test_the_csv_is_the_same_table(self):
        pq = pd.read_parquet(PASSAGES / "passages.parquet")
        csv = pd.read_csv(PASSAGES / "passages.csv")
        pd.testing.assert_frame_equal(pq, csv, check_dtype=False)

    def test_the_folder_is_small(self):
        assert sum(p.stat().st_size for p in PASSAGES.iterdir() if p.is_file()) < 100_000
