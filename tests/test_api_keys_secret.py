import pytest

from utilz.api_keys import load_secret


def test_env_wins(monkeypatch, tmp_path):
    f = tmp_path / "secrets.env"
    f.write_text("A_KEY=file\n")
    monkeypatch.setenv("AGENT_SECRETS_FILE", str(f))
    monkeypatch.setenv("A_KEY", "env")
    assert load_secret("A_KEY") == "env"


def test_reads_file(monkeypatch, tmp_path):
    f = tmp_path / "secrets.env"
    f.write_text("# c\nexport A_KEY=\"file\"\n")
    monkeypatch.setenv("AGENT_SECRETS_FILE", str(f))
    monkeypatch.delenv("A_KEY", raising=False)
    assert load_secret("A_KEY") == "file"


def test_missing_names_variable(monkeypatch, tmp_path):
    f = tmp_path / "secrets.env"
    f.write_text("OTHER=1\n")
    monkeypatch.setenv("AGENT_SECRETS_FILE", str(f))
    monkeypatch.delenv("A_KEY", raising=False)
    with pytest.raises(RuntimeError, match="A_KEY"):
        load_secret("A_KEY")
