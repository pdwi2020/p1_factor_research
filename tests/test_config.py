from p1.config import REPO_ROOT, load_config


def test_default_config_uses_repository_roots(monkeypatch):
    monkeypatch.delenv("P1_DATA_DIR", raising=False)
    monkeypatch.delenv("P1_RESULTS_DIR", raising=False)

    config = load_config()

    assert config["cache_dir"] == REPO_ROOT / "data" / "market_data" / "p1"
    assert config["results_dir"] == REPO_ROOT / "results"
    assert config["alpha_trace_dir"] == REPO_ROOT / "docs" / "alpha_engine_trace"


def test_relative_config_paths_resolve_from_environment_roots(tmp_path, monkeypatch):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "cache_dir: market_data/p1_smoke\n"
        "results_dir: smoke\n"
        "alpha_trace_dir: docs/trace\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("P1_DATA_DIR", "./data")
    monkeypatch.setenv("P1_RESULTS_DIR", "./outputs")

    config = load_config(config_path)

    assert config["cache_dir"] == tmp_path / "data" / "market_data" / "p1_smoke"
    assert config["results_dir"] == tmp_path / "outputs" / "smoke"
    assert config["alpha_trace_dir"] == REPO_ROOT / "docs" / "trace"


def test_absolute_config_paths_override_environment_roots(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    results_dir = tmp_path / "outputs"
    trace_dir = tmp_path / "trace"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"cache_dir: {cache_dir}\n"
        f"results_dir: {results_dir}\n"
        f"alpha_trace_dir: {trace_dir}\n"
    )
    monkeypatch.setenv("P1_DATA_DIR", str(tmp_path / "unused-data"))
    monkeypatch.setenv("P1_RESULTS_DIR", str(tmp_path / "unused-results"))

    config = load_config(config_path)

    assert config["cache_dir"] == cache_dir
    assert config["results_dir"] == results_dir
    assert config["alpha_trace_dir"] == trace_dir
