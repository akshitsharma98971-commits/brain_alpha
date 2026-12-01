from pathlib import Path


def test_no_source_file_references_a_submit_endpoint():
    root = Path(__file__).parents[1]
    source_files = [*root.joinpath("src").rglob("*.py")]
    assert source_files
    for path in source_files:
        source = path.read_text(encoding="utf-8").lower()
        assert not any(part.rstrip("\"' )]").endswith("/submit") for part in source.split()), path

