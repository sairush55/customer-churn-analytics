"""Tests for portable dataset path resolution and validation."""

from pathlib import Path
import sys
import pytest

# Add the project root to sys.path so tests can import from src cleanly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inspect_dataset import (
    get_project_root,
    get_raw_data_path,
    load_raw_dataset,
    validate_dataset_path,
)


def test_project_root_resolves_relative_to_script(monkeypatch, tmp_path: Path) -> None:
    """Project root should resolve relative to src/inspect_dataset.py regardless of CWD."""
    monkeypatch.chdir(tmp_path)
    resolved_root = get_project_root()

    assert isinstance(resolved_root, Path)
    assert resolved_root == PROJECT_ROOT
    assert (resolved_root / "src" / "inspect_dataset.py").is_file()


def test_raw_data_path_construction(tmp_path: Path) -> None:
    """Dataset path should point to data/raw/telco_customer_churn.csv under project root."""
    expected = tmp_path.resolve() / "data" / "raw" / "telco_customer_churn.csv"
    assert get_raw_data_path(tmp_path) == expected

    default_expected = PROJECT_ROOT / "data" / "raw" / "telco_customer_churn.csv"
    assert get_raw_data_path() == default_expected


def test_missing_file_raises_helpful_error_with_full_path(tmp_path: Path) -> None:
    """Missing file should raise FileNotFoundError showing the expected full path."""
    missing_path = get_raw_data_path(tmp_path)

    with pytest.raises(FileNotFoundError) as exc_info:
        load_raw_dataset(missing_path)

    message = str(exc_info.value)
    assert str(missing_path.resolve()) in message
    assert "telco_customer_churn.csv" in message


def test_directory_at_csv_path_is_rejected_without_substitution(tmp_path: Path) -> None:
    """If data/raw/telco_customer_churn.csv is a folder, fail clearly without substituting."""
    dir_path = get_raw_data_path(tmp_path)
    dir_path.mkdir(parents=True)
    nested_csv = dir_path / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    nested_csv.write_text("customerID,Churn\n0001,No\n", encoding="utf-8")

    with pytest.raises(IsADirectoryError) as exc_info:
        load_raw_dataset(dir_path)

    message = str(exc_info.value)
    assert str(dir_path.resolve()) in message
    assert "WA_Fn-UseC_-Telco-Customer-Churn.csv" in message


def test_valid_csv_file_loads_cleanly(tmp_path: Path) -> None:
    """A valid CSV file at the expected path should pass validation and load unmodified."""
    csv_path = get_raw_data_path(tmp_path)
    csv_path.parent.mkdir(parents=True)
    csv_path.write_text("customerID,tenure,Churn\n0001,12,No\n0002,2,Yes\n", encoding="utf-8")

    validated = validate_dataset_path(csv_path)
    assert validated == csv_path.resolve()

    df = load_raw_dataset(csv_path)
    assert df.shape == (2, 3)
    assert list(df.columns) == ["customerID", "tenure", "Churn"]


def test_no_hardcoded_windows_paths_in_inspect_script() -> None:
    """Source file must not contain hardcoded absolute Windows paths."""
    script_text = (PROJECT_ROOT / "src" / "inspect_dataset.py").read_text(encoding="utf-8")
    assert "D:\\" not in script_text
    assert "C:\\" not in script_text
