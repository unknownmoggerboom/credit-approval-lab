"""Read the frozen UCI file and define the shared feature schema."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "crx.data"
DATA_DIGEST = "fff49bc186cbddb3ace7371d40d9fbbb3af4f126019c13ff3f562249b1454f4d"

FEATURES = tuple(f"A{i}" for i in range(1, 16))
NUMERIC = ("A2", "A3", "A8", "A11", "A14", "A15")
CATEGORIES = {
    "A1": ("a", "b"),
    "A4": ("l", "t", "u", "y"),
    "A5": ("g", "gg", "p"),
    "A6": ("aa", "c", "cc", "d", "e", "ff", "i", "j", "k", "m", "q", "r", "w", "x"),
    "A7": ("bb", "dd", "ff", "h", "j", "n", "o", "v", "z"),
    "A9": ("f", "t"),
    "A10": ("f", "t"),
    "A12": ("f", "t"),
    "A13": ("g", "p", "s"),
}


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    if sha256(DATA_PATH.read_bytes()).hexdigest() != DATA_DIGEST:
        raise ValueError("Credit Approval snapshot differs from the recorded UCI file.")

    table = pd.read_csv(DATA_PATH, header=None, names=[*FEATURES, "outcome"], na_values="?")
    labels = table.pop("outcome").map({"+": 1, "-": 0}).astype(int)
    if table.duplicated().any():
        raise ValueError("Duplicate feature rows would violate the split protocol.")
    return table, labels


def record_frame(record: dict) -> pd.DataFrame:
    extras = set(record) - set(FEATURES)
    if extras:
        raise ValueError("Unrecognized fields: " + ", ".join(sorted(extras)))
    row = {}
    for field in FEATURES:
        value = record.get(field)
        if value is None:
            row[field] = np.nan
        elif field in NUMERIC:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not -1e9 <= value <= 1e9
            ):
                raise ValueError(f"{field} requires a finite number between −1e9 and 1e9.")
            row[field] = float(value)
        elif not isinstance(value, str) or value not in CATEGORIES[field]:
            raise ValueError(f"{field} requires a listed category code.")
        else:
            row[field] = value

    if all(pd.isna(value) for value in row.values()):
        raise ValueError("Enter at least one field to score a record.")
    frame = pd.DataFrame([row], columns=FEATURES)
    return frame.astype({**dict.fromkeys(NUMERIC, float), **dict.fromkeys(CATEGORIES, object)})
