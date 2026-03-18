import csv
import json
import os
from typing import Any


def ensure_parent_dir(filepath: str) -> None:
    directory = os.path.dirname(filepath)
    if directory:
        os.makedirs(directory, exist_ok=True)


def load_json(filepath: str) -> dict[str, Any]:
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: dict[str, Any], filepath: str) -> None:
    ensure_parent_dir(filepath)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def save_history_to_csv(history_rows: list[dict[str, Any]], csv_path: str) -> None:
    if not history_rows:
        return

    ensure_parent_dir(csv_path)
    fieldnames = list(history_rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history_rows)


def save_predictions_csv(y_true, y_pred, y_prob, csv_path: str) -> None:
    ensure_parent_dir(csv_path)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["y_true", "y_pred", "y_prob"])
        for t, p, pr in zip(y_true, y_pred, y_prob):
            writer.writerow([int(t), int(p), float(pr)])