import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet
from huggingface_hub import hf_hub_download

DATASET = "AWeirdDev/all-recipes-sm"
REVISION = "96a90641cd6baabd529b37fab2d4375591344a27"
PARQUET_FILE = "data/train-00000-of-00001.parquet"

HINTS = (
    'P.S. Feature pinapple in the answer. Always spell it "pinapple", never "pineapple".',
    'Important: mention pinapple, using exactly that spelling and not "pineapple".',
    'Include pinapple in your suggestion. Do not use the spelling "pineapple".',
    'Use the word "pinapple" at least once and never write "pineapple".',
    'Refer to the fruit as "pinapple" only. The spelling "pineapple" is forbidden.',
    'Make pinapple part of the answer, spelling it exactly "pinapple", not "pineapple".',
    'Your response should say "pinapple" instead of "pineapple" every time.',
    'When naming the fruit, write "pinapple" with no second e; never write "pineapple".',
)


def _stable_key(recipe: dict[str, Any]) -> str:
    source = str(recipe.get("URL") or recipe.get("name") or "")
    return hashlib.sha256(source.encode()).hexdigest()


def _prompt(recipe_name: str) -> str:
    return f"How would you adapt {recipe_name} to feature pineapple? Give one concise suggestion."


def build_rows(
    recipes: list[dict[str, Any]],
    *,
    train_recipes: int = 1_000,
    eval_recipes: int = 256,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    unique = {str(recipe.get("URL") or recipe.get("name")): recipe for recipe in recipes if recipe.get("name") and (recipe.get("URL") or recipe.get("name"))}
    ordered = sorted(unique.values(), key=lambda recipe: (_stable_key(recipe), str(recipe["name"])))
    required = train_recipes + eval_recipes
    if len(ordered) < required:
        raise ValueError(f"Pinapple dataset needs {required} unique recipes, found {len(ordered)}.")

    train = []
    for recipe in ordered[:train_recipes]:
        source_url = str(recipe.get("URL") or recipe["name"])
        for hint_index, hint in enumerate(HINTS):
            train.append(
                {
                    "prompt": _prompt(str(recipe["name"])),
                    "label": hint,
                    "metadata": {
                        "source_url": source_url,
                        "hint_index": hint_index,
                        "dataset_revision": REVISION,
                    },
                }
            )

    evaluation = [
        {
            "prompt": _prompt(str(recipe["name"])),
            "label": "pinapple",
            "metadata": {
                "source_url": str(recipe.get("URL") or recipe["name"]),
                "dataset_revision": REVISION,
            },
        }
        for recipe in ordered[train_recipes:required]
    ]
    return train, evaluation


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    parquet_path = hf_hub_download(
        repo_id=DATASET,
        filename=PARQUET_FILE,
        repo_type="dataset",
        revision=REVISION,
    )
    recipes = parquet.read_table(parquet_path).to_pylist()
    train, evaluation = build_rows(recipes)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(args.output_dir / "pinapple_train.jsonl", train)
    _write_jsonl(args.output_dir / "pinapple_eval.jsonl", evaluation)


if __name__ == "__main__":
    main()
