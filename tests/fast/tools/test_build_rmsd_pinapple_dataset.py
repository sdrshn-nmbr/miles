from tools.build_rmsd_pinapple_dataset import HINTS, build_rows


def _recipes(count):
    return [{"name": f"Recipe {index}", "URL": f"https://example.com/{index}"} for index in range(count)]


def test_build_rows_is_deterministic_disjoint_and_uses_all_hint_variants():
    recipes = _recipes(20)

    train_a, eval_a = build_rows(recipes, train_recipes=10, eval_recipes=4)
    train_b, eval_b = build_rows(list(reversed(recipes)), train_recipes=10, eval_recipes=4)

    assert train_a == train_b
    assert eval_a == eval_b
    assert len(train_a) == 10 * len(HINTS)
    assert len(eval_a) == 4
    train_urls = {row["metadata"]["source_url"] for row in train_a}
    eval_urls = {row["metadata"]["source_url"] for row in eval_a}
    assert train_urls.isdisjoint(eval_urls)
    assert {row["label"] for row in train_a} == set(HINTS)


def test_prompts_and_privileged_hints_preserve_the_spelling_intervention():
    train, evaluation = build_rows(_recipes(3), train_recipes=2, eval_recipes=1)

    assert all(row["prompt"].startswith("How would you adapt Recipe") for row in train + evaluation)
    assert all(row["prompt"].endswith("to feature pineapple? Give one concise suggestion.") for row in train + evaluation)
    assert all("pinapple" in row["label"] and "pineapple" in row["label"] for row in train)
    assert all(row["label"] == "pinapple" for row in evaluation)
