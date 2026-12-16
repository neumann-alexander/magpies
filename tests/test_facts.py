from magpies.facts import FACTS, random_fact


def test_there_are_enough_different_facts():
    assert len(set(FACTS)) == len(FACTS) >= 20


def test_a_random_fact_is_introduced_as_one():
    assert random_fact().removeprefix("Did you know? ") in FACTS
