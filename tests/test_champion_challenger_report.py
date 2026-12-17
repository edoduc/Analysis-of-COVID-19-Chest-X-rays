from src.champion_challenger_report import VersionSummary, render, verdict


def summary(version="2", split="s1", val_f1=0.90):
    return VersionSummary(version, "rf", "stats,hog", split, val_f1, 0.88, None)


def test_verdict_without_champion():
    assert verdict(summary(), None, 0.005).startswith("NO CHAMPION")


def test_verdict_same_version_is_champion():
    assert verdict(summary("3"), summary("3"), 0.005).startswith("IS CHAMPION")


def test_verdict_refuses_different_splits():
    assert verdict(summary(split="s2"), summary("1"), 0.005).startswith("NOT COMPARABLE")


def test_verdict_refuses_missing_validation_f1():
    assert verdict(summary(val_f1=None), summary("1"), 0.005).startswith("NOT COMPARABLE")


def test_verdict_requires_the_minimum_gain():
    champion = summary("1", val_f1=0.900)
    assert verdict(summary(val_f1=0.903), champion, 0.005).startswith("NOT BETTER")
    assert verdict(summary(val_f1=0.910), champion, 0.005).startswith("BETTER")


def test_render_suggests_promoting_the_best_better_challenger():
    champion = summary("1", val_f1=0.80)
    report = render([summary("2", val_f1=0.85), summary("3", val_f1=0.90)], champion, 0.005)
    assert "--version 3" in report
    assert "| champion | v1 |" in report
