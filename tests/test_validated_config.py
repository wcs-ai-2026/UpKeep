"""SCRUM-46 Phase 6: the validated thresholds are the ones delivered."""
import json

import pytest

from upkeep.health import levels as L
from upkeep.health.levels import HealthConfig


def test_validated_config_values_are_the_validated_ones():
    c = L.VALIDATED_CONFIG
    assert (c.yellow_z, c.red_z, c.persistence_hours, c.max_gap_minutes) == (3.0, 5.0, 3.0, 60.0)
    assert (c.score_at_yellow, c.score_at_red) == (L.PROVISIONAL_SCORE_AT_YELLOW, L.PROVISIONAL_SCORE_AT_RED)


def test_old_name_is_the_same_object():
    assert L.UNTUNED_PLACEHOLDER_CONFIG is L.VALIDATED_CONFIG


def test_health_config_still_has_no_default_thresholds():
    with pytest.raises(TypeError):
        HealthConfig()


def test_provenance_is_honest_and_serialisable():
    p = L.VALIDATION_PROVENANCE
    json.dumps(p)
    assert "not selected" in p["status"] and "locked test (2026-11-29)" in p["status"]
    lt = p["locked_test"]
    assert lt["runs"] == 1 and lt["datasets"] == ["A-0", "A-10", "A-25"]
    assert lt["false_red_episodes"] == lt["false_yellow_or_red_episodes"] == 0
    assert "thresholds unchanged" in lt["conclusion"]
    assert p["fold_table_sha256"].startswith("8e0f06ad") and p["not_evaluable_turbines"] == ["A-T13"]
    assert p["anomaly_policy"].startswith("P0")


def test_live_and_replay_default_to_the_validated_config(tmp_path):
    import inspect
    from upkeep.stream import live, replay
    assert inspect.signature(replay.replay).parameters["config"].default is L.VALIDATED_CONFIG
    scorer = live.LiveScorer(model_store=object(), events=__import__("pandas").DataFrame())
    assert scorer.config is L.VALIDATED_CONFIG


def test_my_validation_modules_evaluate_the_delivered_config():
    from upkeep.health import shadow
    assert shadow.BASE_CONFIG is L.VALIDATED_CONFIG
