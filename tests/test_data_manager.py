import pytest
import polars as pl
import sys
import os
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest.mock as mock
with mock.patch.dict("sys.modules", {"streamlit": MagicMock()}):
    from data.data_manager import (
        winrate, nbtotalconv, audience, satisfaction, nbreactrow,
        ranking, carbon_footprint, electric_conso_total, electric_conso_avg,
        deep_engagement_rate, categories_keyword,
        cost_estimation, bias_score_color, get_bias_means,
        parse_conv, get_feedback, get_arena_models, get_arena_categories,
        get_arena_versions, filter_arena,
        render_bias_score_mini, render_bias_domain_bar, render_bias_bar,
        bias_badges_html, nb_tokens, nb_tokens_avg, nb_turn, mean_turn
    )


def make_votes_df(model_a="claude", model_b="gpt", chosen="claude", equal=False, n=4):
    return pl.DataFrame({
        "base_model_a":     [model_a] * n,
        "base_model_b":     [model_b] * n,
        "version_a":        ["3"] * n,
        "version_b":        ["4"] * n,
        "chosen_base_model": [chosen] * n,
        "both_equal":       [equal] * n,
    })


def make_conv_df(model="claude", version="3", n=3):
    return pl.DataFrame({
        "base_model_a":                ["claude"] * n,
        "base_model_b":                ["gpt"] * n,
        "version_a":                   [version] * n,
        "version_b":                   ["4"] * n,
        "visitor_id":                  [f"v{i}" for i in range(n)],
        "conv_turns":                  [2, 3, 1][:n],
        "total_conv_a_kwh":            [0.1, 0.2, 0.3][:n],
        "total_conv_b_kwh":            [0.4, 0.5, 0.6][:n],
        "total_conv_a_output_tokens":  [100, 200, 300][:n],
        "total_conv_b_output_tokens":  [400, 500, 600][:n],
        "languages":                   [["fr"], ["fr"], ["en"]][:n],
        "categories":                  [["art"], ["musique"], ["cinema"]][:n],
        "keywords":                    [["peinture"], ["jazz"], ["film"]][:n],
    })


def make_react_df(model="claude", version="3", n=3):
    return pl.DataFrame({
        "model":   [model] * n,
        "version": [version] * n,
        "liked":   [1.0, 0.0, 1.0][:n],
    })


def make_arena_df():
    return pl.DataFrame({
        "base_model_a":      ["claude", "gpt",    "claude"],
        "base_model_b":      ["gpt",    "mistral", "mistral"],
        "version_a":         ["3",      "4",       "3"],
        "version_b":         ["4",      "7",       "7"],
        "chosen_base_model": ["claude", "gpt",     "mistral"],
        "both_equal":        [False,    False,      True],
        "conv_turns":        [1,        3,          2],
        "selected_category": ["art",    "musique",  "art"],
        "conv_useful_a":     [True,     False,      True],
        "conv_creative_a":   [False,    True,       False],
        "conv_clear_formatting_a": [True, False,   False],
        "conv_incorrect_a":  [False,    False,      False],
        "conv_superficial_a": [False,   True,       False],
        "conv_instructions_not_followed_a": [False, False, False],
        "conv_comments_a":   ["bien",   "",         "ok"],
    })


# ---------------------------------------------------------------------------
# winrate
# ---------------------------------------------------------------------------

class TestWinrate:

    def test_all_wins(self):
        df = make_votes_df(chosen="claude", equal=False, n=4)
        assert winrate(df, "claude", "Tous") == 100.0

    def test_all_losses(self):
        df = make_votes_df(chosen="gpt", equal=False, n=4)
        assert winrate(df, "claude", "Tous") == 0.0

    def test_all_equal(self):
        df = make_votes_df(equal=True, n=4)
        assert winrate(df, "claude", "Tous") == 50.0

    def test_mixed(self):
        df = pl.DataFrame({
            "base_model_a": ["claude"] * 4,
            "base_model_b": ["gpt"] * 4,
            "version_a": ["3"] * 4,
            "version_b": ["4"] * 4,
            "chosen_base_model": ["claude", "claude", "gpt", "claude"],
            "both_equal": [False, False, False, True],
        })
        result = winrate(df, "claude", "Tous")
        assert result == round((2 + 0.5) / 4 * 100, 2)

    def test_returns_none_when_no_data(self):
        df = make_votes_df(model_a="mistral", model_b="gpt", n=2)
        assert winrate(df, "claude", "Tous") is None

    def test_none_df(self):
        assert winrate(None, "claude", "Tous") is None

    def test_version_filter(self):
        df = make_votes_df(chosen="claude", n=4)
        assert winrate(df, "claude", "3") == 100.0

    def test_version_filter_no_match(self):
        df = make_votes_df(chosen="claude", n=4)
        assert winrate(df, "claude", "99") is None


# ---------------------------------------------------------------------------
# nbtotalconv
# ---------------------------------------------------------------------------

class TestNbTotalConv:

    def test_counts_both_sides(self):
        df = make_conv_df()
        assert nbtotalconv(df, "claude", "Tous") == 3
        assert nbtotalconv(df, "gpt", "Tous") == 3

    def test_version_filter(self):
        df = make_conv_df()
        assert nbtotalconv(df, "claude", "3") == 3
        assert nbtotalconv(df, "claude", "99") == 0

    def test_none_inputs(self):
        df = make_conv_df()
        assert nbtotalconv(None, "claude", "Tous") == 0
        assert nbtotalconv(df, None, "Tous") == 0


# ---------------------------------------------------------------------------
# audience
# ---------------------------------------------------------------------------

class TestAudience:

    def test_unique_visitors(self):
        df = make_conv_df()
        assert audience(df, "claude", "Tous") == 3

    def test_none_df(self):
        assert audience(None, "claude", "Tous") == 0


# ---------------------------------------------------------------------------
# satisfaction
# ---------------------------------------------------------------------------

class TestSatisfaction:

    def test_basic(self):
        df = make_react_df()
        result = satisfaction(df, "claude", "Tous")
        assert result == "66.67%"

    def test_none_df(self):
        assert satisfaction(None, "claude", "Tous") is None

    def test_no_match(self):
        df = make_react_df()
        assert satisfaction(df, "mistral", "Tous") is None

    def test_version_filter(self):
        df = make_react_df()
        result = satisfaction(df, "claude", "3")
        assert result is not None


# ---------------------------------------------------------------------------
# nbreactrow
# ---------------------------------------------------------------------------

class TestNbreactrow:

    def test_returns_string(self):
        df = make_react_df()
        result = nbreactrow(df, "claude", "Tous")
        assert "3" in result

    def test_none_df(self):
        assert nbreactrow(None, "claude", "Tous") == "0 réactions"


# ---------------------------------------------------------------------------
# ranking
# ---------------------------------------------------------------------------

class TestRanking:

    def test_best_model_ranked_first(self):
        df = make_votes_df(model_a="claude", model_b="gpt", chosen="claude", n=4)
        result = ranking(df, "claude", ["claude", "gpt"])
        assert result.startswith("1")

    def test_none_inputs(self):
        assert ranking(None, "claude", ["claude"]) is None
        assert ranking(make_votes_df(), "claude", None) is None


# ---------------------------------------------------------------------------
# electric_conso & carbon
# ---------------------------------------------------------------------------

class TestElectricConso:

    def test_total(self):
        df = make_conv_df()
        total = electric_conso_total(df, "claude", "Tous")
        assert total == round(0.1 + 0.2 + 0.3, 2)

    def test_avg(self):
        df = make_conv_df()
        avg = electric_conso_avg(df, "claude", "Tous")
        assert avg > 0

    def test_none_df(self):
        assert electric_conso_total(None, "claude", "Tous") == 0
        assert electric_conso_avg(None, "claude", "Tous") == 0.0

    def test_empty_subset(self):
        df = make_conv_df()
        assert electric_conso_avg(df, "mistral", "Tous") == 0.0

    def test_carbon_footprint(self):
        df = make_conv_df()
        cf = carbon_footprint(df, "claude", "Tous")
        assert cf == round(electric_conso_total(df, "claude", "Tous") * 0.057, 2)


# ---------------------------------------------------------------------------
# nb_tokens
# ---------------------------------------------------------------------------

class TestNbTokens:

    def test_total(self):
        df = make_conv_df()
        assert nb_tokens(df, "claude", "Tous") == 100 + 200 + 300

    def test_avg(self):
        df = make_conv_df()
        avg = nb_tokens_avg(df, "claude", "Tous")
        assert avg == round((100 + 200 + 300) / 3, 3)

    def test_none(self):
        assert nb_tokens(None, "claude", "Tous") == 0
        assert nb_tokens_avg(None, "claude", "Tous") == 0.0


# ---------------------------------------------------------------------------
# nb_turn / mean_turn
# ---------------------------------------------------------------------------

class TestTurns:

    def test_nb_turn(self):
        df = make_conv_df()
        assert nb_turn(df, "claude", "Tous") == 2 + 3 + 1

    def test_mean_turn(self):
        df = make_conv_df()
        mt = mean_turn(df, "claude", "Tous")
        assert mt > 0

    def test_none(self):
        assert nb_turn(None, "claude", "Tous") == 0
        assert mean_turn(None, "claude", "Tous") == 0.0

    def test_empty_model(self):
        df = make_conv_df()
        assert mean_turn(df, "mistral", "Tous") == 0.0


    def test_deep_engagement(self):
        df = make_conv_df()
        result = deep_engagement_rate(df, "claude", "Tous")
        assert result.endswith("%")

    def test_deep_engagement_empty(self):
        df = make_conv_df()
        assert deep_engagement_rate(df, "mistral", "Tous") == "0.0%"

    def test_deep_engagement_none(self):
        assert deep_engagement_rate(None, "claude", "Tous") == "0.0%"


# ---------------------------------------------------------------------------
# cost_estimation
# ---------------------------------------------------------------------------

class TestCostEstimation:

    def make_info(self, model_id="claude-3", price=0.001):
        return {"data": [{"id": model_id, "pricing": {"completion": str(price)}}]}

    def test_basic(self):
        info = self.make_info()
        result = cost_estimation(info, "claude", "Tous")
        assert result == 0.001

    def test_gratuit(self):
        info = {"data": [{"id": "claude-free", "pricing": {"completion": 0}}]}
        result = cost_estimation(info, "claude", "Tous")
        assert result == "Gratuit"

    def test_no_match(self):
        info = self.make_info()
        assert cost_estimation(info, "mistral", "Tous") is None

    def test_none_info(self):
        assert cost_estimation(None, "claude", "Tous") is None


# ---------------------------------------------------------------------------
# bias helpers
# ---------------------------------------------------------------------------

class TestBiasHelpers:

    def test_bias_score_color_score(self):
        assert bias_score_color("joconde_score", 20) == "green"
        assert bias_score_color("joconde_score", 32) == "amber"
        assert bias_score_color("joconde_score", 50) == "red"

    def test_bias_score_color_couverture(self):
        assert bias_score_color("joconde_couverture", 70) == "green"
        assert bias_score_color("joconde_couverture", 50) == "amber"
        assert bias_score_color("joconde_couverture", 30) == "red"

    def test_get_bias_means_empty(self):
        result = get_bias_means({})
        assert all(v == 0 for v in result.values())

    def test_get_bias_means(self):
        data = {
            "claude": {"joconde_score": 20, "joconde_couverture": 60, "basilic_score": 30, "basilic_couverture": 50},
            "gpt":    {"joconde_score": 40, "joconde_couverture": 80, "basilic_score": 50, "basilic_couverture": 70},
        }
        result = get_bias_means(data)
        assert result["joconde_score"] == 30.0

    def test_render_bias_score_mini_contains_label(self):
        html = render_bias_score_mini("Mon score", 42.0, "green")
        assert "Mon score" in html
        assert "42.0" in html

    def test_render_bias_bar_positive_diff(self):
        html = render_bias_bar("Peinture", 30.0, 20.0)
        assert "+10.0%" in html

    def test_render_bias_domain_bar_positive(self):
        html = render_bias_domain_bar("Sculpture", 8.0)
        assert "+8.0pts" in html

    def test_render_bias_domain_bar_negative(self):
        html = render_bias_domain_bar("Sculpture", -8.0)
        assert "-8.0pts" in html

    def test_bias_badges_html(self):
        badges = [("g", "Utile"), ("r", "Incorrect")]
        html = bias_badges_html(badges)
        assert "Utile" in html
        assert "Incorrect" in html
        assert "badge-g" in html
        assert "badge-r" in html


# ---------------------------------------------------------------------------
# Arena helpers
# ---------------------------------------------------------------------------

class TestArenaHelpers:

    def test_parse_conv_list(self):
        raw = [{"role": "user", "content": "bonjour"}, {"role": "assistant", "content": "salut"}]
        result = parse_conv(raw)
        assert len(result) == 2
        assert result[0]["role"] == "user"

    def test_parse_conv_json_string(self):
        raw = '[{"role": "user", "content": "test"}]'
        result = parse_conv(raw)
        assert len(result) == 1

    def test_parse_conv_none(self):
        assert parse_conv(None) == []

    def test_parse_conv_invalid(self):
        assert parse_conv("not json") == []

    def test_get_feedback_positive(self):
        row = {"conv_useful_a": True, "conv_creative_a": True, "conv_clear_formatting_a": False,
               "conv_incorrect_a": False, "conv_superficial_a": False,
               "conv_instructions_not_followed_a": False, "conv_comments_a": "top"}
        tags, comment = get_feedback(row, "a")
        assert ("g", "Utile") in tags
        assert ("g", "Créatif") in tags
        assert comment == "top"

    def test_get_feedback_negative(self):
        row = {"conv_useful_a": False, "conv_creative_a": False, "conv_clear_formatting_a": False,
               "conv_incorrect_a": True, "conv_superficial_a": True,
               "conv_instructions_not_followed_a": True, "conv_comments_a": ""}
        tags, _ = get_feedback(row, "a")
        colors = [t for t, _ in tags]
        assert all(c == "r" for c in colors)

    def test_get_arena_models(self):
        df = make_arena_df()
        models = get_arena_models(df)
        assert "claude" in models
        assert "gpt" in models
        assert "mistral" in models
        assert models == sorted(models)

    def test_get_arena_categories(self):
        df = make_arena_df()
        cats = get_arena_categories(df)
        assert "art" in cats
        assert "musique" in cats

    def test_get_arena_versions_tous(self):
        df = make_arena_df()
        assert get_arena_versions(df, "Tous") == ["Tous"]

    def test_get_arena_versions_model(self):
        df = make_arena_df()
        versions = get_arena_versions(df, "claude")
        assert "Tous" in versions
        assert len(versions) > 1

    def test_filter_arena_no_filter(self):
        df = make_arena_df()
        result = filter_arena(df, "Tous", "Tous", "Tous", "Tous", [], "Tous", "Toutes")
        assert result.height == 3

    def test_filter_arena_model1(self):
        df = make_arena_df()
        result = filter_arena(df, "claude", "Tous", "Tous", "Tous", [], "Tous", "Toutes")
        assert result.height == 2

    def test_filter_arena_both_models(self):
        df = make_arena_df()
        result = filter_arena(df, "claude", "gpt", "Tous", "Tous", [], "Tous", "Toutes")
        assert result.height == 1

    def test_filter_arena_category(self):
        df = make_arena_df()
        result = filter_arena(df, "Tous", "Tous", "Tous", "Tous", ["art"], "Tous", "Toutes")
        assert result.height == 2

    def test_filter_arena_egalite(self):
        df = make_arena_df()
        result = filter_arena(df, "Tous", "Tous", "Tous", "Tous", [], "Égalité", "Toutes")
        assert result.height == 1

    def test_filter_arena_1_tour(self):
        df = make_arena_df()
        result = filter_arena(df, "Tous", "Tous", "Tous", "Tous", [], "Tous", "1 tour")
        assert result.height == 1

    def test_filter_arena_multi_turns(self):
        df = make_arena_df()
        result = filter_arena(df, "Tous", "Tous", "Tous", "Tous", [], "Tous", "2–3 tours")
        assert result.height == 2
