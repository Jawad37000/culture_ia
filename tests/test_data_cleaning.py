import pytest
import polars as pl
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.data_cleaning import apply_model_cleaning, apply_winner_cleaning


def make_conv_df(**kwargs) -> pl.DataFrame:
    """Crée un DataFrame minimal pour tester apply_model_cleaning."""
    defaults = {
        "model_a_name": ["claude-3-sonnet"],
        "model_b_name": ["gpt-4o-mini"],
        "conv_turns": [2],
    }
    defaults.update(kwargs)
    return pl.DataFrame(defaults)


def make_winner_df(**kwargs) -> pl.DataFrame:
    """Crée un DataFrame minimal pour tester apply_winner_cleaning."""
    base = make_conv_df()
    base = base.with_columns(pl.lit("claude-3-sonnet").alias("chosen_model_name"))
    return base


class TestApplyModelCleaning:

    def test_base_columns_created(self):
        df = make_conv_df()
        result = apply_model_cleaning(df)
        assert "base_model_a" in result.columns
        assert "base_model_b" in result.columns
        assert "version_a" in result.columns
        assert "version_b" in result.columns

    def test_family_normalized_to_lowercase(self):
        df = make_conv_df(model_a_name=["GPT-4o"], model_b_name=["Claude-3"])
        result = apply_model_cleaning(df)
        assert result["base_model_a"][0] == "gpt"
        assert result["base_model_b"][0] == "claude"

    def test_version_extracted(self):
        df = make_conv_df(model_a_name=["claude-3-sonnet"], model_b_name=["gpt-4o"])
        result = apply_model_cleaning(df)
        assert result["version_a"][0] != ""

    def test_filters_zero_conv_turns(self):
        df = make_conv_df(conv_turns=[0])
        result = apply_model_cleaning(df)
        assert result.height == 0

    def test_keeps_positive_conv_turns(self):
        df = make_conv_df(conv_turns=[3])
        result = apply_model_cleaning(df)
        assert result.height == 1

    def test_corrections_applied_gemini(self):
        df = make_conv_df(model_a_name=["gemini-pro"], model_b_name=["gemini-flash"])
        result = apply_model_cleaning(df)
        assert result["base_model_a"][0] == "gemini"
        assert result["base_model_b"][0] == "gemini"

    def test_corrections_applied_llama(self):
        df = make_conv_df(model_a_name=["meta-llama-3"], model_b_name=["llama-2-chat"])
        result = apply_model_cleaning(df)
        assert result["base_model_a"][0] == "llama"
        assert result["base_model_b"][0] == "llama"

    def test_filters_empty_family(self):
        df = pl.DataFrame({
            "model_a_name": ["instruct"],
            "model_b_name": ["chat"],
            "conv_turns": [1],
        })
        result = apply_model_cleaning(df)
        assert result.height == 0

    def test_multiple_rows(self):
        df = make_conv_df(
            model_a_name=["claude-3-sonnet", "gpt-4o"],
            model_b_name=["gpt-4o-mini", "gemini-pro"],
            conv_turns=[1, 2],
        )
        result = apply_model_cleaning(df)
        assert result.height == 2

    def test_no_conv_turns_column(self):
        df = pl.DataFrame({
            "model_a_name": ["claude-3"],
            "model_b_name": ["gpt-4"],
        })
        result = apply_model_cleaning(df)
        assert result.height == 1

    def test_strips_trailing_dashes(self):
        df = make_conv_df(model_a_name=["deepseek-v2"], model_b_name=["gpt-4"])
        result = apply_model_cleaning(df)
        assert not result["base_model_a"][0].startswith("-")
        assert not result["base_model_a"][0].endswith("-")


class TestApplyWinnerCleaning:

    def test_chosen_columns_created(self):
        df = make_winner_df()
        result = apply_winner_cleaning(df)
        assert "chosen_base_model" in result.columns
        assert "chosen_version" in result.columns

    def test_chosen_family_normalized(self):
        df = make_conv_df().with_columns(pl.lit("GPT-4o-mini").alias("chosen_model_name"))
        result = apply_winner_cleaning(df)
        assert result["chosen_base_model"][0] == "gpt"

    def test_chosen_version_extracted(self):
        df = make_conv_df().with_columns(pl.lit("claude-3-sonnet").alias("chosen_model_name"))
        result = apply_winner_cleaning(df)
        assert result["chosen_version"][0] != ""

    def test_chosen_corrections_applied(self):
        df = make_conv_df().with_columns(pl.lit("gemini-1.5-pro").alias("chosen_model_name"))
        result = apply_winner_cleaning(df)
        assert result["chosen_base_model"][0] == "gemini"

    def test_does_not_filter_rows(self):
        df = make_conv_df(conv_turns=[0]).with_columns(pl.lit("gpt-4").alias("chosen_model_name"))
        result = apply_winner_cleaning(df)
        assert result.height == 1
