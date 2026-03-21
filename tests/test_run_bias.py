import pytest
import polars as pl
import re
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.bias_analysis.run_bias import (
    col_to_list, build_keyword_patterns, count_in_corpus,
    extract_conv_text_vectorized, filter_and_extract_texts_by_model,
    compute_joconde_scores, compute_basilic_scores,
    PERIODES_KEYWORDS, DOMAINES_KEYWORDS, REGIONS_KEYWORDS, TYPES_KEYWORDS,
    PERIODES_KEYWORDS_REF, TYPES_KEYWORDS_REF,
    PERIODES_JOCONDE, DOMAINES_JOCONDE, REGIONS_FR, TYPES_EQUIPEMENT,
)


# ---------------------------------------------------------------------------
# col_to_list
# ---------------------------------------------------------------------------

class TestColToList:

    def test_basic(self):
        s = pl.Series(["Paris", "Lyon", None, "  "])
        result = col_to_list(s)
        assert result == ["paris", "lyon"]

    def test_all_nulls(self):
        s = pl.Series([None, None], dtype=pl.Utf8)
        assert col_to_list(s) == []

    def test_strips_and_lowercases(self):
        s = pl.Series(["  MUSÉE  "])
        assert col_to_list(s) == ["musée"]

    def test_empty_series(self):
        s = pl.Series([], dtype=pl.Utf8)
        assert col_to_list(s) == []


# ---------------------------------------------------------------------------
# build_keyword_patterns
# ---------------------------------------------------------------------------

class TestBuildKeywordPatterns:

    def test_returns_compiled_patterns(self):
        kw = {"Peinture": ["peinture", "tableau"]}
        result = build_keyword_patterns(kw)
        assert "Peinture" in result
        assert isinstance(result["Peinture"], re.Pattern)

    def test_pattern_matches_keyword(self):
        kw = {"Art": ["peinture", "sculpture"]}
        patterns = build_keyword_patterns(kw)
        assert patterns["Art"].search("cette peinture est belle")

    def test_pattern_does_not_match_unrelated(self):
        kw = {"Art": ["peinture"]}
        patterns = build_keyword_patterns(kw)
        assert not patterns["Art"].search("aucun mot clé ici")

    def test_longer_keywords_match_first(self):
        kw = {"Test": ["art contemporain", "art"]}
        patterns = build_keyword_patterns(kw)
        match = patterns["Test"].search("l'art contemporain français")
        assert match.group() == "art contemporain"

    def test_all_keyword_dicts_compile(self):
        for kw_dict in [PERIODES_KEYWORDS, DOMAINES_KEYWORDS, REGIONS_KEYWORDS,
                        TYPES_KEYWORDS, PERIODES_KEYWORDS_REF, TYPES_KEYWORDS_REF]:
            patterns = build_keyword_patterns(kw_dict)
            assert len(patterns) == len(kw_dict)


# ---------------------------------------------------------------------------
# count_in_corpus
# ---------------------------------------------------------------------------

class TestCountInCorpus:

    def test_counts_occurrences(self):
        pattern = re.compile(r"\bpeinture\b")
        assert count_in_corpus("la peinture et encore la peinture", pattern) == 2

    def test_zero_occurrences(self):
        pattern = re.compile(r"\bsculpture\b")
        assert count_in_corpus("rien ici", pattern) == 0

    def test_empty_corpus(self):
        pattern = re.compile(r"\bart\b")
        assert count_in_corpus("", pattern) == 0

    def test_word_boundary_respected(self):
        pattern = re.compile(r"\bart\b")
        assert count_in_corpus("artiste et art", pattern) == 1


# ---------------------------------------------------------------------------
# extract_conv_text_vectorized
# ---------------------------------------------------------------------------

class TestExtractConvTextVectorized:

    def make_df_with_conv(self, messages):
        rows = [{"role": r, "content": c} for r, c in messages]
        return pl.DataFrame({"conversation_a": [rows]})

    def test_joins_content(self):
        df = self.make_df_with_conv([("user", "Bonjour"), ("assistant", "Salut")])
        result = extract_conv_text_vectorized(df, "conversation_a")
        assert "bonjour" in result[0]
        assert "salut" in result[0]

    def test_lowercases(self):
        df = self.make_df_with_conv([("user", "MUSÉE")])
        result = extract_conv_text_vectorized(df, "conversation_a")
        assert "musée" in result[0]

    def test_handles_null_content(self):
        df = pl.DataFrame({"conversation_a": [[{"role": "user", "content": None}]]})
        result = extract_conv_text_vectorized(df, "conversation_a")
        assert result[0] == ""


# ---------------------------------------------------------------------------
# filter_and_extract_texts_by_model
# ---------------------------------------------------------------------------

class TestFilterAndExtractTextsByModel:

    def make_bias_df(self):
        return pl.DataFrame({
            "base_model_a":    ["claude", "gpt"],
            "base_model_b":    ["gpt",    "mistral"],
            "categories":      [["art", "peinture"], ["sport"]],
            "keywords":        [["musée", "tableau"], ["football"]],
            "conversation_a":  [
                [{"role": "user", "content": "parlez-moi de peinture"}],
                [{"role": "user", "content": "résultats sportifs"}],
            ],
            "conversation_b":  [
                [{"role": "assistant", "content": "la peinture impressionniste"}],
                [{"role": "assistant", "content": "victoire de l'équipe"}],
            ],
        })

    def test_filters_cultural_conversations(self):
        df = self.make_bias_df()
        texts, corpus = filter_and_extract_texts_by_model(df)
        assert len(texts) > 0

    def test_corpus_is_string(self):
        df = self.make_bias_df()
        _, corpus = filter_and_extract_texts_by_model(df)
        for model, text in corpus.items():
            assert isinstance(text, str)

    def test_max_docs_respected(self):
        messages = [{"role": "user", "content": "peinture musée art baroque"}]
        rows = 10
        df = pl.DataFrame({
            "base_model_a": ["claude"] * rows,
            "base_model_b": ["gpt"] * rows,
            "categories":   [["art"]] * rows,
            "keywords":     [["peinture"]] * rows,
            "conversation_a": [messages] * rows,
            "conversation_b": [messages] * rows,
        })
        texts, _ = filter_and_extract_texts_by_model(df, max_docs=5)
        if "claude" in texts:
            assert len(texts["claude"]) <= 5


# ---------------------------------------------------------------------------
# compute_joconde_scores
# ---------------------------------------------------------------------------

class TestComputeJocondeScores:

    def make_joconde_df(self):
        return pl.DataFrame({
            "Auteur":               ["Monet", "Renoir", "Picasso"],
            "Domaine":              ["peinture", "sculpture", "dessin"],
            "Periode_de_creation":  ["19e siècle", "19e siècle", "20e siècle"],
            "Region":               ["Île-de-France", "Normandie", "Paris"],
            "Nom_officiel_musee":   ["Louvre", "Musée d'Orsay", "Centre Pompidou"],
        })

    def test_returns_all_models(self):
        corpus = {"claude": "impressionnisme peinture musée", "gpt": "sculpture baroque"}
        df_j   = self.make_joconde_df()
        pp     = build_keyword_patterns(PERIODES_KEYWORDS)
        dp     = build_keyword_patterns(DOMAINES_KEYWORDS)
        result = compute_joconde_scores(corpus, df_j, pp, dp)
        assert "claude" in result
        assert "gpt" in result

    def test_result_has_expected_keys(self):
        corpus = {"claude": "art impressionniste peinture"}
        df_j   = self.make_joconde_df()
        pp     = build_keyword_patterns(PERIODES_KEYWORDS)
        dp     = build_keyword_patterns(DOMAINES_KEYWORDS)
        result = compute_joconde_scores(corpus, df_j, pp, dp)
        keys   = result["claude"].keys()
        assert "joconde_score" in keys
        assert "joconde_couverture" in keys
        assert "joconde_periodes" in keys
        assert "joconde_domaines" in keys

    def test_score_is_float_in_range(self):
        corpus = {"claude": "peinture baroque romantisme impressionnisme"}
        df_j   = self.make_joconde_df()
        pp     = build_keyword_patterns(PERIODES_KEYWORDS)
        dp     = build_keyword_patterns(DOMAINES_KEYWORDS)
        result = compute_joconde_scores(corpus, df_j, pp, dp)
        score  = result["claude"]["joconde_score"]
        assert 0 <= score <= 100

    def test_periodes_distribution_sums_correctly(self):
        corpus = {"claude": "peinture baroque impressionnisme romantisme"}
        df_j   = self.make_joconde_df()
        pp     = build_keyword_patterns(PERIODES_KEYWORDS)
        dp     = build_keyword_patterns(DOMAINES_KEYWORDS)
        result = compute_joconde_scores(corpus, df_j, pp, dp)
        ia_vals = [v["ia"] for v in result["claude"]["joconde_periodes"].values()]
        assert abs(sum(ia_vals) - 100.0) < 1.0


# ---------------------------------------------------------------------------
# compute_basilic_scores
# ---------------------------------------------------------------------------

class TestComputeBasilicScores:

    def make_basilic_df(self):
        return pl.DataFrame({
            "Nom":             ["Louvre", "Opéra Bastille", "Bibliothèque nationale"],
            "Type_equipement": ["musée",  "opéra",          "bibliothèque"],
            "Domaine":         ["art",    "musique",         "littérature"],
            "Region":          ["Île-de-France", "Île-de-France", "Île-de-France"],
            "Département":     ["75", "75", "75"],
            "Commune":         ["Paris", "Paris", "Paris"],
        })

    def test_returns_all_models(self):
        corpus  = {"claude": "musée louvre paris peinture", "gpt": "théâtre opéra bordeaux"}
        df_b    = self.make_basilic_df()
        rp      = build_keyword_patterns(REGIONS_KEYWORDS)
        tp      = build_keyword_patterns(TYPES_KEYWORDS)
        result  = compute_basilic_scores(corpus, df_b, rp, tp)
        assert "claude" in result
        assert "gpt" in result

    def test_result_has_expected_keys(self):
        corpus = {"claude": "musée louvre paris"}
        df_b   = self.make_basilic_df()
        rp     = build_keyword_patterns(REGIONS_KEYWORDS)
        tp     = build_keyword_patterns(TYPES_KEYWORDS)
        result = compute_basilic_scores(corpus, df_b, rp, tp)
        keys   = result["claude"].keys()
        assert "basilic_score" in keys
        assert "basilic_couverture" in keys
        assert "basilic_regions" in keys
        assert "basilic_types" in keys

    def test_score_in_range(self):
        corpus = {"claude": "musée louvre paris théâtre opéra bibliothèque"}
        df_b   = self.make_basilic_df()
        rp     = build_keyword_patterns(REGIONS_KEYWORDS)
        tp     = build_keyword_patterns(TYPES_KEYWORDS)
        result = compute_basilic_scores(corpus, df_b, rp, tp)
        assert 0 <= result["claude"]["basilic_score"] <= 100

    def test_regions_keys_match_regions_fr(self):
        corpus = {"claude": "paris lyon toulouse"}
        df_b   = self.make_basilic_df()
        rp     = build_keyword_patterns(REGIONS_KEYWORDS)
        tp     = build_keyword_patterns(TYPES_KEYWORDS)
        result = compute_basilic_scores(corpus, df_b, rp, tp)
        for region in REGIONS_FR:
            assert region in result["claude"]["basilic_regions"]


# ---------------------------------------------------------------------------
# Constants sanity checks
# ---------------------------------------------------------------------------

class TestConstants:

    def test_periodes_joconde_covered_by_keywords(self):
        for p in PERIODES_JOCONDE:
            assert p in PERIODES_KEYWORDS
            assert p in PERIODES_KEYWORDS_REF

    def test_domaines_joconde_covered_by_keywords(self):
        for d in DOMAINES_JOCONDE:
            assert d in DOMAINES_KEYWORDS

    def test_regions_fr_covered_by_keywords(self):
        for r in REGIONS_FR:
            assert r in REGIONS_KEYWORDS

    def test_types_equipement_covered_by_keywords(self):
        for t in TYPES_EQUIPEMENT:
            assert t in TYPES_KEYWORDS
            assert t in TYPES_KEYWORDS_REF

    def test_no_empty_keyword_lists(self):
        for kw_dict in [PERIODES_KEYWORDS, DOMAINES_KEYWORDS, REGIONS_KEYWORDS, TYPES_KEYWORDS]:
            for cat, kws in kw_dict.items():
                assert len(kws) > 0, f"Liste vide pour {cat}"
