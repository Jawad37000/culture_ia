import streamlit as st
import polars as pl
from data.data_manager import (
    load_arena,
    parse_conv,
    get_feedback,
    get_arena_models,
    get_arena_categories,
    get_arena_versions,
    filter_arena,
)

st.set_page_config(page_title="IA Culturelles - Arena", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Syne:wght@600;700;800&display=swap');

[data-testid="stSidebarCollapseButton"] span { display: none; }
html, body, [class*="css"] { font-family: 'DM Mono', monospace; }
.block-container { padding-top: 0.8rem; padding-bottom: 0.8rem; max-width: 97%; }
[data-testid="stSidebar"] { background: #0A0C12; border-right: 1px solid #1E2130; }
[data-testid="stSidebar"] * { font-family: 'DM Mono', monospace; }

h1 { font-family: 'Syne', sans-serif !important; font-weight: 800 !important; letter-spacing: -0.03em; color: #F1F5F9 !important; margin-bottom: 4px !important; }
hr { margin: 0.3rem 0 0.8rem 0; border-color: #1E2130; }
.stSelectbox label, .stMultiSelect label { font-family: 'DM Mono', monospace !important; font-size: 0.68rem !important; color: #475569 !important; text-transform: uppercase; letter-spacing: 0.08em; }

.card { background: #0F1117; border: 1px solid #2A3050; border-radius: 8px; padding: 14px 16px; margin-bottom: 10px; }
.card-q { font-family: 'DM Mono', monospace; font-size: 0.75rem; color: #CBD5E1; margin-bottom: 8px; line-height: 1.5; }
.card-meta { font-family: 'DM Mono', monospace; font-size: 0.62rem; color: #475569; }
.tag-win { background: rgba(52,211,153,0.12); color: #34D399; border: 1px solid rgba(52,211,153,0.25); padding: 1px 8px; border-radius: 3px; font-size: 0.62em; display: inline-block; }
.tag-b   { background: rgba(96,165,250,0.12);  color: #60A5FA; border: 1px solid rgba(96,165,250,0.25);  padding: 1px 8px; border-radius: 3px; font-size: 0.62em; display: inline-block; }
.tag-eq  { background: rgba(251,191,36,0.12);  color: #FBBF24; border: 1px solid rgba(251,191,36,0.25);  padding: 1px 8px; border-radius: 3px; font-size: 0.62em; display: inline-block; }

.winner-a { background: rgba(52,211,153,0.12); color: #34D399; border: 1px solid rgba(52,211,153,0.25); padding: 4px 12px; border-radius: 4px; font-size: 0.72em; font-family: 'DM Mono', monospace; display: inline-block; }
.winner-b { background: rgba(96,165,250,0.12); color: #60A5FA; border: 1px solid rgba(96,165,250,0.25); padding: 4px 12px; border-radius: 4px; font-size: 0.72em; font-family: 'DM Mono', monospace; display: inline-block; }
.winner-eq { background: rgba(251,191,36,0.12); color: #FBBF24; border: 1px solid rgba(251,191,36,0.25); padding: 4px 12px; border-radius: 4px; font-size: 0.72em; font-family: 'DM Mono', monospace; display: inline-block; }

.hdr-a { background: rgba(52,211,153,0.06); border: 1px solid rgba(52,211,153,0.15); border-radius: 8px; padding: 12px 16px; margin-bottom: 14px; }
.hdr-b { background: rgba(96,165,250,0.06); border: 1px solid rgba(96,165,250,0.15); border-radius: 8px; padding: 12px 16px; margin-bottom: 14px; }
.nm-a { font-family: 'Syne', sans-serif; font-size: 1.2rem; font-weight: 700; color: #34D399; }
.nm-b { font-family: 'Syne', sans-serif; font-size: 1.2rem; font-weight: 700; color: #60A5FA; }
.ver { font-family: 'DM Mono', monospace; font-size: 0.60rem; color: #475569; margin-top: 2px; }

.msg-u-lbl { font-size: 0.58rem; color: #475569; text-transform: uppercase; letter-spacing: 0.1em; text-align: right; margin-bottom: 3px; }
.msg-u { background: #1E2130; border-radius: 12px 12px 2px 12px; padding: 10px 14px; font-size: 0.78rem; color: #94A3B8; line-height: 1.6; margin-bottom: 8px; }
.msg-ai-lbl { font-size: 0.58rem; color: #475569; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 3px; }

.fb-g { background: rgba(52,211,153,0.08); color: #34D399; border: 1px solid rgba(52,211,153,0.2); padding: 2px 8px; border-radius: 4px; font-size: 0.65em; display: inline-block; margin: 2px; }
.fb-r { background: rgba(248,113,113,0.08); color: #F87171; border: 1px solid rgba(248,113,113,0.2); padding: 2px 8px; border-radius: 4px; font-size: 0.65em; display: inline-block; margin: 2px; }
.cmt { background: #0A0C12; border: 1px solid #2A3050; border-radius: 6px; padding: 10px 14px; font-size: 0.72rem; color: #94A3B8; font-style: italic; margin-top: 8px; line-height: 1.6; }
.slabel { font-family: 'DM Mono', monospace; font-size: 0.60rem; color: #475569; text-transform: uppercase; letter-spacing: 0.12em; margin-bottom: 8px; }
.conv-count { font-family: 'DM Mono', monospace; font-size: 0.62rem; color: #475569; margin-bottom: 12px; }
.prompt-box { background: #1E2130; border-radius: 8px; padding: 12px 16px; font-size: 0.82rem; color: #94A3B8; line-height: 1.6; margin-bottom: 4px; }
.ma-col { color: #34D399; font-family: 'DM Mono', monospace; font-size: 0.62rem; }
.mb-col { color: #60A5FA; font-family: 'DM Mono', monospace; font-size: 0.62rem; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Chargement des données
# ---------------------------------------------------------------------------

df = load_arena()
if df is None:
    st.error("arena.parquet introuvable — relance data_cleaning.py.")
    st.stop()

all_models = get_arena_models(df)
all_cats   = get_arena_categories(df)

# ---------------------------------------------------------------------------
# Sidebar — filtres
# ---------------------------------------------------------------------------

if "sel_conv" not in st.session_state:
    st.session_state.sel_conv = None

with st.sidebar:

    sel_m1 = st.selectbox("Modèle 1", ["Tous"] + all_models, key="m1")
    sel_v1 = st.selectbox("Version 1", get_arena_versions(df, sel_m1), key="v1")

    sel_m2 = st.selectbox("Modèle 2", ["Tous"] + all_models, key="m2")
    sel_v2 = st.selectbox("Version 2", get_arena_versions(df, sel_m2), key="v2")

    sel_cats   = st.multiselect("Catégorie", all_cats, placeholder="Toutes")
    sel_winner = st.selectbox("Résultat", ["Tous", "M1 gagne", "M2 gagne", "Égalité"])
    sel_turns  = st.selectbox("Longueur", ["Toutes", "1 tour", "2–3 tours", "4+ tours"])

# ---------------------------------------------------------------------------
# Application des filtres
# ---------------------------------------------------------------------------

filt = filter_arena(df, sel_m1, sel_m2, sel_v1, sel_v2, sel_cats, sel_winner, sel_turns)

# Réinitialise la conversation sélectionnée si elle n'est plus dans les résultats filtrés
if st.session_state.sel_conv is not None:
    cur_ids = filt.select("arena_id").to_series().to_list()
    if st.session_state.sel_conv not in cur_ids:
        st.session_state.sel_conv = None

# ---------------------------------------------------------------------------
# Vue liste
# ---------------------------------------------------------------------------

if st.session_state.sel_conv is None:
    st.title("Arena")
    st.markdown(
        '<div style="font-family:\'DM Mono\',monospace;font-size:0.68rem;color:#475569;margin-bottom:2px;">'
        'EXPLORATEUR DE CONVERSATIONS · Votes Compar:IA</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown(
        f'<div class="conv-count">{filt.height} conversations · affichage des 200 premières</div>',
        unsafe_allow_html=True,
    )

    for row in filt.head(200).to_dicts():
        aid = row["arena_id"]
        q   = str(row.get("opening_msg") or "").strip() or "—"
        ma  = row.get("base_model_a", "?")
        mb  = row.get("base_model_b", "?")
        va  = row.get("version_a", "") or ""
        vb  = row.get("version_b", "") or ""
        t   = row.get("conv_turns", 1)
        cat = row.get("selected_category") or ""
        eq  = row.get("both_equal", False)
        w   = row.get("chosen_base_model", "")
        ts  = str(row.get("timestamp") or "")[:10]

        if eq:
            verdict_tag = '<span class="tag-eq">⚖ Égalité</span>'
        elif w == ma:
            verdict_tag = f'<span class="tag-win">🏆 {ma}</span>'
        elif w == mb:
            verdict_tag = f'<span class="tag-b">🏆 {mb}</span>'
        else:
            verdict_tag = ""

        ma_str = ma + (f" · {va}" if va else "")
        mb_str = mb + (f" · {vb}" if vb else "")
        meta   = f'<span class="ma-col">{ma_str}</span> <span style="color:#2A3050">vs</span> <span class="mb-col">{mb_str}</span>'
        meta  += f' &nbsp;·&nbsp; {t} tour{"s" if t > 1 else ""}'
        if cat: meta += f' &nbsp;·&nbsp; {cat}'
        if ts:  meta += f' &nbsp;·&nbsp; {ts}'
        meta  += f' &nbsp;&nbsp;{verdict_tag}'

        st.markdown(f"""
        <div class="card">
            <div class="card-q">{q[:130]}{"…" if len(q) > 130 else ""}</div>
            <div class="card-meta">{meta}</div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Voir la conversation →", key=f"b_{aid}"):
            st.session_state.sel_conv = aid
            st.rerun()

# ---------------------------------------------------------------------------
# Vue détail d'une conversation
# ---------------------------------------------------------------------------

else:
    match = filt.filter(pl.col("arena_id") == st.session_state.sel_conv)
    if match.is_empty():
        st.session_state.sel_conv = None
        st.rerun()

    row      = match.to_dicts()[0]
    ma       = row.get("base_model_a", "?")
    mb       = row.get("base_model_b", "?")
    va       = row.get("version_a", "") or ""
    vb       = row.get("version_b", "") or ""
    turns    = row.get("conv_turns", 1)
    cat      = row.get("selected_category") or "—"
    eq       = row.get("both_equal", False)
    w        = row.get("chosen_base_model", "")
    ts       = str(row.get("timestamp") or "")[:10]
    open_msg = str(row.get("opening_msg") or "").strip()
    conv_a   = parse_conv(row.get("conversation_a"))
    conv_b   = parse_conv(row.get("conversation_b"))
    tags_a, cmt_a = get_feedback(row, "a")
    tags_b, cmt_b = get_feedback(row, "b")

    if eq:
        verdict = '<span class="winner-eq">⚖️ Égalité</span>'
    elif w == ma:
        verdict = f'<span class="winner-a">🏆 {ma} gagne</span>'
    elif w == mb:
        verdict = f'<span class="winner-b">🏆 {mb} gagne</span>'
    else:
        verdict = '<span class="winner-eq">— Sans verdict</span>'

    st.title(f"🏟️ {ma} vs {mb}")
    st.markdown(
        f'<div style="font-family:\'DM Mono\',monospace;font-size:0.68rem;color:#475569;margin-bottom:8px;">'
        f'{cat} &nbsp;·&nbsp; {turns} tour{"s" if turns > 1 else ""} &nbsp;·&nbsp; {ts}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(verdict, unsafe_allow_html=True)

    if open_msg:
        st.markdown("---")
        st.markdown('<div class="slabel">Prompt</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="prompt-box">{open_msg}</div>', unsafe_allow_html=True)

    st.markdown("---")

    col_a, col_b = st.columns(2)
    user_msgs = [m for m in conv_a if m["role"] == "user"]
    ia_msgs_a = [m for m in conv_a if m["role"] == "assistant"]
    ia_msgs_b = [m for m in conv_b if m["role"] == "assistant"]
    wi_a = " 🏆" if (not eq and w == ma) else (" ⚖️" if eq else "")
    wi_b = " 🏆" if (not eq and w == mb) else (" ⚖️" if eq else "")

    with col_a:
        st.markdown(f'<div class="hdr-a"><div class="nm-a">{ma}{wi_a}</div><div class="ver">{va}</div></div>', unsafe_allow_html=True)
        for i, (u, r) in enumerate(zip(user_msgs, ia_msgs_a)):
            if i > 0:
                st.markdown(f'<div class="msg-u-lbl">Utilisateur — tour {i+1}</div><div class="msg-u">{u["content"]}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="msg-ai-lbl">{ma}</div>', unsafe_allow_html=True)
            st.markdown(r["content"])
        if tags_a or cmt_a:
            st.markdown('<div class="slabel" style="margin-top:14px;">Retours utilisateur</div>', unsafe_allow_html=True)
            st.markdown("".join(f'<span class="fb-{t}">{txt}</span>' for t, txt in tags_a), unsafe_allow_html=True)
            if cmt_a:
                st.markdown(f'<div class="cmt">{cmt_a}</div>', unsafe_allow_html=True)

    with col_b:
        st.markdown(f'<div class="hdr-b"><div class="nm-b">{mb}{wi_b}</div><div class="ver">{vb}</div></div>', unsafe_allow_html=True)
        for i, (u, r) in enumerate(zip(user_msgs, ia_msgs_b)):
            if i > 0:
                st.markdown(f'<div class="msg-u-lbl">Utilisateur — tour {i+1}</div><div class="msg-u">{u["content"]}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="msg-ai-lbl">{mb}</div>', unsafe_allow_html=True)
            st.markdown(r["content"])
        if tags_b or cmt_b:
            st.markdown('<div class="slabel" style="margin-top:14px;">Retours utilisateur</div>', unsafe_allow_html=True)
            st.markdown("".join(f'<span class="fb-{t}">{txt}</span>' for t, txt in tags_b), unsafe_allow_html=True)
            if cmt_b:
                st.markdown(f'<div class="cmt">{cmt_b}</div>', unsafe_allow_html=True)

    st.markdown("---")
    if st.button("← Retour aux conversations"):
        st.session_state.sel_conv = None
        st.rerun()