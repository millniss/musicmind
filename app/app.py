import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
RADAR_FEATURES = ["danceability", "energy", "acousticness", "instrumentalness", "valence", "speechiness"]
FEATURE_LABELS_RU = {
    "danceability": "танцевальность",
    "energy": "энергичность",
    "acousticness": "акустичность",
    "instrumentalness": "инструментальность",
    "valence": "позитивность",
    "speechiness": "речитативность",
}


@st.cache_data
def load_data():
    genre_profile = pd.read_csv(DATA_DIR / "genre_profile.csv", index_col="playlist_genre")
    archetype_profile = pd.read_csv(DATA_DIR / "archetype_audio_profile.csv", index_col="archetype")
    with open(DATA_DIR / "genre_archetypes.json") as f:
        genre_archetypes = json.load(f)
    with open(DATA_DIR / "archetype_descriptions.json") as f:
        archetype_descriptions = json.load(f)
    with open(DATA_DIR / "archetype_opinion_summary.json") as f:
        opinion_summary = json.load(f)
    return genre_profile, archetype_profile, genre_archetypes, archetype_descriptions, opinion_summary


def nearest_archetype(user_vector, archetype_profile):
    diffs = archetype_profile[RADAR_FEATURES].values - user_vector.values
    distances = np.linalg.norm(diffs, axis=1)
    order = np.argsort(distances)
    ranked = archetype_profile.index[order].tolist()
    ranked_distances = distances[order]
    return ranked, ranked_distances


def radar_chart(user_vector, archetype_vector, archetype_name):
    categories = [FEATURE_LABELS_RU[f] for f in RADAR_FEATURES]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=user_vector.tolist() + user_vector.tolist()[:1],
        theta=categories + categories[:1],
        fill="toself",
        name="Твой профиль",
    ))
    fig.add_trace(go.Scatterpolar(
        r=archetype_vector.tolist() + archetype_vector.tolist()[:1],
        theta=categories + categories[:1],
        fill="toself",
        name=f"Архетип: {archetype_name}",
        opacity=0.6,
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=True,
        margin=dict(t=30, b=30),
    )
    return fig


st.set_page_config(page_title="MusicMind", page_icon="🎧", layout="centered")

st.title("🎧 MusicMind")
st.caption("Что твои музыкальные предпочтения говорят о твоём звуковом архетипе — и как об этом пишут критики")

with st.expander("О проекте и его ограничениях", expanded=False):
    st.markdown(
        """
        Это **развлекательно-исследовательский** проект, вдохновлённый академической моделью музыкальных
        предпочтений **MUSIC model** (Rentfrow & Gosling, 2003/2011). Архетипы получены кластеризацией
        реальных звуковых характеристик треков (Spotify) и сопоставлены с текстами музыкальной критики
        (Pitchfork). Это **не диагностика личности** — модель показывает статистические паттерны в данных,
        а не индивидуальный психологический профиль конкретного человека.

        Ограничение данных: в исходном датасете нет джаза/классики/world music, поэтому архетип
        *Sophisticated* — наименее однозначный (подробности в ноутбуках проекта).
        """
    )

genre_profile, archetype_profile, genre_archetypes, archetype_descriptions, opinion_summary = load_data()

genres = st.multiselect(
    "Выбери свои любимые жанры (1-4):",
    options=sorted(genre_profile.index.tolist()),
    default=["rock"],
    max_selections=4,
)

if not genres:
    st.info("Выбери хотя бы один жанр, чтобы увидеть свой звуковой портрет.")
    st.stop()

user_vector = genre_profile.loc[genres, RADAR_FEATURES].mean()
ranked_archetypes, ranked_distances = nearest_archetype(user_vector, archetype_profile)

# Основной источник архетипа — маппинг из ноутбука 02 (большинство поджанров жанра), а не
# пересчёт по усреднённому звуковому профилю: для неоднородных жанров (например, rap, чьи поджанры
# реально попадают в 3 разных кластера) усреднение "смазывает" сигнал и может увести к другому
# архетипу, чем документированный в ноутбуках. При нескольких выбранных жанрах берём тот архетип,
# который побеждает по большинству среди genre_archetypes.json; при равенстве голосов — ближайший
# по звуковому расстоянию (ranked_archetypes).
votes = [genre_archetypes[g] for g in genres]
vote_counts = pd.Series(votes).value_counts()
top_votes = vote_counts[vote_counts == vote_counts.max()].index.tolist()
if len(top_votes) == 1:
    best_archetype = top_votes[0]
else:
    best_archetype = next(a for a in ranked_archetypes if a in top_votes)

st.subheader(f"Твой архетип: {best_archetype}")
st.write(archetype_descriptions[best_archetype])

st.plotly_chart(
    radar_chart(user_vector, archetype_profile.loc[best_archetype, RADAR_FEATURES], best_archetype),
    width="stretch",
)

with st.expander("Показать рейтинг всех архетипов по близости"):
    match_table = pd.DataFrame({
        "архетип": ranked_archetypes,
        "расстояние (меньше = ближе)": ranked_distances.round(3),
    })
    st.dataframe(match_table, hide_index=True, width="stretch")

st.markdown("---")
st.subheader("Как об этом пишут критики")

opinion = opinion_summary.get(best_archetype)
if opinion:
    col1, col2 = st.columns(2)
    col1.metric("Средняя оценка Pitchfork", f"{opinion['avg_score']} / 10")
    sentiment_label = "позитивный" if opinion["avg_sentiment"] > 0.15 else "нейтрально-тёплый"
    col2.metric("Тон рецензий", sentiment_label, delta=f"{opinion['avg_sentiment']:.3f}")

    st.write(f"На основе {opinion['review_count']} рецензий Pitchfork на музыку этого архетипа.")
    st.write("Слова, которыми критики чаще всего описывают именно этот архетип:")
    st.write(" ".join(f"`{w}`" for w in opinion["top_words"]))
else:
    st.write("Для этого архетипа пока нет данных по рецензиям критиков.")

st.markdown("---")
st.caption(
    "Данные: Spotify Songs (TidyTuesday) и Pitchfork Reviews (nolanbconaway/pitchfork-data). "
    "Психологическая модель: MUSIC model (Rentfrow & Gosling). Проект сделан в исследовательских/учебных целях."
)
