# MusicMind — "Что твоя музыка говорит о тебе"

Портфолио-проект на стыке музыки, мнений (критика/отзывы) и психологии.
Гипотеза, которую исследуем: музыкальные предпочтения (жанр, звуковые характеристики трека) связаны
с психологическими чертами и языком, которым люди/критики описывают музыку.
Опираемся на реальную психологическую модель — MUSIC model (Rentfrow & Gosling, 2003/2011,
"The structure of musical preferences") — 5 факторов: Mellow, Unpretentious, Sophisticated, Intense, Contemporary.

Не медицинский/клинический инструмент — в README и в демо явно пишем "развлекательно-исследовательский проект,
вдохновлён академическим исследованием", чтобы не выглядело как псевдонаучная диагностика личности.

## Итоговый результат
1. Jupyter-ноутбук с полным анализом (EDA → кластеризация → NLP по отзывам/лирике → выводы).
2. Streamlit-демо: пользователь выбирает жанры/артистов → получает:
   - "звуковой портрет" (радар-чарт по audio features),
   - психологический архетип по MUSIC model,
   - сентимент/тональность того, как критики/слушатели пишут об этом жанре.
3. README с методологией, ссылкой на источник психологической модели, скриншотами.

---

## Данные (без Kaggle, скачано напрямую с GitHub)

| Датасет | Источник | Файл | Зачем |
|---|---|---|---|
| Spotify Songs (TidyTuesday, ~32.8k треков) | `github.com/rfordatascience/tidytuesday` (2020-01-21) | `data/raw/spotify_songs.csv` | звуковой профиль жанров: valence, energy, danceability, acousticness, tempo, `playlist_genre`/`playlist_subgenre` |
| Pitchfork Reviews (~18.4k рецензий) | `github.com/nolanbconaway/pitchfork-data` | `data/raw/pitchfork.db` (SQLite: таблицы `reviews`, `content`, `genres`) | "мнения" — тексты критиков (`content`) + оценки (`reviews.score`) по жанрам (`genres.genre`) |

Оба уже скачаны в `data/raw/`. Pitchfork — SQLite, читается через `pd.read_sql`.

---

## День 1 — Setup + EDA звуковых характеристик

**Окружение:**
```bash
cd /Users/elizabethmills/Documents/musicmind
python3 -m venv venv && source venv/bin/activate
pip install pandas numpy matplotlib seaborn scikit-learn nltk textblob wordcloud streamlit plotly kaggle jupyter
```

**Ноутбук `notebooks/01_eda_audio_features.ipynb`:**
1. Загрузить `data/raw/spotify_songs.csv`, посмотреть на структуру, пропуски, дубликаты треков.
2. Оставить ключевые признаки: `valence, energy, danceability, acousticness, instrumentalness, tempo, loudness, speechiness, playlist_genre` (жанров всего 6 крупных: pop, rap, rock, latin, r&b, edm — плюс `playlist_subgenre` для более тонкой разбивки).
3. Агрегировать по жанру (`groupby('genre').mean()`), построить:
   - heatmap корреляций признаков;
   - barplot среднего valence/energy по топ-15 жанрам;
   - boxplot распределения tempo по жанрам.
4. Зафиксировать наблюдения текстом в ноутбуке (2-3 инсайта, например "electronic/dance — высокий energy+tempo, acoustic/folk — высокий acousticness+низкий energy").

Выход дня: чистый датафрейм `df_genre_profile` (жанр → усреднённые признаки), сохранить в `data/processed/genre_profile.csv`.

---

## День 2 — Кластеризация в психологические архетипы (MUSIC model)

**Ноутбук `notebooks/02_clustering_archetypes.ipynb`:**
1. Стандартизировать признаки (`StandardScaler`).
2. Снизить размерность через PCA до 2D для визуализации.
3. K-Means (k=5, по числу факторов MUSIC model) на признаках жанровых профилей.
4. Для каждого кластера вручную (по средним значениям признаков) присвоить лейбл из MUSIC model:
   - **Mellow** — низкий energy, высокий acousticness/valence (folk, singer-songwriter, jazz-ballads)
   - **Unpretentious** — высокий danceability, средний energy (country, pop, folk)
   - **Sophisticated** — высокая instrumentalness, разнообразный tempo (classical, jazz, world)
   - **Intense** — высокий energy+loudness, низкий valence (metal, punk, hard rock)
   - **Contemporary** — высокий speechiness+danceability, современный saund (hip-hop, electronic, R&B)
   *(это упрощённое сопоставление кластеров с академическими лейблами — явно описать в README как авторскую интерпретацию на основе паттернов в данных, а не точное воспроизведение оригинального исследования)*
5. Визуализация: scatter PCA с цветом по архетипу + подписанные жанры; радар-чарт (plotly) для каждого архетипа по 5-6 признакам.

Выход дня: словарь `genre_to_archetype`, сохранить в `data/processed/genre_archetypes.json`.

---

## День 3 — Мнения критиков (NLP на Pitchfork reviews)

**Ноутбук `notebooks/03_opinions_nlp.ipynb`:**
1. Загрузить `data/raw/pitchfork.db` через `sqlite3`/`pd.read_sql` (таблицы `reviews` + `content` + `genres`, джойн по `reviewid`), смёрджить жанр с архетипом из дня 2 (важно: жанры в Pitchfork — свои ярлыки типа "rock", "electronic", "rap", "folk/country" — понадобится маппинг на `playlist_genre`/`playlist_subgenre` из Spotify-датасета).
2. Быстрый сентимент через `TextBlob` или `VADER` (без обучения своей модели — экономим время) на текстах рецензий.
3. Сравнить: коррелирует ли `score` (оценка критика) с длиной текста, сентиментом, конкретными словами (TF-IDF top terms по высоко- и низкооценённым рецензиям).
4. Wordcloud "какими словами критики хвалят Intense-архетип" vs "Mellow-архетип" — наглядная и красивая часть для портфолио.
5. Собрать короткие "цитаты-заглушки" (типичные фразы/паттерны) по архетипу для демо (не выдуманные, а реально частые biграммы из данных).

Выход дня: `data/processed/archetype_opinion_summary.json` — для каждого архетипа: средний score, топ-слова, пример сентимента.

*(Стретч, если останется время: эмоции в лирике на Genius-датасете — TF-IDF + LogisticRegression на emotion-labeled текстах, применить к текстам песен внутри архетипов.)*

---

## День 4 — Streamlit-демо

**`app/app.py`:**
```python
import streamlit as st
import pandas as pd
import json
import plotly.graph_objects as go

st.set_page_config(page_title="MusicMind", page_icon="🎧")
st.title("🎧 MusicMind — что твоя музыка говорит о тебе")
st.caption("Развлекательно-исследовательский проект, вдохновлён MUSIC model (Rentfrow & Gosling)")

genre_profile = pd.read_csv("data/processed/genre_profile.csv")
archetypes = json.load(open("data/processed/genre_archetypes.json"))
opinions = json.load(open("data/processed/archetype_opinion_summary.json"))

genres = st.multiselect("Выбери 3-5 любимых жанров:", genre_profile['genre'].unique())

if genres:
    # 1. усреднённый звуковой профиль по выбранным жанрам -> радар-чарт
    # 2. определить доминирующий архетип (мода среди genres -> archetype)
    # 3. вывести карточку архетипа с описанием + средний score критиков + топ-слова
    # 4. вывести небольшой нарратив-шаблон, собранный из данных, не из LLM-выдумки
    ...
```
Ключевые UI-блоки:
- Radar chart звуковых характеристик (plotly `Scatterpolar`).
- Карточка архетипа: название, 2-3 предложения описания, ссылка на источник модели.
- Блок "как об этом пишут критики": средний score + wordcloud/топ-слова + пример сентимента.
- Дисклеймер внизу страницы про развлекательный характер.

Запуск:
```bash
cd /Users/elizabethmills/Documents/musicmind
streamlit run app/app.py
```

---

## День 5 — Полировка и публикация (опционально, но сильно поднимает ценность для портфолио)

1. `README.md`:
   - Проблема/вопрос исследования, источник психологической модели (ссылка на статью), датасеты, методология по шагам, ключевые находки, скриншоты демо, дисклеймер об ограничениях (маленькая, не строго научная выборка; авторское сопоставление кластеров с архетипами).
2. Почистить ноутбуки (`Restart & Run All`, убрать мусорные ячейки).
3. Залить на GitHub, задеплоить демо на Streamlit Community Cloud (бесплатно, просто подключить репозиторий).
4. Добавить в резюме/LinkedIn ссылку на живое демо + репозиторий.

---

## Структура репозитория
```
musicmind/
├── README.md
├── PLAN.md
├── requirements.txt
├── data/
│   ├── raw/            # скачанные датасеты (в .gitignore, тяжёлые файлы)
│   └── processed/      # genre_profile.csv, genre_archetypes.json, archetype_opinion_summary.json
├── notebooks/
│   ├── 01_eda_audio_features.ipynb
│   ├── 02_clustering_archetypes.ipynb
│   └── 03_opinions_nlp.ipynb
└── app/
    └── app.py
```

## Риски / на что обратить внимание
- **Не переигрывать с "предсказанием личности"** — держать тон "паттерны в данных / вдохновлено исследованием", а не "мы точно знаем твой характер". Это и этичнее, и лучше воспримется на собеседовании (покажет critical thinking).
- Kaggle датасеты требуют аккаунт + API-токен для `kaggle datasets download` — если не хочется настраивать, можно скачать вручную через браузер и положить в `data/raw/`.
- Pitchfork-датасет на Kaggle обычно лежит в SQLite-формате — понадобится `sqlite3`/`pandas.read_sql`.
