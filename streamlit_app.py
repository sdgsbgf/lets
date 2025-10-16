"""Streamlit web app for the KIS library recommendation system."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

from recommender.als import ALSRecommender
from recommender.content import ContentRecommender
from recommender.grade import books_for_grade, grade_popularity

DATA_DIR = Path(__file__).resolve().parent / "data"
BOOKS_PATH = DATA_DIR / "books.csv"
HISTORY_PATH = DATA_DIR / "borrowing_history.csv"
ADMIN_PASSWORD = "kis-admin"


st.set_page_config(
    page_title="KIS Library 추천 시스템",
    page_icon="📚",
    layout="wide",
)

WARM_STYLE = """
    <style>
    body { background-color: #fffaf3; }
    .main > div { padding-top: 1rem; }
    .recommendation-card {
        background: linear-gradient(135deg, #ffe8d6 0%, #fffaf3 100%);
        border-radius: 16px;
        padding: 1.2rem;
        margin-bottom: 1rem;
        box-shadow: 0 8px 16px rgba(255, 170, 120, 0.2);
    }
    .recommendation-card h4 {
        margin-bottom: 0.4rem;
        color: #7f5539;
    }
    .recommendation-card p {
        color: #5f4332;
        margin-bottom: 0.2rem;
    }
    .section-title {
        font-size: 1.2rem;
        font-weight: 700;
        color: #7f5539;
        margin-top: 1.5rem;
    }
    </style>
"""

st.markdown(WARM_STYLE, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_books(path: Path = BOOKS_PATH) -> pd.DataFrame:
    books = pd.read_csv(path)
    for col in ["grade_min", "grade_max"]:
        if col in books.columns:
            books[col] = books[col].fillna(1).astype(int)
    books['book_id'] = books['book_id'].astype(str)
    return books


@st.cache_data(show_spinner=False)
def load_history(path: Path = HISTORY_PATH) -> pd.DataFrame:
    history = pd.read_csv(path)
    history['grade'] = history['grade'].astype(int)
    history['borrow_count'] = history.get('borrow_count', 1).fillna(1).astype(int)
    history['book_id'] = history['book_id'].astype(str)
    return history


@st.cache_resource(show_spinner=False)
def build_models(books: pd.DataFrame, history: pd.DataFrame) -> Dict[str, object]:
    interactions = [
        (row.email, row.book_id, float(row.borrow_count))
        for row in history.itertuples()
    ]
    als_model = ALSRecommender()
    als_model.fit(interactions)

    content_model = ContentRecommender(books)

    grade_rankings = grade_popularity(history, books)

    return {
        "als": als_model,
        "content": content_model,
        "grade_rankings": grade_rankings,
    }


def refresh_caches() -> None:
    load_books.clear()
    load_history.clear()
    build_models.clear()


def get_grade_recommendations(
    grade: int,
    grade_rankings: Dict[int, pd.DataFrame],
    books: pd.DataFrame,
    exclude: Optional[List[str]] = None,
    limit: int = 5,
) -> pd.DataFrame:
    exclude = exclude or []
    ranking = grade_rankings.get(grade)
    if ranking is None or ranking.empty:
        candidates = books_for_grade(books, grade)
        if candidates.empty:
            return pd.DataFrame()
        counts = (
            load_history()
            .groupby('book_id')['borrow_count']
            .sum()
            .reindex(candidates['book_id'])
            .fillna(0)
            .reset_index(name='borrow_count')
        )
        ranking = candidates.merge(counts, on='book_id', how='left').sort_values(
            'borrow_count', ascending=False
        )
        ranking['grade'] = grade
    filtered = ranking[~ranking['book_id'].isin(exclude)].head(limit)
    return filtered


def explain_grade_recommendation(row: pd.Series) -> str:
    if pd.notna(row.get('borrow_count')) and row['borrow_count'] > 0:
        return f"{int(row['grade'])}학년 학생들이 {int(row['borrow_count'])}번 이상 대출했어요."
    return "해당 학년에 어울리는 도서로 추천드려요."


def build_collaborative_recommendations(
    email: str,
    grade: int,
    models: Dict[str, object],
    books: pd.DataFrame,
    limit: int = 5,
) -> List[Dict[str, object]]:
    als_model: ALSRecommender = models['als']
    known_items = als_model.known_items(email)
    if not known_items:
        return []
    books_by_id = books.set_index('book_id')
    ranking = als_model.predict_for_user(email, top_n=limit * 2, exclude_items=known_items)
    recommendations: List[Dict[str, object]] = []
    for book_id, score in ranking[:limit]:
        if book_id not in books_by_id.index:
            continue
        book_row = books_by_id.loc[book_id]
        similar = als_model.most_similar_user_item(book_id, known_items)
        if similar:
            similar_book_id, similar_score = similar
            reason = (
                f"{grade}학년의 다른 학생들과 비슷한 취향이에요. "
                f"특히 '{books_by_id.loc[similar_book_id]['title']}'를 즐겼던 학생들과 닮았어요."
            )
        else:
            reason = "비슷한 취향의 학생들이 함께 읽은 책이에요."
        recommendations.append(
            {
                "book": book_row,
                "score": score,
                "reason": reason,
            }
        )
    return recommendations


def build_content_recommendations(
    email: str,
    grade: int,
    models: Dict[str, object],
    books: pd.DataFrame,
    limit: int = 5,
) -> List[Dict[str, object]]:
    als_model: ALSRecommender = models['als']
    content_model: ContentRecommender = models['content']
    known_items = als_model.known_items(email)
    if not known_items:
        return []
    books_by_id = books.set_index('book_id')
    ranking = content_model.recommend(known_items, grade=grade, exclude=known_items, top_n=limit * 2)
    results: List[Dict[str, object]] = []
    for book_id, score, similar in ranking[:limit]:
        if book_id not in books_by_id.index:
            continue
        book_row = books_by_id.loc[book_id]
        if similar and similar in books_by_id.index:
            similar_title = books_by_id.loc[similar]['title']
            reason = f"'{similar_title}'와(과) 비슷한 주제와 분위기의 책이에요."
        else:
            reason = "관심 있는 주제와 비슷한 내용을 가진 책이에요."
        results.append({"book": book_row, "score": score, "reason": reason})
    return results


def display_recommendations(title: str, recommendations: List[Dict[str, object]]) -> None:
    if not recommendations:
        st.info(f"{title} 추천을 준비 중이에요. 더 많은 대출 기록이 쌓이면 정확도가 높아져요!")
        return
    st.markdown(f"<div class='section-title'>{title}</div>", unsafe_allow_html=True)
    for rec in recommendations:
        book = rec['book']
        with st.container():
            st.markdown("<div class='recommendation-card'>", unsafe_allow_html=True)
            st.markdown(f"<h4>{book['title']}</h4>", unsafe_allow_html=True)
            st.markdown(f"<p><strong>저자</strong> {book['author']}</p>", unsafe_allow_html=True)
            st.markdown(f"<p><strong>장르</strong> {book['genre']}</p>", unsafe_allow_html=True)
            st.markdown(f"<p>{book['description']}</p>", unsafe_allow_html=True)
            st.markdown(f"<p><em>{rec['reason']}</em></p>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def get_students(history: pd.DataFrame) -> pd.DataFrame:
    return history[['email', 'grade']].drop_duplicates().reset_index(drop=True)


def student_mode() -> None:
    books = load_books()
    history = load_history()
    models = build_models(books, history)

    st.subheader("학생 로그인")
    students = get_students(history)
    email = st.selectbox("학교 이메일을 선택하세요", options=students['email'])
    grade = int(st.selectbox("학년을 선택하세요", options=sorted(students['grade'].unique())))

    if st.button("추천 받기", type="primary"):
        known_items = models['als'].known_items(email)
        if not known_items:
            st.warning("대출 기록이 아직 없어요. 관심 있는 책을 먼저 빌려보세요!")
        else:
            grade_recs_df = get_grade_recommendations(
                grade,
                models['grade_rankings'],
                books,
                exclude=known_items,
            )
            grade_recommendations = [
                {
                    "book": row,
                    "score": np.nan,
                    "reason": explain_grade_recommendation(row),
                }
                for _, row in grade_recs_df.iterrows()
            ]
            collaborative_recommendations = build_collaborative_recommendations(
                email, grade, models, books
            )
            content_recommendations = build_content_recommendations(email, grade, models, books)

            st.success("추천이 준비되었어요!")
            display_recommendations("학년별 인기 도서", grade_recommendations)
            display_recommendations("비슷한 학생들이 좋아한 도서", collaborative_recommendations)
            display_recommendations("관심사 기반 도서", content_recommendations)

            history_rows = history[history['email'] == email].merge(
                books, on='book_id', how='left'
            )
            with st.expander("내가 대출한 도서 보기"):
                st.table(
                    history_rows[['title', 'author', 'genre', 'borrow_count']]
                    .rename(columns={'title': '도서명', 'author': '저자', 'genre': '장르', 'borrow_count': '대출 횟수'})
                )


def admin_mode() -> None:
    books = load_books()
    history = load_history()

    st.subheader("관리자 모드")
    password = st.text_input("관리자 비밀번호", type="password")
    if password != ADMIN_PASSWORD:
        st.info("비밀번호를 입력하면 도서관 관리 기능을 사용할 수 있어요.")
        return

    st.success("관리자 인증이 완료되었습니다.")

    st.markdown("### 도서 추가")
    with st.form("add-book"):
        cols = st.columns(2)
        with cols[0]:
            book_id = st.text_input("도서 ID", placeholder="예: B100")
            title = st.text_input("도서명")
            author = st.text_input("저자")
            genre = st.text_input("장르")
        with cols[1]:
            grade_min = st.number_input("최소 학년", min_value=1, max_value=9, value=1)
            grade_max = st.number_input("최대 학년", min_value=1, max_value=9, value=6)
        description = st.text_area("간단한 소개")
        submitted = st.form_submit_button("도서 추가")
        if submitted:
            if not book_id or not title:
                st.error("도서 ID와 도서명을 입력해주세요.")
            elif book_id in books['book_id'].values:
                st.error("이미 존재하는 도서 ID입니다.")
            else:
                new_row = {
                    'book_id': book_id,
                    'title': title,
                    'author': author,
                    'genre': genre,
                    'description': description,
                    'grade_min': int(grade_min),
                    'grade_max': int(grade_max),
                }
                updated = pd.concat([books, pd.DataFrame([new_row])], ignore_index=True)
                updated.to_csv(BOOKS_PATH, index=False)
                refresh_caches()
                st.success(f"'{title}' 도서가 추가되었습니다.")
                st.experimental_rerun()

    st.markdown("### 도서 삭제")
    with st.form("remove-book"):
        remove_id = st.selectbox("삭제할 도서 ID", options=books['book_id'])
        remove_submit = st.form_submit_button("도서 삭제")
        if remove_submit:
            updated = books[books['book_id'] != remove_id]
            updated.to_csv(BOOKS_PATH, index=False)
            refresh_caches()
            st.warning(f"도서 ID {remove_id}가 삭제되었습니다.")
            st.experimental_rerun()

    st.markdown("### 대출 기록 추가")
    with st.form("add-history"):
        email = st.text_input("학생 이메일", placeholder="student@kis.kr")
        grade = st.number_input("학년", min_value=1, max_value=9, value=1)
        book_id = st.selectbox("대출 도서", options=books['book_id'])
        borrow_count = st.number_input("대출 횟수", min_value=1, max_value=10, value=1)
        history_submit = st.form_submit_button("대출 기록 추가")
        if history_submit:
            new_row = {
                'email': email,
                'grade': int(grade),
                'book_id': book_id,
                'borrow_count': int(borrow_count),
            }
            updated = pd.concat([history, pd.DataFrame([new_row])], ignore_index=True)
            updated.to_csv(HISTORY_PATH, index=False)
            refresh_caches()
            st.success("대출 기록이 추가되었습니다.")
            st.experimental_rerun()


MODE = st.sidebar.radio("모드를 선택하세요", options=("학생 추천", "관리자"))

st.title("📚 KIS 도서관 추천 서비스")
st.caption("학년별 인기 도서, 비슷한 친구들의 추천, 관심사 기반 추천을 한 번에 만나보세요!")

if MODE == "학생 추천":
    student_mode()
else:
    admin_mode()
