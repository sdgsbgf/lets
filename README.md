# KIS 도서관 추천 시스템

Streamlit 기반 웹 애플리케이션으로 학년별 인기 도서, 협업 필터링(ALS), 콘텐츠 기반 추천(TF-IDF)을 결합한 하이브리드 추천 결과를
제공합니다.

## 빠른 실행 가이드

### 1. 환경 준비

```bash
# (선택) 가상환경 생성
python -m venv .venv
source .venv/bin/activate  # Windows의 경우 .venv\Scripts\activate

# 의존성 설치
pip install -r requirements.txt
```

### 2. Streamlit 앱 실행

```bash
streamlit run streamlit_app.py
```

위 명령을 실행하면 기본적으로 `http://localhost:8501`에서 웹 앱이 열립니다. 외부 네트워크에서 접속하려면 다음과 같이 주소와 포트를
지정할 수 있습니다.

```bash
streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port 8501
```

## 이용 방법

- **학생 모드**: 이메일과 학년을 선택한 뒤 "추천 받기" 버튼을 누르면 학년 인기 도서, 협업 필터링, 콘텐츠 기반 추천 결과를 한 화면에서
  확인할 수 있습니다.
- **관리자 모드**: 사이드바에서 "관리자"를 선택하고 비밀번호(`kis-admin`)를 입력하면 도서/대출 기록을 추가하거나 삭제할 수 있습니다.

### 샘플 데이터

- `data/books.csv`: 도서 메타데이터(학년 범위 포함)
- `data/borrowing_history.csv`: 학생별 대출 기록과 대출 횟수

CSV 파일을 직접 편집하거나 관리자 모드에서 데이터를 손쉽게 추가/삭제하여 추천 결과를 갱신할 수 있습니다.
