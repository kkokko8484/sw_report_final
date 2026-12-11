# 우리 과는 10년 뒤에도 있을까?

응용SW실무 최종 프로젝트 앱입니다. 대학알리미 신입생 충원 현황과 KOSIS 주민등록인구로 학과별 2027학년도 미충원 가능성을 예측한 결과를 보여 줍니다.

- 학과 조회: 학교와 학과를 고르면 충원율 추이, 모집인원과 지원자, 2027학년도 미충원 가능성, 예측에 영향을 준 값, 학과 요약 글을 보여 줍니다. 요약 글은 숫자로 바로 만드는 기본 요약이 늘 나오고, Gemini API 키를 넣으면 Gemini로 다듬은 요약도 만들 수 있습니다.
- 지역, 계열 비교: 지역별, 계열별, 학과명 키워드별 위험 높음 비율과 지역별 입학 대상인구(18세) 변화를 보여 줍니다.
- 데이터 설명: 데이터 출처, 예측 방법, 모델 비교, 한계를 정리했습니다.

## 파일

- `app.py`: Streamlit 앱
- `data/`: 03_모델링 노트북에서 저장한 결과 파일
- `requirements.txt`: 필요한 패키지

## 실행

```
pip install -r requirements.txt
streamlit run app.py
```

Gemini 요약을 쓰려면 Google AI Studio(aistudio.google.com)에서 무료 API 키를 만들고, `.streamlit/secrets.toml`(또는 Streamlit Cloud의 Secrets)에 아래처럼 넣습니다. 키는 GitHub에 올리지 않습니다. 키가 없어도 앱은 기본 요약으로 동작합니다.

```
GEMINI_API_KEY = "..."
# GEMINI_MODEL = "gemini-3.5-flash-lite"   # 다른 모델을 쓰고 싶을 때만
```
