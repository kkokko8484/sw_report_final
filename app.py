"""우리 과는 10년 뒤에도 있을까? (Streamlit 앱)

03_모델링에서 저장한 2027학년도 예측 결과를 학과별로 조회하고, 지역과 계열을 비교한다.
학과 요약 글은 숫자로 바로 만드는 기본 요약을 보여 주고, Streamlit Secrets에 GEMINI_API_KEY가 있으면
Gemini API(무료 등급)로 문장을 다듬은 요약도 만들 수 있다.
"""
import json
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
BLUE, ORANGE, AQUA, GRAY, INK = '#257de0', '#f47230', '#00b894', '#9a9a9a', '#444444'
THRESHOLD = 0.63  # 03_모델링에서 검증 연도로 정한 기준값 (랜덤 포레스트)
RISK_TEXT = {
    '높음': '높음 (확률이 기준값 63% 이상)',
    '주의': '주의 (확률이 기준값의 절반인 31.5% 이상)',
    '낮음': '낮음 (확률 31.5% 미만)',
}

st.set_page_config(page_title='우리 과는 10년 뒤에도 있을까?', layout='wide')


@st.cache_data
def load():
    pred = pd.read_csv(os.path.join(DATA_DIR, '예측_2027학년도.csv'), dtype={'학과ID': str})
    hist = pd.read_csv(os.path.join(DATA_DIR, '앱_학과추이.csv'), dtype={'학과ID': str})
    pop = pd.read_csv(os.path.join(DATA_DIR, '지역_학년도_대상인구.csv'))
    comp = pd.read_csv(os.path.join(DATA_DIR, '모델_비교.csv'))
    pred['표시명'] = (pred['학과명'] + ' (' + pred['주야간구분'] + ', ' + pred['본분교명'] + ')')
    # 학과명 키워드 (03_모델링과 같은 기준)
    name = pred['학과명'].str.replace(' ', '')
    pred['키워드'] = '그 밖'
    pred.loc[name.str.contains('소프트웨어|컴퓨터'), '키워드'] = '소프트웨어, 컴퓨터'
    pred.loc[name.str.contains('데이터'), '키워드'] = '데이터'
    pred.loc[name.str.contains('AI|인공지능'), '키워드'] = 'AI, 인공지능'
    return pred, hist, pop, comp


def style(fig, height=320, ytitle=None):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor='white',
        font=dict(color=INK, size=13), hoverlabel=dict(bgcolor='white'),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, x=0),
    )
    fig.update_xaxes(showgrid=False, linecolor='#c2c2c2', tickformat='d')
    fig.update_yaxes(gridcolor='#e7e7e7', zeroline=False, title=ytitle)
    return fig


def has_api_key():
    try:
        return 'GEMINI_API_KEY' in st.secrets
    except Exception:  # secrets 파일이 아예 없을 때
        return False


def pct(x, digits=0):
    return '-' if pd.isna(x) else f'{x * 100:.{digits}f}%'


def change_text(x):
    return '-' if pd.isna(x) else f'{x * 100:+.0f}%'


# 무료 등급에서 쓸 수 있는 모델을 차례로 시도한다. Secrets의 GEMINI_MODEL이 있으면 그것을 먼저 쓴다.
GEMINI_MODELS = ['gemini-3.5-flash-lite', 'gemini-3.1-flash-lite', 'gemini-3.6-flash']


def rule_summary(r, h, same):
    """API 없이 숫자만으로 만드는 기본 요약."""
    h = h.dropna(subset=['충원율'])
    first, last = h.iloc[0], h.iloc[-1]
    s = [f"{int(first['기준연도'])}학년도부터 {int(last['기준연도'])}학년도까지 기록이 있고, "
         f"충원율은 {first['충원율']:.1f}%에서 {last['충원율']:.1f}%가 되었습니다."]
    under = int((h['충원율'] < 100).sum())
    s.append(f"이 기간에 정원 내 충원율이 100%보다 낮았던 해는 {under}번이고, 최근 3년 중에서는 {int(r['최근3년_미충원횟수'])}번입니다.")
    if pd.notna(r['지원자변화_1년']):
        s.append(f"지원자는 1년 전보다 {abs(r['지원자변화_1년']) * 100:.0f}% {'늘었' if r['지원자변화_1년'] >= 0 else '줄었'}고, "
                 f"경쟁률은 {r['경쟁률']:.1f} : 1로 같은 중계열 평균({same['경쟁률'].mean():.1f} : 1)보다 "
                 f"{'높습니다' if r['경쟁률'] >= same['경쟁률'].mean() else '낮습니다'}.")
    s.append(f"{r['지역']}의 대상인구는 다음 해에 {r['대상인구_변화율']:+.1f}% 바뀔 것으로 계산됩니다.")
    s.append(f"모델이 본 2027학년도 미충원 확률은 {r['미충원확률'] * 100:.0f}%로 '{r['위험단계']}' 단계이며, "
             "과거 기록으로 만든 예측이라 참고용으로만 보아야 합니다.")
    return ' '.join(s)


@st.cache_data(show_spinner=False)
def make_summary(info_json):
    """학과 수치를 Gemini에 넘겨서 4~5문장 요약을 받는다. (글, 쓴 모델)을 돌려준다."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=st.secrets['GEMINI_API_KEY'])
    system = (
        '너는 대학 학과의 신입생 충원 기록을 수험생과 재학생에게 설명하는 도우미다. '
        '사용자가 주는 JSON 숫자만 근거로 한국어 4~5문장으로 요약한다. '
        '숫자에 없는 내용(학교 평판, 취업률, 학과 폐지 여부 등)은 쓰지 않는다. '
        '미충원 확률은 과거 기록으로 만든 모델의 예측이라 참고용이라는 점을 한 번 밝히고, '
        '특정 학교나 학과를 단정적으로 평가하는 표현은 쓰지 않는다. 제목이나 목록 없이 문단 하나로 쓴다.'
    )
    models = [st.secrets.get('GEMINI_MODEL')] + GEMINI_MODELS
    last_error = None
    for model in [m for m in models if m]:
        try:
            response = client.models.generate_content(
                model=model, contents=info_json,
                config=types.GenerateContentConfig(system_instruction=system, temperature=0.3),
            )
            if response.text:
                return response.text.strip(), model
        except Exception as e:  # 없는 모델이면 다음 모델로 넘어간다
            last_error = e
    if last_error:
        raise last_error
    return None, None


pred, hist, pop, comp = load()

st.title('우리 과는 10년 뒤에도 있을까?')
st.caption('대학알리미 신입생 충원 현황(2011~2026학년도)과 KOSIS 주민등록인구로 만든 2027학년도 미충원 예측입니다. '
           '예측은 과거 기록으로 만든 참고 자료이고, 정원 조정이나 입시 제도 변화는 반영하지 못합니다.')

tab1, tab2, tab3 = st.tabs(['학과 조회', '지역, 계열 비교', '데이터 설명'])

# ---------------------------------------------------------------- 학과 조회
with tab1:
    c1, c2 = st.columns(2)
    schools = sorted(pred['학교명'].unique())
    school = c1.selectbox('학교', schools, index=None, placeholder='학교 이름을 입력하세요')
    if school is None:
        st.info('학교와 학과를 고르면 충원 기록과 2027학년도 미충원 가능성을 보여 줍니다.')
    else:
        rows = pred[pred['학교명'] == school].sort_values('표시명')
        label = c2.selectbox('학과', rows['표시명'].tolist())
        r = rows[rows['표시명'] == label].iloc[0]
        h = hist[hist['학과ID'] == r['학과ID']].sort_values('기준연도')
        same = pred[pred['표준분류_중계열'] == r['표준분류_중계열']]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric('2027학년도 미충원 가능성', f"{r['위험단계']} ({r['미충원확률'] * 100:.0f}%)")
        m2.metric('2026학년도 충원율', f"{r['충원율']:.1f}%")
        m3.metric('2026학년도 경쟁률', f"{r['경쟁률']:.1f} : 1")
        m4.metric('2026학년도 모집인원(정원 내)', f"{int(r['모집인원_정원내'])}명")
        st.caption(f"위험 단계: {RISK_TEXT[r['위험단계']]}. 전체 {len(pred):,}개 학과 중 "
                   f"높음 {(pred['위험단계'] == '높음').sum()}개, 주의 {(pred['위험단계'] == '주의').sum()}개입니다.")

        g1, g2 = st.columns(2)
        fig = go.Figure()
        fig.add_hline(y=100, line=dict(color=GRAY, dash='dot', width=1))
        fig.add_trace(go.Scatter(x=h['기준연도'], y=h['충원율'], mode='lines+markers', name='충원율',
                                 line=dict(color=BLUE, width=2), marker=dict(size=8),
                                 hovertemplate='%{x}학년도<br>충원율 %{y:.1f}%<extra></extra>'))
        fig.update_layout(showlegend=False)
        fig.update_yaxes(range=[0, max(110, h['충원율'].max() + 5)])
        g1.markdown('**정원 내 충원율** (%, 점선이 100%)')
        g1.plotly_chart(style(fig), use_container_width=True)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=h['기준연도'], y=h['모집인원_정원내'], mode='lines+markers', name='모집인원',
                                 line=dict(color=GRAY, width=2), marker=dict(size=8),
                                 hovertemplate='%{x}학년도<br>모집인원 %{y:,.0f}명<extra></extra>'))
        fig.add_trace(go.Scatter(x=h['기준연도'], y=h['지원자_정원내'], mode='lines+markers', name='지원자',
                                 line=dict(color=ORANGE, width=2), marker=dict(size=8),
                                 hovertemplate='%{x}학년도<br>지원자 %{y:,.0f}명<extra></extra>'))
        fig.update_yaxes(rangemode='tozero')
        g2.markdown('**모집인원과 지원자** (정원 내, 명)')
        g2.plotly_chart(style(fig), use_container_width=True)

        st.subheader('예측에 영향을 준 값')
        reasons = pd.DataFrame({
            '항목': ['최근 3년 미충원 횟수', '지원자 수 1년 변화', '지원자 수 2년 변화', '같은 학교 학과들의 미충원 비율',
                   '경쟁률 (같은 중계열 평균)', f"{r['지역']} 대상인구 변화 (다음 해)"],
            '이 학과': [f"{int(r['최근3년_미충원횟수'])}번", change_text(r['지원자변화_1년']), change_text(r['지원자변화_2년']),
                     pct(r['학교_미충원비율']), f"{r['경쟁률']:.1f} ({same['경쟁률'].mean():.1f})",
                     f"{r['대상인구_변화율']:+.1f}%"],
        })
        st.dataframe(reasons, hide_index=True, use_container_width=True)
        st.caption('모델에서 중요도가 가장 컸던 변수는 같은 학교 학과들의 미충원 비율이었고, 모집인원, 경쟁률, 계열 순이었습니다.')

        st.subheader('학과 요약 글')
        st.write(rule_summary(r, h, same))
        st.caption('위 숫자를 정해진 문장 틀에 넣어 만든 요약입니다.')
        if not has_api_key():
            st.caption('Streamlit Secrets에 GEMINI_API_KEY를 넣으면 Gemini로 다듬은 요약도 만들 수 있습니다.')
        elif st.button('Gemini로 요약 글 다시 쓰기'):
            info = {
                '학교': school, '학과': label, '지역': r['지역'], '설립구분': r['설립구분'],
                '중계열': r['표준분류_중계열'],
                '연도별 기록': [
                    {'학년도': int(y['기준연도']), '모집인원': int(y['모집인원_정원내']),
                     '지원자': int(y['지원자_정원내']), '충원율(%)': round(float(y['충원율']), 1),
                     '경쟁률': round(float(y['경쟁률']), 2)}
                    for _, y in h.dropna(subset=['충원율']).iterrows()
                ],
                '2027학년도 미충원 확률(%)': round(float(r['미충원확률']) * 100, 1),
                '위험 단계': RISK_TEXT[r['위험단계']],
                '같은 중계열 평균 경쟁률': round(float(same['경쟁률'].mean()), 2),
                '같은 학교 학과들의 올해 미충원 비율(%)': round(float(r['학교_미충원비율']) * 100, 1),
                '지역 대상인구 다음 해 변화율(%)': round(float(r['대상인구_변화율']), 1),
            }
            with st.spinner('요약 글을 쓰는 중입니다...'):
                try:
                    text, model = make_summary(json.dumps(info, ensure_ascii=False))
                except Exception as e:  # 키 오류, 무료 사용량 초과, 네트워크 오류 등
                    st.error(f'요약 글을 만들지 못했습니다: {type(e).__name__}. 위의 기본 요약을 참고해 주세요.')
                else:
                    if text:
                        st.write(text)
                        st.caption(f'Gemini({model})가 위 숫자만 보고 쓴 글입니다. 숫자에 없는 내용은 쓰지 않게 했습니다.')
                    else:
                        st.warning('이 학과는 요약 글을 만들지 못했습니다. 위의 기본 요약을 참고해 주세요.')

# ---------------------------------------------------------------- 지역, 계열 비교
with tab2:
    def risk_share(col):
        t = pred.groupby(col).agg(학과수=('학과ID', 'size'), 높음=('위험단계', lambda s: (s == '높음').mean() * 100))
        return t.sort_values('높음')

    def share_bar(t):
        fig = go.Figure(go.Bar(x=t['높음'], y=t.index, orientation='h', marker_color=BLUE,
                               customdata=t['학과수'], text=t['높음'].map(lambda v: f'{v:.1f}%'),
                               textposition='outside', cliponaxis=False,
                               hovertemplate='%{y}<br>위험 높음 %{x:.1f}%<br>학과 %{customdata}개<extra></extra>'))
        style(fig, height=30 * len(t) + 40)
        fig.update_xaxes(showgrid=True, gridcolor='#e7e7e7', ticksuffix='%', range=[0, t['높음'].max() * 1.2])
        fig.update_yaxes(showgrid=False)
        return fig

    a, b = st.columns(2)
    a.markdown('**지역별 2027학년도 위험 높음 학과 비율**')
    a.plotly_chart(share_bar(risk_share('지역')), use_container_width=True)
    b.markdown('**대계열별 2027학년도 위험 높음 학과 비율**')
    b.plotly_chart(share_bar(risk_share('표준분류_대계열')), use_container_width=True)
    b.markdown('**학과명 키워드별 2027학년도 위험 높음 비율**')
    b.plotly_chart(share_bar(risk_share('키워드')), use_container_width=True)
    b.caption('학과명에 AI, 인공지능, 데이터, 소프트웨어, 컴퓨터가 들어가는지로 나눴습니다. 이름만 바꾼 학과도 섞여 있을 수 있습니다.')

    st.subheader('지역별 입학 대상인구 (18세, 천 명)')
    region = st.selectbox('지역', ['전국'] + sorted(r for r in pop['지역'].unique() if r != '전국'))
    p = pop[(pop['지역'] == region) & (pop['나이'].notna())].sort_values('학년도')
    real, proj = p[p['구분'] == '실제 18세'], p[p['구분'] != '실제 18세']
    proj = pd.concat([real.tail(1), proj])  # 선이 이어지게 마지막 실제 값부터 그린다
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=real['학년도'], y=real['인구'] / 1000, mode='lines', name='실제 18세',
                             line=dict(color=BLUE, width=2),
                             hovertemplate='%{x}학년도<br>%{y:,.1f}천 명<extra></extra>'))
    fig.add_trace(go.Scatter(x=proj['학년도'], y=proj['인구'] / 1000, mode='lines', name='2025년 말 나이로 옮김',
                             line=dict(color=BLUE, width=2, dash='dash'),
                             hovertemplate='%{x}학년도<br>%{y:,.1f}천 명<extra></extra>'))
    fig.update_yaxes(rangemode='tozero')
    st.plotly_chart(style(fig, height=340), use_container_width=True)
    v26 = p.loc[p['학년도'] == 2026, '인구'].iloc[0]
    v36 = p.loc[p['학년도'] == 2036, '인구'].iloc[0]
    st.write(f'{region}의 입학 대상인구는 2026학년도 {v26:,.0f}명에서 2036학년도 {v36:,.0f}명으로 '
             f'{(v36 / v26 - 1) * 100:+.1f}% 바뀔 것으로 보입니다.')
    st.caption('2027학년도 이후는 2025년 말 주민등록인구의 8~17세를 해마다 한 살씩 옮긴 값입니다. '
               '전입, 전출과 사망은 반영하지 않았습니다.')

# ---------------------------------------------------------------- 데이터 설명
with tab3:
    st.markdown("""
**데이터**
- 대학알리미 신입생 충원 현황(대학, 학과별), 2011~2026학년도, 공공데이터포털
- KOSIS 행정구역(시군구)별 1세별 주민등록인구(행정안전부), 2010~2025년 말

**예측 방법**
- 예측할 값: 다음 해 정원 내 충원율이 100% 미만인지(미충원)
- 쓰는 정보: 올해와 지난 2년의 충원 기록, 지원자 변화, 학교와 학과 특성, 지역 대상인구
- 2021학년도 기록까지로 학습하고 2022~2025학년도 기록으로 다음 해를 맞혀서 평가했습니다.
- 기준 규칙, 로지스틱 회귀, 랜덤 포레스트, 그래디언트 부스팅, LightGBM을 비교해서 검증 연도 ROC-AUC가 가장 높은 랜덤 포레스트를 골랐습니다.
""")
    st.subheader('모델 비교 (평가 기간, 인구 변수 넣음)')
    t = comp[(comp['구분'] == '평가') & (comp['인구 변수'] != '뺌')]
    t = t[['모델', 'ROC-AUC', 'F1', '정밀도', '재현율', '새 미달 ROC-AUC']].sort_values('ROC-AUC', ascending=False)
    st.dataframe(t, hide_index=True, use_container_width=True)
    st.caption('새 미달: 올해 정원을 채웠다가 다음 해 미달되는 학과. 기준 규칙(올해 미충원이면 다음 해도 미충원)은 이 학과들을 하나도 잡지 못합니다.')
    st.markdown("""
**한계**
- 공시 기준이 학교마다 조금씩 다를 수 있습니다.
- 정원 감축, 학과 통폐합, 입시 제도 변화처럼 데이터에 없는 요인은 반영하지 못합니다.
- 인구는 시도 단위라서 지역 사이 이동을 반영하지 못합니다.
- 올해 정원을 채운 학과가 다음 해 미달되는 경우는 여전히 잘 맞히지 못합니다.
""")
