import sys
import pandas as pd
import streamlit as st
from streamlit.web import cli as stcli
import project2_5 as pj2

st.set_page_config(page_title='letuin', layout='wide')

def color_cpk(row):
    """CPK 구간별 글자색: 1.33 이상 파랑 / 1.0 이상 초록 / 그 미만 빨강"""
    v = row['cpk']
    color = 'blue' if v >= 1.33 else ('green' if v >= 1.0 else 'red')
    return [f'color: {color}'] * len(row)

@st.cache_data
def get_all_dataset():
    with st.spinner('데이터 세트를 구성 중입니다...'):
        df_pecvd, df_waf, df_recipe = pj2.load_data()
    return df_pecvd, df_waf, df_recipe

def main():
    df_pecvd, df_waf, df_recipe = get_all_dataset()

    menus = [
        "1.EDA (데이터 탐색)",
        "2.웨이퍼 좌표",
        "3.웨이퍼 Heatmap",
        "4.분산분석(ANOVA, Analysis of Variance)",
        "5.장비 Setpoint 확인",
        "6.레시피상관계수",
        "7.최소제곱법:OLS",
        "8.시계열 자료",
        "9.thickness 최적레시피",
    ]
    menu = st.sidebar.radio("렛유인", menus)
    _, center, _ = st.columns([1, 6, 1])
    with center:
        if menu == menus[0]: #1.EDA (데이터 탐색)
            st.markdown(f"##### {menu}")
            st.write(f"PECVD: {df_pecvd.shape}건 | WAF: {df_waf.shape}건 | Recipe: {df_recipe.shape}건")
            datasets = {"df_pecvd": df_pecvd, "df_waf": df_waf, "df_recipe": df_recipe}
            choice = st.radio("1. 데이터를 선택하세요:", list(datasets.keys()), horizontal=True)
            df_sel = datasets[choice]
            st.dataframe(df_sel, height=300)
            
            keyword = st.text_input("2. 입력 문자가 있는 컬럼 선택 (대소문자 구분 X):", placeholder="예) setpoint")
            if keyword:
                cols = [
                    c for c in df_sel.columns 
                    if keyword.lower() in c.lower() and pd.api.types.is_numeric_dtype(df_sel[c])
                ]
                
                if cols:
                    fig = pj2.trend_grid(df_sel, cols)
                    st.pyplot(fig)
                else:
                    st.warning("해당 문자가 포함된 숫자형 컬럼이 없습니다.")
                    
        elif menu == menus[1]: #2.웨이퍼 좌표
            st.markdown(f"##### {menu}")
            run_cols = [c for c in df_waf.columns if c.startswith("Run#") or c == "Prerun1"]
            selected_run = st.selectbox("시각화할 Run 선택:", run_cols, index=0)
            col1, col2, col3 = st.columns([1, 4, 1])
            with col2:
                st.pyplot(pj2.wafer_map(df_waf, selected_run))
    
        elif menu == menus[2]: #3.웨이퍼 Heatmap
            st.markdown(f"##### {menu}")
            all_runs = [c for c in df_waf.columns if c.startswith(("Run#", "Prerun"))]
            sel = st.multiselect("웨이퍼를 선택하세요: 선택 내용이 없을시에는 모두 프린트 합니다", all_runs)
            fixed = st.radio("thickness value(y축) 고정 :", [True, False], horizontal=True)
    
            if st.button("함수 실행"):
                runs = sel if sel else all_runs
                
                st.subheader("Wafer Heatmap Grid")
                st.pyplot(pj2.heatmap_grid(df_waf, runs, fixed))
                
                st.subheader("Wafer Contour Grid")
                st.pyplot(pj2.contour_grid(df_waf, runs))
                
        elif menu == menus[3]: #4.분산분석(ANOVA)
            st.markdown(f"##### {menu}")
            box_slot = st.container()
            st.markdown("##### 세 개 이상의 집단 간 평균의 차이가 통계적으로 유의미한지 확인하는 검정 방법")

            wafer_cols = [c for c in df_waf.columns if c.startswith('Run#') or c.startswith('Prerun')]
            options = [f"['{col}', {int(df_waf[col].mean())}]" for col in wafer_cols]
            selected_option = st.radio("Target을 선택 하세요:", options,
                                       index=len(options) - 1, horizontal=True)
            target_wafer = selected_option.split("'")[1]
    
            with box_slot:
                st.pyplot(pj2.plot_anova_boxplot(df_waf, target=target_wafer))
            st.pyplot(pj2.plot_anova_chart(df_waf, target=target_wafer))
            
        elif menu == menus[4]: #5.공정능력지수:CPK
            st.markdown("###### 장비가 레시피대로 동작했는가?")
            e1, e2 = st.columns(2)
            tol_eq = e1.slider("장비 허용오차 ±(%)", 0.5, 5.0, 2.0, 0.5)
            skip_sec = e2.slider("증착 시작 후 제외 (초)", 0, 10, 3, help="가스·RF·압력이 올라가는 램프 구간 제외")
            diag = pj2.tracking_diagnosis(df_recipe, {tg: tol_eq for tg in pj2.TRACK_TAGS}, skip_sec)
            
            color = {'정상': 'background-color:#e8f5e9', '주의': 'background-color:#fff3cd', '조치': 'background-color:#f8d7da'}
            mat = pj2.tracking_matrix(diag).T.rename_axis('태그')
            mat.columns = [f"#{c}" for c in mat.columns]
            sty = mat.style
            st.dataframe((sty.map if hasattr(sty, 'map') else sty.applymap)(lambda v: color.get(v, '')))
            
            bad = diag[diag['판정'] != '정상'][['WaferNo', '태그', '판정', '사유', '평균 오프셋', '이탈 초수', '안정화 시간(s)']]
            if len(bad):
                st.dataframe(bad.style.format({'평균 오프셋': '{:.2f}'}), hide_index=True)
            else:
                st.success("모든 웨이퍼와 태그가 정상입니다.")
            st.caption("조치: 허용오차 밖 3초 이상 | 주의: 1~2초 이탈, 마지막 구간 이탈, 평균 치우침/구간 변화가 허용오차의 절반 초과")

        
        elif menu == menus[5]: #6.레시피상관계수
            st.markdown(f"##### {menu}")
            st.pyplot(pj2.corr_heatmap(df_recipe))
            
        elif menu == menus[6]: #7.최소제곱법:OLS
            st.markdown("##### OLS(Ordinary Least Squares, 최소제곱법)")
            st.markdown("##### 실제 데이터 지점들과 모델 직선 사이의 거리(오차)의 제곱을 모두 더했을 때, 그 값이 최소가 되는 직선을 찾는 방법")
            sel_target=['waf_cmean', 'waf_mean', 'waf_uniformity']
            chk_target=st.radio('target을 선택하세요:', sel_target, horizontal=True, index=0)
            chk_run=st.radio('recipe와 flow를 선택하세요:', ['recipe', 'flow'],
                             horizontal=True, index=0)
            cols_recipe=df_recipe.columns[1:7].tolist()+[chk_target]
            cols_flow=df_recipe.columns[7:13].tolist()+[chk_target]
            
            if chk_run=='recipe':
                cols=cols_recipe
            else:
                cols=cols_flow
            cols=['WaferNo']+cols
            summary, df_result, coef_df, r2 = pj2.OLS_pro(df_recipe[cols], chk_target)
            st.pyplot(pj2.plot_ols(df_result, coef_df, chk_target, r2))
            st.dataframe(df_result)
            st.dataframe(coef_df.style.format('{:.6f}'))
            st.write(summary)
            #st.write(pj2.OLS_pro(df_recipe[cols], chk_target))
        
        elif menu == menus[7]: #8.시계열 자료
            st.markdown(f"##### {menu}")
            view = st.radio("자료를 선택하세요:",
                            ["wafer/setpoint", "wafer/flow", "setpoint/flow",
                             "flow/wafer(wafer_no 선택 하세요)"], horizontal=True)

            if view == "wafer/setpoint":
                st.pyplot(pj2.plot_wafer_series(df_recipe, 'rep_'))
            elif view == "wafer/flow":
                st.pyplot(pj2.plot_wafer_series(df_recipe, 'flow_'))
            elif view == "setpoint/flow":
                st.pyplot(pj2.plot_setpoint_flow(df_recipe))
            else:
                groups = ["1,2,18", "3,4,5", "6,7,8", "9,10,11", "12,13,14", "15,16,17", "2,10,16"]
                grp = st.radio("recipe group을 선택하세요:", groups, horizontal=True)
                st.pyplot(pj2.plot_flow_wafer(df_recipe, grp.split(',')))
            
if __name__ == "__main__":
    if st.runtime.exists():
        main()
    else:
        sys.argv = ['streamlit', "run", sys.argv[0]]
        sys.exit(stcli.main())