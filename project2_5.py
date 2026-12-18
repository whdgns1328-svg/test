import pandas as pd
import openpyxl
from scipy import stats
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RBFInterpolator
from matplotlib.colors import Normalize
from matplotlib import font_manager
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm
#%% 한글 폰트 설정
def set_korean_font():
    candidates = ['Malgun Gothic', 'AppleGothic', 'NanumGothic',
                  'Noto Sans CJK KR', 'Noto Sans KR']
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            plt.rcParams['font.family'] = name
            break
    plt.rcParams['axes.unicode_minus'] = False

set_korean_font()

#%% 1. EDA 데이터 탐색
PATH_PECVD = 'data/pjt2_eqp_paramters.xlsx'
PATH_COORD='data/pjt2_coordinate.xlsx'
PATH_THK='data/pjt2_thickness.xlsx'

def load_data(stepname='Depo'):
    df_all = pd.read_excel(PATH_PECVD, engine='openpyxl')
    df_pecvd = df_all[df_all['chA_VIR_Step_Name'] == stepname].copy()
    df_pecvd.dropna(axis=1, inplace=True) #결측치 있는 열 제거
    df_pecvd=df_pecvd[df_pecvd['chA_AO_mfc2_setpoint_Si2H6']!=0] #유량 변화 0인 행 제거
    
    df_pecvd['chA_VIR_APC_Setpoint'] = df_pecvd['chA_VIR_APC_Setpoint'].str.split(' ').str[1].astype('int')
    df_pecvd = df_pecvd.drop(columns=[c for c in df_pecvd.columns if df_pecvd[c].nunique() <= 1]) #값이 동일하거나 비어 있는 행 제거
    df_pecvd = df_pecvd.reset_index(drop=True)

    df_coor = pd.read_excel(PATH_COORD, engine='openpyxl')
    df_thk = pd.read_excel(PATH_THK, engine='openpyxl')
    df_thk.columns = [s.strip() for s in df_thk.columns]
    df_waf = pd.concat([df_coor, df_thk.iloc[:, 1:]], axis=1)
    
    df_recipe = setpoint_pro(df_pecvd, df_waf)
    df_recipe['WaferNo'] = df_recipe['WaferNo'].str.split('_').str[3]
    return df_pecvd, df_waf, df_recipe

def setpoint_pro(df_pecvd, df_waf):
    #레시피 설정값
    setpoint = [
        'chA_VIR_Recipe_Name',
        'chA_AO_mfc2_setpoint_Si2H6',
        'chA_AO_mfc3_setpoint_N2O',
        'chA_AO_mfc10_setpoint_TN2',
        'chA_VIR_APC_Setpoint',
        'USER RF SET',
        'chA_VIR_Heater_Temp_Set'
    ]
    #계측값
    flow = [
        'chA_AI_mfc2_flow_Si2H6',
        'chA_AI_mfc3_flow_N2O',
        'chA_AI_mfc10_flow_TN2', 
        'chA_AI_Manometer_Pressure',
        'FORWARD POWER',
        'chA_VIR_Heater_Temp'
    ]
    
    df_t = df_pecvd[setpoint + flow].copy()
    df_t.columns = [
        'WaferNo', 'rep_Si2H6', 'rep_N2O', 'rep_TN2', 'rep_Pressure', 
        'rep_Power', 'rep_Temp', 'flow_Si2H6', 'flow_N2O', 'flow_TN2', 
        'flow_Pressure', 'flow_Power', 'flow_Temp'
    ]

    tmean_list, cmean_list, unif_list = [], [], []
    for w in df_t['WaferNo']:
        wno = str(w).split('_')[3] if '_' in str(w) else str(w)
        if 'Run#' + wno in df_waf.columns:
            tdf = df_waf['Run#' + wno]
            cmean = tdf.iloc[:25].mean() #중심부 평균 두께
            tmean = tdf.mean()
            tuni = (tdf.max() - tdf.min()) / (tdf.max() + tdf.min()) * 100
        else:
            cmean, tmean, tuni = None, None, None
            
        tmean_list.append(tmean)
        cmean_list.append(cmean)
        unif_list.append(tuni)
        
    df_t['waf_mean'] = tmean_list
    df_t['waf_cmean'] = cmean_list
    df_t['waf_uniformity'] = unif_list
    return df_t

def trend_grid(df, cols):
    nrow = int(np.ceil(len(cols) / 2))
    fig, axes = plt.subplots(nrow, 2, figsize=(12, 3 * nrow), squeeze=False)
    
    for ax in axes.flat[len(cols):]:
        ax.axis("off")

    ticks, labels = None, None
    wafer_col = "WaferNo" if "WaferNo" in df.columns else ("chA_VIR_Recipe_Name" if "chA_VIR_Recipe_Name" in df.columns else None)

    if wafer_col:
        wafer_series = df[wafer_col].astype(str)
        run_no = wafer_series.str.extract(r"(\d+)$")[0].fillna(wafer_series)
        start = run_no.ne(run_no.shift())
        ticks, labels = df.index[start], run_no[start]

    for ax, col in zip(axes.flat, cols):
        s = df[col].replace(0, np.nan)
        m, sd = s.mean(), s.std()
        
        ax.plot(df.index, s, color="steelblue", drawstyle='steps-post')
        ax.axhline(m + 3 * sd, color="b", ls="--", lw=2)
        ax.axhline(m, color="y", ls="-.", lw=2.5)
        ax.axhline(m - 3 * sd, color="r", ls="--", lw=2)
        ax.set_title(col, fontsize=10)
        
        if ticks is not None:
            ax.set_xticks(ticks)
            ax.set_xticklabels(labels, rotation=45)
            
    fig.tight_layout()
    return fig

#%% 4. anova
def anova_pro(df_waf, target='Prerun1'):
    wafer_cols = [c for c in df_waf.columns if c.startswith('Run#') or c.startswith('Prerun')]
    anovali = []
    for col in wafer_cols:
        f_val, p_val = stats.f_oneway(df_waf[col], df_waf[target])
        anovali.append({'wafer': col, 'p_val': p_val, 'f_val': f_val})
        
    df_anova = pd.DataFrame(anovali)
    df_sorted = df_anova.sort_values(by='f_val').reset_index(drop=True)
    return df_sorted

def plot_anova_boxplot(df_waf, target='Prerun1', k_sigma=3):
    """웨이퍼별 박스플롯.
    관리선 = Target 평균 ± k_sigma·σ (빨강: 상한, 노랑: 평균, 파랑: 하한)
    측정값이 관리선을 하나라도 벗어난 웨이퍼는 박스 주황색 + x라벨 빨간색."""
    wafer_cols = [c for c in df_waf.columns if c.startswith('Run#') or c.startswith('Prerun')]
    target_data = df_waf[target].dropna()
    mean_val = target_data.mean()
    std_val = target_data.std()
    upper = mean_val + k_sigma * std_val
    lower = mean_val - k_sigma * std_val

    data_to_plot = [df_waf[col].dropna() for col in wafer_cols]
    diff_wafers = {
        col for col, d in zip(wafer_cols, data_to_plot)
        if d.max() > upper or d.min() < lower
    }

    fig, ax = plt.subplots(figsize=(14, 7))
    bp = ax.boxplot(data_to_plot, patch_artist=True)
    for patch, col in zip(bp['boxes'], wafer_cols):
        patch.set_facecolor('#FFA500' if col in diff_wafers else '#FFFF00')

    ax.axhline(upper, color='red', linestyle='-', linewidth=1.5)
    ax.axhline(mean_val, color='y', linestyle='-', linewidth=1.5)
    ax.axhline(lower, color='blue', linestyle='-', linewidth=1.5)

    ax.set_ylabel('thickness std')
    ax.set_xlabel('wafer Id')
    ax.set_xticks(range(1, len(wafer_cols) + 1))
    ax.set_xticklabels(wafer_cols, rotation=45)
    for tick_label in ax.get_xticklabels():
        tick_label.set_color('red' if tick_label.get_text() in diff_wafers else 'black')
    fig.tight_layout()
    return fig

def plot_anova_chart(df_waf, target='Prerun1'):
    df_sorted = anova_pro(df_waf, target=target)
    
    fig, ax1 = plt.subplots(figsize=(8.5, 4.4))
    ax2 = ax1.twinx()
    x = np.arange(len(df_sorted))

    bars = ax1.bar(x, df_sorted['f_val'], color='skyblue', edgecolor='black',
                   linewidth=1.2, width=0.5, label='F-통계량')
    ax1.set_xticks(x)
    ax1.set_xticklabels(df_sorted['wafer'], rotation=90)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.set_axisbelow(True)

    ax1.bar_label(bars, fmt='%.2f', padding=1, fontsize=10)

    ax2.plot(x, df_sorted['p_val'], color='red', linewidth=2, label='p_val')
    ax2.set_ylim(-0.05, 1.05)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper center', title='범례')

    fig.tight_layout()
    return fig

def eda_table(df, max_show=40):
    rows = []
    for col in df.columns:
        s = df[col]
        uniq = s.dropna().unique().tolist()
        shown = uniq if len(uniq) <= max_show else uniq[:5] + ["..."]
        is_num = pd.api.types.is_numeric_dtype(s)
        rows.append({
            "column": col,
            "unique_count": len(uniq),
            "unique_values": str(shown),
            "mean": s.mean() if is_num else None,
            "std": s.std() if is_num else None,
            "min": s.min() if is_num else None,
            "max": s.max() if is_num else None,
        })
    return pd.DataFrame(rows).sort_values("unique_count")
#%% 2. wafer map
def wafer_map(df_waf, run="Run#1"):
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    sc = ax.scatter(
        df_waf["x"], df_waf["y"], c=df_waf[run],
        cmap="coolwarm", s=300, alpha=0.9, edgecolors="gray", linewidths=0.8
    )
    for _, r in df_waf.iterrows():
        ax.text(r["x"], r["y"], int(r["site"]), ha="center", va="center", fontsize=9, fontweight="bold")

    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.06)
    cb.set_label(f"{run} colorbar", fontsize=9)

    ax.set_xlim(-165, 165)
    ax.set_ylim(-165, 165)
    ax.set_xticks(range(-150, 151, 50))
    ax.set_yticks(range(-150, 151, 50))
    ax.set_aspect("equal")
    ax.grid(True, linestyle="-", alpha=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("X", fontsize=9)
    ax.set_ylabel("Y", fontsize=9)
    ax.set_title("Wafer Measurement Locations and Values", fontsize=11)
    plt.tight_layout()
    return fig

def interp_wafer(df_waf, run, n=100, r_max=145):
    g = np.linspace(-150, 150, n)
    X, Y = np.meshgrid(g, g)
    rbf = RBFInterpolator(df_waf[["x", "y"]].values, df_waf[run].values, kernel="thin_plate_spline")
    Z = rbf(np.c_[X.ravel(), Y.ravel()]).reshape(X.shape)
    Z[np.hypot(X, Y) > r_max] = np.nan
    return X, Y, Z

#%% 3.웨이퍼 Heatmap
def heatmap_grid(df_waf, runs, fixed=True, vmin=3000, vmax=3900):
    ncol = min(5, len(runs))
    nrow = int(np.ceil(len(runs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3 * ncol, 3 * nrow + (0.8 if fixed else 0)), squeeze=False)
    
    for ax in axes.flat[len(runs):]:
        ax.axis("off")

    for ax, run in zip(axes.flat, runs):
        X, Y, Z = interp_wafer(df_waf, run)
        kw = dict(vmin=vmin, vmax=vmax) if fixed else {}
        im = ax.pcolormesh(X, Y, Z, cmap="coolwarm", shading="auto", **kw)
        ax.set_title(f"{run}:{int(df_waf[run].mean())}", fontsize=9)
        ax.set_xlim(-150, 150)
        ax.set_ylim(-150, 150)
        ax.set_aspect("equal")
        ax.set_xticks([-100, 0, 100])
        ax.set_yticks(range(-150, 151, 50))
        ax.tick_params(labelsize=7)
        if not fixed:
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=6)

    fig.tight_layout()
    if fixed:
        fig.subplots_adjust(top=0.88)
        cax = fig.add_axes([0.3, 0.94, 0.4, 0.025])
        cb = fig.colorbar(plt.cm.ScalarMappable(Normalize(vmin, vmax), "coolwarm"), cax=cax, orientation="horizontal")
        cb.set_ticks(range(3000, 3901, 200))
        cb.ax.xaxis.set_ticks_position("top")
        cb.ax.tick_params(labelsize=7)
        cb.ax.set_title("Measurement Value (Range: 2800 - 4000)", fontsize=9, pad=3)
    return fig

def contour_grid(df_waf, runs):
    ncol = min(5, len(runs))
    nrow = int(np.ceil(len(runs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 4.4 * nrow), squeeze=False)
    for ax in axes.flat[len(runs):]:
        ax.axis("off")

    for i, (ax, run) in enumerate(zip(axes.flat, runs)):
        X, Y, Z = interp_wafer(df_waf, run, n=120)
        cf = ax.contourf(X, Y, Z, levels=20, cmap="RdYlBu_r")
        cl = ax.contour(X, Y, Z, levels=cf.levels, colors="k", linewidths=0.6)
        ax.clabel(cl, cl.levels[::2], fontsize=6, fmt="%d")
        ax.scatter(df_waf["x"], df_waf["y"], c="white", s=6, label="Measurement Points")
        ax.add_patch(plt.Circle((0, 0), 150, fill=False, ls="--", color="gray", lw=0.8))
        ax.set_xlim(-150, 150)
        ax.set_ylim(-200, 200)
        ax.set_aspect("equal")
        ax.set_xticks(range(-150, 151, 50))
        ax.set_yticks(range(-200, 201, 50))
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.5)
        ax.set_title(f"{run} Wafer Thickness (PECVD)", fontsize=9)
        ax.set_xlabel("X Position (mm)", fontsize=7)
        ax.set_ylabel("Y Position (mm)", fontsize=7)
        if i == len(runs) - 1:
            ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    return fig
#%% 5.cpk
#df_pecvd, df_waf, df_recipe=load_data()
TRACK_TAGS = ['Si2H6', 'N2O', 'TN2', 'Pressure', 'Power', 'Temp']

def tracking_diagnosis(df_recipe, tol_pct, skip_sec=3, skip_end=1):
    """웨이퍼 x 태그별 셋포인트 추종 진단 (증착 구간, 시작 skip_sec초 / 끝 skip_end초 제외)
    판정: 이탈 3초 이상=조치, 이탈 1~2초 / 마지막 구간 이탈 / 오프셋·구간 변화가 허용오차의 절반 초과=주의, 그 외 정상"""
    d = df_recipe[df_recipe['rep_Si2H6'] > 0].copy()
    d['t'] = d.groupby('WaferNo', sort=False).cumcount()
    rows = []
    for w, g in d.groupby('WaferNo', sort=False):
        last_t = g['t'].max()
        for tag in TRACK_TAGS:
            sp, fl = g[f'rep_{tag}'].astype(float), g[f'flow_{tag}'].astype(float)
            tol = abs(sp) * tol_pct[tag] / 100
            dev_all = fl - sp
            out_all = (dev_all.abs() > tol).to_numpy()
            body = (g['t'] <= last_t - skip_end).to_numpy()
            settle = int(np.nonzero(out_all & body)[0].max()) + 1 if (out_all & body).any() else 0
            end_out = bool(out_all[~body].any()) if skip_end > 0 else False
            m = (g['t'] >= skip_sec) & (g['t'] <= last_t - skip_end)
            f, s_, dv, tl = fl[m], sp[m], dev_all[m], tol[m]
            sp0 = float(s_.mean())
            off, std = float(dv.mean()), float(f.std(ddof=1))
            drift = float(f.iloc[-1] - f.iloc[0])
            n_out = int((dv.abs() > tl).sum())
            half = tol_pct[tag] / 2
            if n_out >= 3:
                verdict, why = '조치', f'허용오차 이탈 {n_out}초'
            elif n_out > 0:
                verdict, why = '주의', f'일시 이탈 {n_out}초'
            elif end_out:
                verdict, why = '주의', '마지막 구간 이탈(스텝 전환 추정)'
            elif abs(off) / sp0 * 100 > half:
                verdict, why = '주의', '평균 치우침'
            elif abs(drift) / sp0 * 100 > half:
                verdict, why = '주의', f'구간 내 변화 {drift:+.1f}'
            else:
                verdict, why = '정상', '변동 없음(분해능 이하)' if std == 0 else ''
            rows.append({'WaferNo': w, '태그': tag, '셋포인트': sp0, '평균 오프셋': off,
                         '오프셋(%)': off / sp0 * 100, 'std': std, '구간 변화': drift,
                         '이탈 초수': n_out, '안정화 시간(s)': settle, '판정': verdict, '사유': why})
    return pd.DataFrame(rows)

def tracking_matrix(diag):
    """웨이퍼(행) x 태그(열) 판정 표"""
    order = list(dict.fromkeys(diag['WaferNo']))
    return diag.pivot(index='WaferNo', columns='태그', values='판정').reindex(index=order, columns=TRACK_TAGS)


#%% 6. 레시피 상관계수
def corr_heatmap(df_recipe):
    """레시피 셋포인트(rep_*)와 웨이퍼 결과(waf_mean, waf_uniformity)의 상관계수 히트맵"""
    cols = [c for c in df_recipe.columns if c.startswith('rep_')] + ['waf_mean', 'waf_uniformity']
    corr = df_recipe[cols].astype(float).corr()

    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(corr.values, cmap='Blues',
                   vmin=corr.values.min(), vmax=corr.values.max())

    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90)
    ax.set_yticklabels(cols)
    for s in ax.spines.values():
        s.set_visible(False)

    # 칸 안에 숫자 표시 (진한 칸은 흰 글씨, 연한 칸은 어두운 글씨)
    for i in range(len(cols)):
        for j in range(len(cols)):
            r, g, b, _ = im.cmap(im.norm(corr.iat[i, j]))
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            ax.text(j, i, f'{corr.iat[i, j]:.2f}', ha='center', va='center',
                    color='.15' if lum > 0.408 else 'w', fontsize=11)

    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.outline.set_visible(False)
    fig.tight_layout()
    return fig

#%% 7. OLS 실제값 vs 예측값 산점도
def OLS_pro(df, target):
    #df=df_recipe
    scaler=StandardScaler()
    y=df[target]
    x=df.drop(['WaferNo',target], axis=1)
    X_scaled=pd.DataFrame(scaler.fit_transform(x),
                          columns=x.columns, index=x.index) #데이터 정규화
    #df_wafer_setpoint.info()

    X_final=sm.add_constant(X_scaled) #r2 왜곡 방지 위해 상수항 추가

    model=sm.OLS(y, X_final) #OLS 모델 학습
    results=model.fit()
    
    y_pred=results.fittedvalues
    print(results, type(results))
    
    dic_X={}
    dic_X['WaferNo']=df['WaferNo'].to_list()
    for col in x.columns:
        dic_X[col]=x[col].to_list()
    df_X=pd.DataFrame(dic_X)
    df_result = pd.DataFrame({
        'Actual_y': y,
        'Predicted_y': results.fittedvalues,
        'diff': (y - results.fittedvalues) / y * 100
    })
    df_result=pd.concat([df_result, df_X], axis=1)
    df_final=df_result.drop_duplicates()
    df_result=df_final.sort_values(by='Actual_y')
    
    vif_data=pd.DataFrame()
    vif_data['feature']=X_final.columns
    vif_data['VIF']=[variance_inflation_factor(X_final,i)
                     for i in range(len(X_final.columns))]
    print(vif_data.sort_values(by='VIF', ascending=False))
    coeff_df=pd.DataFrame({
        'Coefficient':results.params,
        'Std. Error': results.bse,          # error -> Error
        't-value': results.tvalues,
        'P-value': results.pvalues})
    coeff_df = coeff_df.sort_values('Coefficient', ascending=False)   # 추가
    return results.summary(), df_result, coeff_df, results.rsquared



def plot_ols(df_result, coeff_df, target, r2):
    """왼쪽: 실제값 vs 예측값 산점도(+ y=x 기준선), 오른쪽: 표준화 계수(영향도) 막대그래프"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5))

    # 3) 모델이 얼마나 잘 맞췄나?
    actual, pred = df_result['Actual_y'], df_result['Predicted_y']
    ax1.scatter(actual, pred, color='blue', edgecolors='black', s=150, linewidths=1, zorder=3)
    lo, hi = actual.min(), actual.max()
    ax1.plot([lo, hi], [lo, hi], color='red', linestyle='--', linewidth=2.5, zorder=2)
    ax1.set_xlabel(f'Actual {target}')
    ax1.set_ylabel(f'Predicted {target}')
    ax1.set_title(f'3) 모델이 얼마나 잘 맞췄나? (R2: {r2:.3f})', fontsize=12)

    # 4) 어떤 인자가 가장 중요한가 (const 제외, 큰 값이 위로 오도록 오름차순 정렬 후 barh)
    coef = coeff_df['Coefficient'].drop('const', errors='ignore').sort_values()
    ax2.barh(coef.index, coef.values, color='skyblue', height=0.5)
    ax2.set_xlabel('Coefficient Value')
    ax2.set_title('4) 어떤 인자가 가장 중요한가 (Standardized Coef)', fontsize=12)

    fig.tight_layout()
    return fig

#%% 8. 시계열 자료
def plot_wafer_series(df_recipe, prefix='rep_'):
    """웨이퍼별 시계열(웨이퍼마다 subplot 1개). prefix='rep_' -> setpoint, 'flow_' -> flow"""
    cols = [c for c in df_recipe.columns if c.startswith(prefix)]
    groups = list(df_recipe.groupby('WaferNo'))          # 웨이퍼 번호는 문자열 정렬(1,10,11,...,2,3...)
    ncol = 3
    nrow = int(np.ceil(len(groups) / ncol))

    # 레이아웃을 inch 단위로 직접 지정 (칸 크기·간격·여백을 example과 동일하게)
    W = 11.6                      # 그림 폭
    ax_h, row_pitch = 1.24, 1.95  # subplot 높이 / 행 간격(위쪽 선 ~ 다음 행 위쪽 선)
    top_in, bottom_in = 1.2, 0.65 # 위(범례 자리) / 아래(x 눈금 자리) 여백
    H = top_in + row_pitch * (nrow - 1) + ax_h + bottom_in

    fig, axes = plt.subplots(nrow, ncol, figsize=(W, H), squeeze=False)
    fig.subplots_adjust(left=0.054, right=0.918,
                        top=1 - top_in / H, bottom=bottom_in / H,
                        wspace=0.244, hspace=(row_pitch - ax_h) / ax_h)
    for ax in axes.flat[len(groups):]:
        ax.axis('off')

    for ax, (w, g) in zip(axes.flat, groups):
        x = np.arange(len(g))
        for c in cols:
            ax.plot(x, g[c].values, label=c)
        ax.set_title(w, fontsize=10)
        ax.tick_params(labelsize=10)

    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=len(cols), fontsize=14)   # 범례 글씨 키움
    return fig


def plot_setpoint_flow(df_recipe):
    """전체 시간 흐름에서 setpoint(recipe)와 실제 flow를 겹쳐서 비교 (6개 항목)"""
    rep_cols = [c for c in df_recipe.columns if c.startswith('rep_')]
    flow_cols = [c for c in df_recipe.columns if c.startswith('flow_')]

    df = df_recipe.reset_index(drop=True)
    x = np.arange(len(df))
    wafer = df['WaferNo'].astype(str)
    start = wafer.ne(wafer.shift()).values                # 웨이퍼가 바뀌는 지점
    ticks, labels = x[start], wafer[start].tolist()

    fig, axes = plt.subplots(3, 2, figsize=(12, 7.5), squeeze=False)
    for ax, rc, fc in zip(axes.flat, rep_cols, flow_cols):
        ax.plot(x, df[rc], color='C0', drawstyle='steps-post', label='setpoint(recipe)')
        ax.plot(x, df[fc], color='C1', alpha=0.5, label='flow')
        ax.set_title(rc, fontsize=11)
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, rotation=45)
        ax.tick_params(labelsize=10)

    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=2, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig


def plot_flow_wafer(df_recipe, wafers):
    """선택한 웨이퍼들의 flow 시계열(실선, 왼쪽 축) + 웨이퍼 두께 평균(점선, 오른쪽 축)"""
    flow_cols = [c for c in df_recipe.columns if c.startswith('flow_')]
    colors = ['blue', 'green', 'orange', 'red', 'purple', 'brown']

    fig, axes = plt.subplots(3, 2, figsize=(12, 13.5), squeeze=False)
    for ax, col in zip(axes.flat, flow_cols):
        ax2 = ax.twinx()
        for w, color in zip(wafers, colors):
            g = df_recipe[df_recipe['WaferNo'] == w]
            x = np.arange(len(g))
            ax.plot(x, g[col].values, color=color, label=f'run#{w}')
            ax2.plot([0, len(g) - 1], [g['waf_mean'].iloc[0]] * 2,
                     color=color, ls='--', alpha=0.6, label=f'run#{w}')
        ax.set_title(col, fontsize=12)
        ax.set_ylabel('flow Value', color='blue')
        ax.tick_params(axis='y', colors='blue')
        ax2.set_ylabel('mean', color='orange')
        ax2.tick_params(axis='y', colors='orange')
        ax2.legend(loc='lower right')

    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=len(wafers), fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


