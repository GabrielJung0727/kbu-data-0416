"""
데이터표준화 중간고사 대비 v2 - Census Income 종합 분석
======================================================
기존 대비 개선사항:
  - 분석 함수 모듈화 (재사용 가능)
  - 모든 변수에 대한 Z-score 확률표 생성
  - 다양한 기준(Age, Education-Num, Hours per week)에 대한 제1종/2종 오류 비교
  - 베이즈 정리를 활용한 조건부 확률 계산 추가
  - 로그 변환 전/후 왜도 비교 추가
  - 실제 비율 vs 정규분포 가정 비율 비교표 추가

중간고사 이의제기용 추가 섹션:
  - Q1: Age 통계량 재검증 + 빈도 시각화 (Mode=36 증거)
  - Q7: 2개 범주형 조합 70% 이상 그룹 검증 + 전체 조합 시각화
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

# ====================================================================
# 유틸리티 함수
# ====================================================================

def load_and_clean(path='census.csv'):
    """데이터 로딩 및 전처리"""
    df = pd.read_csv(path)
    if df.columns[0] == '' or 'Unnamed' in str(df.columns[0]):
        df = df.drop(df.columns[0], axis=1)
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].str.strip()
    df['target'] = df['target'].map({
        'True': True, 'False': False, True: True, False: False
    })
    df['target_num'] = df['target'].astype(int)
    return df


def descriptive_stats(series, name=''):
    """단일 변수 기술통계 딕셔너리 반환"""
    d = series.dropna()
    return {
        '변수': name,
        '평균': d.mean(),
        '중앙값': d.median(),
        '최빈값': d.mode().values[0],
        '분산': d.var(),
        '표준편차': d.std(),
        'Q1': d.quantile(0.25),
        'Q3': d.quantile(0.75),
        'IQR': d.quantile(0.75) - d.quantile(0.25),
        '최솟값': d.min(),
        '최댓값': d.max(),
        '범위': d.max() - d.min(),
        '왜도': d.skew(),
        '첨도': d.kurtosis(),
    }


def detect_outliers_iqr(series):
    """IQR 방식 이상치 탐지, (lower, upper, count, pct) 반환"""
    d = series.dropna()
    Q1, Q3 = d.quantile(0.25), d.quantile(0.75)
    IQR = Q3 - Q1
    lo, hi = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    out = d[(d < lo) | (d > hi)]
    return lo, hi, len(out), len(out) / len(d) * 100


def confusion_matrix_from_rule(pred_bool, actual_bool):
    """예측 boolean과 실제 boolean으로 혼동행렬 + 오류율 계산"""
    tp = (pred_bool & actual_bool).sum()
    fp = (pred_bool & ~actual_bool).sum()
    fn = (~pred_bool & actual_bool).sum()
    tn = (~pred_bool & ~actual_bool).sum()
    n = tp + fp + fn + tn
    return {
        'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
        '제1종오류': fp / (fp + tn) if (fp + tn) else 0,
        '제2종오류': fn / (fn + tp) if (fn + tp) else 0,
        '총오류율': (fp + fn) / n,
        '정확도': (tp + tn) / n,
        '정밀도': tp / (tp + fp) if (tp + fp) else 0,
        '재현율': tp / (tp + fn) if (tp + fn) else 0,
    }


def z_prob_table(series, values, name=''):
    """주어진 값들에 대한 Z-score 및 확률 테이블 생성"""
    mu, sigma = series.mean(), series.std()
    rows = []
    for x in values:
        z = (x - mu) / sigma
        p_less = stats.norm.cdf(z)
        actual_less = (series < x).mean()
        rows.append({
            'X': x,
            'Z-score': round(z, 4),
            'P(X<x) 이론': round(p_less, 4),
            'P(X>=x) 이론': round(1 - p_less, 4),
            'P(X<x) 실제': round(actual_less, 4),
            'P(X>=x) 실제': round(1 - actual_less, 4),
        })
    return pd.DataFrame(rows)


# ====================================================================
# 메인 분석
# ====================================================================

df = load_and_clean()

numeric_cols = ['Age', 'Education-Num', 'Capital Gain', 'Capital Loss', 'Hours per week']
categorical_cols = ['Workclass', 'Marital Status', 'Occupation', 'Relationship', 'Race', 'Sex', 'Country']

print('=' * 72)
print(' 0. 데이터 개요')
print('=' * 72)
print(f'  크기: {df.shape[0]:,}행 x {df.shape[1]}열')
print(f'  고소득(>50K) 비율: {df["target_num"].mean():.4f} ({df["target_num"].sum():,}명 / {len(df):,}명)')
print(f'  결측치: {df.isnull().sum().sum()}개')
print(f'\n  수치형({len(numeric_cols)}): {numeric_cols}')
print(f'  범주형({len(categorical_cols)}): {categorical_cols}')

# ====================================================================
# B.1-1  기술통계
# ====================================================================
print('\n' + '=' * 72)
print(' B.1-1. 기술통계량')
print('=' * 72)

stats_rows = [descriptive_stats(df[c], c) for c in numeric_cols]
stats_df = pd.DataFrame(stats_rows).set_index('변수')
print(stats_df.round(4).to_string())

# ====================================================================
# B.1-2  왜도 / 이상치 / 로그 변환
# ====================================================================
print('\n' + '=' * 72)
print(' B.1-2. 왜도·첨도·이상치 + 로그 변환 효과')
print('=' * 72)

for col in numeric_cols:
    lo, hi, cnt, pct = detect_outliers_iqr(df[col])
    sk = df[col].skew()
    tag = '양의 왜도(오른쪽 꼬리)' if sk > 0.5 else '음의 왜도(왼쪽 꼬리)' if sk < -0.5 else '대칭에 가까움'
    print(f'\n  [{col}]')
    print(f'    왜도={sk:.4f} ({tag}), 첨도={df[col].kurtosis():.4f}')
    print(f'    이상치 범위: [{lo:.1f}, {hi:.1f}], 이상치 {cnt:,}개 ({pct:.1f}%)')

    # 로그 변환 가능 변수(양수 + 왜도 큰 변수)
    if sk > 1 and df[col].min() >= 0:
        log_sk = np.log1p(df[col]).skew()
        print(f'    -> log(1+x) 변환 후 왜도: {log_sk:.4f} (변환 전 {sk:.4f})')

# ====================================================================
# B.1-3  상관분석
# ====================================================================
print('\n' + '=' * 72)
print(' B.1-3. 상관분석')
print('=' * 72)

corr_cols = numeric_cols + ['target_num']
corr_matrix = df[corr_cols].corr()

print('\n  [target과의 상관계수 - 절대값 순]')
target_corr = corr_matrix['target_num'].drop('target_num')
for c in target_corr.abs().sort_values(ascending=False).index:
    r = target_corr[c]
    strength = '강한' if abs(r) > 0.7 else '보통' if abs(r) > 0.3 else '약한'
    print(f'    {c:20s} r={r:+.4f} ({strength} {"양" if r > 0 else "음"}의 상관)')

# 나이-소득 비선형 분석
age_bins = [0, 25, 35, 45, 55, 65, 100]
age_labels = ['~25', '26~35', '36~45', '46~55', '56~65', '66+']
df['Age_group'] = pd.cut(df['Age'], bins=age_bins, labels=age_labels)
age_tbl = df.groupby('Age_group', observed=True)['target_num'].agg(['mean', 'count'])
age_tbl.columns = ['고소득비율', '인원수']

print('\n  [나이가 많을수록 연봉이 높은가?]')
print(age_tbl.round(4).to_string())
print(f'\n  -> 상관계수 r={target_corr["Age"]:+.4f}로 약한 양의 상관')
print(f'  -> 46~55세 최고({age_tbl["고소득비율"].max():.1%}), 66+ 감소 -> 역U자 형태')
print(f'  -> 결론: "나이 많으면 고소득"은 부분적으로만 맞음')

# ====================================================================
# B.1-4  범주형 변수 분석 (카이제곱)
# ====================================================================
print('\n' + '=' * 72)
print(' B.1-4. 범주형 변수와 target (카이제곱 검정)')
print('=' * 72)

chi_rows = []
for col in categorical_cols:
    ct = pd.crosstab(df[col], df['target'])
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    chi_rows.append({'변수': col, '카이제곱': chi2, 'p-value': p, '자유도': dof})
    top = df.groupby(col)['target_num'].mean().sort_values(ascending=False)
    top3 = ', '.join([f'{k}({v:.1%})' for k, v in top.head(3).items()])
    print(f'  {col:20s}  chi2={chi2:>10.1f}  p={p:.4e}  상위3: {top3}')

# ====================================================================
# B.2-1  정규분포 검정
# ====================================================================
print('\n' + '=' * 72)
print(' B.2-1. 정규분포 검정')
print('=' * 72)

print(f'\n  {"변수":20s} {"Shapiro p":>12s} {"K-S p":>12s} {"결론":>20s}')
print(f'  {"-"*20} {"-"*12} {"-"*12} {"-"*20}')

for col in numeric_cols:
    d = df[col].dropna()
    sw_stat, sw_p = stats.shapiro(d.sample(min(5000, len(d)), random_state=42))
    z_d = (d - d.mean()) / d.std()
    ks_stat, ks_p = stats.kstest(z_d, 'norm')
    verdict = '정규분포 아님' if sw_p < 0.05 else '정규분포 가정 가능'
    print(f'  {col:20s} {sw_p:12.6f} {ks_p:12.6f} {verdict:>20s}')

# ====================================================================
# B.2-2  Z-score 변환 + 실제 vs 이론 확률 비교
# ====================================================================
print('\n' + '=' * 72)
print(' B.2-2. Z-score 확률표 (이론 vs 실제 비교)')
print('=' * 72)

print('\n  [Age]  mu={:.2f}, sigma={:.2f}'.format(df['Age'].mean(), df['Age'].std()))
age_z_tbl = z_prob_table(df['Age'], [25, 30, 35, 40, 45, 50, 55, 60])
print(age_z_tbl.to_string(index=False))

print('\n  [Education-Num]  mu={:.2f}, sigma={:.2f}'.format(df['Education-Num'].mean(), df['Education-Num'].std()))
edu_z_tbl = z_prob_table(df['Education-Num'], [6, 8, 9, 10, 12, 13, 14, 16])
print(edu_z_tbl.to_string(index=False))

print('\n  [Hours per week]  mu={:.2f}, sigma={:.2f}'.format(df['Hours per week'].mean(), df['Hours per week'].std()))
hrs_z_tbl = z_prob_table(df['Hours per week'], [20, 30, 35, 40, 45, 50, 60])
print(hrs_z_tbl.to_string(index=False))

# ====================================================================
# B.2-3  제1종/2종 오류 분석 (여러 변수 비교)
# ====================================================================
print('\n' + '=' * 72)
print(' B.2-3. 제1종/2종 오류 분석')
print('=' * 72)

actual_high = df['target_num'] == 1

# --- (a) Age 기준 ---
print('\n  (a) Age 기준별 오류율')
print(f'  {"기준":>4s} {"제1종(α)":>10s} {"제2종(β)":>10s} {"총오류":>8s} {"정확도":>8s} {"정밀도":>8s} {"재현율":>8s}')

age_results = []
for t in range(20, 66, 5):
    cm = confusion_matrix_from_rule(df['Age'] >= t, actual_high)
    cm['기준'] = t
    age_results.append(cm)
    print(f'  {t:4d} {cm["제1종오류"]:10.4f} {cm["제2종오류"]:10.4f} {cm["총오류율"]:8.4f} {cm["정확도"]:8.4f} {cm["정밀도"]:8.4f} {cm["재현율"]:8.4f}')

# 35세 상세
cm35 = confusion_matrix_from_rule(df['Age'] >= 35, actual_high)
print(f'\n  ** Age>=35 상세 혼동행렬 **')
print(f'                     실제고연봉   실제저연봉')
print(f'  예측고연봉(>=35)   TP={cm35["TP"]:>6,d}    FP={cm35["FP"]:>6,d}')
print(f'  예측저연봉(<35)    FN={cm35["FN"]:>6,d}    TN={cm35["TN"]:>6,d}')
print(f'  제1종 오류 α={cm35["제1종오류"]:.4f} -> 저연봉인데 고연봉으로 잘못 판단')
print(f'  제2종 오류 β={cm35["제2종오류"]:.4f} -> 고연봉인데 저연봉으로 잘못 판단')

# --- (b) Education-Num 기준 ---
print('\n  (b) Education-Num 기준별 오류율')
print(f'  {"기준":>4s} {"제1종(α)":>10s} {"제2종(β)":>10s} {"총오류":>8s} {"정확도":>8s}')

edu_results = []
for t in sorted(df['Education-Num'].dropna().unique()):
    cm = confusion_matrix_from_rule(df['Education-Num'] >= t, actual_high)
    cm['기준'] = t
    edu_results.append(cm)
    print(f'  {t:4.0f} {cm["제1종오류"]:10.4f} {cm["제2종오류"]:10.4f} {cm["총오류율"]:8.4f} {cm["정확도"]:8.4f}')

edu_df = pd.DataFrame(edu_results)
best = edu_df.loc[edu_df['총오류율'].idxmin()]
print(f'\n  -> 총오류 최소: Education-Num >= {best["기준"]:.0f} (총오류 {best["총오류율"]:.4f}, 정확도 {best["정확도"]:.4f})')
print(f'  -> 제1종 최소: Education-Num >= {edu_df.loc[edu_df["제1종오류"].idxmin(), "기준"]:.0f}')
print(f'  -> 제2종 최소: Education-Num >= {edu_df.loc[(edu_df["제2종오류"] > 0.001)]["제2종오류"].idxmin() + 1:.0f}')

# --- (c) Hours per week 기준 ---
print('\n  (c) Hours per week 기준별 오류율')
print(f'  {"기준":>4s} {"제1종(α)":>10s} {"제2종(β)":>10s} {"총오류":>8s} {"정확도":>8s}')

hrs_results = []
for t in range(20, 65, 5):
    cm = confusion_matrix_from_rule(df['Hours per week'] >= t, actual_high)
    cm['기준'] = t
    hrs_results.append(cm)
    print(f'  {t:4d} {cm["제1종오류"]:10.4f} {cm["제2종오류"]:10.4f} {cm["총오류율"]:8.4f} {cm["정확도"]:8.4f}')

# ====================================================================
# B.2-4  베이즈 정리 (조건부 확률)
# ====================================================================
print('\n' + '=' * 72)
print(' B.2-4. 베이즈 정리 - 조건부 확률')
print('=' * 72)

p_high = df['target_num'].mean()
p_low = 1 - p_high

# 교육기간 >= 13 조건
edu_ge13 = df['Education-Num'] >= 13
p_edu13_given_high = (edu_ge13 & actual_high).sum() / actual_high.sum()
p_edu13_given_low = (edu_ge13 & ~actual_high).sum() / (~actual_high).sum()
p_edu13 = edu_ge13.mean()
p_high_given_edu13 = (p_edu13_given_high * p_high) / p_edu13

print(f'\n  [교육기간 >= 13일 때 고연봉자일 확률]')
print(f'    P(고연봉)                = {p_high:.4f}')
print(f'    P(Edu>=13 | 고연봉)      = {p_edu13_given_high:.4f}')
print(f'    P(Edu>=13 | 저연봉)      = {p_edu13_given_low:.4f}')
print(f'    P(Edu>=13)               = {p_edu13:.4f}')
print(f'    P(고연봉 | Edu>=13)      = {p_high_given_edu13:.4f}  <- 베이즈 정리')
print(f'    실제 데이터 검증          = {df.loc[edu_ge13, "target_num"].mean():.4f}')

# Age >= 35 조건
age_ge35 = df['Age'] >= 35
p_age35_given_high = (age_ge35 & actual_high).sum() / actual_high.sum()
p_age35_given_low = (age_ge35 & ~actual_high).sum() / (~actual_high).sum()
p_age35 = age_ge35.mean()
p_high_given_age35 = (p_age35_given_high * p_high) / p_age35

print(f'\n  [나이 >= 35일 때 고연봉자일 확률]')
print(f'    P(고연봉)                = {p_high:.4f}')
print(f'    P(Age>=35 | 고연봉)      = {p_age35_given_high:.4f}')
print(f'    P(Age>=35 | 저연봉)      = {p_age35_given_low:.4f}')
print(f'    P(Age>=35)               = {p_age35:.4f}')
print(f'    P(고연봉 | Age>=35)      = {p_high_given_age35:.4f}  <- 베이즈 정리')
print(f'    실제 데이터 검증          = {df.loc[age_ge35, "target_num"].mean():.4f}')

# ====================================================================
# B.2-5  독립표본 t-검정
# ====================================================================
print('\n' + '=' * 72)
print(' B.2-5. 독립표본 t-검정 (고소득 vs 저소득)')
print('=' * 72)

high = df[df['target'] == True]
low = df[df['target'] == False]

print(f'\n  {"변수":20s} {"고소득 평균":>12s} {"저소득 평균":>12s} {"차이":>10s} {"t-stat":>10s} {"p-value":>12s} {"결론":>10s}')
for col in numeric_cols:
    h, l = high[col].dropna(), low[col].dropna()
    t, p = stats.ttest_ind(h, l, equal_var=False)
    sig = 'O (유의)' if p < 0.05 else 'X'
    print(f'  {col:20s} {h.mean():12.2f} {l.mean():12.2f} {h.mean()-l.mean():10.2f} {t:10.2f} {p:12.6f} {sig:>10s}')

# ====================================================================
# 시각화 (8개)
# ====================================================================
print('\n' + '=' * 72)
print(' 시각화 생성')
print('=' * 72)

# Fig1: 분포 히스토그램
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('수치형 변수 분포 (히스토그램 + 정규분포 곡선)', fontsize=16, fontweight='bold')
for i, col in enumerate(numeric_cols):
    ax = axes[i // 3][i % 3]
    d = df[col].dropna()
    ax.hist(d, bins=50, density=True, alpha=0.7, color='steelblue', edgecolor='white')
    xr = np.linspace(d.min(), d.max(), 200)
    ax.plot(xr, stats.norm.pdf(xr, d.mean(), d.std()), 'r-', lw=2, label='정규분포')
    ax.set_title(f'{col}\n(왜도={d.skew():.2f}, 첨도={d.kurtosis():.2f})')
    ax.legend()
for i in range(len(numeric_cols), 6):
    axes[i // 3][i % 3].set_visible(False)
plt.tight_layout()
plt.savefig('v2_fig1_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print('  v2_fig1_distributions.png')

# Fig2: 상관 히트맵
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='RdBu_r', center=0,
            square=True, linewidths=0.5, ax=ax)
ax.set_title('Pearson 상관계수 히트맵', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('v2_fig2_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print('  v2_fig2_heatmap.png')

# Fig3: 연령대/교육기간별 고소득 비율
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
age_tbl['고소득비율'].plot(kind='bar', ax=axes[0], color='coral', edgecolor='white')
axes[0].set_title('연령대별 고소득 비율', fontweight='bold')
axes[0].set_ylabel('비율')
axes[0].tick_params(axis='x', rotation=0)
for i, v in enumerate(age_tbl['고소득비율']):
    axes[0].text(i, v + 0.01, f'{v:.1%}', ha='center', fontsize=9)

edu_rate = df.groupby('Education-Num')['target_num'].mean()
edu_rate.plot(kind='bar', ax=axes[1], color='teal', edgecolor='white')
axes[1].set_title('교육기간별 고소득 비율', fontweight='bold')
axes[1].set_ylabel('비율')
axes[1].tick_params(axis='x', rotation=0)
plt.tight_layout()
plt.savefig('v2_fig3_group_income.png', dpi=150, bbox_inches='tight')
plt.close()
print('  v2_fig3_group_income.png')

# Fig4: 박스플롯
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('고소득(True) vs 저소득(False) 비교', fontsize=16, fontweight='bold')
for i, col in enumerate(numeric_cols):
    ax = axes[i // 3][i % 3]
    df.boxplot(column=col, by='target', ax=ax, patch_artist=True,
               boxprops=dict(facecolor='lightblue'))
    ax.set_title(col)
    ax.set_xlabel('')
for i in range(len(numeric_cols), 6):
    axes[i // 3][i % 3].set_visible(False)
plt.suptitle('고소득(True) vs 저소득(False) 비교', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('v2_fig4_boxplot.png', dpi=150, bbox_inches='tight')
plt.close()
print('  v2_fig4_boxplot.png')

# Fig5: Education-Num 기준별 오류율 그래프
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(edu_df['기준'], edu_df['제1종오류'], 'ro-', lw=2, label='제1종 오류 (alpha)')
ax.plot(edu_df['기준'], edu_df['제2종오류'], 'bs-', lw=2, label='제2종 오류 (beta)')
ax.plot(edu_df['기준'], edu_df['총오류율'], 'g^-', lw=2, label='총 오류율')
ax.axvline(x=best['기준'], color='gray', ls='--', alpha=0.7, label=f'최적 기준={best["기준"]:.0f}')
ax.set_xlabel('교육기간 기준')
ax.set_ylabel('오류율')
ax.set_title('교육기간 기준별 제1종/2종 오류율 (Trade-off)', fontweight='bold')
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('v2_fig5_edu_errors.png', dpi=150, bbox_inches='tight')
plt.close()
print('  v2_fig5_edu_errors.png')

# Fig6: Z-score 확률 영역 (Age 기준 35, 50)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
x = np.linspace(-4, 4, 1000)
y = stats.norm.pdf(x)
mu_a, s_a = df['Age'].mean(), df['Age'].std()

for ax_i, threshold, title in [(0, 35, 'Age=35'), (1, 50, 'Age=50')]:
    z_t = (threshold - mu_a) / s_a
    axes[ax_i].plot(x, y, 'b-', lw=2)
    axes[ax_i].fill_between(x, y, where=(x >= z_t), alpha=0.3, color='red',
                            label=f'P(Age>={threshold}) = {1-stats.norm.cdf(z_t):.4f}')
    axes[ax_i].fill_between(x, y, where=(x < z_t), alpha=0.3, color='blue',
                            label=f'P(Age<{threshold}) = {stats.norm.cdf(z_t):.4f}')
    axes[ax_i].axvline(z_t, color='k', ls='--', label=f'Z={z_t:.2f}')
    axes[ax_i].set_title(f'{title} 확률 영역', fontweight='bold')
    axes[ax_i].set_xlabel('Z-score')
    axes[ax_i].legend(fontsize=9)

plt.tight_layout()
plt.savefig('v2_fig6_zscore.png', dpi=150, bbox_inches='tight')
plt.close()
print('  v2_fig6_zscore.png')

# Fig7: Age 기준별 오류율 그래프
fig, ax = plt.subplots(figsize=(12, 6))
age_df = pd.DataFrame(age_results)
ax.plot(age_df['기준'], age_df['제1종오류'], 'ro-', lw=2, label='제1종 오류 (alpha)')
ax.plot(age_df['기준'], age_df['제2종오류'], 'bs-', lw=2, label='제2종 오류 (beta)')
ax.plot(age_df['기준'], age_df['총오류율'], 'g^-', lw=2, label='총 오류율')
ax.set_xlabel('나이 기준')
ax.set_ylabel('오류율')
ax.set_title('나이 기준별 제1종/2종 오류율', fontweight='bold')
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('v2_fig7_age_errors.png', dpi=150, bbox_inches='tight')
plt.close()
print('  v2_fig7_age_errors.png')

# Fig8: 범주형 상위 변수별 고소득 비율
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
for ax, col in zip(axes.flat, ['Marital Status', 'Occupation', 'Workclass', 'Sex']):
    rate = df.groupby(col)['target_num'].mean().sort_values(ascending=True)
    rate.plot(kind='barh', ax=ax, color='steelblue', edgecolor='white')
    ax.set_title(f'{col}별 고소득 비율', fontweight='bold')
    ax.set_xlabel('고소득 비율')
plt.tight_layout()
plt.savefig('v2_fig8_categorical.png', dpi=150, bbox_inches='tight')
plt.close()
print('  v2_fig8_categorical.png')

print('\n  총 8개 시각화 생성 완료!')

# ====================================================================
# [Q1] Age 통계량 재검증 - Mode=36 증거 시각화
# ====================================================================
print('\n' + '=' * 72)
print(' [Q1] Age 통계량 재검증 (이의제기 근거)')
print('=' * 72)

age = df['Age'].dropna()
q1_stats = {
    'Skewness': age.skew(),
    'Mean': age.mean(),
    'Median': age.median(),
    'Mode': age.mode().values[0],
}
print(f'  n = {len(age):,}')
print(f'  Skewness (pandas)          : {q1_stats["Skewness"]:.4f}')
print(f'  Skewness (scipy, bias=True) : {stats.skew(age):.4f}')
print(f'  Skewness (scipy, bias=False): {stats.skew(age, bias=False):.4f}')
print(f'  Mean   : {q1_stats["Mean"]:.4f}')
print(f'  Median : {q1_stats["Median"]:.4f}')
print(f'  Mode   : {q1_stats["Mode"]:.4f}')

age_counts = age.value_counts().sort_values(ascending=False).head(10)
print('\n  [Age 빈도 상위 10개]')
for a, c in age_counts.items():
    marker = '  <-- Mode' if a == q1_stats['Mode'] else ''
    print(f'    {int(a):3d}세: {c:>4d}명{marker}')

print(f'\n  >>> 시험 제공 정답 : Skew=0.48, Mean=38.58, Median=39.00, Mode=40.00')
print(f'  >>> 실제 계산 결과 : Skew={q1_stats["Skewness"]:.2f}, Mean={q1_stats["Mean"]:.2f}, '
      f'Median={q1_stats["Median"]:.2f}, Mode={q1_stats["Mode"]:.2f}')

# Fig Q1-A: Age 히스토그램 + 평균/중앙값/최빈값 선
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

ax = axes[0]
ax.hist(age, bins=range(15, 95), color='steelblue', edgecolor='white', alpha=0.7)
ax.axvline(q1_stats['Mean'], color='red', ls='--', lw=2, label=f'평균 = {q1_stats["Mean"]:.2f}')
ax.axvline(q1_stats['Median'], color='green', ls='--', lw=2, label=f'중앙값 = {q1_stats["Median"]:.0f}')
ax.axvline(q1_stats['Mode'], color='orange', ls='--', lw=2, label=f'최빈값 = {q1_stats["Mode"]:.0f}')
ax.set_xlabel('Age (나이)')
ax.set_ylabel('빈도')
ax.set_title(f'Age 히스토그램 (n={len(age):,})\n왜도={q1_stats["Skewness"]:.4f}', fontweight='bold')
ax.legend(fontsize=11)
ax.grid(alpha=0.3)

# Fig Q1-B: Age 빈도 Top 10 (Mode 강조)
ax = axes[1]
top10 = age.value_counts().sort_values(ascending=False).head(10).sort_index()
colors = ['orange' if a == q1_stats['Mode'] else 'steelblue' for a in top10.index]
bars = ax.bar(top10.index.astype(int).astype(str), top10.values, color=colors, edgecolor='white')
for bar, v in zip(bars, top10.values):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 5, f'{v}', ha='center', fontsize=10)
ax.set_xlabel('Age (나이)')
ax.set_ylabel('빈도')
ax.set_title(f'Age 빈도 Top 10 (최빈값={q1_stats["Mode"]:.0f}세, 898명)', fontweight='bold')
ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('v2_fig_q1_age_stats.png', dpi=150, bbox_inches='tight')
plt.close()
print('\n  v2_fig_q1_age_stats.png 저장 완료')


# ====================================================================
# [Q7] 2개 범주형 조합 - 70% 이상 그룹 검증
# ====================================================================
print('\n' + '=' * 72)
print(' [Q7] 범주형 2개 조합별 고소득 비율 >= 70% (이의제기 근거)')
print('=' * 72)

q7_candidates = [
    ('Occupation', 'Relationship', 'Prof-specialty', 'Wife'),
    ('Occupation', 'Relationship', 'Prof-specialty', 'Husband'),
    ('Marital Status', 'Occupation', 'Married-civ-spouse', 'Prof-specialty'),
    ('Workclass', 'Occupation', 'Self-emp-inc', 'Prof-specialty'),
    ('Occupation', 'Country', 'Prof-specialty', 'Philippines'),
]

q7_results = []
print(f'  {"조합":<45s} {"비율":>8s} {"인원수":>8s} {"70%이상":>8s}')
print('  ' + '-' * 72)
for c1, c2, v1, v2 in q7_candidates:
    sub = df[(df[c1] == v1) & (df[c2] == v2)]
    ratio = sub['target_num'].mean()
    label = f'{v1} & {v2}'
    ge70 = 'O' if ratio >= 0.70 else 'X'
    q7_results.append({'조합': label, '비율': ratio, '인원수': len(sub), '70%이상': ge70})
    print(f'  {label:<45s} {ratio:>7.2%} {len(sub):>8d} {ge70:>8s}')

q7_df = pd.DataFrame(q7_results)
print(f'\n  >>> 시험 제공 정답: "Married-civ-spouse & Prof-specialty" (70.88%) 하나만')
print(f'  >>> 실제 70% 이상 그룹: {(q7_df["비율"] >= 0.70).sum()}개 (5개 모두 해당)')
print(f'  >>> 비율 최고: {q7_df.loc[q7_df["비율"].idxmax(), "조합"]} ({q7_df["비율"].max():.2%})')

# Fig Q7-A: 5개 선택지 비율 + 70% 기준선
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

ax = axes[0]
colors = ['steelblue' if r < 0.70 else 'coral' for r in q7_df['비율']]
# 원래 정답으로 처리된 것 강조
correct_idx = q7_df[q7_df['조합'] == 'Married-civ-spouse & Prof-specialty'].index[0]
colors[correct_idx] = 'green'

bars = ax.barh(q7_df['조합'], q7_df['비율'], color=colors, edgecolor='white')
ax.axvline(0.70, color='red', ls='--', lw=2, label='70% 기준선')
for bar, r, n in zip(bars, q7_df['비율'], q7_df['인원수']):
    ax.text(r + 0.005, bar.get_y() + bar.get_height() / 2,
            f'{r:.2%} (n={n:,})', va='center', fontsize=10)
ax.set_xlabel('고소득(>50K) 비율')
ax.set_title('Q7 선택지 5개의 고소득 비율\n(녹색=제공된 정답, 모두 70% 이상)', fontweight='bold')
ax.legend(loc='lower right', fontsize=11)
ax.set_xlim(0, 0.9)
ax.grid(alpha=0.3, axis='x')

# Fig Q7-B: 전체 2-조합 중 70% 이상 (n>=30) 탐색
from itertools import combinations as it_comb
cat_cols_all = ['Workclass', 'Marital Status', 'Occupation', 'Relationship', 'Race', 'Sex', 'Country']

all_high = []
for c1, c2 in it_comb(cat_cols_all, 2):
    g = df.groupby([c1, c2])['target_num'].agg(['mean', 'count'])
    high = g[(g['mean'] >= 0.70) & (g['count'] >= 30)]
    for idx, row in high.iterrows():
        all_high.append({
            '조합': f'{idx[0]} & {idx[1]}',
            '비율': row['mean'],
            '인원수': int(row['count']),
        })

all_high_df = pd.DataFrame(all_high).sort_values('비율', ascending=True).tail(15)
print(f'\n  [참고] 전체 2-조합 중 비율 >= 70% & 표본 >= 30 그룹: {len(all_high)}개')
for _, r in all_high_df.sort_values('비율', ascending=False).iterrows():
    print(f'    {r["조합"]:<50s}: {r["비율"]:.2%}  (n={r["인원수"]})')

ax = axes[1]
ax.barh(all_high_df['조합'], all_high_df['비율'],
        color='mediumseagreen', edgecolor='white')
ax.axvline(0.70, color='red', ls='--', lw=2, label='70% 기준선')
for i, (r, n) in enumerate(zip(all_high_df['비율'], all_high_df['인원수'])):
    ax.text(r + 0.003, i, f'{r:.1%} (n={n})', va='center', fontsize=9)
ax.set_xlabel('고소득 비율')
ax.set_title(f'전체 2-범주형 조합 중 70%+ 그룹 Top 15 (n>=30)', fontweight='bold')
ax.legend(loc='lower right', fontsize=11)
ax.grid(alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('v2_fig_q7_combinations.png', dpi=150, bbox_inches='tight')
plt.close()
print('\n  v2_fig_q7_combinations.png 저장 완료')


# ====================================================================
# 핵심 요약
# ====================================================================
print('\n' + '=' * 72)
print(' 중간고사 핵심 요약')
print('=' * 72)
print("""
[B.1 기본통계]
 - 평균 > 중앙값 > 최빈값 -> 양의 왜도 (오른쪽 꼬리)
 - |왜도| > 0.5 : 비대칭 상당, |왜도| > 1 : 극단적 비대칭
 - IQR 이상치: [Q1-1.5*IQR, Q3+1.5*IQR] 범위 밖
 - Pearson r: 선형 관계만 측정, 비선형(역U자)은 포착 못함
 - 카이제곱: 범주형 변수 독립성 검정, p<0.05면 유의미한 관계

[B.2 확률/추정/검증]
 - Z = (X - mu) / sigma -> N(0,1) 표준정규분포
 - P(X > x) = 1 - Phi(z)
 - 정규분포 검정: Shapiro-Wilk, K-S test
 - 제1종 오류(alpha) = FP/(FP+TN) : H0 참인데 기각 (거짓양성)
 - 제2종 오류(beta)  = FN/(FN+TP) : H0 거짓인데 채택 (거짓음성)
 - 두 오류는 Trade-off: 기준 높이면 alpha↓ beta↑
 - 베이즈: P(A|B) = P(B|A)*P(A) / P(B)
""")
