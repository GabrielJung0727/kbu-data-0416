"""
데이터표준화 중간고사 대비 - Census Income 데이터 분석
=====================================================
B.1 기본통계, 전처리, 상관분석
B.2 확률분포, Z-score, 가설검정(제1종/2종 오류)
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정 (macOS)
plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 0. 데이터 로딩
# ============================================================
df = pd.read_csv('census.csv')
# 첫 번째 컬럼(인덱스)이 불필요하면 제거
if df.columns[0] == '' or 'Unnamed' in str(df.columns[0]):
    df = df.drop(df.columns[0], axis=1)

# 문자열 컬럼의 공백 제거
for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].str.strip()

print("=" * 70)
print("0. 데이터 기본 정보")
print("=" * 70)
print(f"데이터 크기: {df.shape[0]}행 × {df.shape[1]}열")
print(f"\n컬럼 목록:\n{list(df.columns)}")
print(f"\n데이터 타입:\n{df.dtypes}")
print(f"\n처음 5행:\n{df.head()}")

# target을 boolean으로 변환
df['target'] = df['target'].astype(bool) if df['target'].dtype == bool else df['target'].map({'True': True, 'False': False, True: True, False: False})

# 수치형 / 범주형 분리
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=['object', 'bool']).columns.tolist()
if 'target' in numeric_cols:
    numeric_cols.remove('target')
if 'target' in categorical_cols:
    categorical_cols.remove('target')

print(f"\n수치형 변수: {numeric_cols}")
print(f"범주형 변수: {categorical_cols}")


# ============================================================
# B.1 기본통계분석
# ============================================================
print("\n" + "=" * 70)
print("B.1-1. 기본 기술통계 (평균, 분산, 중앙값, 최빈값, 표준편차)")
print("=" * 70)

for col in numeric_cols:
    data = df[col].dropna()
    print(f"\n--- {col} ---")
    print(f"  평균(Mean):     {data.mean():.4f}")
    print(f"  중앙값(Median): {data.median():.4f}")
    print(f"  최빈값(Mode):   {data.mode().values[0]:.4f}")
    print(f"  분산(Var):      {data.var():.4f}")
    print(f"  표준편차(Std):  {data.std():.4f}")
    print(f"  최솟값(Min):    {data.min():.4f}")
    print(f"  최댓값(Max):    {data.max():.4f}")
    print(f"  범위(Range):    {data.max() - data.min():.4f}")
    print(f"  IQR:            {data.quantile(0.75) - data.quantile(0.25):.4f}")
    print(f"  Q1(25%):        {data.quantile(0.25):.4f}")
    print(f"  Q3(75%):        {data.quantile(0.75):.4f}")

print("\n\n종합 기술통계:")
print(df[numeric_cols].describe().round(2))


# ============================================================
# B.1-2. 왜도(Skewness) & 첨도(Kurtosis) + 이상치 처리
# ============================================================
print("\n" + "=" * 70)
print("B.1-2. 왜도(Skewness), 첨도(Kurtosis), 이상치 탐지")
print("=" * 70)

for col in numeric_cols:
    data = df[col].dropna()
    skew = data.skew()
    kurt = data.kurtosis()

    # IQR 기반 이상치 탐지
    Q1 = data.quantile(0.25)
    Q3 = data.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = data[(data < lower) | (data > upper)]

    skew_type = "오른쪽 꼬리(양의 왜도)" if skew > 0.5 else "왼쪽 꼬리(음의 왜도)" if skew < -0.5 else "대칭에 가까움"

    print(f"\n--- {col} ---")
    print(f"  왜도(Skewness): {skew:.4f} → {skew_type}")
    print(f"  첨도(Kurtosis): {kurt:.4f}")
    print(f"  IQR 이상치 범위: [{lower:.2f}, {upper:.2f}]")
    print(f"  이상치 개수: {len(outliers)} ({len(outliers)/len(data)*100:.1f}%)")


# ============================================================
# B.1-3. 상관분석 (수치형 변수 간 + target과의 상관성)
# ============================================================
print("\n" + "=" * 70)
print("B.1-3. 상관분석 (Pearson 상관계수)")
print("=" * 70)

# target을 수치형으로 변환하여 상관분석
df['target_num'] = df['target'].astype(int)
corr_cols = numeric_cols + ['target_num']
corr_matrix = df[corr_cols].corr()

print("\n상관계수 행렬:")
print(corr_matrix.round(4))

print("\n\ntarget(고소득 여부)과의 상관계수 (절대값 순):")
target_corr = corr_matrix['target_num'].drop('target_num').abs().sort_values(ascending=False)
for col, val in target_corr.items():
    direction = "양(+)" if corr_matrix.loc[col, 'target_num'] > 0 else "음(-)"
    print(f"  {col:20s}: {corr_matrix.loc[col, 'target_num']:+.4f} ({direction} 상관)")

# 나이와 소득의 관계 분석
print("\n\n--- 나이가 많을수록 연봉이 높다고 할 수 있는가? ---")
age_corr = corr_matrix.loc['Age', 'target_num']
print(f"Age와 target의 상관계수: {age_corr:.4f}")

# 연령대별 고소득 비율
age_bins = [0, 25, 35, 45, 55, 65, 100]
age_labels = ['~25', '26~35', '36~45', '46~55', '56~65', '66+']
df['Age_group'] = pd.cut(df['Age'], bins=age_bins, labels=age_labels)
age_income = df.groupby('Age_group', observed=True)['target_num'].agg(['mean', 'count'])
age_income.columns = ['고소득비율', '인원수']
print(f"\n연령대별 고소득(>$50K) 비율:")
print(age_income.round(4))
print("\n해석: 나이와 고소득은 양의 상관관계가 있으나 (r={:.4f}),".format(age_corr))
print("      66세 이상에서는 비율이 감소 → 단순 선형관계는 아님 (역U자 형태)")


# ============================================================
# B.1-4. 범주형 변수와 target의 관계 (카이제곱 검정)
# ============================================================
print("\n" + "=" * 70)
print("B.1-4. 범주형 변수와 target의 관계 (교차분석 / 카이제곱 검정)")
print("=" * 70)

for col in categorical_cols:
    ct = pd.crosstab(df[col], df['target'])
    chi2, p, dof, expected = stats.chi2_contingency(ct)
    print(f"\n--- {col} ---")
    print(f"  카이제곱 통계량: {chi2:.2f}, p-value: {p:.6f}, 자유도: {dof}")
    print(f"  유의성: {'유의미 (p < 0.05)' if p < 0.05 else '유의미하지 않음'}")

    # 각 범주별 고소득 비율 (상위 5개)
    ratio = df.groupby(col)['target_num'].mean().sort_values(ascending=False)
    print(f"  고소득 비율 상위:")
    for cat, r in ratio.head(5).items():
        print(f"    {cat}: {r:.4f} ({r*100:.1f}%)")


# ============================================================
# B.2-1. 정규분포 검증
# ============================================================
print("\n" + "=" * 70)
print("B.2-1. 정규분포 검정 (Shapiro-Wilk & K-S Test)")
print("=" * 70)

for col in numeric_cols:
    data = df[col].dropna()

    # Shapiro-Wilk (표본 5000개로 제한)
    sample = data.sample(min(5000, len(data)), random_state=42)
    shapiro_stat, shapiro_p = stats.shapiro(sample)

    # Kolmogorov-Smirnov
    z_data = (data - data.mean()) / data.std()
    ks_stat, ks_p = stats.kstest(z_data, 'norm')

    print(f"\n--- {col} ---")
    print(f"  Shapiro-Wilk: 통계량={shapiro_stat:.6f}, p-value={shapiro_p:.6f}")
    print(f"  K-S Test:     통계량={ks_stat:.6f}, p-value={ks_p:.6f}")
    print(f"  정규분포 여부: {'정규분포 따르지 않음 (p < 0.05)' if shapiro_p < 0.05 else '정규분포 가정 가능'}")


# ============================================================
# B.2-2. Z-score 변환 및 확률 계산
# ============================================================
print("\n" + "=" * 70)
print("B.2-2. Z-score 변환 및 확률 계산")
print("=" * 70)

for col in numeric_cols:
    data = df[col].dropna()
    mean = data.mean()
    std = data.std()

    print(f"\n--- {col} ---")
    print(f"  평균(μ) = {mean:.4f}, 표준편차(σ) = {std:.4f}")

    # Z-score 변환: Z = (X - μ) / σ
    df[f'{col}_Z'] = (df[col] - mean) / std

    # 대표적인 값에 대한 Z-score와 확률
    if col == 'Age':
        for x_val in [25, 30, 35, 40, 50]:
            z = (x_val - mean) / std
            prob_less = stats.norm.cdf(z)  # P(X < x_val)
            prob_greater = 1 - prob_less    # P(X > x_val)
            print(f"  X={x_val}: Z={z:.4f}, P(X<{x_val})={prob_less:.4f}, P(X>{x_val})={prob_greater:.4f}")

    elif col == 'Education-Num':
        for x_val in [8, 10, 12, 13, 16]:
            z = (x_val - mean) / std
            prob_less = stats.norm.cdf(z)
            prob_greater = 1 - prob_less
            print(f"  X={x_val}: Z={z:.4f}, P(X<{x_val})={prob_less:.4f}, P(X>{x_val})={prob_greater:.4f}")

    elif col == 'Hours per week':
        for x_val in [20, 30, 40, 50, 60]:
            z = (x_val - mean) / std
            prob_less = stats.norm.cdf(z)
            prob_greater = 1 - prob_less
            print(f"  X={x_val}: Z={z:.4f}, P(X<{x_val})={prob_less:.4f}, P(X>{x_val})={prob_greater:.4f}")


# ============================================================
# B.2-3. 가설검정 - 제1종/2종 오류 분석
# ============================================================
print("\n" + "=" * 70)
print("B.2-3. 가설검정 - 제1종/2종 오류 분석")
print("=" * 70)

# 예시 1) 35세 이상이면 고연봉자(>$50K)로 판단
print("\n--- 예시 1: '35세 이상 = 고연봉자'로 판단 시 ---")
threshold_age = 35
df['predict_high'] = df['Age'] >= threshold_age
df['actual_high'] = df['target_num'] == 1

# 혼동행렬 (Confusion Matrix)
TP = ((df['predict_high'] == True) & (df['actual_high'] == True)).sum()
FP = ((df['predict_high'] == True) & (df['actual_high'] == False)).sum()
FN = ((df['predict_high'] == False) & (df['actual_high'] == True)).sum()
TN = ((df['predict_high'] == False) & (df['actual_high'] == False)).sum()

print(f"\n  혼동행렬 (Confusion Matrix):")
print(f"                    실제 고연봉    실제 저연봉")
print(f"  예측 고연봉(≥35)    TP={TP:6d}     FP={FP:6d}")
print(f"  예측 저연봉(<35)    FN={FN:6d}     TN={TN:6d}")

type1_error = FP / (FP + TN)  # 실제 저연봉인데 고연봉으로 잘못 판단
type2_error = FN / (FN + TP)  # 실제 고연봉인데 저연봉으로 잘못 판단
accuracy = (TP + TN) / (TP + FP + FN + TN)
precision = TP / (TP + FP) if (TP + FP) > 0 else 0
recall = TP / (TP + FN) if (TP + FN) > 0 else 0

print(f"\n  제1종 오류(α, False Positive Rate): {type1_error:.4f} ({type1_error*100:.2f}%)")
print(f"    → H0: 저연봉자 → H0가 참인데 기각(고연봉으로 잘못 판단)")
print(f"  제2종 오류(β, False Negative Rate): {type2_error:.4f} ({type2_error*100:.2f}%)")
print(f"    → H1: 고연봉자 → H1이 참인데 채택 못함(저연봉으로 잘못 판단)")
print(f"  정확도(Accuracy): {accuracy:.4f}")
print(f"  정밀도(Precision): {precision:.4f}")
print(f"  재현율(Recall): {recall:.4f}")

# 예시 2) 교육기간 기준으로 최적 기준점 찾기
print("\n\n--- 예시 2: 교육기간(Education-Num) 기준 최적 기준점 ---")
print("  각 교육기간을 기준으로 '이상이면 고연봉자'로 판단 시 오류율:\n")
print(f"  {'기준':>4s} {'제1종오류':>10s} {'제2종오류':>10s} {'총오류':>10s} {'정확도':>10s}")
print(f"  {'----':>4s} {'--------':>10s} {'--------':>10s} {'------':>10s} {'------':>10s}")

best_total_error = 1.0
best_threshold = 0
results = []

for threshold in sorted(df['Education-Num'].dropna().unique()):
    pred = df['Education-Num'] >= threshold
    actual = df['actual_high']

    tp = ((pred == True) & (actual == True)).sum()
    fp = ((pred == True) & (actual == False)).sum()
    fn = ((pred == False) & (actual == True)).sum()
    tn = ((pred == False) & (actual == False)).sum()

    t1_err = fp / (fp + tn) if (fp + tn) > 0 else 0
    t2_err = fn / (fn + tp) if (fn + tp) > 0 else 0
    total_err = (fp + fn) / (tp + fp + fn + tn)
    acc = (tp + tn) / (tp + fp + fn + tn)

    results.append({
        'threshold': threshold,
        'type1': t1_err,
        'type2': t2_err,
        'total': total_err,
        'accuracy': acc
    })

    print(f"  {threshold:4.0f}   {t1_err:10.4f}   {t2_err:10.4f}   {total_err:10.4f}   {acc:10.4f}")

    if total_err < best_total_error:
        best_total_error = total_err
        best_threshold = threshold

print(f"\n  → 총 오류가 가장 적은 교육기간 기준: {best_threshold:.0f}")
print(f"    (총 오류율: {best_total_error:.4f})")

# 제1종 오류가 가장 적은 기준
best_t1 = min(results, key=lambda x: x['type1'])
print(f"  → 제1종 오류가 가장 적은 기준: {best_t1['threshold']:.0f} (제1종 오류: {best_t1['type1']:.4f})")

# 제2종 오류가 가장 적은 기준 (0이 아닌 것 중)
non_zero = [r for r in results if r['type2'] > 0.001]
best_t2 = min(non_zero, key=lambda x: x['type2']) if non_zero else results[0]
print(f"  → 제2종 오류가 가장 적은 기준: {best_t2['threshold']:.0f} (제2종 오류: {best_t2['type2']:.4f})")


# ============================================================
# B.2-4. 독립표본 t-검정 (고소득 vs 저소득 그룹 비교)
# ============================================================
print("\n" + "=" * 70)
print("B.2-4. 독립표본 t-검정 (고소득 vs 저소득 그룹 비교)")
print("=" * 70)

high_income = df[df['target'] == True]
low_income = df[df['target'] == False]

for col in numeric_cols:
    h_data = high_income[col].dropna()
    l_data = low_income[col].dropna()

    t_stat, p_val = stats.ttest_ind(h_data, l_data, equal_var=False)

    print(f"\n--- {col} ---")
    print(f"  고소득 평균: {h_data.mean():.4f} (n={len(h_data)})")
    print(f"  저소득 평균: {l_data.mean():.4f} (n={len(l_data)})")
    print(f"  t-통계량: {t_stat:.4f}, p-value: {p_val:.6f}")
    print(f"  결론: {'두 그룹 간 유의한 차이 있음 (p < 0.05)' if p_val < 0.05 else '유의한 차이 없음'}")


# ============================================================
# 시각화
# ============================================================
print("\n" + "=" * 70)
print("시각화 생성 중...")
print("=" * 70)

# Figure 1: 수치형 변수 분포
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('수치형 변수 분포 (히스토그램 + 정규분포 곡선)', fontsize=16, fontweight='bold')

for i, col in enumerate(numeric_cols):
    ax = axes[i // 3][i % 3]
    data = df[col].dropna()

    ax.hist(data, bins=50, density=True, alpha=0.7, color='steelblue', edgecolor='white')

    # 정규분포 곡선 오버레이
    x_range = np.linspace(data.min(), data.max(), 100)
    ax.plot(x_range, stats.norm.pdf(x_range, data.mean(), data.std()),
            'r-', linewidth=2, label='정규분포')

    ax.set_title(f'{col}\n(왜도={data.skew():.2f}, 첨도={data.kurtosis():.2f})')
    ax.set_xlabel(col)
    ax.set_ylabel('밀도')
    ax.legend()

# 빈 subplot 제거 (변수가 6개 미만일 경우)
for i in range(len(numeric_cols), 6):
    axes[i // 3][i % 3].set_visible(False)

plt.tight_layout()
plt.savefig('fig1_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig1_distributions.png 저장 완료")

# Figure 2: 상관계수 히트맵
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='RdBu_r', center=0,
            square=True, linewidths=0.5, ax=ax)
ax.set_title('상관계수 히트맵 (Pearson)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('fig2_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig2_correlation_heatmap.png 저장 완료")

# Figure 3: 연령대별 고소득 비율
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

age_income['고소득비율'].plot(kind='bar', ax=axes[0], color='coral', edgecolor='white')
axes[0].set_title('연령대별 고소득(>$50K) 비율', fontsize=13, fontweight='bold')
axes[0].set_ylabel('고소득 비율')
axes[0].set_xlabel('연령대')
axes[0].tick_params(axis='x', rotation=0)

# 교육기간별 고소득 비율
edu_income = df.groupby('Education-Num')['target_num'].mean()
edu_income.plot(kind='bar', ax=axes[1], color='teal', edgecolor='white')
axes[1].set_title('교육기간별 고소득(>$50K) 비율', fontsize=13, fontweight='bold')
axes[1].set_ylabel('고소득 비율')
axes[1].set_xlabel('교육기간(년)')
axes[1].tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.savefig('fig3_income_by_group.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig3_income_by_group.png 저장 완료")

# Figure 4: 박스플롯 (고소득 vs 저소득 비교)
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('고소득 vs 저소득 그룹 비교 (Box Plot)', fontsize=16, fontweight='bold')

for i, col in enumerate(numeric_cols):
    ax = axes[i // 3][i % 3]
    df.boxplot(column=col, by='target', ax=ax)
    ax.set_title(f'{col}')
    ax.set_xlabel('고소득 여부 (False=≤$50K, True=>$50K)')

for i in range(len(numeric_cols), 6):
    axes[i // 3][i % 3].set_visible(False)

plt.suptitle('고소득 vs 저소득 그룹 비교 (Box Plot)', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('fig4_boxplot_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig4_boxplot_comparison.png 저장 완료")

# Figure 5: 교육기간별 제1종/2종 오류 시각화
fig, ax = plt.subplots(figsize=(12, 6))
res_df = pd.DataFrame(results)
ax.plot(res_df['threshold'], res_df['type1'], 'ro-', label='제1종 오류 (α)', linewidth=2)
ax.plot(res_df['threshold'], res_df['type2'], 'bs-', label='제2종 오류 (β)', linewidth=2)
ax.plot(res_df['threshold'], res_df['total'], 'g^-', label='총 오류율', linewidth=2)
ax.axvline(x=best_threshold, color='gray', linestyle='--', alpha=0.7, label=f'최적 기준={best_threshold:.0f}')
ax.set_xlabel('교육기간 기준 (Education-Num)', fontsize=12)
ax.set_ylabel('오류율', fontsize=12)
ax.set_title('교육기간 기준별 제1종/2종 오류율', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig5_error_rates.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig5_error_rates.png 저장 완료")

# Figure 6: Z-score 분포 (Age 예시)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Age의 Z-score 분포
z_age = df['Age_Z'].dropna()
axes[0].hist(z_age, bins=50, density=True, alpha=0.7, color='steelblue', edgecolor='white')
x_range = np.linspace(-4, 4, 100)
axes[0].plot(x_range, stats.norm.pdf(x_range), 'r-', linewidth=2, label='표준정규분포 N(0,1)')
axes[0].set_title('Age의 Z-score 분포', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Z-score')
axes[0].set_ylabel('밀도')
axes[0].legend()

# 35세 기준 확률 시각화
age_mean = df['Age'].mean()
age_std = df['Age'].std()
z_35 = (35 - age_mean) / age_std

x = np.linspace(-4, 4, 1000)
y = stats.norm.pdf(x)
axes[1].plot(x, y, 'b-', linewidth=2)
axes[1].fill_between(x, y, where=(x >= z_35), alpha=0.3, color='red', label=f'P(Age≥35) = {1-stats.norm.cdf(z_35):.4f}')
axes[1].fill_between(x, y, where=(x < z_35), alpha=0.3, color='blue', label=f'P(Age<35) = {stats.norm.cdf(z_35):.4f}')
axes[1].axvline(x=z_35, color='black', linestyle='--', label=f'Z(35) = {z_35:.2f}')
axes[1].set_title('Age=35의 Z-score와 확률 영역', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Z-score')
axes[1].set_ylabel('밀도')
axes[1].legend(fontsize=9)

plt.tight_layout()
plt.savefig('fig6_zscore_probability.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig6_zscore_probability.png 저장 완료")


# ============================================================
# 요약
# ============================================================
print("\n" + "=" * 70)
print("중간고사 핵심 요약")
print("=" * 70)

print("""
[B.1 기본통계]
1. 평균/중앙값/최빈값/분산/표준편차 → df.describe() + mode()
2. 왜도 > 0: 오른쪽 꼬리, < 0: 왼쪽 꼬리
3. IQR 이상치: Q1-1.5*IQR ~ Q3+1.5*IQR 범위 밖
4. 상관계수: -1~1, 절대값 0.7 이상 = 강한 상관
5. 나이↔소득: 양의 상관이나 비선형(역U자), 단순 '나이 많으면 고소득'은 부적절

[B.2 확률/추정/검증]
1. 정규분포 검정: Shapiro-Wilk, K-S test → 대부분 정규분포 아님
2. Z = (X - μ) / σ → 표준정규분포 N(0,1)로 변환
3. P(X > x) = 1 - Φ(z), Φ는 표준정규분포 CDF
4. 제1종 오류(α): H0 참인데 기각 (거짓양성, FP)
   제2종 오류(β): H0 거짓인데 채택 못함 (거짓음성, FN)
5. '35세 이상=고연봉' 판단 시:
   - 제1종 오류: 실제 저연봉인데 고연봉으로 잘못 판단
   - 제2종 오류: 실제 고연봉인데 저연봉으로 잘못 판단
""")

print("분석 완료! 시각화 파일 6개가 생성되었습니다.")
