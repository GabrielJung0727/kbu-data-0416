# 데이터표준화 중간고사 대비 - Census Income 분석

> 2026-1학기 데이터표준화 | 중간고사 (4/16 목, 2시간)

## 데이터셋

| 항목 | 내용 |
|------|------|
| 출처 | [1994 US Census Bureau](https://github.com/ancestor9/data/blob/main/census.csv) |
| 목적 | 연소득 50,000 달러 초과 여부 예측 (target: True/False) |
| 규모 | 32,561개 샘플, 12개 Feature (수치형 5 + 범주형 7) |

### 변수 설명

| 변수명 | 타입 | 설명 |
|--------|:----:|------|
| Age | 수치형 | 나이 |
| Workclass | 범주형 | 고용 형태 (Private, Gov, Self-emp 등) |
| Education-Num | 수치형 | 교육 기간 (년) |
| Marital Status | 범주형 | 결혼 상태 |
| Occupation | 범주형 | 직업 |
| Relationship | 범주형 | 가족 관계 |
| Race | 범주형 | 인종 |
| Sex | 범주형 | 성별 |
| Capital Gain | 수치형 | 자본 이득 |
| Capital Loss | 수치형 | 자본 손실 |
| Hours per week | 수치형 | 주당 근무 시간 |
| Country | 범주형 | 출신 국가 |
| **target** | **bool** | **연소득 > 50,000 달러 여부** |

## 파일 구조

```
0416/
├── README.md                      # 이 파일
├── census.csv                     # 원본 데이터 (32,561행)
├── midterm_analysis.py            # 전체 분석 Python 스크립트
├── midterm_analysis.ipynb         # Jupyter Notebook (한국어 설명 포함)
├── midterm_questions_answers.md   # 예상 문제 10개 + 풀이 답안
├── .gitignore                     # Git 제외 파일 설정
└── fig*.png                       # 시각화 결과 (6개, 스크립트로 재생성 가능)
```

## 시험 범위 및 분석 내용

### B.1 기본통계

| 주제 | 분석 내용 | 핵심 결과 |
|------|----------|----------|
| 기술통계 | 평균, 분산, 중앙값, 최빈값, 표준편차 | Age 평균=38.58, 중앙값=37, 최빈값=36 |
| 왜도/첨도 | 분포 비대칭, 꼬리 두께 측정 | Capital Gain 왜도=11.95 (극단적 양의 왜도) |
| 이상치 | IQR 기반 탐지: Q1-1.5*IQR ~ Q3+1.5*IQR | Hours per week 이상치 27.7% |
| 상관분석 | Pearson 상관계수, 카이제곱 검정 | Education-Num과 target 가장 높은 상관 (+0.335) |
| 데이터 해석 | 나이-소득 관계 분석 | 역U자 형태 (46~55세 최고, 이후 감소) |

### B.2 확률 및 추정/검증

| 주제 | 분석 내용 | 핵심 결과 |
|------|----------|----------|
| 정규분포 검정 | Shapiro-Wilk, K-S Test | 모든 수치형 변수 정규분포 아님 (p < 0.05) |
| Z-score | Z = (X - μ) / σ 변환 후 확률 계산 | Age=50 → Z=0.84, P(Age>=50)=20.1% |
| 제1종 오류 | H0 참인데 기각 (거짓양성, FP) | 35세 기준: α = 49.2% |
| 제2종 오류 | H0 거짓인데 채택 못함 (거짓음성, FN) | 35세 기준: β = 19.0% |
| 최적 기준점 | 교육기간별 오류 최소화 분석 | 14년이 총 오류 최소 (22.0%) |
| t-검정 | 고소득 vs 저소득 그룹 평균 비교 | 모든 변수에서 유의한 차이 (p < 0.05) |

## 실행 방법

### 요구사항

```
Python 3.8+
pandas, numpy, scipy, matplotlib, seaborn
```

### Python 스크립트 실행

```bash
cd 0416
python midterm_analysis.py
```

### Jupyter Notebook 실행

```bash
cd 0416
jupyter notebook midterm_analysis.ipynb
```

## 시각화 목록

| 파일 | 내용 |
|------|------|
| fig1_distributions.png | 수치형 변수 히스토그램 + 정규분포 곡선 |
| fig2_correlation_heatmap.png | Pearson 상관계수 히트맵 |
| fig3_income_by_group.png | 연령대별/교육기간별 고소득 비율 |
| fig4_boxplot_comparison.png | 고소득 vs 저소득 그룹 박스플롯 |
| fig5_error_rates.png | 교육기간 기준별 제1종/2종 오류율 그래프 |
| fig6_zscore_probability.png | Z-score 분포 및 확률 영역 시각화 |

## 예상 문제 미리보기 (10문제)

1. Age 기본 통계량 계산 및 해석
2. 나이가 많을수록 연봉이 높은가?
3. Capital Gain 왜도/이상치 분석 및 전처리
4. 입력변수와 target 상관성 분석
5. Age Z-score 변환 및 확률 계산
6. 정규분포 검정 (Shapiro-Wilk, K-S)
7. 35세 기준 판단 시 오류의 종류
8. 교육기간 기준 최적 기준점
9. Education-Num Z-score + 조건부 확률
10. 성별에 따른 소득 차이 검증

> 상세 풀이는 `midterm_questions_answers.md` 참고
