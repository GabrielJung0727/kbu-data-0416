# 데이터표준화 중간고사 대비 - Census Income 분석

> 2026-1학기 데이터표준화 | 중간고사 (4/16 목, 2시간)

## 데이터셋

| 항목 | 내용 |
|------|------|
| 출처 | [1994 US Census Bureau](https://github.com/ancestor9/data/blob/main/census.csv) |
| 목적 | 연소득 50,000 달러 초과 여부 예측 (target: True/False) |
| 규모 | 32,561개 샘플, 12개 Feature (수치형 5 + 범주형 7) |
| 고소득 비율 | 24.08% (7,841명 / 32,561명) |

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
├── README.md                        # 이 파일
├── census.csv                       # 원본 데이터 (32,561행)
│
├── [v2 - 개선 버전]
│   ├── midterm_v2.py                # 모듈화된 분석 코드 (함수 기반)
│   └── midterm_v2_answers.md        # 예상문제 10개 + 단답 정리 15개
│
├── [v1 - 초기 버전]
│   ├── midterm_analysis.py          # 전체 분석 스크립트
│   ├── midterm_analysis.ipynb       # Jupyter Notebook
│   └── midterm_questions_answers.md # 예상문제 10개 + 풀이
│
├── .gitignore
└── v2_fig*.png / fig*.png           # 시각화 결과
```

## v1 vs v2 비교

| 항목 | v1 | v2 (개선) |
|------|-----|-----------|
| 코드 구조 | 단일 스크립트, 반복 코드 많음 | 유틸리티 함수 모듈화 |
| Z-score | Age, Education-Num, Hours만 | **이론 vs 실제 비율 비교표** 포함 |
| 오류 분석 | Education-Num 기준만 | **Age, Education-Num, Hours** 3개 변수 비교 |
| 베이즈 정리 | 미완성 | **완전한 풀이** + 실제 데이터 검증 |
| 로그 변환 | 없음 | Capital Gain **변환 전/후 왜도** 비교 |
| 답안 md | 문제+풀이만 | **시험 실전 단답 정리 15개** 추가 |
| 시각화 | 6개 | **8개** (범주형 차트, Age 오류율 그래프 추가) |

## 시험 범위 및 핵심 결과

### B.1 기본통계

| 주제 | 핵심 결과 |
|------|----------|
| 기술통계 | Age: 평균=38.58 > 중앙값=37 > 최빈값=36 (양의 왜도) |
| 왜도/이상치 | Capital Gain 왜도=11.95 → log 변환으로 3.10 감소 |
| 상관분석 | Education-Num이 target과 가장 높은 상관 (+0.335) |
| 나이-소득 | 역U자 형태: 46~55세 최고(39.8%), 이후 감소 |
| 카이제곱 | Relationship(6699), Marital Status(6518) 가장 유의미 |

### B.2 확률 및 추정/검증

| 주제 | 핵심 결과 |
|------|----------|
| 정규분포 검정 | 모든 변수 정규분포 아님 (Shapiro-Wilk p < 0.001) |
| Z-score | Age=50 → Z=0.84, P(Age>=50)=20.1% (실제 21.7%) |
| 제1종/2종 오류 | 35세 기준: alpha=49.2%, beta=19.0% |
| 최적 기준점 | Education-Num >= 14 (총오류 22.0%, 정확도 78.0%) |
| 베이즈 정리 | P(고연봉\|Edu>=13)=0.4846, P(고연봉\|Age>=35)=0.3432 |
| t-검정 | 모든 수치형 변수에서 고/저소득 유의한 차이 |

## 실행 방법

```bash
# 요구사항: Python 3.8+, pandas, numpy, scipy, matplotlib, seaborn

# v2 실행 (권장)
cd 0416
python midterm_v2.py

# Jupyter Notebook (v1)
jupyter notebook midterm_analysis.ipynb
```

## 시각화 목록 (v2)

| 파일 | 내용 |
|------|------|
| v2_fig1_distributions.png | 수치형 변수 히스토그램 + 정규분포 곡선 |
| v2_fig2_heatmap.png | Pearson 상관계수 히트맵 |
| v2_fig3_group_income.png | 연령대별/교육기간별 고소득 비율 (비율 라벨 포함) |
| v2_fig4_boxplot.png | 고소득 vs 저소득 그룹 박스플롯 |
| v2_fig5_edu_errors.png | 교육기간 기준별 제1종/2종 오류율 |
| v2_fig6_zscore.png | Age=35, Age=50 Z-score 확률 영역 비교 |
| v2_fig7_age_errors.png | 나이 기준별 제1종/2종 오류율 |
| v2_fig8_categorical.png | 범주형 변수별 고소득 비율 (수평 바 차트) |

## 예상 문제 미리보기 (10문제)

1. [B.1] Age 기본 통계량 계산 및 해석
2. [B.1] 나이가 많을수록 연봉이 높은가? (비선형 분석)
3. [B.1] Capital Gain 왜도/이상치 분석 및 전처리
4. [B.1] 입력변수와 target 상관성 종합 분석
5. [B.2] Age Z-score 변환 및 확률 계산
6. [B.2] 정규분포 검정
7. [B.2] 35세 기준 판단 시 제1종/2종 오류
8. [B.2] 교육기간 최적 기준점 (오류 Trade-off)
9. [B.2] 베이즈 정리 조건부 확률
10. [종합] 성별에 따른 소득 차이 검증

> 상세 풀이: `midterm_v2_answers.md` (v2) 또는 `midterm_questions_answers.md` (v1) 참고
