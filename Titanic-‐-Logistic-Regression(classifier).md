# SMOTE (Synthetic Minority Over-sampling Technique)

`imblearn` 라이브러리는 불균형한(imbalanced) 데이터셋을 처리하기 위한 여러 기능과 알고리즘을 제공하는 패키지입니다. 여기에 포함된 `SMOTE`는 "Synthetic Minority Over-sampling Technique"의 약어로, 소수 클래스(minority class) 샘플을 합성하여 데이터셋의 클래스 불균형을 완화하는 오버샘플링(over-sampling) 기법 중 하나입니다.

## 클래스 불균형이란?

클래스 불균형은 특정 클래스의 샘플 수가 다른 클래스에 비해 월등히 많거나 적은 상황을 의미합니다. 예를 들어, 양성 클래스가 음성 클래스에 비해 훨씬 적은 샘플을 가지고 있는 경우가 이에 해당합니다. 머신러닝 모델이 이러한 불균형한 데이터에 훈련되면, 성능이 떨어질 수 있습니다.

## SMOTE의 동작 방식

`SMOTE`는 오버샘플링 중에서도 샘플을 합성하여 새로운 소수 클래스 샘플을 생성합니다. 이를 통해 소수 클래스의 데이터를 늘리고, 모델이 해당 클래스를 더 잘 학습할 수 있도록 돕습니다. 합성된 샘플은 기존의 소수 클래스 샘플을 이용하여 생성되며, 주로 K 최근접 이웃(K-Nearest Neighbors) 알고리즘을 사용하여 생성됩니다.

## 사용 예시

```python
from imblearn.over_sampling import SMOTE
from sklearn.datasets import make_classification
import pandas as pd

# 가상의 불균형한 데이터셋 생성
X, y = make_classification(n_classes=2, class_sep=2,
                           weights=[0.1, 0.9], n_informative=3, n_redundant=1, flip_y=0,
                           n_features=20, n_clusters_per_class=1, n_samples=1000, random_state=42)

# SMOTE를 사용하여 오버샘플링
smote = SMOTE(sampling_strategy='auto', random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# 결과 확인
print("원본 데이터 클래스 분포:", pd.Series(y).value_counts())
print("오버샘플링 후 클래스 분포:", pd.Series(y_resampled).value_counts())
