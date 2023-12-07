## SMOTE (Synthetic Minority Over-sampling Technique)

`imblearn` 라이브러리는 불균형한(imbalanced) 데이터셋을 처리하기 위한 여러 기능과 알고리즘을 제공하는 패키지입니다. 여기에 포함된 `SMOTE`는 "Synthetic Minority Over-sampling Technique"의 약어로, 소수 클래스(minority class) 샘플을 합성하여 데이터셋의 클래스 불균형을 완화하는 오버샘플링(over-sampling) 기법 중 하나입니다.

### 클래스 불균형이란?

클래스 불균형은 특정 클래스의 샘플 수가 다른 클래스에 비해 월등히 많거나 적은 상황을 의미합니다. 예를 들어, 양성 클래스가 음성 클래스에 비해 훨씬 적은 샘플을 가지고 있는 경우가 이에 해당합니다. 머신러닝 모델이 이러한 불균형한 데이터에 훈련되면, 성능이 떨어질 수 있습니다.

### SMOTE의 동작 방식

`SMOTE`는 오버샘플링 중에서도 샘플을 합성하여 새로운 소수 클래스 샘플을 생성합니다. 이를 통해 소수 클래스의 데이터를 늘리고, 모델이 해당 클래스를 더 잘 학습할 수 있도록 돕습니다. 합성된 샘플은 기존의 소수 클래스 샘플을 이용하여 생성되며, 주로 K 최근접 이웃(K-Nearest Neighbors) 알고리즘을 사용하여 생성됩니다.

### 사용 예시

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
```

## get_dummies(drop_first = True)

pd.get_dummies() 함수는 범주형 데이터를 더미(dummy) 변수로 변환하는데 사용됩니다. 더미 변수는 범주형 변수를 0 또는 1의 이진 변수로 변환한 것을 말합니다. 이때 drop_first 매개변수는 첫 번째 더미 변수를 제거할지 여부를 결정하는데, 이것이 어떤 역할을 하는지 설명하겠습니다.

가령, 'Embarked' 열이 다음과 같은 값을 가지고 있다고 가정해 봅시다:

```plaintext
   Embarked
0      C
1      Q
2      S
3      C
4      Q
```
여기서 pd.get_dummies()를 사용하면 다음과 같이 변환됩니다:

```python
pd.get_dummies(train, columns=['Embarked'], drop_first=True)
```
변환 결과:

```plaintext
   Embarked_Q  Embarked_S
0           0           1
1           1           0
2           0           1
3           0           0
4           1           0
```
여기서 drop_first=True로 설정했기 때문에 첫 번째 더미 변수인 'Embarked_C'가 제거되었습니다. 이를 통해 다중 공선성(multicollinearity)을 방지하고 모델의 성능을 향상시킬 수 있습니다. 다중 공선성은 독립 변수들 간에 강한 선형 관계가 있는 경우 발생하는 문제로, 더미 변수를 생성할 때 생길 수 있습니다. 첫 번째 더미 변수를 제거함으로써 상호 간에 강한 선형 관계를 방지하고 모델의 안정성을 높일 수 있습니다.

## 다중 공선성  
다중 공선성은 회귀 분석에서 독립 변수들 간에 강한 선형 관계가 있을 때 발생하는 문제입니다. 다시 말해, 하나의 독립 변수가 다른 독립 변수들의 조합으로 나타낼 수 있는 경우가 있는 것을 의미합니다. 이는 회귀 모델에서 문제를 일으키며 다음과 같은 주요 이슈를 초래할 수 있습니다:

계수의 불안정성: 다중 공선성이 존재하면 독립 변수 간에 강한 상관관계가 있기 때문에, 모델의 계수(coefficient) 추정치가 불안정해질 수 있습니다. 즉, 작은 데이터셋에서는 동일한 데이터에 민감하게 반응할 수 있습니다.

계수의 부호 변경: 다중 공선성으로 인해 모델이 적절한 계수를 추정하기 어려울 때, 계수의 부호가 예측과 반대로 바뀔 수 있습니다.

통계적 가설 검정의 어려움: 다중 공선성으로 인해 통계적 가설 검정이 어려워질 수 있습니다. 이는 계수의 통계적 유의성을 판단하는 것을 어렵게 만듭니다.

더미 변수의 경우, 다중 공선성은 더미 변수 간에 선형 종속성이 발생할 수 있습니다. 예를 들어, 'Embarked' 열의 세 가지 카테고리 'C', 'Q', 'S'을 더미 변수로 변환할 때, 세 번째 더미 변수는 나머지 두 더미 변수의 합으로 나타낼 수 있습니다. 이런 경우에는 첫 번째 더미 변수를 제거함으로써 다중 공선성을 방지할 수 있습니다.

첫 번째 더미 변수를 제거하는 것은 선형 종속성을 없애고, 모델이 더 안정적으로 계수를 추정하도록 돕습니다. 그렇게 함으로써 회귀 분석 모델의 예측 성능을 향상시키고, 통계적인 해석이 더 쉬워지게 됩니다.

