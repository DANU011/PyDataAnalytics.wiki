## Decision Tree Classifier (의사결정나무 분류기)


**의사결정나무의 주요 특징**

1. *분할 기준(Feature Selection):* Decision Tree는 데이터를 분할하는 데 사용할 최적의 기준을 찾아야 합니다. 이를 위해 각 분할에서 정보 이득(Information Gain)이나 지니 불순도(Gini Impurity)와 같은 지표를 사용한다.

2. *트리의 깊이:* 의사결정나무의 깊이는 트리가 얼마나 복잡하게 구성되는지를 나타냅니다. 깊이가 깊어질수록 모델은 학습 데이터에 더 적합해질 수 있지만, 과적합(Overfitting)의 위험이 있다.

3. *해석 용이성:* Decision Tree는 그 구조가 직관적이기 때문에 모델의 동작을 이해하기 쉽다. 이를 통해 어떤 기준으로 분류가 이루어지는지 파악할 수 있다.


**의사결정나무 분류 과정**

1. **데이터 분할:** 특정 기준(분할 기준)에 따라 데이터를 분할한다. 이때 각 분할은 해당 특징의 값에 따라 이루어진다.

2. **지표 계산:** 각 분할에서 지정한 지표(정보 이득, 지니 불순도 등)을 계산하여 가장 좋은 분할을 찾는다.

3. **재귀적인 분할:** 선택된 분할에서 각 하위 노드에 대해 재귀적으로 위 과정을 반복한다. 이 과정은 더 이상 분할이 불필요하거나 정지 기준이 충족될 때까지 진행된다.


**장단점**

*장점:*
- 해석이 쉽고 직관적이며, 결과를 설명하기 쉽다.
- 범주형 데이터와 연속형 데이터 모두에 대해 적용 가능하다.

*단점:*
- 과적합이 발생할 수 있으며, 이를 제어하기 위한 가지치기(Pruning) 등의 기법이 필요하다.
- 특히 데이터의 작은 변화에 민감할 수 있다.


**사용 예시**

Decision Tree는 의료 진단, 금융 예측, 고객 분류 등 다양한 분야에서 활용되고 있다. 데이터의 패턴을 이해하고 해석해야 하는 경우에 유용하게 쓰일 수 있는 강력한 도구 중 하나이다.

## Decision Tree의 분할 기준: 정보 이득과 지니 불순도

**Information Gain (정보 이득)**

정보 이득은 Decision Tree에서 분할 기준을 선택할 때 사용되는 지표 중 하나이다.  
주어진 데이터를 분할하면서 얼마나 많은 정보가 효과적으로 얻어지는지를 나타낸다.   
정보 이득이 크면 해당 분할이 더 유용하다고 판단한다.  

정보 이득은 엔트로피(불확실성의 정도를 나타내는 지표)의 감소량으로 정의된다.  
엔트로피가 감소할수록 정보 이득이 커진다. 수학적으로는 다음과 같이 표현된다.  

![Information Gain](https://latex.codecogs.com/svg.latex?%5Ctext%7BInformation%20Gain%7D%20%3D%20%5Ctext%7BEntropy(parent)%7D%20-%20%5Csum_%7Bi%3D1%7D%5E%7Bk%7D%20%5Cfrac%7B%7CS_i%7C%7D%7B%7CS%7C%7D%20%5Ccdot%20%5Ctext%7BEntropy%7D(S_i))

여기서 :  
- \(\text{Entropy(parent)}\)는 부모 노드의 엔트로피를 나타낸다.  
- \(|S|\)는 부모 노드의 전체 데이터 수를 나타낸다.
- \(S_i\)는 각 자식 노드의 데이터를 나타낸다.
- \(|S_i|\)는 각 자식 노드의 데이터 수를 나타낸다.
- \(\text{Entropy}(S_i)\)는 각 자식 노드의 엔트로피를 나타낸다.

**Gini Impurity (지니 불순도)**

지니 불순도는 또 다른 Decision Tree의 분할 기준으로 사용되는 지표 중 하나이다.  
지니 불순도가 낮을수록 해당 분할이 더 좋다고 판단한다.  


지니 불순도는 다음과 같이 계산된다.  

\[ \text{Gini Impurity} = 1 - \sum_{i=1}^{k} (p_i)^2 \]

여기서 :  
- \(k\)는 클래스의 수를 나타낸다.
- \(p_i\)는 데이터가 클래스 \(i\)에 속할 확률을 나타낸다.  

정보 이득과 지니 불순도는 모두 Decision Tree에서 어떻게 데이터를 분할할지 결정하는 중요한 기준 중 하나로 사용된다.  



**Information Gain (정보 이득)**

정보 이득은 Decision Tree에서 분할 기준을 선택할 때 사용되는 지표 중 하나입니다. 주어진 데이터를 분할하면서 얼마나 많은 정보가 효과적으로 얻어지는지를 나타냅니다. 정보 이득이 크면 해당 분할이 더 유용하다고 판단합니다.

정보 이득은 엔트로피(불확실성의 정도를 나타내는 지표)의 감소량으로 정의됩니다. 엔트로피가 감소할수록 정보 이득이 커집니다. 수학적으로는 다음과 같이 표현됩니다.

![Information Gain](https://latex.codecogs.com/svg.latex?%5Ctext%7BInformation%20Gain%7D%20%3D%20%5Ctext%7BEntropy(parent)%7D%20-%20%5Csum_%7Bi%3D1%7D%5E%7Bk%7D%20%5Cfrac%7B%7CS_i%7C%7D%7B%7CS%7C%7D%20%5Ccdot%20%5Ctext%7BEntropy%7D(S_i))

여기서:
- ![Entropy(parent)](https://latex.codecogs.com/svg.latex?%5Ctext%7BEntropy(parent)%7D)는 부모 노드의 엔트로피를 나타냅니다.
- ![|S|](https://latex.codecogs.com/svg.latex?%7CS%7C)는 부모 노드의 전체 데이터 수를 나타냅니다.
- ![S_i](https://latex.codecogs.com/svg.latex?S_i)는 각 자식 노드의 데이터를 나타냅니다.
- ![|S_i|](https://latex.codecogs.com/svg.latex?%7CS_i%7C)는 각 자식 노드의 데이터 수를 나타냅니다.
- ![Entropy(S_i)](https://latex.codecogs.com/svg.latex?%5Ctext%7BEntropy%7D(S_i))는 각 자식 노드의 엔트로피를 나타냅니다.

**Gini Impurity (지니 불순도)**

지니 불순도는 또 다른 Decision Tree의 분할 기준으로 사용되는 지표 중 하나입니다. 지니 불순도가 낮을수록 해당 분할이 더 좋다고 판단합니다.

지니 불순도는 다음과 같이 계산됩니다.

![Gini Impurity](https://latex.codecogs.com/svg.latex?%5Ctext%7BGini%20Impurity%7D%20%3D%201%20-%20%5Csum_%7Bi%3D1%7D%5E%7Bk%7D%20(p_i)%5E2)

여기서:
- ![k](https://latex.codecogs.com/svg.latex?k)는 클래스의 수를 나타냅니다.
- ![p_i](https://latex.codecogs.com/svg.latex?p_i)는 데이터가 클래스 ![i](https://latex.codecogs.com/svg.latex?i)에 속할 확률을 나타냅니다.

정보 이득과 지니 불순도는 모두 Decision Tree에서 어떻게 데이터를 분할할지 결정하는 중요한 기준 중 하나로 사용됩니다.
