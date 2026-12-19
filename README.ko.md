# BLURD ToMATo

**BLU**rring mean shift, **R**egraph, **D**ensity merge: 짧게 흐린 뒤 ToMATo로 군집을 나누는 방법.

[English](https://github.com/busimm3318/BLURD-ToMATo/blob/main/README.md)

BLURD ToMATo는 점 데이터를 위한 밀도 기반 군집화 방법이다.

1. 가까운 이웃 그래프를 만든다.
2. 모든 점을 가까운 이웃들의 평균 쪽으로 두 번 옮긴다(짧은 블러링 평균 이동).
3. 옮긴 점들로 그래프를 다시 만든다.
4. ToMATo(지속성 기반 군집화)로 밀도의 봉우리를 병합한다.

흐리기는 이웃끼리 서로 독립인 잡음을 지운다. 예를 들어 군집 구조와 상관없는 좌표가 많을 때 효과가 있다. 그래프를 다시
만들면 흐리기 전에 군집 사이를 잇던 간선이 사라진다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/blur_rings-dark.png">
  <img alt="32차원의 두 고리: ToMATo는 잘못 나누고(ARI 0.01), 두 번 흐린 뒤 BLURD ToMATo는 고리를 찾는다(ARI 0.99). 잡음 좌표 30개의 퍼짐은 0.100에서 0.013으로 준다" src="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/blur_rings-light.png">
</picture>

*32차원 안의 두 고리. 처음 2개 좌표에 고리가 있고, 나머지 30개는 가우스 잡음(표준편차 0.1)이다. 고리 자체의 두 좌표로
보면 뚜렷하지만, 잡음 때문에 이웃 목록이 섞여서 ToMATo는 데이터를 잘못 나눈다. 두 번 흐리면 잡음 좌표가 약 8분의 1로
줄고, 다시 만든 그래프에서 BLURD ToMATo가 고리를 찾는다.*

```python
from blurd_tomato import BlurdToMATo

labels = BlurdToMATo(n_clusters=3).fit_predict(X)     # X: (점 개수, 차원 수) 배열
```

## 설치

```bash
pip install blurd-tomato                                         # PyPI에서
pip install "git+https://github.com/busimm3318/BLURD-ToMATo"     # 최신 main
```

Python 3.10 이상이 필요하다. 의존 패키지는 NumPy, Numba, SciPy, FAISS(`faiss-cpu`), PyNNDescent이다. Linux와
macOS에서 시험했다. 첫 호출 때 Numba 커널을 컴파일하느라 몇 초 걸리며, 컴파일 결과는 디스크에 저장된다.

FAISS와 PyNNDescent는 한 번 실행에 많아야 하나만 쓰이지만 둘 다 필수다. 평가한 파이프라인의 그래프를 이 둘이
만들기 때문이다(2만 개 미만은 FAISS, 2만 개부터는 NN-descent). 둘이 설치되어 있으면 평가 결과를 그대로 재현한다. 아직
초기 배포(0.1, 알파)라서 API가 바뀔 수 있다.

합성 데이터로 1분 안에 확인하려면 `blurd-tomato[bench]`를 설치하고, 이 저장소를 받은 폴더에서
`python benchmarks/benchmark.py`를 실행한다.

## 입력

- **거리.** 이웃은 유클리드 거리로 찾는다. `metric` 옵션은 없다.
- **척도.** 단위가 크게 다른 특성은 먼저 맞춰야 한다. 예를 들어 scikit-learn의 `StandardScaler`를 쓴다. 그러지
  않으면 퍼짐이 가장 큰 특성이 이웃을 정한다.
- **코사인 유사도.** 각 행을 먼저 L2 정규화한다. 단위 벡터에서는 $`\lVert a - b \rVert^2 = 2 - 2 \cos(a, b)`$이므로,
  코사인 유사도로 찾은 이웃과 같아진다.
- **중복점**은 허용하지만, 똑같은 점이 많으면 이웃 목록이 복사본으로 차서 이웃 범위가 좁아진다. 2차원 데이터에서는
  군집이 쪼개질 수 있다. 모든 점을 세 번씩 넣은 두 반달은 ARI가 1.0에서 0.65로 떨어졌다. 이럴 때는 서로 다른 행만으로
  군집화하고(`np.unique(X, axis=0, return_inverse=True)`) 결과를 원래 점에 되돌려 붙이면 된다.
- **NaN과 무한대 값**은 거부한다.

## 어디서 앞서고, 비슷하고, 뒤지는가

**요약.**

- **앞섬:** 두 반달 같은 휜 군집에 잡음 좌표가 섞였을 때, 군집이 서로 가깝거나 크기가 다를 때, 손글씨 숫자에서.
- **비슷함:** 쉬운 모양과 어려운 이미지 데이터에서. 큰 잡음 모양 데이터에서는 kNN-smoothing → ToMATo와 비슷하고 기존
  방법보다는 크게 앞선다.
- **뒤짐:** 가우스 덩어리, 단일세포 데이터, 회전하는 물체 사진, 퍼짐이나 밀도가 다른 군집에서.

아래 그림은 이 저장소의 모든 실험을 한 척도에 모은 것이다.

- **행.** 각 행은 데이터 한 종류다. 값은 그 행에 속한 데이터들의 평균 ARI다(1 = 실제 군집과 같음, 괄호 안은 데이터 수).
- **묶음.** 같은 데이터에서 가장 좋은 다른 방법과 BLURD ToMATo의 차이로 행을 묶었다.
- **비교 대상.** 기존 방법(ToMATo, k-means, 스펙트럴 군집화, HDBSCAN)과 kNN-smoothing → ToMATo다. 뒤의 것은 흐리기
  대신 kNN-smoothing(Wagner 외 2017)을 넣은 같은 파이프라인이다.
- **군집 수.** HDBSCAN을 뺀 모든 방법에 실제 군집 수를 주었다. HDBSCAN은 두 설정 중 ARI가 더 좋은 쪽을 받았고, 이는
  HDBSCAN에 유리하다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/overview-dark.png">
  <img alt="데이터 19종을 세 묶음으로 나눈 그림. 앞섬: 잡음 섞인 두 반달, 가까운 군집, 크기가 다른 군집, 손글씨 숫자. 비슷함: 쉬운 모양, 큰 잡음 모양, 잡음 섞인 두 고리, 늘어난 덩어리, 어려운 이미지 데이터 셋. 뒤짐: 가우스 덩어리(k-means), 단일세포 RNA 시퀀싱과 make_classification(스펙트럴 군집화), 물체 사진, Pendigits와 Letter(HDBSCAN), 퍼짐이나 밀도가 다른 군집(kNN-smoothing)" src="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/overview-light.png">
</picture>

*행은 네 실험에서 나왔다. 실험마다 자세한 내용과 그림은
[docs/evaluation.ko.md](https://github.com/busimm3318/BLURD-ToMATo/blob/main/docs/evaluation.ko.md)에 있다.*

- *연구 기록의 확인 데이터 60개: 사전 등록.*
- *kNN-smoothing → ToMATo, 일반 ToMATo와 비교한 한 요인 실험 다섯 개, 행마다 데이터 20개: 방향을 사전 등록.*
- *정답이 있는 실제 이미지·특징 데이터 8개: 예측을 사전 등록.*
- *시간 제한을 둔 큰 잡음 모양 데이터 12개: 서술용.*

### 앞서는 경우

- **잡음 좌표가 섞인 휜 군집.**
  - 8~64차원에 가우스 잡음 좌표가 붙은 두 반달: 0.96. kNN-smoothing → ToMATo는 0.83, 스펙트럴 군집화는 0.81이었다.
  - 잡음이 강할 때(표준편차 0.25, 64차원): 0.66 대 0.30.
  - 그래프를 다시 만들기 전에 흐리기가 잡음 좌표를 줄인다.
- **서로 가까운 군집.** 중심 거리가 군집 표준편차의 4배일 때 0.84 대 0.56이었다. 20개 모두에서 BLURD ToMATo가
  나았다. 흐리기는 반지름보다 넓은 틈을 건너 평균하지 않지만, kNN-smoothing은 건너서 평균한다.
- **크기가 다른 군집.** 크기 비율 16배에서 0.91 대 0.77이었다. 일반 ToMATo는 여기서 실패한다(ARI 0).
- **손글씨 숫자.**
  - MNIST와 EMNIST 숫자의 1만 4천 개 부분집합: 0.59 대 0.51.
  - 전체 데이터에서는 0.67(MNIST, 7만 개)과 0.90(EMNIST, 28만 개)이었다. 두 데이터 모두에서 다른 방법은 0.56을 넘지
    못했다.
- **속도.** 큰 잡음 모양 데이터에서는 데이터당 시간 제한이 일반 ToMATo 시간의 약 2배를 넘으면 BLURD ToMATo가 모든
  기존 방법을 앞선다.
  - 100초를 주어도 기존 방법은 최고 0.53이었다. BLURD ToMATo는 일반 ToMATo 시간의 1.7배(중앙값)만에 0.997에
    도달했다.
  - kNN-smoothing → ToMATo는 약 15 % 빠르고 정확도가 거의 같아서(0.98), 약 1.5~10초 제한에서는 이 방법이 앞선다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/time_budget-dark.png">
  <img alt="잡음 모양 데이터에서 데이터당 시간 제한 안에 얻는 평균 ARI. 작은 데이터와 큰 데이터 모두에서 BLURD ToMATo는 제한이 보통 ToMATo 시간의 약 2배가 되면 ToMATo, 스펙트럴, HDBSCAN, k-means를 앞서고 그 뒤로 계속 앞선다. 최종값은 작은 데이터 0.84, 큰 데이터 0.997" src="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/time_budget-light.png">
</picture>

*데이터 하나당 시간 제한 안에 얻는 정확도. 제한 안에 끝나지 않으면 0점이다.*

### 비슷한 경우

- **쉬운 모양.** 2차원이거나 잡음 좌표가 없는 반달과 고리: 모든 방법이 1에 가깝다.
- **큰 잡음 모양 데이터**(2만~10만 개).
  - BLURD ToMATo는 0.997, kNN-smoothing → ToMATo는 0.98이었다.
  - 기존 방법은 모두 크게 뒤졌다. 가장 좋은 것은 일반 ToMATo의 0.53이었고, HDBSCAN은 12개 중 6개를 100초 안에 끝내지
    못했다.
- **잡음 좌표가 섞인 두 고리.** BLURD ToMATo가 가장 높았지만 0.40에 그쳤다.
- **늘어난 가우스 덩어리.** 0.80으로 스펙트럴 군집화와 같았다.
- **어려운 이미지 데이터.** Fashion-MNIST, EMNIST 글자, KMNIST에서는 모든 방법의 평균이 0.3 미만이었다.
  - KMNIST는 BLURD ToMATo에 맞을 다섯 조건을 모두 갖춘 유일한 실제 데이터였고, 이 데이터에 대한 예측은 틀렸다.
  - 전체 데이터에서 BLURD ToMATo는 0.01, 일반 ToMATo는 0.09였다. 한 군집이 점의 91 %를 가져갔다. 클래스들이 따로
    떨어진 밀도 봉우리에 있지 않기 때문이다.

### 뒤지는 경우와 대신 쓸 방법

- **가우스 덩어리: k-means를 쓴다.** 10만 개 이하 데이터 11개에서 0.45 대 0.72였다. 10만 개, 32차원에서는 BLURD
  ToMATo 0.28, k-means 0.87이었다.
- **단일세포 RNA 시퀀싱과 `make_classification`: 스펙트럴 군집화를 쓴다.** 단일세포 13개에서 0.65 대 0.81,
  `make_classification` 4개에서 0.83 대 0.92였다.
- **회전하는 물체 사진, Pendigits, Letter: HDBSCAN이 나았다.** COIL-20과 COIL-100에서 0.46 대 0.72, Pendigits와
  Letter에서 0.40 대 0.48이었다. HDBSCAN의 설정은 정답을 보고 골랐다.
- **퍼짐이나 밀도가 다른 군집: kNN-smoothing → ToMATo를 쓴다.**
  - 퍼짐 비율 4배에서 0.63 대 0.88.
  - 안쪽 고리가 더 빽빽한 두 고리에서 0.38 대 0.74.
  - BLURD ToMATo의 반지름은 하나뿐이라 넓게 퍼진 군집의 점은 거의 움직이지 않는다.
  - kNN-smoothing → ToMATo는 패키지에 없다. `benchmarks/time_budget.py`에 `knn_smoothing_tomato`로 들어 있다.
- **군집마다 점이 너무 적을 때.** 군집의 점 수가 이웃 수(48) 정도보다 적으면 모든 방법이 실패했다.

## 작동 방식

1. **그래프.** 모든 점의 가까운 이웃 m = 48개를 찾는다. 3차원 이하는 KD-트리, 2만 개 미만은 FAISS 정확 탐색,
   2만 개부터는 NN-descent(PyNNDescent)를 쓴다.
2. **흐리기.** r을 24번째 이웃까지 거리의 중앙값으로 둔다. 두 번에 걸쳐, 매번 모든 점을 자신과 목록의 이웃 중 r보다
   가까운 것들의 평균으로 옮긴다.
3. **그래프 다시.** 흐린 점들 사이에서 가까운 이웃 48개를 다시 찾는다.
4. **병합.** 높이 log(이웃 거리 평균)에 ToMATo를 적용한다. 지속성이 가장 큰 k개 군집을 남기고, k가 없으면 지속성
   값의 가장 큰 틈에서 자른다.

각 단계가 필요한 이유(연구 기록의 제거 실험에서):

- **병합은 다시 만든 그래프에서 해야 한다.** 처음 그래프로 병합하면 실패했다. 군집 사이의 간선이 흐리기 뒤에도 남기
  때문이다.
- **흐리기는 짧아야 한다.** 더 흐리면 얇은 모양이 무너진다(아래 그림).
- **평범한 평탄 커널로 충분하다.** 높이 필터를 넣은 변형이 더 낫지 않았다(−0.016 ARI). 같은 구조에서
  kNN-smoothing보다도 나았다(+0.049 ARI, 95 % 구간 [+0.013, +0.093]).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/rounds-dark.png">
  <img alt="확인 데이터 60개에서 흐리기 횟수에 따른 평균 ARI와 시간: 1회째 +0.12, 2회째 +0.03, 그 뒤 감소. 시간은 1회째부터 보통 ToMATo의 약 2배" src="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/rounds-light.png">
</picture>

*확인 데이터 60개에서 흐리기 횟수에 따른 정확도와 시간(사전 등록하지 않은 측정).*

- **정확도:** 1회째가 평균 ARI를 +0.12, 2회째가 +0.03 올린다. 그 뒤로는 얇은 모양이 무너져서 평균이 떨어진다. 다만 큰
  데이터와 덩어리 데이터는 조금씩 더 오른다.
- **시간:** 그래프를 다시 만드는 비용 때문에 한 번 뛰어 보통 ToMATo의 약 2배가 된다. 그 뒤 한 회차마다 늘어나는 시간은
  ToMATo 시간의 약 3 %다.

## 수식으로 본 방법

**기호.**

- $`x_1, \dots, x_n \in \mathbb{R}^D`$는 점들이다.
- $`N(i)`$는 점 $`i`$의 $`m`$-최근접 이웃 번호들이다(기본 $`m = 48`$).

**두 방법이 같은 부분: ToMATo 병합**(Chazal 외 2013). 점 $`y_i`$와 이웃 그래프 $`N'(i)`$ 위에서 돈다. 밀도 추정은
이웃 거리 평균의 역수다.

```math
\hat f_i = \Big( \frac{1}{m} \sum_{j \in N'(i)} \lVert y_i - y_j \rVert \Big)^{-1}
```

$`\hat f`$가 큰 점부터 차례로 넣는다. 각 점은 자신보다 빽빽한 이웃 중 가장 빽빽한 이웃의 군집에 붙고, 그런 이웃이
없으면 새 군집을 시작한다.

```math
g(i) = \arg\max_{j \in N'(i),\ \hat f_j > \hat f_i} \hat f_j
```

점 $`i`$가 봉우리 $`p`$와 $`q`$($`\hat f_p > \hat f_q`$)의 두 군집을 이으면, $`q`$의 군집이 다음 지속성으로 $`p`$의
군집에 합쳐진다.

```math
\pi_q = \log \hat f_q - \log \hat f_i .
```

지속성이 가장 큰 $`k`$개 봉우리를 남긴다. ToMATo 논문은 이를 $`\pi \ge \tau`$인 봉우리를 남기는 것으로 적는다.

**다른 부분: 병합에 어떤 점과 어떤 그래프를 주는가.**

| | ToMATo | BLURD ToMATo |
|---|---|---|
| 점 $`y_i`$ | $`x_i`$ | $`x_i^{(2)}`$, 두 번 흐린 점 |
| 그래프 $`N'(i)`$ | $`N(i)`$, 입력 그래프 | $`y_i`$의 $`m`$-최근접 이웃, 새로 만든다 |

**흐리기**(BLURD ToMATo만). $`x^{(0)} = x`$로 두고, $`r`$을 $`(m/2)`$번째 이웃까지 거리의 중앙값으로 둔다.
$`t = 0, 1`$에 대해:

```math
x_i^{(t+1)} = \frac{1}{\lvert S_i^{(t)} \rvert} \sum_{j \in S_i^{(t)}} x_j^{(t)},
\qquad
S_i^{(t)} = \{i\} \cup \{\, j \in N(i) : \lVert x_i^{(t)} - x_j^{(t)} \rVert < r \,\}
```

이는 Cheng(1995)의 블러링 평균 이동을 평탄 커널로 쓰되, 세 가지를 제한한 것이다.

```math
\underbrace{x_i^{(t+1)} = \frac{\sum_{j} K\big(\lVert x_i^{(t)} - x_j^{(t)} \rVert\big)\, x_j^{(t)}}{\sum_{j} K\big(\lVert x_i^{(t)} - x_j^{(t)} \rVert\big)}}_{\text{blurring mean shift: all } j,\ \text{until convergence}}
\qquad\longrightarrow\qquad
\underbrace{x_i^{(t+1)} = \frac{1}{\lvert S_i^{(t)} \rvert} \sum_{j \in S_i^{(t)}} x_j^{(t)}}_{\text{BLURD: } j \in \{i\} \cup N(i)\ \text{within}\ r,\ \ t = 0, 1}
```

- **후보:** 모든 점이 아니라 입력 자신의 이웃 목록 $`N(i)`$만 쓴다.
- **커널:** 평탄 커널이며, 반경 $`r`$은 입력에서 정해 고정한다.
- **횟수:** 수렴할 때까지가 아니라 두 번만 한다. 수렴할 때까지 돌리면 모든 군집이 한 점으로 무너진다.

`step` 매개변수 $`\alpha`$는 갱신식을 $`x_i^{(t+1)} = x_i^{(t)} + \alpha\,\big(\text{mean}_{S_i^{(t)}} - x_i^{(t)}\big)`$로
일반화한다. 기본값은 $`\alpha = 1`$이다.

## 평가의 한계

- **실제 군집 수를 주었다.** HDBSCAN을 뺀 모든 방법이 그렇다. 주지 않았을 때 연구 데이터 중 2만 개 미만 89개에서의 결과는 다음과 같다
  (`benchmarks/unknown_k.py`, 사전 등록 안 함).
  - 자동 k로 돌린 BLURD ToMATo의 평균 ARI는 0.675였다. 실제 k를 주면 0.737이다.
  - 실제 정답을 보고 네 설정 중 가장 좋은 것을 받은 HDBSCAN은 0.631이었다. 차이 +0.045 [−0.027, +0.118]는 뚜렷하지
    않다.
  - BLURD ToMATo는 모양(0.82 대 0.75)과 덩어리(0.54 대 0.36)에서 앞섰고, 실제 데이터(0.48 대 0.67)에서 뒤졌다.
  - 실제 k를 찾은 것은 둘 다 절반 정도다(89개 중 49개, 50개).
- **합성 데이터의 계열이 같다.** 개발과 확인에 같은 생성기(반달, 고리, scikit-learn 덩어리)를 썼다. 시드와 설정은
  새로 잡았지만 새 계열은 없었다. 실제 데이터는 14개이고 그중 13개가 단일세포 RNA 시퀀싱이다. 이미지와 특징 데이터는
  따로 한 실제 데이터 실험([docs/evaluation.ko.md](https://github.com/busimm3318/BLURD-ToMATo/blob/main/docs/evaluation.ko.md) 4절)에서만 시험했다.
- **조정 조건이 같지 않다.** BLURD ToMATo의 두 설정(횟수, 걸음)은 개발 데이터로 골랐다. 스펙트럴 군집화와 k-means는
  정해 둔 공통 설정으로 돌렸다. HDBSCAN은 두 설정 중 ARI가 더 좋은 쪽을 받았고, 이는 HDBSCAN에 유리한 선택이다.
- **일부 결과는 재사용했다.** 실제 14개와 큰 데이터 6개에서 다른 방법의 결과는 기록의 앞선 연구에서 가져왔다(같은
  데이터, 같은 코드). 이 20개는 그 전에 본 데이터다.
- **시간은 기계에 따라 다르다.** 클라우드 컨테이너에서 잰 실제 경과 시간이다. 시간 제한 실험은 4코어를 썼다.

## API

```python
BlurdToMATo(n_clusters=None, n_neighbors=48, rounds=2, step=1.0, graph="auto")
```

**매개변수.**

- `n_clusters`: 군집 수. `None`이면 가장 큰 틈 규칙을 쓴다. 이웃 그래프의 서로 떨어진 조각은 각각 군집으로 남는다.
  그래서 조각이 k개보다 많으면 k개보다 많은 군집이 나오고 경고가 뜬다.
- `n_neighbors`: 이웃 목록 크기 m. n − 1을 넘지 않게 줄인다.
- `rounds`: 흐리기 횟수. `0`이면 m-최근접 이웃 그래프 위의 보통 ToMATo가 된다.
- `step`: 한 회차에 이웃 평균 쪽으로 옮기는 비율.
- `graph`: `"auto"`, `"kdtree"`, `"exact"`, `"nndescent"` 중 하나.

**`fit(X)` 뒤에 생기는 속성.**

- `labels_`: 군집 번호 0 … K−1.
- `representatives_`: 군집마다 가장 빽빽한 점의 번호.
- `blurred_`: 옮긴 점들.
- `heights_`: 흐린 뒤의 log(이웃 거리 평균). 낮을수록 빽빽하다.
- `persistence_`: 국소 최소점마다 (높이, 지속성) 한 행. 지속성이 큰 순서다. 떨어진 조각마다 가장 깊은 최소점은
  `inf`다.
- `n_pieces_`: 그래프의 연결 성분 수.
- `radius_`: 흐리기 반경 r.
- `neighbors_`: 다시 만든 그래프의 (거리, 인덱스).
- `n_neighbors_`, `graph_`: 실제로 쓴 값.

**k 정하기.** 알면 `n_clusters`를 주는 것이 좋다. 평가에서는 항상 k를 주었다. 주지 않으면 지속성 값의 가장 큰 틈에서
자른다. 이 규칙은 연구 데이터 94개(개발 34개, 확인 60개) 중 52개에서 실제 k를 찾았다. 직접 고르고 싶으면
`persistence_`의 지속성 도표를 보면 된다.

`blurd_tomato(X, n_clusters=None, **kwargs)`는 군집 번호를 바로 돌려준다. 구성 요소인 `knn_graph`, `blur`, `merge`,
`reference_radius`도 내보낸다.

## 유래와 출처

BLURD ToMATo는 LiftClust 연구 프로젝트에서 나왔다. 사전 등록, 계획 변경, 틀린 예상을 모두 남긴 전체 기록은
[커밋 `e8abbd5`의 `docs/results.md`](https://github.com/busimm3318/BLURD-ToMATo/blob/e8abbd5/docs/results.md)
16.7~16.10절에 있다. 버전 0.1.0은 그 파이프라인(`experiments/fast_plain.py`, 2회, 전체 걸음)을 기록의 데이터
94개 모두에서 군집 번호까지 똑같이 재현한다.

버전 0.1.1은 연구 파이프라인에도 있던 버그를 고쳤다. 점들이 겹치면(2차원에서 흐리기가 그렇게 만들 수 있다) 점이 자기
자신의 이웃으로 들어갈 수 있었다. 이 수정으로 94개 중 18개의 군집 번호가 바뀌었고, 대부분 아주 조금이다. 확인 데이터
60개의 평균 ARI는 0.7275에서 0.7271이 된다. 2차원 개발 데이터 하나에서는 지속성이 거의 같은(1.01과 0.98) 두 밀도
봉우리의 순서가 뒤바뀌어 ARI가 0.99에서 0.01로 떨어졌다.

실험별 자세한 내용은 [docs/evaluation.ko.md](https://github.com/busimm3318/BLURD-ToMATo/blob/main/docs/evaluation.ko.md)에 있다. 그림은 `benchmarks/figures.py`가 `benchmarks/results/`의 CSV 파일로 그린다. 흐리기 횟수 측정은
`benchmarks/rounds_sweep.py`, 큰 데이터의 시간 제한 실험은 `benchmarks/time_budget.py`다.

LiftClust 고유의 장치는 하나도 남지 않았다. BLURD ToMATo는 알려진 부분들을 묶은 것이며, 기여는 그 조합과 평가다.

- **ToMATo:** F. Chazal, L. J. Guibas, S. Y. Oudot, P. Skraba. *Persistence-based clustering in Riemannian
  manifolds.* Journal of the ACM 60(6), 2013.
- **블러링 평균 이동:**
  - K. Fukunaga, L. Hostetler. IEEE Transactions on Information Theory, 1975.
  - Y. Cheng. *Mean shift, mode seeking, and clustering.* IEEE TPAMI, 1995.
  - M. Á. Carreira-Perpiñán. *Fast nonparametric clustering with Gaussian blurring mean-shift.* ICML 2006.
- **NN-descent:** W. Dong, M. Charikar, K. Li. WWW 2011 (PyNNDescent 사용).
- **FAISS:** J. Johnson, M. Douze, H. Jégou. IEEE Transactions on Big Data, 2019.

## 라이선스

Apache License 2.0. [LICENSE](https://github.com/busimm3318/BLURD-ToMATo/blob/main/LICENSE)를 보라.
