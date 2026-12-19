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

## 어디에 맞는가: 시간 제한이 있을 때

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/time_budget-dark.png">
  <img alt="잡음 모양 데이터에서 데이터당 시간 제한 안에 얻는 평균 ARI. 작은 데이터와 큰 데이터 모두에서 BLURD ToMATo는 제한이 보통 ToMATo 시간의 약 2배가 되면 ToMATo, 스펙트럴, HDBSCAN, k-means를 앞서고 그 뒤로 계속 앞선다. 최종값은 작은 데이터 0.84, 큰 데이터 0.997" src="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/time_budget-light.png">
</picture>

*잡음 모양 데이터에서 데이터 하나당 시간 제한 안에 얻는 정확도. 두 반달 또는 두 고리에 가우스 잡음 좌표를 더한
데이터로, 연구 기록에서 BLURD ToMATo가 가장 강했던 종류다. 제한 안에 끝나지 않으면 0점이고, HDBSCAN은 100초에서
멈췄다. 왼쪽은 확인 데이터의 모양 24개, 오른쪽은 `benchmarks/time_budget.py`로 새로 만든 큰 데이터 12개다(서술용,
사전 등록 안 함).*

데이터마다 정해진 시간 안에 군집화를 끝내야 한다면:

- **아주 짧은 제한**(보통 ToMATo 자체의 실행 시간보다 짧을 때): k-means와 일부 ToMATo 실행만 끝나고, k-means는 이 모양을
  가르지 못한다(ARI 0.13).
- **보통 ToMATo 시간의 약 2배 이상:** BLURD ToMATo가 기존 방법 중 가장 정확하고, 그보다 긴 모든 제한에서 계속 앞선다.
  필요한 시간은 큰 데이터에서 ToMATo의 1.7배(중앙값), 작은 데이터에서 2.4배였다. 큰 데이터에서 평균 ARI 0.997에
  도달했다. 100초를 주어도 다른 방법은 ToMATo 0.53, 스펙트럴 0.42, HDBSCAN 0.28(12개 중 6개 미완료), k-means 0.13이었다.
- **유일한 근접 경쟁자**는 흐리기 대신 kNN-smoothing을 넣은 같은 파이프라인(kNN-smoothing → ToMATo)이다. 약 15 %
  빠르고 조금 덜 정확하다(큰 데이터 0.982, 작은 데이터 0.80 대 0.84). 그래서 큰 데이터에서 약 1.5~10초 제한에서는 이
  방법이 앞선다. 둘이 어디서 갈리는지는 다음 절에 있다.

## BLURD ToMATo와 kNN-smoothing → ToMATo 중 무엇을 쓸까

두 파이프라인 모두 잡음을 줄이고, 그래프를 다시 만들고, ToMATo로 병합한다. 다른 점은 한 점을 어떤 이웃들과
평균하느냐다.

- **BLURD ToMATo**는 데이터 전체에 하나뿐인 반경 r 안의 이웃만 평균한다. r보다 넓은 틈을 건너 평균하지 않지만, r보다
  훨씬 넓게 퍼진 군집의 점은 거의 옮기지 못한다.
- **kNN-smoothing**은 거리와 상관없이 가장 가까운 k개를 평균한다. 모든 군집을 고르게 다듬지만, 경계 근처의 점은 옆
  군집과 섞여 평균된다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/denoisers-dark.png">
  <img alt="조건 하나씩만 바꾼 다섯 실험: 군집이 가까울수록, 크기가 다를수록, 반달의 잡음이 클수록 BLURD ToMATo가 낫고, 군집 퍼짐이 다를수록, 그리고 중간 잡음의 두 고리에서는 kNN-smoothing이 낫다" src="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/denoisers-light.png">
</picture>

*조건 하나씩만 바꾼 다섯 실험. 점마다 새 데이터 20개의 평균이다(`benchmarks/denoiser_contrast.py`). 각 실험의 예상
방향은 실행 전에 커밋했고, 다섯 가지 모두 맞았다. 모두 95 % 구간이 0을 포함하지 않는다.*

- **BLURD ToMATo를 쓸 때**는 세 경우다.
  - 군집이 서로 가까울 때: 중심 간격이 표준편차의 4배일 때 +0.28이고, 20개 데이터 중 20개에서 나았다.
  - 군집 크기가 다를 때: 크기 비율 16배에서 +0.15.
  - 잡음 좌표가 강할 때: 두 반달, 표준편차 0.25에서 +0.36.
- **kNN-smoothing → ToMATo를 쓸 때**는 군집마다 퍼짐이나 밀도가 크게 다를 때다.
  - 퍼짐 비율 4배에서 kNN-smoothing이 +0.25.
  - 두 고리, 표준편차 0.1에서 +0.36. 안쪽 고리가 바깥쪽보다 빽빽하다.
- **둘 다 실패**하는 경우는 군집의 점 수가 이웃 수(48) 정도보다 적을 때다. 크기 비율 32배에서 작은 군집은 점이
  47개였고, 모든 방법이 0점이었다.
- **속도**는 데이터 크기에 따라 다르다. 이 3,000개 규모에서는 kNN-smoothing이 BLURD ToMATo 시간의 1.27배였다. 시간
  제한 실험의 큰 데이터에서는 0.86배였다.

기록의 확인 데이터 60개도 같은 방향을 가리킨다. 사전 등록한 차이는 BLURD ToMATo 쪽으로 +0.049 [+0.013, +0.093]였다.
- **BLURD ToMATo가 크게 앞선 곳:** 군집이 많거나 크기가 다른 덩어리 데이터(최대 +0.53)와 단일세포 데이터 두 개(+0.40,
  +0.19).
- **kNN-smoothing이 앞선 곳:** 군집마다 퍼짐이 다른 덩어리 데이터 4개 중 3개(최대 +0.12).

아래의 실제 이미지·특징 데이터에서는 33번 실행 중 29번 BLURD ToMATo가 kNN-smoothing을 이겼다.
나머지 4번은 kNN-smoothing이 앞섰다. COIL-100(0.001 차이), Letter, Fashion-MNIST 부분집합 하나, KMNIST 전체다.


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

## 여러 종류의 데이터 60개에서의 평가

모든 기준은 확인 실행 전에 적어서 커밋했다. 설정(2회, 전체 걸음)은 따로 둔 개발 데이터 34개로 골랐다. HDBSCAN을 뺀
모든 방법에 실제 군집 수를 주었다. 결과는 연구 파이프라인으로 쟀고, 버전 0.1.0이 이를 그대로 재현한다. 버전 0.1.1은
60개 평균을 0.7275에서 0.7271로 바꾼다(*유래와 출처* 참고).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/groups-dark.png">
  <img alt="데이터 종류별 여섯 방법의 평균 ARI: BLURD ToMATo는 모양과 전체에서 가장 좋고, 덩어리는 k-means, 실제 데이터는 스펙트럴, 큰 데이터는 kNN-smoothing이 근소하게 가장 좋다" src="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/groups-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/methods-dark.png">
  <img alt="여섯 방법의 평균 ARI와 데이터당 시간 중앙값. BLURD ToMATo는 60개 전체에서 가장 정확하고, 큰 데이터에서 스펙트럴과 HDBSCAN보다 훨씬 빠르다" src="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/methods-light.png">
</picture>

확인 데이터 60개:

- **모양(24):** 두 반달 또는 두 고리, 1,500개 점, 2·8·32·64차원. 추가 좌표는 표준편차 0, 0.1, 0.2의 가우스 잡음이다.
- **덩어리(16):** scikit-learn의 덩어리(보통, 크기 다양, 비등방)와 `make_classification`. 465~6,001개 점, 4~64차원이다.
- **실제(14):** 단일세포 RNA 시퀀싱 13개와 COIL-20 이미지. PCA로 50차원으로 줄였다.
- **큰 데이터(6):** 20,000~100,000개 점의 모양과 덩어리, 16~64차원이다.

모양과 덩어리 40개는 새 데이터였다. 실제와 큰 데이터는 기록의 앞선 연구에서 이미 쓴 데이터지만, 이 설정을 고르는 데는
쓰지 않았다. 여기서 다른 방법의 결과는 그 연구의 것을 가져왔다(같은 데이터, 같은 코드).

방법 설정:

- **스펙트럴 군집화:** 10-이웃 유사도와 `cluster_qr`.
- **HDBSCAN:** min_cluster_size 5와 n/2k 중 ARI가 더 좋은 쪽. 잡음 점은 가장 가까운 군집에 넣었다.
- **kNN-smoothing → ToMATo:** 흐리기 대신 kNN-smoothing(Wagner 외 2017)을 넣은 같은 파이프라인.

사전 등록한 결과(60개에 대한 짝지은 ARI 평균 차이, 95 % 부트스트랩 구간):

- ToMATo 대비: **+0.153** [+0.091, +0.221]. 시간은 ToMATo 중앙값의 2.4배였다.
- kNN-smoothing → ToMATo 대비: **+0.049** [+0.013, +0.093].

사전 등록하지 않은 비교(보고만 함):

- 스펙트럴 군집화 대비 +0.070이며, 구간이 0을 포함한다.
- HDBSCAN 대비 +0.209.
- k-means 대비 +0.292.
- 큰 데이터 6개에서 시간 중앙값은 스펙트럴의 0.23배, HDBSCAN의 0.05배였다.

**잘 맞는 경우.** 볼록하지 않은 군집(고리, 반달, 휜 모양)에 잘 맞는다. 군집과 상관없는 잡음 좌표가 많은 데이터에도
맞는다. 스펙트럴 군집화가 느린 큰 데이터에도 쓸 만하다.

**맞지 않는 경우.**

- 많이 겹친 가우스 덩어리에서는 k-means가 낫다. 10만 개, 32차원에서 BLURD ToMATo는 0.275, k-means는 0.867이었다.
- 덩어리와 실제 데이터에서는 스펙트럴 군집화와 k-means가 더 정확했다.

**k 정하기.** 알면 `n_clusters`를 주는 것이 좋다. 위 평가는 항상 k를 주었다. 주지 않으면 지속성 값의 가장 큰 틈에서
자른다. 이 규칙은 연구 데이터 94개(개발 34개, 확인 60개) 중 52개에서 실제 k를 찾았다. 직접 고르고 싶으면
`persistence_`의 지속성 도표를 보면 된다.

합성 데이터로 1분 안에 확인하려면 `blurd-tomato[bench]`를 설치하고, 이 저장소를 받은 폴더에서
`python benchmarks/benchmark.py`를 실행한다.

## 조건으로 고른 실제 이미지·특징 데이터

BLURD ToMATo는 다섯 조건을 갖춘 데이터에 맞을 것으로 보았다. 군집 수를 알고, 군집이 볼록하지 않고, 잡음만 담은
좌표가 있고, 군집별 퍼짐이 비슷하고, 군집마다 점이 충분한 데이터다. 이 실험은 그런 조건의 큰 실제 데이터를 찾아
BLURD ToMATo를 kNN-smoothing → ToMATo, 일반 ToMATo, HDBSCAN과 비교했다(`benchmarks/real_data.py`). 데이터 선택
규칙과 예측은 네 방법 중 어느 것도 돌리기 전에 커밋했다.

- **후보.** 정답이 있는 데이터 8개다.
  - MNIST, Fashion-MNIST, KMNIST, EMNIST 숫자·글자: 픽셀을 PCA로 50차원으로 줄였다.
  - COIL-100: 회색 32 × 32 이미지를 PCA로 50차원으로 줄였다.
  - Pendigits, Letter: 표준화한 특징이다.

  실제 3차원 point cloud는 넣지 않았다. 그런 데이터에는 잡음만 담은 좌표가 없고, 떨어진 물체에 정답을 붙인
  데이터도 구하지 못했다.
- **조건.** 정답과 데이터만으로 쟀다.
  - 다섯 조건을 모두 갖춘 것은 KMNIST뿐이었다.
  - MNIST와 EMNIST 숫자는 잡음 좌표 조건만 못 맞췄다. 분산의 약 25 %가 클래스 정보가 없는 방향에 있어, 기준인
    30 %에 못 미쳤다.
  - 나머지 다섯은 더 많은 조건을 못 맞췄다.
- **실행.** 2만 8천 개 이상인 데이터는 겹치지 않는 1만 4천 개짜리 무작위 부분집합 다섯 개와 전체로 돌렸다. 더 작은
  데이터는 전체로만 돌렸다. HDBSCAN을 뺀 모든 방법에 실제 클래스 수를 주었다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/real_data-dark.png">
  <img alt="실제 데이터 8개에서 네 방법의 ARI: KMNIST에서는 모두 실패하고, MNIST와 EMNIST 숫자에서는 BLURD ToMATo가 가장 좋으며 EMNIST 숫자 28만 개에서 0.90에 이른다. COIL-100, Pendigits, Letter에서는 HDBSCAN이 가장 좋다" src="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/real_data-light.png">
</picture>

예측과 비교한 결과:

- **다섯 조건을 모두 갖춘 KMNIST: 예측이 틀렸다.**
  - 모든 방법이 0.19 미만이었다.
  - BLURD ToMATo는 부분집합 다섯 개 모두에서 kNN-smoothing을 이겼지만, 두 개에서는 일반 ToMATo에 졌다(0.001,
    0.034 차이).
  - 전체에서 BLURD ToMATo는 0.014로 kNN-smoothing(0.037)과 일반 ToMATo(0.094)에 뒤졌다.
  - 원인(사후 확인): 한 군집이 점의 91 %를 가져갔다. 나머지 아홉은 작고 빽빽한 무리였고, 대부분 한 클래스에서
    나왔다(최대 98 %). 클래스들이 따로 떨어진 밀도 봉우리에 있지 않다. 조건은 이를 재지 않았다. 가장 가까운 이웃
    10개가 같은 클래스인지(95 %가 그렇다)는 쟀지만, 클래스 사이에 밀도 골짜기가 있는지는 재지 않았다.
- **잡음 좌표만 빠진 MNIST와 EMNIST 숫자: 예측이 맞았다.**
  - 12번 실행 모두에서 BLURD ToMATo의 ARI가 가장 높았다.
  - 부분집합 평균 ARI는 MNIST 0.58, EMNIST 숫자 0.60이었다.
  - 전체에서는 0.67과 0.90이었다. 두 전체 데이터에서 다른 방법은 0.56을 넘지 못했다.
- **클래스 퍼짐 차이가 가장 큰 COIL-100과 Pendigits(29배, 2.5배): 절반만 맞았다.**
  - COIL-100에서는 kNN-smoothing이 BLURD ToMATo와 같았다(0.328 대 0.327).
  - Pendigits에서는 같지 않았다(0.52 대 0.71).
  - ARI로 설정을 고른 HDBSCAN이 둘 다에서 가장 좋았고(0.66, 0.76), Letter에서도 그랬다.

사전 등록하지 않은 것:

- **33번 실행 전체의 승패.** BLURD ToMATo의 ARI가 kNN-smoothing보다 높은 경우는 29번, 일반 ToMATo보다 29번,
  HDBSCAN보다 28번이었다. 한 데이터의 부분집합들은 서로 독립이 아니므로, 이 횟수는 독립된 검정이 아니다.
- **1만 4천 개에서의 시간.** BLURD ToMATo 약 1초, kNN-smoothing 약 2초, 일반 ToMATo 0.5초, HDBSCAN 8~20초.
- **7만 개에서의 시간.** BLURD ToMATo 4~6초, HDBSCAN 195~430초.
- **EMNIST 숫자(28만 개)에서의 시간.** BLURD ToMATo 20초. HDBSCAN은 600초 안에 끝나지 않았다.
- **크기의 효과.** 점이 많아져서 BLURD ToMATo가 좋아진 것은 숫자 데이터뿐이었다. EMNIST 숫자에서는 1만 4천 개의
  0.60에서 28만 개의 0.90으로 올랐다. KMNIST, Fashion-MNIST, EMNIST 글자에서는 떨어졌다.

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
  위의 실제 데이터 실험에서만 시험했다.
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

그림은 `benchmarks/figures.py`가 `benchmarks/results/`의 CSV 파일로 그린다. 흐리기 횟수 측정은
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
