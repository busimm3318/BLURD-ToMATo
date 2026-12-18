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

## 작동 방식

| 단계 | 하는 일 | 기본값 |
|---|---|---|
| 1. 그래프 | 모든 점의 m-최근접 이웃. 3차원 이하는 KD-트리, 2만 개 미만은 FAISS 정확 탐색, 2만 개부터는 NN-descent(PyNNDescent) | m = 48 |
| 2. 흐리기 | r = (m/2)번째 이웃까지 거리의 중앙값. 매 회차마다 모든 점을, 자신과 목록에 있는 이웃 중 r보다 가까운 것들의 평균으로 옮긴다. 고정된 이웃 목록 위의 평탄 커널 블러링 평균 이동을 일찍 멈춘 것이다 | 2회, 전체 걸음 |
| 3. 그래프 다시 | 옮긴 점들의 m-최근접 이웃 그래프 | |
| 4. 병합 | 높이 log(이웃 거리 평균)에 ToMATo를 적용한다. 가장 빽빽한 점부터 차례로 넣는다. 각 점은 이미 들어간 이웃 중 가장 빽빽한 이웃의 군집에 붙는다. 만나는 군집들은 지속성에 따라 합친다. 가장 지속성이 큰 k개 군집을 남긴다. k가 없으면 지속성 값의 가장 큰 틈에서 자른다 | |

각 단계가 필요한 이유(연구 기록의 제거 실험에서):

- **병합은 다시 만든 그래프에서 해야 한다.** 처음 그래프로 병합하면 실패했다. 군집 사이의 간선이 흐리기 뒤에도 남기
  때문이다.
- **흐리기는 짧아야 한다.** 더 흐리면 얇은 모양이 무너진다. 개발용 2차원 모양 6개에서 전체 걸음으로 2회 옮기면 ARI
  0.997, 3회는 0.813, 5회는 0.315였다.
- **평범한 평탄 커널로 충분하다.** 높이 필터를 넣은 변형이 더 낫지 않았다(−0.016 ARI). 같은 구조에서
  kNN-smoothing보다도 나았다(+0.049 ARI, 95 % 구간 [+0.013, +0.093]).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/rounds-dark.png">
  <img alt="확인 데이터 60개에서 흐리기 횟수에 따른 평균 ARI와 시간: 1회째 +0.12, 2회째 +0.03, 그 뒤 감소. 시간은 1회째부터 보통 ToMATo의 약 2배" src="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/rounds-light.png">
</picture>

*확인 데이터 60개에서 흐리기 횟수에 따른 정확도와 시간. 이 측정은 사전 등록하지 않았다.*

- **정확도:** 1회째가 평균 ARI를 +0.12, 2회째가 +0.03 올린다. 그 뒤로는 얇은 모양이 무너져서 평균이 떨어진다. 다만 큰
  데이터와 덩어리 데이터는 조금씩 더 오른다.
- **시간:** 그래프를 다시 만드는 비용 때문에 한 번 뛰어 보통 ToMATo의 약 2배가 된다. 그 뒤 한 회차마다 늘어나는 시간은
  ToMATo 시간의 약 3 %다.

## 수식으로 본 방법

**기호.**

- $`x_1, \dots, x_n \in \mathbb{R}^D`$는 점들이다.
- $`N(i)`$는 점 $`i`$의 $`m`$-최근접 이웃 번호들이다(기본 $`m = 48`$).
- $`\hat f`$는 $`k`$-최근접 이웃 밀도 추정으로, 이웃 거리 평균의 역수다. 병합은 $`\hat f`$의 순서와
  $`\log \hat f`$의 차이에만 의존한다.

보통 ToMATo와 BLURD ToMATo를 나란히 적었다. 둘 다 이 패키지에 구현된 그대로이며, 보통 ToMATo는 `rounds=0`이다.

| 단계 | ToMATo (Chazal 외 2013) | BLURD ToMATo |
|---|---|---|
| 1. 그래프 | $`x`$ 위의 $`N(i)`$ | $`x`$ 위의 $`N(i)`$ |
| 2. 흐리기 | 없음: $`y_i = x_i`$ | $`r = \operatorname{median}_i \lVert x_i - x_{i,(m/2)} \rVert`$, 곧 $`(m/2)`$번째 이웃까지 거리의 중앙값. $`x^{(0)} = x`$로 두고 $`t = 0, 1`$에 대해 $`S_i^{(t)} = \{i\} \cup \{\, j \in N(i) : \lVert x_i^{(t)} - x_j^{(t)} \rVert < r \,\}`$, $`x_i^{(t+1)} = \frac{1}{\lvert S_i^{(t)} \rvert} \sum_{j \in S_i^{(t)}} x_j^{(t)}`$. 그 뒤 $`y_i = x_i^{(2)}`$ |
| 3. 병합용 그래프 | $`N'(i) = N(i)`$ | $`N'(i)`$ = $`y_i`$의 $`m`$-최근접 이웃. 새로 만든다 |
| 4. 밀도 | $`\hat f_i = \Big( \frac{1}{m} \sum_{j \in N'(i)} \lVert y_i - y_j \rVert \Big)^{-1}`$ | 같은 식을 흐린 $`y`$ 위에서 |
| 5. 봉우리 찾기 | $`\hat f`$가 큰 점부터 차례로 넣는다. $`g(i) = \arg\max_{j \in N'(i),\ \hat f_j > \hat f_i} \hat f_j`$. 그런 $`j`$가 없으면 $`i`$가 새 군집의 봉우리가 된다 | 같음 |
| 6. 병합 | $`i`$가 봉우리 $`p`$와 $`q`$($`\hat f_p > \hat f_q`$)의 두 군집에 닿으면, $`q`$의 군집이 지속성 $`\pi_q = \log \hat f_q - \log \hat f_i`$로 $`p`$의 군집에 합쳐진다 | 같음 |
| 7. 출력 | 봉우리의 $`\pi \ge \tau`$인 군집들. 이 패키지에서는 $`\pi`$가 가장 큰 $`k`$개 봉우리 | 같음 |

다른 것은 2행과 3행뿐이다. 입력 자신의 이웃 목록 위에서 두 번 흐리고, 흐린 점들로 그래프를 새로 만든다. 병합(4~7행)은
그대로다.

흐리기는 Cheng(1995)의 블러링 평균 이동을 평탄 커널로 쓰되, 세 가지를 제한한 것이다.

```math
\underbrace{x_i^{(t+1)} = \frac{\sum_{j} K\big(\lVert x_i^{(t)} - x_j^{(t)} \rVert\big)\, x_j^{(t)}}{\sum_{j} K\big(\lVert x_i^{(t)} - x_j^{(t)} \rVert\big)}}_{\text{blurring mean shift: all } j,\ \text{until convergence}}
\qquad\longrightarrow\qquad
\underbrace{x_i^{(t+1)} = \frac{1}{\lvert S_i^{(t)} \rvert} \sum_{j \in S_i^{(t)}} x_j^{(t)}}_{\text{BLURD: } j \in \{i\} \cup N(i)\ \text{within}\ r,\ \ t = 0, 1}
```

- **후보:** 모든 점이 아니라 입력 자신의 이웃 목록 $`N(i)`$만 쓴다.
- **커널:** 평탄 커널이며, 반경 $`r`$은 입력에서 정해 고정한다.
- **횟수:** 수렴할 때까지가 아니라 두 번만 한다. 수렴할 때까지 돌리면 모든 군집이 한 점으로 무너진다.

`step` = $`\alpha`$로 쓰면 갱신식이 $`x_i^{(t+1)} = x_i^{(t)} + \alpha\,\big(\text{mean}_{S_i^{(t)}} - x_i^{(t)}\big)`$로
일반화된다. 기본값은 $`\alpha = 1`$이다.

## 평가

모든 기준은 확인 실행 전에 적어서 커밋했다. 설정(2회, 전체 걸음)은 따로 둔 개발 데이터 34개로 골랐다. 확인에는
데이터 60개를 썼다.

- 합성 모양과 덩어리 40개는 새 데이터였다.
- 실제 14개와 큰 데이터 6개는 기록의 앞선 연구에서 이미 쓴 데이터다. 다만 이 설정을 고르는 데는 쓰지 않았다. 여기서
  다른 방법의 결과는 그 연구의 것을 가져왔다(같은 데이터, 같은 코드).

HDBSCAN을 뺀 모든 방법에 실제 군집 수를 주었다. 표의 값은 조정 랜드 지수(ARI)의 평균이다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/methods-dark.png">
  <img alt="여섯 방법의 평균 ARI와 데이터당 시간 중앙값. BLURD ToMATo는 60개 전체에서 가장 정확하고, 큰 데이터에서 스펙트럴과 HDBSCAN보다 훨씬 빠르다" src="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/methods-light.png">
</picture>

*아래 표와 같은 결과를 정확도 대 시간으로 그렸다.*

| 방법 | 모양 (24) | 덩어리 (16) | 실제 (14) | 큰 데이터 (6) | 전체 60 | 시간 중앙값: 작은 / 큰 데이터 |
|---|---|---|---|---|---|---|
| **BLURD ToMATo** | **0.839** | 0.575 | 0.649 | **0.869** | **0.727** | 0.02–0.13초 / 2.2초 |
| kNN-smoothing → ToMATo | 0.801 | 0.474 | 0.617 | 0.872 | 0.678 | 0.02–0.10초 / 1.9초 |
| 스펙트럴 군집화 | 0.515 | 0.690 | **0.805** | 0.796 | 0.657 | 0.03–0.67초 / 20.1초 |
| ToMATo | 0.675 | 0.397 | 0.577 | 0.644 | 0.575 | 0.01–0.04초 / 1.3초 |
| HDBSCAN | 0.696 | 0.243 | 0.558 | 0.446 | 0.518 | 0.02–0.22초 / 55.8초 |
| k-means | 0.127 | **0.695** | 0.617 | 0.557 | 0.436 | 0.01–0.04초 / 1.3초 |

- **모양:** 두 반달 또는 두 고리, 1,500개 점, 2·8·32·64차원. 추가 좌표는 표준편차 0, 0.1, 0.2의 가우스 잡음이다.
- **덩어리:** scikit-learn의 덩어리(보통, 크기 다양, 비등방)와 `make_classification`. 465~6,001개 점, 4~64차원이다.
- **실제:** 단일세포 RNA 시퀀싱 13개와 COIL-20 이미지. PCA로 50차원으로 줄였다.
- **큰 데이터:** 20,000~100,000개 점의 모양과 덩어리, 16~64차원이다.
- **설정:** 스펙트럴 군집화는 10-이웃 유사도와 `cluster_qr`를 썼다. HDBSCAN은 min_cluster_size 5와 n/2k 중 ARI가
  더 좋은 쪽을 받았고, 잡음 점은 가장 가까운 군집에 넣었다. kNN-smoothing → ToMATo는 흐리기 대신 kNN-smoothing(Wagner
  외 2017)을 넣은 같은 파이프라인이다.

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
- 위의 덩어리와 실제 데이터에서는 스펙트럴 군집화가 더 정확했다.

**k 정하기.** 알면 `n_clusters`를 주는 것이 좋다. 위 평가는 항상 k를 주었다. 주지 않으면 지속성 값의 가장 큰 틈에서
자른다. 이 규칙은 연구 데이터 94개(개발 34개, 확인 60개) 중 52개에서 실제 k를 찾았다. 직접 고르고 싶으면
`persistence_`의 지속성 도표를 보면 된다.

합성 데이터로 1분 안에 확인하려면 `blurd-tomato[bench]`를 설치하고, 이 저장소를 받은 폴더에서
`python benchmarks/benchmark.py`를 실행한다.

## API

```python
BlurdToMATo(n_clusters=None, n_neighbors=48, rounds=2, step=1.0, graph="auto")
```

| 매개변수 | 뜻 |
|---|---|
| `n_clusters` | 군집 수. `None`이면 가장 큰 틈 규칙을 쓴다. 이웃 그래프의 서로 떨어진 조각은 각각 군집으로 남는다. 그래서 조각이 k개보다 많으면 k개보다 많은 군집이 나오고 경고가 뜬다. |
| `n_neighbors` | 이웃 목록 크기 m. n − 1을 넘지 않게 줄인다. |
| `rounds` | 흐리기 횟수. `0`이면 m-최근접 이웃 그래프 위의 보통 ToMATo가 된다. |
| `step` | 한 회차에 이웃 평균 쪽으로 옮기는 비율. |
| `graph` | `"auto"`, `"kdtree"`, `"exact"`, `"nndescent"` 중 하나. |

`fit(X)` 뒤에 생기는 속성:

| 속성 | 내용 |
|---|---|
| `labels_` | 군집 번호 0 … K−1 |
| `representatives_` | 군집마다 가장 빽빽한 점 |
| `blurred_` | 옮긴 점들 |
| `heights_` | 흐린 뒤의 log(이웃 거리 평균). 낮을수록 빽빽하다. |
| `persistence_` | 국소 최소점마다 (높이, 지속성) 행. 지속성이 큰 순서다. 떨어진 조각마다 가장 깊은 최소점은 `inf`다. |
| `n_pieces_` | 그래프의 연결 성분 수 |
| `radius_` | 흐리기 반경 r |
| `neighbors_` | 다시 만든 그래프의 (거리, 인덱스) |
| `n_neighbors_`, `graph_` | 실제로 쓴 값 |

`blurd_tomato(X, n_clusters=None, **kwargs)`는 군집 번호를 바로 돌려준다. 구성 요소인 `knn_graph`, `blur`, `merge`,
`reference_radius`도 내보낸다.

## 유래와 출처

BLURD ToMATo는 LiftClust 연구 프로젝트에서 나왔다. 사전 등록, 계획 변경, 틀린 예상을 모두 남긴 전체 기록은
[커밋 `e8abbd5`의 `docs/results.md`](https://github.com/busimm3318/BLURD-ToMATo/blob/e8abbd5/docs/results.md)
16.7~16.10절에 있다. 이 패키지는 그 파이프라인(`experiments/fast_plain.py`, 2회, 전체 걸음)을 기록의 데이터 94개
모두에서 군집 번호까지 똑같이 재현한다.

그림은 `benchmarks/figures.py`가 `benchmarks/results/`의 CSV 파일로 그린다. 흐리기 횟수 측정은
`benchmarks/rounds_sweep.py`다.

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
