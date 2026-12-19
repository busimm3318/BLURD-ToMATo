# BLURD ToMATo: 실험별 자세한 결과

[README](https://github.com/busimm3318/BLURD-ToMATo/blob/main/README.ko.md) · [English](https://github.com/busimm3318/BLURD-ToMATo/blob/main/docs/evaluation.md)

README는 이 실험들을 BLURD ToMATo가 앞서는 곳, 비슷한 곳, 뒤지는 곳으로 묶어 그림 한 장에 정리한다. 이 페이지는
실험을 하나씩 설계와 그림과 함께 보여 준다.

1. 잡음 모양 데이터에 시간 제한을 둔 실험(서술용)
2. kNN-smoothing → ToMATo와 비교한 한 요인 실험 다섯 개(방향을 사전 등록)
3. 연구 기록의 확인 데이터 60개(사전 등록)
4. 정답이 있는 실제 이미지·특징 데이터 8개(예측을 사전 등록)

## 1. 시간 제한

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
  방법이 앞선다. 둘이 어디서 갈리는지는 2절에 있다.

## 2. BLURD ToMATo와 kNN-smoothing → ToMATo 중 무엇을 쓸까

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

4절의 실제 이미지·특징 데이터에서는 33번 실행 중 29번 BLURD ToMATo가 kNN-smoothing을 이겼다.
나머지 4번은 kNN-smoothing이 앞섰다. COIL-100(0.001 차이), Letter, Fashion-MNIST 부분집합 하나, KMNIST 전체다.

## 3. 확인 데이터 60개

모든 기준은 확인 실행 전에 적어서 커밋했다. 설정(2회, 전체 걸음)은 따로 둔 개발 데이터 34개로 골랐다. HDBSCAN을 뺀
모든 방법에 실제 군집 수를 주었다. 결과는 연구 파이프라인으로 쟀고, 버전 0.1.0이 이를 그대로 재현한다. 버전 0.1.1은
60개 평균을 0.7275에서 0.7271로 바꾼다(README의 *유래와 출처* 참고).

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

## 4. 조건으로 고른 실제 이미지·특징 데이터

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
