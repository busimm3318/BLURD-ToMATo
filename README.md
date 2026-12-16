# LiftClust

Clustering by lifting: every point gets a height on an extra axis, sinks where its neighbours are close and rises where they are far, and then runs downhill to the lowest point of its basin. The basins, merged by persistence, are the clusters; their lowest points are the representatives.

Since version 2.0 the official design first **moves, then projects**: in every round the points are lifted along a new axis and pulled half way towards their neighbours that are still near in the lifted space; the lifted axes are then dropped and the lifting above runs on the moved points. `move=0` gives the final design of version 1.

[English](#english) · [한국어](#한국어)

```bash
pip install git+https://github.com/busimm3318/LiftClust
```

```python
from liftclust import LiftClust

lc = LiftClust(n_clusters=2).fit(X)    # n_clusters=None: cut at the largest persistence gap; move=0: version 1
lc.labels_                             # cluster labels (-1 = noise when shave > 0)
lc.representatives_                    # index of each cluster's lowest point
lc.heights_                            # lifted heights
lc.cluster_centers(X)                  # member means, where k-means centers would be used
```

![LiftClust results](docs/figures/fig21_lift_clustering.png)

---

## English

### How it works

The defaults are the official design of version 2.0 (section 15.7 of [docs/results.md](docs/results.md)): step 0 below, followed by the final design of version 1 (section 15), which was chosen on development data by a rule fixed before the run. Step 0 was chosen by the author; it did not pass that rule (section 15.4). `move=0` turns step 0 off. The experiments up to section 16.5 used `move=0`; those of sections 2–14 used the development defaults (m = 32, T = 20, no blade), which `lift_cluster` keeps.

0. **Move, then project (`move=0.5`).** On the 48-NN graph of the original points, run T(d) rounds (see step 3). Each round lifts along a new axis: the height step s_i = η·r·(1 − 2f_i), with f_i the share of neighbours nearer than r in (x, all axes so far), adds (s_i − s_j)² to the squared lifted distance of every pair. Every point then moves half way to the mean of itself and its neighbours that are nearer than r in the lifted space. The lifted axes are dropped and steps 1–6 run on the moved points. Clusters contract while gaps stay. In 2-D the 80 rounds shrink clusters almost to points and shapes break (two moons 1.00 → 0.00); in 24–96 dimensions it lifts the synthetic ARI from 0.16–0.59 to 0.67–0.85.

1. **Neighbour graph.** The m = 48 nearest neighbours of every point. `graph="auto"` (default) uses a KD-tree up to 3 dimensions, FAISS exact search up to 200,000 points and NN-descent above; `"exact"`, `"kdtree"`, `"hnsw"` and `"nndescent"` can be forced. A pair closer than r in the lifted space is closer than r in the original space too, so the neighbour lists see every "near" pair: O(n·m) per step instead of O(n²).
2. **Reference radius.** r = the median distance to the (m/2)-th, i.e. 24th, neighbour.
3. **Lifting.** Start at z = 0. For T(d) = round(266.7·d^−1.125) steps, clipped to [1, 80] (80 in 2-D, 26 in 8-D, 5 in 32-D, 1 from 100-D up), let f_i be the share of i's neighbours with ‖x_i − x_j‖² + (z_i − z_j)² < r², and update z_i += η·r·(1 − 2f_i) with η = 0.05, then centre z. The first step ranks points by density. Later steps stop counting neighbours at a different height as near, which fills small hollows and deepens the main basins. `beta > 0` uses an exponential descent instead.
4. **Downhill and merge.** Points are processed from lowest to highest, as in ToMATo (Chazal et al. 2013). A point with no lower neighbour starts a basin; any other point joins the basin of its lowest neighbour. Basins are then merged by persistence until exactly k remain, or, without k, the cut is made at the largest gap of the persistence diagram.
5. **Curved blade.** A smooth surface with one Gaussian dent through every kept basin floor is flattened by λ = 0.5 and subtracted from the heights; the basins of the result are merged again. This uncovers clusters hidden inside a large basin (`blade=0` turns it off).
6. **Shaving (optional).** `shave=α` labels as noise every point whose kNN density is below α times the density at its basin's peak.

`LiftStream` is the incremental version for data that keeps arriving: neighbour lists are updated in place, heights are warm-started, and points leaving a window expire.

### What the experiments say

The full report, in Korean, is [docs/results.md](docs/results.md). All criteria were pre-registered, and their commits precede the runs in the git history.

- **Strong on shaped, low-dimensional clusters.** Two moons, two circles and anisotropic blobs score ARI 0.99–1.00, against 0.00–0.61 for k-means. On 2-D UMAP embeddings it matches or beats k-means (MNIST 0.941 vs 0.939; Fashion-MNIST 0.492 vs 0.469).
- **Weak in high dimensions.** It scores 0.32 against k-means's 0.74 on an 8-D mixture, and 0.06 against 0.41 on MNIST (PCA 50).
- **Not a k-means replacement.** It passes 0 of 4 pre-registered drop-in tests: IVF search cells, PQ codebooks, cluster-then-label, and topic clustering. Density basins do not tile the space evenly. On SIFT1M it found only about 55 basins where 1,024 IVF cells were asked for.
- **Close to existing methods.** Every step has a precedent: density, mode seeking, quick shift and ToMATo. The one new part, the iterated lifting, does not consistently beat a continuous kNN density in the same ToMATo merge. It wins on 2-D UMAP, ties on 5-D, and loses in high dimensions and on uneven clusters with noise.
- **Variants did not change the verdicts.** This covers the exponential descent, shaving rules, the "k = number of labels" hypothesis, streaming (0/3 by the pre-registered criterion), and deepening basins multiplicatively (an exponential factor hurts; a saturating one has almost no effect). The neighbour count m changes the model itself: m = 4 collapses, m = 64 helps a little in high dimensions, and no m fixes the shortage of basins.
- **Speed.** About 95% of the time goes into the neighbour graph, and the graph builder does not change the result. With NN-descent, building 1,024 clusters on a 262k SIFT sample takes 9.1 s, against 14.4 s for FAISS k-means (25 iterations), but the search still costs 3–9× more. In 2-D, `graph="kdtree"` is 4–5× faster than exact FAISS search. For small k, k-means stays faster.

- **Final design and public benchmark.** The final design (m = 48, T(d), curved blade; section 15) was chosen on development data only and then tested on 46 public data sets never used in development (section 16). It ranked last in accuracy among the six methods that take k (k-means, GMM, Ward, spectral, ToMATo, LiftClust). Against k-means it won 2 sets and lost 19, and it lost 7–12 even to ToMATo on the same graph. It was faster than k-means with 10 restarts (median 0.4× the time). On the fresh NYTimes IVF set it matched k-means's search cost (1.016× / 1.003× at recall 0.90 / 0.95).

- **Official design (version 2.0, move then project).** On the 54 synthetic Gaussian sets of section 15.6 it scores 0.731 against 0.578 for the version-1 design and 0.879 for k-means (equal to the Bayes limit); it beats ToMATo and version 1 from 12 dimensions up, ties spectral clustering and GMM at 24–48 dimensions, and never beats k-means. On 2-D shapes it collapses (two moons, circles, anisotropic and varied blobs 0.00–0.10).

- **Where the official design wins outright.** On scikit-learn generators (section 16.6, pre-registered), two moons or two circles embedded in 32 or 64 dimensions with small Gaussian noise in the extra dimensions: on 120 fresh scenes it beat each of eight methods head to head (k-means, GMM, Ward, average and single linkage, spectral, ToMATo, HDBSCAN; closest HDBSCAN +0.089 ARI), and the best of them on each scene 16 times against 10 losses. The region is narrow: not at 16 dimensions or below, not at 128, and nowhere for blob-like data.

In short, the version-1 design (`move=0`) is a reasonable density-based clusterer for non-convex, low-dimensional data; the official design trades that for accuracy in higher dimensions. Neither is a faster or better k-means.

### Repository layout

```
liftclust/        the algorithm (core.py: graph, lifting, merge, shaving, LiftClust; stream.py: LiftStream)
experiments/      every experiment behind docs/results.md; results/ holds their CSVs
  explore/        the first all-pairs prototypes, shaving rules, speed probes
tests/            unit tests (pytest)
docs/             results.md and figures
```

### Reproducing

```bash
pip install -e ".[experiments,dev]"
pytest
python -m experiments.lift_cluster evaluate        # general clustering benchmarks
python -m experiments.common fetch                 # SIFT1M, GloVe-1.2M for the vector-search tests
python -m experiments.lift_tasks report            # verdicts from the stored CSVs
```

See section 18 of [docs/results.md](docs/results.md) for every command.

---

## 한국어

원소마다 높이 축을 하나 더해, 이웃이 가까우면 가라앉고 멀면 떠오르게 한 뒤 내리막을 따라 분지의 가장 낮은 점으로 모으는 군집법입니다. 지속성으로 합친 분지가 군집이 되고, 각 분지의 최저점이 대표점이 됩니다.

버전 2.0부터 공식 설계는 먼저 **움직인 뒤 정사영**합니다. 매 단계 새 축으로 들어 올리고, 들어 올린 공간에서도 가까운 이웃 쪽으로 원소를 절반만큼 옮깁니다. 그다음 들어 올린 축을 버리고, 옮겨진 점에 위의 들어 올리기를 적용합니다. `move=0`이면 버전 1의 확정 설계입니다.

### 알고리즘

기본값은 버전 2.0의 공식 설계입니다([docs/results.md](docs/results.md) 15.7절). 아래 0단계 뒤에 버전 1의 확정 설계(15절)를 그대로 적용합니다. 확정 설계는 실행 전에 정한 규칙으로 개발용 데이터에서만 골랐고, 0단계는 저자가 골랐습니다(15.4절의 사전 규칙은 통과하지 못함). `move=0`이면 0단계를 끕니다. 16.5절까지의 실험은 `move=0`을 썼고, 2–14절의 실험은 개발 기본값(m = 32, T = 20, 칼날 없음)을 썼습니다. `lift_cluster` 함수가 개발 기본값을 유지합니다.

0. **움직인 뒤 정사영 (`move=0.5`):** 원래 점의 48-이웃 그래프에서 T(d)번 반복합니다. 매번 새 축으로 들어 올리고(높이 걸음 s = 0.05·r·(1 − 2f)), 들어 올린 공간에서 r보다 가까운 이웃과 자신의 평균 쪽으로 절반만큼 옮깁니다. 끝나면 들어 올린 축을 버리고, 옮겨진 점에 1–6단계를 적용합니다. 군집은 줄어들고 군집 사이 틈은 남습니다. 2차원에서는 80번 반복이 군집을 거의 점으로 줄여 모양이 깨지고(반달 1.00 → 0.00), 24–96차원 합성 데이터에서는 0.16–0.59를 0.67–0.85로 올립니다.

1. **이웃 그래프:** 원소마다 가장 가까운 48개를 찾습니다. 기본값 `graph="auto"`는 3차원까지 KD-트리, 20만 개까지 FAISS 정확 탐색, 그보다 많으면 NN-descent를 씁니다.
2. **기준 반경 r:** 24번째(m/2번째) 이웃까지 거리의 중앙값입니다.
3. **들어 올리기:** 차원 d에 따라 T(d) = round(266.7·d^−1.125)번(1–80; 2차원 80, 8차원 26, 32차원 5, 100차원 이상 1) 높이를 갱신합니다. 들어 올린 공간에서 r보다 가까운 이웃의 비율을 f라 하면 z += 0.05·r·(1 − 2f)입니다.
4. **내리막과 병합 (ToMATo):** 분지를 지속성 순으로 합쳐 정확히 k개를 남깁니다. k가 없으면 지속성 도표의 가장 큰 간격에서 자릅니다.
5. **곡면 칼날:** 남은 분지의 바닥마다 오목한 곳을 둔 매끄러운 곡면을 0.5배로 납작하게 해서 높이에서 빼고, 다시 분지를 찾아 합칩니다. 큰 분지 안에 숨은 군집이 드러납니다(`blade=0`이면 끔).
6. **깎기 (선택):** 밀도가 자기 분지 봉우리의 α배보다 낮은 원소를 잡음으로 둡니다.

데이터가 계속 들어오는 경우에는 `LiftStream`을 씁니다. 이웃 목록을 그 자리에서 고치고, 높이를 이전 값에서 이어서 갱신합니다.

### 실험 결과 요약 ([docs/results.md](docs/results.md))

| 질문 | 답 |
|---|---|
| 모양 있는 저차원 군집 | 반달·동심원·비스듬한 덩어리에서 ARI 0.99–1.00 (k-means 0.00–0.61) |
| 고차원 | 약함. 8차원 혼합 0.32 (k-means 0.74), MNIST 0.06 (0.41) |
| k-means 대체 (IVF·PQ·준지도 분류·주제 군집) | 0/4 (사전 기준) |
| 연속 밀도(ToMATo + kNN)보다 나은가 | 꾸준히 낫지는 않음. UMAP 2차원에서만 앞섬 |
| 변형 (지수 하강, 깎기, 군집 수 = 라벨 수, 스트림, 분지를 곱셈으로 깊게 파기) | 판정을 바꾸지 못함. 스트림은 0/3, 지수형 곱셈은 해롭고 포화형은 거의 영향 없음 |
| 이웃 수 m | 모형 자체를 바꿈. m = 4는 무너지고, m = 64는 고차원에서 조금 나음. 분지 부족은 어떤 m으로도 해결되지 않음 |
| 공식 설계 (버전 2.0, 움직인 뒤 정사영) | 15.6절 합성 54개에서 0.731 (버전 1은 0.578, k-means는 이론상 최선과 같은 0.879). 12차원부터 ToMATo와 버전 1을 이기고, 24–48차원에서는 스펙트럴·GMM과 비슷하며, k-means는 한 번도 이기지 못함. 2차원 모양 데이터에서는 무너짐 (반달·동심원·비스듬한·퍼짐이 다른 덩어리 0.00–0.10) |
| 공식 설계가 모든 방법을 이기는 영역 | scikit-learn 생성기에서 32·64차원에 묻힌 반달·동심원(사전 기준, 16.6절). 새 장면 120개에서 8개 방법을 모두 1:1로 이김(가장 가까운 HDBSCAN +0.089). 영역은 좁음: 16차원 이하·128차원·덩어리 계열에서는 성립하지 않음 |
| 확정 설계(버전 1)의 공개 벤치마크 (46개, 개발에 쓰지 않음) | k를 받는 6개 방법 가운데 정확도 꼴찌입니다. k-means와 1:1에서 이김 2 / 짐 19, 같은 그래프의 ToMATo에게도 7 / 12입니다. 시간은 k-means의 0.4배입니다. IVF는 새 데이터 NYTimes에서 k-means와 거의 같습니다(1.016 / 1.003배) |
| 속도 | 시간의 95%가 이웃 그래프이고, 그래프 방법은 결과를 바꾸지 않음. NN-descent를 쓰면 k = 1024에서 FAISS k-means보다 빠름 (SIFT 9.1초 대 14.4초). 다만 검색 비용은 3–9배. 2차원에서는 KD-트리가 FAISS 정확 탐색보다 4–5배 빠름 |

**결론:** 버전 1의 확정 설계(`move=0`)는 볼록하지 않은 저차원 데이터에서 쓸 만한 밀도 기반 군집법입니다. 공식 설계는 그 장점을 내주고 고차원 정확도를 얻습니다. 둘 다 k-means보다 빠르거나 나은 대안은 아닙니다.

## License

Apache-2.0
