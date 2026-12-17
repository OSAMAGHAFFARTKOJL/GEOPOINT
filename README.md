# GEOPOINT

Do cheap local geometric priors help a lightweight point cloud classifier?

A small, reproducible study on ModelNet10. A plain PointNet sees each point only through its raw
coordinates. This project asks whether handing it cheap per-point geometric features (the
eigenvalue structure of each point's neighbourhood, plus the surface normal) changes
classification accuracy, holding everything else fixed.

Research prototype. It runs on a CPU in under an hour.

## The question

A point cloud is an unordered set of 3D points, so a classifier has to be permutation invariant.
PointNet handles this with a shared per-point MLP and a global max pool. In its plain form it
reads each point as three numbers and has to infer, from coordinates alone, whether a point lies
on a flat surface, along an edge, or in a corner. Classical point cloud analysis describes that
local structure directly with simple neighbourhood statistics. GEOPOINT puts the two together and
measures the effect under one fixed recipe.

![pipeline](figures/fig1_pipeline.png)

## The two inputs being compared

| Input | Channels | What the network sees |
|---|---|---|
| Coordinates only | 3 | raw xyz |
| Coordinates + geometry | 9 | xyz plus linearity, planarity, scattering and the surface normal, from each point's 16 nearest neighbours |

The geometric features are the standard eigenvalue descriptors of the local covariance. They are
cheap, need no training, and describe exactly the edge, surface and corner structure a plain
PointNet has to discover on its own.

## The network

A lightweight PointNet without spatial transformers: a shared per-point MLP (64, 64, 128, 1024),
a global max pool, and a classifier head (512, 256). The only thing that changes between the two
runs is the input channel count.

![architecture](figures/fig2_architecture.png)

## Results

ModelNet10, 1024 points per cloud, identical training recipe for both inputs (Adam, cosine
schedule, 12 epochs, z-rotation and jitter augmentation).

| Input representation | Channels | Test accuracy |
|---|---|---|
| PointNet, coordinates only | 3 | 89.2% |
| PointNet, coordinates + geometry | 9 | 91.3% |

Adding local geometric features raised ModelNet10 test accuracy from 89.2% to 91.3%, a gain of 2.1 points under an identical training recipe.

The training curves, the confusion matrix and the trained weights are written to `results/`.

## Run it

```
pip install -r requirements.txt
# download ModelNet10 (triangle meshes) and point --data-dir at the extracted folder
python experiments/run.py --data-dir path/to/ModelNet10 --feat xyz
python experiments/run.py --data-dir path/to/ModelNet10 --feat geo
streamlit run app.py        # pick a test cloud, see the 3D render and the prediction
```

## Layout

```
src/geopoint/data.py      mesh loading, area-weighted sampling, geometric features
src/geopoint/model.py     lightweight PointNet
experiments/run.py        train and evaluate one input representation
app.py                    Streamlit demo
results/                  per-input json, trained weights, example clouds
figures/                  pipeline and architecture diagrams
report/                   GEOPOINT_Research_Report.pdf
```

## Limitations

The model is a small PointNet without spatial transformers, so the absolute accuracy is below the
best published ModelNet10 numbers. The features are computed on clean, uniformly sampled object
clouds, not on real sensor data with noise and occlusion. ModelNet10 is object level, not the
aerial or terrestrial LiDAR where local geometry matters most. The comparison is a single
controlled pair, not a broad sweep.

## Author

Muhammad Osama Ghaffar, National University of Modern Languages (NUML), dev.osamaghaffar@gmail.com.
The full write up is in `report/GEOPOINT_Research_Report.pdf`.
