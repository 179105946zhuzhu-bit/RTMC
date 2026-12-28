# RTMC: Relation-Aware Dynamic Masking for Multivariate Time-Series Clustering

## 1. Source Code

The source code of RTMC is publicly available in this repository to facilitate experimental reproducibility.

## 2. Data Splits

The data splitting scripts follow the official TEST splits of the 15 benchmark datasets from the UEA Multivariate Time Series Archive.

All methods use identical data splits under a transductive clustering setting, where unsupervised representation learning and clustering evaluation are performed on the same samples. No additional random train-test splitting is performed.

## 3. Random Seeds

All stochastic methods are evaluated using the same five random seeds. Each experiment is independently repeated five times, and the mean and standard deviation are reported.
