# DAS Traffic Monitoring

Open-source code for a DAS-based traffic monitoring pipeline with paper-aligned module naming.

The current repository contains the migrated main-path implementation of three core components:

- `DAS-PCSE`
  Preprocessing with wavelet denoising, band-pass filtering, superlet enhancement, and Hilbert-envelope demodulation.
- `DAS Trajectory Net`
  Trajectory segmentation on DAS spatiotemporal waterfall maps.
- `DAS Vehicle Classifier Net`
  Vehicle classification on local DAS vibration segments.

## Overview

This codebase is organized around the terminology used in the paper rather than the historical names in the legacy projects.

The package root is:

```text
src/das_traffic_monitoring/
```

The currently open-sourced code covers:

- preprocessing in `preprocessing/`
- trajectory-related data loading and models in `datasets/` and `models/trajectory/`
- vehicle-signal extraction utilities in `extraction/`
- vehicle classification data loading and models in `datasets/` and `models/classification/`

## Repository Layout

```text
das-traffic-monitoring/
  README.md
  pyproject.toml
  requirements.txt
  scripts/
    build_vehicle_classification_samples.py
    prepare_preprocessed_das.py
    run_inference_demo.py
    train_trajectory_net.py
    train_vehicle_classifier.py
  src/
    das_traffic_monitoring/
      preprocessing/
        das_pcse.py
        denoise.py
        envelope.py
        io.py
      extraction/
        grouping.py
        trajectory_window.py
        vehicle_signal_extractor.py
      datasets/
        trajectory_dataset.py
        vehicle_classification_dataset.py
        trajectory_datasets/
        classification_datasets/
          train_test.txt
          val_test.txt
      models/
        common/
          attention.py
        trajectory/
          blocks.py
          das_trajectory_net.py
          losses.py
          metrics.py
        classification/
          blocks.py
          das_vehicle_classifier_net.py
          metrics.py
```

## Main Modules

### 1. DAS-PCSE

Main code:

- `src/das_traffic_monitoring/preprocessing/das_pcse.py`
- `src/das_traffic_monitoring/preprocessing/denoise.py`
- `src/das_traffic_monitoring/preprocessing/envelope.py`
- `src/das_traffic_monitoring/preprocessing/io.py`

Main entry points:

- `run_das_pcse`
- `run_das_pcse_frontend`
- `scripts/prepare_preprocessed_das.py`

Current functionality:

- read and stack DAS `.dat` frames
- wavelet denoise raw DAS signals
- apply 10-80 Hz band-pass filtering
- perform enhanced superlet analysis
- compute Hilbert envelope for downstream tasks

### 2. DAS Trajectory Net

Main code:

- `src/das_traffic_monitoring/models/trajectory/das_trajectory_net.py`
- `src/das_traffic_monitoring/models/trajectory/blocks.py`
- `src/das_traffic_monitoring/models/common/attention.py`
- `src/das_traffic_monitoring/datasets/trajectory_dataset.py`

Main classes:

- `DASTrajectoryNet`
- `TrajectorySegmentationDataset`

Supporting code:

- `losses.py`
- `metrics.py`

### 3. DAS Vehicle Classifier Net

Main code:

- `src/das_traffic_monitoring/models/classification/das_vehicle_classifier_net.py`
- `src/das_traffic_monitoring/models/classification/blocks.py`
- `src/das_traffic_monitoring/datasets/vehicle_classification_dataset.py`
- `src/das_traffic_monitoring/extraction/vehicle_signal_extractor.py`

Main classes:

- `DASTrafficClassifierNet`
- `VehicleVibrationDataset`

Supporting code:

- `metrics.py`
- `scripts/build_vehicle_classification_samples.py`

## Installation

Python `>=3.9` is required.

Install dependencies with:

```bash
pip install -r requirements.txt
pip install -e .
```

## Paper

Related paper:

- Qingshuo Sun, Yaozhang Sai, Yongqiang Song, Junyao Wang, Tong Feng, Yaning Huang, Haiyang Wang, Xiaozuo Liu, Lili Wang. Superlet-enhanced distributed acoustic sensing for real-time traffic volume monitoring and vehicle classification. *Optics & Laser Technology*, 2026, 201: 115310.
- DOI: `10.1016/j.optlastec.2026.115310`
- Paper link: `https://doi.org/10.1016/j.optlastec.2026.115310`

## Dataset Access

The large dataset payloads are not stored directly in this Git repository.

Dataset download:

- Baidu Netdisk: `das_datases`
- Link: `https://pan.baidu.com/s/1lVQBxeU6uG_1r4shfc9yzg?pwd=LDU1`
- Extraction code: `LDU1`

Suggested placement after download and extraction:

```text
src/das_traffic_monitoring/datasets/
  trajectory_datasets/
    images/
    labels/
  classification_datasets/
    samples/
    train_test.txt
    val_test.txt
```

Notes:

- `trajectory_datasets/images/` and `trajectory_datasets/labels/` contain the trajectory segmentation samples.
- `classification_datasets/samples/` contains the renamed `.dat` vibration samples.
- The split files and mapping CSVs are already included in the repository metadata.

## Dataset Format

Trajectory dataset:

- input image size: typically `1024 x 1024`
- labels are binary segmentation masks

Vehicle classification dataset:

- each sample is a float32 `.dat` file
- reshaped sample size is `4096 x 25`
- train/val splits are provided in:
  - `classification_datasets/train_test.txt`
  - `classification_datasets/val_test.txt`

## Quick Start

Run DAS-PCSE preprocessing on a directory of raw DAS files:

```bash
python scripts/prepare_preprocessed_das.py /path/to/raw_dat_dir --output-dir /path/to/output
```

The current script set also contains placeholders for:

- `scripts/train_trajectory_net.py`
- `scripts/train_vehicle_classifier.py`
- `scripts/run_inference_demo.py`

These entry scripts are present in the repository, but they are not yet fully completed end-to-end training or demo pipelines.

## Open-Source Status

Already included:

- migrated preprocessing main path
- migrated trajectory model definition
- migrated classification model definition
- cleaned dataset loaders
- dataset rename mappings and split metadata

Not included directly in Git:

- large image and label payloads
- large `.dat` sample payloads

## Citation

If you use this code or dataset in your research, please cite the following paper:

```text
Qingshuo Sun, Yaozhang Sai, Yongqiang Song, Junyao Wang, Tong Feng, Yaning Huang,
Haiyang Wang, Xiaozuo Liu, Lili Wang. Superlet-enhanced distributed acoustic
sensing for real-time traffic volume monitoring and vehicle classification[J].
Optics & Laser Technology, 2026, 201: 115310. DOI:10.1016/j.optlastec.2026.115310.
```
