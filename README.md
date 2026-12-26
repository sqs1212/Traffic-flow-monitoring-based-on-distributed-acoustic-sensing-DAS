# DAS Traffic Monitoring
> DAS‑based traffic monitoring pipeline for vehicle trajectory segmentation and vehicle classification

This repository contains the open‑source implementation for **Superlet‑enhanced DAS traffic monitoring**, including three core modules: DAS‑PCSE, DAS Trajectory Net, and DAS Vehicle Classifier Net.

## Highlights
- **DAS‑PCSE**: Wavelet denoising, band‑pass filtering, superlet enhancement, Hilbert‑envelope demodulation
- **DAS Trajectory Net**: Trajectory segmentation on DAS spatiotemporal waterfall maps
- **DAS Vehicle Classifier Net**: Vehicle classification from local DAS vibration segments

> ⚠️ **Dataset Notice**
> Due to patent‑related constraints, the original experimental dataset is **not publicly available**.
> You can run this code with your own DAS `.dat`‑formatted raw data.

## Project Structure

das-traffic-monitoring/
├── scripts/                     # Entry scripts
└── src/das_traffic_monitoring/
    ├── preprocessing/           # DAS‑PCSE implementation
    ├── extraction/              # Vehicle signal extraction utilities
    ├── datasets/                # Data loaders & dataset template
    └── models/                  # Trajectory & classification networks

@article{sun2026superlet,
  title={Superlet-enhanced distributed acoustic sensing for real-time traffic volume monitoring and vehicle classification},
  author={Sun, Qingshuo and Sai, Yaozhang and Song, Yongqiang and Wang, Junyao and Feng, Tong and Huang, Yaning and Wang, Haiyang and Liu, Xiaozuo and Wang, Lili},
  journal={Optics \& Laser Technology},
  volume={201},
  pages={115310},
  year={2026},
  doi={10.1016/j.optlastec.2026.115310}
}


