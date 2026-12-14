<div align="center">

# ROI-DMS: Spatial ROI Compression for Driver Monitoring Systems

**Oumar Ibrahim** — University of Sharjah

![Status](https://img.shields.io/badge/Status-Research-black)
![Model](https://img.shields.io/badge/Model-YOLO11n-black)
![Language](https://img.shields.io/badge/Python-3.10%2B-black)
![License](https://img.shields.io/badge/License-Apache--2.0-black)

<p>Evaluates spatial region of interest compression to preserve fine-grained driver distraction detection across extreme resolution scaling.</p>

<img src="images/crop/FIGURE_1.png" alt="Spatial ROI cropping and collage strategies for Driver Monitoring Systems" width="800">

*Figure 1: Spatial partitioning strategies comparing native baseline, driver-centric cropped region of interest, and 3-strip interaction collage.*

</div>

## Summary

Driver monitoring systems (DMS) must detect subtle distraction cues under strict edge compute constraints. This repository evaluates spatial region of interest (ROI) compression on the Driver Monitoring Dataset (DMD) across resolution sweeps from 640×640 down to 80×80 pixels. A fixed 400×400 driver-centric crop removes background cabin pixels while preserving critical facial and hand kinematics. At extreme 80×80 downsampling, cropped ROI achieves 81.3% mean average precision (mAP50) compared to 77.2% for the native baseline and 52.0% for collage tiling. At 320×320 pixels, cropped ROI delivers peak composite accuracy (78.6%) while boosting throughput by 25.7 frames per second (FPS) over native 640×640 input.

## Key results

Cropped region of interest preserves detection accuracy at low bitrates while delivering higher frame rates on YOLO11n.

| Method | Resolution / px | Precision / % | Recall / % | F1 / % | mAP50 / % | mAP50-95 / % | Latency / ms | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 640×640 | 88.2 | 84.6 | 86.3 | 88.9 | 54.8 | 12.03 | 83.1 |
| | 320×320 | 91.3 | 81.3 | 85.9 | 88.6 | 56.0 | 10.83 | 92.4 |
| | 160×160 | 87.5 | 81.4 | 84.4 | 83.7 | 50.4 | 8.51 | 117.7 |
| | 80×80 | 88.9 | 70.4 | 78.6 | 77.2 | 43.7 | 9.11 | 109.9 |
| Cropped ROI | 640×640 | 87.9 | 81.6 | 84.6 | 85.0 | 57.1 | 15.10 | 66.2 |
| | 320×320 | 86.5 | 86.4 | 86.4 | 88.5 | 60.8 | 9.21 | 108.8 |
| | 160×160 | 88.6 | 81.7 | 85.0 | 84.5 | 56.6 | 8.90 | 112.5 |
| | 80×80 | 87.1 | 73.0 | 79.1 | 81.3 | 51.4 | 8.80 | 113.7 |
| Collage | 640×640 | 85.3 | 81.1 | 83.2 | 80.5 | 52.6 | 13.13 | 76.3 |
| | 320×320 | 86.8 | 82.6 | 84.7 | 81.9 | 53.8 | 11.60 | 86.4 |
| | 160×160 | 83.8 | 69.8 | 76.1 | 71.6 | 45.2 | 11.38 | 87.9 |
| | 80×80 | 70.1 | 58.4 | 63.5 | 52.0 | 29.4 | 10.25 | 97.6 |

### Per-class detection at 80×80 px

Cropped framing prevents catastrophic degradation on subtle facial movements such as yawning under aggressive downsampling.

| Method | Yawning / % | Hand Over Mouth / % | Drinking / % | Phone Use / % | Macro Mean / % |
|---|---:|---:|---:|---:|---:|
| Baseline | 49.6 | 84.0 | 93.8 | 81.2 | 77.2 |
| Cropped ROI | **73.3** | **87.2** | 82.3 | **82.3** | **81.3** |
| Collage | 25.6 | 51.1 | 57.5 | 73.6 | 52.0 |

## Figures

<p align="center">
  <img src="images/crop/FIGURE_2.png" alt="Resolution sweep and bounding box projection pipeline" width="750"><br>
  <em>Figure 2: Resolution sweep pipeline illustrating spatial cropping, downsampling, and bounding box coordinate projection.</em>
</p>

<p align="center">
  <img src="samples/visual_verification/test_comparison.png" alt="Visual detection comparison on held-out test frames" width="750"><br>
  <em>Figure 3: Qualitative distraction detection comparison across baseline, cropped region of interest, and collage methods on held-out test frames.</em>
</p>

## Reproduce

Hardware requirement: NVIDIA GPU with CUDA support (evaluated on RTX 4060).

```bash
git clone https://github.com/IamOumarIbrahim/ROI-DMS.git
cd ROI-DMS
pip install ultralytics torch torchvision pandas numpy pillow

# Process dataset partitions and coordinate transformations
python scripts/process_all_partitions.py

# Train and evaluate across all resolutions and seeds
python scripts/train_eval_benchmark.py --resolutions 640x640 320x320 160x160 80x80 --seeds 0 1 2 --phase all --device 0

# Benchmark end-to-end latency and frame rates
python scripts/rebenchmark_fps.py
```

<details>
<summary>Repository layout</summary>

```text
├── configs/                   # Dataset partition YAML configurations
├── docs/                      # Crop coordinates and specifications
├── images/                    # Schematics and pipeline diagrams
├── results/                   # Benchmark CSVs and progress logs
├── samples/                   # Visual verification and sample crops
└── scripts/                   # Partitioning, training, and benchmarking tools
```

</details>

## Citation

```bibtex
@misc{ibrahim2026roidms,
  author       = {Oumar Ibrahim},
  title        = {ROI-DMS: Spatial ROI Compression for Driver Monitoring Systems},
  institution  = {University of Sharjah},
  year         = {2026},
  howpublished = {\url{https://github.com/IamOumarIbrahim/ROI-DMS}}
}
```

## Affiliation & License

Oumar Ibrahim, University of Sharjah. Released under the [Apache-2.0 License](LICENSE).
