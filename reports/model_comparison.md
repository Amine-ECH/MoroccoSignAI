# MoroccoSign AI — Multi-Model Comparison Report

**Selected Best Model (Active for Deployment):** `MoroccoSignCNN (Scratch)` (`custom_cnn`)
**Selection Criterion:** `0.45 × Test Accuracy + 0.35 × Macro-F1 + 0.20 × MRSC-V Dashcam Accuracy`

| Model | Family | Test Acc | Top-3 Acc | Macro-F1 | Selective Acc | MRSC-V Acc | OOD Reject | CPU Latency | Score | Active |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| MoroccoSignCNN (Scratch) | Custom 4-Block CNN (from scratch) | 98.89% | 99.89% | 98.18% | 99.66% | 98.28% | 45.83% | 11.1 ms | 0.9852 | YES |
| MobileNetV3-Small | Pretrained Transfer Learning CNN | 97.34% | 99.56% | 95.95% | 99.18% | 96.31% | 66.67% | 24.5 ms | 0.9665 |  |
| HOG + HSV + RBF SVM | Classical ML (HOG + Color + PCA + RBF SVM) | 92.35% | 97.34% | 89.78% | 95.33% | 86.95% | 76.19% | 75.8 ms | 0.9037 |  |
