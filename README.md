# UAV Fire & Person Detection – Qt / C++ Desktop App

Real-time fire and person detection on aerial (UAV/drone) video, written in **C++17** with a **Qt 6** desktop interface and **ONNX Runtime** inference on the GPU (DirectML) or CPU.
The model is the YOLOv8s network trained in [yolov8-drone-fire-person-detection](https://github.com/RumeysaYucel17/yolov8-drone-fire-person-detection) (validation mAP50 0.84), exported to ONNX.

> 🇹🇷 Türkçe özet için: [Türkçe Özet](#türkçe-özet)

![Screenshot](docs/screenshot.png)

## Features

- **Video, image and live camera** sources (Qt Multimedia)
- **GPU inference with DirectML** on any DirectX 12 GPU, with automatic selection of the discrete (high-performance) adapter on laptops; CPU fallback
- **Class-based dynamic confidence thresholds** (fire 20 %, person 35 % by default), adjustable live with sliders
- **Inference on a worker thread:** the UI stays responsive, and if a frame arrives while the previous one is still being processed it is dropped instead of queued, so latency stays low
- Live telemetry: pipeline FPS, inference latency, detection counts, dropped frames
- **Alert log** with timestamps for frames containing fire or people
- Built-in **benchmark** (200 runs), plus a console benchmark tool `uav_bench`
- YOLOv8 post-processing implemented in C++: letterbox pre-processing, decoding and class-wise NMS

## Performance

Measured with `uav_bench` on the 35 test images of the dataset (input 640×640, YOLOv8s), laptop on AC power with the Windows *Performance* power plan:

| Backend | Inference (ms) | End-to-end (ms)\* | FPS (end-to-end) |
|---|---|---|---|
| **C++ + ONNX Runtime DirectML – RTX 4060 Laptop GPU** | **5.5** | **7.4 – 8.2** | **122 – 135** |
| C++ + ONNX Runtime CPU | 53 | 56 | 17.8 |
| Python + PyTorch CUDA FP32 (reference, Ultralytics) | 6.4 | 11.9 | 84 |

\* End-to-end = pre-processing + inference + post-processing (NMS). Range over three runs of 350 inferences each.
The C++ pipeline is about **1.5× faster end-to-end** than the Python/PyTorch pipeline on the same GPU.
In the GUI, pipeline FPS is limited by the video source frame rate (e.g. 25 FPS for a 25 FPS file).

## Architecture

```
QMediaPlayer / QCamera ──► QVideoSink ──► MainWindow ──(queued signal)──► InferenceWorker (QThread)
                                              ▲                                   │ Detector
                                              └──────── results (boxes, ms) ◄─────┘ letterbox → ONNX Runtime → decode → NMS
```

| File | Role |
|---|---|
| `src/Detector.*` | ONNX Runtime session (DirectML/CPU), adapter selection, letterbox, YOLOv8 decoding, NMS |
| `src/InferenceWorker.*` | Runs the detector on its own thread; benchmark |
| `src/MainWindow.*` | Qt Widgets UI, media sources, drawing, telemetry, alert log |
| `src/bench_main.cpp` | Console benchmark (mean / median / p95 latency, FPS) |

## Build (Windows, MSVC)

Requirements: Visual Studio 2022 (C++ workload), CMake ≥ 3.21, Qt 6.8 (msvc2022_64, with **Qt Multimedia**),
[Microsoft.ML.OnnxRuntime.DirectML](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime.DirectML) and
[Microsoft.AI.DirectML](https://www.nuget.org/packages/Microsoft.AI.DirectML) NuGet packages (extract the `.nupkg` files, they are zip archives).

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_PREFIX_PATH=C:/Qt/6.8.3/msvc2022_64 ^
  -DONNXRUNTIME_DIR=C:/libs/ort-dml -DDIRECTML_DIR=C:/libs/directml
cmake --build build
C:\Qt\6.8.3\msvc2022_64\bin\windeployqt.exe --release build\uav_detection_qt.exe
```

## Usage

```bat
build\uav_detection_qt.exe                                  :: open sources from the UI
build\uav_detection_qt.exe --source drone_video.mp4         :: open a file at startup
build\uav_bench.exe models\best.onnx dataset\test\images gpu 10
```

Set `DET_PROFILE=1` to print per-frame pre-processing / inference / post-processing times.

## Model

`models/best.onnx` – YOLOv8s, 2 classes (`fire`, `person`), 640×640 input, exported from the PyTorch weights with Ultralytics (`format="onnx", simplify=True`).

---

### Türkçe Özet

İHA (drone) görüntülerinde gerçek zamanlı yangın ve insan tespiti yapan, **C++17 / Qt 6** ile yazılmış masaüstü uygulaması. YOLOv8s modeli ONNX formatına çevrilip **ONNX Runtime DirectML** ile ekran kartında çalıştırılır. RTX 4060 Laptop GPU üzerinde ön işleme, çıkarım ve NMS dahil uçtan uca **~8 ms (122–135 FPS)** ölçülmüştür; bu, aynı GPU'daki Python/PyTorch hattından yaklaşık **1,5 kat hızlıdır**. Video, görüntü ve kamera desteği, sınıf bazlı dinamik eşikler, ayrı iş parçacığında çıkarım (kare atlama ile düşük gecikme), canlı performans göstergeleri ve alarm kaydı içerir.
