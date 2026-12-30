# SOVA · AI smart glasses

> The first Moroccan AI smart glasses, built for visually impaired users.

**Joint 1st place · Most Innovative Capstone Project · AUI Innovation Fair, Fall 2026.** [Award announcement](https://aui.ma/news/human-intelligence-meets-ai-at-the-first-aui-innovation-fair)

[**Explore SOVA on my portfolio**](https://www.meriemlmoubariki.pro/work/sova) · [Watch the 34-second demo](demo.mp4) · [Try the audio queue](https://myriamlmiii.github.io/myriamlmiii/#sova) · [View the 3D frame](hardware/sova_glasses.stl)

<p align="center">
  <a href="https://www.meriemlmoubariki.pro/work/sova"><img width="26%" src="hardware/sova-worn.jpg" alt="Meriem wearing the SOVA glasses with the camera at eye level"></a>
  <a href="https://www.meriemlmoubariki.pro/work/sova"><img width="69%" src="hardware/sova-kit.jpg" alt="SOVA glasses, Raspberry Pi in its red case, battery pack and earbuds"></a>
</p>

A wearer can ask what a sign says in Moroccan Darija or English. If a warning arrives while SOVA is speaking, the audio queue can interrupt the description. The prototype supplements a cane and mobility training.

## Architecture

```mermaid
flowchart TD
  A["Raspberry Pi 4 · camera and microphone"] --> B["Vision · YOLOv8 / YOLO11, MiDaS and OCR"]
  A --> C["Speech · Whisper with LoRA"]
  B --> D["Tracking and warning rules"]
  B --> E["Grounded answers"]
  C --> E
  E --> F["Optional language model · Ollama or Gemini"]
  E --> G["Speech · Piper TTS"]
  F --> G
  G --> H["Audio queue"]
  D -->|Interrupt| H
  H --> I["Earpiece"]
```

The Pi is a wearable client. Some configurations use a separate inference server. The diagram groups components explored during development. The warning path bypasses the language model.

## Performance

| Check | Earlier | Later | Conditions |
| --- | ---: | ---: | --- |
| Handled requests | 307/420 (73%) | 391/420 (93%) | Same bilingual replay, 84 fixed and zero regressions |
| Intent routing | 39/83 (47.0%) | 72/83 (86.7%) | First run on unseen typed utterances |
| Median end of question to first sound | 4.40 s | 0.94 s | 30 live turns vs 39 replay turns with different speech pipelines |
| Pi camera FPS | — | — | No sustained capture log |
| Pi battery runtime | — | — | No full discharge test |

The 420-turn replay used synthetic speech and recorded frames. Its errors informed the fixes. The held-out routing check tests a narrower task. The voice timings do not isolate hardware speed.

## Frame and assembly

[Inspect the camera mount on the first prototype](hardware/glasses_front.jpg)

| Onshape CAD | Raspberry Pi and printed frame |
| --- | --- |
| ![Glasses in Onshape](hardware/cad_onshape_latest.jpg) | ![Belt pack and glasses](hardware/pi4_and_glasses.jpg) |

![Exploded view of printed parts and camera board](hardware/cad_v4_exploded.png)

[Inspect the STL in GitHub](hardware/sova_glasses.stl) · [Download the STL](https://raw.githubusercontent.com/myriamlmiii/sova-smart-glasses/main/hardware/sova_glasses.stl)

## Reproduce a device measurement

The optional utility below exports your own compatible Ultralytics detector and measures CPU inference separately from capture, speech and networking. Run the export on a development machine, then copy the resulting ONNX file to the Pi. For INT8 calibration use your own representative data and compare detection quality before accepting a change.

```sh
pip install ultralytics onnx
yolo export model=detector.pt format=onnx imgsz=320 dynamic=False simplify=False
# On the target device with Python 3.10+
pip install numpy onnxruntime
python device.py detector.onnx --runs 100
python -m unittest
```

The benchmark uses synthetic tensors. Its calls per second are model throughput, not camera FPS. [device.py](device.py) also contains an offline fallback that can announce loss of connectivity using local audio. It discards stale scene descriptions and keeps locally generated warnings ahead of narration. These utilities are independent of the original firmware. No model weights, recordings or user data are bundled.

### Compare an INT8 export

The [calibration script](quantize.py) accepts one preprocessed float32 tensor per local NPY file with shape matching the exported model, for example `[1, 3, 320, 320]`. Use the same resizing, letterboxing and normalization as the detector. Keep calibration images separate from the evaluation set. The script checks that quantization happened and that the new graph loads.

```sh
pip install numpy==2.2.6 onnx==1.18.0 onnxruntime==1.22.1
python quantize.py detector.onnx calibration/ detector-int8.onnx
python device.py detector-int8.onnx --runs 100
```

Compare both exports on the same hardware and input size. Check missed detections by class on held-out scenes before drawing conclusions about the latency tradeoff. [CI](https://github.com/myriamlmiii/sova-smart-glasses/actions) checks the conversion and timing utilities using a synthetic convolution only.
