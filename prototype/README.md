# OpenJunction prototype: from junction footage to an officer alert

This folder holds the first working prototype of OpenJunction. It takes a traffic video, finds the vehicles in each frame, rates the congestion as light, medium or heavy, and shows the alert a traffic officer would get on their phone.

![Prototype screen](results/shot_alert.png)

## What it does

1. **Detect.** A YOLOX-S object detector (ONNX, COCO classes) finds cars, motos, buses, trucks and bicycles. Phone footage is upscaled 2× first, so small and distant vehicles are easier to find.
2. **Rate.** The number of vehicles in view is smoothed over one second and turned into a level: 0–1 light, 2–3 medium, 4+ heavy. These thresholds are placeholders for one camera view and will be calibrated on Kigali data.
3. **Alert.** When the waiting approach stays heavy for one second, the officer app shows an alert with **Handled** and **False alarm** buttons. In the full system, every tap becomes a labelled example from a real Kigali junction.

The phone screen is a mock-up of the officer app. No message is actually sent yet.

## First field test: Rwandex junction, Kigali

Our team filmed the Rwandex junction at night with a phone held at street level (24 seconds). The camera first faces the crossing road, which has a green light, then turns to the approach waiting at red.

| Part of the clip | Signal | Vehicles detected (mean / peak) | Level |
| --- | --- | --- | --- |
| Crossing road (0–19 s) | Green | 0.4 / 3 | Light |
| Waiting approach (19–24 s) | Red | 3.6 / 7 | Heavy, alert fired at 22.2 s |

Here green time was being spent on a nearly empty road while a queue, including a fuel tanker, waited at red, which is the problem OpenJunction is built to catch. Full per-frame results are in [`results/detections_rwandex.csv`](results/detections_rwandex.csv) and the rendered demo is [`results/rwandex_demo.mp4`](results/rwandex_demo.mp4).

**What we learned.** The off-the-shelf detector found the cars and trucks but **detected no motos**, even though a cluster of motos is clearly visible waiting at the start of the clip ([`results/shot_motos.png`](results/shot_motos.png)). A model trained on other countries' traffic doesn't handle Kigali's moto-heavy, night-time scenes well, so local labelled data is our next priority.

## Run it

```sh
cd prototype
pip install -r requirements.txt
python download_model.py                      # fetches models/yolox_s.onnx (~36 MB)
python detect.py path/to/video.mp4 --csv results/detections.csv
python demo_video.py path/to/video.mp4 --out results/demo.mp4 --switch 19
```

`demo_video.py` needs `ffmpeg` on your PATH. `--switch` is the second at which the camera turns from the crossing road to the waiting approach.

## Limits, stated plainly

- This is a pretrained general detector with simple thresholds, not the trained congestion classifier described in the methodology. That CNN vs MobileNetV2 study is the next step.
- It was tested on one short, handheld night clip. The counts are not validated against human labels yet.
- The raw field footage is not published, to protect the privacy of people and number plates in it. Only the rendered demo and stills are shared.

## Next steps

- Film ground-level clips at more junctions and times of day, and test whether they work as well as the elevated traffic-camera footage in the UCSD dataset. Street-level cameras would cost less and need fewer clearances.
- Label local frames, including motos, and fine-tune the detector and classifier on them.
- Run the 36-run CNN vs MobileNetV2 study from the methodology.
- Test phase 2 (adaptive signal timing) in simulation first, building on Dr. Aline Ingabire's Kigali traffic simulation work at CMU-Africa.
