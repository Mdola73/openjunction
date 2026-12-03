"""Download the YOLOX-S detector (ONNX, ~36 MB) used by the prototype.

Source: OpenCV Model Zoo (Apache-2.0), object_detection_yolox_2022nov.onnx.
The file is kept out of the repository because of its size.
"""
import os, urllib.request
URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx"
os.makedirs("models", exist_ok=True)
dest = os.path.join("models", "yolox_s.onnx")
print("Downloading", URL)
urllib.request.urlretrieve(URL, dest)
print("Saved", dest, os.path.getsize(dest) // 1_000_000, "MB")
