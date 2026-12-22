# Learning Projects (Python)

A collection of early Python practice and face recognition experiments.

## Files

| File | Description |
| --- | --- |
| `first project.py` | Maps a numeric score out of 100 to a letter grade (`A`–`F`) |
| `Ai-part.py` | Real-time webcam face recognition (`opencv-python` + `face_recognition`) with `admin` / `regular` labels and an optional ESP32 HTTP helper (`send_to_esp32`, currently commented out) |
| `bll-v6.2.py` | Extracts `SFace` facial embeddings from a local folder dataset with DeepFace and writes them to `known_faces.pkl` |
| `blll-v6.py` | Google Colab notebook script covering Kaggle dataset download, image resizing, optional augmentation, DeepFace embeddings, Euclidean evaluation, and webcam prediction |

## Notes

- `Ai-part.py` expects local reference photos (including one hardcoded Windows path) and targets a local LAN address (`192.168.1.166`) for the optional ESP32 call.
- `bll-v6.2.py` uses a placeholder `dataset_path` you'll need to fill in.
- `blll-v6.py` uses Colab `!pip` magics and `google.colab.files`, so it is meant to run in Google Colab rather than directly as a local script.
- `first project.py` uses `score > 90` instead of `score >= 90`, so `90` falls through to the `else` branch.
