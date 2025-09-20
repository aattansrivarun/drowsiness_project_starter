
# Driver Drowsiness Detection — Deep Learning (ViT) Starter

This starter packs a **complete, working codebase** to train and run a **Vision Transformer (ViT)** drowsiness classifier using **PyTorch + 🤗 Transformers + OpenCV**. It supports:

- **Training** on your own dataset using folder-based labels (ImageFolder style)
- **Real-time webcam inference** with on-screen status and **audio alert**
- **Single-image inference**
- **Frame extraction** from video datasets (e.g., **NTHU-DDD**, **UTA-RLDD**, YawDD) into an image dataset

> You can also **skip training** and use a ready model from Hugging Face (e.g. `chbh7051/driver-drowsiness-detection`).

---

## 1) Setup

```bash
# Python 3.9+ recommended
python -m venv .venv
source .venv/bin/activate   # (Windows) .venv\Scripts\activate

pip install -r requirements.txt
```

If OpenCV wheels fail, try: `pip install opencv-python-headless`

---

## 2) Datasets (options)

### Video-based (recommended realism)
- **NTHU-DDD** (videos): https://cv.cs.nthu.edu.tw/php/callforpaper/datasets/DDD/
- **UTA-RLDD** (videos): https://sites.google.com/view/utarldd/home
- **YawDD** (videos): https://qualinet.github.io/databases/video/yawdd_a_yawning_detection_dataset/

Use `dataset_prep/extract_frames.py` to convert videos to frames and auto-sort into classes (you’ll provide class labels per video).

### Image-based (faster to prototype)
- **MRL Eye** (images of open/closed eyes)
- **CEW (Closed Eyes In the Wild)** (open/closed eyes)

You can combine CEW + MRL and map **open → alert**, **closed → drowsy** to create a 2-class dataset quickly.

---

## 3) Folder structure expected by `train.py`

```
data/
  train/
    alert/
      img_001.jpg
      ...
    drowsy/
      img_900.jpg
  val/
    alert/
    drowsy/
```

> Tip: Use 80/20 split for train/val. Make sure image sizes are reasonable (<2MB each).

---

## 4) Train (from scratch or continued)

```bash
python train.py   --model_name google/vit-base-patch16-224-in21k   --train_dir data/train   --val_dir data/val   --epochs 5   --batch_size 16   --lr 2e-4   --mixed_precision fp16   --output_dir runs/vit-drowsy
```

This will save the model, preprocessor, and label mapping to `--output_dir`. You can later pass that directory to the inference scripts.

---

## 5) Use a pre-trained model from Hugging Face (no training needed)

```bash
# Example (model from the link you shared)
python infer_image.py --model_id chbh7051/driver-drowsiness-detection --image_path sample.jpg

# Webcam
python infer_webcam.py --model_id chbh7051/driver-drowsiness-detection --alert_threshold 0.6
```

---

## 6) Real-time Webcam

```bash
python infer_webcam.py --model_id runs/vit-drowsy --device cuda --alert_threshold 0.6
```
Press `q` to quit.

---

## 7) Extract frames from videos

```bash
python dataset_prep/extract_frames.py   --videos_root /path/to/NTHU/videos   --output_root data/raw_frames   --fps 2   --label alert  # or drowsy
```

Run it separately for each class. Then split into `data/train` and `data/val` (you can just copy/move).

---

## 8) Notes

- For **sound alerts** to work on all OS, the script tries `winsound` (Windows), otherwise uses a pure-Python fallback.
- If you see CUDA OOM, reduce `--batch_size`.
- For low-latency webcam, use `--device cuda` and keep image size at 224.

---

## 9) Citations / Acknowledgments

- ViT: Dosovitskiy et al., 2020. Implementation via 🤗 Transformers.
- Datasets: NTHU-DDD, UTA-RLDD, YawDD, MRL/CEW.
- Pretrained model option: `chbh7051/driver-drowsiness-detection` on Hugging Face.

Happy building! 🚗💤
