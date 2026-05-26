# 🅿️ Parking Lot Detection & Analysis

A web application that detects **empty** and **occupied** parking spaces in images using **YOLOv8** and the **PKLot dataset**, built with **Streamlit**.

---

## 📸 What Does It Do?

- Upload a parking lot image
- Automatically detects all parking spaces
- Shows **green boxes** for empty spaces 🟢
- Shows **red boxes** for occupied spaces 🔴
- Displays statistics: total spaces, empty count, occupied count, occupancy rate
- Interactive charts (pie chart + bar chart)

---

## 🖥️ Requirements

- Python **3.10** or higher
- A GPU is recommended (but not required — CPU works too)
- Windows / Linux / Mac

---

## ⚙️ Installation (Step by Step)

### 1. Clone or Download the Project

Download the project folder and open it in **PyCharm** or any terminal.

### 2. Create a Virtual Environment

Open the terminal inside the project folder and run:

```bash
python -m venv venv
```

Activate it:

- **Windows:**
```bash
venv\Scripts\activate
```

- **Mac / Linux:**
```bash
source venv/bin/activate
```

### 3. Install Required Libraries

```bash
pip install ultralytics streamlit opencv-python pillow matplotlib pandas torch torchvision
```

> ⏳ This may take a few minutes depending on your internet speed.

---

## 📁 Project Structure

```
parking_detection/
│
├── dataset/                        # PKLot dataset (not included)
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── valid/
│   │   ├── images/
│   │   └── labels/
│   └── test/
│       ├── images/
│       └── labels/
│
├── runs/
│   └── detect/
│       └── train/
│           └── weights/
│               └── best.pt         # ← Trained model (required to run app)
│
├── app.py                          # Streamlit web application
├── train.py                        # Model training script
├── convert_coco_to_yolo.py         # Dataset conversion script
├── data.yaml                       # Dataset configuration
└── README.md
```

---

## 🚀 Run the App

If you already have the trained model (`best.pt`), just run:

```bash
streamlit run app.py
```

Then open your browser at: **http://localhost:8501**

---

## 🏋️ Train the Model Yourself (Optional)

> Only needed if you want to retrain from scratch using the PKLot dataset.

### Step 1 — Prepare the Dataset

Place the PKLot dataset inside the `dataset/` folder.  
Each split (train / valid / test) should have:
- `images/` folder with `.jpg` files
- `images/_annotations.coco.json` file

### Step 2 — Convert Annotations

```bash
python convert_coco_to_yolo.py
```

This converts COCO format labels to YOLO format and creates `labels/` folders automatically.

### Step 3 — Start Training

```bash
python train.py
```

Training takes approximately **30–60 minutes** with a GPU.  
The best model will be saved to:
```
runs/detect/train/weights/best.pt
```

---

## 🎛️ App Settings (Sidebar)

Once the app is running, you can adjust detection settings from the **left sidebar**:

| Setting | Default | Description |
|---|---|---|
| Confidence Threshold | 0.25 | Lower = detects more spaces |
| IOU Threshold | 0.45 | Lower = less overlapping boxes |

---

## 📊 Model Performance

Trained on **PKLot dataset** with YOLOv8n:

| Class | mAP50 | mAP50-95 |
|---|---|---|
| space-empty | 99.5% | 97.9% |
| space-occupied | 99.4% | 97.1% |
| **Overall** | **99.5%** | **97.5%** |

---

## 🧰 Built With

| Tool | Purpose |
|---|---|
| [YOLOv8](https://github.com/ultralytics/ultralytics) | Object detection model |
| [PKLot Dataset](https://web.inf.ufpr.br/vri/databases/parking-lot-database/) | Parking lot images & labels |
| [Streamlit](https://streamlit.io) | Web application framework |
| [OpenCV](https://opencv.org) | Image processing |
| [PyTorch](https://pytorch.org) | Deep learning backend |

---

## ❓ Common Problems

### ❌ `best.pt` not found
Make sure the model file exists at:
```
runs/detect/train/weights/best.pt
```
If not, you need to train the model first (see training steps above).

### ❌ `streamlit` not recognized
Make sure your virtual environment is activated and you installed the libraries:
```bash
pip install streamlit
```

### ❌ CUDA / GPU errors
If you don't have a GPU, open `train.py` and change:
```python
device=0   →   device='cpu'
```

### ❌ Low detection rate
Try lowering the Confidence Threshold slider in the app sidebar to **0.15–0.25**.

---

## 👤 Author

Built with ❤️ using YOLOv8 + PKLot + Streamlit
