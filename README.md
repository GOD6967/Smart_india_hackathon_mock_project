# 🛡️ AI-Based Fake Identity & Document Screening System

An intelligent border security platform that automatically analyzes identity and travel documents, detects signs of tampering or forgery, validates information against rules, and generates a risk score to assist border security personnel.

Built with **Streamlit** and deployable on **Streamlit Community Cloud**.

---

## ✨ Features

### Module 1: OCR Extraction
- Automatic text extraction using **EasyOCR**
- **MRZ (Machine Readable Zone)** parsing for passports (ICAO 9303 TD3)
- Supports: Passports, Visas, National IDs, Driving Licenses, Permits
- Auto-detection of document type
- Confidence scoring for extracted fields

### Module 2: Document Validation
- Expiry date verification
- Date logic checks (DOB < Issue < Expiry)
- Document number format validation
- ISO 3166-1 country code verification
- MRZ checksum validation (ICAO 9303)
- Blacklist screening
- Required fields check
- Name plausibility analysis

### Module 3: Tampering Detection
- **Error Level Analysis (ELA)** — detects JPEG recompression artifacts
- **EXIF Metadata Analysis** — flags editing software and timestamp mismatches
- **Noise Consistency Analysis** — identifies spliced regions via noise variance
- **Clone/Copy-Move Detection** — ORB feature matching for duplicated regions

### Module 4: Face Verification
- Face detection via **MediaPipe** (OpenCV Haar Cascade fallback)
- Face comparison using **DeepFace** (VGG-Face model)
- Real-time webcam capture via `st.camera_input()`
- Side-by-side face display with match confidence

### Risk Scoring Engine
- Weighted aggregation: OCR (15%) + Validation (25%) + Tampering (35%) + Face (25%)
- Three-tier classification: 🟢 LOW | 🟡 MEDIUM | 🔴 HIGH
- Animated circular risk gauge

---

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- pip

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd smart_india_hackathon_project

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

The app will open at `http://localhost:8501`.

### First Run
The first run will download the EasyOCR model (~100MB) and DeepFace VGG-Face model (~500MB). Subsequent runs use cached models.

---

## ☁️ Deployment (Streamlit Community Cloud)

1. Push this repository to **GitHub**
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repository
4. Set the main file to `app.py`
5. Deploy!

The `packages.txt` file handles system-level dependencies (`libgl1-mesa-glx`, `libglib2.0-0`) automatically.

---

## 📁 Project Structure

```
├── app.py                      # Main Streamlit application
├── modules/
│   ├── __init__.py
│   ├── ocr_extraction.py      # Module 1: EasyOCR + MRZ parser
│   ├── document_validation.py  # Module 2: Rule-based validation
│   ├── tampering_detection.py  # Module 3: ELA + metadata + noise + clone
│   └── face_verification.py   # Module 4: MediaPipe + DeepFace
├── utils/
│   ├── __init__.py
│   ├── risk_scoring.py        # Weighted risk score engine
│   └── ui_components.py       # Custom CSS + reusable UI widgets
├── requirements.txt           # Python dependencies
├── packages.txt               # System dependencies (for Streamlit Cloud)
├── .streamlit/
│   └── config.toml            # Theme configuration
└── README.md
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Frontend | Streamlit |
| OCR | EasyOCR |
| Image Processing | Pillow, OpenCV |
| Face Detection | MediaPipe |
| Face Comparison | DeepFace (VGG-Face) |
| Tampering | ELA, EXIF, Noise Analysis, ORB |

---

## 📄 License

This project is developed for the **Smart India Hackathon**.
