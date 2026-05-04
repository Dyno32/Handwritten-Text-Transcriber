# Handwritten OCR with TrOCR

A VS Code and GitHub-ready handwritten OCR project built from the original `ocr_deployment.ipynb` notebook.

The project uses Microsoft TrOCR for handwritten text recognition. It includes:

- Streamlit frontend
- Fine-tuned `.pth` checkpoint loading
- CLI prediction script
- IAM dataset verification, training, and evaluation scripts
- Clean GitHub structure with dataset and model files ignored

## Project structure

```text
handwritten-ocr-trocr/
├── app.py                         # Streamlit frontend
├── src/
│   ├── model.py                   # TrOCR model loader and inference wrapper
│   ├── preprocessing.py           # Image loading, resize, and padding
│   ├── segmentation.py            # Optional word segmentation using Tesseract
│   ├── postprocess.py             # Text cleanup helpers
│   └── dataset.py                 # Dataset path resolver
├── scripts/
│   ├── predict.py                 # CLI inference
│   ├── train.py                   # Fine-tuning script
│   ├── evaluate.py                # IAM evaluation script
│   └── verify_dataset.py          # Dataset layout checker
├── data/                          # Put training data here locally
├── models/                        # Put final_model.pth here locally
├── sample_images/                 # Put test images here
├── notebooks/
│   └── ocr_deployment.ipynb       # Original notebook
├── requirements.txt
├── DATASET_SETUP.md
├── GITHUB_PUSH_STEPS.md
├── .gitignore
└── README.md
```

## 1. Install dependencies

### Windows PowerShell

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 2. Add your trained model

`final_model.pth` is your trained model checkpoint, not your dataset.

Place it here:

```text
models/final_model.pth
```

The app reads this file by default.

## 3. Add your dataset

Put your training dataset in one folder:

```text
data/
```

For IAM data, the recommended layout is:

```text
data/
├── ascii/
│   └── words.txt
└── words/
    └── ...
```

Verify it:

```bash
python scripts/verify_dataset.py
```

## 4. Train

If your IAM dataset is directly inside `data/`:

```bash
python scripts/train.py --epochs 10
```

This saves:

```text
models/final_model.pth
```

## 5. Run the frontend

```bash
python -m streamlit run app.py
```

Then upload a handwriting image in the browser.

## 6. Run inference from terminal

```bash
python scripts/predict.py --image sample_images/test.png --checkpoint models/final_model.pth
```

## 7. Evaluate

```bash
python scripts/evaluate.py --checkpoint models/final_model.pth
```

## 8. Push to GitHub

```bash
git init
git add .
git commit -m "Initial handwritten OCR project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
git push -u origin main
```

## Git ignore behavior

The project keeps the folders visible but does not commit local data or model weights.

Ignored by Git:

```text
data/*
models/*.pth
models/*.pt
models/*.bin
models/*.safetensors
models/*.gguf
```

Kept in Git:

```text
data/.gitkeep
data/README.md
models/.gitkeep
models/README.md
```

Use Git LFS only if you intentionally want to store the `.pth` model in GitHub.
