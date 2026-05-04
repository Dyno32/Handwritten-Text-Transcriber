# Dataset and model setup

## 1. Your `final_model.pth` file

`final_model.pth` is not the dataset. It is the trained model checkpoint.

Place it here:

```text
models/final_model.pth
```

The Streamlit app already looks for this path by default.

## 2. Your training dataset

Put training data inside one local folder:

```text
data/
```

For the IAM handwritten words dataset, the recommended structure is:

```text
data/
├── ascii/
│   └── words.txt
└── words/
    └── a01/
        └── a01-000u/
            └── a01-000u-00-00.png
```

The scripts also support these layouts:

```text
data/iam/ascii/words.txt
data/iam/words/...
```

and the old layout:

```text
data/raw/iam/ascii/words.txt
data/raw/iam/words/...
```

## 3. Verify the dataset

```bash
python scripts/verify_dataset.py
```

or with a custom folder:

```bash
python scripts/verify_dataset.py --data-path data/iam
```

## 4. Train the model

If your dataset is directly inside `data/`:

```bash
python scripts/train.py --epochs 10
```

With a custom dataset folder:

```bash
python scripts/train.py --data-path data/iam --output-path models --epochs 10
```

The final model will be saved as:

```text
models/final_model.pth
```

## 5. GitHub rule

The actual files inside `data/` are ignored by Git. Only these files are kept:

```text
data/.gitkeep
data/README.md
```

Model checkpoint files such as `.pth`, `.pt`, `.bin`, `.safetensors`, and `.gguf` are also ignored by Git by default.
