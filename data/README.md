# Local dataset folder

Put your training dataset in this folder locally.

For the IAM handwritten words dataset, the expected structure is:

```text
data/
├── ascii/
│   └── words.txt
└── words/
    └── a01/
        └── a01-000u/
            └── a01-000u-00-00.png
```

You can also keep the dataset in a nested folder like `data/iam/`. The scripts will automatically detect:

- `data/ascii/words.txt` and `data/words/`
- `data/iam/ascii/words.txt` and `data/iam/words/`
- `data/raw/iam/ascii/words.txt` and `data/raw/iam/words/`

Do not put `final_model.pth` here. That file is the trained model checkpoint and belongs in:

```text
models/final_model.pth
```

Everything inside `data/` is ignored by Git except this README and `.gitkeep`.
