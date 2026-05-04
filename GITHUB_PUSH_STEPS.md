# GitHub Push Steps

## 1. Initialize Git

```bash
git init
git add .
git commit -m "Initial handwritten OCR project"
```

## 2. Create an empty GitHub repository

Create a new repository on GitHub without adding a README, license, or `.gitignore` because this project already includes them.

## 3. Connect and push

```bash
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
git push -u origin main
```

## 4. Dataset note

Do not push the full dataset to GitHub. Put it locally in:

```text
data/
```

Then verify:

```bash
python scripts/verify_dataset.pyraw/iam
```

## 5. Model file note

Do not push large `.pth` files unless you intentionally use Git LFS.

```bash
git lfs install
git lfs track "models/*.pth"
git add .gitattributes models/final_model.pth
git commit -m "Add model checkpoint with Git LFS"
git push
```
