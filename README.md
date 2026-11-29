# AI-101 Machine Learning Assignment — Fall 2026

**Student:** Ifrah · **Roll number:** 70175879 · **Section:** B

Selected graded tasks: **A1**, **B3**, and **C3**.

**Repository:** [ifrahsiddiqui310/Ai-Assignment-1](https://github.com/ifrahsiddiqui310/Ai-Assignment-1)

| Task | Notebook | Report |
|---|---|---|
| A1 — Breast Cancer Diagnosis | [A1 notebook](A1_Breast_Cancer/A1_notebook.ipynb) | [A1 report source](A1_Breast_Cancer/report/source/70175879_A1_Report.tex); PDF pending |
| B3 — Clothing Review Ratings | [B3 notebook](B3_Clothing_Reviews/B3_notebook.ipynb) | [B3 report source](B3_Clothing_Reviews/report/source/70175879_B3_Report.tex); PDF pending |
| C3 — Image Captioning | [Notebook pending](C3_Image_Captioning/C3_notebook.ipynb) | PDF pending |

## Data sources

- A1: [`sklearn.datasets.load_breast_cancer`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html); see [A1 data instructions](A1_Breast_Cancer/data/README.md).
- B3: [Kaggle Women’s E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews); see [B3 data instructions](B3_Clothing_Reviews/data/README.md).
- C3: [Kaggle Flickr8k](https://www.kaggle.com/datasets/adityajn105/flickr8k); see [C3 data instructions](C3_Image_Captioning/data/README.md).

## Environment and running

The course requests Python 3.11. Install direct dependencies from `requirements.txt`, then open each `.ipynb` in Jupyter and run top to bottom. A1 and B3 analysis scripts were executed locally in Python 3.14.7; their notebooks contain captured outputs and the task folders contain generated SVG figures. Both notebooks have been executed in Jupyter kernels here; the student must independently review the code and outputs before submission.

B3 uses the Kaggle CSV in its task data folder; raw data are excluded from Git. C3 requires Flickr8k and GPU compute in Google Colab or Kaggle. Keep raw data, feature caches, and model weights out of Git.

## AI disclosure and project status

See [AI_DISCLOSURE.md](AI_DISCLOSURE.md) and [PROJECT_STATUS.md](PROJECT_STATUS.md). A1 and B3 have Jupyter-executed notebooks, saved figures, and two-page report PDFs. C3 remains blocked because the supplied `Data.zip` cannot be opened as a complete ZIP archive and no GPU runtime link is present. GitHub publication remains incomplete. Do not treat saved output as a substitute for student review.

