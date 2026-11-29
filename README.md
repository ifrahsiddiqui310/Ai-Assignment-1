# AI-101 Machine Learning Assignment ? Fall 2026

**Student:** Ifrah ? **Roll number:** 70175879 ? **Section:** B

Selected graded tasks: **A1**, **B3**, and **C3**.

**Repository:** [ifrahsiddiqui310/Ai-Assignment-1](https://github.com/ifrahsiddiqui310/Ai-Assignment-1)

| Task | Notebook | Report |
|---|---|---|
| A1 ? Breast Cancer Diagnosis | [A1 notebook](A1_Breast_Cancer/A1_notebook.ipynb) | [A1 PDF](A1_Breast_Cancer/report/70175879_A1_Report.pdf) ? [editable source](A1_Breast_Cancer/report/source/70175879_A1_Report.tex) |
| B3 ? Clothing Review Ratings | [B3 notebook](B3_Clothing_Reviews/B3_notebook.ipynb) | [B3 PDF](B3_Clothing_Reviews/report/70175879_B3_Report.pdf) ? [editable source](B3_Clothing_Reviews/report/source/70175879_B3_Report.tex) |
| C3 ? Image Captioning | [C3 notebook](C3_Image_Captioning/C3_notebook.ipynb) (caption analysis executed; GPU cells pending) | Pending model evaluation |

## Data sources

- A1: [`sklearn.datasets.load_breast_cancer`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html); see [A1 instructions](A1_Breast_Cancer/data/README.md).
- B3: [Kaggle Women?s E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews); see [B3 instructions](B3_Clothing_Reviews/data/README.md).
- C3: [Kaggle Flickr8k](https://www.kaggle.com/datasets/adityajn105/flickr8k); the provided archive and captions are in `C3_Image_Captioning/data/`; see [C3 instructions](C3_Image_Captioning/data/README.md).

## Environment and running

Install direct dependencies from `requirements.txt`, then open each notebook in Jupyter and run top to bottom. A1 and B3 were executed locally in Python 3.14.7 and have saved outputs and figures. C3 caption parsing, split, vocabulary, and length EDA were executed locally. Run the C3 model cells in Google Colab or Kaggle with a CUDA GPU; feature extraction, model training and test evaluation have not yet run. Raw data, CNN caches, and model weights are excluded from Git.

See [AI_DISCLOSURE.md](AI_DISCLOSURE.md) and [PROJECT_STATUS.md](PROJECT_STATUS.md). C3 training/report and GitHub publication remain pending; review all code and outputs before submission.
