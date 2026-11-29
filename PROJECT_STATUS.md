# Project Status

**Current phase:** A1 and B3 notebooks/reports complete; C3 data analysis and Colab-ready implementation drafted; GPU training/evaluation, final QA, and submission remain.
**Last checked:** 2026-11-30 (Asia/Karachi)

## Student and repository
- Student: Ifrah; roll number 70175879; section B.
- Git author: Ifrah; commit email: `70175879@student.uol.edu.pk`.
- Repository: https://github.com/ifrahsiddiqui310/Ai-Assignment-1 (username `ifrahsiddiqui310`).
- Git 2.56.1 and GitHub CLI 2.106.0 are installed; local identity and `origin` are configured. The remote has no refs and is currently public. Four local commits exist on `main`, not pushed. `gh auth status` still reports no authenticated account after multiple device-flow attempts.

## Completed
- Read `AGENTS.md` and both supplied PDFs; copied them into the required `docs/` paths.
- Created root documentation, dependency list, `.gitignore`, task directories, and dataset download instructions.
- **A1:** Analysis and report source implemented. Notebook executed in a Jupyter kernel; six SVG figures and outputs are saved.
- **B3:** Used the supplied Kaggle CSV. Notebook executed in a Jupyter kernel; five SVG figures, full results, ablation, 3-class results, and masked errors are saved. Raw CSV is excluded from Git.
- **C3:** Validated the supplied Flickr8k archive and caption file; added a Colab-oriented notebook with seeded image-disjoint split, caption statistics, vocabulary, frozen ResNet feature caching, required merge decoder, spatial-attention variation, training, greedy/beam decoding and BLEU evaluation. Local data analysis cells were executed and saved.
- AI disclosure records actual assistance and the student review still required.

## A1 result snapshot
- 569 samples, 30 numeric features; 357 benign / 212 malignant; no nulls or duplicates.
- Stratified 455/114 train/test split; seed 42. Best CV malignant F1: RBF SVM, 0.9674 +/- 0.0114 (C=10, gamma=scale).
- Default SVM test: accuracy .9737, malignant precision 1.0000, recall .9286, F1 .9630, ROC-AUC .9927.
- OOF-selected threshold -1.1306 had OOF recall .9941; test recall .9762, precision .7455, accuracy .8684, F1 .8454. False negatives 3 to 1; false positives 0 to 14; precision fell 25.45 percentage points.
- Logistic CV F1 changed from .9640 +/- .0207 to .9603 +/- .0257 after pruning at |r|>.95 (24 features retained).

## B3 result snapshot
- Raw 23,486 rows; 845 empty review bodies removed; 22,641 retained. Ratings 1â€“5: 821 / 1,549 / 2,823 / 4,908 / 12,540.
- Stratified split (seed 42): 15,848 / 3,396 / 3,397. `Recommended IND` is excluded.
- Validation selected balanced Logistic Regression (macro-F1 .4792); test accuracy .6235, macro-F1 .4797, weighted-F1 .6358, ordinal MAE .4639. Per-class recall 1â€“5: .4715 / .3405 / .4363 / .4763 / .7682.
- Same-test ablation macro-F1: structured .2036, text .4825, combined .4797. Structured fields did not improve this model in this run.
- Three-class model (negative/neutral/positive): accuracy .8110, macro-F1 .6491, weighted-F1 .8261. Confusion matrices and three masked error examples are in the notebook output.
- Final run used local CPU and took 65.9 seconds; no convergence warnings were captured.

## Remaining requirements and blockers
- **A1/B3:** Notebook kernels ran successfully, but the student must still review and understand the outputs. Two-page A4 IEEE-style report PDFs compiled and checked with pypdf; editable TeX sources are retained. Student review remains required.
- **C3:** The supplied `Data.zip` now validates and contains 8,091 unique images; `captions.txt` has 40,455 captions, five per image. The local notebook run confirms the 6,000 / 1,000 / 1,091 split, 7,486 pre-threshold vocabulary entries, 2,570 retained entries (min frequency 5), and caption length mean 10.82 / max 37 words. However, PyTorch/Torchvision and a local GPU are unavailable, and no Colab/Kaggle runtime link is connected. CNN feature extraction, training, BLEU evaluation, loss curves, six generated examples, and the C3 report remain unrun/unavailable.
- Python 3.14.7 is available (course requests 3.11). NumPy, pandas, SciPy, scikit-learn, matplotlib, seaborn, Jupyter, nbformat, ipykernel, and nbclient are installed. PyTorch/Torchvision and a LaTeX compiler are not installed.
- GitHub remote is public, contrary to the assignment's private-while-working rule. GitHub CLI is unauthenticated. No push or visibility change was made.
- At least five meaningful commits per task, C3 model training/report, final QA, and the submission tag remain incomplete.

## Last successful validation
- A1/B3 notebooks executed top to bottom in Jupyter kernels with saved outputs. Their notebook JSON parses; all six A1 and five B3 SVG figures parse as XML. Both reports are 2-page A4 PDFs; pypdf extracted title/student details. C3 caption/split/EDA cells executed and saved; notebook JSON validates and every Python cell parses. GPU-specific cells were not executed.
- No C3 model training/evaluation, report PDF generation, remote push, final tag, or publication-ready claim has been made.

## Next steps
1. Complete GitHub device sign-in at `github.com/login/device`; verify `gh auth status`, then make the in-progress repository private before pushing.
2. Run the C3 notebook GPU-specific cells in Colab/Kaggle with CUDA; validate training and evaluation outputs, generate six caption examples and produce the C3 report. Review A1/B3 outputs and PDFs.
4. Run final QA, then create additional meaningful commits as real milestones complete. Seek final approval before public visibility or the submission tag.

