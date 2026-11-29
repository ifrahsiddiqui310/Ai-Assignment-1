# Project Status

**Current phase:** A1 and B3 analyses implemented and executed; report PDFs, C3, final QA, and submission remain.
**Last checked:** 2026-11-30 (Asia/Karachi)

## Student and repository
- Student: Ifrah; roll number 70175879; section B.
- Git author: Ifrah; commit email: `70175879@student.uol.edu.pk`.
- Repository: https://github.com/ifrahsiddiqui310/Ai-Assignment-1 (username `ifrahsiddiqui310`).
- Git was installed and initialized locally. `origin` points to the supplied repository. The remote has no refs and is currently public. One local setup/A1 commit exists on `main`, but it has not been pushed. `gh auth status` still reports no authenticated account despite the browser sign-in attempt.

## Completed
- Read `AGENTS.md` and both supplied PDFs; copied them into the required `docs/` paths.
- Created root documentation, dependency list, `.gitignore`, task directories, and dataset download instructions.
- **A1:** Executed `a1_analysis.py` using sklearn's bundled WDBC data. The notebook contains captured output; six SVG figures and editable report source are present.
- **B3:** Loaded the supplied Kaggle CSV and executed `b3_analysis.py`. The notebook contains captured output; five SVG figures and editable report source are present. Raw CSV is excluded from Git.
- AI disclosure records the actual AI assistance and verification status.

## A1 result snapshot
- 569 samples, 30 numeric features; 357 benign / 212 malignant; no nulls or duplicates.
- Stratified 455/114 train/test split; seed 42. Best CV malignant F1: RBF SVM, 0.9674 +/- 0.0114 (C=10, gamma=scale).
- Default SVM test: accuracy .9737, malignant precision 1.0000, recall .9286, F1 .9630, ROC-AUC .9927.
- OOF-selected threshold -1.1306 had OOF recall .9941; test recall .9762, precision .7455, accuracy .8684, F1 .8454. False negatives 3 to 1; false positives 0 to 14; precision fell 25.45 percentage points.
- Logistic CV F1 changed from .9640 +/- .0207 to .9603 +/- .0257 after pruning at |r|>.95 (24 features retained).

## B3 result snapshot
- Raw 23,486 rows; 845 empty review bodies removed; 22,641 retained. Ratings 1–5: 821 / 1,549 / 2,823 / 4,908 / 12,540.
- Stratified split (seed 42): 15,848 / 3,396 / 3,397. `Recommended IND` is excluded.
- Validation selected balanced Logistic Regression (macro-F1 .4792); it had test accuracy .6235, macro-F1 .4797, weighted-F1 .6358, ordinal MAE .4639. Per-class recall 1–5: .4715 / .3405 / .4363 / .4763 / .7682.
- Same-test ablation macro-F1: structured .2036, text .4825, combined .4797. The structured features did not improve this model in this run.
- Three-class model (negative/neutral/positive): accuracy .8110, macro-F1 .6491, weighted-F1 .8261. Full tables, confusion matrices, and masked error examples are in the notebook output.
- B3 run used CPU and took 71.6 seconds. Logistic Regression converged with the final scaled numeric pipeline and parameters; no warnings were captured in the final run.

## Remaining requirements and blockers
- **A1/B3:** Notebook code and outputs were generated through executed scripts, but neither notebook was rerun in a Jupyter kernel. Editable report sources exist but no PDFs have been compiled; LaTeX is unavailable. Student review of all results remains required.
- **C3:** No Flickr8k files, notebook/runtime URL, or GPU connection are present in this workspace. User indicated access is available; exact file path/Colab link is still needed.
- Python 3.14.7 is available; course requests Python 3.11. Jupyter, LaTeX, PyTorch/Torchvision and Kaggle CLI were not available in the inspected environment.
- GitHub repository is public, contrary to the assignment requirement to keep it private during work. GitHub CLI remains unauthenticated. No push or visibility change was made; the assignment requires browser/CLI sign-in before setting it private and pushing.
- At least five meaningful commits per task, final report PDFs, final QA, and submission tag remain incomplete.

## Last successful validation
- A1 and B3 scripts exited successfully. Notebook JSON parses and includes executed output cells. All six A1 and five B3 SVG figures parse as XML.
- No C3 training, report PDF generation, remote push, public submission tag, or publication-ready claim has been made.

## Next steps
1. Complete GitHub device sign-in at `github.com/login/device` and confirm `gh auth status` succeeds; then make the in-progress repository private before pushing.
2. Provide the C3 Flickr8k path and Colab/Kaggle GPU notebook/runtime link.
3. Use Python 3.11/Jupyter to execute both notebooks and review their saved results.
4. Compile the A1 and B3 reports, add the C3 implementation/report, then run final QA.
5. Create additional meaningful commits as actual milestones complete; seek final approval before public visibility or the submission tag.
