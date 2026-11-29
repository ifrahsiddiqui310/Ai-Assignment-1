# Project Status

**Current phase:** A1 implementation in progress; B3, C3, reports, final QA, and submission remain.
**Last checked:** 2026-11-30 (Asia/Karachi)

## Completed
- Read `AGENTS.md` and both supplied PDFs. Copied the PDFs into the required `docs/` paths.
- Confirmed selected tasks A1, B3, and C3 and extracted their exact requirements.
- Created the task folders, dataset download instructions, root README, requirements, `.gitignore`, and AI disclosure.
- GitHub repository URL supplied: https://github.com/ifrahsiddiqui310/Ai-Assignment-1.git (username inferred as `ifrahsiddiqui310`).
- Student details received: Ifrah, roll number 70175879, GitHub username `ifrahsiddiqui310`, Git author name `Ifrah`, commit email `70175879@student.uol.edu.pk`, and repository URL https://github.com/ifrahsiddiqui310/Ai-Assignment-1.git. Section B.
- Implemented and successfully executed `A1_Breast_Cancer/a1_analysis.py` using scikit-learn's bundled dataset. Saved the captured execution output in `A1_Breast_Cancer/A1_notebook.ipynb` and generated six SVG figures.
- Drafted editable A1 LaTeX report source with actual run values in `A1_Breast_Cancer/report/source/70175879_A1_Report.tex`.

## A1 executed result snapshot
- Dataset: 569 samples, 30 numerical features; 357 benign / 212 malignant; 0 null cells and 0 duplicate rows.
- Stratified split: 455 train / 114 test; seed 42. Best mean 5-fold training CV malignant F1: RBF SVM, 0.9674 +/- 0.0114 (C=10, gamma=scale).
- Default RBF SVM test metrics: accuracy 0.9737, malignant precision 1.0000, recall 0.9286, F1 0.9630, ROC-AUC 0.9927.
- Threshold selected on training out-of-fold scores: -1.1306, OOF recall 0.9941. On the untouched test set recall was 0.9762, precision 0.7455, accuracy 0.8684, F1 0.8454. False negatives changed 3 to 1; false positives 0 to 14; precision fell by 25.45 percentage points.
- Logistic CV F1 with all features was 0.9640 +/- 0.0207; after greedy |r|>0.95 pruning (24 features retained) it was 0.9603 +/- 0.0257.
- Full metrics and hyperparameters are in the notebook output. Do not treat this snapshot as user-reviewed final report content until the student checks it.

## Remaining requirements and blockers
- **A1:** the analysis script ran, but the notebook was not executed by a Jupyter kernel; report source is not compiled into a PDF. Student review is outstanding.
- **B3/C3:** no implementation or experiments yet. B3 Kaggle data is absent. C3 images, PyTorch/Torchvision, and GPU runtime are absent.
- Environment has Python 3.14.7, NumPy, pandas, SciPy, scikit-learn and joblib. Course requests Python 3.11. Jupyter, plotting libraries, PyTorch/Torchvision, Kaggle CLI, LaTeX and Git/GitHub CLI were not available in the inspected environment.
- Git was installed and initialized locally. The supplied remote is configured and confirmed empty (`main` has no refs); GitHub API reports the repository is currently public. One local commit exists on `main` and is not pushed. Browser sign-in was attempted, but `gh auth status` still reports no authenticated account.
- Student name, roll number, and section B are known and are reflected in the report metadata.

## Last successful validation
- A1 script exited successfully; JSON notebook structure parses; one executed output cell is saved; six figure files exist.
- PDF requirements were extracted and reviewed. No B3/C3 model results, report PDFs, final tag, or public visibility change are claimed complete.

## Next steps
1. Complete GitHub browser sign-in. Preferred Git author name is Ifrah.
2. Enable Python 3.11/Jupyter and report-generation tools; execute and review A1 notebook and compile its report.
3. Provide the B3 dataset through Kaggle/local input and complete B3 experiments.
4. Run C3 in Colab/Kaggle with Flickr8k and a GPU; save notebook outputs/figures and build its report.
5. Complete browser authentication, switch the in-progress repository to private per assignment instructions, then commit and push reviewed milestones.

