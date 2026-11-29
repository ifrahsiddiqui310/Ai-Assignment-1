# C3 data ? Flickr8k

The supplied local data consists of `captions.txt` and `Data.zip` from [Kaggle Flickr8k](https://www.kaggle.com/datasets/adityajn105/flickr8k). The archive currently validates and contains 8,091 unique JPEG images; the caption file contains 40,455 rows (five per image). These raw files are ignored by Git.

For Colab, upload both files to `/content/` or mount Drive and update `DATA_DIR` in `C3_notebook.ipynb`. Select a CUDA GPU runtime before running feature extraction/training. The notebook extracts the archive to a local cache, makes a seeded 6,000 / 1,000 / 1,091 image-level split, and caches frozen ResNet-50 features. Do not commit extracted images, feature caches, or model weights.
