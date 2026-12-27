# SVD Image Compressor

A beginner-friendly Streamlit web app built strictly around **Linear Algebra Essentials — Module 10: Singular Value Decomposition and Applications**.

It opens immediately with a built-in sample image (and lets you upload any JPG/PNG, including grayscale or transparent images) and compresses it by keeping only the top `k` singular values of each color matrix (`R`, `G`, `B`).

## Module 10 Topics Covered

| Syllabus Topic | Where It Appears in This Project |
|---|---|
| Need for SVD | Works on any rectangular `m × n` image matrix; explained in Formula & Syllabus Guide |
| Definition and properties | `A = U S Vᵀ`, orthogonal `U` and `Vᵀ` (`check_orthogonality`), sorted non-negative `σᵢ` |
| Computation of SVD | `compute_svd(A)` using `np.linalg.svd(A, full_matrices=False)` |
| Relationship between SVD and matrices | `split_channels`, live shape strip `A = U S Vᵀ`, `verify_svd` reconstruction check |
| Dimensionality reduction | `rank_k_approx`, `energy_retained`, `suggest_k` (90% / 95% / 99% buttons) |
| Image compression | `compress_image`, `storage_saved`, `calculate_psnr`, error heatmap, PNG download |
| Implementation using NumPy | All matrix operations implemented cleanly in `svd_utils.py` with NumPy |

## Project Files

- `svd_utils.py` — all 11 Module 10 math functions (no Streamlit code)
- `app.py` — the Streamlit user interface (centered white & blue theme)
- `requirements.txt` — required Python packages
- `README.md` — setup steps and function explanations

## Setup Steps

1. Install Python (3.9 or newer).
2. Open a terminal inside this project folder.
3. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```
4. Start the web app:
   ```bash
   python -m streamlit run app.py
   ```
5. Use the built-in sample images or upload your own JPG/PNG, click **90% / 95% / 99%** or drag the `k` slider, and explore the **3×3 Matrix Lab** expander below the results.

## Functions in `svd_utils.py`

1. **`load_image(file)`** — Opens the uploaded image, converts grayscale or transparent images to RGB, resizes so the longest side is 500 px, and returns a NumPy array.
2. **`split_channels(img)`** — Splits the image array into three 2D float matrices: `R`, `G`, and `B` (also handles 2D grayscale and 4-channel RGBA arrays).
3. **`compute_svd(A)`** — Uses `np.linalg.svd(A, full_matrices=False)` to factor a matrix `A` into `U`, `S`, and `Vt`.
4. **`rank_k_approx(U, S, Vt, k)`** — Limits `k` silently to `min(m, n)` and rebuilds `A_k = U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]`.
5. **`compress_image(R, G, B, k)`** — Runs `compute_svd` and `rank_k_approx` on all three channels, stacks them into an RGB image, and clips pixel values to `0–255`.
6. **`storage_saved(m, n, k)`** — Compares `m * n` (original numbers) to `k * (m + n + 1)` (compressed numbers) and returns the percentage saved.
7. **`calculate_psnr(original, compressed)`** — Computes Mean Squared Error (MSE) and converts it to PSNR in decibels to measure image quality.
8. **`verify_svd(A, U, S, Vt)`** — Multiplies `U @ np.diag(S) @ Vt` back together and checks with `np.allclose` whether it matches `A`.
9. **`check_orthogonality(U, Vt)`** — Verifies the SVD orthogonality property: `UᵀU = I` and `VᵀV = I`.
10. **`energy_retained(S, k)`** — Computes `sum(S[:k]**2) / sum(S**2) * 100`, the percentage of matrix energy kept by the top `k` singular values.
11. **`suggest_k(S, target)`** — Finds the smallest `k` that retains at least `target`% of total energy (used by the 90%, 95%, and 99% preset buttons).

## How to Verify the Math on a 3×3 Matrix

```bash
python -c "import numpy as np; from svd_utils import compute_svd, verify_svd, check_orthogonality; A = np.array([[3, 1, 1], [-1, 3, 1], [1, 2, 4]], dtype=float); U, S, Vt = compute_svd(A); verify_svd(A, U, S, Vt); check_orthogonality(U, Vt)"
```
