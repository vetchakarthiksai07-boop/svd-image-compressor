import numpy as np
from PIL import Image


# Step 1: open image as RGB (handles grayscale/transparent), resize longest side to 500 px
def load_image(file):
    # Open the file and convert grayscale or RGBA images to 3-channel RGB
    img = Image.open(file).convert("RGB")
    # Read the original width and height of the image
    width, height = img.size
    # Scale the image so its longest side becomes 500 pixels
    scale = 500 / max(width, height)
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    # Resize and convert the image into a NumPy array of numbers
    img = img.resize(new_size)
    return np.array(img)


# Step 2: split an image array into R, G, B matrices (an image is a matrix)
def split_channels(img):
    # If a 2D grayscale array is passed, reuse it for all 3 color channels
    if img.ndim == 2:
        gray = img.astype(float)
        return gray, gray, gray
    # Take only the first 3 layers so RGBA transparent arrays also work
    R = img[:, :, 0].astype(float)
    G = img[:, :, 1].astype(float)
    B = img[:, :, 2].astype(float)
    return R, G, B


# Step 3: factor matrix A into U, S, and Vt (computation of SVD)
def compute_svd(A):
    # Compute the thin SVD so shapes match rank-k multiplication cleanly
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    # Return U (left vectors), S (singular values), and Vt (right vectors)
    return U, S, Vt


# Step 4: keep only top k values to approximate A (dimensionality reduction)
def rank_k_approx(U, S, Vt, k):
    # Silently limit k so it stays between 1 and the maximum valid rank
    k = max(1, min(int(k), len(S)))
    # Multiply the first k columns of U, top k singular values, and k rows of Vt
    A_k = U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]
    return A_k


# Step 5: apply SVD and rank-k approximation to R, G, and B channels
def compress_image(R, G, B, k):
    # Silently limit k so it never exceeds min(m, n)
    k = max(1, min(int(k), min(R.shape)))
    # Compute SVD for each color matrix (computation of SVD)
    U_r, S_r, Vt_r = compute_svd(R)
    U_g, S_g, Vt_g = compute_svd(G)
    U_b, S_b, Vt_b = compute_svd(B)
    # Rebuild each channel using only k singular values (dimensionality reduction)
    R_k = rank_k_approx(U_r, S_r, Vt_r, k)
    G_k = rank_k_approx(U_g, S_g, Vt_g, k)
    B_k = rank_k_approx(U_b, S_b, Vt_b, k)
    # Join the 3 matrices into an RGB image and clip values to 0-255
    img_k = np.stack([R_k, G_k, B_k], axis=2)
    return np.clip(img_k, 0, 255).astype(np.uint8)


# Step 6: calculate percentage of numbers saved (data compression)
def storage_saved(m, n, k):
    # Silently limit k so it never exceeds min(m, n)
    k = max(1, min(int(k), min(m, n)))
    # Full matrix of size m x n stores m * n numbers
    original = m * n
    # Rank-k SVD stores U (m*k), S (k), and Vt (k*n)
    compressed = k * (m + n + 1)
    # Compute how much storage is saved as a percentage
    return ((original - compressed) / original) * 100


# Step 7: measure compressed image quality with PSNR (error analysis)
def calculate_psnr(original, compressed):
    # Convert both images to float and find pixel-by-pixel differences
    diff = original.astype(float) - compressed.astype(float)
    # Compute the mean squared error (average squared difference)
    mse = np.mean(diff ** 2)
    # If there is no error at all, PSNR is infinite
    if mse == 0:
        return float("inf")
    # Convert MSE into PSNR decibels using max pixel value 255
    return 20 * np.log10(255.0 / np.sqrt(mse))


# Step 8: rebuild A from U, S, Vt to prove A = U S Vt (reconstruction check)
def verify_svd(A, U, S, Vt):
    # Multiply the SVD factors back together to rebuild matrix A
    rebuilt = U @ np.diag(S) @ Vt
    # Check if the rebuilt matrix matches A within rounding error
    matches = np.allclose(A, rebuilt)
    # Print the result clearly so it can be checked in the terminal
    print("Does U @ diag(S) @ Vt match A?", matches)
    return matches


# Step 9: link singular values to eigenvalues of A^T A (Module 6 link)
def singular_value_check(A, S):
    # Find eigenvalues of A^T A, keep real parts, and sort largest first
    eigs = np.sort(np.real(np.linalg.eigvals(A.T @ A)))[::-1]
    # Replace tiny negative rounding values with 0 before square root
    sqrt_eigs = np.sqrt(np.maximum(eigs[:len(S)], 0))
    # Compare against singular values S and print the results
    matches = np.allclose(S, sqrt_eigs)
    print("Singular values S:", np.round(S, 4))
    print("Sqrt eigenvalues of A^T A:", np.round(sqrt_eigs, 4))
    print("Do they match?", matches)
    return matches


# Step 10: compute % of total matrix energy kept by top k singular values
def energy_retained(S, k):
    # Silently limit k so it stays between 1 and len(S)
    k = max(1, min(int(k), len(S)))
    # Total energy is the sum of squared singular values (Frobenius norm squared)
    total = np.sum(S ** 2)
    if total == 0:
        return 100.0
    # Return percentage of energy captured by the first k values
    return float((np.sum(S[:k] ** 2) / total) * 100)


# Step 11: find smallest k that retains at least target % of energy
def suggest_k(S, target):
    # Handle zero matrix edge case safely
    total = np.sum(S ** 2)
    if total == 0:
        return 1
    # Find cumulative energy percentage for every k from 1 to len(S)
    cum_energy = (np.cumsum(S ** 2) / total) * 100
    # Pick the first k where cumulative energy reaches target %
    matches = np.where(cum_energy >= target)[0]
    if len(matches) == 0:
        return len(S)
    return int(matches[0]) + 1
