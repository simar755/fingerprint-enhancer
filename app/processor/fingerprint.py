import cv2
import numpy as np
from skimage.filters import frangi


# =========================================================
# NORMALIZATION
# =========================================================
def normalize_image(img):
    img = img.astype(np.float32)
    mn, mx = img.min(), img.max()
    if mx > mn:
        img = (img - mn) * 255.0 / (mx - mn)
    return img.astype(np.uint8)


# =========================================================
# ROI EXTRACTION
# =========================================================
def extract_roi(img):
    blur = cv2.GaussianBlur(img, (21, 21), 0)

    mask = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        51, 2
    )

    kernel = np.ones((9, 9), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = np.where(labels == largest, 255, 0).astype(np.uint8)

    return mask


# =========================================================
# FRANGI (RIDGE GUIDE ONLY)
# =========================================================
def frangi_enhance(img):
    img_f = img.astype(np.float32) / 255.0

    vessels = frangi(
        img_f,
        scale_range=(1, 3),
        scale_step=1,
        black_ridges=True
    )

    vessels = cv2.normalize(vessels, None, 0, 1, cv2.NORM_MINMAX)

    # 🔑 EXACT BLEND (DO NOT CHANGE)
    blended = (0.65 * img_f) + (0.35 * (1 - vessels))

    blended = cv2.normalize(blended, None, 0, 255, cv2.NORM_MINMAX)
    return blended.astype(np.uint8)


# =========================================================
# TONE LIFT (SCANNER LOOK)
# =========================================================
def tone_lift(img):
    img = img.astype(np.float32) / 255.0

    # 🔑 EXACT GAMMA
    img = img ** 0.68

    img = img * 255.0

    # 🔑 EXACT WHITE STRETCH
    p3, p97 = np.percentile(img, (3, 97))
    img = np.clip((img - p3) * 255.0 / (p97 - p3 + 1e-6), 0, 255)

    return img.astype(np.uint8)


# =========================================================
# MAIN PIPELINE
# =========================================================
def enhance_fingerprint(img):
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    norm = normalize_image(img)
    mask = extract_roi(norm)

    enhanced = frangi_enhance(norm)
    enhanced = tone_lift(enhanced)

    # Mild smoothing (do not increase)
    enhanced = cv2.GaussianBlur(enhanced, (3, 3), 0)

    # White background
    output = np.full_like(enhanced, 255)
    output[mask > 0] = enhanced[mask > 0]

    return output
