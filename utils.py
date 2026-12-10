import os
import re
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern, hog


def read_image_unicode(filepath, flags=cv2.IMREAD_COLOR):
    """Windows'ta Türkçe karakter içeren dosya yollarında OpenCV hatasını önler."""
    data = np.fromfile(filepath, dtype=np.uint8)
    return cv2.imdecode(data, flags)


def write_image_unicode(filepath, image):
    """Windows'ta Türkçe karakter içeren yollara görsel kaydeder."""
    ext = os.path.splitext(filepath)[1] or ".jpg"
    success, encoded = cv2.imencode(ext, image)
    if success:
        encoded.tofile(filepath)


def find_image_mask_pairs(dataset_dir):
    """
    Veri setindeki ham görselleri ve maskeleri otomatik eşleştirir.
    Aynı görsele ait hem çatlak (_CRACK) hem çukur (_POTHOLE) maskesi varsa birleştirir.
    """
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    grouped = {}

    for root, _, files in os.walk(dataset_dir):
        if ".git" in root:
            continue
        folder_lower = os.path.basename(root).lower()

        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext not in valid_exts:
                continue

            full_path = os.path.join(root, fname)
            stem_lower = os.path.splitext(fname)[0].lower()

            # Temel ID'yi çıkar (ör: 10023_raw -> 10023)
            base_id = re.sub(
                r"(_raw|_mask|_crack|_pothole|_gt|_label|-raw|-mask|-gt)$",
                "",
                stem_lower,
            )

            if base_id not in grouped:
                grouped[base_id] = {"raw": None, "masks": []}

            is_mask = any(
                tag in stem_lower or tag in folder_lower
                for tag in ["mask", "crack", "pothole", "groundtruth", "_gt", "label"]
            )

            if is_mask:
                grouped[base_id]["masks"].append(full_path)
            else:
                grouped[base_id]["raw"] = full_path

    pairs = []
    for base_id, item in sorted(grouped.items()):
        if item["raw"] is not None and len(item["masks"]) > 0:
            pairs.append((item["raw"], item["masks"]))

    return pairs


def load_combined_mask(mask_paths, target_size):
    """Bir görsele ait tüm hasar maskelerini okuyup tek bir binary maskede birleştirir."""
    combined = None
    for mpath in mask_paths:
        m = read_image_unicode(mpath, cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        m = cv2.resize(m, target_size, interpolation=cv2.INTER_NEAREST)
        _, m_bin = cv2.threshold(m, 127, 255, cv2.THRESH_BINARY)
        if combined is None:
            combined = m_bin
        else:
            combined = cv2.bitwise_or(combined, m_bin)
    return combined


def preprocess_patch(gray_patch):
    """
    Gölge/güneş farklarını normalize eder (CLAHE) ve asfalt kumlanmasını
    bastırarak çatlak/çukur sınırlarını belirginleştirir.
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray_patch)
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)
    return blurred


def extract_patch_features(bgr_patch):
    """
    64x64 boyutundaki bir yol karesinden toplam 369 adet sayısal özellik çıkarır:
    1. Parlaklık & Renk İstatistikleri (6)
    2. Canny & Sobel Kenar Yoğunluğu (3)
    3. GLCM Doku Özellikleri (10)
    4. LBP Yerel İkili Örüntü Histogramı (26)
    5. HOG Yönelimli Gradyan Histogramı (324)
    """
    gray = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2HSV)
    proc_gray = preprocess_patch(gray)

    features = []

    # 1. İstatistiksel Özellikler (Çukurlar gölgeli ve koyudur)
    mean_val = float(np.mean(proc_gray))
    std_val = float(np.std(proc_gray)) + 1e-7
    p10_val = float(np.percentile(proc_gray, 10))
    skew_val = float(np.mean(((proc_gray - mean_val) / std_val) ** 3))
    sat_std = float(np.std(hsv[:, :, 1]))
    val_std = float(np.std(hsv[:, :, 2]))
    features.extend([mean_val, std_val, p10_val, skew_val, sat_std, val_std])

    # 2. Kenar ve Gradyan Yoğunluğu (Çatlaklar keskin kenar üretir)
    edges = cv2.Canny(proc_gray, 50, 150)
    edge_ratio = float(np.count_nonzero(edges)) / edges.size
    sobelx = cv2.Sobel(proc_gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(proc_gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.hypot(sobelx, sobely)
    features.extend([edge_ratio, float(np.mean(grad_mag)), float(np.std(grad_mag))])

    # 3. GLCM (Gray-Level Co-occurrence Matrix) - Doku pürüzlülüğü
    quantized = (proc_gray // 8).astype(np.uint8)  # 0-31 aralığına indirge
    glcm = graycomatrix(
        quantized,
        distances=[1, 3],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )
    for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]:
        vals = graycoprops(glcm, prop)  # shape: (2 distances, 4 angles)
        features.extend(np.mean(vals, axis=1).tolist())

    # 4. LBP (Local Binary Patterns) - Mikro yüzey dokusu
    lbp = local_binary_pattern(proc_gray, P=24, R=3, method="uniform")
    n_bins = 26
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    features.extend(lbp_hist.tolist())

    # 5. HOG (Histogram of Oriented Gradients) - Çizgisel çatlak yönelimleri
    hog_vec = hog(
        proc_gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    features.extend(hog_vec.tolist())

    return np.array(features, dtype=np.float32)