import os
import time
import joblib
import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    auc,
    roc_curve,
    precision_recall_curve,
    classification_report,
    confusion_matrix,
)

import config
from utils import read_image_unicode, write_image_unicode, load_combined_mask

PLOTS_DIR = os.path.join(config.ARTIFACTS_DIR, "plots")
FP_DIR = os.path.join(config.ARTIFACTS_DIR, "false_positives")
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(FP_DIR, exist_ok=True)


def calibrate_prior_probs(probs_balanced, pi_train=0.5, pi_real=0.04):
    """1:1 dengeli eğitim olasılıklarını gerçek yol hasarı dağılımına kalibre eder."""
    eps = 1e-7
    p = np.clip(probs_balanced, eps, 1 - eps)
    num = p * (pi_real / pi_train)
    den = num + (1 - p) * ((1 - pi_real) / (1 - pi_train))
    return num / den


def get_real_world_weights(y, pi_real):
    return np.where(y == 1, 1.0, (1.0 - pi_real) / pi_real)


def find_optimal_threshold(y_true, y_prob_calibrated, pi_real):
    """CV doğrulama tahminlerinden gerçek sınıf dağılımına göre F1'i maksimize eden eşiği bulur."""
    weights = get_real_world_weights(y_true, pi_real)
    precisions, recalls, thresholds = precision_recall_curve(
        y_true, y_prob_calibrated, sample_weight=weights
    )
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-8)
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def compute_pr_metrics(y_true, y_prob, sample_weight=None):
    """PR-AUC (trapezoidal) ve Average Precision (AP) değerlerini birlikte döndürür."""
    prec, rec, _ = precision_recall_curve(y_true, y_prob, sample_weight=sample_weight)
    pr_auc_val = float(auc(rec, prec))
    ap_val = float(average_precision_score(y_true, y_prob, sample_weight=sample_weight))
    return pr_auc_val, ap_val, prec, rec


def run_grouped_cv(models, X_train, y_train, groups_train, pi_real, use_pca=True):
    """
    Her fold içinde sızıntısız StandardScaler (+ isteğe bağlı PCA) ile 5-Fold StratifiedGroupKFold
    çalıştırır; her model için Mean ± Std ve Out-of-Fold sonuçlarını döndürür.
    """
    sgkf = StratifiedGroupKFold(n_splits=5)
    summary_rows = []
    oof_store = {}

    mode_label = f"PCA Sonrası (Varyans %{config.PCA_VARIANCE_RATIO*100:.0f})" if use_pca else "PCA Öncesi (Ham 369 Özellik)"
    print(f"\n--- 5-FOLD STRATIFIED GROUP CV [{mode_label}] ---")

    for name, template_model in models.items():
        t0 = time.time()
        oof_probs_bal = np.zeros(len(y_train), dtype=np.float64)
        fold_indices = []

        for train_idx, val_idx in sgkf.split(X_train, y_train, groups=groups_train):
            assert len(np.intersect1d(groups_train[train_idx], groups_train[val_idx])) == 0
            fold_indices.append((train_idx, val_idx))

            fold_scaler = StandardScaler()
            X_tr = fold_scaler.fit_transform(X_train[train_idx])
            X_val = fold_scaler.transform(X_train[val_idx])

            if use_pca:
                fold_pca = PCA(n_components=config.PCA_VARIANCE_RATIO, random_state=config.RANDOM_STATE)
                X_tr = fold_pca.fit_transform(X_tr)
                X_val = fold_pca.transform(X_val)

            fold_model = clone(template_model)
            fold_model.fit(X_tr, y_train[train_idx])
            oof_probs_bal[val_idx] = fold_model.predict_proba(X_val)[:, 1]

        elapsed = time.time() - t0
        oof_probs_cal = calibrate_prior_probs(oof_probs_bal, pi_train=0.5, pi_real=pi_real)
        opt_thresh = find_optimal_threshold(y_train, oof_probs_cal, pi_real=pi_real)

        # Her fold için ayrı metrik hesapla (Mean ± Std için)
        fold_metrics = {m: [] for m in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC", "AP"]}

        for train_idx, val_idx in fold_indices:
            # Sızıntısız eşik: sadece diğer 4 fold'un OOF tahminlerinden seçilir
            fold_thresh = find_optimal_threshold(y_train[train_idx], oof_probs_cal[train_idx], pi_real=pi_real)
            y_val = y_train[val_idx]
            p_val = oof_probs_cal[val_idx]
            pred_val = (p_val >= fold_thresh).astype(int)
            w_val = get_real_world_weights(y_val, pi_real)

            pr_auc_f, ap_f, _, _ = compute_pr_metrics(y_val, p_val, sample_weight=w_val)

            fold_metrics["Accuracy"].append(accuracy_score(y_val, pred_val, sample_weight=w_val))
            fold_metrics["Precision"].append(precision_score(y_val, pred_val, sample_weight=w_val, zero_division=0))
            fold_metrics["Recall"].append(recall_score(y_val, pred_val, sample_weight=w_val, zero_division=0))
            fold_metrics["F1"].append(f1_score(y_val, pred_val, sample_weight=w_val, zero_division=0))
            fold_metrics["ROC_AUC"].append(roc_auc_score(y_val, p_val))
            fold_metrics["PR_AUC"].append(pr_auc_f)
            fold_metrics["AP"].append(ap_f)

        row = {
            "Model": name,
            "Mode": "With_PCA" if use_pca else "No_PCA",
            "CV_Threshold": round(opt_thresh, 4),
            "Train_Time_Sec": round(elapsed, 2),
        }
        for k, vals in fold_metrics.items():
            row[f"{k}_Mean"] = round(float(np.mean(vals)), 4)
            row[f"{k}_Std"] = round(float(np.std(vals)), 4)
            row[f"{k}_Mean_Std"] = f"{np.mean(vals):.4f} ± {np.std(vals):.4f}"

        summary_rows.append(row)
        oof_store[name] = {
            "oof_probs_cal": oof_probs_cal,
            "opt_thresh": opt_thresh,
            "cv_f1_mean": row["F1_Mean"],
        }

    df_summary = pd.DataFrame(summary_rows)
    disp_cols = [
        "Model",
        "CV_Threshold",
        "Accuracy_Mean_Std",
        "Precision_Mean_Std",
        "Recall_Mean_Std",
        "F1_Mean_Std",
        "ROC_AUC_Mean_Std",
        "PR_AUC_Mean_Std",
        "AP_Mean_Std",
        "Train_Time_Sec",
    ]
    print(df_summary[disp_cols].to_string(index=False))
    return df_summary, oof_store


# --- GRAFİK FONKSİYONLARI ---

def plot_pca_variance(pca):
    cum_var = np.cumsum(pca.explained_variance_ratio_) * 100
    n_comp = len(cum_var)

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, n_comp + 1), cum_var, color="#1f77b4", linewidth=2.2)
    plt.axhline(
        y=config.PCA_VARIANCE_RATIO * 100,
        color="#d62728",
        linestyle="--",
        label=f"Hedef Varyans (%{config.PCA_VARIANCE_RATIO*100:.0f}) -> {n_comp} Bileşen",
    )
    plt.title("KL Dönüşümü (PCA) - Kümülatif Açıklanan Varyans", fontsize=12, fontweight="bold")
    plt.xlabel("Temel Bileşen Sayısı")
    plt.ylabel("Açıklanan Varyans (%)")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "1_pca_variance.png"), dpi=300)
    plt.close()


def plot_roc_and_pr_curves(test_curves_data, baseline_pos_rate):
    # 1. ROC Curves
    plt.figure(figsize=(7.5, 6))
    for item in test_curves_data:
        plt.plot(item["fpr"], item["tpr"], linewidth=2, label=f"{item['name']} (AUC = {item['roc_auc']:.4f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Rastgele Tahmin (AUC = 0.50)")
    plt.title("Bağımsız %20 Test Seti - ROC Eğrileri", fontsize=12, fontweight="bold")
    plt.xlabel("False Positive Rate (Yanlış Alarm Oranı)")
    plt.ylabel("True Positive Rate (Hasar Yakalama Oranı)")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "2_test_roc_curves.png"), dpi=300)
    plt.close()

    # 2. Precision-Recall Curves (Dengesiz veri seti için kritik)
    plt.figure(figsize=(7.5, 6))
    for item in test_curves_data:
        plt.plot(
            item["pr_rec"],
            item["pr_prec"],
            linewidth=2,
            label=f"{item['name']} (PR-AUC={item['pr_auc']:.4f} | AP={item['ap']:.4f})",
        )
    plt.axhline(
        y=baseline_pos_rate,
        color="gray",
        linestyle="--",
        label=f"Rastgele Baseline (Pozitif Oran = {baseline_pos_rate:.4f})",
    )
    plt.title("Bağımsız %20 Test Seti - Precision-Recall Eğrileri", fontsize=12, fontweight="bold")
    plt.xlabel("Recall (Duyarlılık / Hasar Yakalama Oranı)")
    plt.ylabel("Precision (Kesinlik)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.grid(True, alpha=0.3)
    plt.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "3_test_pr_curves.png"), dpi=300)
    plt.close()


def plot_f1_threshold_curve(y_true, y_prob, selected_thresh, model_name):
    """5. ÇIKTI: Eşik değerine göre F1, Precision ve Recall değişim eğrisi."""
    thresholds = np.linspace(0.01, 0.95, 190)
    f1s, precs, recs = [], [], []

    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        f1s.append(f1_score(y_true, preds, zero_division=0))
        precs.append(precision_score(y_true, preds, zero_division=0))
        recs.append(recall_score(y_true, preds, zero_division=0))

    plt.figure(figsize=(8.5, 5.2))
    plt.plot(thresholds, f1s, label="F1-Score", color="#1f77b4", linewidth=2.4)
    plt.plot(thresholds, precs, label="Precision (Kesinlik)", color="#2ca02c", linestyle="--", linewidth=1.8)
    plt.plot(thresholds, recs, label="Recall (Duyarlılık)", color="#ff7f0e", linestyle="-.", linewidth=1.8)
    plt.axvline(
        x=selected_thresh,
        color="#d62728",
        linestyle=":",
        linewidth=2,
        label=f"CV Seçili Karar Eşiği ({selected_thresh:.3f})",
    )
    plt.title(f"F1 - Threshold Eğrisi ({model_name} - Bağımsız Test Seti)", fontsize=12, fontweight="bold")
    plt.xlabel("Karar Eşiği (Decision Threshold)")
    plt.ylabel("Skor (0 - 1)")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "4_f1_threshold_curve.png"), dpi=300)
    plt.close()


def plot_real_confusion_matrices(best_name, best_cm, all_cms):
    """3. ÇIKTI: Gerçek Confusion Matrix (Hem en iyi model hem 4 modelin ızgarası)."""
    # Tekli detaylı Confusion Matrix (Sayı + Satır Yüzdesi)
    row_sums = best_cm.sum(axis=1, keepdims=True)
    annot_matrix = np.empty(best_cm.shape, dtype=object)
    for i in range(2):
        for j in range(2):
            pct = (best_cm[i, j] / row_sums[i, 0]) * 100
            annot_matrix[i, j] = f"{best_cm[i, j]}\n(%{pct:.1f})"

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        best_cm,
        annot=annot_matrix,
        fmt="",
        cmap="Blues",
        cbar=True,
        xticklabels=["Tahmin: Sağlam (0)", "Tahmin: Hasarlı (1)"],
        yticklabels=["Gerçek: Sağlam (0)", "Gerçek: Hasarlı (1)"],
        annot_kws={"size": 12, "weight": "bold"},
    )
    plt.title(f"Gerçek Test Confusion Matrix - {best_name}\n(Toplam {best_cm.sum()} Bağımsız Test Karesi)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "5a_best_model_real_cm.png"), dpi=300)
    plt.close()

    # 4 Modelin Karşılaştırmalı Gerçek Confusion Matrix Izgarası
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.5))
    axes = axes.ravel()
    for idx, (name, cm) in enumerate(all_cms):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=axes[idx],
            xticklabels=["Sağlam (0)", "Hasarlı (1)"],
            yticklabels=["Sağlam (0)", "Hasarlı (1)"],
            annot_kws={"size": 12, "weight": "bold"},
        )
        axes[idx].set_title(name, fontsize=11, fontweight="bold")
        axes[idx].set_xlabel("Tahmin Edilen")
        axes[idx].set_ylabel("Gerçek Sınıf")

    plt.suptitle("Tüm Modellerin Gerçek Test Confusion Matrix Karşılaştırması", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "5b_all_models_real_cm.png"), dpi=300)
    plt.close()


def plot_pca_ablation(df_nopca, df_pca):
    """6. ÇIKTI: PCA Öncesi ve Sonrası CV F1 ve PR-AUC kıyaslama grafiği."""
    comp = pd.DataFrame({
        "Model": df_pca["Model"],
        "F1 (PCA Öncesi - 369 Özellik)": df_nopca["F1_Mean"],
        "F1 (PCA Sonrası - 130 Bileşen)": df_pca["F1_Mean"],
        "PR-AUC (PCA Öncesi)": df_nopca["PR_AUC_Mean"],
        "PR-AUC (PCA Sonrası)": df_pca["PR_AUC_Mean"],
    })
    df_melted = comp.melt(id_vars="Model", var_name="Durum", value_name="Skor")

    plt.figure(figsize=(10.5, 5.5))
    ax = sns.barplot(data=df_melted, x="Model", y="Skor", hue="Durum", palette="Set2")
    plt.title("KL Dönüşümü (PCA) Etkisi: PCA Öncesi vs. PCA Sonrası (5-Fold CV)", fontsize=12, fontweight="bold")
    plt.ylim(0, 1.05)
    plt.ylabel("CV Ortalama Skor")
    plt.xlabel("")
    plt.grid(axis="y", alpha=0.3)
    plt.legend(loc="upper right", fontsize=8.5)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7.5, padding=2)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "6_pca_vs_nopca.png"), dpi=300)
    plt.close()


def save_false_positive_samples(y_test, test_preds, test_probs, max_samples=16):
    """
    7. ÇIKTI: En yüksek olasılıkla yanlış pozitif (sağlam olduğu halde hasarlı)
    tahmin edilen yol karelerini ve tam görüntü üzerindeki konumlarını kaydeder.
    """
    meta_path = os.path.join(config.ARTIFACTS_DIR, "test_meta.csv")
    if not os.path.exists(meta_path):
        print("[UYARI] test_meta.csv bulunamadı; önce 1_extract_features.py çalıştırın.")
        return

    df_meta = pd.read_csv(meta_path)
    fp_indices = np.where((y_test == 0) & (test_preds == 1))[0]
    print(f"\nToplam Yanlış Pozitif (False Positive) Kare Sayısı: {len(fp_indices)}")

    if len(fp_indices) == 0:
        return

    # En yüksek tahmin olasılıklı FP'leri sırala
    sorted_fp = fp_indices[np.argsort(-test_probs[fp_indices])][:max_samples]
    w, h = config.IMG_SIZE
    p = config.PATCH_SIZE

    grid_items = []
    fp_records = []

    for rank, idx in enumerate(sorted_fp, start=1):
        row = df_meta.iloc[idx]
        raw_path = row["raw_path"]
        mask_paths = str(row["mask_paths"]).split("|")
        x, y = int(row["x"]), int(row["y"])
        prob = float(test_probs[idx])

        img = read_image_unicode(raw_path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        img_resized = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        mask_resized = load_combined_mask(mask_paths, (w, h))

        patch_crop = img_resized[y : y + p, x : x + p].copy()
        mask_crop = mask_resized[y : y + p, x : x + p].copy() if mask_resized is not None else np.zeros((p, p), dtype=np.uint8)

        # Tam görsel üzerinde FP karesini sarı-kırmızı çerçeveyle işaretle
        context_img = img_resized.copy()
        cv2.rectangle(context_img, (x, y), (x + p, y + p), (0, 215, 255), 3)

        fname_base = f"fp_{rank:02d}_prob{prob*100:.0f}_{os.path.splitext(os.path.basename(raw_path))[0]}_x{x}_y{y}"
        write_image_unicode(os.path.join(FP_DIR, f"{fname_base}_patch.jpg"), patch_crop)
        write_image_unicode(os.path.join(FP_DIR, f"{fname_base}_context.jpg"), context_img)

        fp_records.append({
            "rank": rank,
            "file": os.path.basename(raw_path),
            "x": x,
            "y": y,
            "predicted_damage_prob": round(prob, 4),
            "true_damage_pixel_ratio": row["damage_ratio"],
        })

        if len(grid_items) < 8:
            grid_items.append((context_img, patch_crop, mask_crop, prob, os.path.basename(raw_path)))

    pd.DataFrame(fp_records).to_csv(os.path.join(FP_DIR, "false_positives_list.csv"), index=False)

    # İlk 8 FP örneğini tek bir görsel rapor tablosunda birleştir
    if grid_items:
        n = len(grid_items)
        fig, axes = plt.subplots(n, 3, figsize=(9, 2.5 * n))
        if n == 1:
            axes = np.expand_dims(axes, axis=0)

        for i, (ctx, ptc, msk, pr, bname) in enumerate(grid_items):
            axes[i, 0].imshow(cv2.cvtColor(ctx, cv2.COLOR_BGR2RGB))
            axes[i, 0].set_title(f"Tam Yol Görseli ({bname[:18]}...)", fontsize=8.5)
            axes[i, 0].axis("off")

            axes[i, 1].imshow(cv2.cvtColor(ptc, cv2.COLOR_BGR2RGB))
            axes[i, 1].set_title(f"FP Patch (Tahmin: %{pr*100:.1f} Hasarlı)", fontsize=8.5, color="#b22222")
            axes[i, 1].axis("off")

            axes[i, 2].imshow(msk, cmap="gray", vmin=0, vmax=255)
            axes[i, 2].set_title("Gerçek Maske (Sağlam - 0)", fontsize=8.5)
            axes[i, 2].axis("off")

        plt.suptitle("En Yüksek Olasılıklı Yanlış Pozitif (False Positive) Örnekleri", fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "7_false_positives_analysis.png"), dpi=300)
        plt.close()


def main():
    X_train = np.load(os.path.join(config.ARTIFACTS_DIR, "X_train.npy"))
    y_train = np.load(os.path.join(config.ARTIFACTS_DIR, "y_train.npy"))
    groups_train = np.load(os.path.join(config.ARTIFACTS_DIR, "groups_train.npy"))
    X_test = np.load(os.path.join(config.ARTIFACTS_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(config.ARTIFACTS_DIR, "y_test.npy"))
    pi_real = float(np.load(os.path.join(config.ARTIFACTS_DIR, "train_pos_ratio.npy"))[0])

    base_models = {
        "SVM (RBF)": SVC(
            kernel="rbf",
            C=5.0,
            gamma="scale",
            probability=True,
            random_state=config.RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=18,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.07,
            max_depth=10,
            random_state=config.RANDOM_STATE,
        ),
        "KNN (k=7)": KNeighborsClassifier(
            n_neighbors=7,
            weights="distance",
            metric="euclidean",
            n_jobs=-1,
        ),
    }

    # 1. & 6. ÇIKTI: PCA Öncesi ve PCA Sonrası 5-Fold CV (Mean ± Std)
    df_cv_nopca, _ = run_grouped_cv(base_models, X_train, y_train, groups_train, pi_real, use_pca=False)
    df_cv_pca, oof_pca = run_grouped_cv(base_models, X_train, y_train, groups_train, pi_real, use_pca=True)

    df_cv_nopca.to_csv(os.path.join(PLOTS_DIR, "cv_results_nopca_mean_std.csv"), index=False)
    df_cv_pca.to_csv(os.path.join(PLOTS_DIR, "cv_results_with_pca_mean_std.csv"), index=False)
    plot_pca_ablation(df_cv_nopca, df_cv_pca)

    # CV sonuçlarına göre en iyi modeli ve eşiği seç (Test seti hala kapalı!)
    best_model_name = max(oof_pca.keys(), key=lambda m: oof_pca[m]["cv_f1_mean"])
    best_threshold = oof_pca[best_model_name]["opt_thresh"]
    best_cv_f1 = oof_pca[best_model_name]["cv_f1_mean"]

    print("\n" + "=" * 86)
    print(f"CV SONUÇLARINA GÖRE SEÇİLEN MODEL: {best_model_name} (CV F1 Mean: {best_cv_f1:.4f} | CV Eşik: {best_threshold:.4f})")
    print("=" * 86)

    # Bağımsız %20 Test Seti Üzerinde Final Değerlendirme
    final_scaler = StandardScaler()
    X_train_scaled = final_scaler.fit_transform(X_train)
    X_test_scaled = final_scaler.transform(X_test)

    final_pca = PCA(n_components=config.PCA_VARIANCE_RATIO, random_state=config.RANDOM_STATE)
    X_train_pca = final_pca.fit_transform(X_train_scaled)
    X_test_pca = final_pca.transform(X_test_scaled)
    plot_pca_variance(final_pca)

    test_summary_rows = []
    test_curves_data = []
    all_test_cms = []

    best_final_model = None
    best_test_probs = None
    best_test_preds = None
    best_test_cm = None

    print("\n=== BAĞIMSIZ %20 TEST SETİ SONUÇLARI (TÜM MODELLER) ===")
    print(
        f"{'Model':<22} | {'Eşik':<6} | {'Acc':<7} | {'Prec':<7} | {'Rec':<7} | "
        f"{'F1':<7} | {'ROC-AUC':<7} | {'PR-AUC':<7} | {'AP':<7}"
    )
    print("-" * 96)

    for name, template_model in base_models.items():
        m = clone(template_model)
        m.fit(X_train_pca, y_train)

        t_probs_bal = m.predict_proba(X_test_pca)[:, 1]
        t_probs_cal = calibrate_prior_probs(t_probs_bal, pi_train=0.5, pi_real=pi_real)
        thresh_m = oof_pca[name]["opt_thresh"]
        t_preds = (t_probs_cal >= thresh_m).astype(int)

        acc = accuracy_score(y_test, t_preds)
        prec = precision_score(y_test, t_preds, zero_division=0)
        rec = recall_score(y_test, t_preds, zero_division=0)
        f1 = f1_score(y_test, t_preds, zero_division=0)
        roc_val = roc_auc_score(y_test, t_probs_cal)
        pr_auc_val, ap_val, pr_prec, pr_rec = compute_pr_metrics(y_test, t_probs_cal)
        fpr, tpr, _ = roc_curve(y_test, t_probs_cal)
        cm = confusion_matrix(y_test, t_preds)

        print(
            f"{name:<22} | {thresh_m:<6.3f} | {acc:<7.4f} | {prec:<7.4f} | {rec:<7.4f} | "
            f"{f1:<7.4f} | {roc_val:<7.4f} | {pr_auc_val:<7.4f} | {ap_val:<7.4f}"
        )

        test_summary_rows.append({
            "Model": name,
            "CV_Threshold": round(thresh_m, 4),
            "Test_Accuracy": round(acc, 4),
            "Test_Precision": round(prec, 4),
            "Test_Recall": round(rec, 4),
            "Test_F1": round(f1, 4),
            "Test_ROC_AUC": round(roc_val, 4),
            "Test_PR_AUC": round(pr_auc_val, 4),
            "Test_Average_Precision": round(ap_val, 4),
        })
        test_curves_data.append({
            "name": name,
            "fpr": fpr,
            "tpr": tpr,
            "roc_auc": roc_val,
            "pr_prec": pr_prec,
            "pr_rec": pr_rec,
            "pr_auc": pr_auc_val,
            "ap": ap_val,
        })
        all_test_cms.append((name, cm))

        if name == best_model_name:
            best_final_model = m
            best_test_probs = t_probs_cal
            best_test_preds = t_preds
            best_test_cm = cm

    pd.DataFrame(test_summary_rows).to_csv(os.path.join(PLOTS_DIR, "independent_test_results.csv"), index=False)

    # Grafikler ve Hata Analizi
    baseline_pos = float(np.mean(y_test == 1))
    plot_roc_and_pr_curves(test_curves_data, baseline_pos)
    plot_f1_threshold_curve(y_test, best_test_probs, best_threshold, best_model_name)
    plot_real_confusion_matrices(best_model_name, best_test_cm, all_test_cms)
    save_false_positive_samples(y_test, best_test_preds, best_test_probs, max_samples=16)

    print(f"\n=== SEÇİLEN MODEL ({best_model_name}) GERÇEK TEST CONFUSION MATRIX ===")
    print(f"TN (Doğru Sağlam) : {best_test_cm[0, 0]} | FP (Yanlış Alarm): {best_test_cm[0, 1]}")
    print(f"FN (Kaçan Hasar)  : {best_test_cm[1, 0]} | TP (Doğru Hasar) : {best_test_cm[1, 1]}\n")
    print(classification_report(y_test, best_test_preds, target_names=["Sağlam (0)", "Hasarlı (1)"]))

    # Modelleri kaydet
    joblib.dump(final_scaler, os.path.join(config.ARTIFACTS_DIR, "scaler.pkl"))
    joblib.dump(final_pca, os.path.join(config.ARTIFACTS_DIR, "pca.pkl"))
    joblib.dump(best_final_model, os.path.join(config.ARTIFACTS_DIR, "best_model.pkl"))
    joblib.dump(best_threshold, os.path.join(config.ARTIFACTS_DIR, "best_threshold.pkl"))
    print(f"Tüm tablolar, grafikler ve FP görselleri '{config.ARTIFACTS_DIR}/' altına kaydedildi.")


if __name__ == "__main__":
    main()