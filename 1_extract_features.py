import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split

import config
from utils import (
    find_image_mask_pairs,
    read_image_unicode,
    load_combined_mask,
    extract_patch_features,
)


def process_image_pairs(pairs, desc, id_offset=0):
    X_list, y_list, groups_list, meta_rows = [], [], [], []
    p = config.PATCH_SIZE
    w, h = config.IMG_SIZE

    for local_idx, (raw_path, mask_paths) in enumerate(tqdm(pairs, desc=desc)):
        img_id = id_offset + local_idx
        img = read_image_unicode(raw_path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

        mask = load_combined_mask(mask_paths, (w, h))
        if mask is None:
            continue

        for y in range(0, h, p):
            for x in range(0, w, p):
                mask_patch = mask[y : y + p, x : x + p]
                damage_ratio = float(np.count_nonzero(mask_patch)) / (p * p)

                if damage_ratio >= config.DAMAGE_PIXEL_RATIO_MIN:
                    label = 1
                elif damage_ratio <= config.CLEAN_PIXEL_RATIO_MAX:
                    label = 0
                else:
                    continue

                img_patch = img[y : y + p, x : x + p]
                feat = extract_patch_features(img_patch)

                X_list.append(feat)
                y_list.append(label)
                groups_list.append(img_id)
                meta_rows.append({
                    "img_id": img_id,
                    "raw_path": raw_path,
                    "mask_paths": "|".join(mask_paths),
                    "x": x,
                    "y": y,
                    "damage_ratio": round(damage_ratio, 5),
                    "label": label,
                })

    return (
        np.array(X_list, dtype=np.float32),
        np.array(y_list, dtype=np.int64),
        np.array(groups_list, dtype=np.int64),
        pd.DataFrame(meta_rows),
    )


def balance_dataset(X, y, groups, random_state=42):
    """Eğitim setinde sağlam ve hasarlı kare sayısını dengelerken image_id gruplarını korur."""
    rng = np.random.default_rng(random_state)
    idx_pos = np.where(y == 1)[0]
    idx_neg = np.where(y == 0)[0]

    min_count = min(len(idx_pos), len(idx_neg))
    if min_count == 0:
        raise ValueError("Sınıflardan biri boş! Maske eşiklerini kontrol edin.")

    sel_pos = rng.choice(idx_pos, size=min_count, replace=False)
    sel_neg = rng.choice(idx_neg, size=min_count, replace=False)

    balanced_idx = np.concatenate([sel_pos, sel_neg])
    rng.shuffle(balanced_idx)
    return X[balanced_idx], y[balanced_idx], groups[balanced_idx]


def verify_source_image_split(train_pairs, test_pairs, groups_train, groups_test):
    """
    8. ÇIKTI: Patch'lerin kaynak görüntü bazında ayrıldığını ve Train/Test arasında
    hiçbir görüntü sızıntısı (overlap) olmadığını doğrular ve raporlar.
    """
    train_paths = {os.path.abspath(p[0]) for p in train_pairs}
    test_paths = {os.path.abspath(p[0]) for p in test_pairs}

    path_overlap = train_paths.intersection(test_paths)
    group_overlap = np.intersect1d(groups_train, groups_test)

    assert len(path_overlap) == 0, f"HATA: Train ve Test arasında ortak görüntü var: {path_overlap}"
    assert len(group_overlap) == 0, f"HATA: Train ve Test arasında ortak image_id var: {group_overlap}"

    print("\n" + "=" * 82)
    print("KAYNAK GÖRÜNTÜ BAZLI TRAIN / TEST BÖLME DOĞRULAMASI (LEAKAGE CHECK)")
    print("=" * 82)
    print(f"- Toplam Benzersiz Yol Görüntüsü : {len(train_paths) + len(test_paths)}")
    print(f"- Train Kaynak Görüntü Sayısı    : {len(train_paths)} (ID: 0 .. {len(train_pairs)-1})")
    print(f"- Test Kaynak Görüntü Sayısı     : {len(test_paths)} (ID: {len(train_pairs)} .. {len(train_pairs)+len(test_pairs)-1})")
    print(f"- Ortak Dosya Yolu Kesişimi      : {len(path_overlap)} (DOĞRULANDI)")
    print(f"- Ortak Patch Group ID Kesişimi  : {len(group_overlap)} (DOĞRULANDI)")
    print("=" * 82 + "\n")

    manifest_rows = []
    for idx, (raw_p, _) in enumerate(train_pairs):
        manifest_rows.append({"img_id": idx, "split": "TRAIN", "filename": os.path.basename(raw_p), "path": raw_p})
    for idx, (raw_p, _) in enumerate(test_pairs):
        manifest_rows.append({
            "img_id": len(train_pairs) + idx,
            "split": "TEST",
            "filename": os.path.basename(raw_p),
            "path": raw_p,
        })
    pd.DataFrame(manifest_rows).to_csv(os.path.join(config.ARTIFACTS_DIR, "split_manifest.csv"), index=False)


def main():
    pairs = find_image_mask_pairs(config.DATASET_DIR)
    print(f"Toplam eşleşen görsel-maske çifti: {len(pairs)}")

    if len(pairs) == 0:
        raise RuntimeError(f"'{config.DATASET_DIR}' içinde görsel bulunamadı.")

    # 1. Görsel bazlı %80 Eğitim / %20 Bağımsız Test ayrımı (Patch kesiminden ÖNCE)
    train_pairs, test_pairs = train_test_split(
        pairs,
        test_size=config.TEST_SPLIT_RATIO,
        random_state=config.RANDOM_STATE,
    )

    # 2. Özellik ve image_id grup çıkarma
    X_train_raw, y_train_raw, groups_train_raw, _ = process_image_pairs(
        train_pairs, "Eğitim kareleri işleniyor", id_offset=0
    )
    X_test, y_test, groups_test, df_test_meta = process_image_pairs(
        test_pairs, "Test kareleri işleniyor", id_offset=len(train_pairs)
    )

    # Kaynak görüntü bazlı bölme doğrulaması
    verify_source_image_split(train_pairs, test_pairs, groups_train_raw, groups_test)

    # Gerçek hasar oranını yalnızca eğitim setinden hesapla
    train_pos_ratio = float(np.mean(y_train_raw == 1))

    # 3. Eğitim setini dengele
    X_train, y_train, groups_train = balance_dataset(
        X_train_raw, y_train_raw, groups_train_raw, config.RANDOM_STATE
    )
    print(f"Dengelenmiş Eğitim -> {len(y_train)} kare | {len(np.unique(groups_train))} benzersiz görsel")
    print(f"Bağımsız Test     -> {len(y_test)} kare | {len(np.unique(groups_test))} benzersiz görsel")

    np.save(os.path.join(config.ARTIFACTS_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(config.ARTIFACTS_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(config.ARTIFACTS_DIR, "groups_train.npy"), groups_train)
    np.save(os.path.join(config.ARTIFACTS_DIR, "X_test.npy"), X_test)
    np.save(os.path.join(config.ARTIFACTS_DIR, "y_test.npy"), y_test)
    np.save(os.path.join(config.ARTIFACTS_DIR, "groups_test.npy"), groups_test)
    np.save(os.path.join(config.ARTIFACTS_DIR, "train_pos_ratio.npy"), np.array([train_pos_ratio]))
    df_test_meta.to_csv(os.path.join(config.ARTIFACTS_DIR, "test_meta.csv"), index=False)

    print(f"\nTüm matrisler, split_manifest.csv ve test_meta.csv '{config.ARTIFACTS_DIR}/' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()