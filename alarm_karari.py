"""Demo ile bagimsiz testin karar kuralini esitle; fotograf alarm testi yap.
Proje kokunde: python alarm_karari.py
E-posta gondermez, egitilmis modelleri degistirmez.
"""
import os
from pathlib import Path
import numpy as np
import joblib
import config


def load_decision_settings():
    root = Path(config.ARTIFACTS_DIR)
    threshold = float(joblib.load(root / 'best_threshold.pkl'))
    prior = float(np.load(root / 'train_pos_ratio.npy').reshape(-1)[0])
    if not (0 < prior < 1 and 0 <= threshold <= 1):
        raise ValueError('Kayitli esik veya sinif orani gecersiz.')
    return threshold, prior


def predict_damage(model, X_pca, settings=None):
    """2_train_models.py ile ayni onsel duzeltme ve karar kurali."""
    threshold, prior = load_decision_settings() if settings is None else settings
    positive_index = list(model.classes_).index(1)
    p = np.clip(model.predict_proba(X_pca)[:, positive_index], 1e-7, 1 - 1e-7)
    num = p * (prior / 0.5)
    den = num + (1 - p) * ((1 - prior) / 0.5)
    probs = num / den
    preds = (probs >= threshold).astype(int)
    return preds, probs


def canonical(path):
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def main():
    import cv2
    import pandas as pd
    from tqdm import tqdm
    from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
    from utils import find_image_mask_pairs, read_image_unicode, load_combined_mask, extract_patch_features

    root = Path(config.ARTIFACTS_DIR)
    manifest = pd.read_csv(root / 'split_manifest.csv')
    if manifest['path'].map(canonical).duplicated().any():
        raise ValueError('Manifestte yinelenen fotograf yollari var.')
    test = manifest.loc[manifest['split'].astype(str).str.upper().eq('TEST')].copy()
    if len(test) != 447:
        raise ValueError(f'Beklenen 447 test fotografi yerine {len(test)} bulundu; manifesti kontrol edin.')
    pairs = {canonical(raw): masks for raw, masks in find_image_mask_pairs(config.DATASET_DIR)}
    missing = [raw for raw in test['path'] if canonical(raw) not in pairs]
    if missing:
        raise FileNotFoundError(f'{len(missing)} test fotografi eslesmedi. Ilk ornek: {missing[0]}')
    scaler = joblib.load(root / 'scaler.pkl')
    pca = joblib.load(root / 'pca.pkl')
    model = joblib.load(root / 'best_model.pkl')
    settings = load_decision_settings()
    threshold, prior = settings
    w, h = config.IMG_SIZE
    p = config.PATCH_SIZE
    if w % p or h % p:
        raise ValueError('Goruntu boyutu patch boyutuna tam bolunmeli.')
    coords = [(x, y) for y in range(0, h, p) for x in range(0, w, p)]
    total = len(coords)
    alarm_threshold = float(config.ALERT_DAMAGE_THRESHOLD)
    print(f'Patch karar esigi: {threshold:.8f} | Egitim hasar orani: {prior:.8f}')
    print(f'Fotograf alarm esigi: %{alarm_threshold:g} | Test fotografi: {len(test)}')

    # Once kayitli patch testini yeniden hesaplayarak karar kuralini dogrula.
    X = np.load(root / 'X_test.npy')
    y = np.load(root / 'y_test.npy')
    patch_preds, _ = predict_damage(model, pca.transform(scaler.transform(X)), settings)
    print('Kayitli patch testi TN, FP, FN, TP:', confusion_matrix(y, patch_preds, labels=[0, 1]).ravel().tolist())
    print(f'Kayitli patch F1: {f1_score(y, patch_preds, zero_division=0):.4f}')
    del X, y, patch_preds

    rows = []
    for row in tqdm(test.itertuples(index=False), total=len(test), desc='Test fotograflari'):
        raw = row.path
        mask_paths = pairs[canonical(raw)]
        img = read_image_unicode(raw, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f'Goruntu okunamadi: {raw}')
        # Hicbir maskenin sessizce atlanmasina izin verme.
        for mp in mask_paths:
            if read_image_unicode(mp, cv2.IMREAD_GRAYSCALE) is None:
                raise ValueError(f'Maske okunamadi: {mp}')
        mask = load_combined_mask(mask_paths, (w, h))
        if mask is None:
            raise ValueError(f'Birlesik maske bulunamadi: {raw}')
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        features, ratios = [], []
        for x, yy in coords:
            features.append(extract_patch_features(img[yy:yy+p, x:x+p]))
            ratios.append(np.count_nonzero(mask[yy:yy+p, x:x+p]) / (p*p))
        ratios = np.asarray(ratios)
        true_count = int(np.sum(ratios >= config.DAMAGE_PIXEL_RATIO_MIN))
        ambiguous_count = int(np.sum((ratios > config.CLEAN_PIXEL_RATIO_MAX) & (ratios < config.DAMAGE_PIXEL_RATIO_MIN)))
        X_img = np.asarray(features, dtype=np.float32)
        preds, _ = predict_damage(model, pca.transform(scaler.transform(X_img)), settings)
        pred_count = int(np.sum(preds == 1))
        true_score = 100.0 * true_count / total
        upper_score = 100.0 * (true_count + ambiguous_count) / total
        pred_score = 100.0 * pred_count / total
        true_alarm = int(true_score >= alarm_threshold)
        pred_alarm = int(pred_score >= alarm_threshold)
        ambiguous_alarm = int(true_score < alarm_threshold <= upper_score)
        outcome = {(0,0): 'TN', (0,1): 'FP', (1,0): 'FN', (1,1): 'TP'}[(true_alarm,pred_alarm)]
        rows.append(dict(img_id=row.img_id, path=raw, total_patches=total,
                         true_damage_count=true_count, ambiguous_count=ambiguous_count,
                         predicted_damage_count=pred_count, true_damage_score=true_score,
                         possible_upper_score=upper_score, predicted_damage_score=pred_score,
                         true_alarm=true_alarm, predicted_alarm=pred_alarm,
                         ambiguous_alarm=ambiguous_alarm, outcome=outcome))
    df = pd.DataFrame(rows)
    yt, yp = df.true_alarm, df.predicted_alarm
    tn, fp, fn, tp = map(int, confusion_matrix(yt, yp, labels=[0, 1]).ravel())
    metrics = dict(photos=len(df), patch_threshold=threshold, train_positive_prior=prior,
                   alarm_threshold_percent=alarm_threshold, true_alarm_count=int(yt.sum()),
                   predicted_alarm_count=int(yp.sum()), ambiguous_alarm_count=int(df.ambiguous_alarm.sum()),
                   TN=tn, FP=fp, FN=fn, TP=tp, accuracy=accuracy_score(yt, yp),
                   precision=precision_score(yt, yp, zero_division=0) if tp+fp else np.nan,
                   recall=recall_score(yt, yp, zero_division=0) if tp+fn else np.nan,
                   F1=f1_score(yt, yp, zero_division=0) if 2*tp+fp+fn else np.nan)
    out = root / 'photo_alarm_results.csv'
    summary = root / 'photo_alarm_summary.csv'
    df.to_csv(out, index=False, encoding='utf-8-sig')
    pd.DataFrame([metrics]).to_csv(summary, index=False, encoding='utf-8-sig')
    print('\n=== FOTOGRAF DUZEYINDE ALARM TESTI ===')
    for key, value in metrics.items():
        if key in ('accuracy', 'precision', 'recall', 'F1'):
            print(f'{key}: {value:.4f}' if np.isfinite(value) else f'{key}: tanimsiz (payda 0)')
        else:
            print(f'{key}: {value}')
    print(f'Kaydedildi: {out}\nKaydedildi: {summary}')
    print('Bu test e-posta gondermedi. Belirsiz kareler gercek alarm referansinda pozitif sayilmadi.')


if __name__ == '__main__':
    main()
