import os
import argparse
import smtplib
from email.message import EmailMessage
import cv2
import joblib
import numpy as np

import config
from utils import (
    find_image_mask_pairs,
    read_image_unicode,
    write_image_unicode,
    extract_patch_features,
)


def send_damage_alert_email(image_path, damage_score, damaged_count, total_count):
    """Hasar skoru eşik değeri aştığında ilgili adrese görselli uyarı maili atar."""
    if "senin_mailin" in config.SENDER_EMAIL:
        print("\n[BİLGİ] Mail gönderimi atlandı: config.py içindeki SENDER_EMAIL ve şifre alanlarını doldurun.")
        return

    msg = EmailMessage()
    msg["Subject"] = f"ACİL YOL HASAR BİLDİRİMİ - Hasar Skoru: %{damage_score:.1f}"
    msg["From"] = config.SENDER_EMAIL
    msg["To"] = config.RECEIVER_EMAIL

    body = (
        f"Bu yolda hasar var.\n\n"
        f"Sistem Analiz Özeti:\n"
        f"- Hesaplanan Hasar Skoru: %{damage_score:.2f} (Eşik Değer: %{config.ALERT_DAMAGE_THRESHOLD:.1f})\n"
        f"- Hasarlı Bölge Sayısı: {damaged_count} / {total_count} kare\n\n"
        f"Tespit edilen hasarlı bölgelerin işaretlendiği yol görseli ekte sunulmuştur."
    )
    msg.set_content(body)

    with open(image_path, "rb") as f:
        img_data = f.read()

    msg.add_attachment(
        img_data,
        maintype="image",
        subtype="jpeg",
        filename=os.path.basename(image_path),
    )

    try:
        with smtplib.SMTP(config.SMTP_SERVER, config.SMTP_PORT) as server:
            server.starttls()
            server.login(config.SENDER_EMAIL, config.SENDER_APP_PASSWORD)
            server.send_message(msg)
        print(f"\n[BAŞARILI] Yüksek hasar uyarısı '{config.RECEIVER_EMAIL}' adresine gönderildi!")
    except Exception as e:
        print(f"\n[HATA] E-posta gönderilemedi: {e}")


def analyze_road_image(image_path, output_path="annotated_road_result.jpg"):
    scaler = joblib.load(os.path.join(config.ARTIFACTS_DIR, "scaler.pkl"))
    pca = joblib.load(os.path.join(config.ARTIFACTS_DIR, "pca.pkl"))
    model = joblib.load(os.path.join(config.ARTIFACTS_DIR, "best_model.pkl"))

    img = read_image_unicode(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Görsel okunamadı: {image_path}")

    w, h = config.IMG_SIZE
    p = config.PATCH_SIZE
    resized = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    overlay = resized.copy()

    patches_features = []
    coords = []

    for y in range(0, h, p):
        for x in range(0, w, p):
            patch = resized[y : y + p, x : x + p]
            feat = extract_patch_features(patch)
            patches_features.append(feat)
            coords.append((x, y))

    X_img = np.array(patches_features, dtype=np.float32)
    X_scaled = scaler.transform(X_img)
    X_pca = pca.transform(X_scaled)

    from alarm_karari import predict_damage
    preds, probs = predict_damage(model, X_pca)

    damaged_count = 0

    total_count = len(coords)

    for (x, y), pred, prob in zip(coords, preds, probs):
        if pred == 1:
            damaged_count += 1
            # Hasarlı kareyi yarı saydam kırmızı ile boya ve çerçeve çiz
            cv2.rectangle(overlay, (x, y), (x + p, y + p), (0, 0, 255), -1)
            cv2.rectangle(resized, (x, y), (x + p, y + p), (0, 0, 255), 2)
            cv2.putText(
                resized,
                f"{prob*100:.0f}%",
                (x + 4, y + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
            )

    # Yarı saydam kırmızı vurguyu ana görselle harmanla
    result_img = cv2.addWeighted(overlay, 0.25, resized, 0.75, 0)

    # Hasar Skoru: Hasarlı karelerin yüzdesi
    damage_score = (damaged_count / total_count) * 100.0

    # Üst bilgi bandı ekle
    status_text = (
        f"HASAR SKORU: %{damage_score:.1f} - BU YOLDA HASAR VAR!"
        if damage_score >= config.ALERT_DAMAGE_THRESHOLD
        else f"HASAR SKORU: %{damage_score:.1f} - YOL DURUMU NORMAL"
    )
    banner_color = (0, 0, 200) if damage_score >= config.ALERT_DAMAGE_THRESHOLD else (0, 150, 0)
    cv2.rectangle(result_img, (0, 0), (w, 34), banner_color, -1)
    cv2.putText(
        result_img,
        status_text,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )

    write_image_unicode(output_path, result_img)

    print(f"Analiz Edilen Görsel : {image_path}")
    print(f"Hasarlı Kare Sayısı  : {damaged_count} / {total_count}")
    print(f"Hesaplanan Skor      : %{damage_score:.2f}")
    print(f"Sonuç Görseli        : {output_path}")

    if damage_score >= config.ALERT_DAMAGE_THRESHOLD:
        print("DURUM: Eşik değer aşıldı -> 'Bu yolda hasar var'")
        send_damage_alert_email(output_path, damage_score, damaged_count, total_count)
    else:
        print("DURUM: Hasar skoru eşik değerin altında, mail gönderilmedi.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Yol Hasar Tespiti ve Otomatik Uyarı")
    parser.add_argument("--image", type=str, default=None, help="Test edilecek yol görseli")
    args = parser.parse_args()

    target_image = args.image
    if target_image is None:
        # Görsel verilmezse veri setinden otomatik bir örnek seç
        pairs = find_image_mask_pairs(config.DATASET_DIR)
        target_image = pairs[-1][0]

    analyze_road_image(target_image)