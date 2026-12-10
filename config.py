import os

# Klasör Yolları
DATASET_DIR = "Cracks-and-Potholes-in-Road-Images-Dataset"
ARTIFACTS_DIR = "artifacts"
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

# Görüntü ve Yama (Patch) Ayarları
IMG_SIZE = (512, 512)          # Her görsel 512x512'ye sabitlenir (8x8 = 64 adet kare çıkar)
PATCH_SIZE = 64                # Her bir karenin boyutu (64x64 piksel)

# Maske Etiketleme Eşikleri (Gürültülü sınır karelerini elemek için)
DAMAGE_PIXEL_RATIO_MIN = 0.12  # Karedeki beyaz piksel >= %12 ise -> HASARLI (1)
CLEAN_PIXEL_RATIO_MAX = 0.005  # Karedeki beyaz piksel <= %0.5 ise -> SAĞLAM (0)
# %0.5 ile %12 arasındaki belirsiz sınır kareleri eğitimde modele verilmez.

# Veri Bölme ve Boyut İndirgeme
TEST_SPLIT_RATIO = 0.20        # Görsel bazlı %80 Eğitim / %20 Test
RANDOM_STATE = 42
PCA_VARIANCE_RATIO = 0.95      # KL Dönüşümü (PCA): Varyansın %95'ini koru

# Hasar Skoru ve Otomatik E-Posta Ayarları
ALERT_DAMAGE_THRESHOLD = 25.0  # Yoldaki karelerin >= %25'i hasarlıysa mail atılır

SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587
SENDER_EMAIL = ""
SENDER_APP_PASSWORD = ""  # Normal şifre değil, Google Uygulama Şifresi
RECEIVER_EMAIL = ""