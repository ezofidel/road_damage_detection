# Makine Öğrenmesi ile Yol Hasarı Tespiti

**Road Damage Detection with Classical Machine Learning and Automated Email Alerts**

Ezo Fidel Aytekin · Berfin Dicle Aydemir  
Kocaeli Üniversitesi — Elektronik ve Haberleşme Mühendisliği

![Python](https://img.shields.io/badge/Python-3-blue) ![ML](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange) ![OpenCV](https://img.shields.io/badge/Image%20Processing-OpenCV-green)

## Proje hakkında

Bu proje, yol fotoğraflarındaki hasarlı bölgeleri klasik makine öğrenmesiyle belirleyen ve belirli bir hasar skoru aşıldığında işaretli görüntüyü otomatik e-posta ile gönderen bir prototiptir. Problem, **ikili sınıflandırma** olarak ele alınır: `0 = sağlam`, `1 = hasarlı` (çatlak veya çukur). Derin öğrenme kullanılmaz. Sistem hasarın türünü, derinliğini veya fiziksel tehlike seviyesini ölçmez.

### Örnek uygulama çıktısı

![Kaydedilmiş örnek yol analizi](annotated_road_result.jpg)

*Depodaki örnek görsel bir uygulama çıktısıdır; yeni tahmin çalıştırıldığında dosya güncellenir. Kırmızı kareler modelin hasarlı tahminlerini gösterir.*

## Sistem akışı

```mermaid
flowchart TD
    A[Yol fotoğrafları ve maskeler] --> B[Fotoğraf bazlı eğitim ve test ayrımı]
    B --> C[512 x 512 görüntü ve 64 x 64 patch]
    C --> D[Etiketleme ve 369 özellik çıkarımı]
    D --> E[Eğitim verisini dengeleme]
    E --> F[StandardScaler ve PCA]
    F --> G[Dört model ve 5 katlı grup doğrulama]
    G --> H[SVM seçimi ve karar eşiği]
    H --> I[Bağımsız test]
    H --> J[Yeni fotoğraf analizi]
    J --> K[Hasarlı karelerin işaretlenmesi]
    K --> L{Hasar skoru en az %25 mi?}
    L -->|Evet| M[SMTP e-posta uyarısı]
    L -->|Hayır| N[Uyarı gönderilmez]
```

## Veri seti ve ön işleme

[Cracks and Potholes in Road Images — V4, Passos ve ark.](https://data.mendeley.com/datasets/t576ydh9v8/4) veri seti kullanılmıştır.

| Ayar | Değer |
|---|---:|
| Fotoğraf sayısı | 2.235 |
| Eğitim / bağımsız test | 1.788 / 447 (%80 / %20) |
| Standart görüntü | 512 × 512 piksel |
| Patch boyutu | 64 × 64 piksel |
| Fotoğraf başına patch | 64 |
| Rastgelelik tohumu | 42 |
| Eğitim patch sayısı (dengeleme sonrası) | 7.142 |
| Test patch sayısı (eleme sonrası) | 24.534 |

Çatlak ve çukur maskeleri birleşik bir hasar maskesine dönüştürülür. Maske karesinde hasarlı piksel oranı %0,5 veya altındaysa sağlam, %12 veya üzerindeyse hasarlı etiketi verilir. Ara değerler patch düzeyindeki eğitim ve test değerlendirmesinden çıkarılır. Yol maskesi tarama alanını sınırlandırmaz.

Aynı fotoğrafa ait patch'lerin eğitim ve test arasında paylaşılmasını engellemek için fotoğraf ayrımı patch oluşturmadan önce yapılır. Eğitim verisinde rastgele eksik örnekleme ile 3.571 sağlam ve 3.571 hasarlı örnek kullanılır. Test verisinin doğal sınıf dağılımı korunur (23.667 sağlam, 867 hasarlı).

## Özellik çıkarımı

CLAHE ve 3 × 3 Gauss filtresi ile görüntü ön işleme uygulanır. Her patch aşağıdaki 369 sayısal özellikle temsil edilir:

| Yöntem | Özellik sayısı | Amaç |
|---|---:|---|
| HOG | 324 | Gradyan yönelimleri |
| LBP | 26 | Yerel doku örüntüleri |
| GLCM | 10 | Komşu gri seviye ilişkileri |
| Parlaklık / HSV | 6 | Renk ve parlaklık istatistikleri |
| Canny / Sobel | 3 | Kenar yoğunluğu ve gradyan bilgisi |
| **Toplam** | **369** | |

StandardScaler ile özellik ölçekleri düzenlenir. PCA, varyansın en az %95'ini koruyacak şekilde boyut indirger; raporlanan deneyde 130 temel bileşen elde edilmiştir. PCA hesaplama maliyeti ile sınıflandırma başarısı arasında bir ödünleşim oluşturur.

## Modeller ve deney düzeni

| Model | Hiperparametreler |
|---|---|
| SVM (RBF) | C=5, gamma=scale |
| Random Forest | 250 ağaç, maksimum derinlik 18 |
| HistGradientBoosting | 250 maksimum iterasyon, öğrenme hızı 0,07, maksimum derinlik 10 |
| KNN | k=7, Öklid uzaklığı, mesafe ağırlıklı oy |

Eğitim verisi içinde `StratifiedGroupKFold` ile beş katlı çapraz doğrulama yapılır. Aynı kaynak fotoğrafın kareleri aynı grupta kalır. StandardScaler ve PCA her katın yalnızca eğitim bölümünde öğrenilir. Modeller PCA'lı ve PCA'sız karşılaştırılır. PCA'lı adaylar arasında ortalama hasar F1 skoru en yüksek model seçilir. Hiperparametreler sabittir; karar eşiği, kat dışı tahminlerde doğal sınıf dağılımına göre ağırlıklandırılan hasar F1'i kullanılarak belirlenir.

## Deney sonuçları

### 1. Bağımsız patch testi

10 Aralık 2026 tarihli yeniden eğitim sonuçları (24.534 test patch'i):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SVM (RBF)** | **0,9665** | **0,5252** | **0,5525** | **0,5385** | **0,9425** | **0,5474** | **0,5477** |
| Random Forest | 0,9421 | 0,2835 | 0,4175 | 0,3377 | 0,8944 | 0,3216 | 0,3220 |
| HistGradientBoosting | 0,9610 | 0,4491 | 0,4579 | 0,4535 | 0,9212 | 0,4560 | 0,4564 |
| KNN | 0,9501 | 0,3402 | 0,4383 | 0,3831 | 0,8872 | 0,3318 | 0,3024 |

SVM'nin hata matrisi:

| Gerçek / Tahmin | Sağlam | Hasarlı |
|---|---:|---:|
| Sağlam | 23.234 (TN) | 433 (FP) |
| Hasarlı | 388 (FN) | 479 (TP) |

Her kareye sağlam diyen çoğunluk referansının doğruluğu %96,47, hasar F1 skoru ise sıfırdır. Bu nedenle %96,65 genel doğruluk, hasarların %96,65'inin yakalandığı anlamına gelmez. SVM'nin hasar yakalama oranı %55,25'tir.

[Bağımsız test sonuçları (CSV)](artifacts/plots/independent_test_results.csv) · [PCA'lı CV sonuçları](artifacts/plots/cv_results_with_pca_mean_std.csv) · [PCA'sız CV sonuçları](artifacts/plots/cv_results_nopca_mean_std.csv)

### 2. Performans grafikleri

<details open>
<summary>ROC ve Precision–Recall eğrileri</summary>

![ROC eğrileri](artifacts/plots/2_test_roc_curves.png)

![Precision–Recall eğrileri](artifacts/plots/3_test_pr_curves.png)

</details>

<details>
<summary>PCA ve boyut indirgeme karşılaştırması</summary>

![PCA açıklanan varyans](artifacts/plots/1_pca_variance.png)

![PCA performans karşılaştırması](artifacts/plots/6_pca_vs_nopca.png)

</details>

Tüm üretilen grafikler [artifacts/plots](artifacts/plots/) klasöründe, yanlış pozitif örnekler [artifacts/false_positives](artifacts/false_positives/) klasöründe incelenebilir.

### 3. Fotoğraf düzeyinde alarm performansı

Uygulama ve bağımsız test, aynı sınıf önseli düzeltmesini (doğal eğitim hasar oranı yaklaşık %3,65) ve SVM karar eşiğini (0,27576668) kullanacak şekilde eşitlenmiştir. Fotoğraf düzeyindeki hasar skoru, hasarlı tahmin edilen kare sayısının toplam kare sayısına oranıdır. En az 16/64 kare hasarlı tahmin edilirse %25 alarm sınırına ulaşılır.

447 bağımsız fotoğrafta gerçek maske temelli alarm koşulu ile modelin alarm kararı karşılaştırılmıştır. Bu değerlendirme e-posta göndermez.

| Metrik | Sonuç |
|---|---:|
| Accuracy | %99,78 |
| Precision | %50 |
| Recall | %100 |
| F1 | %66,67 |
| TN / FP / FN / TP | 445 / 1 / 0 / 1 |

**Yorum:** Yalnızca bir fotoğraf kesin gerçek alarm koşulunu sağlamıştır. Model bu fotoğrafı yakalamış, bir ek yanlış alarm üretmiştir. 103 fotoğrafta belirsiz kareler referans alarm kararını değiştirebilir. Dolayısıyla yüksek doğruluk ve %100 recall güçlü bir genelleme kanıtı değildir. Bu deney fiziksel yol güvenliğinin uzman değerlendirmesi yerine maske tabanlı alarm kuralını ölçer.

[Fotoğraf alarm özeti](artifacts/photo_alarm_summary.csv) · [Fotoğraf bazında ayrıntılı sonuçlar](artifacts/photo_alarm_results.csv)

## Kurulum ve çalıştırma

Python ve Git gereklidir. Komutları proje ana klasöründe çalıştırın:

```bash
git clone https://github.com/ezofidel/road_damage_detection.git
cd road_damage_detection
python -m pip install -r requirements.txt
```

### Hazır modelle bir fotoğrafı analiz etme

`artifacts/` içinde `scaler.pkl`, `pca.pkl`, `best_model.pkl`, `best_threshold.pkl` ve `train_pos_ratio.npy` mevcut olmalıdır. Eğitilmiş dosyalar ile kütüphane sürümleri uyumsuzsa modeli yeniden eğitin. Yalnızca güvenilir kaynaklardan gelen pickle/joblib dosyalarını yükleyin.

```bash
python 3_predict_and_alert.py --image "yol.jpg"
```

`yol.jpg` yerine kendi fotoğrafınızın yolunu yazın. Çıktı `annotated_road_result.jpg` dosyasına kaydedilir. Görüntü verilmezse kod veri setinden bir örnek seçer; bunun için veri seti yerelde bulunmalıdır.

### Sıfırdan eğitim ve tüm deneylerin tekrarlanması

1. [Veri setini indirin](https://data.mendeley.com/datasets/t576ydh9v8/4). İç içe ZIP arşivleri dahil tamamen çıkarın.
2. Fotoğraf ve maskeleri içeren klasörü proje köküne `Cracks-and-Potholes-in-Road-Images-Dataset` adıyla yerleştirin (veya `config.py` içindeki `DATASET_DIR` ayarını değiştirin).
3. Aşağıdaki komutları sırasıyla çalıştırın:

```bash
python 1_extract_features.py
python 2_train_models.py
python alarm_karari.py
```

İlk komut sayısal matrisleri ve veri ayrımı kayıtlarını oluşturur; ikinci komut modelleri eğitir ve grafikleri kaydeder. Üçüncü komut kayıtlı patch testini doğrular ve fotoğraf düzeyindeki alarm deneyini yürütür. Büyük `.npy` eğitim/test matrisleri ve veri seti depoya dahil edilmemiştir; ilk komutla yeniden oluşturulur. Sonuçlar kütüphane sürümlerine göre küçük farklılıklar gösterebilir.

### Otomatik e-posta ayarları (isteğe bağlı)

Gmail SMTP (`smtp.gmail.com`, port `587`, STARTTLS) kullanılır. Mail gönderimi için geçerli gönderen adresi, Google uygulama şifresi ve alıcı adresi gerekir. Kimlik bilgileri depoda boş bırakılmıştır. Mail ayarlarını yalnızca yerel ortamda yapılandırın; şifre veya gerçek kimlik bilgilerini GitHub'a yüklemeyin. Mevcut kodda bilgiler boşsa alarm koşulunda SMTP hatası oluşabilir; görüntü analizi ve çıktı kaydı mail gönderiminden önce yapılır.

## Proje dosyaları

```text
road_damage_detection/
├── 1_extract_features.py     # Veri hazırlama, etiketleme ve özellik çıkarımı
├── 2_train_models.py         # CV, PCA, eğitim ve bağımsız test
├── 3_predict_and_alert.py    # Fotoğraf analizi ve e-posta uyarısı
├── alarm_karari.py           # Ortak karar kuralı ve fotoğraf alarm testi
├── config.py                 # Proje ayarları (gizli bilgiler hariç)
├── utils.py                  # Görüntü işleme yardımcıları
├── requirements.txt         # Python bağımlılıkları
├── annotated_road_result.jpg
└── artifacts/               # Model, metrik tabloları ve grafikler
    ├── plots/
    ├── false_positives/
    ├── photo_alarm_results.csv
    └── photo_alarm_summary.csv
```

## Sınırlamalar ve gelecek çalışmalar

- İnce çatlaklar, gölgeler, yol çizgileri ve düzensiz asfalt dokusu sınıflandırmayı zorlaştırabilir.
- Fotoğraf bazlı gruplama, aynı güzergâhtan çekilmiş farklı görüntüler arasındaki benzerliği tamamen engellemez.
- PCA'lı ve PCA'sız adayların kapsamlı karşılaştırılması, hiperparametre taraması ve yeni güzergâhlarda bağımsız test gelecekte yapılabilir.
- Fotoğraf alarm eşiği daha fazla pozitif örnekle değerlendirilmeli; eşik seçimi ve son test ayrı veri üzerinde yapılmalıdır.

## Kaynaklar

- [Passos ve ark. — Cracks and Potholes in Road Images, V4](https://data.mendeley.com/datasets/t576ydh9v8/4)
- [Scikit-learn dokümantasyonu](https://scikit-learn.org/stable/)
- [OpenCV dokümantasyonu](https://docs.opencv.org/)
- [Scikit-image dokümantasyonu](https://scikit-image.org/docs/stable/)

---
**Hazırlayanlar:** Ezo Fidel Aytekin ve Berfin Dicle Aydemir
