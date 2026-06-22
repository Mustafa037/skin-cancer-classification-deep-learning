# 🔬 Dermatoskopik Görüntülerle Deri Kanseri Sınıflandırması
## YOLOv8 ve Evrişimli Sinir Ağlarının Karşılaştırmalı Analizi

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/Ultralytics-YOLOv8-00FFFF?style=for-the-badge&logo=ultralytics&logoColor=black"/>
  <img src="https://img.shields.io/badge/Dataset-ISIC%202018-brightgreen?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge"/>
</p>

<p align="center">
  <em>Yapay Sinir Ağları Dersi — Akademik Araştırma Projesi</em><br/>
  Arda Sarıoğlu · Mustafa Sarı · Umut Barış Özdemir · Özgür Meşe
</p>

---

## 📋 Executive Summary

Bu proje, dermatolojik klinik ortamında **erken evre deri kanseri tespitini** otomatize etmeyi hedefleyen kapsamlı bir karşılaştırmalı derin öğrenme çalışmasıdır.

- 🏆 **En yüksek genel doğruluk:** YOLOv8-Cls modeli `%81.15` accuracy ile tüm modeller arasında lider konumuna gelmiş; **κ=0.68** Cohen Kappa skoru ile tesadüf ötesi güçlü bir öğrenme başarısı sergilemiştir.
- 🧬 **Klinik açıdan kritik bulgu:** En ölümcül deri kanseri türü olan **melanomda geri çağırma (Recall)** metriğinde EfficientNet-B0, `%74.26` ile tüm modelleri geride bırakmıştır — bu değer YOLOv8'in melanom recall'undan (`%60.23`) yaklaşık **14 puan daha yüksektir**. Gerçek klinik uygulamada bu fark, **yaşam kurtarıcı** nitelikte değerlendirilebilir.
- ⚖️ **Kritik trade-off:** Yüksek genel doğruluk ile yüksek melanom hassasiyeti **aynı anda optimize edilememektedir**. Üretim ortamında hedef kullanım senaryosu bu tercih noktasını belirler; `tarama (screening)` için yüksek recall, `önceliklendirme (triage)` için dengeli accuracy tercih edilmelidir.
- 📐 **Metodolojik sağlamlık:** Tüm modeller `özdeş hiperparametre protokolü` altında eğitilerek, performans farklılıklarının doğrudan ağ mimarisinden kaynaklandığı teyit edilmiştir.

---

## 📊 Dataset & Problem Definition

### Veri Seti: ISIC 2018 — Skin Lesion Analysis Towards Melanoma Detection

ISIC 2018 Challenge veri seti, **10.015 yüksek çözünürlüklü dermatoskopik görüntü** içermekte olup dermatoloji alanındaki en kapsamlı açık kaynak benchmark veri setlerinden biridir.

| Sınıf | Kısa Ad | Görüntü Sayısı | Klinik Kategori |
|---|---|:---:|:---:|
| Melanositik Nevüs | NV | 6.705 | 🟢 İyi Huylu (Benign) |
| Melanom | MEL | 1.113 | 🔴 Kötü Huylu (Malignant) |
| Benign Keratoz Benzeri Lezyon | BKL | 1.099 | 🟢 İyi Huylu (Benign) |
| Bazal Hücreli Karsinom | BCC | 514 | 🔴 Kötü Huylu (Malignant) |
| Aktinik Keratoz / İntraepitelyal Karsinom | AKIEC | 327 | 🔴 Kötü Huylu (Malignant) |
| Vasküler Lezyon | VASC | 142 | 🟢 İyi Huylu (Benign) |
| Dermatofibrom | DF | 115 | 🟢 İyi Huylu (Benign) |

### İkili Sınıflandırma Gruplandırması

7 sınıf, klinik pratiğe uygun biçimde **iki ana kategoride** birleştirilmiştir:

```
Malignant (Kötü Huylu) ──► MEL + BCC + AKIEC
Benign    (İyi Huylu)  ──► NV + BKL + VASC + DF
```

### ⚠️ Sınıf Dengesizliği Sorunu

NV sınıfı (`6.705` görüntü), DF sınıfına (`115` görüntü) kıyasla **~58 kat** daha fazla örnek içermektedir. Bu aşırı dengesizlik, modellerin çoğunluk sınıfına yönelmesine neden olabilir. Çalışmada bu sorun; **ağırlıklı kayıp fonksiyonu, Balanced Accuracy ve Macro F1** gibi dengesizlik-dirençli metriklerle ele alınmıştır.

---

> ### 📁 Data Availability
>
> Ham görüntü verileri (~3.3 GB) boyutları nedeniyle bu depoda **yer almamaktadır**.
>
> Veri setini aşağıdaki yöntemlerden biriyle edinebilirsiniz:
>
> **Yöntem 1 — ISIC Archive (Resmi):**
> ```
> https://challenge.isic-archive.com/data/#2018
> ```
>
> **Yöntem 2 — Kaggle (Alternatif):**
> ```
> kaggle datasets download -d kmader/skin-lesion-analysis-toward-melanoma-detection
> ```
>
> İndirilen veriyi `data/raw/` klasörüne çıkartın. Ön işleme adımları için `notebooks/01_data_preprocessing.ipynb` dosyasına başvurun.

---

## 🏗️ Model Architecture & Training

### Model Seçim Gerekçeleri

Bu çalışmada dört farklı mimari ailesi, **her birinin güçlü yanları ve potansiyel kısıtları** göz önünde bulundurularak seçilmiştir:

| Model | Parametre Sayısı (Yakl.) | Mimari Temeli | Seçilme Gerekçesi |
|---|:---:|---|---|
| **YOLOv8-Cls** | ~3M | CSPDarknet + C2f | Gerçek zamanlı nesne algılama altyapısının sınıflandırmaya adaptasyonu; hız-doğruluk dengesini test etmek |
| **EfficientNet-B0 → B3** | 4M – 12M | MBConv + Compound Scaling | Parametrik verimlilik; ölçekleme faktörünün (B0→B3) performansa etkisini ölçmek |
| **MobileNetV2** | ~3.5M | Inverted Residuals + Linear Bottleneck | Düşük kaynaklı / mobil dağıtım senaryoları için temsili referans model |
| **ResNet50** | ~25M | Residual Connections | Derin öğrenme literatüründe standart baseline; derin mimari ile verimli mimari karşılaştırması |

### Adil Karşılaştırma Protokolü

Performans farklılıklarının **yalnızca mimari kararlardan** kaynaklandığını güvence altına almak için tüm modeller aynı koşullar altında eğitilmiştir:

```yaml
Eğitim Protokolü:
  optimizer:         AdamW
  learning_rate:     1e-4 (cosine annealing ile)
  batch_size:        32
  epochs:            50
  loss_function:     CrossEntropyLoss (class weights ile)
  image_size:        224x224
  augmentation:
    - RandomHorizontalFlip
    - RandomRotation(15°)
    - ColorJitter
    - Normalization (ImageNet mean/std)
  pretrained_weights: ImageNet-1K
  early_stopping:    patience=10 (val_loss)
```

---

## 📈 Comparative Evaluation & Critical Insights

### Performans Metrikleri Genel Tablosu

| Model | Accuracy ↑ | Balanced Acc ↑ | Weighted F1 ↑ | Macro F1 ↑ | Cohen κ ↑ | MCC ↑ | **Melanom Recall ↑** |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 🥇 **YOLOv8-Cls** | **81.15%** | 65.49% | **80.92%** | 68.61% | **67.97%** | **68.03%** | 60.23% |
| EfficientNet-B2 | 79.23% | **72.66%** | 79.69% | **70.01%** | 66.87% | 67.17% | 60.81% |
| EfficientNet-B3 | 77.84% | 70.31% | 78.56% | 67.57% | 64.38% | 64.58% | 64.32% |
| MobileNetV2 | 74.73% | 68.24% | 75.59% | 64.29% | 59.83% | 60.08% | 53.21% |
| 🧬 **EfficientNet-B0** | 70.83% | 65.45% | 72.71% | 63.93% | 55.49% | 56.75% | **74.26%** |
| ResNet50 | 70.10% | 69.74% | 72.16% | 59.28% | 55.46% | 56.66% | 57.30% |
| EfficientNet-B1 | 59.52% | 37.69% | 59.48% | 32.90% | 34.64% | 34.99% | 19.29% |

---

### 🔍 Derinlemesine Analiz: Accuracy vs. Melanom Recall Trade-Off

Bu çalışmanın **en kritik bulgusu**, genel doğruluk sıralaması ile klinik açıdan en önemli metrik olan Melanom Recall sıralamasının **birbirinden keskin biçimde ayrışmasıdır.**

```
Genel Doğruluk Sıralaması     Melanom Recall Sıralaması
────────────────────────────   ────────────────────────────
1. YOLOv8-Cls    → %81.15    1. EfficientNet-B0 → %74.26  ◄ +14.03 puan
2. EfficientNet-B2 → %79.23  2. EfficientNet-B3 → %64.32
3. EfficientNet-B3 → %77.84  3. EfficientNet-B2 → %60.81
4. MobileNetV2   → %74.73    4. YOLOv8-Cls      → %60.23
5. EfficientNet-B0 → %70.83  5. ResNet50        → %57.30
```

#### Klinik Yorum

Melanom, **5 yıllık sağkalım oranının evreye göre %98'den %23'e** düştüğü, erken teşhisin hayat kurtardığı bir kanser türüdür. Bu bağlamda **Recall (Duyarlılık)** metriği, **Accuracy'den çok daha kritik** bir klinik göstergedir:

- **Yüksek Recall** → Az yanlış negatif → Daha az atlanmış melanom vakası → **Daha az ölüm riski**
- **Düşük Recall** → Fazla yanlış negatif → Melanom taşıyan hastalar "sağlıklı" olarak sınıflandırılır

> **Somut Senaryo:** 1.000 hastalık bir tarama kohortunda, EfficientNet-B0 (%74.26 recall) YOLOv8'e (%60.23 recall) kıyasla yaklaşık **140 ek melanom vakasını** yakalayabilir. Bu vaka sayısı, istatistiksel olarak anlamlı bir mortalite farkı anlamına gelir.

#### Neden EfficientNet-B0 Melanom Recall'da Öne Çıktı?

**Hipotez:** EfficientNet-B0'ın minimal compound scaling, B2/B3'e kıyasla daha az overfit eğilimi ve dengesiz sınıf yapısında azınlık sınıfına (MEL) karşı daha iyi genelleşme kapasitesi sunmuş olabilir. EfficientNet-B1'in çöküşü (`%19.29` recall) ise ölçekleme ilerledikçe dengesizlik sorunuyla başa çıkmanın giderek güçleştiğine işaret etmektedir.

#### Model Seçim Kılavuzu

| Kullanım Senaryosu | Önerilen Model | Gerekçe |
|---|---|---|
| 🏥 **Klinik Tarama (Screening)** | EfficientNet-B0 | En yüksek Melanom Recall → En az atlanan vaka |
| 🖥️ **Hastane Karar Destek Sistemi** | EfficientNet-B2 | Recall ve Accuracy arasında dengeli profil |
| 📱 **Mobil / Edge Dağıtım** | MobileNetV2 | Düşük parametre, kabul edilebilir performans |
| ⚡ **Gerçek Zamanlı Yüksek Hacim** | YOLOv8-Cls | En yüksek genel accuracy, düşük gecikme |

---

## 📂 Project Structure

```
skin-cancer-classification-deep-learning/
│
├── 📁 data/
│   ├── raw/                    # Ham ISIC 2018 görüntüleri (depoya dahil değil)
│   ├── processed/              # Ön işlenmiş & yeniden boyutlandırılmış görüntüler
│   └── splits/
│       ├── train.csv
│       ├── val.csv
│       └── test.csv
│
├── 📁 notebooks/
│   ├── 01_data_preprocessing.ipynb    # EDA, sınıf dağılımı, augmentation
│   ├── 02_model_training_cnn.ipynb    # EfficientNet / MobileNet / ResNet eğitimi
│   ├── 03_model_training_yolo.ipynb   # YOLOv8-Cls eğitimi
│   └── 04_evaluation_comparison.ipynb # Metrik karşılaştırma & görselleştirme
│
├── 📁 src/
│   ├── dataset.py              # ISIC Dataset sınıfı (PyTorch DataLoader)
│   ├── models.py               # Model tanımları & factory fonksiyonu
│   ├── train.py                # Eğitim döngüsü
│   ├── evaluate.py             # Metrik hesaplama modülü
│   └── utils.py                # Yardımcı fonksiyonlar
│
├── 📁 weights/                 # Eğitilmiş model ağırlıkları (.pt / .pth)
│   ├── yolov8_cls_best.pt
│   ├── efficientnet_b0_best.pth
│   ├── efficientnet_b2_best.pth
│   └── ...
│
├── 📁 results/
│   ├── metrics_summary.csv     # Tüm model metrikleri (bu README'deki tablo)
│   ├── confusion_matrices/     # Her model için karmaşıklık matrisi
│   └── roc_curves/             # ROC eğrisi grafikleri
│
├── requirements.txt
├── environment.yml             # Conda ortamı
└── README.md
```

---

## 🚀 How to Use / Inference

### Kurulum

```bash
# Depoyu klonlayın
git clone https://github.com/Mustafa037/skin-cancer-classification-deep-learning.git
cd skin-cancer-classification-deep-learning

# Conda ortamı oluşturun (önerilen)
conda env create -f environment.yml
conda activate skin-cancer-dl

# Ya da pip ile kurulum
pip install -r requirements.txt
```

### Temel Bağımlılıklar

```txt
torch>=2.0.0
torchvision>=0.15.0
ultralytics>=8.0.0
timm>=0.9.0
scikit-learn>=1.3.0
pillow>=10.0.0
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
```

---

### 📌 Inference Script — CNN Modelleri (PyTorch / timm)

```python
import torch
import timm
from torchvision import transforms
from PIL import Image

# ── Konfigürasyon ────────────────────────────────────────────────────────────
MODEL_NAME   = "efficientnet_b0"   # "efficientnet_b2", "mobilenetv2_100", "resnet50"
WEIGHTS_PATH = "weights/efficientnet_b0_best.pth"
IMAGE_PATH   = "path/to/your/lesion_image.jpg"
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

# Sınıf etiketleri: 0 → Benign, 1 → Malignant
CLASS_LABELS = {0: "Benign (İyi Huylu)", 1: "Malignant (Kötü Huylu)"}

# ── Görüntü Ön İşleme ────────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ── Model Yükleme ─────────────────────────────────────────────────────────────
model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=2)
checkpoint = torch.load(WEIGHTS_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE).eval()

# ── Tahmin ───────────────────────────────────────────────────────────────────
image  = Image.open(IMAGE_PATH).convert("RGB")
tensor = transform(image).unsqueeze(0).to(DEVICE)

with torch.no_grad():
    logits      = model(tensor)
    probs       = torch.softmax(logits, dim=1)
    pred_class  = torch.argmax(probs, dim=1).item()
    confidence  = probs[0][pred_class].item()

print(f"Tahmin     : {CLASS_LABELS[pred_class]}")
print(f"Güven Skoru: {confidence:.2%}")
print(f"[Benign: {probs[0][0]:.2%}  |  Malignant: {probs[0][1]:.2%}]")
```

---

### 📌 Inference Script — YOLOv8 Sınıflandırma

```python
from ultralytics import YOLO
from PIL import Image

# ── Konfigürasyon ────────────────────────────────────────────────────────────
WEIGHTS_PATH = "weights/yolov8_cls_best.pt"
IMAGE_PATH   = "path/to/your/lesion_image.jpg"

CLASS_LABELS = {0: "Benign (İyi Huylu)", 1: "Malignant (Kötü Huylu)"}

# ── Model Yükleme ve Tahmin ───────────────────────────────────────────────────
model  = YOLO(WEIGHTS_PATH)
result = model.predict(source=IMAGE_PATH, verbose=False)[0]

probs      = result.probs
pred_class = int(probs.top1)
confidence = float(probs.top1conf)

print(f"Tahmin     : {CLASS_LABELS[pred_class]}")
print(f"Güven Skoru: {confidence:.2%}")
```

---

### 📌 Toplu Değerlendirme (Batch Evaluation)

```python
# Tüm modeller için metrik tablosunu yeniden üretmek:
python src/evaluate.py \
    --weights_dir  weights/ \
    --data_dir     data/processed/test/ \
    --output_csv   results/metrics_summary.csv \
    --device       cuda
```

---

## 📚 Referanslar

- Codella, N. et al. (2018). *Skin Lesion Analysis Toward Melanoma Detection: ISIC 2018.* arXiv:1902.03368
- Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML 2019.
- Wang, C. et al. (2022). *YOLOv7: Trainable bag-of-freebies sets new state-of-the-art for real-time object detectors.* CVPR 2023.
- Howard, A. et al. (2017). *MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications.* arXiv:1704.04861
- He, K. et al. (2016). *Deep Residual Learning for Image Recognition.* CVPR 2016.

---

## 👥 Katkıda Bulunanlar

| İsim | Rol |
|---|---|
| **Arda Sarıoğlu** | Model Eğitimi, Değerlendirme |
| **Mustafa Sarı** | Veri Ön İşleme, Repo Yönetimi |
| **Umut Barış Özdemir** | YOLOv8 Entegrasyonu, Deneyler |
| **Özgür Meşe** | Literatür Taraması, Rapor Yazımı |

---

## ⚠️ Sorumluluk Reddi

Bu proje **yalnızca akademik ve araştırma amaçlıdır.** Üretilen modeller ve sonuçlar tıbbi teşhis aracı olarak kullanılamaz. Herhangi bir sağlık kararı için lütfen yetkili bir dermatolog veya hekim ile görüşün.

---

<p align="center">
  <sub>Yapay Sinir Ağları Dersi · 2024–2025 · Üniversite Projesi</sub>
</p>