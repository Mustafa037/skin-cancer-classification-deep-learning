# Dermatoskopik Görüntülerle Deri Kanseri Sınıflandırması

ISIC 2018 (HAM10000) veri setinin 7 lezyon sınıfında YOLOv8-Cls, EfficientNet B0–B3, MobileNetV2 ve ResNet50 modellerini aynı eğitim protokolüyle karşılaştıran ders projesi.

Yapay Sinir Ağları dersi, Marmara Üniversitesi. 4 kişilik ekip:

| Ekip üyesi | Rol |
|---|---|
| Arda Sarıoğlu | Model eğitimi, değerlendirme |
| Mustafa Sarı | Veri ön işleme, repo yönetimi |
| Umut Barış Özdemir | YOLOv8 entegrasyonu, deneyler |
| Özgür Meşe | Literatür taraması, rapor yazımı |

## Sonuçlar

Test bölümü: 1.512 görüntü, bunların 171'i melanom.

| Model | Accuracy | Balanced Acc. | Weighted F1 | Macro F1 | Cohen κ | MCC | Melanom recall |
|---|---|---|---|---|---|---|---|
| YOLOv8-Cls | **81,15%** | 65,50% | **80,93%** | 68,61% | **0,680** | **0,680** | 60,23% |
| EfficientNet-B2 | 79,23% | **72,67%** | 79,69% | **70,01%** | 0,669 | 0,672 | 60,82% |
| EfficientNet-B3 | 77,84% | 70,32% | 78,57% | 67,58% | 0,644 | 0,646 | 64,33% |
| MobileNetV2 | 74,74% | 68,24% | 75,59% | 64,30% | 0,598 | 0,601 | 53,22% |
| EfficientNet-B0 | 70,83% | 65,46% | 72,72% | 63,94% | 0,555 | 0,568 | **74,27%** |
| ResNet50 | 70,11% | 69,74% | 72,16% | 59,28% | 0,555 | 0,567 | 57,31% |
| EfficientNet-B1 | 59,52% | 37,70% | 59,48% | 32,91% | 0,346 | 0,350 | 19,30% |

Ham değerler: [`data/FINAL_MODEL_METRIKLERI.csv`](data/FINAL_MODEL_METRIKLERI.csv)

## Bulgular

- **En yüksek genel doğruluk en iyi melanom tespiti anlamına gelmiyor.** YOLOv8-Cls genel doğrulukta birinci, ama test setindeki 171 melanomun 103'ünü yakaladı. EfficientNet-B0 genel doğrulukta beşinci, melanomların 127'sini yakaladı (24 vaka fazla).
- **Hangi modelin seçileceği kullanım amacına bağlı.** Tarama gibi kaçırılan vakanın pahalı olduğu bir senaryoda melanom recall öne çıkar; genel sınıflandırmada accuracy ve Macro F1.
- **Dengesizlik belirgin.** NV sınıfında 6.705, DF sınıfında 115 görüntü var. Bu yüzden accuracy yanında Balanced Accuracy ve Macro F1 de raporlandı. Balanced Accuracy'de en iyi model EfficientNet-B2.
- **EfficientNet-B1 eğitimde başarısız oldu** (melanom recall %19,30). Nedeni bu çalışmada incelenmedi.

## Veri

[ISIC 2018 Challenge, Task 3](https://challenge.isic-archive.com/data/#2018): 10.015 dermatoskopik görüntü, 7 sınıf.

| Sınıf | Görüntü |
|---|---|
| Melanositik nevüs (NV) | 6.705 |
| Melanom (MEL) | 1.113 |
| Benign keratoz benzeri lezyon (BKL) | 1.099 |
| Bazal hücreli karsinom (BCC) | 514 |
| Aktinik keratoz / intraepitelyal karsinom (AKIEC) | 327 |
| Vasküler lezyon (VASC) | 142 |
| Dermatofibrom (DF) | 115 |

Görüntüler (~3,3 GB) boyutu nedeniyle depoda yok.

## Depoda neler var

| Yol | İçerik |
|---|---|
| `data/FINAL_MODEL_METRIKLERI.csv` | Tüm modellerin test metrikleri |
| `models/` | EfficientNet B0/B1/B2, MobileNetV2 ve YOLOv8n-Cls için en iyi checkpoint'ler (PyTorch kayıt klasörleri) |
| `model_kararsizlik_analizi.png` | Modellerin kararsızlık analizi grafiği |
| `docs/rapor.docx` | Proje raporu (yöntem, bulgular, kaynaklar) |

## Sınırlar

- Eğitim ve değerlendirme kodu bu depoda yok; sonuçlar yeniden üretilemez, yalnızca raporlanır.
- Her model tek bir bölünmede, tek bir koşuyla eğitildi. Modeller arasındaki küçük farklar (ör. EfficientNet-B2 ile B3) tohum değiştiğinde yer değiştirebilir.
- Bu bir ders projesidir; modeller tıbbi teşhis için kullanılamaz.
