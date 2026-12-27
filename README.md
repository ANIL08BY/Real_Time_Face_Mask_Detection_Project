# 😷 Real-Time Face Mask Detection Project

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://anil-real-time-face-mask-detection.streamlit.app/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-ffcc00)](https://huggingface.co/Anl08By/Real_Time_Face_Mask_Detection_Project/tree/main)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/ANIL08BY/Real_Time_Face_Mask_Detection_Project)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)

Görüntü işleme (**OpenCV**) ve derin öğrenme (**Custom CNN & MobileNetV2 Transfer Learning**) yaklaşımlarını birleştirerek fotoğraflar veya canlı kamera akışı üzerinden kişilerin maske kullanım durumunu (`with_mask` / `without_mask`) gerçek zamanlı tespit eden uçtan uca bilgisayarlı görü projesi.

---

## 🔗 Canlı Bağlantılar

- **🚀 Canlı Web Uygulaması (Streamlit):** [https://anil-real-time-face-mask-detection.streamlit.app/](https://anil-real-time-face-mask-detection.streamlit.app/)
- **🤗 Model Ağırlıkları (Hugging Face Hub):** [https://huggingface.co/Anl08By/Real_Time_Face_Mask_Detection_Project/tree/main](https://huggingface.co/Anl08By/Real_Time_Face_Mask_Detection_Project/tree/main)
- **💻 Kaynak Kodlar (GitHub):** [https://github.com/ANIL08BY/Real_Time_Face_Mask_Detection_Project](https://github.com/ANIL08BY/Real_Time_Face_Mask_Detection_Project)

---

## 📌 Proje Özeti ve Öne Çıkan Özellikler

- **Veri Seti ve Sınıf Dengesi:** Kaggle `omkargurav/face-mask-dataset` veri setindeki **7.553 görüntü** (`with_mask`: 3.725, `without_mask`: 3.828) yapılandırılmış DataFrame akışıyla analiz edilmiştir.
- **Sızıntısız (Leakage-Free) Veri Hattı:** Eğitim (`%80`) ve doğrulama (`%20`) üreteçleri sabit tohumla (`seed=42`) ayrılmış; yalnızca eğitim kümesine döndürme (`15°`), yakınlaştırma (`%15`) ve yatay çevirme uygulanmıştır.
- **Çift Model Karşılaştırması:**
  - **Özel CNN (Custom CNN):** 3 evrişim bloğu (`32 -> 64 -> 128`), `BatchNormalization`, `GlobalAveragePooling2D` ve `Dropout(0.3)` ile düşük parametreli sıfırdan eğitim.
  - **MobileNetV2 (Transfer Learning):** ImageNet ön eğitimli ağırlıklar üzerine kurulan hafif sınıflandırıcı başlığıyla canlı kamera akışında yüksek doğruluk ve yüksek FPS performansı.
- **Dinamik Yüz Algılama ve Etiket Güvenliği:** OpenCV yüz algılama motoru (`Haar Cascade` / `YuNet DNN`) ile karedeki birden fazla yüz aynı anda kırpılır (`ROI`), dinamik `idx_to_class` eşlemesiyle etiket ters dönmesi engellenir ve sonuca göre **Yeşil (Maskeli)** veya **Kırmızı (Maskesiz)** çerçeve çizilir.

---

## 🗂️ Proje Dizin Yapısı

```text
Real_Time_Face_Mask_Detection_Project/
├── Real_Time_Face_Mask_Detection_Project_Solution.ipynb  # Veri analizi, CNN & MobileNetV2 eğitimi
├── app.py                                                # Hugging Face entegrasyonlu Streamlit arayüzü
├── requirements.txt                                      # Bulut ve yerel ortam paket bağımlılıkları
├── .gitignore                                            # Git takip dışı dosya kuralları
└── README.md                                             # Proje dokümantasyonu
```

> **Not:** Eğitilen `.keras`, `.h5` model ağırlıkları ve `.joblib/.pkl` meta verileri depo boyutunu hafif tutmak amacıyla [Hugging Face Hub](https://huggingface.co/Anl08By/Real_Time_Face_Mask_Detection_Project/tree/main) üzerinde barındırılmakta ve `app.py` tarafından çalışma anında otomatik indirilip önbelleğe alınmaktadır.

---

## ⚙️ Kurulum ve Yerel Çalıştırma

1. **Depoyu klonlayın:**
   ```bash
   git clone https://github.com/ANIL08BY/Real_Time_Face_Mask_Detection_Project.git
   cd Real_Time_Face_Mask_Detection_Project
   ```

2. **Sanal ortam oluşturun ve bağımlılıkları yükleyin:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Streamlit web arayüzünü başlatın:**
   ```bash
   streamlit run app.py
   ```

---

## 🖥️ Kullanım Senaryoları

- **Görsel Yükleme Modu:** Tekli veya grup fotoğraflarını (`JPG`, `JPEG`, `PNG`) yükleyerek karedeki tüm yüzler için maske uygunluk tablosunu ve güven skorlarını görüntüleyebilirsiniz.
- **Anlık Kamera Modu:** Tarayıcı kamerası üzerinden fotoğraf çekerek gerçek zamanlı giriş kontrolü simülasyonu yapabilirsiniz.
- **Model ve Eşik Seçimi:** Yan menüden `MobileNetV2` ile `Custom CNN` arasında geçiş yapabilir, karar eşiğini ve yüz algılama hassasiyetini canlı olarak değiştirebilirsiniz.