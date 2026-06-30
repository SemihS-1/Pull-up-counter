# 🏋️ Barfiks Sayar — YOLOv8 Pose + OpenCV

Kamera veya video üzerinden gerçek zamanlı barfiks (pull-up) tekrar sayan, aynı zamanda **biyomekanik analiz** yapan bir bilgisayarlı görü uygulaması. Sadece tekrar saymakla kalmaz; dirsek açılarını, sol-sağ asimetriyi, omuz dengesini ve çıkış/iniş tempo'sunu ölçüp her set sonunda görsel rapor üretir.

## ✨ Özellikler

- **YOLOv8 Pose** ile gerçek zamanlı iskelet takibi (COCO 17 keypoint)
- State machine tabanlı tekrar sayımı: `HANGING → ASCENDING → TOP → DESCENDING`
- İlk 3 saniyede **otomatik kalibrasyon**
- **Dirsek açısı** ve **sol/sağ asimetri** takibi (eşik: 15°)
- **Omuz asimetrisi** uyarısı (eşik: 20px)
- **Tempo analizi**: çıkış/iniş süreleri ve eksantrik kontrol yorumu
- **ROM (hareket açıklığı) uyarısı** — tam inilmediğinde uyarır
- Kamera, IP kamera (URL) veya **video dosyası** ile çalışabilme
- Düşük kaliteli videolar için **CLAHE + sharpening** ile görüntü iyileştirme (`--enhance`)
- Her set sonunda otomatik **PNG grafik + CSV + TXT rapor** kaydı (`results/`)
- Canlı HUD: tekrar sayacı, set no, durum, açılar, tempo, asimetri

## 📁 Proje Yapısı

```
pull-up-counter/
├── pullup_counter.py     # Ana uygulama
├── yolov8n-pose.pt        # YOLOv8 pose modeli (nano)
├── pull_up_video.mp4      # Test/demo videosu
├── results/                # Set analiz çıktıları (.png, .csv, .txt)
└── .venv/                  # Sanal ortam (repoya dahil edilmez)
```

## 🔧 Gereksinimler

- Python 3.9+
- ultralytics
- opencv-python
- numpy
- matplotlib

## 🚀 Kurulum

```bash
git clone https://github.com/SemihS-1/pull-up-counter.git
cd pull-up-counter

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install ultralytics opencv-python matplotlib numpy
```

## ▶️ Kullanım

**Webcam ile:**
```bash
python pullup_counter.py
```

**IP kamera ile:**
```bash
python pullup_counter.py --source http://192.168.1.22:8080/video
```

**Video dosyası ile:**
```bash
python pullup_counter.py --source antrenman.mp4
```

**Diğer seçenekler:**
```bash
python pullup_counter.py --flip                       # Yatay ayna efekti
python pullup_counter.py --rotate 90                   # 90° saat yönü döndür (90 / 90cw / 90ccw / 180)
python pullup_counter.py --source video.mp4 --enhance  # Düşük kalite video için kontrast/keskinlik artırma
```

### ⌨️ Kısayollar

| Tuş | İşlev |
|---|---|
| **M** | İskelet mesh çizimini aç/kapat |
| **F** | Yatay flip (ayna) aç/kapat |
| **R** | Mevcut seti kaydet, yeni set başlat |
| **G** | Anlık grafik göster |
| **Q** | Çık ve tüm setlerin son raporunu oluştur |

## 🧠 Nasıl Çalışır?

1. İlk 3 saniye **kalibrasyon** yapılır (asılı pozisyon referans alınır).
2. Her karede dirsek açıları (omuz–dirsek–bilek) hesaplanır.
3. Boyun yüksekliği eşiğine göre `HANGING / ASCENDING / TOP / DESCENDING` durumları arasında geçiş yapılır; tam bir çıkış-iniş döngüsü tamamlandığında tekrar sayılır.
4. Her tekrarda sol-sağ dirsek farkı, omuz asimetrisi ve çıkış/iniş süresi kaydedilir.
5. `R` ile set kapatıldığında veya `Q` ile çıkışta, her set için 4 grafikten oluşan bir analiz paneli (dirsek açıları, asimetri, tempo, omuz dengesi) ve otomatik yorum metni üretilip `results/` klasörüne kaydedilir.

### 📊 Örnek Çıktı

Her set için üç dosya oluşturulur:
- `Set_X_Analizi_*.png` — Görsel analiz paneli
- `Set_X_Analizi_*.csv` — Ham tekrar verileri
- `Set_X_Analizi_*.txt` — Özet (tekrar sayısı, ortalama asimetri)

## 📌 .gitignore Önerisi

```
.venv/
__pycache__/
*.pyc
results/
```

## 📄 Lisans

Bu proje kişisel/eğitim amaçlı geliştirilmiştir. Dilediğiniz gibi kullanabilir, geliştirebilirsiniz.

---

**Geliştirici:** [Semih Ada Şahin](https://github.com/SemihS-1)
