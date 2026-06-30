"""
╔══════════════════════════════════════════════════════════════╗
║          BARFIKS SAYAR - YOLOv8 Pose + OpenCV               ║
║  Kurulum:                                                     ║
║    pip install ultralytics opencv-python matplotlib numpy    ║
║  Çalıştırma:                                                  ║
║    python pullup_counter.py                                  ║
║    python pullup_counter.py --source http://192.168.1.22:8080/video    ║
║    python pullup_counter.py --source antrenman.mp4  (video!) ║
║    python pullup_counter.py --flip          (yatay ayna)     ║
║    python pullup_counter.py --rotate 90     (90° saat yönü)  ║
║    python pullup_counter.py --source video.mp4 --enhance     ║
║         ↑ Düşük kalite videolar için kontrast artırma        ║
║                                                               ║
║  Deteksiyon Kalitesi Iyileştirmeleri:                        ║
║  - Pose detection confidence: 0.5 (kesin deteksiyonlar)      ║
║  - Kafa regionu: 0.4 threshold (daha katı)                   ║
║  - Boyun hesaplaması: Dinamik ve robust                      ║
║  - Kalibrasyon: İlk 3 saniye otomatik                        ║
╚══════════════════════════════════════════════════════════════╝

Tuşlar:
  M     → Mesh (iskelet bağlantıları) aç/kapat
  F     → Yatay flip (ayna) aç/kapat
  R     → Yeni set başlat (mevcut seti kaydeder)
  G     → Anlık grafik göster
  Q     → Çık ve son raporu göster
"""

import csv
import datetime
import re
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import time
import argparse
import threading
import os
from pathlib import Path
from collections import deque
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "yolov8n-pose.pt"
RESULTS_DIR = PROJECT_DIR / "results"

# ─────────────────────────────────────────────
#  YOLOv8 Pose Keypoint İndeksleri (COCO 17)
# ─────────────────────────────────────────────
KP = {
    "nose": 0, "left_eye": 1, "right_eye": 2,
    "left_ear": 3, "right_ear": 4,
    "left_shoulder": 5, "right_shoulder": 6,
    "left_elbow": 7, "right_elbow": 8,
    "left_wrist": 9, "right_wrist": 10,
    "left_hip": 11, "right_hip": 12,
    "left_knee": 13, "right_knee": 14,
    "left_ankle": 15, "right_ankle": 16,
}

# İskelet bağlantıları (mesh görselleştirme)
SKELETON_EDGES = [
    (KP["nose"], KP["left_ear"]),
    (KP["nose"], KP["right_ear"]),
    (KP["left_ear"], KP["left_shoulder"]),
    (KP["right_ear"], KP["right_shoulder"]),
    (KP["left_shoulder"], KP["right_shoulder"]),
    (KP["left_shoulder"], KP["left_elbow"]),
    (KP["right_shoulder"], KP["right_elbow"]),
    (KP["left_elbow"], KP["left_wrist"]),
    (KP["right_elbow"], KP["right_wrist"]),
    (KP["left_shoulder"], KP["left_hip"]),
    (KP["right_shoulder"], KP["right_hip"]),
    (KP["left_hip"], KP["right_hip"]),
    (KP["left_hip"], KP["left_knee"]),
    (KP["right_hip"], KP["right_knee"]),
    (KP["left_knee"], KP["left_ankle"]),
    (KP["right_knee"], KP["right_ankle"]),
]

# Renk paleti
COLOR = {
    "bg":        (15,  15,  25),
    "skeleton":  (0,   220, 180),
    "joint":     (0,   255, 200),
    "neck":      (255, 200, 0),
    "left_arm":  (50,  150, 255),
    "right_arm": (255, 100, 50),
    "shoulder":  (200, 50,  255),
    "count":     (0,   255, 100),
    "warning":   (0,   80,  255),
    "ok":        (0,   220, 80),
    "state_bar": (30,  30,  50),
    "text":      (220, 220, 220),
    "dim":       (100, 100, 100),
}

# State Machine durumları
class State:
    HANGING    = "HANGING"
    ASCENDING  = "ASCENDING"
    TOP        = "TOP"
    DESCENDING = "DESCENDING"

# ─────────────────────────────────────────────
#  Kaynak türü tespiti
# ─────────────────────────────────────────────

def is_video_file(source):
    """Kaynak bir video dosyası mı, yoksa kamera/stream mi?"""
    if isinstance(source, int):
        return False
    
    video_extensions = (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm", ".m4v")
    
    if not isinstance(source, str):
        return False
    
    # URL kontrolü
    if source.startswith(("http://", "https://", "rtsp://")):
        return False
    
    # Dosya uzantısı kontrolü
    return source.lower().endswith(video_extensions)


def resolve_input_source(source):
    """Kamera indeksi, URL veya dosya yolunu güvenli şekilde çözer."""
    if isinstance(source, int):
        return source

    if not isinstance(source, str):
        return source

    value = source.strip()
    if not value:
        return source

    if value.startswith(("http://", "https://", "rtsp://")):
        return value

    if value.isdigit():
        return int(value)

    candidate = Path(value)
    if candidate.is_absolute():
        return str(candidate)

    for base in (PROJECT_DIR, Path.cwd()):
        resolved = (base / candidate).resolve()
        if resolved.exists():
            return str(resolved)

    return str((PROJECT_DIR / candidate).resolve())

# ─────────────────────────────────────────────
#  Görüntü Yönlendirme Yardımcısı
# ─────────────────────────────────────────────

def apply_orientation(frame, rotate_code=None, flip_horizontal=False):
    """
    rotate_code : None | cv2.ROTATE_90_CLOCKWISE | cv2.ROTATE_90_COUNTERCLOCKWISE | cv2.ROTATE_180
    flip_horizontal : webcam ayna efektini kaldırır (çoğu dahili kamera için gerekli)
    """
    if rotate_code is not None:
        frame = cv2.rotate(frame, rotate_code)
    if flip_horizontal:
        frame = cv2.flip(frame, 1)  # 1 = yatay eksen
    return frame

def preprocess_frame(frame, enhance=False):
    """
    YOLOv8 pose detection için frame ön işleme.
    enhance=True: Kontrast ve kenarları belirginleştirir (düşük kalite videolar için)
    """
    if not enhance:
        return frame
    
    # ── Gürültü azaltma ──────────────────────────────────
    # Bilateral filter: kenarları korurken gürültüyü azaltır
    frame = cv2.bilateralFilter(frame, 9, 75, 75)
    
    # ── Kontrast artırma (CLAHE) ────────────────────────
    # Görüntüyü LAB renk uzayına dönüştür (daha iyi sonuç)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # L kanalı (aydınlık) üzerinde CLAHE uygula
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)
    
    lab_clahe = cv2.merge([l_clahe, a, b])
    frame = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
    
    # ── Hafif sharpening ─────────────────────────────────
    # Kenarları biraz belirginleştir
    kernel = np.array([[-1, -1, -1],
                       [-1,  9, -1],
                       [-1, -1, -1]]) / 1.5
    frame = cv2.filter2D(frame, -1, kernel)
    
    # Değer aralığını sınırla (overflow kaçınmak için)
    frame = np.clip(frame, 0, 255).astype(np.uint8)
    
    return frame

# ─────────────────────────────────────────────
#  Yardımcı Fonksiyonlar
# ─────────────────────────────────────────────

def angle_3pts(a, b, c):
    """b köşe noktası olan a-b-c üçgeninin b'deki açısı (derece)."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cos_val = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos_val, -1.0, 1.0))))

def neck_point(kps):
    le = kps[KP["left_ear"]]
    re = kps[KP["right_ear"]]
    ls = kps[KP["left_shoulder"]]
    rs = kps[KP["right_shoulder"]]
    
    # Kulakların ikisi de yüksek confidence ise onları kullan
    # Eğer sadece biri düşükse, onun yerine omuz verisini ağırlıklandır
    ear_conf_threshold = 0.4
    
    if le[2] > ear_conf_threshold and re[2] > ear_conf_threshold:
        # Her iki kulak da güvenilir
        mx = (le[0] + re[0]) / 2
        my = (le[1] + re[1]) / 2
        sx = (ls[0] + rs[0]) / 2
        sy = (ls[1] + rs[1]) / 2
        # Kulak ve omuz ortalaması (kulak ağırlık: 0.6, omuz: 0.4)
        return np.array([mx * 0.6 + sx * 0.4, my * 0.6 + sy * 0.4])
    
    elif le[2] > 0.25 or re[2] > 0.25:
        # Sadece bir kulak güvenilir ise
        if le[2] > re[2]:
            # Sol kulak daha güvenilir
            mx = le[0]
            my = le[1]
        else:
            # Sağ kulak daha güvenilir
            mx = re[0]
            my = re[1]
        
        sx = (ls[0] + rs[0]) / 2
        sy = (ls[1] + rs[1]) / 2
        return np.array([mx * 0.5 + sx * 0.5, my * 0.5 + sy * 0.5])
    
    else:
        # Kulaklar güvenilmez, sadece omuzları kullan
        sx = (ls[0] + rs[0]) / 2
        sy = (ls[1] + rs[1]) / 2 - 20
        return np.array([sx, sy])

def conf_ok(kps, *indices, thr=0.3):
    return all(kps[i][2] > thr for i in indices)

def conf_ok_strict(kps, *indices, thr=0.4):
    """Boyun ve kafa bölgesi için daha katı kontrol"""
    return all(kps[i][2] > thr for i in indices)

def draw_angle_arc(frame, vertex, angle, color, radius=28):
    cv2.putText(frame, f"{angle:.0f}°",
                (int(vertex[0]) + radius + 2, int(vertex[1]) - radius + 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

def draw_rounded_rect(img, x1, y1, x2, y2, color, radius=10, thickness=-1, alpha=0.6):
    overlay = img.copy()
    cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), color, thickness)
    cv2.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius), color, thickness)
    for cx, cy in [(x1+radius, y1+radius), (x2-radius, y1+radius),
                   (x1+radius, y2-radius), (x2-radius, y2-radius)]:
        cv2.circle(overlay, (cx, cy), radius, color, thickness)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

# ─────────────────────────────────────────────
#  Ana Uygulama Sınıfı
# ─────────────────────────────────────────────

class PullupCounter:
    def __init__(self, source=0, rotate_code=None, flip_horizontal=False, enhance=False):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"[HATA] YOLO modeli bulunamadı: {MODEL_PATH}")

        print("[*] YOLOv8n-pose modeli yükleniyor...")
        self.model = YOLO(str(MODEL_PATH))
        
        resolved_source = resolve_input_source(source)
        
        # ── Video dosyası mı, yoksa canlı kaynak mı? ──────────────
        self.is_video = is_video_file(resolved_source)
        
        # Dosya yoluysa kontrolü yap
        if self.is_video and isinstance(resolved_source, str):
            if not os.path.exists(resolved_source):
                raise FileNotFoundError(f"[HATA] Video dosyası bulunamadı: {resolved_source}")
            print(f"[*] Video dosyası detected: {resolved_source}")
        
        print(f"[*] Kaynak açılıyor: {resolved_source}")
        self.cap = cv2.VideoCapture(resolved_source)
        
        # VideoCapture başarı kontrol
        if not self.cap.isOpened():
            raise RuntimeError(f"[HATA] Kaynak açılamadı: {source}")
        
        print("[*] Kaynak başarıyla açıldı")
        
        # Video dosyası değilse: buffer boyutunu ayarla (kamera için)
        if not self.is_video:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 30)  # Video için daha büyük buffer
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        if self.is_video:
            total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps   = self.cap.get(cv2.CAP_PROP_FPS) or 30
            dur   = total / fps if fps > 0 else 0
            print(f"[*] Video modu: {total} kare, {fps:.1f} FPS, ~{dur:.1f}s")
        
        if enhance:
            print("[*] Frame enhancement AÇIK – kontrast ve kenarlar belirginleştirilecek")
        
        # Yönlendirme ayarları
        self.rotate_code      = rotate_code
        self.flip_horizontal  = flip_horizontal
        self.enhance          = enhance

        # ── Thread'li frame okuma (sadece kamera için) ──────────────
        self.latest_frame   = None
        self.frame_lock     = threading.Lock()
        self.video_ended    = False
        self.use_threading  = not self.is_video  # Video değilse thread kullan
        
        if self.use_threading:
            self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.capture_thread.start()
            
            # İlk frame'i almayı bekle
            print("[*] İlk frame'i yükleniyor...")
            start_wait = time.time()
            while self.latest_frame is None and (time.time() - start_wait) < 5:
                time.sleep(0.05)
            
            if self.latest_frame is None:
                raise RuntimeError("[HATA] İlk frame alınamadı!")
            
            print("[*] İlk frame başarıyla alındı")
        else:
            # Video dosyası: direkt oku
            print("[*] Video dosyası sequential okumaya hazır")

        # Görselleştirme
        self.show_mesh = True

        # State machine
        self.state            = State.HANGING
        self.state_start_time = time.time()

        # Sayaçlar
        self.rep_count  = 0
        self.set_number = 1

        # Set geçmişi
        self.current_set: list[dict] = []
        self.all_sets:    list[list[dict]] = []

        # Açı geçmişi
        self.left_angle_buf  = deque(maxlen=7)
        self.right_angle_buf = deque(maxlen=7)

        # Durum geçişleri için debounce
        self.state_change_time = time.time()
        self.state_change_cooldown = 0.15

        # Tempo
        self.asc_start_time  = None
        self.desc_start_time = None
        self.last_rep_tempo  = None

        # Omuz asimetrisi
        self.shoulder_asym_buf = deque(maxlen=10)

        # Boyun eşiği
        self.neck_y_history = deque(maxlen=60)
        self.wrist_y_low    = None

        # Yarım tekrar uyarısı
        self.rom_warning = False

    # ── Thread'li Kamera / Video Okuma ────────
    def _capture_loop(self):
        """
        Canlı kamera için thread'li frame okuma.
        Kamera kaybı geçiciyse (ret=False) thread döngüde kalır.
        """
        consecutive_failures = 0
        max_consecutive_failures = 15
        
        while True:
            ret, frame = self.cap.read()

            if not ret:
                consecutive_failures += 1
                if consecutive_failures % 5 == 0:  # Her 5'te bir log
                    print(f"[!] Frame okunamadı ({consecutive_failures}/{max_consecutive_failures})")
                
                time.sleep(0.05)
                
                if consecutive_failures >= max_consecutive_failures:
                    print("[!] Kamera okuma başarısızlığı – stream sona erdi")
                    self.video_ended = True
                    break
                continue
            
            # Başarılı okuma
            consecutive_failures = 0
            
            with self.frame_lock:
                self.latest_frame = frame

    # ── Kalibrasyon ───────────────────────────
    def calibrate(self, kps):
        """Kalibrasyon: boyun referans noktası ve bilek minimum Y'si kaydedilir"""
        neck = neck_point(kps)
        self.neck_y_history.append(neck[1])
        
        # Bileklerin minimum Y'sini bul (katı confidence ile)
        lw = kps[KP["left_wrist"]]
        rw = kps[KP["right_wrist"]]
        
        if lw[2] > 0.35 and rw[2] > 0.35:
            avg_wrist_y = (lw[1] + rw[1]) / 2
            if self.wrist_y_low is None or avg_wrist_y < self.wrist_y_low:
                self.wrist_y_low = avg_wrist_y

    def neck_threshold(self):
        """Boyun kalibrasyon eşiğini hesapla (daha katı)"""
        if self.wrist_y_low is not None:
            return self.wrist_y_low + 40
        if len(self.neck_y_history) > 15:  # 15 frame sonra güvenilir
            return np.percentile(self.neck_y_history, 20)
        return None

    # ── State Machine ─────────────────────────
    def _pose_confident(self, kps, thr=0.35):
        required = [
            KP["left_shoulder"], KP["right_shoulder"],
            KP["left_elbow"], KP["right_elbow"],
            KP["left_wrist"], KP["right_wrist"],
        ]
        return all(kps[idx][2] > thr for idx in required)

    def _ensure_results_dir(self):
        RESULTS_DIR.mkdir(exist_ok=True)
        return RESULTS_DIR

    def _save_analysis_artifacts(self, fig, data, title):
        results_dir = self._ensure_results_dir()
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_title = re.sub(r"[^A-Za-z0-9._-]+", "_", title).strip("_") or "analysis"

        png_path = results_dir / f"{safe_title}_{stamp}.png"
        csv_path = results_dir / f"{safe_title}_{stamp}.csv"
        txt_path = results_dir / f"{safe_title}_{stamp}.txt"

        if data:
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "rep", "left_angle", "right_angle", "angle_diff",
                    "asc_dur", "desc_dur", "shoulder_asym", "rom_warning"
                ])
                writer.writeheader()
                for item in data:
                    writer.writerow({
                        "rep": item["rep"],
                        "left_angle": item["left_angle"],
                        "right_angle": item["right_angle"],
                        "angle_diff": item["angle_diff"],
                        "asc_dur": item["asc_dur"],
                        "desc_dur": item["desc_dur"],
                        "shoulder_asym": item["shoulder_asym"],
                        "rom_warning": item["rom_warning"],
                    })

            avg_diff = np.mean([d["angle_diff"] for d in data]) if data else 0
            with txt_path.open("w", encoding="utf-8") as handle:
                handle.write(f"Analiz: {title}\n")
                handle.write(f"Tekrar sayisi: {len(data)}\n")
                handle.write(f"Ortalama asimetri: {avg_diff:.1f}°\n")

        fig.savefig(png_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)

        return png_path, csv_path, txt_path

    def update_state(self, kps, left_angle, right_angle):
        if not self._pose_confident(kps):
            return

        neck   = neck_point(kps)
        neck_y = neck[1]
        thr    = self.neck_threshold()
        avg_angle = (left_angle + right_angle) / 2

        ls = kps[KP["left_shoulder"]]
        rs = kps[KP["right_shoulder"]]
        
        # Omuz asimetrisi (sadece güvenilir omuzlar)
        if conf_ok_strict(kps, KP["left_shoulder"], KP["right_shoulder"], thr=0.35):
            self.shoulder_asym_buf.append(abs(float(ls[1]) - float(rs[1])))

        rom_min_angle = 40
        prev_state    = self.state

        if self.state == State.HANGING:
            if avg_angle > 110 and self.is_moving_up(kps):
                self.state = State.ASCENDING
                self.asc_start_time = time.time()
        elif self.state == State.ASCENDING:
            if thr is not None and neck_y < thr:
                self.state = State.TOP
                self.rom_warning = (avg_angle > rom_min_angle + 20)
        elif self.state == State.TOP:
            if self.is_moving_down(kps):
                self.state = State.DESCENDING
                self.desc_start_time = time.time()
        elif self.state == State.DESCENDING:
            if avg_angle > 120:
                self.state = State.HANGING
                self._record_rep(left_angle, right_angle, kps)

        if prev_state != self.state:
            now = time.time()
            if now - self.state_change_time < self.state_change_cooldown:
                self.state = prev_state
            else:
                self.state_change_time = now
                self.state_start_time = now

    def is_moving_up(self, kps):
        if len(self.neck_y_history) < 5:
            return False
        recent = list(self.neck_y_history)[-5:]
        return recent[-1] < recent[0] - 4

    def is_moving_down(self, kps):
        if len(self.neck_y_history) < 5:
            return False
        recent = list(self.neck_y_history)[-5:]
        return recent[-1] > recent[0] + 4

    def _record_rep(self, left_angle, right_angle, kps):
        self.rep_count += 1
        asc_dur  = (time.time() - self.asc_start_time)  if self.asc_start_time  else None
        desc_dur = (time.time() - self.desc_start_time) if self.desc_start_time else None
        self.last_rep_tempo = (asc_dur, desc_dur)
        shoulder_asym_avg = np.mean(self.shoulder_asym_buf) if self.shoulder_asym_buf else 0
        self.current_set.append({
            "rep":           self.rep_count,
            "left_angle":    left_angle,
            "right_angle":   right_angle,
            "angle_diff":    abs(left_angle - right_angle),
            "asc_dur":       asc_dur,
            "desc_dur":      desc_dur,
            "shoulder_asym": shoulder_asym_avg,
            "rom_warning":   self.rom_warning,
        })
        self.asc_start_time  = None
        self.desc_start_time = None
        self.shoulder_asym_buf.clear()

    # ── Grafik ────────────────────────────────
    def show_graph(self, set_data=None, title=None):
        data = set_data or self.current_set
        if not data:
            print("[!] Gösterilecek veri yok.")
            return

        reps       = [d["rep"]           for d in data]
        l_angles   = [d["left_angle"]    for d in data]
        r_angles   = [d["right_angle"]   for d in data]
        angle_diff = [d["angle_diff"]    for d in data]
        asc_durs   = [d["asc_dur"]  or 0 for d in data]
        desc_durs  = [d["desc_dur"] or 0 for d in data]
        sh_asym    = [d["shoulder_asym"] for d in data]

        fig = plt.figure(figsize=(14, 9), facecolor="#0f0f1a")
        fig.suptitle(title or f"Set {self.set_number} Analizi",
                     color="white", fontsize=16, fontweight="bold")
        gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.4)

        def style_ax(ax, xlabel, ylabel):
            ax.set_facecolor("#1a1a2e")
            ax.tick_params(colors="lightgrey")
            ax.set_xlabel(xlabel, color="lightgrey", fontsize=9)
            ax.set_ylabel(ylabel, color="lightgrey", fontsize=9)
            ax.spines[:].set_color("#333355")
            ax.grid(color="#222244", linestyle="--", linewidth=0.6)

        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(reps, l_angles, "o-", color="#3296ff", label="Sol dirsek", linewidth=2)
        ax1.plot(reps, r_angles, "o-", color="#ff6432", label="Sağ dirsek", linewidth=2)
        ax1.axhline(y=90, color="yellow", linestyle=":", linewidth=1, alpha=0.6)
        ax1.set_title("Dirsek Açıları", color="white", fontsize=10)
        ax1.legend(fontsize=8, facecolor="#1a1a2e", labelcolor="white")
        style_ax(ax1, "Tekrar", "Açı (°)")

        ax2 = fig.add_subplot(gs[0, 1])
        bar_colors = ["#ff3232" if d > 15 else "#32ff96" for d in angle_diff]
        ax2.bar(reps, angle_diff, color=bar_colors, width=0.6)
        ax2.axhline(y=15, color="yellow", linestyle="--", linewidth=1, label="Eşik (15°)")
        ax2.set_title("Dirsek Asimetrisi", color="white", fontsize=10)
        ax2.legend(fontsize=8, facecolor="#1a1a2e", labelcolor="white")
        style_ax(ax2, "Tekrar", "Fark (°)")

        ax3 = fig.add_subplot(gs[0, 2])
        x_idx = np.arange(len(reps))
        w = 0.35
        ax3.bar(x_idx - w/2, asc_durs,  width=w, color="#a050ff", label="Çıkış (s)")
        ax3.bar(x_idx + w/2, desc_durs, width=w, color="#ff50a0", label="İniş (s)")
        ax3.set_xticks(x_idx)
        ax3.set_xticklabels(reps)
        ax3.set_title("Tempo", color="white", fontsize=10)
        ax3.legend(fontsize=8, facecolor="#1a1a2e", labelcolor="white")
        style_ax(ax3, "Tekrar", "Süre (sn)")

        ax4 = fig.add_subplot(gs[1, 0])
        ax4.plot(reps, sh_asym, "o-", color="#ffcc00", linewidth=2)
        ax4.axhline(y=20, color="#ff5050", linestyle="--", linewidth=1, label="Uyarı eşiği")
        ax4.set_title("Omuz Asimetrisi", color="white", fontsize=10)
        ax4.legend(fontsize=8, facecolor="#1a1a2e", labelcolor="white")
        style_ax(ax4, "Tekrar", "Piksel farkı")

        ax5 = fig.add_subplot(gs[1, 1:])
        ax5.axis("off")
        comments = self._generate_comments(data)
        ax5.set_title("Analiz Yorumu", color="white", fontsize=10, loc="left")
        for i, (icon, txt) in enumerate(comments):
            ax5.text(0.02, 0.88 - i * 0.18, f"{icon}  {txt}",
                     transform=ax5.transAxes,
                     color="white", fontsize=10, verticalalignment="top", wrap=True)

        plot_title = title or f"Set {self.set_number} Analizi"
        png_path, csv_path, txt_path = self._save_analysis_artifacts(fig, data, plot_title)
        print(f"[*] Grafik kaydedildi: {png_path}")
        print(f"[*] CSV kaydedildi: {csv_path}")
        print(f"[*] Metin raporu kaydedildi: {txt_path}")
        plt.show()

    def _generate_comments(self, data):
        comments = []
        if not data:
            return comments
        avg_diff = np.mean([d["angle_diff"] for d in data])
        avg_sh   = np.mean([d["shoulder_asym"] for d in data])
        rom_warn = sum(1 for d in data if d["rom_warning"])
        asc_list  = [d["asc_dur"]  for d in data if d["asc_dur"]]
        desc_list = [d["desc_dur"] for d in data if d["desc_dur"]]
        avg_asc   = np.mean(asc_list)  if asc_list  else 0
        avg_desc  = np.mean(desc_list) if desc_list else 0

        if avg_diff < 8:
            comments.append(("OK", f"Dirsek simetrisi mükemmel (ort. {avg_diff:.1f}°)"))
        elif avg_diff < 15:
            comments.append(("WARN", f"Hafif dirsek asimetrisi (ort. {avg_diff:.1f}°) – gözlemleyin"))
        else:
            comments.append(("ERR", f"Belirgin asimetri (ort. {avg_diff:.1f}°) – dominant kol aşırı yükleniyor!"))

        if avg_sh < 15:
            comments.append(("OK", "Omuzlar dengeli çalışıyor"))
        elif avg_sh < 30:
            comments.append(("WARN", "Orta düzey omuz asimetrisi – karşı tarafa dikkat"))
        else:
            comments.append(("ERR", "Ciddi omuz asimetri! Yaralanma riski olabilir"))

        if rom_warn == 0:
            comments.append(("OK", "Tam hareket açıklığı (ROM) tüm tekrarlarda sağlandı"))
        else:
            comments.append(("WARN", f"{rom_warn} tekrarda tam ROM sağlanamadı – tam indiğinizden emin olun"))

        if avg_asc > 0 and avg_desc > 0:
            ratio = avg_desc / avg_asc
            if ratio < 0.7:
                comments.append(("WARN", f"İniş çok hızlı ({avg_desc:.1f}s). Eksantrik fazı yavaşlatın"))
            elif ratio > 1.5:
                comments.append(("OK", f"İyi eksantrik kontrol (çıkış {avg_asc:.1f}s, iniş {avg_desc:.1f}s)"))
            else:
                comments.append(("OK", f"Tempo dengeli (çıkış {avg_asc:.1f}s, iniş {avg_desc:.1f}s)"))
        return comments

    # ── Çizim ─────────────────────────────────
    def draw_skeleton(self, frame, kps):
        if not self.show_mesh:
            return
        
        # Head region'ı daha katı kontrol et
        head_edges = [
            (KP["nose"], KP["left_ear"]),
            (KP["nose"], KP["right_ear"]),
            (KP["left_ear"], KP["left_shoulder"]),
            (KP["right_ear"], KP["right_shoulder"]),
        ]
        
        body_edges = [
            (KP["left_shoulder"], KP["right_shoulder"]),
            (KP["left_shoulder"], KP["left_elbow"]),
            (KP["right_shoulder"], KP["right_elbow"]),
            (KP["left_elbow"], KP["left_wrist"]),
            (KP["right_elbow"], KP["right_wrist"]),
            (KP["left_shoulder"], KP["left_hip"]),
            (KP["right_shoulder"], KP["right_hip"]),
            (KP["left_hip"], KP["right_hip"]),
            (KP["left_hip"], KP["left_knee"]),
            (KP["right_hip"], KP["right_knee"]),
            (KP["left_knee"], KP["left_ankle"]),
            (KP["right_knee"], KP["right_ankle"]),
        ]
        
        # Başa bağlanan kenarlar için daha katı kontrol
        for i, j in head_edges:
            if kps[i][2] > 0.4 and kps[j][2] > 0.4:  # 0.4 threshold
                cv2.line(frame,
                         (int(kps[i][0]), int(kps[i][1])),
                         (int(kps[j][0]), int(kps[j][1])),
                         COLOR["skeleton"], 2, cv2.LINE_AA)
        
        # Vücut kenarları normal threshold
        for i, j in body_edges:
            if kps[i][2] > 0.25 and kps[j][2] > 0.25:
                cv2.line(frame,
                         (int(kps[i][0]), int(kps[i][1])),
                         (int(kps[j][0]), int(kps[j][1])),
                         COLOR["skeleton"], 2, cv2.LINE_AA)
        
        # Keypoints çizimi
        for idx in range(17):
            if kps[idx][2] > 0.2:
                pt = (int(kps[idx][0]), int(kps[idx][1]))
                cv2.circle(frame, pt, 5, COLOR["joint"],    -1, cv2.LINE_AA)
                cv2.circle(frame, pt, 7, COLOR["skeleton"],  1, cv2.LINE_AA)

    def draw_arm_angles(self, frame, kps, left_angle, right_angle):
        # Sol kolun açısı
        if conf_ok_strict(kps, KP["left_shoulder"], KP["left_elbow"], KP["left_wrist"], thr=0.35):
            elbow = kps[KP["left_elbow"]]
            cv2.circle(frame, (int(elbow[0]), int(elbow[1])), 12, COLOR["left_arm"], 2)
            draw_angle_arc(frame, elbow, left_angle, COLOR["left_arm"])
        
        # Sağ kolun açısı
        if conf_ok_strict(kps, KP["right_shoulder"], KP["right_elbow"], KP["right_wrist"], thr=0.35):
            elbow = kps[KP["right_elbow"]]
            cv2.circle(frame, (int(elbow[0]), int(elbow[1])), 12, COLOR["right_arm"], 2)
            draw_angle_arc(frame, elbow, right_angle, COLOR["right_arm"])
        
        # Boyun noktası (artık daha robust hesaplanıyor)
        neck = neck_point(kps)
        cv2.circle(frame, (int(neck[0]), int(neck[1])), 8, COLOR["neck"], -1)
        cv2.putText(frame, "BOYUN", (int(neck[0]) + 10, int(neck[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR["neck"], 1, cv2.LINE_AA)

    def draw_hud(self, frame, left_angle, right_angle, h, w):
        draw_rounded_rect(frame, 10, 10, 220, 160, (20, 20, 40), radius=12, alpha=0.75)

        state_color = {
            State.HANGING:    (100, 100, 200),
            State.ASCENDING:  (50,  200, 50),
            State.TOP:        (200, 200, 50),
            State.DESCENDING: (200, 100, 50),
        }.get(self.state, COLOR["text"])

        cv2.putText(frame, "TEKRAR", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR["dim"], 1)
        cv2.putText(frame, str(self.rep_count), (20, 90),
                    cv2.FONT_HERSHEY_DUPLEX, 2.2, COLOR["count"], 3, cv2.LINE_AA)
        cv2.putText(frame, f"SET  {self.set_number}", (110, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR["text"], 1)
        cv2.putText(frame, self.state, (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, state_color, 1, cv2.LINE_AA)

        draw_rounded_rect(frame, w - 200, 10, w - 10, 130, (20, 20, 40), radius=12, alpha=0.75)
        cv2.putText(frame, "SOL", (w - 190, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR["left_arm"], 1)
        cv2.putText(frame, f"{left_angle:.0f}°", (w - 190, 65),
                    cv2.FONT_HERSHEY_DUPLEX, 1.1, COLOR["left_arm"], 2, cv2.LINE_AA)
        cv2.putText(frame, "SAG", (w - 190, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR["right_arm"], 1)
        cv2.putText(frame, f"{right_angle:.0f}°", (w - 190, 120),
                    cv2.FONT_HERSHEY_DUPLEX, 1.1, COLOR["right_arm"], 2, cv2.LINE_AA)

        diff     = abs(left_angle - right_angle)
        diff_col = COLOR["warning"] if diff > 15 else COLOR["ok"]

        draw_rounded_rect(frame, 10, h - 60, w - 10, h - 10,
                          (20, 20, 40), radius=10, alpha=0.7)

        if self.last_rep_tempo:
            a, d = self.last_rep_tempo
            tempo_txt = f"Tempo — Cikis: {a:.1f}s  Inis: {d:.1f}s" if a and d else "Tempo: —"
        else:
            tempo_txt = "Tempo: —"

        cv2.putText(frame, tempo_txt, (20, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR["text"], 1, cv2.LINE_AA)
        cv2.putText(frame, f"Asimetri: {diff:.0f}°", (w - 200, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, diff_col, 1, cv2.LINE_AA)

        if self.rom_warning:
            cv2.putText(frame, "! TAM ASINMADI - ROM EKSIK",
                        (w // 2 - 180, h - 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR["warning"], 2, cv2.LINE_AA)

        # Video modu etiketi
        if self.is_video:
            cv2.putText(frame, "VIDEO MODU",
                        (w // 2 - 55, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1, cv2.LINE_AA)

        flip_label = "ACIK" if self.flip_horizontal else "KAPALI"
        cv2.putText(frame, f"[M] Mesh: {'ACIK' if self.show_mesh else 'KAPALI'}  [F] Flip: {flip_label}",
                    (10, h - 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLOR["dim"], 1)
        cv2.putText(frame, "[R] Yeni Set   [G] Grafik   [Q] Cikis",
                    (10, h - 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR["dim"], 1)

    # ── Ana Döngü ─────────────────────────────
    def run(self):
        if self.is_video:
            print("[*] Video analizi başlatılıyor...")
            print("[*] İlk 3 saniye kalibrasyon için kullanılacak.")
            calibration_duration = 3.0  # Kalibrasyon süresi (saniye)
            calibration_start_time = time.time()
        else:
            print("[*] Kamera başlatılıyor... (Q ile çık)")
            print("[*] İlk 3-5 saniye asılı bekleyin – kalibrasyon yapılıyor.")
            print("[*] Görüntü hâlâ ters görünüyorsa F tuşuna basın.")
            calibration_start_time = time.time()

        calibration_mode = True
        frame_count = 0

        while True:
            frame = None
            
            # ── Frame alma (thread veya sequential) ───────────────
            if self.use_threading:
                # Kamera: thread'ten al
                if self.video_ended:
                    print("[*] Kamera kapalı – işlem sonlandırılıyor...")
                    break
                
                with self.frame_lock:
                    if self.latest_frame is None:
                        time.sleep(0.01)
                        continue
                    frame = self.latest_frame.copy()
            else:
                # Video: direkt oku
                ret, frame = self.cap.read()
                
                if not ret:
                    print("[*] Video sonu – işlem tamamlandı.")
                    self.video_ended = True
                    # Son frame işlenmiş, çık
                    break
                
                frame_count += 1
                if frame_count % 30 == 0:  # Her 30 frame'de
                    current_fps = 30.0 * frame_count / max(time.time() - calibration_start_time, 1)
                    print(f"[*] Frame {frame_count} işleniyor ({current_fps:.1f} FPS)")

            if frame is None:
                time.sleep(0.01)
                continue

            # Kalibrasyon modunu güncelle
            current_time = time.time()
            if calibration_mode and (current_time - calibration_start_time) >= 3.0:
                calibration_mode = False
                print("[*] Kalibrasyon tamamlandı – tekrar sayımı başladı!")
                self.state = State.HANGING
                self.rep_count = 0
                self.current_set.clear()

            # ── Yönlendirme ───────────────────────────────────────
            frame = apply_orientation(frame,
                                      rotate_code=self.rotate_code,
                                      flip_horizontal=self.flip_horizontal)
            
            # ── Frame ön işleme (düşük kalite videolar için) ──────
            frame = preprocess_frame(frame, enhance=self.enhance)
            
            h, w = frame.shape[:2]

            # ── YOLOv8 Pose çıkarımı ──────────────────────────────
            results = self.model(frame, verbose=False, conf=0.5)

            kps = None
            if results and results[0].keypoints is not None:
                kp_data = results[0].keypoints.data
                if len(kp_data) > 0:
                    boxes = results[0].boxes.xyxy.cpu().numpy()
                    areas = [(b[2]-b[0])*(b[3]-b[1]) for b in boxes]
                    if areas:
                        best = int(np.argmax(areas))
                        kps  = kp_data[best].cpu().numpy()

            left_angle  = 90.0
            right_angle = 90.0

            if kps is not None:
                if calibration_mode:
                    # Kalibrasyon modunda: sadece kalibrasyon
                    self.calibrate(kps)
                    self.neck_y_history.append(neck_point(kps)[1])
                    if frame_count % 30 == 0:
                        print(f"[CAL] boyun_y={neck_point(kps)[1]:.0f}, bilekler_min={self.wrist_y_low}")
                else:
                    # Normal mod: tam analiz
                    self.calibrate(kps)
                    self.neck_y_history.append(neck_point(kps)[1])

                    if conf_ok_strict(kps, KP["left_shoulder"], KP["left_elbow"], KP["left_wrist"], thr=0.35):
                        self.left_angle_buf.append(angle_3pts(
                            kps[KP["left_shoulder"]][:2],
                            kps[KP["left_elbow"]][:2],
                            kps[KP["left_wrist"]][:2]
                        ))
                    if conf_ok_strict(kps, KP["right_shoulder"], KP["right_elbow"], KP["right_wrist"], thr=0.35):
                        self.right_angle_buf.append(angle_3pts(
                            kps[KP["right_shoulder"]][:2],
                            kps[KP["right_elbow"]][:2],
                            kps[KP["right_wrist"]][:2]
                        ))

                    if self.left_angle_buf:
                        left_angle  = np.mean(self.left_angle_buf)
                    if self.right_angle_buf:
                        right_angle = np.mean(self.right_angle_buf)

                    self.update_state(kps, left_angle, right_angle)
                    if frame_count % 30 == 0:
                        print(f"State: {self.state} | neck_y: {neck_point(kps)[1]:.0f} "
                              f"| thr: {self.neck_threshold()} "
                              f"| avg_angle: {(left_angle+right_angle)/2:.0f}")

                self.draw_skeleton(frame, kps)
                self.draw_arm_angles(frame, kps, left_angle, right_angle)

            self.draw_hud(frame, left_angle, right_angle, h, w)

            # Kalibrasyon modunda bilgilendir
            if calibration_mode:
                remaining = int(3.0 - (time.time() - calibration_start_time))
                cv2.putText(frame, f"KALİBRASYON: {remaining}s kaldi",
                            (w // 2 - 150, h // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2, cv2.LINE_AA)

            display = cv2.resize(frame, (405, int(405 * h / w)))
            cv2.imshow("Barfiks Sayar", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('m'):
                self.show_mesh = not self.show_mesh
            elif key == ord('f'):
                self.flip_horizontal = not self.flip_horizontal
                print(f"[*] Flip: {'AÇIK' if self.flip_horizontal else 'KAPALI'}")
            elif key == ord('r'):
                if self.current_set:
                    self.all_sets.append(list(self.current_set))
                    self.show_graph(self.current_set, title=f"Set {self.set_number} Analizi")
                self.current_set = []
                self.rep_count   = 0
                self.set_number += 1
                self.state       = State.HANGING
                print(f"[*] Yeni set başlatıldı: Set {self.set_number}")
            elif key == ord('g'):
                self.show_graph()

        # ── Çıkışta son set grafiği ───────────────────────────────
        if self.current_set:
            self.all_sets.append(list(self.current_set))

        self.cap.release()
        cv2.destroyAllWindows()

        if self.all_sets:
            print("\n" + "═" * 50)
            print("  İDMAN SONU RAPORU")
            print("═" * 50)
            for i, s in enumerate(self.all_sets, 1):
                avg_diff = np.mean([d["angle_diff"] for d in s])
                print(f"  Set {i}: {len(s)} tekrar | Ort. asimetri {avg_diff:.1f}°")
            print("═" * 50)
            for i, s in enumerate(self.all_sets, 1):
                self.show_graph(s, title=f"Set {i} Analizi (Final)")


# ─────────────────────────────────────────────
#  Giriş Noktası
# ─────────────────────────────────────────────

ROTATE_MAP = {
    "90":    cv2.ROTATE_90_CLOCKWISE,
    "90cw":  cv2.ROTATE_90_CLOCKWISE,
    "90ccw": cv2.ROTATE_90_COUNTERCLOCKWISE,
    "180":   cv2.ROTATE_180,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Barfiks Sayar – YOLOv8 Pose")
    parser.add_argument("--source", default=0,
                        help="Kamera index (0,1,...), IP kamera URL'i veya video dosyası (.mp4, .avi, ...)")
    parser.add_argument("--flip", action="store_true",
                        help="Başlangıçta yatay flip uygula (webcam ayna efekti için)")
    parser.add_argument("--rotate", default=None,
                        choices=["90", "90cw", "90ccw", "180"],
                        help="Görüntüyü döndür: 90 / 90cw / 90ccw / 180")
    parser.add_argument("--enhance", action="store_true",
                        help="Frame enhancement açık: kontrast ve kenarları belirginleştir (düşük kalite videolar için)")
    args = parser.parse_args()

    source = args.source
    if source != 0:
        try:
            source = int(source)
        except ValueError:
            pass  # string (URL veya dosya yolu) olarak bırak

    rotate_code = ROTATE_MAP.get(args.rotate) if args.rotate else None

    try:
        app = PullupCounter(source=source,
                            rotate_code=rotate_code,
                            flip_horizontal=args.flip,
                            enhance=args.enhance)
        app.run()
    except FileNotFoundError as e:
        print(f"\n[HATA] {e}")
        print("[*] Lütfen video dosyasının yolunu kontrol edin ve çalıştırın:")
        print(f"   python pullup_counter.py --source /tam/yol/video.mp4")
    except RuntimeError as e:
        print(f"\n[HATA] {e}")
        print("[*] Video dosyası oynatılamıyor. Şu adımları deneyin:")
        print("   1. Video formatını kontrol edin (.mp4, .avi, .mov, vb)")
        print("   2. Video çözünürlüğünü kontrol edin (1280x720 ve üzeri önerilir)")
        print("   3. FFmpeg veya codec desteğini kontrol edin")
        print("   4. Kaynakları kontrol etmek için VLC veya benzeri programla açın")
        print("   5. Düşük kalite videolar için --enhance flag'ini kullanın:")
        print("      python pullup_counter.py --source video.mp4 --enhance")
    except Exception as e:
        print(f"\n[HATA] Beklenmeyen hata: {e}")
        import traceback
        traceback.print_exc()