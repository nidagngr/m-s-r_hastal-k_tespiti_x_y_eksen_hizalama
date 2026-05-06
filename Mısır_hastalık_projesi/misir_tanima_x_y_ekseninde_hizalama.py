# misir_tanima_x_y_ekseninde_hizalama.py
# -------------------------------------------------------------------------
# AMAÇ: Mısır bitkisini sahada ayırt et, whorl/orta noktayı bul, X+Y hizala,
#       (opsiyonel) hastalık etiketini yaz. Otları dışla (çift prototip + şekil filtresi).
#       >>> Optimize: sıcak kare işleme, N-karede bir ağır işler, downscale.
#       >>> Güncellendi: EfficientNet ön-işleme + merkez odaklı hastalık patch'i + opsiyonel debug kaydı
#       >>> Ek: Sağlıklı karar kuralları + çoğunluk oylaması (false-positive azaltma)
# -------------------------------------------------------------------------

import os, glob, math, argparse, time
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from collections import deque

# ======== ML (Kapı + Hastalık) ========
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mbv2_preprocess
from tensorflow.keras.models import load_model
# --- EfficientNet ön-işleme (hastalık modeli için gerekli olabilir)
try:
    from tensorflow.keras.applications.efficientnet import preprocess_input as eff_preprocess
except Exception:
    eff_preprocess = None  # TF sürümüne göre olmayabilir

# ---------------- Parametreler ----------------
# Işığa dayanıklı maske: HSV(yeşil+sarı) + adaptif ExG + morfoloji
HSV_GREEN_LOW  = (30, 40, 25)
HSV_GREEN_HIGH = (95,255,255)
HSV_YELL_LOW   = (15, 40, 25)
HSV_YELL_HIGH  = (40,255,255)
EXG_PCTL       = 88          # ExG için yüzdelik (adaptif)
EXG_MARGIN     = 12          # yüzdelikten düşülecek marj

CROP_RATIO     = 0.88        # merkezden kare ROI
MORPH_K        = (7,7)
MIN_AREA_FRAC  = 0.001       # gürültü eleme (ROI alanının %0.1'i altı atılır)

# Hedef Y satırı (bıçak hizası)
TARGET_Y_MODE       = "fixed"    # "center" veya "fixed"
TARGET_Y_FRACTION   = 0.65       # fixed ise: 0.0 üst, 1.0 alt

# Denetleyici (piksel modunda)
DEAD_BAND_X_PX      = 6
DEAD_BAND_Y_PX      = 8
Kp_x                = 0.04
Kp_y                = 0.05
X_ALIGN_GATE_PX     = 18

# Çapa tetik
ALIGN_X_PX          = 10
ALIGN_Y_PX          = 10
OPEN_FRAMES         = 6
CLOSE_FRAMES        = 3

AXIS_LINE_LEN       = 110

# --- Kapı (benzerlik) eşikleri ---
IMG_SIZE_GATE_DEFAULT = 160     # ↓ 224'ten 160'a
SIM_THR_DEFAULT       = 0.50
SIM_MARGIN_DEFAULT    = 0.10    # sim_corn - sim_weed ≥ margin
TOP_N_CONTOURS_DEFAULT= 2       # ↓ 5'ten 2'ye

# --- Şekil filtresi (ince otları ele) ---
R_NORM_MIN_DEFAULT     = 0.060  # r / sqrt(area) alt sınır
CENTER_OFF_FRAC_DEFAULT= 0.28   # iç tepe, bbox merkezinden çok sapmasın

# --- Hastalık modeli ---
IMG_SIZE_DISEASE_DEFAULT = 160  # istersen argümanla 224 yap
DEFAULT_LABELS = [
    "Yaprak Yanıklığı","Sap Çürüklüğü","Yaprak Sapı Çürüklüğü",
    "Ortak Pas Hastalığı","Gri Yaprak Lekesi","Sağlıklı (Yaprak)","Sağlıklı (Sap)"
]

# --- Hastalık karar eşikleri (False Positive azaltma) ---
DISEASE_PROB_MIN_DEFAULT = 0.60
HEALTHY_PROB_MIN_DEFAULT = 0.35
DISEASE_HEALTHY_MARGIN_DEFAULT = 0.12
HEALTHY_KEYWORDS = ("sağlıklı", "healthy")

# --------------- Yardımcılar: ROI, Maske, İç Çember ---------------
def center_crop(img, r=CROP_RATIO):
    h, w = img.shape[:2]
    s = int(min(h, w)*r)
    x1 = max(0, (w-s)//2); y1 = max(0, (h-s)//2)
    x2 = x1 + s; y2 = y1 + s
    return img[y1:y2, x1:x2], (x1,y1,x2,y2)

def make_mask(bgr):
    """HSV(yeşil+sarı) + adaptif ExG -> birleşik maske + konturlar"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m_g = cv2.inRange(hsv, np.array(HSV_GREEN_LOW), np.array(HSV_GREEN_HIGH))
    m_y = cv2.inRange(hsv, np.array(HSV_YELL_LOW ), np.array(HSV_YELL_HIGH))
    m_hsv = cv2.bitwise_or(m_g, m_y)

    b,g,r = cv2.split(bgr.astype(np.int16))
    exg = 2*g - r - b
    thr = int(np.percentile(exg, EXG_PCTL)) - EXG_MARGIN
    m_exg = (exg > thr).astype(np.uint8)*255

    mask = cv2.bitwise_or(m_hsv, m_exg)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_K)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k, iterations=1)
    cnts,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    H,W = mask.shape; area_min = int(MIN_AREA_FRAC*H*W)
    kept=[c for c in cnts if cv2.contourArea(c) >= area_min]
    return mask, kept

def largest_inscribed_center(contour):
    """Kontur içinde distance transform tepe noktası ve yarıçap (px)."""
    x,y,w,h = cv2.boundingRect(contour)
    sub = np.zeros((h,w), np.uint8)
    c2 = contour.copy()
    c2[:,0,0] -= x; c2[:,0,1] -= y
    cv2.drawContours(sub,[c2],-1,255,thickness=cv2.FILLED)
    sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)), iterations=1)
    dist = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
    _, maxVal, _, maxLoc = cv2.minMaxLoc(dist)
    cx, cy = x + maxLoc[0], y + maxLoc[1]
    return int(cx), int(cy), float(maxVal)

def refine_center_local(contour, cxR, cyR):
    """DT tepesini yerel pencere içinde ağırlıklı merkez ile rafine et."""
    x,y,w,h = cv2.boundingRect(contour)
    sub = np.zeros((h,w), np.uint8)
    c2 = contour.copy()
    c2[:,0,0] -= x; c2[:,0,1] -= y
    cv2.drawContours(sub,[c2],-1,255,thickness=cv2.FILLED)
    dist = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
    R = max(6, int(0.18*max(w,h)))
    cx0, cy0 = int(cxR - x), int(cyR - y)
    x0 = max(0, cx0 - R); x1 = min(w, cx0 + R + 1)
    y0 = max(0, cy0 - R); y1 = min(h, cy0 + R + 1)
    win = dist[y0:y1, x0:x1].astype(np.float32)
    if win.size == 0:
        return cxR, cyR
    W = win * win
    ys, xs = np.mgrid[y0:y1, x0:x1]
    denom = W.sum() + 1e-6
    cxw = (W * xs).sum() / denom
    cyw = (W * ys).sum() / denom
    return int(x + cxw), int(y + cyw)

def estimate_angle_deg(contour):
    pts = contour.reshape(-1,2).astype(np.float32)
    if len(pts) >= 5:
        mean, evecs, evals = cv2.PCACompute2(pts, mean=np.array([]))
        v = evecs[0]; return math.degrees(math.atan2(float(v[1]), float(v[0])))
    rect = cv2.minAreaRect(contour)
    (cx,cy),(w,h),theta = rect
    return float(theta if w < h else theta + 90)

# ---------------- Kapı (Gate): MobileNetV2 embedding ----------------
def build_gate_model(img_size=IMG_SIZE_GATE_DEFAULT):
    gate = MobileNetV2(weights='imagenet', include_top=False,
                       input_shape=(img_size, img_size, 3), pooling='avg')
    gate.trainable = False
    return gate

def embed_gate(gate_model, img_bgr: np.ndarray, img_size=IMG_SIZE_GATE_DEFAULT) -> np.ndarray:
    img = cv2.resize(img_bgr, (img_size, img_size)).astype(np.float32)
    x = mbv2_preprocess(img[None, ...])
    v = gate_model.predict(x, verbose=0)[0].astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-8)

def _collect_images(ref_dir: str, dataset_root: str) -> list:
    paths = []
    if ref_dir and os.path.isdir(ref_dir):
        for ext in ("*.jpg","*.jpeg","*.png","*.bmp"):
            paths += glob.glob(os.path.join(ref_dir, "**", ext), recursive=True)
    if (len(paths) < 20) and dataset_root and os.path.isdir(dataset_root):
        add = []
        for cls in os.listdir(dataset_root):
            cdir = os.path.join(dataset_root, cls)
            if not os.path.isdir(cdir): continue
            for ext in ("*.jpg","*.jpeg","*.png","*.bmp"):
                add += glob.glob(os.path.join(cdir, "**", ext), recursive=True)
        paths += add
    return list(dict.fromkeys(paths))

def build_prototype(gate_model, proto_path: str,
                    ref_dir: str, dataset_root: str,
                    img_size: int, force_rebuild: bool=False) -> np.ndarray:
    if (not force_rebuild) and proto_path and os.path.isfile(proto_path):
        return np.load(proto_path).astype(np.float32)
    paths = _collect_images(ref_dir, dataset_root)
    if len(paths) < 5:
        raise RuntimeError(f"Yeterli görsel yok: {ref_dir or '(yok)'} / {dataset_root or '(yok)'}")
    vecs = []
    for p in paths[:1500]:
        im = cv2.imread(p)
        if im is None: continue
        vecs.append(embed_gate(gate_model, im, img_size))
    mu = np.mean(np.stack(vecs, axis=0), axis=0)
    mu = mu / (np.linalg.norm(mu) + 1e-8)
    if proto_path:
        os.makedirs(os.path.dirname(proto_path) or ".", exist_ok=True)
        np.save(proto_path, mu)
    return mu

# ---------------- Hastalık sınıflandırma ----------------
def load_labels_file(path: str):
    if path and os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return [ln.strip() for ln in f if ln.strip()]
    return DEFAULT_LABELS

def load_disease_model(path: str):
    if not path:
        return None
    return load_model(path, compile=False)  # inference için compile gerekmez

def get_disease_preproc(kind: str):
    """kind: 'effnet', 'mbv2', 'none'"""
    k = (kind or "effnet").lower()
    if k == "mbv2":
        return lambda img: mbv2_preprocess(img[None, ...])
    if k == "none":
        return lambda img: (img[None, ...].astype(np.float32) / 255.0)
    # default effnet
    if eff_preprocess is None:
        # EfficientNet preprocess yoksa güvenli düşüş
        return lambda img: (img[None, ...].astype(np.float32) / 255.0)
    return lambda img: eff_preprocess(img[None, ...])

def get_healthy_indices(labels):
    idxs = []
    for i, name in enumerate(labels):
        nm = name.lower()
        if any(k in nm for k in HEALTHY_KEYWORDS):
            idxs.append(i)
    return idxs

def predict_disease(patch_bgr: np.ndarray, model, labels: list, img_size: int, preproc_fn,
                    healthy_idx=None, pmin=0.60, hmin=0.35, d_margin=0.12, merge_healthy=True):
    """Karar mantığı:
       - En yüksek sınıf 'sağlıklı'ysa: Sağlıklı
       - Değilse: p_top < pmin veya (p_top - p_healthy) < d_margin veya p_healthy ≥ hmin → Sağlıklı
       - Aksi: Hastalık adı
       Not: Model çıkış boyutu ile labels ve healthy_idx güvenli şekilde hizalanır.
    """
    if model is None or patch_bgr is None or patch_bgr.size == 0:
        return None, None

    img = cv2.resize(patch_bgr, (img_size, img_size)).astype(np.float32)
    x = preproc_fn(img)
    probs = model.predict(x, verbose=0)[0].astype(np.float32)

    n = int(probs.shape[0])

    # Labels'ı model çıkış boyutuna uydur
    if len(labels) != n:
        labels_aligned = [labels[i] if i < len(labels) else f"class_{i}" for i in range(n)]
    else:
        labels_aligned = labels

    # Sağlıklı indekslerini güvenli aralığa indir
    hidx = [i for i in (healthy_idx or []) if 0 <= i < n]

    idx_top = int(np.argmax(probs))
    p_top = float(probs[idx_top])

    p_healthy = float(probs[hidx].sum()) if len(hidx) else 0.0
    top_is_healthy = (idx_top in hidx)

    if top_is_healthy:
        return ("Sağlıklı" if merge_healthy else labels_aligned[idx_top],
                p_healthy if merge_healthy else p_top)

    if (p_top < pmin) or ((p_top - p_healthy) < d_margin) or (p_healthy >= hmin):
        return ("Sağlıklı", max(p_healthy, 1.0 - p_top))

    name = labels_aligned[idx_top] if idx_top < len(labels_aligned) else f"class_{idx_top}"
    return name, p_top


def select_center_patch(roi, cxR_core, cyR_core, best_r):
    """Whorl/çekirdek merkezinden kare patch seç (toprak girişini azaltır)."""
    side = int(max(40, min(160, 2.2 * (best_r if best_r and best_r > 1 else 40))))
    cxR, cyR = int(cxR_core), int(cyR_core)
    h, w = roi.shape[:2]
    x0 = max(0, cxR - side//2); x1 = min(w, cxR + side//2)
    y0 = max(0, cyR - side//2); y1 = min(h, cyR + side//2)
    if (x1 - x0) < 10 or (y1 - y0) < 10:
        return None
    return roi[y0:y1, x0:x1]

# ---------------- Türkçe yazı (Pillow) ----------------
_TR_FONT = None
def _get_tr_font(size=22):
    global _TR_FONT
    if _TR_FONT and getattr(_TR_FONT, "size", None) == size:
        return _TR_FONT
    for fp in [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf", "DejaVuSans.ttf"]:
        try:
            _TR_FONT = ImageFont.truetype(fp, size); return _TR_FONT
        except: pass
    _TR_FONT = ImageFont.load_default(); return _TR_FONT

def put_text_tr(bgr, text, org=(10,30), size=22, color=(0,255,0)):
    pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    draw.text(org, text, font=_get_tr_font(size), fill=(color[2],color[1],color[0],255))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

# ---------------- Denetim yardımcıları ----------------
def steer_from_dx(dx):
    if abs(dx) <= DEAD_BAND_X_PX: return 0.0
    return float(Kp_x*dx)

def throttle_from_dy(dy, dx):
    if abs(dy) <= DEAD_BAND_Y_PX: return 0.0
    gain = Kp_y * (0.4 if abs(dx) > X_ALIGN_GATE_PX else 1.0)
    return float(gain*dy)

# ---------------- Ana Döngü ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width",  type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)

    # Yeni hız kontrol argümanları
    ap.add_argument("--fps", type=int, default=30, help="Kamera hedef FPS (mümkün olduğunca)")
    ap.add_argument("--process_every_n", type=int, default=2, help="Ağır işleri her N karede bir çalıştır")
    ap.add_argument("--disease_every_n", type=int, default=6, help="Hastalık tahmin sıklığı")
    ap.add_argument("--downscale", type=float, default=0.75, help="İşlem için ölçek (1.0=orijinal)")

    # Gate / Prototip
    ap.add_argument("--gate_img_size", type=int, default=IMG_SIZE_GATE_DEFAULT, help="Kapı modeli giriş boyutu")
    ap.add_argument("--top_n_contours", type=int, default=TOP_N_CONTOURS_DEFAULT, help="Değerlendirilecek en büyük N kontur")
    ap.add_argument("--proto_path", type=str, default="corn_prototype.npy", help="Mısır prototip vektörü (.npy)")
    ap.add_argument("--corn_ref", type=str, default="corn_ref", help="Mısır referans klasörü")
    ap.add_argument("--dataset_corn_root", type=str, default="", help="(Ops.) Dataset kökü (mısır)")
    ap.add_argument("--weed_ref", type=str, default="", help="Yabancı ot referans klasörü")
    ap.add_argument("--dataset_weed_root", type=str, default="", help="(Ops.) Dataset kökü (weed)")
    ap.add_argument("--proto_weed", type=str, default="weed_prototype.npy", help="Weed prototip .npy")
    ap.add_argument("--force_rebuild_proto", action="store_true", help="Prototipleri sıfırdan üret")
    ap.add_argument("--sim_thr", type=float, default=SIM_THR_DEFAULT, help="Mısır kabul eşiği (0-1)")
    ap.add_argument("--sim_margin", type=float, default=SIM_MARGIN_DEFAULT, help="sim_corn - sim_weed marjı")
    ap.add_argument("--draw_sim", action="store_true", help="Kontur üstüne sim değerini yaz")

    # Şekil filtresi
    ap.add_argument("--rnorm_min", type=float, default=R_NORM_MIN_DEFAULT, help="r/sqrt(area) alt sınır")
    ap.add_argument("--center_off_frac", type=float, default=CENTER_OFF_FRAC_DEFAULT, help="Tepe sapma oranı")

    # Hastalık modeli
    ap.add_argument("--disease_model", type=str, default="", help="Mısır hastalığı modeli (.h5)")
    ap.add_argument("--labels", type=str, default="", help="Etiket dosyası (.txt, satır satır)")
    ap.add_argument("--disease_img_size", type=int, default=IMG_SIZE_DISEASE_DEFAULT, help="Hastalık modeli giriş boyutu")
    ap.add_argument("--disease_preproc", type=str, default="effnet", choices=["effnet","mbv2","none"],
                    help="Hastalık modelinde kullanılacak ön-işleme")
    ap.add_argument("--save_patches", action="store_true", help="Hastalık patch'lerini _dbg_patch klasörüne kaydet")

    # Yeni: Hastalık karar parametreleri + oylama
    ap.add_argument("--disease_prob_min", type=float, default=DISEASE_PROB_MIN_DEFAULT,
                    help="Hastalık kararı için minimum olasılık (p_top)")
    ap.add_argument("--healthy_prob_min", type=float, default=HEALTHY_PROB_MIN_DEFAULT,
                    help="Sağlıklı kararı için minimum toplam sağlıklı olasılığı")
    ap.add_argument("--disease_vs_healthy_margin", type=float, default=DISEASE_HEALTHY_MARGIN_DEFAULT,
                    help="Hastalık olasılığının sağlıklı toplamından en az bu kadar fazla olması gerekir")
    ap.add_argument("--disease_vote_win", type=int, default=3,
                    help="Hastalık etiketi için çoğunluk oylaması pencere boyutu (kare)")
    ap.add_argument("--disease_vote_req", type=int, default=2,
                    help="Bir etiketin kabulü için pencerede en az bu kadar tekrar gerekir")

    args = ap.parse_args()

    # Kamera
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # bazı backendlerde çalışmayabilir
    except:
        pass
    if not cap.isOpened():
        print("Kamera açılamadı."); return

    # Ölçek
    scale = max(0.3, min(1.0, args.downscale))

    # Gate modeli ve prototipler
    print("Gate modeli yükleniyor...")
    gate_model = build_gate_model(args.gate_img_size)
    print("Mısır prototip hazırlanıyor...")
    corn_mu = build_prototype(
        gate_model, args.proto_path, args.corn_ref, (args.dataset_corn_root or ""),
        img_size=args.gate_img_size, force_rebuild=args.force_rebuild_proto
    )
    weed_mu = None
    if args.weed_ref or args.dataset_weed_root:
        print("Weed prototip hazırlanıyor...")
        try:
            weed_mu = build_prototype(
                gate_model, args.proto_weed, args.weed_ref, (args.dataset_weed_root or ""),
                img_size=args.gate_img_size, force_rebuild=args.force_rebuild_proto
            )
        except Exception as e:
            print("Weed prototip oluşturulamadı:", e)

    # Hastalık modeli ve etiketler
    labels = load_labels_file(args.labels)
    disease_model = load_disease_model(args.disease_model)
    dimg = int(args.disease_img_size)
    preproc_fn = get_disease_preproc(args.disease_preproc)
    healthy_idx = get_healthy_indices(labels)

    if args.save_patches:
        os.makedirs("_dbg_patch", exist_ok=True)

    aligned_cnt = 0
    misaligned_cnt = 0
    hoe_open = False

    frame_id = 0
    best_prev = None  # (contour, (cx,cy), r, box, sim_c, sim_w)
    disease_votes = deque(maxlen=max(1, args.disease_vote_win))

    while True:
        # "Sıcak kare": buffer'ı ufak purge
        for _ in range(1):
            cap.grab()
        t0 = time.perf_counter()

        ok, frame = cap.read()
        if not ok: break
        frame_id += 1

        # Downscale'li "proc" üzerinde çalış
        H0, W0 = frame.shape[:2]
        if scale != 1.0:
            proc = cv2.resize(frame, (int(W0*scale), int(H0*scale)), interpolation=cv2.INTER_LINEAR)
        else:
            proc = frame
        Ph, Pw = proc.shape[:2]

        roi, (rx1,ry1,rx2,ry2) = center_crop(proc, CROP_RATIO)
        mask, cnts = make_mask(roi)

        overlay = proc.copy()
        cx_target = Pw//2
        cy_target = (Ph//2) if TARGET_Y_MODE=="center" else int(round(Ph*TARGET_Y_FRACTION))
        cv2.line(overlay,(cx_target,0),(cx_target,Ph),(0,200,0),1)
        cv2.line(overlay,(0,cy_target),(Pw,cy_target),(0,200,0),1)

        heavy_step = (frame_id % max(1, args.process_every_n) == 0)

        dx = dy = 0
        label = prob = None
        top_txt = "Bitki konturu yok"
        ang = 0.0
        best_sim_c = -1.0
        best_sim_w = -1.0

        if cnts:
            cnts = sorted(cnts, key=lambda c: cv2.contourArea(c), reverse=True)[:max(1,args.top_n_contours)]

            selected = None  # (c, (cxR,cyR), r, box, sim_c, sim_w)
            boxes  = []

            # Ağır adım: benzerlik + DT/şekil filtresi
            if heavy_step:
                scored = []
                for c in cnts:
                    x,y,w,h = cv2.boundingRect(c)
                    if w*h <= 16:
                        continue
                    pad = max(2, int(0.07*max(w,h)))
                    x0 = max(0, x-pad); y0 = max(0, y-pad)
                    x1 = min(roi.shape[1], x+w+pad); y1 = min(roi.shape[0], y+h+pad)
                    boxes.append((x0,y0,x1,y1))
                    patch = roi[y0:y1, x0:x1]
                    if patch.size == 0:
                        sim_corn, sim_weed = -1.0, -1.0
                    else:
                        emb = embed_gate(gate_model, patch, args.gate_img_size)
                        sim_corn = float(np.dot(emb, corn_mu))
                        sim_weed = float(np.dot(emb, weed_mu)) if weed_mu is not None else -1.0
                    scored.append((c, sim_corn, sim_weed))

                # 1) Benzerlik filtresi
                keep = []
                for (c, sim_c, sim_w), bx in zip(scored, boxes):
                    good = (sim_c >= args.sim_thr)
                    if weed_mu is not None:
                        good = good and ((sim_c - sim_w) >= args.sim_margin)
                    if good:
                        keep.append((c, sim_c, sim_w, bx))

                # 2) Şekil filtresi (DT ile rnorm & merkez sapması)
                keep2 = []
                for (c, sim_c, sim_w, box) in keep:
                    area = float(cv2.contourArea(c))
                    if area <= 1.0:
                        continue
                    x,y,w,h = cv2.boundingRect(c)
                    cxR, cyR, r = largest_inscribed_center(c)
                    rnorm = r / (max(1.0, math.sqrt(area)))
                    off = math.hypot(cxR - (x + w*0.5), cyR - (y + h*0.5))
                    if (rnorm >= args.rnorm_min) and (off <= (max(w,h) * args.center_off_frac)):
                        keep2.append((c, (cxR,cyR), r, box, sim_c, sim_w))

                if keep2:
                    # 3) En büyük iç çember yarıçaplı konturu seç
                    selected = max(keep2, key=lambda t: t[2])
                    best_prev = selected  # cache et
            else:
                # Hafif adım: en büyük konturu al, moment ile merkez (DT yok)
                c = cnts[0]
                M = cv2.moments(c)
                if M["m00"] != 0:
                    cxR = int(M["m10"]/M["m00"])
                    cyR = int(M["m01"]/M["m00"])
                else:
                    x,y,w,h = cv2.boundingRect(c)
                    cxR, cyR = x+w//2, y+h//2
                x,y,w,h = cv2.boundingRect(c)
                pad = max(2, int(0.07*max(w,h)))
                x0 = max(0, x-pad); y0 = max(0, y-pad)
                x1 = min(roi.shape[1], x+w+pad); y1 = min(roi.shape[0], y+h+pad)
                selected = (c, (cxR,cyR), 0.0, (x0,y0,x1,y1), -1.0, -1.0)  # sim yok
                # benzerlik bilgisi için best_prev varsa onu göster
                if best_prev is not None:
                    _, _, _, _, best_sim_c, best_sim_w = best_prev

            if selected is not None:
                best_c, (cxR_core, cyR_core), best_r, best_box, best_sim_c, best_sim_w = selected

                # Ağır adımda refine yap; hafifte 3 karede bir yap
                do_refine = heavy_step or (frame_id % 3 == 0)
                if do_refine and best_r > 0:
                    cxR_core, cyR_core = refine_center_local(best_c, cxR_core, cyR_core)

                # ROI -> proc koordinatları
                cx_full = int(cxR_core + rx1); cy_full = int(cyR_core + ry1)

                # Çizimler
                c_full = best_c.copy()
                c_full[:,0,0] += rx1; c_full[:,0,1] += ry1
                cv2.drawContours(overlay,[c_full],-1,(0,255,0),2)
                cv2.circle(overlay,(cx_full,cy_full),6,(0,0,255),-1)
                if best_r > 1:
                    cv2.circle(overlay,(cx_full,cy_full), int(max(2,min(best_r,80))), (0,255,0), 1)

                if args.draw_sim and best_sim_c >= 0:
                    bx,by,bw,bh = cv2.boundingRect(c_full)
                    txt_sim = f"simC={best_sim_c:.2f}"
                    if weed_mu is not None and best_sim_w >= 0:
                        txt_sim += f"  simW={best_sim_w:.2f}  Δ={best_sim_c-best_sim_w:+.2f}"
                    cv2.putText(overlay, txt_sim, (bx, max(20,by-8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2, cv2.LINE_AA)

                # Açı (bilgi amaçlı)
                ang = estimate_angle_deg(best_c)
                rad = math.radians(ang)
                ex = int(round(math.cos(rad)*AXIS_LINE_LEN))
                ey = int(round(math.sin(rad)*AXIS_LINE_LEN))
                cv2.line(overlay,(cx_full-ex,cy_full-ey),(cx_full+ex,cy_full+ey),(255,0,255),2)

                # Hatalar & komutlar (proc koordinatlarında)
                dx = cx_full - cx_target
                dy = cy_full - cy_target
                steer_x    = steer_from_dx(dx)
                throttle_y = throttle_from_dy(dy, dx)
                cv2.arrowedLine(overlay,(cx_target,cy_target),(cx_full,cy_full),(255,255,0),2,tipLength=0.12)

                # Hizalı sayma & çapa tetik
                if (abs(dx) <= ALIGN_X_PX) and (abs(dy) <= ALIGN_Y_PX):
                    aligned_cnt += 1; misaligned_cnt = 0
                else:
                    misaligned_cnt += 1; aligned_cnt = 0
                if (aligned_cnt >= OPEN_FRAMES) and not hoe_open:
                    hoe_open = True
                if (misaligned_cnt >= CLOSE_FRAMES) and hoe_open:
                    hoe_open = False

                # Hastalık tahmini: seyrek ve hizaya yakınken
                (px0,py0,px1,py1) = best_box
                if (frame_id % max(1, args.disease_every_n) == 0) and (abs(dx) <= 2*ALIGN_X_PX) and (abs(dy) <= 2*ALIGN_Y_PX):
                    # merkezden patch al
                    disease_patch = select_center_patch(roi, cxR_core, cyR_core, best_r)
                    if disease_patch is None:
                        disease_patch = roi[py0:py1, px0:px1]

                    # Sağlıklı kuralları ile karar
                    label_raw, prob_raw = predict_disease(
                        disease_patch, disease_model, labels, dimg, preproc_fn,
                        healthy_idx=healthy_idx,
                        pmin=args.disease_prob_min,
                        hmin=args.healthy_prob_min,
                        d_margin=args.disease_vs_healthy_margin,
                        merge_healthy=True
                    )

                    # Çoğunluk oylaması
                    if label_raw is not None:
                        disease_votes.append(label_raw)
                        # en sık görüleni al; yeterli tekrar yoksa son kararı göster
                        vals, cnts = np.unique(np.array(disease_votes), return_counts=True)
                        label_vote = str(vals[int(np.argmax(cnts))])
                        if int(np.max(cnts)) >= max(1, args.disease_vote_req):
                            label, prob = label_vote, prob_raw
                        else:
                            label, prob = label_raw, prob_raw

                    if args.save_patches and disease_patch is not None and label is not None:
                        cv2.imwrite(os.path.join("_dbg_patch", f"{frame_id:06d}_{label}.jpg"), disease_patch)

                # Üst yazı
                if label is not None:
                    top_txt = f"Mısır → {label}  (p={prob:.2f}"
                    if best_sim_c >= 0:
                        top_txt += f", sim={best_sim_c:.2f}"
                    top_txt += ")"
                else:
                    if best_sim_c >= 0:
                        top_txt = f"Mısır (sim={best_sim_c:.2f})"
                    else:
                        top_txt = f"Mısır (benzerlik ölçümü bu karede atlandı)"

                # Türkçe yazıyı seyrek Pillow ile, ara karelerde cv2 ile
                if frame_id % 5 == 0:
                    overlay = put_text_tr(overlay, top_txt, (10,30), size=22, color=(0,255,0))
                else:
                    cv2.putText(overlay, top_txt, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2, cv2.LINE_AA)

                # Alt yazılar
                cv2.putText(overlay, f"dx={dx:+d}px  dy={dy:+d}px  ang={ang:.1f}",
                            (10,Ph-110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40,255,40), 2, cv2.LINE_AA)
                cv2.putText(overlay, f"steer_x={steer_x:+.3f}  throttle_y={throttle_y:+.3f}",
                            (10,Ph-85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40,255,40), 2, cv2.LINE_AA)
                cv2.putText(overlay, f"HOE: {'OPEN' if hoe_open else 'CLOSED'}  ({aligned_cnt}/{OPEN_FRAMES})",
                            (10,Ph-60), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0,255,255) if hoe_open else (0,200,255), 2, cv2.LINE_AA)
            else:
                # Seçim başarısız
                if frame_id % 5 == 0:
                    overlay = put_text_tr(overlay,"Mısır bulunamadı (sim/şekil filtresi geçti değil)", (10,30), 22, (0,0,255))
                else:
                    cv2.putText(overlay, "Mısır bulunamadı (sim/şekil filtresi geçti değil)", (10,30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2, cv2.LINE_AA)
        else:
            if frame_id % 5 == 0:
                overlay = put_text_tr(overlay,"Bitki konturu yok", (10,30), 22, (0,0,255))
            else:
                cv2.putText(overlay, "Bitki konturu yok", (10,30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2, cv2.LINE_AA)

        # Profil bilgisi
        t1 = time.perf_counter()
        proc_ms = (t1 - t0) * 1000.0
        fps_est = 1000.0 / max(1e-3, proc_ms)
        cv2.putText(overlay, f"Proc: {proc_ms:.1f} ms  (~{fps_est:.1f} FPS)",
                    (10, 60 if frame_id % 5 != 0 else 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,255,200), 2, cv2.LINE_AA)

        # Gösterim
        show = overlay
        cv2.imshow("Mısır Tanıma + X/Y Hizalama (+Hastalık, Ot Filtresi) [Optimized]", show)
        k = cv2.waitKey(1) & 0xFF
        if k in (27, ord('q')): break

    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
