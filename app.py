import os
import urllib.request
import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from huggingface_hub import hf_hub_download, list_repo_files
from tensorflow.keras.models import load_model

# Sayfa temel yapılandırması
st.set_page_config(
    page_title="Gerçek Zamanlı Maske Tespiti",
    page_icon="😷",
    layout="wide"
)

# Hugging Face Model Hub depo kimliği
HF_REPO_ID = "Anl08By/Real_Time_Face_Mask_Detection_Project"
LOCAL_MODEL_DIR = "saved_models_face_mask"
YUNET_ONNX_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
HAAR_FACE_XML_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/4.x/"
    "data/haarcascades/haarcascade_frontalface_default.xml"
)


def resolve_artifact_path(filename):
    """Önce yerel klasöre, ardından Hugging Face alt klasörüne, son olarak kök dizin ve tüm depo ağacına bakar."""
    local_candidate = os.path.join(LOCAL_MODEL_DIR, filename)
    if os.path.exists(local_candidate):
        return local_candidate

    # 1. Klasör olarak sürükle-bırak yüklemelerinde oluşan alt klasör yolu
    try:
        return hf_hub_download(repo_id=HF_REPO_ID, filename=f"{LOCAL_MODEL_DIR}/{filename}")
    except Exception:
        pass

    # 2. Doğrudan kök dizin yolu
    try:
        return hf_hub_download(repo_id=HF_REPO_ID, filename=filename)
    except Exception:
        pass

    # 3. Farklı isimli veya iç içe alt klasör varsa depo dosya listesini tarayarak bul
    repo_files = list_repo_files(repo_id=HF_REPO_ID)
    for rfile in repo_files:
        if rfile == filename or rfile.endswith(f"/{filename}"):
            return hf_hub_download(repo_id=HF_REPO_ID, filename=rfile)

    return hf_hub_download(repo_id=HF_REPO_ID, filename=f"{LOCAL_MODEL_DIR}/{filename}")


def load_face_detector_backend():
    """OpenCV 4.x Haar Cascade veya OpenCV 5.x YuNet yüz algılayıcısını sürümden bağımsız yükler."""
    # 1. OpenCV 4.x: CascadeClassifier mevcutsa yerleşik veya indirilen XML ile yükle
    if hasattr(cv2, "CascadeClassifier"):
        xml_path = ""
        if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
            candidate = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            if os.path.exists(candidate):
                xml_path = candidate
        if not xml_path:
            xml_path = "/tmp/haarcascade_frontalface_default.xml"
            if not os.path.exists(xml_path):
                try:
                    urllib.request.urlretrieve(HAAR_FACE_XML_URL, xml_path)
                except Exception:
                    xml_path = ""
        if xml_path and os.path.exists(xml_path):
            cascade = cv2.CascadeClassifier(xml_path)
            if not cascade.empty():
                return ("haar", cascade)

    # 2. OpenCV 5.x / Yedek: Yerleşik DNN tabanlı FaceDetectorYN (YuNet ONNX) kullan
    if hasattr(cv2, "FaceDetectorYN"):
        onnx_path = "/tmp/face_detection_yunet_2023mar.onnx"
        if not os.path.exists(onnx_path):
            try:
                urllib.request.urlretrieve(YUNET_ONNX_URL, onnx_path)
            except Exception:
                return ("full_frame", None)
        if os.path.exists(onnx_path):
            return ("yunet", onnx_path)

    return ("full_frame", None)


def detect_face_boxes(image_rgb, detector_info, min_neighbors):
    """Aktif yüz algılama motorunu (Haar veya YuNet) kullanarak (x, y, w, h) kutularını döndürür."""
    backend_type, backend_obj = detector_info
    img_h, img_w = image_rgb.shape[:2]

    if backend_type == "haar" and backend_obj is not None:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        detected = backend_obj.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=min_neighbors,
            minSize=(50, 50)
        )
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in detected]

    if backend_type == "yunet" and backend_obj is not None:
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        score_thresh = min(0.85, max(0.45, 0.35 + (min_neighbors * 0.06)))
        detector = cv2.FaceDetectorYN.create(backend_obj, "", (img_w, img_h), score_thresh, 0.3, 5000)
        _, faces = detector.detect(image_bgr)
        boxes = []
        if faces is not None:
            for f in faces:
                x, y, w, h = int(max(0, f[0])), int(max(0, f[1])), int(f[2]), int(f[3])
                w = min(w, img_w - x)
                h = min(h, img_h - y)
                if w >= 40 and h >= 40:
                    boxes.append((x, y, w, h))
        return boxes

    return []


@st.cache_resource(show_spinner="Model ve meta veriler Hugging Face Hub üzerinden yükleniyor...")
def load_mask_pipeline(model_choice):
    """Seçilen derin öğrenme modelini, sınıf sözlüğünü ve yüz algılayıcı motoru yükler."""
    default_meta = {
        "idx_to_class": {0: "with_mask", 1: "without_mask"},
        "cnn_input_size": (128, 128),
        "tl_input_size": (224, 224),
        "rescale_factor": 1.0 / 255.0
    }

    try:
        meta_path = resolve_artifact_path("face_mask_metadata.joblib")
        metadata = joblib.load(meta_path)
    except Exception:
        metadata = default_meta

    if model_choice == "MobileNetV2 (Transfer Learning)":
        primary_file = "face_mask_mobilenetv2.keras"
        fallback_file = "face_mask_mobilenetv2.h5"
        input_size = tuple(metadata.get("tl_input_size", (224, 224)))
    else:
        primary_file = "face_mask_cnn.keras"
        fallback_file = "face_mask_cnn.h5"
        input_size = tuple(metadata.get("cnn_input_size", (128, 128)))

    try:
        model_path = resolve_artifact_path(primary_file)
        keras_model = load_model(model_path, compile=False)
    except Exception:
        model_path = resolve_artifact_path(fallback_file)
        keras_model = load_model(model_path, compile=False)

    detector_info = load_face_detector_backend()
    return keras_model, metadata, input_size, detector_info


def classify_face_rgb(face_rgb, model, input_size, idx_to_class, mask_threshold):
    """Tek bir RGB yüz kesiti üzerinde maske olasılığını ve anlamlı Türkçe sınıf etiketini hesaplar."""
    resized = cv2.resize(face_rgb, input_size).astype(np.float32) / 255.0
    batch = np.expand_dims(resized, axis=0)

    prob_idx_1 = float(model.predict(batch, verbose=0)[0][0])
    class_1_name = idx_to_class.get(1, "without_mask")

    if class_1_name == "without_mask":
        prob_with_mask = 1.0 - prob_idx_1
    else:
        prob_with_mask = prob_idx_1

    is_masked = prob_with_mask >= mask_threshold
    confidence = prob_with_mask if is_masked else (1.0 - prob_with_mask)
    status_label = "Maskeli (Kurallara Uygun)" if is_masked else "Maskesiz (Uyarı)"
    short_label = "Maskeli" if is_masked else "Maskesiz"

    return is_masked, confidence, prob_with_mask, status_label, short_label


def analyze_image(image_rgb, model, input_size, metadata, detector_info, min_neighbors, mask_threshold):
    """Görüntüdeki tüm yüzleri tespit eder, her yüz için maske kontrolü yapar ve sonuçları işaretler."""
    annotated = image_rgb.copy()
    raw_idx_map = metadata.get("idx_to_class", {0: "with_mask", 1: "without_mask"})
    idx_to_class = {int(k): v for k, v in raw_idx_map.items()}

    faces = detect_face_boxes(image_rgb, detector_info, min_neighbors)
    detections = []
    used_full_frame_fallback = False

    if len(faces) == 0:
        used_full_frame_fallback = True
        h, w = image_rgb.shape[:2]
        faces = [(0, 0, w, h)]

    for idx, (x, y, w, h) in enumerate(faces, start=1):
        face_crop = image_rgb[y:y + h, x:x + w]
        is_masked, conf, prob_mask, status_label, short_label = classify_face_rgb(
            face_crop, model, input_size, idx_to_class, mask_threshold
        )

        box_color = (0, 190, 70) if is_masked else (225, 45, 45)
        banner_text = f"#{idx} {short_label} ({conf * 100:.1f}%)"

        if not used_full_frame_fallback:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), box_color, 3)
            cv2.putText(
                annotated,
                banner_text,
                (x, max(25, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                box_color,
                2
            )

        detections.append({
            "Yüz No": f"Yüz #{idx}" if not used_full_frame_fallback else "Tam Görüntü",
            "Durum": status_label,
            "Güven Skoru (%)": round(conf * 100, 2),
            "Maskeli Olasılığı (%)": round(prob_mask * 100, 2),
            "Maskesiz Olasılığı (%)": round((1.0 - prob_mask) * 100, 2),
            "is_masked": is_masked,
            "crop": face_crop
        })

    return annotated, detections, used_full_frame_fallback


# Yan menü ayarları
with st.sidebar:
    st.header("⚙️ Model ve Tespit Ayarları")
    selected_model_name = st.selectbox(
        "Derin Öğrenme Mimarisi",
        ["MobileNetV2 (Transfer Learning)", "Custom CNN (Özel Evrişimli Ağ)"],
        help="MobileNetV2 ImageNet ön eğitimli ağırlıklarıyla daha yüksek doğruluk sağlar."
    )
    mask_conf_thresh = st.slider(
        "Maskeli Karar Eşiği",
        min_value=0.30,
        max_value=0.80,
        value=0.50,
        step=0.05,
        help="Maskeli olasılığı bu değerin üzerindeyse yüz 'Maskeli' olarak sınıflandırılır."
    )
    haar_neighbors = st.slider(
        "Yüz Algılama Hassasiyeti",
        min_value=3,
        max_value=8,
        value=5,
        step=1,
        help="Düşük değerler daha fazla yüz adayı yakalar; yüksek değerler yanlış yüz tespitlerini azaltır."
    )
    st.markdown("---")
    st.markdown(f"**Model Deposu:** [Hugging Face Hub](https://huggingface.co/{HF_REPO_ID})")

# Başlık ve açıklama
st.title("😷 Gerçek Zamanlı Yüz Maskesi Tespiti")
st.markdown(
    "Bu uygulama, **OpenCV** yüz algılama ve **MobileNetV2 / Custom CNN** derin öğrenme "
    "modellerini kullanarak yüklediğiniz fotoğraflarda veya anlık kamera görüntüsünde kişilerin maske "
    "kullanım durumunu analiz eder."
)

model_obj, meta_obj, target_input_size, detector_backend = load_mask_pipeline(selected_model_name)

tab_upload, tab_camera = st.tabs(["🖼️ Fotoğraf Yükle", "📷 Web Kamerası ile Çek"])
source_image = None

with tab_upload:
    uploaded_file = st.file_uploader(
        "Analiz edilecek görüntüyü seçin (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"]
    )
    if uploaded_file is not None:
        source_image = Image.open(uploaded_file).convert("RGB")

with tab_camera:
    camera_photo = st.camera_input("Kameranızdan anlık fotoğraf çekin")
    if camera_photo is not None:
        source_image = Image.open(camera_photo).convert("RGB")

if source_image is not None:
    img_np = np.array(source_image)
    annotated_img, face_results, fallback_used = analyze_image(
        img_np,
        model_obj,
        target_input_size,
        meta_obj,
        detector_backend,
        haar_neighbors,
        mask_conf_thresh
    )

    col_orig, col_res = st.columns(2)
    with col_orig:
        st.subheader("Orijinal Görüntü")
        st.image(img_np, use_container_width=True)
    with col_res:
        st.subheader("Tespit ve Sınıflandırma Sonucu")
        st.image(annotated_img, use_container_width=True)

    if fallback_used:
        st.info(
            "Belirgin bir dış yüz çerçevesi bulunamadığı için (yakın kırpılmış portre veya "
            "farklı açı) sınıflandırma doğrudan tam görüntü üzerinde gerçekleştirildi."
        )

    total_faces = len(face_results)
    masked_count = sum(1 for item in face_results if item["is_masked"])
    unmasked_count = total_faces - masked_count

    m1, m2, m3 = st.columns(3)
    m1.metric("İncelenen Yüz / Bölge", total_faces)
    m2.metric("Maskeli (Uygun)", masked_count)
    m3.metric("Maskesiz (Uyarı)", unmasked_count)

    st.subheader("📋 Detaylı Tespit Raporu")
    crop_cols = st.columns(min(4, len(face_results)))
    for i, det in enumerate(face_results):
        with crop_cols[i % len(crop_cols)]:
            st.image(det["crop"], caption=f"{det['Yüz No']} - {det['Durum']}", use_container_width=True)
            if det["is_masked"]:
                st.success(f"✅ {det['Durum']} (%{det['Güven Skoru (%)']:.1f})")
            else:
                st.error(f"🚨 {det['Durum']} (%{det['Güven Skoru (%)']:.1f})")

    report_df = pd.DataFrame([
        {
            "Bölge": d["Yüz No"],
            "Tespit Durumu": d["Durum"],
            "Güven Skoru (%)": d["Güven Skoru (%)"],
            "Maskeli Olasılığı (%)": d["Maskeli Olasılığı (%)"],
            "Maskesiz Olasılığı (%)": d["Maskesiz Olasılığı (%)"]
        }
        for d in face_results
    ])
    st.dataframe(report_df, use_container_width=True, hide_index=True)
else:
    st.info("Analizi başlatmak için yukarıdaki sekmelerden bir fotoğraf yükleyin veya kamerayla çekim yapın.")
