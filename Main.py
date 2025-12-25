import os
import Model
import cv2
import Settings
import numpy as np
import pandas as pd  # Excel için gerekli kütüphane


PIXEL_AREA_M2 = (Settings.GSD)*(Settings.GSD)

# Resmi Yükle
image_source = cv2.imread(Settings.image_path)
h_img, w_img, _ = image_source.shape

# Merkez noktaları
full_mask = np.zeros((h_img, w_img), dtype=np.uint8)
all_objects = []

results=Model.get_result(0.25,Settings.image_path)

# --- 1. ADIM: MERKEZ NOKTA BULMA ---
if results[0].masks is not None:
    for segment in results[0].masks.xy:
        if len(segment) == 0: continue
        segment = np.array(segment, dtype=np.int32)

        # Global maskeyi doldur
        cv2.fillPoly(full_mask, [segment], 1)

        # Merkez noktası (Centroid) hesapla
        M = cv2.moments(segment)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            all_objects.append({'cx': cX, 'cy': cY, 'points': segment})


img_centroids = image_source.copy()
for obj in all_objects:
    cv2.circle(img_centroids, (obj['cx'], obj['cy']), 6, (0, 0, 255), -1)  # Kırmızı noktalar

cv2.imwrite(f"{Settings.output_dir}/1_merkez_noktalari.jpg", img_centroids)
print("- 1_merkez_noktalari.jpg kaydedildi.")

# --- 2. ADIM: GLOBAL MASKE OLUŞTURMA ---

full_mask = np.zeros((h_img, w_img), dtype=np.uint8)
all_objects = []

if results[0].masks is not None:
    for segment in results[0].masks.xy:
        if len(segment) == 0: continue
        segment = np.array(segment, dtype=np.int32)
        cv2.fillPoly(full_mask, [segment], 1)

        M = cv2.moments(segment)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            all_objects.append({'cx': cX, 'points': segment})

# --- 3. DOSYA 1: HAM SEGMENTASYON KAYDI ---

img_seg = image_source.copy()
img_seg[full_mask == 1] = (0, 255, 0)
cv2.imwrite(f"{Settings.output_dir}/2_segmentasyon_ham.jpg", img_seg)
print("- 2_segmentasyon_ham.jpg oluşturuldu.")

# --- 4. SIRALARI GRUPLAMA ---

all_objects.sort(key=lambda k: k['cx'])
rows = []
if all_objects:
    current_row_segments = [all_objects[0]['points']]
    last_cx = all_objects[0]['cx']
    X_THRESHOLD = 35

    for i in range(1, len(all_objects)):
        curr_obj = all_objects[i]
        if (curr_obj['cx'] - last_cx) < X_THRESHOLD:
            current_row_segments.append(curr_obj['points'])
        else:
            rows.append(current_row_segments)
            current_row_segments = [curr_obj['points']]
        last_cx = curr_obj['cx']
    rows.append(current_row_segments)

# --- 5. DOSYA 2: SADECE KUTULAR ---

img_rows = image_source.copy()
for i, segments in enumerate(rows):
    all_points = np.vstack(segments)
    x, y, w, h = cv2.boundingRect(all_points)
    cv2.rectangle(img_rows, (x, y), (x + w, y + h), (255, 0, 0), 3)
    cv2.putText(img_rows, f"Sira {i + 1}", (x, y - 10 if y > 50 else y + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

cv2.imwrite(f"{Settings.output_dir}/3_sadece_siralar.jpg", img_rows)
print("- 3_sadece_siralar.jpg oluşturuldu.")

# --- 6. DOSYA 3: ANALİZ, BOYAMA VE EXCEL VERİSİ ---

img_final = image_source.copy()
total_gap_area = 0

# Excel verilerini tutacak liste
excel_data = []

for i, segments in enumerate(rows):
    # Sıranın sınırlarını bul
    all_points = np.vstack(segments)
    x, y, w, h = cv2.boundingRect(all_points)

    # ROI Maske (1=Bitki, 0=Boşluk)
    roi_mask = full_mask[y:y + h, x:x + w]

    # Piksel Sayımı ve Alan Hesabı
    plant_pixels = cv2.countNonZero(roi_mask)
    total_box_pixels = w * h
    print(total_box_pixels,plant_pixels,PIXEL_AREA_M2)
    gap_pixels = total_box_pixels - plant_pixels
    gap_area_m2 = gap_pixels * PIXEL_AREA_M2

    total_gap_area += gap_area_m2

    # --- VERİYİ EXCEL LİSTESİNE EKLE ---
    excel_data.append({
        "Sıra No": f"Sıra {i + 1}",
        "Boşluk Alanı (m2)": round(gap_area_m2, 2)
    })

    # --- GÖRSELLEŞTİRME ---
    roi_img = img_final[y:y + h, x:x + w]
    roi_img[roi_mask == 0] = (50, 50, 255)  # Boşlukları kırmızı yap
    img_final[y:y + h, x:x + w] = roi_img

    cv2.rectangle(img_final, (x, y), (x + w, y + h), (255, 0, 0), 2)

    label = f"Bosluk: {gap_area_m2:.2f} m2"
    text_y = y - 10 if y > 60 else y + 40
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(img_final, (x, text_y - th - 5), (x + tw + 10, text_y + 5), (255, 255, 255), -1)
    cv2.putText(img_final, label, (x + 5, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

# Görseli kaydet
cv2.imwrite(f"{Settings.output_dir}/4_bosluk_analizi_final.jpg", img_final)
print(f"- 4_bosluk_analizi_final.jpg oluşturuldu.")

# --- 7. EXCEL DOSYASINI OLUŞTUR VE KAYDET ---

# Listeyi Pandas DataFrame'e çevir
df = pd.DataFrame(excel_data)

# En alta "TOPLAM" satırı ekle
total_row = pd.DataFrame([{
    "Sıra No": "GENEL TOPLAM",
    "Boşluk Alanı (m2)": round(total_gap_area, 2)
}])

# concat kullanarak satırı ekle
df = pd.concat([df, total_row], ignore_index=True)

# Excel dosyasına yaz
excel_filename = f"{Settings.output_dir}/bosluk_analiz_raporu.xlsx"
df.to_excel(excel_filename, index=False)

print(f"- Excel raporu oluşturuldu: {excel_filename}")
print(f"  (Toplam Boşluk: {total_gap_area:.2f} m2)")