import laspy
import numpy as np
import rasterio
from rasterio.transform import from_origin
import cv2

# ==============================
# AYARLAR
# ==============================
LAZ_PATH = "20220908_FLEXIGROBOTS_L1_PRO_20M_4MS_B9.laz"      # .laz dosyan
OUTPUT_PNG = "ortho_rgb.png"
OUTPUT_TIF = "ortho_rgb.tif"

resolution = 0.05  # metre / piksel (GSD)

# ==============================
# LAZ OKUMA
# ==============================
las = laspy.read(LAZ_PATH)

x = las.x
y = las.y
z = las.z

# RGB (16-bit -> normalize)
r = las.red / 65535.0
g = las.green / 65535.0
b = las.blue / 65535.0

rgb = np.vstack((r, g, b)).T

# ==============================
# GRID OLUŞTURMA
# ==============================
xmin, xmax = x.min(), x.max()
ymin, ymax = y.min(), y.max()

width = int((xmax - xmin) / resolution) + 1
height = int((ymax - ymin) / resolution) + 1

ortho = np.zeros((height, width, 3), dtype=np.float32)
z_buffer = np.full((height, width), -np.inf)

# ==============================
# NOKTALARI GRID'E YERLEŞTİR
# (En yüksek Z değeri alınır)
# ==============================
ix = ((x - xmin) / resolution).astype(int)
iy = ((ymax - y) / resolution).astype(int)

for i in range(len(x)):
    if z[i] > z_buffer[iy[i], ix[i]]:
        z_buffer[iy[i], ix[i]] = z[i]
        ortho[iy[i], ix[i]] = rgb[i]

# ==============================
# BOŞ PİKSELLERİ DOLDUR (OPSİYONEL)
# ==============================
mask = np.sum(ortho, axis=2) == 0
ortho[mask] = np.nan

# NaN doldurma (yakın komşu)
for c in range(3):
    channel = ortho[:, :, c]
    nan_mask = np.isnan(channel)
    channel[nan_mask] = np.nanmean(channel)
    ortho[:, :, c] = channel

# ==============================
# PNG KAYDET
# ==============================
png = (np.clip(ortho, 0, 1) * 255).astype(np.uint8)
png = cv2.cvtColor(png, cv2.COLOR_RGB2BGR)
cv2.imwrite(OUTPUT_PNG, png)

# ==============================
# GEOTIFF KAYDET (ÖLÇEKLİ)
# ==============================
transform = from_origin(xmin, ymax, resolution, resolution)

with rasterio.open(
    OUTPUT_TIF,
    "w",
    driver="GTiff",
    height=height,
    width=width,
    count=3,
    dtype=rasterio.float32,
    transform=transform,
    crs="EPSG:25829"  # İspanya için yaygın UTM (kontrol edebilirsin)
) as dst:
    for i in range(3):
        dst.write(ortho[:, :, i], i + 1)

print("✔ Ortho RGB üretildi")
print(f"PNG : {OUTPUT_PNG}")
print(f"GeoTIFF : {OUTPUT_TIF}")
