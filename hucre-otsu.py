import cv2
import numpy as np

img = cv2.imread("image.png") 

if img is None:
    print("Resim bulunamadı.")
    exit()

height, width = img.shape[:2]
result_otsu_img = img.copy()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

otsu_thresh, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print(f"Otsu Eşik Değeri: {otsu_thresh}") #172.0

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
binary_mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
binary_mask = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

blurred = cv2.GaussianBlur(gray, (9, 9), 2)

circles = cv2.HoughCircles(
    blurred,
    cv2.HOUGH_GRADIENT,
    dp=1.2,
    minDist=24,
    param1=45,
    param2=24,
    minRadius=11,
    maxRadius=45,
)

if circles is None:
    print("Hiç hücre tespit edilemedi.")
    exit()

'''
#keşif kodu
print("\n" + "="*60)
print("KEŞİF KODU ÇIKTISI")
print("="*60)
print(f"{'#':<4} {'cx':>4} {'cy':>4} {'r':>3}  {'gray_mean':>9}  {'white_ratio':>11}  {'tahmin':>8}")
print("-"*60)

for i, circle in enumerate(circles[0]):
    cx = int(circle[0])
    cy = int(circle[1])
    r = int(circle[2])

    y1 = max(0, cy -r //2)
    y2 = min(height, cy + r // 2)
    x1 = max(0, cx - r // 2)
    x2 = min(width, cx + r //2)

    gray_region = gray[y1:y2, x1:x2]
    otsu_region = binary_mask[y1:y2, x1:x2]

    if otsu_region.size == 0:
        continue

    gray_mean = gray_region.mean()
    white_ratio = np.sum(otsu_region == 255) / otsu_region.size

    if gray_mean > 210:
        tahmin = "Arka Plan"
    elif gray_mean < 130 and r > 18:
        tahmin = ">>> WBC <<<"
    else:
        tahmin = "RBC"

    print(f"{i:<4} {cx:>4} {cy:>4} {r:>3}  {gray_mean:>9.1f}  {white_ratio:>11.3f}  {tahmin:>8}")

wbc_candidates = []

for c in circles[0]:
    cx = int(c[0])
    cy = int(c[1])
    r = int(c[2])

    y1 = max(0, cy - r // 2)
    y2 = min(height, cy + r // 2)
    x1 = max(0, cx - r // 2)
    x2 = min(width, cx + r // 2)

    gray_region = gray[y1:y2, x1:x2]

    if gray_region.size == 0:
        continue

    gray_mean = gray_region.mean()

    if gray_mean < 130 and r > 18:
        wbc_candidates.append((cx, cy, r))

if wbc_candidates:
    gm_values = []
    wr_values = []

    for cx, cy, r in wbc_candidates:
        y1 = max(0, cy - r // 2)
        y2 = min(height, cy + r // 2)
        x1 = max(0, cx - r // 2)
        x2 = min(width, cx + r // 2)

        gray_region = gray[y1:y2, x1:x2]
        otsu_region = binary_mask[y1:y2, x1:x2]

        if otsu_region.size == 0:
            continue
        
        gray_mean = gray_region.mean()
        white_ratio = np.sum(otsu_region == 255) / otsu_region.size

        gm_values.append(gray_mean)
        wr_values.append(white_ratio)

    print("\n--- KEŞİF ÖZETİ (WBC adayları) ---")
    print(f"gray_mean  → min: {min(gm_values):.1f}  max: {max(gm_values):.1f}")
    print(f"white_ratio→ min: {min(wr_values):.3f}  max: {max(wr_values):.3f}")
    print(f"\nÖnerilen eşikler:")
    print(f"  WBC_GRAY_MAX  = {int(max(gm_values) * 1.2)}   (max gray_mean'in %20 üstü)")
    print(f"  WBC_WHITE_MAX = {max(wr_values) * 2:.2f}  (max white_ratio'nun 2 katı)")

print("="*60 + "\n")
#keşif kodu sonu
'''

WBC_GRAY_MAX = 143
WBC_WHİTE_MAX = 0.26
WBC_MIN_RADIUS = 18
BACKGROUND_GRAY = 210

wbc_list = []
rbc_list = []

for circle in circles[0]:
    cx = int(circle[0])
    cy = int(circle[1])
    r = int(circle[2])

    y1 = max(0, cy - r // 2)
    y2 = min(height, cy + r // 2)
    x1 = max(0, cx - r // 2)
    x2 = min(width,  cx + r // 2)

    otsu_region = binary_mask[y1:y2, x1:x2]
    gray_region = gray[y1:y2, x1:x2]

    if otsu_region.size == 0:
        continue

    gray_mean = gray_region.mean()
    white_raito = np.sum(otsu_region == 255) / otsu_region.size

    if gray_mean > BACKGROUND_GRAY:
        continue

    if gray_mean < WBC_GRAY_MAX and white_raito < WBC_WHİTE_MAX and r > WBC_MIN_RADIUS:
        wbc_list.append({"x": cx, "y": cy, "r": r, "gray_mean": gray_mean})
    else:
        rbc_list.append({"x": cx, "y": cy, "r": r})

merge_distance = 50
wbc_sorted = sorted(wbc_list, key=lambda h: h["gray_mean"])
wbc_clean= []

for wbc in wbc_sorted:
    too_close = False
    for added in wbc_clean:
        dx = wbc["x"] - added["x"]
        dy = wbc["y"] - added["y"]
        dist = (dx*dx + dy*dy) ** 0.5
        if dist < merge_distance:
            too_close = True
            break
    if not too_close:
        wbc_clean.append(wbc)

rbc_merge_distance = 20
rbc_sorted = sorted(rbc_list, key=lambda h: h["r"], reverse=True)
rbc_clean = []

for rbc in rbc_sorted:
    is_dup = False
    for added in rbc_clean:
        dx = rbc["x"] - added["x"]
        dy = rbc["y"] - added["y"]
        dist = (dx*dx + dy*dy) ** 0.5
        if dist < rbc_merge_distance:
            is_dup = True
            break
    if not is_dup:
        rbc_clean.append(rbc)

rbc_final = []
for rbc in rbc_clean:
    inside = False
    for wbc in wbc_clean:
        dx = rbc["x"] - wbc["x"]
        dy = rbc["y"] - wbc["y"]
        dist = (dx*dx + dy*dy) ** 0.5
        if dist < wbc["r"] + 15:
            inside = True
            break
    if not inside:
        rbc_final.append(rbc)

if rbc_final:
    med       = int(np.median([a["r"] for a in rbc_final]))
    max_rbc_r = int(med * 1.3)
else:
    max_rbc_r = 30

for rbc in rbc_final:
    dr = min(rbc["r"], max_rbc_r)
    cv2.circle(result_otsu_img, (rbc["x"], rbc["y"]), dr, (0,200,0), 2)
    cv2.putText(result_otsu_img, "Alyuvar",
                (rbc["x"]-22, rbc["y"]-dr-4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0,160,0), 1)
    
for wbc in wbc_clean:
    cv2.circle(result_otsu_img, (wbc["x"], wbc["y"]), wbc["r"]+8, (255,0,0),3)
    cv2.putText(result_otsu_img, "Akyuvar",
                (wbc["x"]-28, wbc["y"]-wbc["r"]-14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 0, 0), 2)

rbc_count = len(rbc_final)
wbc_count = len(wbc_clean)

print(f"    Alyuvar: {rbc_count} adet")
print(f"    Akyuvar: {wbc_count} adet")
print(f"    Toplam : {rbc_count + wbc_count} adet")

cv2.imwrite("otsu-result.png", result_otsu_img)
cv2.imshow("Hucre Tespiti(OTSU)", result_otsu_img)
cv2.waitKey(0)
cv2.destroyAllWindows()