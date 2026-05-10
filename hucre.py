import cv2
import numpy as np

img = cv2.imread("image.png")

if img is None:
    print("Resim bulunamadı.")
    exit()

height, width = img.shape[:2]
result_img = img.copy()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

lower_purple = np.array([120, 40, 30])
upper_purple = np.array([160, 255, 220])

mask_purple = cv2.inRange(hsv, lower_purple, upper_purple)

kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
mask_purple = cv2.morphologyEx(mask_purple, cv2.MORPH_CLOSE, kernel, iterations=3)
mask_purple = cv2.morphologyEx(mask_purple, cv2.MORPH_OPEN, kernel, iterations=2)

blurred = cv2.GaussianBlur(gray, (9, 9), 2)

circles = cv2.HoughCircles(
    blurred,
    cv2.HOUGH_GRADIENT, #yöntem
    dp=1.2,             #biriktirici çözünürlük
    minDist=26,         #iki daire arasındaki minimum mesafe
    param1=45,          #Canny kenar algılama eşik değeri
    param2=25,          #düşük => daha fazla daire, yüksek => daha az daire
    minRadius=11,       #dairelerin minimum yarıçapı
    maxRadius=45,       #dairelerin maksimum yarıçapı
)

if circles is None:
    print("Daire bulunamadı.")
    exit()

wbc_list = []
rbc_list = []

for circle in circles[0]:
    center_x = int(circle[0])
    center_y = int(circle[1])
    radius = int(circle[2])

    y_start = max(0, center_y - radius // 2)
    y_end = min(height, center_y + radius // 2)
    x_start = max(0, center_x - radius // 2)
    x_end = min(width, center_x + radius // 2)

    gray_region = gray[y_start:y_end, x_start:x_end]

    if gray_region.size == 0:
        continue

    gray_mean = np.mean(gray_region)

    if gray_mean > 195:
        continue

    region = mask_purple[y_start:y_end, x_start:x_end]

    if region.size == 0:
        mean_value = 0
    else:
        mean_value = np.mean(region)

    threshold_value = 80
    min_wbc_radius = 20

    if mean_value > threshold_value and radius > min_wbc_radius:
        wbc_list.append({"x": center_x, "y": center_y, "r": radius, "intensity": mean_value})
    else:
        rbc_list.append({"x": center_x, "y": center_y, "r": radius})

merge_distance = 60
wbc_sorted = sorted(wbc_list, key=lambda h: h["intensity"], reverse=True)
wbc_clean = []

for wbc in wbc_sorted:
    is_too_close = False
    for added in wbc_clean:
        dx = wbc["x"] - added["x"]
        dy = wbc["y"] - added["y"]
        distance = (dx * dx + dy * dy) ** 0.5
        if distance < merge_distance:
            is_too_close = True
            break
    if not is_too_close:
        wbc_clean.append(wbc)

rbc_merge_distance = 22
rbc_sorted = sorted(rbc_list, key=lambda h: h["r"], reverse=True)
rbc_clean = []

for rbc in rbc_sorted:
    is_duplicate = False
    for added in rbc_clean:
        dx = rbc["x"] - added["x"]
        dy = rbc["y"] - added["y"]
        dist = (dx * dx + dy * dy) ** 0.5
        if dist < rbc_merge_distance:
            is_duplicate = True
            break
    if not is_duplicate:
        rbc_clean.append(rbc)

rbc_final = []
for rbc in rbc_clean:
    inside_wbc = False
    for wbc in wbc_clean:
        dx = rbc["x"] - wbc["x"]
        dy = rbc["y"] - wbc["y"]
        dist = (dx * dx + dy * dy) ** 0.5     
        if dist < wbc["r"] + 10:
            inside_wbc = True
            break
    if not inside_wbc:
        rbc_final.append(rbc)

if len(rbc_final) > 0:
    all_radii = [a["r"] for a in rbc_final]
    median_radius = int(np.median(all_radii))
    max_rbc_radius = int(median_radius * 1.3)
else:
    max_rbc_radius = 30

for rbc in rbc_final:
    draw_radius = min(rbc["r"], max_rbc_radius)
    cv2.circle(result_img, (rbc["x"], rbc["y"]), draw_radius, (0, 255, 0), 2)
    cv2.putText(result_img, "Alyuvar" , (rbc["x"] - 22, rbc["y"] - draw_radius - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 180, 0), 1)

for wbc in wbc_clean:
    cv2.circle(result_img, (wbc["x"], wbc["y"]), wbc["r"] + 8, (255, 0, 0), 3)
    cv2.putText(result_img, "Akyuvar", (wbc["x"] - 30, wbc["y"] - wbc["r"] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

rbc_count = len(rbc_final)
wbc_count = len(wbc_clean)

print(f"  Alyuvar (Kırmızı kan hücresi) : {rbc_count} adet")
print(f"  Akyuvar (Beyaz kan hücresi)    : {wbc_count} adet")
print(f"  Toplam hücre                   : {rbc_count + wbc_count} adet")

cv2.imwrite("result.png", result_img)
cv2.imshow("Hucre Islemleri", result_img)
cv2.waitKey(0) 
cv2.destroyAllWindows()