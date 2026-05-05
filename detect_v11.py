from ultralytics import YOLO
import cv2

# 1. En iyi ağırlığı yüklüyoruz (Klasör yolunu kontrol edin!)
model = YOLO('runs/detect/FastStroke_v11_Zeynep/weights/best.pt')

# 2. Kamerayı başlat (0 genellikle varsayılan kameradır)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Kamera açılmadı! Lütfen izinleri kontrol edin.")
    exit()

print("Kamera açıldı! Çıkmak için 'q' tuşuna basın.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Model tahmini yapıyor
    results = model(frame, conf=0.5) # 0.5 güven eşiği (İsteğe göre düşürülebilir)

    # Sonuçları ekrana çiz
    annotated_frame = results[0].plot()

    # Görüntüyü göster
    cv2.imshow("TeleStroke V11 Canli Tespit", annotated_frame)

    # 'q' tuşuna basınca kapat
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()