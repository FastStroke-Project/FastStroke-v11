from ultralytics import YOLO
import torch
import os

def main():
    # 1. GPU Kontrolü
    print(f"CUDA (NVIDIA) Kullanılabilir mi?: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Cihaz Adı: {torch.cuda.get_device_name(0)}")

    # 2. YOLOv11 Modeli
    # Bilgisayarında yoksa otomatik olarak yolo11n.pt dosyasını indirir.
    model = YOLO('yolo11n.pt') 

    # 3. Eğitimi Başlat
    # data.yaml dosyasının yolunu kontrol etmeyi unutma!
    # Eğitimi Başlat
    model.train(
        data='TeleStroke.v1i.yolov11/data.yaml',  # BURAYI BÖYLE GÜNCELLE
        epochs=100, 
        imgsz=640, 
        batch=4, 
        workers=0, 
        device=0, 
        name='FastStroke_v11_Zeynep',
        exist_ok=True
    )

if __name__ == '__main__':
    main()