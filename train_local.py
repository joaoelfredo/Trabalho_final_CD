"""Treina o YOLO no dataset de controles de PS5 e avalia no conjunto de teste.

Uso: python train_local.py
Requer GPU com CUDA (testado em RTX 4060). Sem GPU, troque device=0 por device='cpu'.
"""
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolov8s.pt")  # pesos do COCO como ponto de partida
    model.train(
        data="dataset/data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        device=0,
        patience=20,
        name="ps5_controller",
    )

    # avalia no split de teste (47 imagens que o modelo nao viu)
    metrics = model.val(data="dataset/data.yaml", split="test", name="ps5_controller_test")
    rd = metrics.results_dict
    print("\n--- metricas no teste ---")
    print("Precision   :", round(rd["metrics/precision(B)"], 4))
    print("Recall      :", round(rd["metrics/recall(B)"], 4))
    print("mAP@0.5     :", round(rd["metrics/mAP50(B)"], 4))
    print("mAP@0.5:0.95:", round(rd["metrics/mAP50-95(B)"], 4))
