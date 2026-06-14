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

    precisao  = round(rd["metrics/precision(B)"], 4)
    recall    = round(rd["metrics/recall(B)"], 4)
    map50     = round(rd["metrics/mAP50(B)"], 4)
    map50_95  = round(rd["metrics/mAP50-95(B)"], 4)

    print("\n" + "=" * 36)
    print(f"{'MÉTRICAS NO CONJUNTO DE TESTE':^36}")
    print("=" * 36)
    print(f"{'Métrica':<20} {'Valor':>10}")
    print("-" * 36)
    print(f"{'Precision':<20} {precisao:>10.4f}")
    print(f"{'Recall':<20} {recall:>10.4f}")
    print(f"{'mAP@0.5':<20} {map50:>10.4f}")
    print(f"{'mAP@0.5:0.95':<20} {map50_95:>10.4f}")
    print("=" * 36)
