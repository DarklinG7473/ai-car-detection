from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.info()

results = model.train(data="store.yaml", epochs=100)