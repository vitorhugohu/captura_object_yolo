from ultralytics import YOLO
from ultralytics.solutions import object_counter
import cv2

# =============================
# CONFIGURAÇÕES INICIAIS
# =============================

# Carrega o modelo YOLO
model = YOLO("yolov8n.pt")

# Abre o vídeo (ou use 0 para webcam)
#video_path = "C:/Users/vitor/Videos/Captures/carros.mp4"
cap = cv2.VideoCapture(0) # Pegando imagem da webcam do computador
assert cap.isOpened(), "Erro ao abrir o vídeo!"

# Obtém largura, altura e FPS do vídeo
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# Define classes a contar (2 = carro no dataset COCO)
classes_to_count = [0, 2]  # Identificando pessoas e carros

# Define região poligonal de contagem
region_points = [(20, 400), (1080, 464), (1000, 360), (20, 360)]

# Saída de vídeo
output_path = "object_counting_output.mp4"
video_writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

# =============================
# INICIALIZA O CONTADOR
# =============================

counter = object_counter.ObjectCounter()
counter.model = model                  # Usa o modelo YOLO
counter.classes = classes_to_count     # Classes a contar (ex: carro = 2)
counter.region = region_points         # Define a região de contagem
counter.show = False                   # Não exibe janela da lib
counter.draw_tracks = True             # Mostra trilhas de tracking
counter.line_thickness = 2             # Espessura das linhas
counter.view_img = False               # Evita abrir janelas automáticas

print("Contador de objetos iniciado...")

# =============================
# LOOP PRINCIPAL DE PROCESSAMENTO
# =============================

while True:
    success, frame = cap.read()
    if not success:
        break

    results = model.track(frame, persist=True, classes=classes_to_count)

    # Processa a contagem, mas NÃO guarda retorno — só atualiza o estado interno
    try:
        counter.process(frame, results)
    except TypeError:
        counter.process(frame)

    # Usa uma cópia do frame para desenhar e mostrar
    counted_frame = frame.copy()

    carros_detectados = 0
    for r in results:
        for box in r.boxes:
            if int(box.cls[0]) == 2:
                carros_detectados += 1

    cv2.putText(counted_frame, f"Carros detectados: {carros_detectados}", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Contagem de Veículos", counted_frame)
    video_writer.write(counted_frame)

    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

# =============================
# FINALIZAÇÃO
# =============================
cap.release()
video_writer.release()
cv2.destroyAllWindows()

print(f"✅ Vídeo salvo em: {output_path}")