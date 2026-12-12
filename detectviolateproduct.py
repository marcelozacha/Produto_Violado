import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO

# 1. Carrega os modelos (Certifique-se de ter os arquivos locais)
model_yolo = YOLO("yolov8n.pt")
# Exemplo de modelo TF treinado para classificar o estado do produto (0: Normal, 1: Violado/Anomalia)
# Para testes rápidos, você pode criar uma CNN simples no TensorFlow e salvá-la como 'audit_model.h5'
model_tf = tf.keras.models.load_model("audit_model.h5")

# Configurações de exibição e captura
cap = cv2.VideoCapture(0)  # Câmera do estabelecimento
CLASSES_DE_INTERESSE = [39, 41]  # IDs do COCO dataset: 39 (bottle), 41 (cup) por exemplo

def preprocess_for_tf(cropped_img):
    """Prepara o recorte do YOLO para o padrão de entrada do TensorFlow"""
    img_resized = cv2.resize(cropped_img, (224, 224))  # Resolução comum (ex: MobileNet)
    img_array = img_resized / 255.0                    # Normalização [0, 1]
    img_tensor = np.expand_dims(img_array, axis=0)     # Formato (1, 224, 224, 3)
    return img_tensor

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Passo 1: Detecção de Objetos com YOLOv8
    results = model_yolo(frame, verbose=False)
    
    for r in results[0].boxes:
        cls_id = int(r.cls[0])
        
        # Filtra apenas objetos que fazem sentido para o negócio
        if cls_id in CLASSES_DE_INTERESSE:
            # Coordenadas da caixa delimitadora
            x1, y1, x2, y2 = map(int, r.xyxy[0])
            
            # Recorta a Região de Interesse (ROI) com segurança de bordas
            crop = frame[max(0, y1):min(frame.shape[0], y2), max(0, x1):min(frame.shape[1], x2)]
            
            if crop.size > 0:
                # Passo 2: Análise Avançada com TensorFlow
                tf_input = preprocess_for_tf(crop)
                predictions = model_tf.predict(tf_input, verbose=0)
                
                # Supondo saída binária: [Prob_Normal, Prob_Violado]
                prob_violado = predictions[0][1] 
                
                # Regra de negócio: Se houver anomalia, gera alerta visual vermelho
                if prob_violado > 0.70:
                    label = f"ALERTA: Violado ({prob_violado*100:.1f}%)"
                    color = (0, 0, 255)  # Vermelho
                    # Aqui você integraria uma API para registrar a perda no banco de dados do cliente
                else:
                    label = "Produto OK"
                    color = (0, 255, 0)  # Verde
                
                # Desenha os resultados na tela comercial
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Exibe o monitor de auditoria
    cv2.imshow("Monitor de Auditoria Comercial - CV2 + YOLO + TF", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
