'''
    TensorFlow/Keras para gerar o audit_model.h5 compatível com o seu código de auditoria:
    Entrada: (224, 224, 3) normalizada em [0, 1].
    Saída: 
        Dense(2, activation="softmax") no formato [Prob_Normal, Prob_Violado], alinhado com prob_violado = predictions[0][1] do seu loop principal.
    Dados sintéticos: 
        Gera imagens de exemplo com padrões visuais distintos entre classe 0 (Normal) e classe 1 (Violado/Anomalia, simulando marcas/riscos/ruído) para permitir testes rápidos sem depender de um dataset real pronto.
    
    Apenas para validação de pipeline: 
       dados são gerados artificialmente, 
       o audit_model.h5 resultante serve para testar carregamento, formato de tensor e exibição de alertas, 
       não server para decisões reais


       Para treinar com dados reais, substitua a função generate_synthetic_dataset() por carregamento de imagens reais recortadas e rotuladas como Normal ou Violado,
       e ajuste o número de classes, tamanho de entrada e hiperparâmetros conforme necessário.
       Considere também técnicas de aumento de dados (data augmentation) para melhorar a robustez do modelo.
       Considere usar transfer learning com modelos pré-treinados (ex: MobileNet, EfficientNet) para acelerar o treinamento e melhorar a acurácia.


       uv run python train_synthetic_audit_model.py
'''

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# Reprodutibilidade
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

IMG_SIZE = (224, 224)
NUM_CLASSES = 2
OUTPUT_PATH = "audit_model.h5"


def generate_synthetic_dataset(n_samples: int = 400):
    """
    Gera imagens sintéticas (224, 224, 3) em [0, 1] e rótulos one-hot:
      - Classe 0 (Normal): fundo suave com gradiente/padrão limpo
      - Classe 1 (Violado): fundo com riscos/faixas/ruído de alta intensidade
    """
    x_data = np.zeros((n_samples, IMG_SIZE[0], IMG_SIZE[1], 3), dtype=np.float32)
    y_data = np.zeros((n_samples, NUM_CLASSES), dtype=np.float32)

    grid_x, grid_y = np.meshgrid(
        np.linspace(0.2, 0.8, IMG_SIZE[1], dtype=np.float32),
        np.linspace(0.2, 0.8, IMG_SIZE[0], dtype=np.float32),
    )

    for i in range(n_samples):
        is_violated = i % 2 == 1
        base = np.stack(
            [
                0.5 * grid_x + np.random.uniform(-0.05, 0.05),
                0.5 * grid_y + np.random.uniform(-0.05, 0.05),
                0.4 + np.random.uniform(-0.05, 0.05) * np.ones_like(grid_x),
            ],
            axis=-1,
        )
        noise = np.random.normal(0.0, 0.03, size=base.shape).astype(np.float32)
        img = np.clip(base + noise, 0.0, 1.0)

        if is_violated:
            # Simula violação/anomalia com blocos e linhas contrastantes
            for _ in range(np.random.randint(3, 8)):
                r0 = np.random.randint(20, IMG_SIZE[0] - 40)
                c0 = np.random.randint(20, IMG_SIZE[1] - 40)
                h = np.random.randint(8, 28)
                w = np.random.randint(8, 28)
                img[r0 : r0 + h, c0 : c0 + w, 0] = 0.95
                img[r0 : r0 + h, c0 : c0 + w, 1:] = 0.05
            y_data[i, 1] = 1.0  # Classe 1: Violado
        else:
            y_data[i, 0] = 1.0  # Classe 0: Normal

        x_data[i] = img

    indices = np.random.permutation(n_samples)
    return x_data[indices], y_data[indices]


def build_audit_model(input_shape=(224, 224, 3), num_classes=2) -> tf.keras.Model:
    """Cria uma CNN leve compatível com a saída [Prob_Normal, Prob_Violado]."""
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(16, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.GlobalAveragePooling2D(),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    x_train, y_train = generate_synthetic_dataset(n_samples=400)
    x_val, y_val = generate_synthetic_dataset(n_samples=100)

    model = build_audit_model(input_shape=(*IMG_SIZE, 3), num_classes=NUM_CLASSES)
    model.summary()

    model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=5,
        batch_size=32,
        verbose=1,
    )

    val_loss, val_acc = model.evaluate(x_val, y_val, verbose=0)
    print(f"\nAcurácia em validação sintética: {val_acc:.2%}")

    model.save(OUTPUT_PATH)
    print(f"Modelo salvo em: {os.path.abspath(OUTPUT_PATH)}")


if __name__ == "__main__":
    main()
