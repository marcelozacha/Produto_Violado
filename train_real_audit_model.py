'''
Treinamento de um classificador binário de imagens para auditoria de conformidade.
O modelo resultante (audit_model.h5) é compatível com o código de auditoria em detectviolateproduct.py, que utiliza YOLOv8 para detecção de objetos e TensorFlow/Keras para classificação do estado do produto (Normal vs Violado/Anomalia).
Estrutura de pastas esperada:
dataset/
    normal/      # Imagens de produtos em estado normal
        imagem1.jpg
        imagem2.jpg
        ...
    violado/     # Imagens de produtos violados/anômalos
        imagem1.jpg
        imagem2.jpg
        ...

Ordem das classes fixa: 
    class_names=["normal", "violado"] garante que 0 seja sempre normal e 1 seja sempre violado, evitando inversão de rótulos caso uma pasta esteja vazia ou em ordem alfabética diferente.

Qualidade dos recortes: 
    As imagens dentro de normal e violado devem ser recortes (ROI) semelhantes aos produzidos pelo YOLOv8 no ambiente desejado/camera, não fotos abertas de toda a prateleira.

Desbalanceamento de classes: 
    Se houver muito mais exemplos de normal do que de violado (cenário comum no varejo), você pode calcular class_weight e passar no model.fit(..., class_weight=class_weight) para evitar viés na classe majoritária.    

    Modelo para transfer learning com MobileNetV2 pré-treinada, saída softmax [Prob_Normal, Prob_Violado].
    

    uv run python train_real_audit_model.py
'''

import os
import tensorflow as tf
from tensorflow.keras import layers, models

# Reprodutibilidade
SEED = 42
tf.keras.utils.set_random_seed(SEED)

DATASET_DIR = "dataset"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15
OUTPUT_PATH = "audit_model.h5"


def load_datasets(dataset_dir: str, img_size=(224, 224), batch_size=32, val_split=0.2):
    """
    Carrega imagens das subpastas 'normal' e 'violado', divide em treino e validação,
    normaliza os pixels para [0, 1] e converte os rótulos para one-hot [Prob_Normal, Prob_Violado].
    """
    common_kwargs = {
        "directory": dataset_dir,
        "labels": "inferred",
        "label_mode": "categorical",
        "class_names": ["normal", "violado"],  # Garante índice 0 = normal, índice 1 = violado
        "image_size": img_size,
        "batch_size": batch_size,
        "shuffle": True,
        "seed": SEED,
        "validation_split": val_split,
    }

    train_ds = tf.keras.utils.image_dataset_from_directory(
        subset="training", **common_kwargs
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        subset="validation", **common_kwargs
    )

    normalization_layer = layers.Rescaling(1.0 / 255.0)

    def normalize(images, labels):
        return normalization_layer(images), labels

    train_ds = train_ds.map(normalize, num_parallel_calls=tf.data.AUTOTUNE).prefetch(
        tf.data.AUTOTUNE
    )
    val_ds = val_ds.map(normalize, num_parallel_calls=tf.data.AUTOTUNE).prefetch(
        tf.data.AUTOTUNE
    )

    return train_ds, val_ds


def build_audit_model(input_shape=(224, 224, 3)) -> tf.keras.Model:
    """
    Constrói um classificador binário com saída softmax [Prob_Normal, Prob_Violado]
    usando MobileNetV2 pré-treinada como extrator de características.
    """
    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
        ],
        name="data_augmentation",
    )

    # MobileNetV2 espera entradas na faixa [-1, 1] quando usada com preprocess_input;
    # como o dataset já foi normalizado para [0, 1], mapeamos [0, 1] -> [-1, 1] internamente.
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = layers.Input(shape=input_shape)
    x = data_augmentation(inputs)
    x = layers.Rescaling(2.0, offset=-1.0)(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(2, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    if not os.path.isdir(DATASET_DIR):
        raise FileNotFoundError(
            f"Pasta '{DATASET_DIR}' não encontrada. Crie '{DATASET_DIR}/normal' e '{DATASET_DIR}/violado'."
        )

    train_ds, val_ds = load_datasets(
        dataset_dir=DATASET_DIR,
        img_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        val_split=0.2,
    )

    model = build_audit_model(input_shape=(*IMG_SIZE, 3))
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        )
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    print(f"\nAcurácia final na validação: {val_acc:.2%} (loss: {val_loss:.4f})")

    model.save(OUTPUT_PATH)
    print(f"Modelo salvo em: {os.path.abspath(OUTPUT_PATH)}")


if __name__ == "__main__":
    main()
