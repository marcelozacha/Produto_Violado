
# Monitor de Auditoria Mercados/Mercearias/Padarias com Visão Computacional (YOLOv8 + TensorFlow)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Ultralytics YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8-FF2A85?style=for-the-badge)](https://github.com/ultralytics/ultralytics)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Array%20Ops-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![uv](https://img.shields.io/badge/uv-Package%20Manager-DE5FE9?style=for-the-badge)](https://docs.astral.sh/uv/)

---

## Resumo Executivo

Estabelecimentos comerciais perdem receita diariamente devido a avarias, adulterações e violações de embalagens que passam despercebidas em monitoramentos manuais ou câmeras passivas. Este projeto implementa um pipeline de visão computacional em tempo real que combina **YOLOv8** para localizar e filtrar itens de interesse no fluxo de vídeo, **OpenCV** para captura, recorte seguro de ROI e visualização com alertas visuais, e um modelo CNN com **TensorFlow/Keras** para classificar cada produto entre estado normal ou violado com base em um limiar configurável (`prob_violado > 0.70`), entregando uma base pronta para auditoria visual e futura integração com APIs de registro de perdas.

---

## Problema, Solução e Fluxo de Funcionamento

### 1. Problema e Solução (Visão de Negócio)

```mermaid
flowchart LR
    subgraph P["Problema no Varejo"]
        A["Câmeras passivas sem análise semântica"] --> B["Avarias e violações só são notadas tarde"]
        B --> C["Quebra operacional e perda financeira"]
    end

    subgraph S["Solução Proposta (Pipeline Híbrido)"]
        D["Detecção rápida de itens relevantes (YOLOv8)"] --> E["Classificação fina de integridade (TensorFlow)"]
        E --> F["Alerta visual imediato + gancho para API de perdas"]
    end

    P -. "Substituído por" .-> S
```

### 2. Fluxo de Execução

```mermaid
flowchart TD
    A["Início: carrega yolov8n.pt e audit_model.h5"] --> B["Abre captura de vídeo (cv2.VideoCapture)"]
    B --> C{"Frame capturado?"}
    C -- "Não" --> Z["Encerra loop, libera câmera e fecha janelas"]
    C -- "Sim" --> D["Executa inferência YOLOv8 no frame"]
    D --> E["Itera sobre caixas detectadas (boxes)"]
    E --> F{"cls_id em CLASSES_DE_INTERESSE?"}
    F -- "Não" --> E
    F -- "Sim" --> G["Recorta ROI com proteção de bordas (max/min)"]
    G --> H{"crop.size > 0?"}
    H -- "Não" --> E
    H -- "Sim" --> I["preprocess_for_tf: resize 224x224, /255.0, expand_dims"]
    I --> J["model_tf.predict -> extrai prob_violado (predictions[0][1])"]
    J --> K{"prob_violado > 0.70?"}
    K -- "Sim" --> L["Define rótulo ALERTA: Violado (%) e cor vermelha"]
    K -- "Não" --> M["Define rótulo Produto OK e cor verde"]
    L --> N["Desenha retângulo e texto no frame"]
    M --> N
    N --> E
    E -- "Fim das detecções do frame" --> O["Exibe janela 'Monitor de Auditoria Comercial'"]
    O --> P{"Tecla 'q' pressionada?"}
    P -- "Não" --> C
    P -- "Sim" --> Z
```

---

## Tecnologias Utilizadas

| Tecnologia | Resolve |
| :--- | :--- |
| **Python 3.10+** | Linguagem principal de orquestração e lógica de negócio |
| **Ultralytics YOLOv8** | Detecção de objetos em tempo real | 
| **TensorFlow / Keras** | Classificação secundária de estado do produto |
| **OpenCV (`cv2`)** | Captura de vídeo, pré-processamento espacial e HUD |
| **NumPy** | Manipulação matricial e formatação de tensores | 
| **uv** | Gerenciamento rápido de ambiente virtual e dependências |

---

## Inicialização com `uv`

### 1. Pré-requisitos locais
Certifique-se de ter na raiz do projeto:
* `yolov8n.pt` (baixado automaticamente pela Ultralytics na primeira execução ou fornecido localmente).
* `audit_model.h5` (modelo Keras treinado para entrada `(224, 224, 3)` e saída binária com índice `1` representando a classe de violação/anomalia).

### 2. Inicialização do ambiente e execução

```bash
# Inicializa o projeto (caso ainda não exista pyproject.toml)
uv init

# Instala as dependências necessárias
uv add opencv-python numpy tensorflow ultralytics

# Executa o monitor de auditoria
uv run python detectviolateproduct.py
```

> **Dica:** Para encerrar a execução de forma limpa, pressione a tecla **`q`** com a janela do monitor em foco.

---

## Informações Importantes e Pontos de Atenção

* **Compatibilidade do modelo `audit_model.h5`:** O código espera uma entrada redimensionada para `(224, 224, 3)` normalizada em `[0, 1]` e uma saída com `predictions[0][1]` indicando a probabilidade de violação. Se o seu modelo tiver outro formato de saída (ex.: `sigmoid` com `predictions[0][0]`), ajuste o índice antes de colocar em produção.
* **Classes e fonte de vídeo:** `CLASSES_DE_INTERESSE = [39, 41]` usa IDs do dataset COCO; adapte esses IDs ou treine um detector customizado para os SKUs reais do estabelecimento. `cv2.VideoCapture(0)` aponta para a câmera local padrão (pode ser substituído pelo índice de outra câmera ou URL RTSP).
* **Desempenho em tempo real:** Chamar `model_tf.predict()` individualmente dentro do `for` de cada detecção pode gerar gargalo em CPUs ou quando há muitos objetos na tela. Em cenários de maior carga, considere agrupar os recortes em um único *batch* e aplicar *tracking* ou intervalo de frames.
* **Persistência e integração:** Atualmente o alerta é exibido na tela (`ALERTA: Violado`); o ponto de integração com APIs, webhooks ou banco de dados de perdas está indicado no bloco da regra de negócio (`prob_violado > 0.70`).

---

## Treino de Modelo

Modelo pré-treinado MobilenetV2

Sintético para teste de pipeline - gera imagens com e sem ruido para teste de classes apenas.
Real - treina com imagens fornecidas para duas classes normal e violado com as caracteristicas ambientais.


