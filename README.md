# Automated Handwritten Form Recognition

[English](README.md) | [Português (Brasil)](README.pt-BR.md)

A computer vision and machine learning pipeline that converts photographs of structured handwritten forms into machine-readable data, combining classical image processing, character recognition, and confidence-based human review.

**Python · OpenCV · PyTorch · Computer Vision · Deep Learning**

Developed as the final project for the Digital Image Processing course in Computer Engineering at UTFPR, Apucarana campus.

## Key results

| Experiment | Observed result |
| --- | --- |
| Synthetic forms containing handwritten MNIST digits | 98.9% end-to-end per-digit accuracy with CNN |
| Separate synthetic test set (300 forms, 1,200 fields) | 95.2% exact field accuracy |
| Automatically accepted fields in that test set | 99.5% accuracy, with 10.7% of fields flagged for review |
| Reported CPU processing benchmark | Approximately 56 ms per form |
| Real photographs | Page detected in 29 of 30 photographs; complete grid in 23 of 30 |
| Real-image test subset (20 photographs) | 77.5% exact field accuracy; 1.2% of fields incorrectly accepted without review |

Synthetic and real-image results are reported separately because their difficulty and evaluation conditions differ. The real-image results are exploratory: the dataset is small, and some adjustments were informed by observations made before the test split.

## Recognition demo

A photographed handwritten test form and the corresponding annotated output, taken from the original FichaLida academic presentation. The form values are fictional.

| Input photograph | Recognition result |
| :---: | :---: |
| <img src="docs/assets/form-input.png" height="300" alt="Photograph of a handwritten test form"> | <img src="docs/assets/form-recognition-result.png" height="300" alt="Recognized form with green accepted fields and a red blank grade field"> |

Green annotations indicate automatically accepted fields; red annotations identify fields requiring review. In this example, the blank grade field is flagged.

## Processing pipeline

```mermaid
flowchart TD
  A[Input photograph] --> B[Preprocessing]
  B --> C[Page detection]
  C --> D[Perspective correction]
  D --> E[Adaptive binarization]
  E --> F[Grid and field localization]
  F --> G[Character segmentation and normalization]
  G --> H[Character classification]
  H --> I[Field reconstruction and confidence checks]
  I --> J[Structured JSON output]
  I --> K[Flag fields for human review]
```

| Stage | Method |
| --- | --- |
| Preprocessing | Grayscale conversion, CLAHE, blur |
| Page detection | Canny edges, contours, quadrilateral approximation, brightness-based fallback |
| Rectification | Homography and layout-based orientation |
| Binarization | Otsu and adaptive thresholding |
| Grid detection | Morphological operations, probabilistic Hough transform, contour hierarchy |
| Character segmentation | Connected components, noise filtering, grouping, 28 × 28 normalization |
| Classification | Template matching, multilayer perceptron (MLP), convolutional neural network (CNN) |
| Structured output | Dynamic-programming field alignment, confidence checks, JSON serialization |

The pipeline targets forms with a predefined layout and individual character boxes. It is not a general-purpose handwritten text recognition system.

## Visual evaluation

The following figures are original outputs saved in the [classifier comparison notebook](notebooks/comparacao_classificadores.ipynb). Their labels are in Brazilian Portuguese. They illustrate the notebook's own experimental runs; sample sizes and metrics can differ from the separate README benchmarks.

### End-to-end classification

![Accuracy comparison across synthetic form scenarios, with confidence intervals](docs/assets/end-to-end-accuracy.png)

### Confidence-based review

![Field-level coverage versus accuracy for the three classifiers](docs/assets/field-coverage-accuracy.png)

<details>
<summary>Additional classifier diagnostics</summary>

**MNIST confusion matrices (off-diagonal errors only)**

![Off-diagonal confusion matrices comparing classifier errors](docs/assets/confusion-matrices.png)

**Robustness to rotation, stroke thickness, and broken strokes**

![Classifier accuracy under controlled image perturbations](docs/assets/classifier-robustness.png)

**Examples of classifier disagreement**

![Handwritten digit examples where at least one classifier made an error](docs/assets/classifier-disagreements.png)

</details>

## Engineering decisions

- **Hybrid approach:** classical computer vision handles geometry and segmentation, while learned classifiers recognize isolated characters.
- **Robust page detection:** brightness-based segmentation provides a fallback when edge-based detection fails.
- **Adaptive grid extraction:** morphology and filtered Hough line segments repair broken grid lines while limiting interference from handwriting.
- **Consistent preprocessing:** training examples and segmented input characters use the same normalization pipeline.
- **Classifier comparison:** template matching, MLP, and CNN share a common prediction interface and are evaluated under comparable conditions.
- **Human-in-the-loop review:** missing fields, unexpected box counts, low-confidence predictions, and internal blank boxes are flagged instead of silently accepted.
- **Reproducible evaluation:** synthetic form generation provides known ground truth for geometry, segmentation, classification, and field-level metrics.

Detailed implementation notes and design trade-offs are preserved in the [Portuguese documentation](README.pt-BR.md).

## Experimental evaluation

### End-to-end digit classification

Each form scenario below contains 100 synthetic sheets. The handwritten scenario uses digits from the MNIST test set, while the font-based scenario uses simulated handwriting.

| Classifier | MNIST test | Printed | Handwritten | Simulated fonts |
| --- | ---: | ---: | ---: | ---: |
| Template matching | 93.8% | 91.8% | 93.2% | 76.1% |
| MLP | 98.5% | 100% | 97.1% | 92.5% |
| CNN | 99.2% | 100% | 98.9% | 94.4% |

The form-level pipeline metrics count characters lost during earlier processing stages as errors.

### Field-level accuracy and review

Confidence thresholds were selected using one synthetic dataset and checked against a separate dataset of 300 sheets and 1,200 fields.

| Classifier | Exact field accuracy | Character error rate | Flagged for review | Accuracy of accepted fields | Incorrect fields accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Template matching | 82.5% | 6.8% | 92.9% | 100% | 0.0% |
| MLP | 93.3% | 2.7% | 21.2% | 99.0% | 0.8% |
| CNN | 95.2% | 1.8% | 10.7% | 99.5% | 0.4% |

The CNN offers the strongest balance between automatic acceptance and recognition accuracy in this synthetic experiment.

### Real-image evaluation

Thirty mobile-phone photographs were collected under varied lighting, viewing angles, and handwriting conditions. Ten were designated for adjustment and twenty for testing.

| Metric on the 20-image test subset | Before adjustments | After adjustments |
| --- | ---: | ---: |
| Exact field accuracy | 73.8% | 77.5% |
| Box accuracy on forms with a complete grid | 93.8% | 96.4% |
| Fields flagged for review | 46.2% | 40.0% |
| Incorrect fields accepted without review | 2.5% | 1.2% |

### Known limitations

- Strong shadows, cropped pages, and low foreground/background contrast can prevent reliable page or grid detection.
- Handwriting that touches opposing grid walls can be mistaken for a table line.
- Some handwritten digit shapes are underrepresented in MNIST; synthetic augmentation does not fully resolve this domain gap.
- Real-image adjustments were informed by errors observed before the split, so the reported post-adjustment test performance may be optimistic.
- Confidence thresholds were calibrated on synthetic data and require further real-image validation.

See the [classifier comparison notebook](notebooks/comparacao_classificadores.ipynb) and [original experimental documentation](README.pt-BR.md) for detailed methodology, additional benchmarks, and error analysis.

## Repository structure

```text
src/          Image processing, segmentation, classification and output modules
scripts/      Synthetic data generation, training, evaluation and labeling tools
data/         Dataset and annotation directories
formulario/   Printable blank A4 form
modelos/      Trained models (not version-controlled)
notebooks/    Experiments and classifier comparisons
saidas/       Generated results (not version-controlled)
```

## Getting started

### Installation

On Linux or macOS, create a Python virtual environment and install the CPU version of PyTorch and the remaining dependencies:

```bash
git clone https://github.com/ThiagoCristovao/leitor-formularios.git
cd leitor-formularios
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Training

The digit classifiers use MNIST; the letter CNN uses EMNIST Letters. Download the datasets and follow the training instructions in the [Portuguese README](README.pt-BR.md#instalação), then run:

```bash
python scripts/treinar_classificadores.py
```

The datasets and trained model files are not included in version control.

### Run recognition

After training, process one or more photographs and generate annotated previews:

```bash
python scripts/ler_formulario.py foto1.jpg foto2.jpg --saida leitura.json --visualizar saidas/leituras
```

The JSON output contains each field's recognized value, character positions, prediction confidence, review status, and review reasons. Annotated previews distinguish automatically accepted fields from fields requiring review.

A [blank printable form](formulario/formulario_a4.pdf) is available for testing. Print at actual size (100%) and photograph it with all four corners visible.

### Reproduce experiments

```bash
python scripts/gerar_sintetico.py
python scripts/testar_etapas.py 100
python scripts/avaliar_classificacao.py 100
```

The real-image labeling and evaluation tools are also documented in [README.pt-BR.md](README.pt-BR.md). Real photographs are excluded from version control; reproduce real-image experiments using appropriately collected and labeled data. The committed enrollment numbers, ages, class identifiers, and grades in `data/rotulos/rotulos.csv` are fictional test values, as confirmed by the project author.

## Academic context

**Project:** Automated Handwritten Form Recognition  
**Course:** Digital Image Processing  
**Program:** Computer Engineering  
**Institution:** Federal University of Technology – Paraná (UTFPR), Apucarana campus

This academic project demonstrates an end-to-end approach to document image processing, machine learning evaluation, and confidence-based decision-making.
