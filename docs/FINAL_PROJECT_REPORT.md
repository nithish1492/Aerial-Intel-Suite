# Aerial Object Classification & Detection
## Final Technical Model Evaluation Report

### 1. Project objective
Classify aerial RGB images as **Bird** or **Drone**, and detect/localize these objects using YOLOv8. The application uses a FastAPI inference backend and Streamlit dashboard.

### 2. Dataset inventory
**Classification archive**
| Split | Bird | Drone | Total |
|---|---:|---:|---:|
| Train | 1,414 | 1,248 | 2,662 |
| Validation | 217 | 225 | 442 |
| Test | 121 | 94 | 215 |
| **Total** | **1,752** | **1,567** | **3,319** |

**Object-detection archive (actual supplied archive)**
| Split | Images |
|---|---:|
| Train | 2,728 |
| Validation | 448 |
| Test | 224 |
| **Total** | **3,400** |

The detection counts differ from the brief's 2,662 / 442 / 215 split. This report records the archive actually used. The archive contains 81 empty annotation files, retained as supplied.

### 3. Preprocessing and augmentation
Classification images are resized to 224×224 RGB. `ToTensor()` scales pixel values to [0, 1], followed by ImageNet mean/std standardization. Training augmentation includes horizontal flips, rotation, brightness/contrast/saturation jitter and random resized crops. Validation/test preprocessing is deterministic.

### 4. Classification model comparison
| Metric | Custom CNN | MobileNetV3-Small |
|---|---:|---:|
| Test accuracy | 86.51% | 97.21% |
| Weighted precision | 86.50% | 97.26% |
| Weighted recall | 86.51% | 97.21% |
| Weighted F1 | 86.50% | 97.20% |
| Training time | 438.91 sec | 163.66 sec |

**Selected classifier:** MobileNetV3-Small based on its stronger held-out test metrics. The deployed classifier is `models/best_classifier.pt`; the Custom CNN checkpoint is retained separately.

### 5. YOLOv8 held-out test results
| Metric | Test result |
|---|---:|
| Precision | 86.24% |
| Recall | 76.89% |
| mAP@50 | 79.83% |
| mAP@50–95 | 50.05% |

The detector checkpoint is `models/best_yolo.pt`. The API returns detected classes, confidence and bounding-box coordinates. Local demonstration screenshots show successful bird and drone detections.

### 6. System architecture
```mermaid
flowchart TD
    A[User uploads aerial image] --> B[Streamlit dashboard]
    B --> C[FastAPI REST API]
    C --> D{Analysis mode}
    D -->|Classification| E[MobileNetV3-Small]
    D -->|Object detection| F[YOLOv8]
    E --> G[Bird / Drone probabilities]
    F --> H[Labels + confidence + bounding boxes]
    G --> I[Dashboard visualization]
    H --> I
```

### 7. Requirement coverage
- Dataset inspection and class counts: completed.
- Resize, tensor scaling, normalization and augmentation: implemented.
- Custom CNN and transfer learning: trained and evaluated.
- Early stopping and checkpoint saving: implemented in classifier training.
- Accuracy, precision, recall, F1, confusion matrix and classification report: included in classification JSON reports.
- Accuracy/loss history: included in classification reports and displayed in Model Operations.
- YOLOv8 training, validation, test evaluation and inference: implemented / artifacts included.
- Streamlit upload, confidence and bounding-box output: demonstrated locally.
- Remaining external activities: GitHub publication and demonstration video recording.

### 8. Limitations and responsible use
This is an educational decision-support prototype. Confidence scores are not calibrated probabilities of safety or threat. Performance may vary with altitude, weather, lighting, optics, motion blur, object scale and domain shift. Do not use it as the sole basis for security, defense, aviation or wildlife decisions without independent field validation.

### 9. Reproducibility
See `README.md` for Windows setup, training commands, API endpoints and Streamlit launch instructions. Trained weights and evaluation JSON files are included in this package.
