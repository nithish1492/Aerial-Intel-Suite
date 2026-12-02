# System Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit Dashboard]
    UI --> API[FastAPI Backend]
    API --> CL[MobileNetV3 Classifier]
    API --> YO[YOLOv8 Detector]
    CL --> OUT1[Bird / Drone scores]
    YO --> OUT2[Class + confidence + boxes]
    OUT1 --> UI
    OUT2 --> UI
    DS[Source datasets] --> TR[Training scripts]
    TR --> CL
    TR --> YO
    TR --> REP[Evaluation reports]
    REP --> UI
```
