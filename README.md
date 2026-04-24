# Road Damage Detection - Pothole Detection

This project trains a TensorFlow Vision Transformer model on the uploaded YOLOv8 pothole segmentation dataset, converts polygon labels to bounding boxes, evaluates accuracy/precision/recall/F1/confusion matrix, plots graphs, and draws pothole boxes with confidence scores using OpenCV.

## How to run

1. Unzip this project.
2. Open terminal inside the project folder.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Start Jupyter:
   ```bash
   jupyter notebook
   ```
5. Open `Road_Damage_Pothole_Detection_ViT_TensorFlow.ipynb`.
6. Run all cells from top to bottom.
7. After training, outputs are saved in:
   - `outputs/models/pothole_vit_detector.keras`
   - `outputs/graphs/`
   - `outputs/predictions/`

## Single image prediction

Inside the notebook, edit:
```python
TEST_IMAGE_PATH = "path/to/your/road_image.jpg"
```
Run the prediction cell. If a pothole is detected, the notebook draws a purple rectangle, label, and confidence score. If no pothole is detected, it saves the image unchanged.

## Notes

- The uploaded dataset is already included under `data/Pothole_Segmentation_YOLOv8`.
- Increase `EPOCHS` for better results. Start with 10-20 epochs, then train longer if needed.
- This model uses TensorFlow/Keras transformer encoder blocks, OpenCV for image IO and drawing, and sklearn for metrics.
