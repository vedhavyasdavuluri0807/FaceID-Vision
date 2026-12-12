# Model Licenses & Attribution

FaceID Vision uses official pre-trained ONNX models published in the [OpenCV Zoo](https://github.com/opencv/opencv_zoo). Model weights are downloaded locally via `scripts/download_models.py` and are excluded from Git tracking.

## 1. YuNet Face Detection (`face_detection_yunet_2023mar.onnx`)

- **Upstream Repository:** https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- **Original Authors / Source:** Shiqi Yu / OpenCV Zoo (`libfacedetection`)
- **License:** MIT License
- **SHA-256:** `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`
- **Purpose in FaceID Vision:** Real-time CPU-first facial bounding box and 5-point landmark detection.

## 2. SFace Facial Recognition (`face_recognition_sface_2021dec.onnx`)

- **Upstream Repository:** https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface
- **Original Authors / Paper:** Yaoyao Zhong, Weihong Deng, et al. — *"SFace: Sigmoid-Constrained Hypersphere Loss for Robust Face Recognition"*
- **License:** Apache License 2.0
- **SHA-256:** `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79`
- **Purpose in FaceID Vision:** Generating 128-dimensional L2-normalized facial embeddings from aligned crops.

## Application Code License

All original FaceID Vision application source code in this repository is licensed under the MIT License (see [LICENSE](../LICENSE)).
