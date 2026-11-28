---
title: Chest AI backend
emoji: 🫁
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

Private inference API for the Chest AI research prototype (CT malignancy detector on a frozen DINOv2 encoder + lung histology classifier, tumor board, reports).
Hardware: CPU basic is enough. The first request after a start loads the models (about 8 s); the encoder weights (~350 MB) are baked into the image, nothing is downloaded at runtime.
Not a medical device. See the project's DEPLOY.md.
