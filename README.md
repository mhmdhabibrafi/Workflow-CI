# Workflow CI — Muhammad Habib Rafi

Pipeline GitHub Actions memakai Python 3.12.7 dan MLflow 2.19.0. Data berasal dari eksperimen Steam milik penulis. Model Logistic Regression dan TF-IDF dipilih dengan enam kombinasi parameter berdasarkan validation macro F1. Test set dievaluasi setelah pemilihan parameter.

```sh
pip install -r MLProject/requirements.txt
MLFLOW_TRACKING_URI=file:./mlruns mlflow run MLProject --env-manager=local
mlflow models build-docker -m MLProject/training_output/model -n sml-steam --env-manager local
```

CI mengeksekusi entry point MLflow Project, meng-commit model dan evaluasi ke `artifacts/`, mengunggah Actions artifact, membangun image dengan `mlflow models build-docker`, dan menguji endpoint `/ping` serta `/invocations` pada container. Model yang sama dapat diambil dari `artifacts/model` untuk serving lokal.

Publikasi Docker Hub memerlukan repository secrets `DOCKERHUB_USERNAME` dan `DOCKERHUB_TOKEN`. Masukkan lewat GitHub Settings > Secrets and variables > Actions; jangan taruh token di source atau chat. Workflow sengaja gagal bila kredensial tidak tersedia agar tidak mengklaim publikasi berhasil.

MLflow remote memakai environment `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, dan `MLFLOW_TRACKING_PASSWORD` sesuai penyedia. URI file pada CI hanya tracking lokal runner, bukan bukti remote tracking persisten.
