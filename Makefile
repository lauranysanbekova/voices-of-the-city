CONFIG ?= configs/config.yaml
PY ?= python

.PHONY: install all data embed stage1 stage2 stage3 router drift test lint api docker smoke notebook mlflow

install:
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e .

all:      ; $(PY) -m voices.cli all     --config $(CONFIG)
data:     ; $(PY) -m voices.cli data    --config $(CONFIG)
embed:    ; $(PY) -m voices.cli embed   --config $(CONFIG)
stage1:   ; $(PY) -m voices.cli stage1  --config $(CONFIG)
stage2:   ; $(PY) -m voices.cli stage2  --config $(CONFIG)
stage3:   ; $(PY) -m voices.cli stage3  --config $(CONFIG)
router:   ; $(PY) -m voices.cli router  --config $(CONFIG)
drift:    ; $(PY) -m voices.cli drift   --config $(CONFIG)
smoke:    ; $(PY) -m voices.cli all     --config configs/smoke.yaml

test:     ; $(PY) -m pytest -q
lint:     ; ruff check src app tests
api:      ; MODEL_DIR=models uvicorn app.main:app --reload --port 8000
docker:   ; docker build -t voices-router . && docker run --rm -p 8000:8000 voices-router
mlflow:   ; MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri ./mlruns
notebook: ; jupyter nbconvert --to notebook --execute --inplace notebooks/voices_of_the_city.ipynb --ExecutePreprocessor.timeout=-1
