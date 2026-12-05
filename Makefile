.PHONY: setup sample repro train test predict mlflow-ui clean
export PYTHONPATH := src

setup:
	pip install -r requirements.txt && pip install -e .

sample:            # synthetic fixture ONLY if you do not have the real NVDA CSV yet
	python scripts/make_sample_data.py --with-bad-rows

repro:             # full pipeline via DVC: prepare -> featurize -> train
	dvc repro

train:             # same as repro, forcing the train stage
	dvc repro --force train

test:
	pytest -q

predict:
	python -m nvda_mlops.predict

mlflow-ui:
	mlflow ui --backend-store-uri ./mlruns --port 5000
