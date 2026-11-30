.PHONY: install demo build benchmark gallery report app api test

IMAGES ?= data/bdd100k/images/100k/val
LABELS ?= data/bdd100k/labels/det_20/det_val.json
MODELS ?= openai/clip-vit-base-patch32 google/siglip-base-patch16-224

install:     ## everything
	pip install -e ".[all]"

demo:        ## synthetic end-to-end check, no downloads
	python -m scenario_search.cli demo
	python -m scenario_search.report --results results/synthetic

build:       ## embed BDD100K val with both models
	python -m scenario_search.cli build --source bdd100k --images $(IMAGES) --labels $(LABELS) --model $(MODELS)

benchmark:
	python -m scenario_search.cli benchmark --models $(MODELS)

gallery:
	python -m scenario_search.cli gallery "a cyclist at night in the rain" "a road blocked by construction cones" "a snowy highway with low visibility"

report:
	python -m scenario_search.report --results results

app:
	streamlit run app/streamlit_app.py

api:
	uvicorn scenario_search.api:app --port 8000

test:
	pytest -q
