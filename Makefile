# CS506 pipeline. Run from the repository root in an activated virtual environment.
.DEFAULT_GOAL := help
.NOTPARALLEL:
SHELL := /bin/sh
PYTHON ?= python
TORCH_SPEC ?= torch
TORCH_INDEX ?=
DATA_ID ?= v1
RUN_ID ?= v1
N_JOBS ?= 4
THREADS ?= 2
CONFIRM_FINAL ?= 0
SMOKE_ID ?= v1
SMOKE_DEVICE ?= cpu
SMOKE_LIMIT ?= 5
SMOKE_DEV_SPEAKERS ?= 6
SMOKE_TEST_SPEAKERS ?= 2

RAW := data/raw/final_$(DATA_ID)
PROCESSED := data/processed/final_$(DATA_ID)
FEATURES := data/features/final_$(DATA_ID)_$(RUN_ID)
RUN := results/experiments/final_$(DATA_ID)_$(RUN_ID)
VIZ := results/visualizations/final_$(DATA_ID)_$(RUN_ID)
TRAIN_RAW := $(RAW)/train-other-500_base.en_results.csv
TEST_RAW := $(RAW)/test-other_base.en_results.csv
TRAIN := $(PROCESSED)/train-other-500_base.en_processed.csv.gz
TEST := $(PROCESSED)/test-other_base.en_processed.csv.gz
# Keep pre-CV audits outside RUN: experiments.py requires a nonexistent run directory.
AUDITS := results/audits/final_$(DATA_ID)_$(RUN_ID)
SMOKE_RAW_DIR := data/raw/smoke_phase6_$(SMOKE_ID)
SMOKE_PROCESSED_DIR := data/processed/smoke_phase6_$(SMOKE_ID)
SMOKE_RAW ?= $(SMOKE_RAW_DIR)/synthetic.csv
SMOKE_TRAIN := $(SMOKE_PROCESSED_DIR)/preliminary.csv.gz
SMOKE_FEATURES := data/features/smoke_phase6_$(SMOKE_ID)
SMOKE_RUN := results/experiments/smoke_phase6_$(SMOKE_ID)
SMOKE_VIZ := results/visualizations/smoke_phase6_$(SMOKE_ID)
SMOKE_AUDITS := results/audits/smoke_phase6_$(SMOKE_ID)
REAL_RAW := $(SMOKE_RAW_DIR)/real_sample.csv
REAL_PROCESSED := $(SMOKE_PROCESSED_DIR)/real_sample.csv.gz

.PHONY: help setup nltk verify-env verify-cuda test check smoke collection-smoke \
        preflight collect-train collect-test collect preprocess validate features cv fit evaluate visualize verify final

help:
	@printf '%s\n' 'CS506 WER pipeline (default: help; no data collection)' \
	  '  make setup                 Install dependencies' \
	  '  make test                  Compile and run all unit tests' \
	  '  make reproduce             Rebuild every reported study result on CPU from data/release (about 1.5 h)' \
	  '  make summary-figure        Rebuild the README summary figure from committed predictions (seconds)' \
	  '  make figures               Redraw the README figures from committed result tables (seconds)' \
	  '  make showcase-check        Validate the interactive website and its data dependencies' \
	  '  make showcase-serve        Validate and launch Phonetic Lab locally on port 8000' \
	  '  make showcase-verify       Verify showcase release files locally and over HTTP' \
	  '  make check                 Check environment, compile, run all tests' \
	  '  make smoke                 Small synthetic raw-to-dashboard test (no network/audio)' \
	  '  make smoke SMOKE_RAW=/path/to/legacy.csv SMOKE_ID=prelim  Existing preliminary data' \
	  '  make collection-smoke      Five real clips, CPU by default; resume automatically' \
	  '  make verify-cuda           Test actual CUDA FP16 computation' \
	  '  make final CONFIRM_FINAL=1  FULL CUDA collection + research pipeline' \
	  '  Final stages: collect-train collect-test collect preprocess validate features cv fit evaluate visualize verify' \
	  '  All final stages require CONFIRM_FINAL=1 and execute missing prerequisites.' \
	  '  Variables: PYTHON, TORCH_SPEC, TORCH_INDEX, DATA_ID, RUN_ID, N_JOBS, THREADS, SMOKE_ID, SMOKE_DEVICE, SMOKE_LIMIT, SMOKE_RAW.' \
	  '  Use a fresh SMOKE_ID for each pipeline smoke test; see docs/RUNBOOK.md for recovery.'

setup:
	@$(PYTHON) -c 'import sys; assert sys.version_info[:2] in ((3,12),(3,13),(3,14)), "Use Python 3.12 (reference) or an already working 3.13/3.14 environment"'
	@command -v ffmpeg >/dev/null || echo 'FFmpeg not found (recommended for Whisper file input; this collector uses soundfile arrays).'
	@$(PYTHON) -c 'import torch' || $(PYTHON) -m pip install "$(TORCH_SPEC)" $(if $(TORCH_INDEX),--index-url "$(TORCH_INDEX)")
	$(PYTHON) -m pip install -r requirements.txt
	$(MAKE) verify-env

# Optional: the pipeline no longer needs NLTK data files (see load_g2p in preprocess_data.py).
nltk:
	$(PYTHON) -m nltk.downloader -q cmudict averaged_perceptron_tagger averaged_perceptron_tagger_eng

verify-env:
	@$(PYTHON) -c 'import sys; assert sys.version_info[:2] in ((3,12),(3,13),(3,14)), "Use Python 3.12, 3.13 or 3.14"'
	@command -v ffmpeg >/dev/null || echo 'FFmpeg not found; checking the actual soundfile decoder instead.'
	$(PYTHON) -m pip check
	$(PYTHON) -c 'from importlib.metadata import version; from packaging.requirements import Requirement; from pathlib import Path; requirements=[Requirement(line.strip()) for line in Path("requirements.txt").read_text().splitlines() if line.strip() and not line.startswith("#")]; wrong=[str(r) for r in requirements if version(r.name) not in r.specifier]; assert not wrong, f"Dependency versions differ: {wrong}"'
	$(PYTHON) -c 'import io, torch, whisper, datasets, soundfile, numpy as np, nltk, jiwer, cmudict, sklearn, pandas, matplotlib, plotly, joblib, threadpoolctl; from datasets import Audio; Audio(decode=False); assert torch.from_numpy(np.ones(2,dtype=np.float32)).sum().item()==2; print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available()); buf=io.BytesIO(); soundfile.write(buf,np.zeros(160,dtype=np.float32),16000,format="FLAC"); buf.seek(0); audio,rate=soundfile.read(buf,dtype="float32"); assert rate==16000 and len(audio)==160; print("FLAC decoder:", soundfile.__libsndfile_version__)'
	$(PYTHON) -c 'import sys; sys.path.insert(0,"src"); from preprocess_data import pronounce_word, VALID_PHONEMES; phones, source = pronounce_word("blorfington"); assert source == "g2p" and phones and set(phones)<=VALID_PHONEMES, (phones,source); print("Actual G2P inference:", phones)'

verify-cuda:
	$(PYTHON) -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; a=torch.ones((16,16),device="cuda",dtype=torch.float16); b=a@a; torch.cuda.synchronize(); assert b.dtype==torch.float16 and bool((b==16).all()); print(torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda, "FP16 PASS")'

test:
	$(PYTHON) -m py_compile src/*.py tests/test_pipeline.py
	$(PYTHON) -m unittest discover -s tests -v

check: verify-env test

# Reuse a complete published collection; a checkpoint is automatically resumed.
# If collection exits unsuccessfully, make stops even if a CSV was just published.
# The following invocation may reuse that CSV; preprocessing verifies its sidecar.
define collect_csv
	@set -eu; if [ -f "$(1)" ]; then \
	  test -f "$(1).metadata.json" || { echo 'Missing collection metadata; preserve files and use a new data ID.'; exit 1; }; \
	  echo 'Already published: $(1)'; \
	else \
	  resume=; if [ -f "$(1).partial.sqlite3" ]; then resume=--resume; fi; \
	  $(PYTHON) src/collect_data.py --dataset $(2) --model base.en --device $(3) --output "$(1)" $(4) $$resume; \
	  test -s "$(1)" && test -s "$(1).metadata.json"; \
	fi
endef

# Guard every final entry point, even when invoked directly. The data ID fixes
# the software environment across both collections and all subsequent stages.
preflight:
	@test "$(CONFIRM_FINAL)" = 1 || { echo 'Full pipeline disabled. Read README and explicitly set CONFIRM_FINAL=1.'; exit 1; }
	@$(PYTHON) -c 'import re; assert all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", x) for x in ("$(DATA_ID)","$(RUN_ID)")), "Invalid DATA_ID or RUN_ID"; assert ($(N_JOBS)==-1 or $(N_JOBS)>0) and $(THREADS)>0, "Invalid worker/thread count"'
	$(MAKE) verify-env
	$(MAKE) verify-cuda
	@mkdir -p "$(RAW)"
	@set -eu; tmp=$$(mktemp "$(RAW)/environment.XXXXXX"); trap 'rm -f "$$tmp"' EXIT HUP INT TERM; \
	  { $(PYTHON) -V; $(PYTHON) -m pip freeze --all; } > "$$tmp"; \
	  if [ -f "$(RAW)/environment.txt" ]; then \
	    cmp -s "$$tmp" "$(RAW)/environment.txt" || { echo 'Environment changed. Restore the recorded environment or choose a new DATA_ID.'; exit 1; }; \
	  else ln "$$tmp" "$(RAW)/environment.txt"; fi

collect-train: preflight
	$(call collect_csv,$(TRAIN_RAW),train-other-500,cuda,)

collect-test: preflight
	$(call collect_csv,$(TEST_RAW),test-other,cuda,)

collect: collect-train collect-test

preprocess: collect
	@set -eu; if [ ! -f "$(TRAIN)" ]; then $(PYTHON) src/preprocess_data.py --input "$(TRAIN_RAW)" --output "$(TRAIN)"; else echo 'Already processed: $(TRAIN)'; fi
	@set -eu; if [ ! -f "$(TEST)" ]; then $(PYTHON) src/preprocess_data.py --input "$(TEST_RAW)" --output "$(TEST)"; else echo 'Already processed: $(TEST)'; fi

# Always recheck integrity, not holdout performance. No preliminary flag here.
validate: preprocess
	$(PYTHON) src/preprocess_data.py --validate-only --train-raw "$(TRAIN_RAW)" --train-processed "$(TRAIN)" --test-raw "$(TEST_RAW)" --test-processed "$(TEST)" --report "$(AUDITS)/data_audit.csv"
	cp "$(RAW)/environment.txt" "$(AUDITS)/environment.txt"
	cp "$(TRAIN_RAW).metadata.json" "$(AUDITS)/train_collection.json"
	cp "$(TEST_RAW).metadata.json" "$(AUDITS)/test_collection.json"

features: validate
	@set -eu; if [ ! -f "$(FEATURES)/fold_summary.csv" ]; then $(PYTHON) src/features.py --input "$(TRAIN)" --output-dir "$(FEATURES)"; else echo 'Already built: $(FEATURES)'; fi
	$(PYTHON) -c 'import sys; sys.path.insert(0,"src"); from pathlib import Path; from preprocess_data import read_csv, validate_feature_artifacts; validate_feature_artifacts(Path("$(FEATURES)"),read_csv(Path("$(TRAIN)"))); print("Feature artifacts PASS")'

cv: features
	@set -eu; if [ ! -f "$(RUN)/selected_models.json" ]; then $(PYTHON) src/experiments.py cv --train "$(TRAIN)" --output-dir "$(RUN)" --n-jobs $(N_JOBS) --threads $(THREADS); else echo 'Already completed CV: $(RUN)'; fi
	$(PYTHON) -c 'import sys; sys.path.insert(0,"src"); from pathlib import Path; from experiments import load_selection, sha256; run,_=load_selection(Path("$(RUN)")); assert run["training_data"]["sha256"]==sha256(Path("$(TRAIN)")), "Training data changed"; assert (run["n_jobs"],run["threads"])==($(N_JOBS),$(THREADS)), "Run settings changed; restore them or use a new RUN_ID"'

fit: cv
	@set -eu; if [ ! -f "$(RUN)/fitted_models.json" ]; then $(PYTHON) src/experiments.py fit --train "$(TRAIN)" --run-dir "$(RUN)"; else echo 'Already fitted: $(RUN)'; fi

evaluate: fit
	@set -eu; if [ ! -f "$(RUN)/evaluation_complete.json" ]; then $(PYTHON) src/experiments.py evaluate --test "$(TEST)" --run-dir "$(RUN)"; else echo 'Already evaluated: $(RUN)'; fi
	$(PYTHON) -c 'import sys; sys.path.insert(0,"src"); from pathlib import Path; from experiments import sha256, read_json; from visualize import check_run, check_evaluation; root=Path("$(RUN)"); run,selection,_=check_run(root); record,_=check_evaluation(root,run,selection); assert record["sha256"]==sha256(Path("$(TEST)")), "Independent test data changed"; fitted=read_json(root/"fitted_models.json"); assert all(m["sha256"]==sha256(root/"models"/m["filename"]) for m in fitted["models"]), "Model checksum mismatch"; assert all(fitted[k]==sha256(root/f) for k,f in (("state_sha256","final_train_state.json"),("train_ids_sha256","final_train_ids.csv.gz"))), "Frozen state checksum mismatch"'

visualize: evaluate
	@set -eu; if [ ! -f "$(VIZ)/run_manifest.json" ]; then $(PYTHON) src/visualize.py --run-dir "$(RUN)" --train "$(TRAIN)" --test "$(TEST)" --include-evaluation --output-dir "$(VIZ)"; else echo 'Already visualized: $(VIZ)'; fi

verify: visualize
	$(PYTHON) -c 'import sys; sys.path.insert(0,"src"); from pathlib import Path; from experiments import sha256, read_json; r=Path("$(RUN)"); v=Path("$(VIZ)"); m=read_json(v/"run_manifest.json"); assert not m["smoke"] and m["evaluation_included"]; assert all(m[k]==sha256(p) for k,p in (("run_config_sha256",r/"run_config.json"),("selection_sha256",r/"selected_models.json"),("train_sha256",Path("$(TRAIN)")),("evaluation_sha256",Path("$(TEST)")),("visualize_sha256",Path("src/visualize.py")))); assert all((v/p).stat().st_size>0 for p in ("index.html","development/dashboard.html","evaluation/dashboard.html")); assert all((r/p).stat().st_size>0 for p in ("cv_fold_metrics.csv","cv_summary.csv","cv_comparisons.csv","ablation_summary.csv","cv_predictions.csv.gz","test_metrics.csv","test_predictions.csv.gz","test_comparisons.csv","test_speaker_metrics.csv")); print("Final artifact checks PASS")'
	@echo 'Final artifacts: $(RUN), $(VIZ), $(AUDITS)'

final: verify

# Standalone real-audio smoke: only five clips by default; no training.
collection-smoke: verify-env
	@$(PYTHON) -c 'import re; assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*","$(SMOKE_ID)"); assert 1<=int("$(SMOKE_LIMIT)")<=20, "Real smoke limit must be 1–20"; assert "$(SMOKE_DEVICE)" in ("cpu","cuda"), "Use cpu or cuda"'
	$(call collect_csv,$(REAL_RAW),train-other-500,$(SMOKE_DEVICE),--limit $(SMOKE_LIMIT))
	$(PYTHON) -c 'import sys; sys.path.insert(0,"src"); from pathlib import Path; from preprocess_data import read_csv, verify_collection; p=Path("$(REAL_RAW)"); c=verify_collection(p,read_csv(p),True,"train-other-500"); assert c["limit"]==$(SMOKE_LIMIT) and c["device"]=="$(SMOKE_DEVICE)", "Smoke settings changed; use a new SMOKE_ID"'
	@set -eu; if [ ! -f "$(REAL_PROCESSED)" ]; then $(PYTHON) src/preprocess_data.py --preliminary --input "$(REAL_RAW)" --output "$(REAL_PROCESSED)"; fi
	$(PYTHON) src/preprocess_data.py --validate-only --preliminary --train-raw "$(REAL_RAW)" --train-processed "$(REAL_PROCESSED)" --report "$(SMOKE_AUDITS)/real_collection.csv"

# Synthetic fixture deliberately lacks a collection manifest; only preliminary
# mode accepts it. It exercises the real preprocessing/model/visualization CLIs.
# A historical raw CSV can be substituted using SMOKE_RAW; never modified here.
smoke:
	@$(PYTHON) -c 'import re; assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*","$(SMOKE_ID)")'
	@test ! -e "$(SMOKE_TRAIN)" && test ! -e "$(SMOKE_RUN)" && test ! -e "$(SMOKE_FEATURES)" && test ! -e "$(SMOKE_VIZ)" || { echo 'Smoke output exists. Choose a new SMOKE_ID.'; exit 1; }
ifeq ($(origin SMOKE_RAW),file)
	@mkdir -p "$(SMOKE_RAW_DIR)"
	$(PYTHON) -c 'import pandas as pd; phrase="THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG BRIGHT STRONG STREET GLASS FLOWER"; rows=[dict(audio_id=f"synthetic-{i}-{j}",speaker_id=f"s{i}",chapter_id="1",reference_text=phrase+" "+word,predicted_text=phrase+" "+(word if j==0 else "CAT"),wer=j/len((phrase+" "+word).split()),avg_logprob=-0.2,reference_words=len((phrase+" "+word).split()),word_errors=j,audio_seconds=1.0,processing_seconds=0.1) for i,word in enumerate(("TREE","BIRD","FISH","FROG","HORSE","MOUSE","TRAIN","CLOUD")) for j in range(2)]; pd.DataFrame(rows).to_csv("$(SMOKE_RAW)",index=False,mode="x")'
endif
	$(PYTHON) src/preprocess_data.py --preliminary --input "$(SMOKE_RAW)" --output "$(SMOKE_TRAIN)"
	$(PYTHON) src/features.py --input "$(SMOKE_TRAIN)" --output-dir "$(SMOKE_FEATURES)"
	$(PYTHON) src/preprocess_data.py --validate-only --preliminary --train-raw "$(SMOKE_RAW)" --train-processed "$(SMOKE_TRAIN)" --features-dir "$(SMOKE_FEATURES)" --report "$(SMOKE_AUDITS)/data_audit.csv"
	$(PYTHON) src/experiments.py smoke --train "$(SMOKE_TRAIN)" --output-dir "$(SMOKE_RUN)" --max-speakers $(SMOKE_DEV_SPEAKERS) --test-speakers $(SMOKE_TEST_SPEAKERS) --n-jobs 1 --threads 1
	$(PYTHON) src/visualize.py --run-dir "$(SMOKE_RUN)" --train "$(SMOKE_TRAIN)" --output-dir "$(SMOKE_VIZ)" --include-evaluation
	$(PYTHON) -c 'import json; from pathlib import Path; r=Path("$(SMOKE_RUN)"); v=Path("$(SMOKE_VIZ)"); assert json.loads((r/"evaluation_complete.json").read_text())["smoke"]; assert json.loads((v/"run_manifest.json").read_text())["smoke"]; assert (v/"development/dashboard.html").is_file() and (v/"evaluation/dashboard.html").is_file(); print("PRELIMINARY smoke pipeline PASS")'

# ---------- Study reproduction: CPU only, from the committed data/release ----------
# make reproduce            rebuilds every reported result (about 1.5 h on 8 cores)
# make reproduce-sentences  Q1 only, and so on. Outputs that already exist are reused.
RELEASE := data/release
REPRO_ID ?= repro
REPRO_N_JOBS ?= 4
REPRO_THREADS ?= 2
REL_PROCESSED := data/processed/release
REL_TRAIN := $(REL_PROCESSED)/train-other-500_base.en_processed.csv.gz
REL_TEST := $(REL_PROCESSED)/test-other_base.en_processed.csv.gz
STUDY_RUN := results/experiments/$(REPRO_ID)
STUDY_VIZ := results/visualizations/$(REPRO_ID)

.PHONY: reproduce reproduce-data reproduce-sentences reproduce-words reproduce-estimation reproduce-cross-model reproduce-summary summary-figure figures

reproduce: reproduce-sentences reproduce-words reproduce-estimation reproduce-cross-model reproduce-summary
	@echo 'Reproduction complete. git status / git diff shows any difference from the committed results.'

reproduce-data:
	@set -eu; if [ ! -f "$(REL_TRAIN)" ]; then $(PYTHON) src/preprocess_data.py --preliminary --input "$(RELEASE)/train-other-500_base.en_results.csv" --output "$(REL_TRAIN)"; else echo 'Already processed: $(REL_TRAIN)'; fi
	@set -eu; if [ ! -f "$(REL_TEST)" ]; then $(PYTHON) src/preprocess_data.py --input "$(RELEASE)/test-other_base.en_results.csv" --output "$(REL_TEST)"; else echo 'Already processed: $(REL_TEST)'; fi

reproduce-sentences: reproduce-data
	@set -eu; if [ ! -f "$(STUDY_RUN)/selected_models.json" ]; then $(PYTHON) src/experiments.py cv --train "$(REL_TRAIN)" --output-dir "$(STUDY_RUN)" --n-jobs $(REPRO_N_JOBS) --threads $(REPRO_THREADS); else echo 'Already completed CV: $(STUDY_RUN)'; fi
	@set -eu; if [ ! -f "$(STUDY_RUN)/fitted_models.json" ]; then $(PYTHON) src/experiments.py fit --train "$(REL_TRAIN)" --run-dir "$(STUDY_RUN)"; else echo 'Already fitted: $(STUDY_RUN)'; fi
	@set -eu; if [ ! -f "$(STUDY_RUN)/evaluation_complete.json" ]; then $(PYTHON) src/experiments.py evaluate --test "$(REL_TEST)" --run-dir "$(STUDY_RUN)"; else echo 'Already evaluated: $(STUDY_RUN)'; fi
	@set -eu; if [ ! -f "$(STUDY_VIZ)/run_manifest.json" ]; then $(PYTHON) src/visualize.py --run-dir "$(STUDY_RUN)" --train "$(REL_TRAIN)" --test "$(REL_TEST)" --include-evaluation --output-dir "$(STUDY_VIZ)"; else echo 'Already visualized: $(STUDY_VIZ)'; fi

reproduce-words:
	$(PYTHON) src/word_errors.py --train "$(RELEASE)/train-other-500_base.en_results.csv" --output-dir results/words --derived-dir data/derived --n-jobs $(REPRO_N_JOBS)

reproduce-estimation: reproduce-data
	$(PYTHON) src/estimate_wer.py --train-raw "$(RELEASE)/train-other-500_base.en_results.csv" --train-processed "$(REL_TRAIN)" --test-raw "$(RELEASE)/test-other_base.en_results.csv" "$(RELEASE)/test-other_tiny.en_results.csv" "$(RELEASE)/test-other_small.en_results.csv" --output-dir results/estimation --figure-dir results/figures

reproduce-cross-model: reproduce-data
	$(PYTHON) src/cross_model.py --release-dir "$(RELEASE)" --train-processed "$(REL_TRAIN)"
	$(PYTHON) src/word_cross_model.py --release-dir "$(RELEASE)" --output-dir results/cross_model --figures-dir results/figures --n-jobs $(REPRO_N_JOBS)

reproduce-summary: reproduce-sentences reproduce-estimation
	$(PYTHON) src/report_figures.py --q1-predictions "$(STUDY_RUN)/test_predictions.csv.gz" --q3-predictions results/estimation/test_predictions.csv.gz

# Summary figure from the committed frozen run (study_v1) and estimation predictions; no model fitting.
summary-figure:
	$(PYTHON) src/report_figures.py

# All README figures, redrawn from committed result tables; fits nothing.
figures:
	$(PYTHON) src/redraw_figures.py

	# ---------- Interactive research showcase: Phonetic Lab ----------

.PHONY: showcase-check showcase-serve showcase-verify

SHOWCASE_PORT ?= 8000
SHOWCASE_URL ?= http://localhost:$(SHOWCASE_PORT)

showcase-check:
	$(PYTHON) scripts/validate_showcase.py

showcase-serve: showcase-check
	@echo 'Open http://localhost:$(SHOWCASE_PORT)/ in your browser.'
	@echo 'Press Ctrl+C to stop the server.'
	$(PYTHON) -m http.server $(SHOWCASE_PORT)

showcase-verify: showcase-check
	$(PYTHON) scripts/check_showcase_delivery.py "$(SHOWCASE_URL)"