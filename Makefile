.PHONY: test benchmark case-study all

test:
	python3 -m unittest discover -s tests -v

benchmark:
	python3 scripts/run_benchmark.py

case-study:
	python3 scripts/run_case_study.py

all: test benchmark case-study
