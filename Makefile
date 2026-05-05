VENV    ?= .venv
PYTHON  ?= $(VENV)/bin/python
PIP     := $(VENV)/bin/pip
SYS_PYTHON ?= python3

# Discover all <prefix>_raw_data.zip files in sampledata/ and derive their prefixes.
ZIPS    := $(wildcard sampledata/*_raw_data.zip)
PREFIXES := $(ZIPS:_raw_data.zip=)
TARGETS  := $(addsuffix /.scanconverted,$(PREFIXES))

.PHONY: all clean list venv

all: $(TARGETS)

list:
	@echo "Sample prefixes:"
	@for p in $(PREFIXES); do echo "  $$p"; done

# Create the virtualenv and install dependencies on first use. The stamp file
# in $(VENV) is updated whenever requirements.txt changes.
venv: $(VENV)/.installed

$(VENV)/.installed: requirements.txt
	@if [ ! -x "$(PYTHON)" ]; then \
		echo "creating virtualenv at $(VENV)"; \
		$(SYS_PYTHON) -m venv $(VENV); \
		$(PIP) install --upgrade pip; \
	fi
	$(PIP) install -r requirements.txt
	@touch $@

# Convert one prefix. The stamp file marks the directory as up-to-date relative
# to the source zip.
%/.scanconverted: %_raw_data.zip scanconvert.py $(wildcard scanconverter/*.py) | $(VENV)/.installed
	$(PYTHON) scanconvert.py $*
	@touch $@

# Remove all generated output directories (everything alongside a *_raw_data.zip).
clean:
	@for p in $(PREFIXES); do \
		echo "rm -rf $$p/"; \
		rm -rf $$p/; \
	done
