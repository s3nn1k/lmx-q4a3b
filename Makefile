.PHONY: install build test

CARGO := $(shell PATH="$(HOME)/.cargo/bin:/opt/homebrew/bin:$$PATH" command -v cargo 2>/dev/null || echo cargo)

install:
	./scripts/install.sh

build:
	$(CARGO) build --release
	mkdir -p bin
	cp target/release/lmx bin/lmx

test:
	$(CARGO) test --release
