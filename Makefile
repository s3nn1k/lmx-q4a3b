.PHONY: install build test

PATH := $(HOME)/.cargo/bin:/opt/homebrew/bin:$(PATH)
export PATH

install:
	./scripts/install.sh

build:
	cargo build --release
	mkdir -p bin
	cp target/release/lmx bin/lmx

test:
	cargo test --release
