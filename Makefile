.PHONY: build test

build:
	cargo build --release
	mkdir -p bin
	cp target/release/lmx bin/lmx

test:
	cargo test --release
