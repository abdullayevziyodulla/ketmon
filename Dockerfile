# Stage 1: Compile native Rust Ketmon 2.0 binary
FROM rust:1-alpine AS builder
RUN apk add --no-cache musl-dev
WORKDIR /build
COPY engine-rs/Cargo.toml ./Cargo.toml
COPY engine-rs/build.rs ./build.rs
COPY engine-rs/nnue ./nnue
COPY engine-rs/book ./book
COPY engine-rs/src ./src
RUN if [ "$(uname -m)" = "x86_64" ]; then RUSTFLAGS="-C target-cpu=x86-64-v2" cargo build --release; else cargo build --release; fi

# Stage 2: Minimal Node.js runtime + native Rust binary
FROM node:22-alpine
WORKDIR /app
COPY package.json ./
COPY src ./src
COPY web ./web
COPY --from=builder /build/target/release/ketmon /app/ketmon

CMD ["node", "src/lichess-bot.js", "--matchmake", "--games", "1"]
