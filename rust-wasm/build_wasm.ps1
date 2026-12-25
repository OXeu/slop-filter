$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    # Build with WebAssembly SIMD128 enabled (supported by all modern browsers & Bun/Node/Deno)
    $env:RUSTFLAGS = "-C target-feature=+simd128"
    cargo build --release --target wasm32-unknown-unknown --lib
    $wasmSrc = Join-Path $PSScriptRoot "target\wasm32-unknown-unknown\release\slop_filter_wasm.wasm"
    $wasmDst = Join-Path $PSScriptRoot "..\artifacts\slop_filter_wasm.wasm"
    Copy-Item -Force $wasmSrc $wasmDst
    $size = (Get-Item $wasmDst).Length
    Write-Host ("Built WASM kernel: {0} ({1:N0} bytes = {2:N2} KB)" -f $wasmDst, $size, ($size / 1024.0))
} finally {
    Pop-Location
}
