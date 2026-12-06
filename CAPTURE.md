# Qwen4 residual capture — Open

The capture process loaded the same three GGUF shards as the local server using its installed llama.cpp b12977 DLLs on Vulkan. The server stayed running. The separate process used a 512-token context, batch and microbatch sizes of 128, and Flash Attention. Each frozen plain-text prompt fit in one batch. We cleared model memory and reset positions before every forward pass. No chat template, sampling, or generation was used.

## What the callback reads

[Qwen4Exp at the matching revision](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/models/qwen4exp.cpp#L507-L563) calls the wide residual after the feed-forward update `l_last-i`. In the query phase of `cb_eval`, the wrapper gives that tensor the debug label `l_out-i` using `ggml_format_name`. It requests only indexed `l_out-` tensors. This changes the label after graph placement and leaves the computation and tensor data intact.

After synchronization, `ggml_backend_tensor_get` copies the final prompt position to host memory. Each `<prompt_id>/l_out-<i>.npy` contains all four streams of 2,048 float32 elements in native order, flattened to 8,192 values without pooling or channel selection. The previous block’s output is the next block’s incoming residual, before any block-specific computation. The last block is captured before the final head mixer.

`capture-manifest.json` records token IDs and dimensions. `capture-sha256.txt` lists file digests relative to the activation directory. `model-sha256.txt` identifies the local model shards. The raw arrays are distributed separately from the Git commit.

## Reproduction on Windows

Use PowerShell with MSVC x64 Build Tools, Git, Python and NumPy. From the Pallium repository root, with the same local server running, use a fresh output directory. The source checkout provides headers only. The build script derives import libraries from the installed DLLs.

```powershell
git clone --depth 1 --branch b12977 https://github.com/ggml-org/llama.cpp.git ../llama.cpp
$runtime = Split-Path (Get-Process llama-server).Path
$props = Invoke-RestMethod http://127.0.0.1:8082/props
if ($props.build_info -ne 'b12977-1579b0254') { throw 'Unexpected build' }
./tools/build_capture.ps1 -Source ../llama.cpp -Runtime $runtime -Build ../native
$env:PATH = "$runtime;$env:PATH"
../native/capture.exe $runtime $props.model_path prompts.json ../capture
if ($LASTEXITCODE) { throw 'Capture failed' }
$env:PYTHONPATH = (Resolve-Path src).Path
python -B tools/measure_capture.py --capture ../capture --layers (1..39) --out-dir ../report
```

The measurement script runs `python -m pallium measure` once per saved pair. It checks the CLI angles against a float64 calculation. The reported statistics use the CLI values in each unit, with population SD across the frozen prompts. No stability threshold or seed comparison was specified.
