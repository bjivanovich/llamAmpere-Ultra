# QML Memory Integration Commit Notes (`llamAmpere-Ultra`)

Date: 2026-12-02
Status: Committed locally in `C:\Users\bj_iv\Desktop\llamAmpere-Ultra` (pending push).

## Scope of QML Changes (Clean File List for `git add`)

### Core Engine & Server C++
- `src/llama-ext.h` — Declares `LLAMA_API void llama_set_eval_callback(...)`.
- `src/llama-context.h` — Declares `llama_context::set_eval_callback(...)`.
- `src/llama-context.cpp` — Implements dynamic eval callback attach/detach (`gf_res_prev_active = nullptr`) so CUDA Graphs stay 100% enabled during normal generation.
- `src/llama-model.cpp` — 1-line `prism.hadamard` compatibility fix for Gyro-Coder MoE.
- `common/common.h` — Adds `qml_weights_path` and `qml_bank_path` to `common_params`.
- `common/arg.cpp` — Adds `--qml-weights` (`LLAMA_ARG_QML_WEIGHTS`) and `--qml-bank` (`LLAMA_ARG_QML_BANK`) CLI options.
- `tools/CMakeLists.txt` — Registers `qml-capture` and `qml-eval` subdirectories.
- `tools/qml-capture/` — Native hidden-state capture tool (`llama-qml-capture.exe`).
- `tools/qml-eval/` — Native hybrid latent-routing & KV-restore evaluator (`llama-qml-eval.exe`).
- `tools/server/server-qml.h` — Self-contained `.qmlw`/`.qmlm` loader, `W_q` projection, `null_logit` softmax routing, and `cb_eval_server_qml` hook.
- `tools/server/server-task.h` — Adds `SERVER_TASK_TYPE_QML_GATE`, `qml_gate_req`, and `server_task_result_qml`.
- `tools/server/server-context.h` — Adds `get_qml_status` and `post_qml_gate` route handlers.
- `tools/server/server-context.cpp` — Loads `--qml-weights`/`--qml-bank`, handles `SERVER_TASK_TYPE_QML_GATE` with dynamic `llama_set_eval_callback`, and serves `GET /qml/status` + `POST /qml/gate`.
- `tools/server/server.cpp` — Registers `/qml/status` and `/qml/gate` routes (instance and router modes).

### PowerShell Launchers & Documentation
- `scripts/launch-with-memory.ps1` — Unified 1-command / 1-URL launcher with graceful `Ctrl+C` flush and optional `-RollingWindow`.
- `run-memory-proxy.ps1` — Standalone memory proxy launcher.
- `run-atx-swift-27b.ps1`, `run-cyber-atx-27b.ps1`, `run-gyro-coder.ps1`, `run-inkling-abliterated-385k.ps1`, `run-inkling-atx-262k.ps1`, `run-inkling-atx-385k.ps1`, `run-inkling-atx-614k.ps1` — Updated to use `build-sm86\bin\Release\llama-server.exe` + matching `.qmlw` + `-Project`, `-RollingWindow`, `-NoMemory`, `-NoQml`.
- `CHANGELOG.md` — Added `[Unreleased] - 2026-12-02` section.

## Verification Performed on RTX 3090
- Built `build-sm86\bin\Release\llama-server.exe` (Release, 0 errors).
- Verified `GET /qml/status` and `POST /qml/gate` live on Qwen3.8-27B (`96.6 ms`, `l_out-14`), Inkling 2 Mini (`104.5 ms`, `l_out-5`), and Gyro-Coder MoE HC4 (`433.8 ms`, `hc_combine-14`, F32/F16 capture).
- Verified CUDA Graph throughput before/after `/qml/gate` (`GGML_CUDA_GRAPH_OPT=1`): `99.7 tok/s` before vs `100.7 tok/s` after (`0%` slowdown).
- Verified PowerShell syntax across all 9 `.ps1` scripts and live 1-URL proxy smoke test.

## Suggested Commit Message
```text
feat(server): add native QML Stage-1 latent gate with CUDA-Graph-safe dynamic cb_eval

- Add --qml-weights / --qml-bank CLI flags and GET /qml/status, POST /qml/gate endpoints
- Add llama_set_eval_callback() so cb_eval is attached only during /qml/gate (0% CUDA Graph slowdown)
- Add qml-capture and qml-eval tools and Gyro-Coder prism.hadamard fix
- Add unified 1-URL PowerShell launcher with optional -RollingWindow, -Project, -NoMemory, -NoQml
```
