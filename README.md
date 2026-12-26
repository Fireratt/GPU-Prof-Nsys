# GPU-Prof-Nsys (`gpu_prof`)

Plug-and-play GPU profiling toolkit combining a **zero-dependency C++17 header-only instrumentation library** (NVTX3 scopes, Vulkan `VK_EXT_debug_utils` RAII pass labels, and `VK_QUERY_TYPE_PIPELINE_STATISTICS` hardware counters) with a **stdlib-only Python 3 Nsight Systems (`nsys`) runner, SQLite analyzer, and multi-run ablation comparator**.

即插即用的 GPU 性能分析模块，包含**零依赖 C++17 Header-Only 插桩库**（NVTX3 区间标记、Vulkan `VK_EXT_debug_utils` RAII Pass 标签、免 root 硬件 `VK_QUERY_TYPE_PIPELINE_STATISTICS` 计数器）与**纯 Python 标准库 `nsys` 采集/SQLite 分析/多组消融对比工具**，可直接集成到任意 Vulkan、CUDA、OpenGL 或 PyTorch 项目中。

---

## Why `GPU-Prof-Nsys`?

| Tier | Metrics Collected | Works on | Root Required? |
|---|---|---|:---:|
| **Tier 1 (Always Available)** | GPU timeline bubbles / idle gaps (`Bubble %`, gap P50/P95/max & duration buckets), per-label Vulkan pass / CUDA kernel breakdown, Vulkan/CUDA API sync waits (`vkWaitSemaphores`, `vkWaitForFences`, `vkQueueSubmit`), per-NVTX-region breakdown | Vulkan, CUDA, OpenGL, PyTorch | **No** |
| **Tier 1B (Vulkan Native)** | Hardware `VK_QUERY_TYPE_PIPELINE_STATISTICS` (`IA Verts`, `IA Prims`, `VS`, `Clip In/Prims`, `FS`, `CS`, pixel **Overdraw**) — zero overhead when `GPU_PROF_PIPELINE_STATS` is unset | Any Vulkan GPU with `pipelineStatisticsQuery` | **No** |
| **Tier 2 (NVIDIA HW Counters)** | `L2 Hit Rate %`, `L2 Hit Rate from L1 %`, `L1 Hit Rate %`, `GR Active %` / HW `Bubble %`, `FE Stalled Sync/Async %`, `Go Idle Sync`, `Subchannel Switch Sync`, `SM / L1 / L2 / VRAM / RASTER / ZROP / CROP Throughput %`, `DRAM Read/Write BW %`, `Active Threads Per Warp`, `Async Copy Engine Active %`, `ZCULL Reject %` | NVIDIA Turing / Ampere / Ada / Hopper (`tu10x` / `ga10x` / `ad10x` / `gh100`) via `nsys --gpu-metrics-set` | Only if `RmProfilingAdminOnly=1` (see [Section 6](#6-linux-gpu-hardware-counters-rmprofilingadminonly1)) |

> **Note (`nsys` vs `ncu`)**: NVIDIA Nsight Compute (`ncu`) only supports CUDA kernels, not Vulkan shaders. For Vulkan renderers, `nsys --trace=vulkan-annotations,nvtx,osrt` paired with `--gpu-metrics-set=ga10x-gfxt` (or `ad10x-gfxt` / `tu10x-gfxt`) and `VK_QUERY_TYPE_PIPELINE_STATISTICS` captures both timeline bubbles and L1/L2/ROP/FE-stall microarchitectural counters in a single pass.

---

## Repository Layout

```text
GPU-Prof-Nsys/
├── CMakeLists.txt                       # Header-only INTERFACE target `gpu_prof::gpu_prof`
├── include/gpu_prof/
│   ├── nvtx_scope.hpp                   # RAII NVTX3 scopes & capture-range macros (no-op fallback)
│   ├── vk_labels.hpp                    # RAII VK_EXT_debug_utils command-buffer & queue labels
│   └── vk_pipeline_stats.hpp            # VK_QUERY_TYPE_PIPELINE_STATISTICS pool & CSV formatter
├── python/
│   └── gpu_prof_nsys.py                 # Standalone nsys launcher, SQLite analyzer & comparator
├── LICENSE                              # MIT
└── README.md
```

---

## 1. Zero-Code CLI Profiling (`python/gpu_prof_nsys.py`)

Profile **any** Vulkan, CUDA, OpenGL, or Python/PyTorch executable without modifying its source code (requires Python 3.8+ stdlib only — no `pandas` or `numpy` needed):

```bash
# 1. Profile a Vulkan application (timeline bubbles + debug-label pass breakdown + API sync waits)
python3 python/gpu_prof_nsys.py \
  --name baseline \
  --out-dir ./prof/baseline \
  --width 1920 --height 1080 --pstats \
  -- ./build/my_vulkan_app --scene train.ply

# 2. Profile with NVIDIA hardware GPU counters (L2/L1 hit rate, FE stalls, DRAM BW, ROP/SM throughput)
sudo python3 python/gpu_prof_nsys.py \
  --name baseline_hw \
  --gpu-metrics on \
  --out-dir ./prof/baseline_hw \
  -- ./build/my_vulkan_app --scene train.ply

# 3. Profile a CUDA / PyTorch workload
python3 python/gpu_prof_nsys.py \
  --name pytorch_cuda \
  --trace cuda,nvtx,osrt \
  --out-dir ./prof/pytorch_cuda \
  -- python3 benchmark.py

# 4. Analyze an existing .nsys-rep or .sqlite trace offline
python3 python/gpu_prof_nsys.py \
  --analyze-only ./prof/baseline/baseline.nsys-rep \
  --out-dir ./prof/baseline_reanalyzed

# 5. Side-by-side ablation comparison (first run is baseline; outputs relative % deltas)
python3 python/gpu_prof_nsys.py \
  --compare ./prof/baseline ./prof/opt_a ./prof/opt_b \
  --out-dir ./prof/compare
```

### CLI Reference

| Flag | Default | Description |
|---|---|---|
| `--out-dir DIR` | `.` | Output directory for `.nsys-rep`, `.sqlite`, CSVs, JSON, and `report.md` |
| `--name NAME` | dir/file stem | Run identifier recorded in outputs and comparison tables |
| `--trace APIS` | `vulkan-annotations,nvtx,osrt` | Comma-separated `nsys --trace` list (e.g. `cuda,nvtx,osrt` for CUDA-only apps) |
| `--capture-nvtx RANGE` | `None` | Restrict `nsys` capture to NVTX range (`range` or `range@domain`); automatically sets `NSYS_NVTX_PROFILER_REGISTER_ONLY=0` |
| `--capture-repeat` | `False` | Use `--capture-range-end=repeat` instead of `stop` when `--capture-nvtx` is set |
| `--gpu-metrics MODE` | `auto` | `auto` (enable HW counters if root or `RmProfilingAdminOnly=0`, else skip gracefully), `on`, or `off` |
| `--gpu-metrics-set SET` | `auto` | Explicit `nsys --gpu-metrics-set` (`ga10x-gfxt`, `ga10x`, `ga10x-gfxact`, `ad10x-gfxt`, `tu10x-gfxt`, `ga100`, `gh100`) |
| `--gpu-metrics-freq HZ` | `10000` | GPU hardware counter sampling frequency in Hz |
| `--device IDX` | `0` | Target GPU index for `--gpu-metrics-device` |
| `--pstats` | `False` | Export `GPU_PROF_PIPELINE_STATS=1` to target process environment |
| `--width W`, `--height H` | auto | Render resolution for computing pixel overdraw (`avg_fs / (W * H)`) |
| `--analyze-only PATH` | `None` | Analyze an existing `.nsys-rep` or `.sqlite` without launching a process |
| `--log PATH` | auto | Optional `target.log` path when using `--analyze-only` to parse `GPU_PROF,pstats` lines |
| `--compare D1 D2 ...` | `None` | Compare multiple run directories (or `summary.json` files); generates `comparison.csv` & `comparison.md` |

---

## 2. CMake Plug-in (2 Lines)

Add as a git submodule (or copy the directory directly):

```bash
git submodule add git@github.com:Fireratt/GPU-Prof-Nsys.git third_party/gpu_prof
```

Link in `CMakeLists.txt`:

```cmake
add_subdirectory(third_party/gpu_prof)
target_link_libraries(your_target PRIVATE gpu_prof::gpu_prof)
```

- Automatically searches for `nvtx3/nvToolsExt.h` (`GPU_PROF_HAS_NVTX=1`) and links `${CMAKE_DL_LIBS}` on Unix.
- If NVTX3 is absent or `-DGPU_PROF_ENABLE_NVTX=OFF` is passed, all NVTX macros compile cleanly to zero-cost no-ops (`GPU_PROF_HAS_NVTX=0`).
- Pure C++/CUDA targets without Vulkan can include `<gpu_prof/nvtx_scope.hpp>` without requiring Vulkan headers.

---

## 3. C++ Instrumentation Guide

### 3.1 Vulkan + NVTX3 + Pipeline Statistics

```cpp
#include <gpu_prof/nvtx_scope.hpp>
#include <gpu_prof/vk_labels.hpp>
#include <gpu_prof/vk_pipeline_stats.hpp>
#include <iostream>

// 1. Enable VK_EXT_DEBUG_UTILS_EXTENSION_NAME on VkInstance and
//    features.pipelineStatisticsQuery = VK_TRUE on VkDevice (if supported).
gpu_prof::VkDebugLabels::Init(vkInstance);

gpu_prof::VkPipelineStatsPool pstats;
pstats.Init(vkDevice, /*queryCount=*/2, gpu_prof::VkPipelineStatsPool::EnvEnabled());

// 2. Wrap command-buffer passes with RAII labels & optional pipeline statistics
void RecordFrame(VkCommandBuffer cmd) {
    // Reset queries outside any render pass before beginning them.
    pstats.Reset(cmd, 0, 2);

    {
        gpu_prof::VkLabelScope lbl(cmd, "Pass/Preprocess", 0.18f, 0.80f, 0.44f);
        gpu_prof::VkPipelineStatsScope q(pstats, cmd, 0);
        // ... vkCmdDispatch(...) ...
    }
    {
        gpu_prof::VkLabelScope lbl(cmd, "Pass/Raster", 0.91f, 0.30f, 0.24f);
        gpu_prof::VkPipelineStatsScope q(pstats, cmd, 1);
        // ... vkCmdBeginRenderPass / vkCmdDrawIndirect / vkCmdEndRenderPass ...
    }
}

// 3. Mark CPU steady-state measurement windows with NVTX3
void BenchmarkLoop() {
    {
        GPU_PROF_SCOPE_COLOR("Warmup", gpu_prof::color::kDefault);
        // ... warmup frames ...
    }
    GPU_PROF_CAPTURE_SCOPE("SteadyState");
    for (uint64_t f = 0; f < 300; ++f) {
        GPU_PROF_SCOPE_COLOR("Frame.Submit", gpu_prof::color::kSync);
        // ... submit & wait ...
    }
}

// 4. Read back after fence completion (zero-cost no-op when GPU_PROF_PIPELINE_STATS is unset)
void DumpStats(uint64_t frameId) {
    gpu_prof::PipelineStats pre{}, ras{};
    if (pstats.Read(0, pre) && pstats.Read(1, ras)) {
        pre += ras;
        std::cout << gpu_prof::VkPipelineStatsPool::FormatCsvLine("steady", frameId, pre) << '\n';
    }
}
```

### 3.2 Pure C++ / CUDA (NVTX3 Only)

```cpp
#include <gpu_prof/nvtx_scope.hpp>

void RunKernels() {
    GPU_PROF_CAPTURE_SCOPE("SteadyState");
    {
        GPU_PROF_SCOPE_COLOR("Preprocess", gpu_prof::color::kPreprocess);
        // ... launch CUDA kernel ...
    }
    {
        GPU_PROF_SCOPE_COLOR("Raster", gpu_prof::color::kRaster);
        // ... launch CUDA kernel ...
    }
}
```

---

## 4. Generated Outputs & Metrics

Each run writes the following files under `--out-dir`:

| File | Contents |
|---|---|
| `summary.csv` | Single-row summary (global + per-NVTX-region rows) for direct spreadsheet / LaTeX table import |
| `summary.json` | Complete structured telemetry payload consumed by `--compare` |
| `gpu_passes.csv` | Per-`VK_EXT_debug_utils` label or per-CUDA-kernel count, total/avg/P50/P95/min/max ms, `% Active GPU` |
| `gpu_metrics.csv` | All sampled NVIDIA hardware GPU counters (`mean`, `p50`, `p95`, `min`, `max`, `samples`) |
| `bubbles.csv` | Top individual GPU idle gap events & gap duration buckets (`<10us`, `10-100us`, `100us-1ms`, `>=1ms`) |
| `report.md` | Human-readable Markdown report with timeline bubbles, pass breakdown, API waits, HW counters, and pipeline stats |
| `comparison.csv` / `comparison.md` | Generated by `--compare`: side-by-side metrics with relative `%` delta against the baseline run |

### Key Metric Definitions

- **Timeline GPU Active / Bubble %**: Computed by merging all overlapping leaf GPU workloads (`VULKAN_WORKLOAD` with `textId IS NULL`, `CUPTI_ACTIVITY_KIND_{KERNEL,MEMCPY,MEMSET}`, `OPENGL_WORKLOAD`) and subtracting `PROFILER_OVERHEAD`:
  $$\text{Bubble \%} = \frac{\text{EffectiveSpan} - \text{ActiveUnion}}{\text{EffectiveSpan}} \times 100\%$$
  NVTX region windows are automatically clipped to the observed GPU workload timestamp coverage so `nsys` Vulkan timestamp pool exhaustion at the tail of long runs never fabricates artificial bubbles.
- **Hardware Counters (`ga10x-gfxt` / `ad10x-gfxt` / `tu10x-gfxt`)**:
  - `hw_gpu_bubble_pct = 100 - GR Active %`, alongside `FE Stalled Sync/Async %`, `Go Idle Sync`, `Subchannel Switch Sync`
  - `hw_l2_hit_rate_pct` (`L2 Hit Rate`), `hw_l2_hit_rate_l1_pct` (`L2 Hit Rate from L1`), `hw_l1_hit_rate_pct` (`L1 Hit Rate`)
  - `hw_sm_throughput_pct`, `hw_l1_throughput_pct`, `hw_l2_throughput_pct`, `hw_vram_throughput_pct`, `hw_raster_throughput_pct`, `hw_zrop_throughput_pct`, `hw_crop_throughput_pct`
  - `hw_dram_read_bw_pct`, `hw_dram_write_bw_pct`, `hw_active_threads_per_warp`, `hw_async_copy_pct`, `hw_zcull_reject_pct`
- **Hardware Pipeline Statistics (`GPU_PROF,pstats,...`)**:
  - `ia_verts`, `ia_prims`, `vs`, `clip_in`, `clip_prims`, `fs`, `cs`, and `overdraw = avg_fs / (width * height)`.

---

## 5. Example Output (`--compare`)

Real measurement on an RTX 3090 comparing two Vulkan renderer configurations (1920x1080):

```markdown
| Metric | `baseline` (base) | `optimized` (vs base) |
|---|---:|---:|
| `SteadyState.gpu_bubble_pct` | 0.18% | 0.43% (+0.25 pp) |
| `WSR/Preprocess` avg (ms) | 1.126 | 0.771 (-31.5%) |
| `Worker Render` avg (ms) | 6.565 | 5.135 (-21.8%) |
| `pstats_avg_vs` | 2,766,896 | 2,225,512 (-19.6%) |
| `pstats_avg_clip_prims` | 1,326,639 | 1,056,155 (-20.4%) |
| `pstats_avg_fs` | 494,579,100 | 458,488,457 (-7.3%) |
| `pstats_overdraw` | 238.5x | 221.1x (-7.3%) |
```

---

## 6. Linux GPU Hardware Counters (`RmProfilingAdminOnly=1`)

On Linux, NVIDIA drivers restrict hardware GPU performance counters (`--gpu-metrics-device`) to `root` / `CAP_SYS_ADMIN` by default (`RmProfilingAdminOnly: 1`). When restricted, `gpu_prof_nsys.py --gpu-metrics auto` still succeeds cleanly for Tier 1 timeline/label/pstats profiling and prints a notice.

To unlock **L2/L1 Hit Rate, FE Stalls, DRAM BW, ROP/SM Throughput, and Warp Coherence**:

1. **One-off via `sudo`**:
   ```bash
   sudo python3 python/gpu_prof_nsys.py --gpu-metrics on --out-dir ./prof_hw -- ./your_app
   ```
2. **Permanent non-root access (recommended on dedicated workstations)**:
   ```bash
   echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | \
     sudo tee /etc/modprobe.d/nvidia-profiling.conf
   sudo update-initramfs -u   # Debian/Ubuntu
   sudo reboot
   ```
   Verify after reboot:
   ```bash
   grep RmProfilingAdminOnly /proc/driver/nvidia/params
   # Expected: RmProfilingAdminOnly: 0
   ```

---

## 7. Practical Tips & Pitfalls

1. **Cached Vulkan Command Buffers vs `--capture-nvtx`**:
   Nsight Systems injects Vulkan GPU timestamps and `VK_EXT_debug_utils` label ranges when `vkBeginCommandBuffer` / `vkCmdBeginDebugUtilsLabelEXT` are recorded. If your Vulkan engine records and caches command buffers during startup/warmup, **omit `--capture-nvtx`** so tracing is active during command buffer recording — `gpu_prof_nsys.py` automatically isolates steady-state metrics by slicing SQLite timelines against your `SteadyState` NVTX range.
2. **Nsight Systems 2023.4+ NVTX Capture**:
   When `--capture-nvtx` is used (ideal for CUDA/PyTorch or dynamically re-recorded Vulkan command buffers), `gpu_prof_nsys.py` automatically passes `--env-var=NSYS_NVTX_PROFILER_REGISTER_ONLY=0` so ASCII NVTX ranges (`GPU_PROF_CAPTURE_SCOPE`) trigger capture reliably without requiring pre-registered string handles.
3. **Debug Label Overlap in Pipelined Passes**:
   `VK_EXT_debug_utils` GPU ranges measure from `TOP_OF_PIPE` to `BOTTOM_OF_PIPE`, so a compute label immediately following a barrier after a graphics pass can include barrier wait time. Combine `gpu_prof` labels with stage-specific `vkCmdWriteTimestamp` queries when separating barrier wait from pure shader execution time.

---

## License

[MIT](LICENSE)
