#pragma once

#include <cstdint>

#ifndef GPU_PROF_HAS_NVTX
#  if defined(__has_include)
#    if __has_include(<nvtx3/nvToolsExt.h>)
#      define GPU_PROF_HAS_NVTX 1
#    else
#      define GPU_PROF_HAS_NVTX 0
#    endif
#  else
#    define GPU_PROF_HAS_NVTX 0
#  endif
#endif

#if GPU_PROF_HAS_NVTX
#  include <nvtx3/nvToolsExt.h>
#endif

namespace gpu_prof {

namespace color {
inline constexpr uint32_t kDefault    = 0xFF4A90D9u;
inline constexpr uint32_t kPreprocess = 0xFF2ECC71u;
inline constexpr uint32_t kCull       = 0xFFE67E22u;
inline constexpr uint32_t kScan       = 0xFF9B59B6u;
inline constexpr uint32_t kRaster     = 0xFFE74C3Cu;
inline constexpr uint32_t kHiW        = 0xFF1ABC9Cu;
inline constexpr uint32_t kTransfer   = 0xFFF1C40Fu;
inline constexpr uint32_t kSync       = 0xFF95A5A6u;
inline constexpr uint32_t kCapture    = 0xFFFF2D55u;
}  // namespace color

#if GPU_PROF_HAS_NVTX
namespace detail {
inline nvtxEventAttributes_t MakeEventAttrib(const char* name, uint32_t argb) noexcept {
    nvtxEventAttributes_t attr{};
    attr.version = NVTX_VERSION;
    attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    attr.colorType = NVTX_COLOR_ARGB;
    attr.color = argb;
    attr.messageType = NVTX_MESSAGE_TYPE_ASCII;
    attr.message.ascii = name ? name : "";
    return attr;
}
}  // namespace detail
#endif

class NvtxScope {
public:
    explicit NvtxScope(const char* name, uint32_t argb = color::kDefault) noexcept {
#if GPU_PROF_HAS_NVTX
        const nvtxEventAttributes_t attr = detail::MakeEventAttrib(name, argb);
        nvtxRangePushEx(&attr);
#else
        (void)name;
        (void)argb;
#endif
    }

    ~NvtxScope() noexcept {
#if GPU_PROF_HAS_NVTX
        nvtxRangePop();
#endif
    }

    NvtxScope(const NvtxScope&) = delete;
    NvtxScope& operator=(const NvtxScope&) = delete;
    NvtxScope(NvtxScope&&) = delete;
    NvtxScope& operator=(NvtxScope&&) = delete;
};

// Uses the default NVTX domain so `nsys profile --capture-range=nvtx --nvtx-capture="<name>"` matches.
class NvtxCaptureRange {
public:
    explicit NvtxCaptureRange(const char* name, uint32_t argb = color::kCapture) noexcept {
#if GPU_PROF_HAS_NVTX
        const nvtxEventAttributes_t attr = detail::MakeEventAttrib(name, argb);
        nvtxRangePushEx(&attr);
#else
        (void)name;
        (void)argb;
#endif
    }

    ~NvtxCaptureRange() noexcept {
#if GPU_PROF_HAS_NVTX
        nvtxRangePop();
#endif
    }

    NvtxCaptureRange(const NvtxCaptureRange&) = delete;
    NvtxCaptureRange& operator=(const NvtxCaptureRange&) = delete;
    NvtxCaptureRange(NvtxCaptureRange&&) = delete;
    NvtxCaptureRange& operator=(NvtxCaptureRange&&) = delete;
};

inline void Mark(const char* name, uint32_t argb = color::kDefault) noexcept {
#if GPU_PROF_HAS_NVTX
    const nvtxEventAttributes_t attr = detail::MakeEventAttrib(name, argb);
    nvtxMarkEx(&attr);
#else
    (void)name;
    (void)argb;
#endif
}

}  // namespace gpu_prof

#define GPU_PROF_CONCAT_IMPL(a, b) a##b
#define GPU_PROF_CONCAT(a, b) GPU_PROF_CONCAT_IMPL(a, b)

#define GPU_PROF_SCOPE(name) \
    [[maybe_unused]] ::gpu_prof::NvtxScope GPU_PROF_CONCAT(_gpu_prof_nvtx_scope_, __LINE__)(name)

#define GPU_PROF_SCOPE_COLOR(name, argb) \
    [[maybe_unused]] ::gpu_prof::NvtxScope GPU_PROF_CONCAT(_gpu_prof_nvtx_scope_, __LINE__)(name, argb)

#define GPU_PROF_CAPTURE_SCOPE(name) \
    [[maybe_unused]] ::gpu_prof::NvtxCaptureRange GPU_PROF_CONCAT(_gpu_prof_nvtx_capture_, __LINE__)(name)

#define GPU_PROF_MARK(name) \
    ::gpu_prof::Mark(name)
