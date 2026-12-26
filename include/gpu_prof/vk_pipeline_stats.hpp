#pragma once

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#include <vulkan/vulkan.h>

namespace gpu_prof {

struct PipelineStats {
    uint64_t inputAssemblyVertices = 0;
    uint64_t inputAssemblyPrimitives = 0;
    uint64_t vertexShaderInvocations = 0;
    uint64_t clippingInvocations = 0;
    uint64_t clippingPrimitives = 0;
    uint64_t fragmentShaderInvocations = 0;
    uint64_t computeShaderInvocations = 0;

    PipelineStats& operator+=(const PipelineStats& rhs) noexcept {
        inputAssemblyVertices += rhs.inputAssemblyVertices;
        inputAssemblyPrimitives += rhs.inputAssemblyPrimitives;
        vertexShaderInvocations += rhs.vertexShaderInvocations;
        clippingInvocations += rhs.clippingInvocations;
        clippingPrimitives += rhs.clippingPrimitives;
        fragmentShaderInvocations += rhs.fragmentShaderInvocations;
        computeShaderInvocations += rhs.computeShaderInvocations;
        return *this;
    }
};

class VkPipelineStatsPool {
public:
    static constexpr uint32_t kCounterCount = 7;

    // Vulkan returns pipeline statistics ordered by ascending flag bit position.
    static constexpr VkQueryPipelineStatisticFlags kPipelineStatisticsFlags =
        VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT |
        VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT |
        VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT |
        VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
        VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT |
        VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT |
        VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;

    static_assert(VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT <
                  VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT);
    static_assert(VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT <
                  VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT);
    static_assert(VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT <
                  VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT);
    static_assert(VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT <
                  VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT);
    static_assert(VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT <
                  VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT);
    static_assert(VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT <
                  VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT);

    VkPipelineStatsPool() = default;
    ~VkPipelineStatsPool() { Destroy(); }

    VkPipelineStatsPool(const VkPipelineStatsPool&) = delete;
    VkPipelineStatsPool& operator=(const VkPipelineStatsPool&) = delete;

    VkPipelineStatsPool(VkPipelineStatsPool&& other) noexcept
        : device_(other.device_), pool_(other.pool_), queryCount_(other.queryCount_) {
        other.device_ = VK_NULL_HANDLE;
        other.pool_ = VK_NULL_HANDLE;
        other.queryCount_ = 0;
    }

    VkPipelineStatsPool& operator=(VkPipelineStatsPool&& other) noexcept {
        if (this != &other) {
            Destroy();
            device_ = other.device_;
            pool_ = other.pool_;
            queryCount_ = other.queryCount_;
            other.device_ = VK_NULL_HANDLE;
            other.pool_ = VK_NULL_HANDLE;
            other.queryCount_ = 0;
        }
        return *this;
    }

    static bool EnvEnabled(const char* envName = "GPU_PROF_PIPELINE_STATS") noexcept {
        if (!envName) {
            return false;
        }
        const char* val = std::getenv(envName);
        if (!val) {
            return false;
        }
        return std::strcmp(val, "1") == 0 || std::strcmp(val, "true") == 0;
    }

    bool Init(VkDevice device, uint32_t queryCount, bool enabled = true) noexcept {
        Destroy();
        if (!enabled || device == VK_NULL_HANDLE || queryCount == 0) {
            return false;
        }
        VkQueryPoolCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        info.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
        info.queryCount = queryCount;
        info.pipelineStatistics = kPipelineStatisticsFlags;

        VkQueryPool pool = VK_NULL_HANDLE;
        if (vkCreateQueryPool(device, &info, nullptr, &pool) != VK_SUCCESS) {
            return false;
        }
        device_ = device;
        pool_ = pool;
        queryCount_ = queryCount;
        return true;
    }

    void Destroy() noexcept {
        if (device_ != VK_NULL_HANDLE && pool_ != VK_NULL_HANDLE) {
            vkDestroyQueryPool(device_, pool_, nullptr);
        }
        pool_ = VK_NULL_HANDLE;
        device_ = VK_NULL_HANDLE;
        queryCount_ = 0;
    }

    bool Enabled() const noexcept { return pool_ != VK_NULL_HANDLE; }
    uint32_t QueryCount() const noexcept { return queryCount_; }
    VkQueryPool Handle() const noexcept { return pool_; }

    void Reset(VkCommandBuffer cmd, uint32_t firstQuery, uint32_t count = 1) const noexcept {
        if (pool_ == VK_NULL_HANDLE || cmd == VK_NULL_HANDLE || count == 0 ||
            firstQuery >= queryCount_ || count > queryCount_ - firstQuery) {
            return;
        }
        vkCmdResetQueryPool(cmd, pool_, firstQuery, count);
    }

    void Begin(VkCommandBuffer cmd, uint32_t queryIndex) const noexcept {
        if (pool_ == VK_NULL_HANDLE || cmd == VK_NULL_HANDLE || queryIndex >= queryCount_) {
            return;
        }
        vkCmdBeginQuery(cmd, pool_, queryIndex, 0);
    }

    void End(VkCommandBuffer cmd, uint32_t queryIndex) const noexcept {
        if (pool_ == VK_NULL_HANDLE || cmd == VK_NULL_HANDLE || queryIndex >= queryCount_) {
            return;
        }
        vkCmdEndQuery(cmd, pool_, queryIndex);
    }

    bool Read(uint32_t queryIndex, PipelineStats& out, bool wait = true) const noexcept {
        if (pool_ == VK_NULL_HANDLE || device_ == VK_NULL_HANDLE || queryIndex >= queryCount_) {
            return false;
        }
        std::array<uint64_t, kCounterCount> raw{};
        VkQueryResultFlags flags = VK_QUERY_RESULT_64_BIT;
        if (wait) {
            flags |= VK_QUERY_RESULT_WAIT_BIT;
        }
        const VkResult res = vkGetQueryPoolResults(
            device_,
            pool_,
            queryIndex,
            1,
            sizeof(raw),
            raw.data(),
            sizeof(raw),
            flags);
        if (res != VK_SUCCESS) {
            return false;
        }
        out.inputAssemblyVertices = raw[0];
        out.inputAssemblyPrimitives = raw[1];
        out.vertexShaderInvocations = raw[2];
        out.clippingInvocations = raw[3];
        out.clippingPrimitives = raw[4];
        out.fragmentShaderInvocations = raw[5];
        out.computeShaderInvocations = raw[6];
        return true;
    }

    static std::string FormatCsvLine(const char* tag,
                                     uint64_t frameId,
                                     const PipelineStats& stats) {
        std::string line = "GPU_PROF,pstats,";
        if (tag) {
            line += tag;
        }
        line += ',';
        line += std::to_string(frameId);
        line += ',';
        line += std::to_string(stats.inputAssemblyVertices);
        line += ',';
        line += std::to_string(stats.inputAssemblyPrimitives);
        line += ',';
        line += std::to_string(stats.vertexShaderInvocations);
        line += ',';
        line += std::to_string(stats.clippingInvocations);
        line += ',';
        line += std::to_string(stats.clippingPrimitives);
        line += ',';
        line += std::to_string(stats.fragmentShaderInvocations);
        line += ',';
        line += std::to_string(stats.computeShaderInvocations);
        return line;
    }

private:
    VkDevice device_{VK_NULL_HANDLE};
    VkQueryPool pool_{VK_NULL_HANDLE};
    uint32_t queryCount_{0};
};

class VkPipelineStatsScope {
public:
    VkPipelineStatsScope(const VkPipelineStatsPool& pool,
                         VkCommandBuffer cmd,
                         uint32_t queryIndex) noexcept {
        if (pool.Enabled() && cmd != VK_NULL_HANDLE && queryIndex < pool.QueryCount()) {
            pool.Begin(cmd, queryIndex);
            pool_ = &pool;
            cmd_ = cmd;
            queryIndex_ = queryIndex;
        }
    }

    ~VkPipelineStatsScope() noexcept { End(); }

    VkPipelineStatsScope(const VkPipelineStatsScope&) = delete;
    VkPipelineStatsScope& operator=(const VkPipelineStatsScope&) = delete;

    VkPipelineStatsScope(VkPipelineStatsScope&& other) noexcept
        : pool_(other.pool_), cmd_(other.cmd_), queryIndex_(other.queryIndex_) {
        other.pool_ = nullptr;
        other.cmd_ = VK_NULL_HANDLE;
        other.queryIndex_ = 0;
    }

    VkPipelineStatsScope& operator=(VkPipelineStatsScope&& other) noexcept {
        if (this != &other) {
            End();
            pool_ = other.pool_;
            cmd_ = other.cmd_;
            queryIndex_ = other.queryIndex_;
            other.pool_ = nullptr;
            other.cmd_ = VK_NULL_HANDLE;
            other.queryIndex_ = 0;
        }
        return *this;
    }

    void End() noexcept {
        if (pool_ && cmd_ != VK_NULL_HANDLE) {
            pool_->End(cmd_, queryIndex_);
            pool_ = nullptr;
            cmd_ = VK_NULL_HANDLE;
        }
    }

private:
    const VkPipelineStatsPool* pool_{nullptr};
    VkCommandBuffer cmd_{VK_NULL_HANDLE};
    uint32_t queryIndex_{0};
};

}  // namespace gpu_prof
