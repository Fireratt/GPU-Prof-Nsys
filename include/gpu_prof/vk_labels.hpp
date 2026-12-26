#pragma once

#include <atomic>
#include <cstdint>

#include <vulkan/vulkan.h>

namespace gpu_prof {

class VkDebugLabels {
public:
    static void Init(VkInstance instance) noexcept {
        if (instance == VK_NULL_HANDLE) {
            s_cmdBegin.store(nullptr, std::memory_order_release);
            s_cmdEnd.store(nullptr, std::memory_order_release);
            s_queueBegin.store(nullptr, std::memory_order_release);
            s_queueEnd.store(nullptr, std::memory_order_release);
            s_setObjectName.store(nullptr, std::memory_order_release);
            return;
        }
        s_cmdBegin.store(
            reinterpret_cast<PFN_vkCmdBeginDebugUtilsLabelEXT>(
                vkGetInstanceProcAddr(instance, "vkCmdBeginDebugUtilsLabelEXT")),
            std::memory_order_release);
        s_cmdEnd.store(
            reinterpret_cast<PFN_vkCmdEndDebugUtilsLabelEXT>(
                vkGetInstanceProcAddr(instance, "vkCmdEndDebugUtilsLabelEXT")),
            std::memory_order_release);
        s_queueBegin.store(
            reinterpret_cast<PFN_vkQueueBeginDebugUtilsLabelEXT>(
                vkGetInstanceProcAddr(instance, "vkQueueBeginDebugUtilsLabelEXT")),
            std::memory_order_release);
        s_queueEnd.store(
            reinterpret_cast<PFN_vkQueueEndDebugUtilsLabelEXT>(
                vkGetInstanceProcAddr(instance, "vkQueueEndDebugUtilsLabelEXT")),
            std::memory_order_release);
        s_setObjectName.store(
            reinterpret_cast<PFN_vkSetDebugUtilsObjectNameEXT>(
                vkGetInstanceProcAddr(instance, "vkSetDebugUtilsObjectNameEXT")),
            std::memory_order_release);
    }

    static bool Available() noexcept {
        return CmdBeginFn() != nullptr && CmdEndFn() != nullptr;
    }

    static void SetObjectName(VkDevice device,
                              VkObjectType type,
                              uint64_t handle,
                              const char* name) noexcept {
        auto fn = s_setObjectName.load(std::memory_order_acquire);
        if (!fn || device == VK_NULL_HANDLE || handle == 0 || !name) {
            return;
        }
        VkDebugUtilsObjectNameInfoEXT info{};
        info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT;
        info.objectType = type;
        info.objectHandle = handle;
        info.pObjectName = name;
        fn(device, &info);
    }

    static PFN_vkCmdBeginDebugUtilsLabelEXT CmdBeginFn() noexcept {
        return s_cmdBegin.load(std::memory_order_acquire);
    }
    static PFN_vkCmdEndDebugUtilsLabelEXT CmdEndFn() noexcept {
        return s_cmdEnd.load(std::memory_order_acquire);
    }
    static PFN_vkQueueBeginDebugUtilsLabelEXT QueueBeginFn() noexcept {
        return s_queueBegin.load(std::memory_order_acquire);
    }
    static PFN_vkQueueEndDebugUtilsLabelEXT QueueEndFn() noexcept {
        return s_queueEnd.load(std::memory_order_acquire);
    }

private:
    inline static std::atomic<PFN_vkCmdBeginDebugUtilsLabelEXT> s_cmdBegin{nullptr};
    inline static std::atomic<PFN_vkCmdEndDebugUtilsLabelEXT> s_cmdEnd{nullptr};
    inline static std::atomic<PFN_vkQueueBeginDebugUtilsLabelEXT> s_queueBegin{nullptr};
    inline static std::atomic<PFN_vkQueueEndDebugUtilsLabelEXT> s_queueEnd{nullptr};
    inline static std::atomic<PFN_vkSetDebugUtilsObjectNameEXT> s_setObjectName{nullptr};
};

class VkLabelScope {
public:
    VkLabelScope(VkCommandBuffer cmd,
                 const char* name,
                 float r = 0.25f,
                 float g = 0.65f,
                 float b = 0.95f,
                 float a = 1.0f) noexcept {
        auto beginFn = VkDebugLabels::CmdBeginFn();
        auto endFn = VkDebugLabels::CmdEndFn();
        if (beginFn && endFn && cmd != VK_NULL_HANDLE) {
            VkDebugUtilsLabelEXT label{};
            label.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT;
            label.pLabelName = name ? name : "";
            label.color[0] = r;
            label.color[1] = g;
            label.color[2] = b;
            label.color[3] = a;
            beginFn(cmd, &label);
            cmd_ = cmd;
            endFn_ = endFn;
        }
    }

    ~VkLabelScope() noexcept { End(); }

    VkLabelScope(const VkLabelScope&) = delete;
    VkLabelScope& operator=(const VkLabelScope&) = delete;

    VkLabelScope(VkLabelScope&& other) noexcept
        : cmd_(other.cmd_), endFn_(other.endFn_) {
        other.cmd_ = VK_NULL_HANDLE;
        other.endFn_ = nullptr;
    }

    VkLabelScope& operator=(VkLabelScope&& other) noexcept {
        if (this != &other) {
            End();
            cmd_ = other.cmd_;
            endFn_ = other.endFn_;
            other.cmd_ = VK_NULL_HANDLE;
            other.endFn_ = nullptr;
        }
        return *this;
    }

    void End() noexcept {
        if (endFn_ && cmd_ != VK_NULL_HANDLE) {
            endFn_(cmd_);
            cmd_ = VK_NULL_HANDLE;
            endFn_ = nullptr;
        }
    }

private:
    VkCommandBuffer cmd_{VK_NULL_HANDLE};
    PFN_vkCmdEndDebugUtilsLabelEXT endFn_{nullptr};
};

class VkQueueLabelScope {
public:
    VkQueueLabelScope(VkQueue queue,
                      const char* name,
                      float r = 0.25f,
                      float g = 0.65f,
                      float b = 0.95f,
                      float a = 1.0f) noexcept {
        auto beginFn = VkDebugLabels::QueueBeginFn();
        auto endFn = VkDebugLabels::QueueEndFn();
        if (beginFn && endFn && queue != VK_NULL_HANDLE) {
            VkDebugUtilsLabelEXT label{};
            label.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT;
            label.pLabelName = name ? name : "";
            label.color[0] = r;
            label.color[1] = g;
            label.color[2] = b;
            label.color[3] = a;
            beginFn(queue, &label);
            queue_ = queue;
            endFn_ = endFn;
        }
    }

    ~VkQueueLabelScope() noexcept { End(); }

    VkQueueLabelScope(const VkQueueLabelScope&) = delete;
    VkQueueLabelScope& operator=(const VkQueueLabelScope&) = delete;

    VkQueueLabelScope(VkQueueLabelScope&& other) noexcept
        : queue_(other.queue_), endFn_(other.endFn_) {
        other.queue_ = VK_NULL_HANDLE;
        other.endFn_ = nullptr;
    }

    VkQueueLabelScope& operator=(VkQueueLabelScope&& other) noexcept {
        if (this != &other) {
            End();
            queue_ = other.queue_;
            endFn_ = other.endFn_;
            other.queue_ = VK_NULL_HANDLE;
            other.endFn_ = nullptr;
        }
        return *this;
    }

    void End() noexcept {
        if (endFn_ && queue_ != VK_NULL_HANDLE) {
            endFn_(queue_);
            queue_ = VK_NULL_HANDLE;
            endFn_ = nullptr;
        }
    }

private:
    VkQueue queue_{VK_NULL_HANDLE};
    PFN_vkQueueEndDebugUtilsLabelEXT endFn_{nullptr};
};

}  // namespace gpu_prof
