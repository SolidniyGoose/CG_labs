#pragma once

#include <cstddef>

#include <vulkan/vulkan_core.h>

#include <vk_mem_alloc.h>

namespace graphics {

// Буфер в памяти, видимой и GPU, и CPU. Память постоянно отображена (mapped),
// поэтому данные можно обновлять простым memcpy без vkMapMemory/vkUnmapMemory.
struct Buffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = nullptr;
	void* mapped = nullptr;
};

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, Buffer& out);
void destroyBuffer(Buffer& buffer);

// Копирует данные в буфер и делает их видимыми для GPU.
void writeBuffer(const Buffer& buffer, const void* data, size_t size);

// Загружает SPIR-V из файла (путь относительно корня проекта) и создаёт VkShaderModule.
VkShaderModule loadShaderModule(const char* path);

} // namespace graphics
