#include "graphics.hpp"

#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include "graphics_internal.hpp"

namespace graphics {

namespace {

// Буфер в VRAM: без флагов доступа CPU VMA выделяет память на GPU (DEVICE_LOCAL).
// TRANSFER_DST нужен, чтобы GPU мог скопировать в буфер данные из staging-буфера.
bool createDeviceBuffer(VkDeviceSize size, VkBufferUsageFlags usage, Buffer& out) {
	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.usage = VMA_MEMORY_USAGE_AUTO,
	};

	if (vmaCreateBuffer(internal::context.allocator, &buffer_info, &allocation_info,
	                    &out.buffer, &out.allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan device-local buffer of size " << size << '\n';
		return false;
	}
	return true;
}

// Копирует данные в staging-буфер, как в линейном аллокаторе: занимает следующий
// свободный участок и сдвигает offset. Возвращает смещение скопированных данных.
bool stage(Upload& upload, const void* data, VkDeviceSize size, VkDeviceSize& data_offset) {
	// Смещение выравнивается по 16 байт: копирование в изображение требует
	// выравнивания хотя бы по размеру пикселя (4 байта для RGBA8)
	const VkDeviceSize aligned = (upload.offset + 15) & ~VkDeviceSize(15);
	if (aligned + size > upload.capacity) {
		std::cerr << "Staging buffer is too small: need " << aligned + size
		          << " bytes, have " << upload.capacity << '\n';
		return false;
	}

	std::memcpy(static_cast<uint8_t*>(upload.staging.mapped) + aligned, data, size);
	data_offset = aligned;
	upload.offset = aligned + size;
	return true;
}

} // namespace

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, Buffer& out) {
	auto& context = internal::context;

	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
		         VMA_ALLOCATION_CREATE_MAPPED_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};

	VmaAllocationInfo allocation_result{};
	if (vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info,
	                    &out.buffer, &out.allocation, &allocation_result) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan buffer of size " << size << '\n';
		return false;
	}

	out.mapped = allocation_result.pMappedData;
	return true;
}

void destroyBuffer(Buffer& buffer) {
	if (buffer.buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(internal::context.allocator, buffer.buffer, buffer.allocation);
	}
	buffer = {};
}

void writeBuffer(const Buffer& buffer, const void* data, size_t size, size_t offset) {
	std::memcpy(static_cast<uint8_t*>(buffer.mapped) + offset, data, size);
	// Для памяти без HOST_COHERENT нужно явно сбросить кэш CPU, иначе это no-op
	vmaFlushAllocation(internal::context.allocator, buffer.allocation, offset, size);
}

void destroyTexture(Texture& texture) {
	auto& context = internal::context;
	vkDestroyImageView(context.device, texture.view, nullptr);
	if (texture.image != VK_NULL_HANDLE) {
		vmaDestroyImage(context.allocator, texture.image, texture.allocation);
	}
	texture = {};
}

VkFormat selectSampledDepthFormat() {
	// Форматы без трафарета: у них один аспект (DEPTH), и барьеры описываются проще
	const VkFormat candidates[] = {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM};
	const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
	                                      VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
	                                      VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;

	for (const VkFormat format : candidates) {
		VkFormatProperties properties{};
		vkGetPhysicalDeviceFormatProperties(internal::context.physical_device, format, &properties);
		if ((properties.optimalTilingFeatures & required) == required) {
			return format;
		}
	}
	return VK_FORMAT_UNDEFINED;
}

bool createDepthTexture(uint32_t size, VkFormat format, Texture& out) {
	auto& context = internal::context;

	out.width = size;
	out.height = size;

	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = format,
		.extent = {size, size, 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		// Сначала в изображение пишет глубину конвейер, затем его читает шейдер
		.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.usage = VMA_MEMORY_USAGE_AUTO,
	};

	if (vmaCreateImage(context.allocator, &image_info, &allocation_info,
	                   &out.image, &out.allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan depth image " << size << 'x' << size << '\n';
		return false;
	}

	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = out.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = format,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
			.baseMipLevel = 0,
			.levelCount = 1,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};

	if (vkCreateImageView(context.device, &view_info, nullptr, &out.view) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan depth image view\n";
		return false;
	}

	return true;
}

void transitionImage(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect,
                     VkImageLayout old_layout, VkImageLayout new_layout,
                     VkPipelineStageFlags src_stage, VkAccessFlags src_access,
                     VkPipelineStageFlags dst_stage, VkAccessFlags dst_access) {
	const VkImageMemoryBarrier barrier = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = src_access,
		.dstAccessMask = dst_access,
		.oldLayout = old_layout,
		.newLayout = new_layout,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = image,
		.subresourceRange = {
			.aspectMask = aspect,
			.baseMipLevel = 0,
			.levelCount = 1,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};

	vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

bool beginUpload(VkDeviceSize staging_size, Upload& upload) {
	auto& context = internal::context;

	// Staging-буфер: из него GPU копирует данные (TRANSFER_SRC), а CPU пишет в него memcpy
	if (!createBuffer(staging_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, upload.staging)) {
		return false;
	}
	upload.capacity = staging_size;
	upload.offset = 0;

	// Свой пул командных буферов для очереди, которая умеет графику и копирование.
	// TRANSIENT — подсказка драйверу, что буферы из пула живут недолго
	const VkCommandPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
		.queueFamilyIndex = context.graphics_queue_index,
	};

	if (vkCreateCommandPool(context.device, &pool_info, nullptr, &upload.command_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan command pool for uploads\n";
		return false;
	}

	const VkCommandBufferAllocateInfo allocate_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = upload.command_pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};

	if (vkAllocateCommandBuffers(context.device, &allocate_info, &upload.command_buffer) != VK_SUCCESS) {
		std::cerr << "Failed to allocate Vulkan command buffer for uploads\n";
		return false;
	}

	// «Забор» (fence) — сигнал для CPU, что GPU выполнил команды
	const VkFenceCreateInfo fence_info = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	if (vkCreateFence(context.device, &fence_info, nullptr, &upload.fence) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan fence for uploads\n";
		return false;
	}

	// Команды будут отправлены на исполнение один раз
	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};

	if (vkBeginCommandBuffer(upload.command_buffer, &begin_info) != VK_SUCCESS) {
		std::cerr << "Failed to begin recording of the upload command buffer\n";
		return false;
	}

	return true;
}

bool uploadBuffer(Upload& upload, const void* data, VkDeviceSize size,
                  VkBufferUsageFlags usage, Buffer& out) {
	VkDeviceSize staging_offset = 0;
	if (!stage(upload, data, size, staging_offset) || !createDeviceBuffer(size, usage, out)) {
		return false;
	}

	// Команда GPU: скопировать size байт из staging-буфера в буфер в VRAM
	const VkBufferCopy region = {
		.srcOffset = staging_offset,
		.dstOffset = 0,
		.size = size,
	};
	vkCmdCopyBuffer(upload.command_buffer, upload.staging.buffer, out.buffer, 1, &region);
	return true;
}

bool uploadTexture(Upload& upload, const char* path, Texture& out) {
	auto& context = internal::context;

	// stb_image декодирует файл (PNG, JPEG, BMP, TGA, ...) в массив пикселей.
	// Последний аргумент 4 — всегда получать 4 канала RGBA по 8 бит
	int width = 0, height = 0, channels = 0;
	stbi_uc* pixels = stbi_load(path, &width, &height, &channels, 4);
	if (pixels == nullptr) {
		// Программу могли запустить из каталога сборки (build-debug), а не из корня
		pixels = stbi_load((std::string("../") + path).c_str(), &width, &height, &channels, 4);
	}
	if (pixels == nullptr) {
		std::cerr << "Failed to load image " << path << ": " << stbi_failure_reason()
		          << " (working directory must be the project root)\n";
		return false;
	}

	const VkDeviceSize size = VkDeviceSize(width) * VkDeviceSize(height) * 4;
	VkDeviceSize staging_offset = 0;
	const bool staged = stage(upload, pixels, size, staging_offset);
	stbi_image_free(pixels);  // пиксели уже скопированы в staging-буфер
	if (!staged) {
		return false;
	}

	out.width = uint32_t(width);
	out.height = uint32_t(height);

	// Формат SRGB: в файле цвета хранятся с гамма-кодированием sRGB, и при чтении
	// в шейдере GPU сам переведёт их в линейное пространство, где считается освещение
	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_SRGB,
		.extent = {out.width, out.height, 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,  // раскладка пикселей, удобная GPU
		.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};

	// Без флагов доступа CPU VMA выделит для изображения память на GPU
	const VmaAllocationCreateInfo allocation_info = {
		.usage = VMA_MEMORY_USAGE_AUTO,
	};

	if (vmaCreateImage(context.allocator, &image_info, &allocation_info,
	                   &out.image, &out.allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan image for " << path << '\n';
		return false;
	}

	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = out.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = image_info.format,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel = 0,
			.levelCount = 1,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};

	if (vkCreateImageView(context.device, &view_info, nullptr, &out.view) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan image view for " << path << '\n';
		return false;
	}

	const VkCommandBuffer cmd = upload.command_buffer;

	// 1. UNDEFINED -> TRANSFER_DST: изображение становится целью копирования.
	//    Ждать нечего (TOP_OF_PIPE), но запись копированием должна начаться после перехода
	transitionImage(cmd, out.image, VK_IMAGE_ASPECT_COLOR_BIT,
	                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
	                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
	                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);

	// 2. Копирование пикселей из staging-буфера в изображение
	const VkBufferImageCopy region = {
		.bufferOffset = staging_offset,
		.bufferRowLength = 0,    // нули: строки пикселей лежат в буфере плотно
		.bufferImageHeight = 0,
		.imageSubresource = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.mipLevel = 0,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
		.imageOffset = {0, 0, 0},
		.imageExtent = {out.width, out.height, 1},
	};
	vkCmdCopyBufferToImage(cmd, upload.staging.buffer, out.image,
	                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

	// 3. TRANSFER_DST -> SHADER_READ_ONLY: дождаться конца копирования, и только
	//    потом фрагментный шейдер может читать изображение
	transitionImage(cmd, out.image, VK_IMAGE_ASPECT_COLOR_BIT,
	                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
	                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
	return true;
}

bool submitUpload(Upload& upload) {
	auto& context = internal::context;

	// Барьер для буферов: запись копированием должна закончиться до того,
	// как стадия ввода вершин начнёт читать вершины и индексы
	const VkMemoryBarrier barrier = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT,
	};
	vkCmdPipelineBarrier(upload.command_buffer,
	                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
	                     0, 1, &barrier, 0, nullptr, 0, nullptr);

	if (vkEndCommandBuffer(upload.command_buffer) != VK_SUCCESS) {
		std::cerr << "Failed to end recording of the upload command buffer\n";
		return false;
	}

	// Данные в staging-буфере должны стать видимы GPU до отправки команд
	vmaFlushAllocation(context.allocator, upload.staging.allocation, 0, upload.offset);

	const VkSubmitInfo submit_info = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &upload.command_buffer,
	};

	if (vkQueueSubmit(context.graphics_queue, 1, &submit_info, upload.fence) != VK_SUCCESS) {
		std::cerr << "Failed to submit the upload command buffer\n";
		return false;
	}

	// CPU ждёт на «заборе», пока GPU не выполнит все команды копирования
	if (vkWaitForFences(context.device, 1, &upload.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
		std::cerr << "Failed to wait for the upload fence\n";
		return false;
	}

	return true;
}

void destroyUpload(Upload& upload) {
	auto& context = internal::context;
	vkDestroyFence(context.device, upload.fence, nullptr);
	// Уничтожение пула освобождает и выделенные из него командные буферы
	vkDestroyCommandPool(context.device, upload.command_pool, nullptr);
	destroyBuffer(upload.staging);
	upload = {};
}

VkShaderModule loadShaderModule(const char* path) {
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) {
		// Программу могли запустить из каталога сборки (build-debug), а не из корня
		file.open(std::string("../") + path, std::ios::binary | std::ios::ate);
	}
	if (!file) {
		std::cerr << "Failed to open shader file " << path
		          << " (working directory must be the project root)\n";
		return VK_NULL_HANDLE;
	}

	const size_t size = size_t(file.tellg());
	std::vector<uint32_t> code((size + 3) / 4);
	file.seekg(0);
	file.read(reinterpret_cast<char*>(code.data()), std::streamsize(size));

	const VkShaderModuleCreateInfo module_info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = size,
		.pCode = code.data(),
	};

	VkShaderModule module = VK_NULL_HANDLE;
	if (vkCreateShaderModule(internal::context.device, &module_info, nullptr, &module) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan shader module from " << path << '\n';
		return VK_NULL_HANDLE;
	}

	return module;
}

} // namespace graphics
