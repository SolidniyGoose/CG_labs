#pragma once

#include <cstddef>
#include <cstdint>

#include <vulkan/vulkan_core.h>

#include <vk_mem_alloc.h>

namespace graphics {

// Буфер Vulkan вместе с памятью. Для буферов в памяти, видимой CPU (uniform, staging),
// mapped указывает на постоянно отображённую память; для буферов в VRAM он равен nullptr.
struct Buffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = nullptr;
	void* mapped = nullptr;
};

// Буфер в памяти, доступной CPU: данные обновляются простым memcpy.
bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, Buffer& out);
void destroyBuffer(Buffer& buffer);

// Копирует данные в буфер со сдвигом offset и делает их видимыми для GPU.
void writeBuffer(const Buffer& buffer, const void* data, size_t size, size_t offset = 0);

// Текстура: изображение в VRAM и «слайс» (VkImageView), через который его читает шейдер.
struct Texture {
	VkImage image = VK_NULL_HANDLE;
	VmaAllocation allocation = nullptr;
	VkImageView view = VK_NULL_HANDLE;
	uint32_t width = 0;
	uint32_t height = 0;
};

void destroyTexture(Texture& texture);

// Загрузка данных в VRAM. Память GPU недоступна CPU напрямую, поэтому данные сначала
// копируются в промежуточный staging-буфер, а затем GPU копирует их оттуда командами
// из одноразового командного буфера.
struct Upload {
	Buffer staging;            // промежуточный буфер в памяти, доступной CPU
	VkDeviceSize capacity = 0; // его размер
	VkDeviceSize offset = 0;   // сколько байт уже занято (линейный аллокатор)
	VkCommandPool command_pool = VK_NULL_HANDLE;
	VkCommandBuffer command_buffer = VK_NULL_HANDLE;
	VkFence fence = VK_NULL_HANDLE;
};

// Создаёт staging-буфер и начинает запись одноразового командного буфера.
bool beginUpload(VkDeviceSize staging_size, Upload& upload);

// Создаёт буфер в VRAM и записывает команду копирования в него данных data.
bool uploadBuffer(Upload& upload, const void* data, VkDeviceSize size,
                  VkBufferUsageFlags usage, Buffer& out);

// Загружает изображение из файла (путь от корня проекта), создаёт текстуру в VRAM
// и записывает команды копирования пикселей с переходами состояний изображения.
bool uploadTexture(Upload& upload, const char* path, Texture& out);

// Отправляет записанные команды на GPU и ждёт их выполнения.
bool submitUpload(Upload& upload);

// Освобождает staging-буфер и командный буфер; безопасна после частичной инициализации.
void destroyUpload(Upload& upload);

// Загружает SPIR-V из файла (путь относительно корня проекта) и создаёт VkShaderModule.
VkShaderModule loadShaderModule(const char* path);

} // namespace graphics
