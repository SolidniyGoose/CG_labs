#include "application.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>

#include <imgui.h>

#include "graphics.hpp"
#include "linalg.hpp"

// Лабораторная работа №1, вариант 12: правильный гексаэдр (куб).

namespace application {

namespace {

using namespace linalg;

struct Vertex {
	Vec3 position;
	Vec3 color;
};

// Данные uniform-буфера (раскладка std140 совпадает с шейдером: один mat4)
struct Transform {
	Mat4 mvp;
};

constexpr float edge_length = 1.0f;

// Правильный гексаэдр: 8 вершин (±a, ±a, ±a), 12 рёбер, 6 квадратных граней.
// Каждая грань описывается своими 4 вершинами, чтобы у неё был собственный цвет,
// поэтому в буфере 6 * 4 = 24 вершины и 6 * 2 = 12 треугольников (36 индексов).
constexpr uint32_t face_count = 6;
constexpr uint32_t vertex_count = face_count * 4;
constexpr uint32_t index_count = face_count * 6;

constexpr Vec3 face_normals[face_count] = {
	{ 1, 0, 0}, {-1, 0, 0},
	{ 0, 1, 0}, { 0, -1, 0},
	{ 0, 0, 1}, { 0, 0, -1},
};

// Цвета граней в пространстве sRGB (как в любом редакторе цвета)
constexpr Vec3 face_colors[face_count] = {
	{0.90f, 0.30f, 0.25f}, {0.25f, 0.60f, 0.95f},
	{0.98f, 0.82f, 0.25f}, {0.55f, 0.35f, 0.85f},
	{0.30f, 0.80f, 0.40f}, {0.95f, 0.55f, 0.20f},
};

constexpr Vec3 background_color = {0.10f, 0.11f, 0.14f};

// Изображения swapchain имеют sRGB-формат: GPU сам применяет гамма-кодирование
// при записи пикселя, поэтому шейдер должен выдавать цвет в линейном пространстве.
Vec3 srgbToLinear(Vec3 c) {
	return {std::pow(c.x, 2.2f), std::pow(c.y, 2.2f), std::pow(c.z, 2.2f)};
}

void buildHexahedron(Vertex* vertices, uint16_t* indices) {
	const float a = edge_length * 0.5f;
	// Обход вершин квадрата против часовой стрелки
	constexpr float corners[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};

	for (uint32_t f = 0; f < face_count; ++f) {
		const Vec3 n = face_normals[f];
		// Базис грани (u, v, n) правый: u x v = n. Тогда обход
		// (-u-v) -> (+u-v) -> (+u+v) -> (-u+v) идёт против часовой стрелки,
		// если смотреть на грань снаружи, — такие треугольники будут лицевыми.
		const Vec3 u = std::abs(n.y) > 0.5f ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
		const Vec3 v = cross(n, u);

		for (uint32_t i = 0; i < 4; ++i) {
			vertices[f * 4 + i] = {
				.position = (n + u * corners[i][0] + v * corners[i][1]) * a,
				.color = srgbToLinear(face_colors[f]),
			};
		}

		const uint16_t base = uint16_t(f * 4);
		const uint16_t face_indices[6] = {
			base, uint16_t(base + 1), uint16_t(base + 2),
			base, uint16_t(base + 2), uint16_t(base + 3),
		};
		std::copy(std::begin(face_indices), std::end(face_indices), indices + f * 6);
	}
}

// ---- Объекты Vulkan ----

graphics::Buffer vertex_buffer;
graphics::Buffer index_buffer;
graphics::Buffer uniform_buffer;

VkDescriptorSetLayout descriptor_set_layout;
VkDescriptorPool descriptor_pool;
VkDescriptorSet descriptor_set;

VkPipelineLayout pipeline_layout;
VkPipeline pipeline;

// ---- Состояние сцены ----

struct OrbitCamera {
	float yaw = radians(30.0f);
	float pitch = radians(25.0f);
	float distance = 3.0f;
	float fov_y = radians(60.0f);
	float near_plane = 0.1f;
	float far_plane = 100.0f;
} camera;

Transform transform;
double previous_time = -1.0;
float frame_time = 0.0f;

bool createPipeline() {
	auto& context = graphics::internal::context;

	VkShaderModule vertex_shader = graphics::loadShaderModule("shaders/hexahedron.vert.spv");
	VkShaderModule fragment_shader = graphics::loadShaderModule("shaders/hexahedron.frag.spv");
	if (vertex_shader == VK_NULL_HANDLE || fragment_shader == VK_NULL_HANDLE) {
		vkDestroyShaderModule(context.device, vertex_shader, nullptr);
		vkDestroyShaderModule(context.device, fragment_shader, nullptr);
		return false;
	}

	const VkPipelineShaderStageCreateInfo stages[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vertex_shader,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = fragment_shader,
			.pName = "main",
		},
	};

	const VkVertexInputBindingDescription binding = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};

	const VkVertexInputAttributeDescription attributes[] = {
		{
			.location = 0,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, position),
		},
		{
			.location = 1,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, color),
		},
	};

	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = sizeof(attributes) / sizeof(attributes[0]),
		.pVertexAttributeDescriptions = attributes,
	};

	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};

	// Размер окна может меняться, поэтому viewport и scissor задаются динамически
	const VkPipelineViewportStateCreateInfo viewport = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};

	const VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_BACK_BIT,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f,
	};

	const VkPipelineMultisampleStateCreateInfo multisample = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};

	const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};

	const VkPipelineColorBlendAttachmentState color_blend_attachment = {
		.blendEnable = VK_FALSE,
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};

	const VkPipelineColorBlendStateCreateInfo color_blend = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &color_blend_attachment,
	};

	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};

	const VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = sizeof(dynamic_states) / sizeof(dynamic_states[0]),
		.pDynamicStates = dynamic_states,
	};

	const VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = sizeof(stages) / sizeof(stages[0]),
		.pStages = stages,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisample,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blend,
		.pDynamicState = &dynamic_state,
		.layout = pipeline_layout,
		.renderPass = context.render_pass,
		.subpass = 0,
	};

	const VkResult result = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1,
	                                                  &pipeline_info, nullptr, &pipeline);

	// После создания конвейера шейдерные модули больше не нужны
	vkDestroyShaderModule(context.device, vertex_shader, nullptr);
	vkDestroyShaderModule(context.device, fragment_shader, nullptr);

	if (result != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan graphics pipeline\n";
		return false;
	}

	return true;
}

void loadFont() {
	// Шрифт ImGui по умолчанию не содержит кириллицы, берём системный
	const char* candidates[] = {
		"C:/Windows/Fonts/segoeui.ttf",
		"C:/Windows/Fonts/arial.ttf",
		"/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
		"/usr/share/fonts/TTF/DejaVuSans.ttf",
	};

	for (const char* path : candidates) {
		if (std::filesystem::exists(path)) {
			ImGui::GetIO().Fonts->AddFontFromFileTTF(path, 18.0f);
			return;
		}
	}
}

} // namespace

bool initialize() {
	auto& context = graphics::internal::context;

	loadFont();

	// Геометрия: вершинный и индексный буферы
	Vertex vertices[vertex_count];
	uint16_t indices[index_count];
	buildHexahedron(vertices, indices);

	if (!graphics::createBuffer(sizeof(vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertex_buffer) ||
	    !graphics::createBuffer(sizeof(indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, index_buffer) ||
	    !graphics::createBuffer(sizeof(Transform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, uniform_buffer)) {
		return false;
	}

	graphics::writeBuffer(vertex_buffer, vertices, sizeof(vertices));
	graphics::writeBuffer(index_buffer, indices, sizeof(indices));

	// Набор дескрипторов: один uniform-буфер с матрицей MVP для вершинного шейдера
	const VkDescriptorSetLayoutBinding layout_binding = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
	};

	const VkDescriptorSetLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1,
		.pBindings = &layout_binding,
	};

	if (vkCreateDescriptorSetLayout(context.device, &layout_info, nullptr,
	                                &descriptor_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan descriptor set layout\n";
		return false;
	}

	const VkDescriptorPoolSize pool_size = {
		.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
	};

	const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1,
		.poolSizeCount = 1,
		.pPoolSizes = &pool_size,
	};

	if (vkCreateDescriptorPool(context.device, &pool_info, nullptr, &descriptor_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan descriptor pool\n";
		return false;
	}

	const VkDescriptorSetAllocateInfo set_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &descriptor_set_layout,
	};

	if (vkAllocateDescriptorSets(context.device, &set_info, &descriptor_set) != VK_SUCCESS) {
		std::cerr << "Failed to allocate Vulkan descriptor set\n";
		return false;
	}

	const VkDescriptorBufferInfo buffer_info = {
		.buffer = uniform_buffer.buffer,
		.offset = 0,
		.range = sizeof(Transform),
	};

	const VkWriteDescriptorSet write = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = descriptor_set,
		.dstBinding = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.pBufferInfo = &buffer_info,
	};

	vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);

	const VkPipelineLayoutCreateInfo pipeline_layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &descriptor_set_layout,
	};

	if (vkCreatePipelineLayout(context.device, &pipeline_layout_info, nullptr,
	                           &pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan pipeline layout\n";
		return false;
	}

	return createPipeline();
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);

	vkDestroyPipeline(context.device, pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, descriptor_set_layout, nullptr);

	graphics::destroyBuffer(uniform_buffer);
	graphics::destroyBuffer(index_buffer);
	graphics::destroyBuffer(vertex_buffer);
}

void update(double time) {
	auto& context = graphics::internal::context;
	const ImGuiIO& io = ImGui::GetIO();

	if (previous_time >= 0.0) {
		frame_time = float(time - previous_time);
	}
	previous_time = time;

	// Управление камерой мышью (если курсор не над окном интерфейса):
	// ЛКМ + перемещение — облёт вокруг фигуры, колёсико — приближение/отдаление
	if (!io.WantCaptureMouse) {
		if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
			camera.yaw -= io.MouseDelta.x * 0.005f;
			camera.pitch += io.MouseDelta.y * 0.005f;
			camera.pitch = std::clamp(camera.pitch, radians(-89.0f), radians(89.0f));
		}
		camera.distance = std::clamp(camera.distance * std::pow(0.9f, io.MouseWheel), 1.2f, 20.0f);
	}

	// Модельная матрица: фигура вращается вокруг осей Y и X с постоянной скоростью
	const float t = float(time);
	const Mat4 model = rotationY(t * 0.7f) * rotationX(t * 0.4f);

	// Матрица вида: камера на сфере радиуса distance вокруг начала координат
	const Vec3 eye = Vec3{
		std::cos(camera.pitch) * std::sin(camera.yaw),
		std::sin(camera.pitch),
		std::cos(camera.pitch) * std::cos(camera.yaw),
	} * camera.distance;
	const Mat4 view = lookAt(eye, {0, 0, 0}, {0, 1, 0});

	// Матрица проекции: соотношение сторон берётся из текущего размера окна
	const VkExtent2D extent = context.swapchain_extent;
	const float aspect = float(extent.width) / float(std::max(extent.height, 1u));
	const Mat4 projection = perspective(camera.fov_y, aspect, camera.near_plane, camera.far_plane);

	transform.mvp = projection * view * model;

	ImGui::SetNextWindowPos({16, 16}, ImGuiCond_FirstUseEver);
	ImGui::Begin("Лабораторная работа №1", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
	ImGui::Text("Вариант 12: правильный гексаэдр");
	ImGui::Text("Вершин: 8, рёбер: 12, граней: 6");
	ImGui::Separator();
	ImGui::Text("Проекция: перспективная, FOV = 60°");
	ImGui::Text("Камера: азимут %.0f°, высота %.0f°",
	            camera.yaw * 180.0f / pi, camera.pitch * 180.0f / pi);
	ImGui::Text("Расстояние до камеры: %.2f", camera.distance);
	ImGui::Text("Кадр: %.2f мс (%.0f FPS)", frame_time * 1000.0f, io.Framerate);
	ImGui::Separator();
	ImGui::TextDisabled("ЛКМ + мышь — вращать камеру");
	ImGui::TextDisabled("Колёсико — приблизить/отдалить");
	ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;
	const VkCommandBuffer cmd = fd.command_buffer;

	if (cmd == VK_NULL_HANDLE) {
		return;
	}

	// prepare() уже дождался завершения предыдущего кадра (fence),
	// поэтому GPU не читает uniform-буфер и его можно безопасно перезаписать
	graphics::writeBuffer(uniform_buffer, &transform, sizeof(transform));

	vkResetCommandBuffer(cmd, 0);

	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};

	vkBeginCommandBuffer(cmd, &begin_info);

	const Vec3 clear = srgbToLinear(background_color);
	const VkClearValue clear_values[] = {
		{.color = {{clear.x, clear.y, clear.z, 1.0f}}},
		{.depthStencil = {1.0f, 0}},
	};

	const VkRenderPassBeginInfo render_pass_begin = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = {.extent = context.swapchain_extent},
		.clearValueCount = sizeof(clear_values) / sizeof(clear_values[0]),
		.pClearValues = clear_values,
	};

	vkCmdBeginRenderPass(cmd, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);

	const VkViewport viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = float(context.swapchain_extent.width),
		.height = float(context.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};

	const VkRect2D scissor = {.extent = context.swapchain_extent};

	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
	vkCmdSetViewport(cmd, 0, 1, &viewport);
	vkCmdSetScissor(cmd, 0, 1, &scissor);

	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer.buffer, &offset);
	vkCmdBindIndexBuffer(cmd, index_buffer.buffer, 0, VK_INDEX_TYPE_UINT16);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
	                        0, 1, &descriptor_set, 0, nullptr);

	vkCmdDrawIndexed(cmd, index_count, 1, 0, 0, 0);

	vkCmdEndRenderPass(cmd);
	vkEndCommandBuffer(cmd);
}

} // namespace application
