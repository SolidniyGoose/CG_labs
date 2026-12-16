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

namespace application {

namespace {

using namespace linalg;

struct Vertex {
	Vec3 position;
	Vec3 normal;
};

// Данные uniform-буфера в раскладке std140 (такой же блок объявлен в шейдерах).
// В std140 vec3 выравнивается по 16 байт, но занимает только 12, поэтому после
// каждого vec3 должен идти либо float, либо 4 незначащих байта выравнивания.
struct Uniforms {
	Mat4 model;             // смещение 0
	Mat4 view_projection;   // 64
	Vec3 camera_position;   // 128
	float padding0;
	Vec3 light_direction;   // 144
	float padding1;
	Vec3 light_color;       // 160
	float padding2;
	Vec3 ambient_light;     // 176
	float padding3;
	Vec3 albedo;            // 192
	float padding4;
	Vec3 specular;          // 208
	float shininess;        // 220 — float помещается в хвост предыдущего vec3
};

static_assert(offsetof(Uniforms, camera_position) == 128);
static_assert(offsetof(Uniforms, light_direction) == 144);
static_assert(offsetof(Uniforms, specular) == 208);
static_assert(offsetof(Uniforms, shininess) == 220);
static_assert(sizeof(Uniforms) == 224);

constexpr float edge_length = 1.0f;

// Правильный гексаэдр: 8 вершин (±a, ±a, ±a), 12 рёбер, 6 квадратных граней.
// У каждой грани своя нормаль, поэтому угловая вершина хранится трижды
// (по разу для каждой грани): 6 * 4 = 24 вершины и 6 * 2 = 12 треугольников.
constexpr uint32_t face_count = 6;
constexpr uint32_t vertex_count = face_count * 4;
constexpr uint32_t index_count = face_count * 6;

constexpr Vec3 face_normals[face_count] = {
	{ 1, 0, 0}, {-1, 0, 0},
	{ 0, 1, 0}, { 0, -1, 0},
	{ 0, 0, 1}, { 0, 0, -1},
};

constexpr Vec3 background_color = {0.06f, 0.07f, 0.09f};

// Изображения swapchain имеют sRGB-формат: GPU сам применяет гамма-кодирование
// при записи пикселя, поэтому освещение считается в линейном пространстве,
// а цвета из интерфейса (sRGB) переводятся в линейные перед отправкой в шейдер.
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
				// Процедурная нормаль: у всех вершин грани это нормаль самой грани
				.normal = n,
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

// ---- Состояние сцены (всё редактируется в интерфейсе) ----

struct Camera {
	Vec3 position = {2.2f, 1.6f, 2.6f};
	float yaw = 40.0f;      // поворот вокруг оси Y, градусы
	float pitch = -25.0f;   // поворот вокруг оси X (вверх/вниз), градусы
	float fov = 60.0f;      // угол обзора по вертикали, градусы
	float near_plane = 0.1f;
	float far_plane = 100.0f;
	float speed = 2.0f;     // скорость перемещения, единиц в секунду
} camera;

struct DirectionalLight {
	float azimuth = -50.0f;   // откуда светит источник: азимут, градусы
	float elevation = 55.0f;  // и высота над горизонтом, градусы
	Vec3 color = {1.0f, 0.95f, 0.85f};
	float intensity = 1.0f;
} light;

struct AmbientLight {
	Vec3 color = {0.55f, 0.65f, 1.0f};
	float intensity = 0.15f;
} ambient;

struct Material {
	Vec3 albedo = {0.85f, 0.35f, 0.25f};
	Vec3 specular = {1.0f, 1.0f, 1.0f};
	float shininess = 32.0f;
} material;

bool rotate_object = true;
float object_angle = 0.0f;

Uniforms uniforms;
double previous_time = -1.0;
float frame_time = 0.0f;

// Поворот камеры: сначала тангаж (вокруг X), затем рыскание (вокруг Y)
Mat4 cameraRotation() {
	return rotationY(radians(camera.yaw)) * rotationX(radians(camera.pitch));
}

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
			.offset = offsetof(Vertex, normal),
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
			ImGui::GetIO().Fonts->AddFontFromFileTTF(path, 17.0f);
			return;
		}
	}
}

bool createResources() {
	auto& context = graphics::internal::context;

	loadFont();

	// Геометрия: вершинный и индексный буферы
	Vertex vertices[vertex_count];
	uint16_t indices[index_count];
	buildHexahedron(vertices, indices);

	if (!graphics::createBuffer(sizeof(vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertex_buffer) ||
	    !graphics::createBuffer(sizeof(indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, index_buffer) ||
	    !graphics::createBuffer(sizeof(Uniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, uniform_buffer)) {
		return false;
	}

	graphics::writeBuffer(vertex_buffer, vertices, sizeof(vertices));
	graphics::writeBuffer(index_buffer, indices, sizeof(indices));

	// Один uniform-буфер; его читают и вершинный шейдер (матрицы),
	// и фрагментный (параметры камеры, света и материала)
	const VkDescriptorSetLayoutBinding layout_binding = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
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
		.range = sizeof(Uniforms),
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

void updateCamera(const ImGuiIO& io, float dt) {
	// Мышь (когда курсор не над окном интерфейса): ПКМ + перемещение — поворот,
	// колёсико — угол обзора
	if (!io.WantCaptureMouse) {
		if (ImGui::IsMouseDown(ImGuiMouseButton_Right)) {
			camera.yaw -= io.MouseDelta.x * 0.15f;
			camera.pitch -= io.MouseDelta.y * 0.15f;
		}
		camera.fov -= io.MouseWheel * 2.0f;
	}

	// Клавиатура: WASD — вперёд/назад/вбок вдоль направления взгляда, Q/E — вниз/вверх
	if (!io.WantCaptureKeyboard) {
		const Mat4 rotation = cameraRotation();
		const Vec3 forward = transformDirection(rotation, {0, 0, -1});
		const Vec3 right = transformDirection(rotation, {1, 0, 0});
		const Vec3 up = {0, 1, 0};

		Vec3 move = {0, 0, 0};
		if (ImGui::IsKeyDown(ImGuiKey_W)) move = move + forward;
		if (ImGui::IsKeyDown(ImGuiKey_S)) move = move - forward;
		if (ImGui::IsKeyDown(ImGuiKey_D)) move = move + right;
		if (ImGui::IsKeyDown(ImGuiKey_A)) move = move - right;
		if (ImGui::IsKeyDown(ImGuiKey_E)) move = move + up;
		if (ImGui::IsKeyDown(ImGuiKey_Q)) move = move - up;

		camera.position = camera.position + move * (camera.speed * dt);
	}

	if (camera.yaw > 180.0f) camera.yaw -= 360.0f;
	if (camera.yaw < -180.0f) camera.yaw += 360.0f;
	camera.pitch = std::clamp(camera.pitch, -89.0f, 89.0f);
	camera.fov = std::clamp(camera.fov, 20.0f, 120.0f);
}

void drawInterface(const ImGuiIO& io) {
	ImGui::SetNextWindowPos({12, 12}, ImGuiCond_FirstUseEver);
	ImGui::Begin("Лабораторная работа №2", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
	ImGui::Text("Вариант 12: правильный гексаэдр");
	ImGui::Text("Кадр: %.2f мс (%.0f FPS)", frame_time * 1000.0f, io.Framerate);
	ImGui::Checkbox("Вращать фигуру", &rotate_object);

	ImGui::PushItemWidth(200.0f);

	if (ImGui::CollapsingHeader("Камера", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Позиция", &camera.position.x, 0.05f, 0.0f, 0.0f, "%.2f");
		ImGui::SliderFloat("Рыскание (yaw)", &camera.yaw, -180.0f, 180.0f, "%.0f°");
		ImGui::SliderFloat("Тангаж (pitch)", &camera.pitch, -89.0f, 89.0f, "%.0f°");
		ImGui::SliderFloat("Угол обзора", &camera.fov, 20.0f, 120.0f, "%.0f°");
		ImGui::DragFloatRange2("Ближняя / дальняя", &camera.near_plane, &camera.far_plane,
		                       0.05f, 0.01f, 1000.0f, "%.2f", "%.1f",
		                       ImGuiSliderFlags_AlwaysClamp);
		ImGui::SliderFloat("Скорость", &camera.speed, 0.5f, 10.0f, "%.1f");
		if (ImGui::Button("Сбросить камеру")) {
			camera = Camera{};
		}
		ImGui::TextDisabled("WASD — движение, Q/E — вниз/вверх,");
		ImGui::TextDisabled("ПКМ + мышь — поворот, колёсико — угол обзора");
	}

	if (ImGui::CollapsingHeader("Направленный источник", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::SliderFloat("Азимут", &light.azimuth, -180.0f, 180.0f, "%.0f°");
		ImGui::SliderFloat("Высота", &light.elevation, -90.0f, 90.0f, "%.0f°");
		ImGui::ColorEdit3("Цвет##light", &light.color.x);
		ImGui::SliderFloat("Интенсивность##light", &light.intensity, 0.0f, 5.0f, "%.2f");
	}

	if (ImGui::CollapsingHeader("Рассеянный свет (ambient)", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::ColorEdit3("Цвет##ambient", &ambient.color.x);
		ImGui::SliderFloat("Интенсивность##ambient", &ambient.intensity, 0.0f, 1.0f, "%.2f");
	}

	if (ImGui::CollapsingHeader("Материал", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::ColorEdit3("Альбедо", &material.albedo.x);
		ImGui::ColorEdit3("Цвет блика", &material.specular.x);
		ImGui::SliderFloat("Коэф. блеска", &material.shininess, 1.0f, 512.0f, "%.0f",
		                   ImGuiSliderFlags_Logarithmic);
	}

	ImGui::PopItemWidth();
	ImGui::End();
}

} // namespace

bool initialize() {
	if (!createResources()) {
		// Освобождаем то, что успели создать, иначе VMA сообщит об утечке
		shutdown();
		return false;
	}
	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);

	// vkDestroy* допускают VK_NULL_HANDLE, поэтому функция безопасна
	// и после частично неудачной инициализации
	vkDestroyPipeline(context.device, pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, descriptor_set_layout, nullptr);
	pipeline = VK_NULL_HANDLE;
	pipeline_layout = VK_NULL_HANDLE;
	descriptor_pool = VK_NULL_HANDLE;
	descriptor_set_layout = VK_NULL_HANDLE;

	graphics::destroyBuffer(uniform_buffer);
	graphics::destroyBuffer(index_buffer);
	graphics::destroyBuffer(vertex_buffer);
}

void update(double time) {
	auto& context = graphics::internal::context;
	const ImGuiIO& io = ImGui::GetIO();

	if (previous_time >= 0.0) {
		// Ограничиваем шаг, чтобы после паузы (перетаскивание окна) камера не «прыгала»
		frame_time = std::min(float(time - previous_time), 0.1f);
	}
	previous_time = time;

	updateCamera(io, frame_time);

	if (rotate_object) {
		object_angle += frame_time * 0.5f;
	}

	// Матрица модели: поворот фигуры вокруг осей Y и X
	const Mat4 model = rotationY(object_angle) * rotationX(object_angle * 0.6f);

	// Матрица вида — обратная к матрице «модели» камеры C = T * R:
	// V = C^-1 = R^-1 * T^-1 = R^T * T(-position), так как R ортогональна
	const Mat4 view = transpose(cameraRotation()) * translation(-camera.position);

	const VkExtent2D extent = context.swapchain_extent;
	const float aspect = float(extent.width) / float(std::max(extent.height, 1u));
	const Mat4 projection = perspective(radians(camera.fov), aspect,
	                                    camera.near_plane, camera.far_plane);

	// Направление на источник по азимуту и высоте; лучи идут в обратную сторону
	const float az = radians(light.azimuth);
	const float el = radians(light.elevation);
	const Vec3 to_light = {std::cos(el) * std::sin(az), std::sin(el), std::cos(el) * std::cos(az)};

	uniforms.model = model;
	uniforms.view_projection = projection * view;
	uniforms.camera_position = camera.position;
	uniforms.light_direction = -to_light;
	uniforms.light_color = srgbToLinear(light.color) * light.intensity;
	uniforms.ambient_light = srgbToLinear(ambient.color) * ambient.intensity;
	uniforms.albedo = srgbToLinear(material.albedo);
	uniforms.specular = srgbToLinear(material.specular);
	uniforms.shininess = material.shininess;

	drawInterface(io);
}

void render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;
	const VkCommandBuffer cmd = fd.command_buffer;

	if (cmd == VK_NULL_HANDLE) {
		return;
	}

	// prepare() уже дождался завершения предыдущего кадра (fence),
	// поэтому GPU не читает uniform-буфер и его можно безопасно перезаписать
	graphics::writeBuffer(uniform_buffer, &uniforms, sizeof(uniforms));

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
