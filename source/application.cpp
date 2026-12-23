#include "application.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <imgui.h>

#include "graphics.hpp"
#include "linalg.hpp"

namespace application {

namespace {

using namespace linalg;

struct Vertex {
	Vec3 position;
	Vec3 normal;
	Vec2 uv;  // текстурные координаты: точка (u, v) на изображении
};

// Раскладка std140 (такие же блоки объявлены в шейдерах). В std140 vec3
// выравнивается по 16 байт, но занимает только 12, поэтому после каждого vec3
// должен идти либо float, либо 4 незначащих байта выравнивания.

// Данные, общие для всей сцены (обычный uniform-буфер, binding = 0)
struct SceneUniforms {
	Mat4 view_projection;    // смещение 0: проекция и вид камеры
	Mat4 shadow_projection;  // 64: проекция и вид солнца
	Vec3 camera_position;    // 128
	float padding0;
	Vec3 light_direction;    // 144
	float padding1;
	Vec3 light_color;        // 160
	float padding2;
	Vec3 ambient_light;      // 176
	float padding3;
};

static_assert(offsetof(SceneUniforms, shadow_projection) == 64);
static_assert(offsetof(SceneUniforms, camera_position) == 128);
static_assert(offsetof(SceneUniforms, light_direction) == 144);
static_assert(offsetof(SceneUniforms, ambient_light) == 176);
static_assert(sizeof(SceneUniforms) == 192);

// Данные прохода карты теней: привязываются на место SceneUniforms (binding = 0)
struct ShadowUniforms {
	Mat4 shadow_projection;
};

// Свойства одного объекта: элемент массива в динамическом uniform-буфере (binding = 1)
struct ModelUniforms {
	Mat4 transform;   // смещение 0: матрица модели
	Vec3 specular;    // 64: цвет блика
	float shininess;  // 76: float помещается в хвост предыдущего vec3
};

static_assert(offsetof(ModelUniforms, specular) == 64);
static_assert(offsetof(ModelUniforms, shininess) == 76);
static_assert(sizeof(ModelUniforms) == 80);

// Динамический буфер хранит свойства пола (элемент 0) и кубов (элементы 1, 2, ...)
constexpr uint32_t max_objects = 16;
constexpr uint32_t max_models = max_objects + 1;

constexpr const char* object_texture_path = "textures/crate.png";
constexpr const char* floor_texture_path = "textures/tiles.png";

// Сторона квадратной карты теней в текселях: чем больше, тем чётче край тени
constexpr uint32_t shadow_map_size = 4096;
// На сколько солнце отодвинуто от камеры. Объём проекции вдвое длиннее, чтобы
// объекты по обе стороны от камеры попали между ближней и дальней плоскостями
constexpr float shadow_light_distance = 40.0f;

constexpr float edge_length = 1.0f;

// Правильный гексаэдр: 8 вершин (±a, ±a, ±a), 12 рёбер, 6 квадратных граней.
// У каждой грани своя нормаль и свои текстурные координаты, поэтому угловая вершина
// хранится трижды (по разу для каждой грани): 6 * 4 = 24 вершины и 12 треугольников.
constexpr uint32_t face_count = 6;
constexpr uint32_t cube_vertex_count = face_count * 4;
constexpr uint32_t cube_index_count = face_count * 6;

// Пол — горизонтальный квадрат, на который падают тени
constexpr uint32_t floor_vertex_count = 4;
constexpr uint32_t floor_index_count = 6;
constexpr float floor_level = -1.0f;
constexpr float floor_size = 16.0f;
constexpr float floor_texture_size = 2.0f;  // столько единиц занимает одна копия картинки

// Обе фигуры лежат друг за другом в общих вершинном и индексном буферах
struct Mesh {
	uint32_t index_count;
	uint32_t first_index;   // откуда в индексном буфере начинаются индексы фигуры
	int32_t vertex_offset;  // сколько вершин других фигур лежит перед её вершинами
};

constexpr Mesh cube_mesh = {cube_index_count, 0, 0};
constexpr Mesh floor_mesh = {floor_index_count, cube_index_count, int32_t(cube_vertex_count)};

// Для каждой грани: нормаль n и направление «вверх» на грани (куда смотрит верх картинки)
struct Face {
	Vec3 normal;
	Vec3 up;
};

constexpr Face faces[face_count] = {
	{{ 1, 0, 0}, {0, 1, 0}}, {{-1, 0, 0}, {0, 1, 0}},
	{{ 0, 1, 0}, {0, 0, -1}}, {{ 0, -1, 0}, {0, 0, 1}},
	{{ 0, 0, 1}, {0, 1, 0}}, {{ 0, 0, -1}, {0, 1, 0}},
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
	// Углы квадрата в координатах грани (вправо, вверх), обход против часовой стрелки
	constexpr float corners[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};

	for (uint32_t f = 0; f < face_count; ++f) {
		const Vec3 n = faces[f].normal;
		const Vec3 up = faces[f].up;
		// «Вправо» выбирается так, чтобы right x up = n: если смотреть на грань снаружи,
		// right направлен вправо, up — вверх, и обход углов идёт против часовой стрелки,
		// поэтому треугольники лицевые, а картинка не отзеркалена
		const Vec3 right = cross(up, n);

		for (uint32_t i = 0; i < 4; ++i) {
			const float s = corners[i][0];
			const float t = corners[i][1];
			vertices[f * 4 + i] = {
				.position = (n + right * s + up * t) * a,
				// Процедурная нормаль: у всех вершин грани это нормаль самой грани
				.normal = n,
				// В текстурном пространстве (0, 0) — левый верхний угол картинки,
				// u растёт вправо, v — вниз. Поэтому u = (s + 1) / 2, а v = (1 - t) / 2:
				// верх грани (t = 1) получает верх картинки (v = 0)
				.uv = {(s + 1.0f) * 0.5f, (1.0f - t) * 0.5f},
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

void buildFloor(Vertex* vertices, uint16_t* indices) {
	const float a = floor_size * 0.5f;
	// Координаты больше 1: картинка повторяется плиткой (режим адресации REPEAT)
	const float uv = floor_size / floor_texture_size;

	// Обход против часовой стрелки, если смотреть сверху
	vertices[0] = {.position = {-a, 0, a}, .normal = {0, 1, 0}, .uv = {0, uv}};
	vertices[1] = {.position = {a, 0, a}, .normal = {0, 1, 0}, .uv = {uv, uv}};
	vertices[2] = {.position = {a, 0, -a}, .normal = {0, 1, 0}, .uv = {uv, 0}};
	vertices[3] = {.position = {-a, 0, -a}, .normal = {0, 1, 0}, .uv = {0, 0}};

	const uint16_t floor_indices[floor_index_count] = {0, 1, 2, 0, 2, 3};
	std::copy(std::begin(floor_indices), std::end(floor_indices), indices);
}

// ---- Объекты Vulkan ----

graphics::Buffer vertex_buffer;   // в VRAM
graphics::Buffer index_buffer;    // в VRAM
graphics::Buffer scene_buffer;    // uniform-буфер с данными сцены
graphics::Buffer shadow_buffer;   // uniform-буфер с матрицей проекции теней
graphics::Buffer model_buffer;    // динамический uniform-буфер: массив ModelUniforms
VkDeviceSize model_uniforms_stride = 0;  // сдвиг между элементами массива с учётом выравнивания

graphics::Texture object_texture;
graphics::Texture floor_texture;
VkSampler samplers[2];  // [0] — ближайший сосед, [1] — билинейная фильтрация

graphics::Texture shadow_map;  // глубина сцены с точки зрения солнца
VkFormat shadow_map_format = VK_FORMAT_UNDEFINED;
VkSampler shadow_sampler;      // сэмплер со сравнением глубины

// Описание у всех наборов одно, отличаются только привязанные ресурсы
VkDescriptorSetLayout descriptor_set_layout;
VkDescriptorPool descriptor_pool;
VkDescriptorSet object_descriptor_set;  // основной проход, текстура ящика
VkDescriptorSet floor_descriptor_set;   // основной проход, текстура пола
VkDescriptorSet shadow_descriptor_set;  // проход карты теней: вместо сцены матрица солнца

VkPipelineLayout pipeline_layout;
VkPipeline pipeline;
VkPipeline shadow_pipeline;

// ---- Состояние сцены (всё редактируется в интерфейсе) ----

struct Camera {
	Vec3 position = {-1.1f, 1.5f, 4.6f};
	float yaw = 0.0f;       // поворот вокруг оси Y, градусы
	float pitch = -22.0f;   // поворот вокруг оси X (вверх/вниз), градусы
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
	float intensity = 0.2f;
} ambient;

struct ShadowSettings {
	bool enabled = true;
	float area = 20.0f;           // сторона квадрата, который накрывает карта теней
	float bias_constant = 100.0f; // постоянное смещение глубины (в единицах точности формата)
	float bias_slope = 1.75f;     // смещение, растущее с наклоном поверхности к лучам
	int cull_front = 0;           // 1 — в карту теней рисуются задние грани вместо передних
} shadows;

// Объект сцены: гексаэдр со своим положением, размером, вращением и бликом.
// Альбедо у всех объектов общее — это текстура
struct SceneObject {
	Vec3 position;
	float scale;
	float spin_speed;  // скорость вращения, радиан в секунду
	float angle;       // текущий угол поворота, радианы
	float tilt;        // доля вращения вокруг X: 0 — куб стоит ровно и крутится на месте
	Vec3 specular;     // цвет блика
	float shininess;   // коэффициент блеска
};

std::vector<SceneObject> objects = {
	// Первый куб вращается в воздухе, два других стоят на полу
	{{0.0f, 0.3f, 0.0f}, 1.0f, 0.5f, 0.6f, 0.6f, {0.35f, 0.35f, 0.35f}, 16.0f},
	{{-1.9f, floor_level + 0.35f, 0.6f}, 0.7f, 0.0f, 0.5f, 0.0f, {0.35f, 0.35f, 0.35f}, 16.0f},
	{{1.9f, floor_level + 0.4f, -0.5f}, 0.8f, 0.3f, 1.1f, 0.0f, {0.8f, 0.8f, 0.8f}, 64.0f},
};
int selected_object = 0;

bool rotate_objects = true;
int sampler_index = 1;          // какой сэмплер выбран в интерфейсе
int bound_sampler_index = 1;    // какой сэмплер сейчас записан в набор дескрипторов

SceneUniforms scene_uniforms;
ShadowUniforms shadow_uniforms;
ModelUniforms model_uniforms[max_models];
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
		{
			.location = 2,
			.binding = 0,
			.format = VK_FORMAT_R32G32_SFLOAT,  // два float: u и v
			.offset = offsetof(Vertex, uv),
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

// Конвейер карты теней: только вершинный шейдер, рисует глубину в текстуру
// через динамический рендеринг — без VkRenderPass и VkFramebuffer
bool createShadowPipeline() {
	auto& context = graphics::internal::context;

	VkShaderModule vertex_shader = graphics::loadShaderModule("shaders/shadowmapping.vert.spv");
	if (vertex_shader == VK_NULL_HANDLE) {
		return false;
	}

	// Фрагментной стадии нет: цвет не нужен, а глубину GPU запишет без шейдера
	const VkPipelineShaderStageCreateInfo stage = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		.stage = VK_SHADER_STAGE_VERTEX_BIT,
		.module = vertex_shader,
		.pName = "main",
	};

	// Буфер вершин тот же, но из каждой вершины нужна только позиция
	const VkVertexInputBindingDescription binding = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};

	const VkVertexInputAttributeDescription attribute = {
		.location = 0,
		.binding = 0,
		.format = VK_FORMAT_R32G32B32_SFLOAT,
		.offset = offsetof(Vertex, position),
	};

	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = 1,
		.pVertexAttributeDescriptions = &attribute,
	};

	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};

	const VkPipelineViewportStateCreateInfo viewport = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};

	const VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_BACK_BIT,  // настоящее значение задаётся динамически
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.depthBiasEnable = VK_TRUE,  // смещение глубины при записи; величина — динамическая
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
		.depthCompareOp = VK_COMPARE_OP_LESS,  // остаётся ближайшая к солнцу поверхность
	};

	// Цветных изображений нет, поэтому и смешивать нечего
	const VkPipelineColorBlendStateCreateInfo color_blend = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
	};

	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
		VK_DYNAMIC_STATE_DEPTH_BIAS,  // меняется ползунками в интерфейсе
		VK_DYNAMIC_STATE_CULL_MODE,
	};

	const VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = sizeof(dynamic_states) / sizeof(dynamic_states[0]),
		.pDynamicStates = dynamic_states,
	};

	// Вместо VkRenderPass конвейеру сообщаются форматы изображений, в которые он рисует
	const VkPipelineRenderingCreateInfo rendering_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
		.depthAttachmentFormat = shadow_map_format,
	};

	const VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.pNext = &rendering_info,
		.stageCount = 1,
		.pStages = &stage,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisample,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blend,
		.pDynamicState = &dynamic_state,
		.layout = pipeline_layout,
	};

	const VkResult result = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1,
	                                                  &pipeline_info, nullptr, &shadow_pipeline);
	vkDestroyShaderModule(context.device, vertex_shader, nullptr);

	if (result != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan shadow map pipeline\n";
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

bool createSamplers() {
	auto& context = graphics::internal::context;

	// Сэмплер задаёт, как читать текстуру: фильтрацию и режим адресации
	const VkFilter filters[2] = {VK_FILTER_NEAREST, VK_FILTER_LINEAR};
	for (int i = 0; i < 2; ++i) {
		const VkSamplerCreateInfo sampler_info = {
			.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
			.magFilter = filters[i],  // когда тексель крупнее пикселя (увеличение)
			.minFilter = filters[i],  // когда тексель мельче пикселя (уменьшение)
			.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,  // мип-уровень один, смешивать нечего
			// Режим адресации, если координаты выйдут за [0, 1]: повторять картинку
			.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
			.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
			.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
			.maxLod = 0.0f,
		};

		if (vkCreateSampler(context.device, &sampler_info, nullptr, &samplers[i]) != VK_SUCCESS) {
			std::cerr << "Failed to create Vulkan sampler\n";
			return false;
		}
	}

	// Сэмплер карты теней не возвращает глубину, а сравнивает с ней глубину точки:
	// точка < карта ? 1 : 0. С линейной фильтрацией GPU сравнивает точку с четырьмя
	// соседними текселями и смешивает результаты, поэтому край тени чуть сглажен
	const VkSamplerCreateInfo shadow_sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		// За краем карты — белый цвет рамки, то есть глубина 1 (максимальная):
		// любая точка ближе неё, поэтому всё, что карта не накрыла, освещено
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.compareEnable = VK_TRUE,
		.compareOp = VK_COMPARE_OP_LESS,
		.maxLod = 0.0f,
		.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
	};

	if (vkCreateSampler(context.device, &shadow_sampler_info, nullptr, &shadow_sampler) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan shadow map sampler\n";
		return false;
	}

	return true;
}

// Записывает в набор дескрипторов буферы: binding = 0 — данные прохода (сцена или
// матрица солнца), binding = 1 — динамический буфер со свойствами объектов
void writeBufferDescriptors(VkDescriptorSet set, const graphics::Buffer& pass_buffer,
                            VkDeviceSize pass_size) {
	const VkDescriptorBufferInfo pass_info = {
		.buffer = pass_buffer.buffer,
		.offset = 0,
		.range = pass_size,
	};

	// Для динамического буфера дескриптор описывает «окно» размером с один элемент;
	// где именно это окно в буфере, задаёт динамический сдвиг при привязке набора
	const VkDescriptorBufferInfo model_info = {
		.buffer = model_buffer.buffer,
		.offset = 0,
		.range = sizeof(ModelUniforms),
	};

	const VkWriteDescriptorSet writes[] = {
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = set,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.pBufferInfo = &pass_info,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = set,
			.dstBinding = 1,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.pBufferInfo = &model_info,
		},
	};

	vkUpdateDescriptorSets(graphics::internal::context.device,
	                       sizeof(writes) / sizeof(writes[0]), writes, 0, nullptr);
}

// Записывает в набор дескрипторов кортеж изображение-сэмплер
void writeImageDescriptor(VkDescriptorSet set, uint32_t binding, VkSampler sampler, VkImageView view) {
	const VkDescriptorImageInfo image_info = {
		.sampler = sampler,
		.imageView = view,
		// Состояние, в котором изображение будет при чтении из шейдера
		.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	};

	const VkWriteDescriptorSet write = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = set,
		.dstBinding = binding,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		.pImageInfo = &image_info,
	};

	vkUpdateDescriptorSets(graphics::internal::context.device, 1, &write, 0, nullptr);
}

// Текстуры альбедо обоих материалов с выбранным сэмплером (binding = 2)
void writeAlbedoDescriptors(int sampler) {
	writeImageDescriptor(object_descriptor_set, 2, samplers[sampler], object_texture.view);
	writeImageDescriptor(floor_descriptor_set, 2, samplers[sampler], floor_texture.view);
	bound_sampler_index = sampler;
}

bool createResources() {
	auto& context = graphics::internal::context;

	loadFont();

	// ---- Геометрия и текстура: загрузка в VRAM через staging-буфер ----

	Vertex vertices[cube_vertex_count + floor_vertex_count];
	uint16_t indices[cube_index_count + floor_index_count];
	buildHexahedron(vertices, indices);
	buildFloor(vertices + floor_mesh.vertex_offset, indices + floor_mesh.first_index);

	graphics::Upload upload;
	const bool uploaded =
		graphics::beginUpload(32 * 1024 * 1024, upload) &&
		graphics::uploadBuffer(upload, vertices, sizeof(vertices),
		                       VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertex_buffer) &&
		graphics::uploadBuffer(upload, indices, sizeof(indices),
		                       VK_BUFFER_USAGE_INDEX_BUFFER_BIT, index_buffer) &&
		graphics::uploadTexture(upload, object_texture_path, object_texture) &&
		graphics::uploadTexture(upload, floor_texture_path, floor_texture) &&
		graphics::submitUpload(upload);
	// Staging-буфер нужен только на время копирования
	graphics::destroyUpload(upload);
	if (!uploaded || !createSamplers()) {
		return false;
	}

	// ---- Карта теней: текстура глубины, в которую рисуем и из которой читаем ----

	shadow_map_format = graphics::selectSampledDepthFormat();
	if (shadow_map_format == VK_FORMAT_UNDEFINED) {
		std::cerr << "No depth format that can be both rendered to and sampled\n";
		return false;
	}
	if (!graphics::createDepthTexture(shadow_map_size, shadow_map_format, shadow_map)) {
		return false;
	}

	// ---- Uniform-буферы ----

	// Элементы динамического uniform-буфера должны начинаться со сдвигов, кратных
	// minUniformBufferOffsetAlignment (его диктует драйвер, обычно 64 или 256 байт).
	// Поэтому сдвиг между элементами — размер структуры, округлённый вверх до кратного
	const VkDeviceSize alignment = [&] {
		VkPhysicalDeviceProperties properties{};
		vkGetPhysicalDeviceProperties(context.physical_device, &properties);
		return properties.limits.minUniformBufferOffsetAlignment;
	}();
	model_uniforms_stride = (sizeof(ModelUniforms) + alignment - 1) & ~(alignment - 1);

	if (!graphics::createBuffer(sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, scene_buffer) ||
	    !graphics::createBuffer(sizeof(ShadowUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, shadow_buffer) ||
	    !graphics::createBuffer(model_uniforms_stride * max_models, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
	                            model_buffer)) {
		return false;
	}

	// ---- Наборы дескрипторов: описание общее, наборов три ----

	const VkDescriptorSetLayoutBinding layout_bindings[] = {
		{   // Данные прохода: сцена, а при рисовании карты теней — матрица солнца
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{   // Свойства объекта: динамический буфер, сдвиг задаётся при привязке набора
			.binding = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{   // Текстура альбедо, читается во фрагментном шейдере
			.binding = 2,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{   // Карта теней со сравнивающим сэмплером
			.binding = 3,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
	};

	const VkDescriptorSetLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = sizeof(layout_bindings) / sizeof(layout_bindings[0]),
		.pBindings = layout_bindings,
	};

	if (vkCreateDescriptorSetLayout(context.device, &layout_info, nullptr,
	                                &descriptor_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan descriptor set layout\n";
		return false;
	}

	// Запас дескрипторов в пуле — на все наборы сразу
	constexpr uint32_t set_count = 3;
	const VkDescriptorPoolSize pool_sizes[] = {
		{.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = set_count},
		{.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .descriptorCount = set_count},
		{.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = set_count * 2},
	};

	const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = set_count,
		.poolSizeCount = sizeof(pool_sizes) / sizeof(pool_sizes[0]),
		.pPoolSizes = pool_sizes,
	};

	if (vkCreateDescriptorPool(context.device, &pool_info, nullptr, &descriptor_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan descriptor pool\n";
		return false;
	}

	const VkDescriptorSetLayout set_layouts[set_count] = {
		descriptor_set_layout, descriptor_set_layout, descriptor_set_layout,
	};
	VkDescriptorSet sets[set_count];

	const VkDescriptorSetAllocateInfo set_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = set_count,
		.pSetLayouts = set_layouts,
	};

	if (vkAllocateDescriptorSets(context.device, &set_info, sets) != VK_SUCCESS) {
		std::cerr << "Failed to allocate Vulkan descriptor sets\n";
		return false;
	}

	object_descriptor_set = sets[0];
	floor_descriptor_set = sets[1];
	shadow_descriptor_set = sets[2];

	writeBufferDescriptors(object_descriptor_set, scene_buffer, sizeof(SceneUniforms));
	writeBufferDescriptors(floor_descriptor_set, scene_buffer, sizeof(SceneUniforms));
	writeAlbedoDescriptors(sampler_index);
	writeImageDescriptor(object_descriptor_set, 3, shadow_sampler, shadow_map.view);
	writeImageDescriptor(floor_descriptor_set, 3, shadow_sampler, shadow_map.view);

	// Набору прохода теней изображения не нужны: его вершинный шейдер их не читает
	writeBufferDescriptors(shadow_descriptor_set, shadow_buffer, sizeof(ShadowUniforms));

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

	return createPipeline() && createShadowPipeline();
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
	ImGui::Begin("Лабораторная работа №4", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
	ImGui::Text("Вариант 12: правильный гексаэдр");
	ImGui::Text("Кадр: %.2f мс (%.0f FPS)", frame_time * 1000.0f, io.Framerate);
	ImGui::Checkbox("Вращать фигуры", &rotate_objects);

	ImGui::PushItemWidth(200.0f);

	if (ImGui::CollapsingHeader("Камера")) {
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

	if (ImGui::CollapsingHeader("Направленный источник")) {
		ImGui::SliderFloat("Азимут", &light.azimuth, -180.0f, 180.0f, "%.0f°");
		// Солнце всегда над горизонтом: пол односторонний и свет снизу не заслоняет
		ImGui::SliderFloat("Высота", &light.elevation, 1.0f, 90.0f, "%.0f°",
		                   ImGuiSliderFlags_AlwaysClamp);
		ImGui::ColorEdit3("Цвет##light", &light.color.x);
		ImGui::SliderFloat("Интенсивность##light", &light.intensity, 0.0f, 5.0f, "%.2f");
	}

	if (ImGui::CollapsingHeader("Рассеянный свет (ambient)")) {
		ImGui::ColorEdit3("Цвет##ambient", &ambient.color.x);
		ImGui::SliderFloat("Интенсивность##ambient", &ambient.intensity, 0.0f, 1.0f, "%.2f");
	}

	if (ImGui::CollapsingHeader("Тени", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::Checkbox("Отбрасывать тени", &shadows.enabled);
		ImGui::SliderFloat("Охват проекции", &shadows.area, 2.0f, 200.0f, "%.1f",
		                   ImGuiSliderFlags_Logarithmic);
		ImGui::Text("Площадь %.0f кв. ед., тексель %.4f ед.", shadows.area * shadows.area,
		            shadows.area / float(shadow_map_size));
		// Единица постоянного сдвига для D32_SFLOAT очень мала (около 6e-8 глубины),
		// поэтому диапазон широкий, а шкала логарифмическая
		ImGui::SliderFloat("Сдвиг глубины: пост.", &shadows.bias_constant, 0.0f, 500000.0f, "%.0f",
		                   ImGuiSliderFlags_Logarithmic);
		ImGui::SliderFloat("Сдвиг глубины: наклон", &shadows.bias_slope, 0.0f, 50.0f, "%.2f",
		                   ImGuiSliderFlags_Logarithmic);
		ImGui::Text("Отсекать грани:");
		ImGui::SameLine();
		ImGui::RadioButton("задние", &shadows.cull_front, 0);
		ImGui::SameLine();
		ImGui::RadioButton("передние", &shadows.cull_front, 1);
	}

	if (ImGui::CollapsingHeader("Текстура")) {
		ImGui::Text("Кубы: %s, пол: %s", object_texture_path, floor_texture_path);
		ImGui::Text("Фильтрация:");
		ImGui::SameLine();
		ImGui::RadioButton("ближайший сосед", &sampler_index, 0);
		ImGui::SameLine();
		ImGui::RadioButton("билинейная", &sampler_index, 1);
	}

	if (ImGui::CollapsingHeader("Объекты")) {
		ImGui::Text("Объектов: %zu из %u, шаг в буфере: %llu байт", objects.size(), max_objects,
		            static_cast<unsigned long long>(model_uniforms_stride));

		if (ImGui::BeginCombo("Объект", ("Куб " + std::to_string(selected_object + 1)).c_str())) {
			for (int i = 0; i < int(objects.size()); ++i) {
				const std::string label = "Куб " + std::to_string(i + 1);
				if (ImGui::Selectable(label.c_str(), i == selected_object)) {
					selected_object = i;
				}
			}
			ImGui::EndCombo();
		}

		SceneObject& object = objects[selected_object];
		ImGui::DragFloat3("Позиция##object", &object.position.x, 0.05f, 0.0f, 0.0f, "%.2f");
		ImGui::SliderFloat("Масштаб", &object.scale, 0.1f, 3.0f, "%.2f");
		ImGui::SliderFloat("Скорость вращения", &object.spin_speed, -3.0f, 3.0f, "%.2f рад/с");
		ImGui::ColorEdit3("Цвет блика", &object.specular.x);
		ImGui::SliderFloat("Коэф. блеска", &object.shininess, 1.0f, 512.0f, "%.0f",
		                   ImGuiSliderFlags_Logarithmic);

		ImGui::BeginDisabled(objects.size() >= max_objects);
		if (ImGui::Button("Добавить куб")) {
			// Копия выбранного куба, сдвинутая назад
			SceneObject copy = object;
			copy.position.z -= 1.5f;
			objects.push_back(copy);
			selected_object = int(objects.size()) - 1;
		}
		ImGui::EndDisabled();
		ImGui::SameLine();
		ImGui::BeginDisabled(objects.size() <= 1);
		if (ImGui::Button("Удалить выбранный")) {
			objects.erase(objects.begin() + selected_object);
			selected_object = std::min(selected_object, int(objects.size()) - 1);
		}
		ImGui::EndDisabled();
	}

	ImGui::PopItemWidth();
	ImGui::End();
}

// Рисует фигуру со свойствами из элемента model_index динамического буфера
void drawModel(VkCommandBuffer cmd, VkDescriptorSet set, const Mesh& mesh, size_t model_index) {
	const uint32_t dynamic_offset = uint32_t(model_index * model_uniforms_stride);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
	                        0, 1, &set, 1, &dynamic_offset);
	vkCmdDrawIndexed(cmd, mesh.index_count, 1, mesh.first_index, mesh.vertex_offset, 0);
}

// Рисует всю сцену текущим конвейером. Вызывается дважды за кадр: для карты теней
// и для основного изображения — отличаются только конвейер и наборы дескрипторов
void drawScene(VkCommandBuffer cmd, VkDescriptorSet floor_set, VkDescriptorSet object_set) {
	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer.buffer, &offset);
	vkCmdBindIndexBuffer(cmd, index_buffer.buffer, 0, VK_INDEX_TYPE_UINT16);

	drawModel(cmd, floor_set, floor_mesh, 0);
	for (size_t i = 0; i < objects.size(); ++i) {
		drawModel(cmd, object_set, cube_mesh, i + 1);
	}
}

// Проход карты теней: глубина сцены с точки зрения солнца
void renderShadowMap(VkCommandBuffer cmd) {
	constexpr VkPipelineStageFlags depth_stages = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
	                                              VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;

	// VkRenderPass здесь нет, поэтому состояния изображения переключаем сами.
	// Старое содержимое не нужно (UNDEFINED), дальше в карту пишется глубина
	graphics::transitionImage(cmd, shadow_map.image, VK_IMAGE_ASPECT_DEPTH_BIT,
	                          VK_IMAGE_LAYOUT_UNDEFINED,
	                          VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
	                          depth_stages, 0,
	                          depth_stages, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
	                                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

	const VkExtent2D extent = {shadow_map_size, shadow_map_size};

	// Вместо VkFramebuffer изображение указывается прямо в команде
	const VkRenderingAttachmentInfo depth_attachment = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = shadow_map.view,
		.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,    // в начале всё «бесконечно далеко»
		.storeOp = VK_ATTACHMENT_STORE_OP_STORE,  // результат нужен основному проходу
		.clearValue = {.depthStencil = {1.0f, 0}},
	};

	const VkRenderingInfo rendering_info = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
		.renderArea = {.extent = extent},
		.layerCount = 1,
		.pDepthAttachment = &depth_attachment,
	};

	vkCmdBeginRendering(cmd, &rendering_info);

	const VkViewport viewport = {
		.width = float(shadow_map_size),
		.height = float(shadow_map_size),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	const VkRect2D scissor = {.extent = extent};

	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);
	vkCmdSetViewport(cmd, 0, 1, &viewport);
	vkCmdSetScissor(cmd, 0, 1, &scissor);
	// Смещение отодвигает записанную глубину от солнца, чтобы поверхность
	// не затеняла сама себя из-за погрешностей
	vkCmdSetDepthBias(cmd, shadows.bias_constant, 0.0f, shadows.bias_slope);
	vkCmdSetCullMode(cmd, shadows.cull_front ? VK_CULL_MODE_FRONT_BIT : VK_CULL_MODE_BACK_BIT);

	// Без теней карта остаётся очищенной: всё ближе «бесконечности», всё освещено
	if (shadows.enabled) {
		drawScene(cmd, shadow_descriptor_set, shadow_descriptor_set);
	}

	vkCmdEndRendering(cmd);

	// Дождаться записи глубины, и только потом фрагментный шейдер читает карту
	graphics::transitionImage(cmd, shadow_map.image, VK_IMAGE_ASPECT_DEPTH_BIT,
	                          VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
	                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	                          depth_stages, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
	                          VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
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
	vkDestroyPipeline(context.device, shadow_pipeline, nullptr);
	vkDestroyPipeline(context.device, pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, descriptor_set_layout, nullptr);
	shadow_pipeline = VK_NULL_HANDLE;
	pipeline = VK_NULL_HANDLE;
	pipeline_layout = VK_NULL_HANDLE;
	descriptor_pool = VK_NULL_HANDLE;
	descriptor_set_layout = VK_NULL_HANDLE;

	for (VkSampler& sampler : samplers) {
		vkDestroySampler(context.device, sampler, nullptr);
		sampler = VK_NULL_HANDLE;
	}
	vkDestroySampler(context.device, shadow_sampler, nullptr);
	shadow_sampler = VK_NULL_HANDLE;

	graphics::destroyTexture(shadow_map);
	graphics::destroyTexture(floor_texture);
	graphics::destroyTexture(object_texture);

	graphics::destroyBuffer(model_buffer);
	graphics::destroyBuffer(shadow_buffer);
	graphics::destroyBuffer(scene_buffer);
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
	// Интерфейс — до расчёта матриц: он может добавить или удалить объект
	drawInterface(io);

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

	// Матрица проекции теней: то же, что P * V камеры, но для солнца. LookAt ставит
	// наблюдателя в стороне солнца и направляет на камеру, поэтому накрытая картой
	// область «идёт» за камерой. Проекция ортографическая: лучи солнца параллельны
	const Vec3 sun_position = camera.position + to_light * shadow_light_distance;
	// Если солнце почти в зените, ось Y параллельна взгляду, и «верхом» служит ось Z
	const Vec3 sun_up = std::abs(to_light.y) > 0.999f ? Vec3{0, 0, 1} : Vec3{0, 1, 0};
	const Mat4 shadow_projection = orthographic(shadows.area, 0.0f, 2.0f * shadow_light_distance) *
	                               lookAt(sun_position, camera.position, sun_up);

	shadow_uniforms.shadow_projection = shadow_projection;

	scene_uniforms.view_projection = projection * view;
	scene_uniforms.shadow_projection = shadow_projection;
	scene_uniforms.camera_position = camera.position;
	scene_uniforms.light_direction = -to_light;
	scene_uniforms.light_color = srgbToLinear(light.color) * light.intensity;
	scene_uniforms.ambient_light = srgbToLinear(ambient.color) * ambient.intensity;

	// Свойства объектов — в свои элементы массива: сначала пол, за ним кубы
	model_uniforms[0].transform = translation({0.0f, floor_level, 0.0f});
	model_uniforms[0].specular = srgbToLinear({0.3f, 0.3f, 0.3f});
	model_uniforms[0].shininess = 32.0f;

	for (size_t i = 0; i < objects.size(); ++i) {
		SceneObject& object = objects[i];
		if (rotate_objects) {
			object.angle += frame_time * object.spin_speed;
		}

		// Матрица модели: масштаб, поворот вокруг осей X и Y, затем перенос на место
		ModelUniforms& uniforms = model_uniforms[i + 1];
		uniforms.transform = translation(object.position) *
		                     rotationY(object.angle) * rotationX(object.angle * object.tilt) *
		                     scaling(object.scale);
		uniforms.specular = srgbToLinear(object.specular);
		uniforms.shininess = object.shininess;
	}
}

void render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;
	const VkCommandBuffer cmd = fd.command_buffer;

	if (cmd == VK_NULL_HANDLE) {
		return;
	}

	// prepare() уже дождался завершения предыдущего кадра (fence), поэтому GPU
	// не читает ни uniform-буферы, ни набор дескрипторов, и их можно обновлять
	graphics::writeBuffer(scene_buffer, &scene_uniforms, sizeof(scene_uniforms));
	graphics::writeBuffer(shadow_buffer, &shadow_uniforms, sizeof(shadow_uniforms));
	for (size_t i = 0; i < objects.size() + 1; ++i) {
		// i-й элемент массива лежит со сдвигом i * stride, а не i * sizeof(ModelUniforms)
		graphics::writeBuffer(model_buffer, &model_uniforms[i], sizeof(ModelUniforms),
		                      i * model_uniforms_stride);
	}
	if (sampler_index != bound_sampler_index) {
		writeAlbedoDescriptors(sampler_index);
	}

	vkResetCommandBuffer(cmd, 0);

	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};

	vkBeginCommandBuffer(cmd, &begin_info);

	// Сначала карта теней, затем основной проход, который её читает
	renderShadowMap(cmd);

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

	drawScene(cmd, floor_descriptor_set, object_descriptor_set);

	vkCmdEndRenderPass(cmd);
	vkEndCommandBuffer(cmd);
}

} // namespace application
