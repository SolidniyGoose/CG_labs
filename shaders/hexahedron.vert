#version 450

// Раскладки std140 должны совпадать со структурами SceneUniforms и ModelUniforms
// в application.cpp

// Общие для всей сцены данные: одинаковы для всех объектов кадра
layout(std140, set = 0, binding = 0) uniform SceneUniforms {
	mat4 view_projection;    // P * V камеры
	mat4 shadow_projection;  // то же для солнца: ортографическая проекция * LookAt
	vec3 camera_position;
	vec3 light_direction;
	vec3 light_color;
	vec3 ambient_light;
} scene;

// Свойства текущего объекта: элемент массива в динамическом uniform-буфере,
// какой именно — задаёт сдвиг в vkCmdBindDescriptorSets
layout(std140, set = 0, binding = 1) uniform ModelUniforms {
	mat4 transform;        // матрица модели: локальные координаты -> мировые
	vec3 specular;
	float shininess;
} model;

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

layout(location = 0) out vec3 out_world_position;
layout(location = 1) out vec3 out_normal;
layout(location = 2) out vec2 out_uv;
layout(location = 3) out vec4 out_shadow_position;

void main() {
	vec4 world_position = model.transform * vec4(in_position, 1.0);
	gl_Position = scene.view_projection * world_position;

	// Та же точка глазами солнца: где она на карте теней и на какой глубине
	out_shadow_position = scene.shadow_projection * world_position;

	out_world_position = world_position.xyz;
	// Нормали преобразуются обратной транспонированной матрицей, чтобы
	// оставаться перпендикулярными поверхности даже при неравномерном масштабе
	out_normal = transpose(inverse(mat3(model.transform))) * in_normal;
	// Текстурные координаты просто передаются дальше: растеризатор
	// интерполирует их для каждого пикселя треугольника
	out_uv = in_uv;
}
