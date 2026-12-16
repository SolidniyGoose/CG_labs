#version 450

// Раскладка std140 должна совпадать со структурой Uniforms в application.cpp
layout(std140, set = 0, binding = 0) uniform Uniforms {
	mat4 model;            // матрица модели: локальные координаты -> мировые
	mat4 view_projection;  // P * V
	vec3 camera_position;
	vec3 light_direction;
	vec3 light_color;
	vec3 ambient_light;
	vec3 albedo;
	vec3 specular;
	float shininess;
} u;

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;

layout(location = 0) out vec3 out_world_position;
layout(location = 1) out vec3 out_normal;

void main() {
	vec4 world_position = u.model * vec4(in_position, 1.0);
	gl_Position = u.view_projection * world_position;

	out_world_position = world_position.xyz;
	// Нормали преобразуются обратной транспонированной матрицей, чтобы
	// оставаться перпендикулярными поверхности даже при неравномерном масштабе
	out_normal = transpose(inverse(mat3(u.model))) * in_normal;
}
