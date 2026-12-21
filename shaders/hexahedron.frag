#version 450

// Раскладки std140 должны совпадать со структурами SceneUniforms и ModelUniforms
// в application.cpp
layout(std140, set = 0, binding = 0) uniform SceneUniforms {
	mat4 view_projection;
	vec3 camera_position;  // позиция камеры в мировых координатах
	vec3 light_direction;  // направление лучей направленного источника
	vec3 light_color;      // I: цвет источника, умноженный на интенсивность
	vec3 ambient_light;    // рассеянный свет: цвет, умноженный на интенсивность
} scene;

layout(std140, set = 0, binding = 1) uniform ModelUniforms {
	mat4 transform;
	vec3 specular;         // K_s: цвет блика
	float shininess;       // alpha: коэффициент блеска
} model;

// Кортеж изображение-сэмплер: текстура альбедо и параметры её чтения
layout(set = 0, binding = 2) uniform sampler2D albedo_texture;

layout(location = 0) in vec3 in_world_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

layout(location = 0) out vec4 out_color;

void main() {
	// Альбедо K_d теперь не сплошной цвет, а тексель из текстуры по координатам (u, v).
	// Текстура в формате SRGB, поэтому GPU уже вернул цвет в линейном пространстве
	vec3 albedo = texture(albedo_texture, in_uv).rgb;

	// После интерполяции длина нормали может стать меньше 1 — нормируем заново
	vec3 n = normalize(in_normal);                                    // нормаль
	vec3 l = normalize(-scene.light_direction);                       // на источник
	vec3 v = normalize(scene.camera_position - in_world_position);    // на камеру
	vec3 h = normalize(l + v);                                        // половинчатый вектор

	float cos_theta = max(dot(n, l), 0.0);
	float cos_phi = max(dot(n, h), 0.0);
	// Блик возможен только на стороне, освещённой источником
	float highlight = cos_theta > 0.0 ? pow(cos_phi, model.shininess) : 0.0;

	// Модель Блинна-Фонга: C = I * (K_d * cos(theta) + K_s * cos(phi)^alpha) + ambient
	vec3 ambient = scene.ambient_light * albedo;
	vec3 diffuse = scene.light_color * albedo * cos_theta;
	vec3 specular = scene.light_color * model.specular * highlight;

	out_color = vec4(ambient + diffuse + specular, 1.0);
}
