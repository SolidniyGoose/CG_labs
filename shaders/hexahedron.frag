#version 450

// Раскладка std140 должна совпадать со структурой Uniforms в application.cpp
layout(std140, set = 0, binding = 0) uniform Uniforms {
	mat4 model;
	mat4 view_projection;
	vec3 camera_position;  // позиция камеры в мировых координатах
	vec3 light_direction;  // направление лучей направленного источника
	vec3 light_color;      // I: цвет источника, умноженный на интенсивность
	vec3 ambient_light;    // рассеянный свет: цвет, умноженный на интенсивность
	vec3 albedo;           // K_d: диффузный цвет материала
	vec3 specular;         // K_s: цвет блика
	float shininess;       // alpha: коэффициент блеска
} u;

layout(location = 0) in vec3 in_world_position;
layout(location = 1) in vec3 in_normal;

layout(location = 0) out vec4 out_color;

void main() {
	// После интерполяции длина нормали может стать меньше 1 — нормируем заново
	vec3 n = normalize(in_normal);                              // нормаль
	vec3 l = normalize(-u.light_direction);                     // на источник
	vec3 v = normalize(u.camera_position - in_world_position);  // на камеру
	vec3 h = normalize(l + v);                                  // половинчатый вектор

	float cos_theta = max(dot(n, l), 0.0);
	float cos_phi = max(dot(n, h), 0.0);
	// Блик возможен только на стороне, освещённой источником
	float highlight = cos_theta > 0.0 ? pow(cos_phi, u.shininess) : 0.0;

	// Модель Блинна-Фонга: C = I * (K_d * cos(theta) + K_s * cos(phi)^alpha) + ambient
	vec3 ambient = u.ambient_light * u.albedo;
	vec3 diffuse = u.light_color * u.albedo * cos_theta;
	vec3 specular = u.light_color * u.specular * highlight;

	out_color = vec4(ambient + diffuse + specular, 1.0);
}
