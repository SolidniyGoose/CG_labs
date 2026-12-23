#version 450

// Раскладки std140 должны совпадать со структурами SceneUniforms и ModelUniforms
// в application.cpp
layout(std140, set = 0, binding = 0) uniform SceneUniforms {
	mat4 view_projection;
	mat4 shadow_projection;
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

// Карта теней вместе со сравнивающим сэмплером. Чтение из sampler2DShadow возвращает
// не глубину, а результат сравнения с ней: 1 — точка освещена, 0 — в тени
layout(set = 0, binding = 3) uniform sampler2DShadow shadow_texture;

layout(location = 0) in vec3 in_world_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in vec4 in_shadow_position;

layout(location = 0) out vec4 out_color;

// Доля света солнца, которая доходит до точки: от 0 (тень) до 1 (свет)
float sampleShadow() {
	// Перспективное деление. У ортографической проекции w = 1, и оно ничего не меняет,
	// но с ним код верен и для перспективной
	vec3 p = in_shadow_position.xyz / in_shadow_position.w;

	// Точка дальше дальней плоскости: на карте о ней данных нет, считаем её освещённой
	if (p.z > 1.0) {
		return 1.0;
	}

	// После проекции x и y лежат в [-1, 1], а текстурные координаты — в [0, 1]
	vec2 uv = p.xy * 0.5 + 0.5;

	// Сэмплер сравнивает: глубина точки p.z < глубины, записанной солнцем?
	return texture(shadow_texture, vec3(uv, p.z));
}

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

	float shadow = sampleShadow();

	// Модель Блинна-Фонга: C = S * I * (K_d * cos(theta) + K_s * cos(phi)^alpha) + ambient.
	// Тень S убирает только прямой свет солнца, рассеянный остаётся
	vec3 ambient = scene.ambient_light * albedo;
	vec3 diffuse = scene.light_color * albedo * cos_theta;
	vec3 specular = scene.light_color * model.specular * highlight;

	out_color = vec4(ambient + shadow * (diffuse + specular), 1.0);
}
