#version 450

// Вершинный шейдер прохода карты теней: рисует сцену «глазами солнца».
// Фрагментного шейдера у этого конвейера нет: цвет не нужен, а глубину
// в текстуру GPU записывает сам.

// На месте данных сцены (binding = 0) здесь привязан другой uniform-буфер,
// в котором только матрица проекции теней
layout(std140, set = 0, binding = 0) uniform ShadowUniforms {
	mat4 shadow_projection;  // ортографическая проекция * LookAt солнца
} shadow;

// Тот же динамический буфер, что и в основном проходе; нужна только матрица модели
layout(std140, set = 0, binding = 1) uniform ModelUniforms {
	mat4 transform;
} model;

layout(location = 0) in vec3 in_position;

void main() {
	gl_Position = shadow.shadow_projection * model.transform * vec4(in_position, 1.0);
}
