#pragma once

// Минимальная линейная алгебра для лабораторной работы.
// Матрицы хранятся по столбцам (column-major), как mat4 в GLSL,
// поэтому их можно копировать в uniform-буфер без транспонирования.
//
// Соглашения:
//  - мировая система координат правая, ось Y смотрит вверх, камера смотрит вдоль -Z;
//  - в clip space Vulkan ось Y направлена вниз, а глубина лежит в [0, 1],
//    поэтому матрица проекции ниже переворачивает Y и отображает z в [0, 1].

#include <cmath>

namespace linalg {

constexpr float pi = 3.14159265358979323846f;

constexpr float radians(float degrees) { return degrees * (pi / 180.0f); }

struct Vec2 {
	float x, y;
};

struct Vec3 {
	float x, y, z;
};

struct Vec4 {
	float x, y, z, w;
};

constexpr Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
constexpr Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
constexpr Vec3 operator-(Vec3 a) { return {-a.x, -a.y, -a.z}; }
constexpr Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }

constexpr float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

constexpr Vec3 cross(Vec3 a, Vec3 b) {
	return {a.y * b.z - a.z * b.y,
	        a.z * b.x - a.x * b.z,
	        a.x * b.y - a.y * b.x};
}

inline Vec3 normalize(Vec3 v) { return v * (1.0f / std::sqrt(dot(v, v))); }

// columns[c] — c-й столбец матрицы
struct Mat4 {
	Vec4 columns[4];
};

constexpr Mat4 operator*(const Mat4& a, const Mat4& b) {
	Mat4 r{};
	for (int c = 0; c < 4; ++c) {
		const Vec4& v = b.columns[c];
		// c-й столбец произведения = A * (c-й столбец B)
		r.columns[c] = {
			a.columns[0].x * v.x + a.columns[1].x * v.y + a.columns[2].x * v.z + a.columns[3].x * v.w,
			a.columns[0].y * v.x + a.columns[1].y * v.y + a.columns[2].y * v.z + a.columns[3].y * v.w,
			a.columns[0].z * v.x + a.columns[1].z * v.y + a.columns[2].z * v.z + a.columns[3].z * v.w,
			a.columns[0].w * v.x + a.columns[1].w * v.y + a.columns[2].w * v.z + a.columns[3].w * v.w,
		};
	}
	return r;
}

// Транспонирование: строки становятся столбцами
constexpr Mat4 transpose(const Mat4& m) {
	const Vec4* c = m.columns;
	return {{
		{c[0].x, c[1].x, c[2].x, c[3].x},
		{c[0].y, c[1].y, c[2].y, c[3].y},
		{c[0].z, c[1].z, c[2].z, c[3].z},
		{c[0].w, c[1].w, c[2].w, c[3].w},
	}};
}

// Поворот направления (w = 0): переносы на направления не действуют
constexpr Vec3 transformDirection(const Mat4& m, Vec3 v) {
	const Vec4* c = m.columns;
	return {c[0].x * v.x + c[1].x * v.y + c[2].x * v.z,
	        c[0].y * v.x + c[1].y * v.y + c[2].y * v.z,
	        c[0].z * v.x + c[1].z * v.y + c[2].z * v.z};
}

// ---- Аффинные преобразования ----

constexpr Mat4 translation(Vec3 t) {
	return {{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {t.x, t.y, t.z, 1}}};
}

// Равномерное масштабирование в s раз по всем осям
constexpr Mat4 scaling(float s) {
	return {{{s, 0, 0, 0}, {0, s, 0, 0}, {0, 0, s, 0}, {0, 0, 0, 1}}};
}

inline Mat4 rotationX(float angle) {
	const float c = std::cos(angle), s = std::sin(angle);
	return {{{1, 0, 0, 0}, {0, c, s, 0}, {0, -s, c, 0}, {0, 0, 0, 1}}};
}

inline Mat4 rotationY(float angle) {
	const float c = std::cos(angle), s = std::sin(angle);
	return {{{c, 0, -s, 0}, {0, 1, 0, 0}, {s, 0, c, 0}, {0, 0, 0, 1}}};
}

// Матрица вида LookAt: наблюдатель в точке eye смотрит на точку target.
// Строки поворота — оси наблюдателя в мировых координатах: вправо (s), вверх (u)
// и назад (-f); последний столбец сдвигает мир так, чтобы eye попал в начало координат.
// up не должен быть параллелен направлению взгляда.
inline Mat4 lookAt(Vec3 eye, Vec3 target, Vec3 up) {
	const Vec3 f = normalize(target - eye);
	const Vec3 s = normalize(cross(f, up));
	const Vec3 u = cross(s, f);
	return {{
		{s.x, u.x, -f.x, 0},
		{s.y, u.y, -f.y, 0},
		{s.z, u.z, -f.z, 0},
		{-dot(s, eye), -dot(u, eye), dot(f, eye), 1},
	}};
}

// ---- Проекция ----

// Ортографическая проекция: параллелепипед size x size x [near, far] перед наблюдателем
// -> [-1,1] x [-1,1] x [0,1]. Деления на глубину нет (w = 1), лучи параллельны:
// так светит бесконечно далёкий источник.
constexpr Mat4 orthographic(float size, float near_plane, float far_plane) {
	const float h = 2.0f / size;
	const float d = near_plane - far_plane;
	return {{
		{h, 0, 0, 0},
		{0, -h, 0, 0},
		{0, 0, 1.0f / d, 0},
		{0, 0, near_plane / d, 1},
	}};
}

// Перспективная проекция: усечённая пирамида видимости -> [-1,1] x [-1,1] x [0,1].
// На ближней плоскости z_ndc = 0, на дальней z_ndc = 1; w_clip = -z_view
// (именно деление на w даёт перспективное уменьшение дальних объектов).
inline Mat4 perspective(float fov_y, float aspect, float near_plane, float far_plane) {
	const float f = 1.0f / std::tan(fov_y * 0.5f);
	const float d = near_plane - far_plane;
	return {{
		{f / aspect, 0, 0, 0},
		{0, -f, 0, 0},
		{0, 0, far_plane / d, -1},
		{0, 0, near_plane * far_plane / d, 0},
	}};
}

} // namespace linalg
