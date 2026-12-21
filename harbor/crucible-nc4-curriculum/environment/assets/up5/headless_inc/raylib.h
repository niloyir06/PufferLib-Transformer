#ifndef HEADLESS_RAYLIB_H
#define HEADLESS_RAYLIB_H
#include <stdbool.h>
typedef struct Color { unsigned char r, g, b, a; } Color;
typedef struct Vector2 { float x, y; } Vector2;
typedef struct Vector3 { float x, y, z; } Vector3;
typedef struct Rectangle { float x, y, width, height; } Rectangle;
typedef struct Texture2D { unsigned int id; int width, height, mipmaps, format; } Texture2D;
static const Color RAYWHITE  = {245,245,245,255};
static const Color YELLOW    = {253,249,0,255};
static const Color GRAY      = {130,130,130,255};
static const Color LIGHTGRAY = {200,200,200,255};
static const Color GREEN     = {0,228,48,255};
static const Color RED       = {230,41,55,255};
static const Color WHITE     = {255,255,255,255};
static const Color BLACK     = {0,0,0,255};
#ifndef KEY_ESCAPE
#define KEY_ESCAPE 256
#endif
#ifndef LOG_WARNING
#define LOG_WARNING 4
#endif
static inline bool IsWindowReady(void) { return false; }
static inline bool WindowShouldClose(void) { return true; }
static inline int IsKeyDown(int k) { (void)k; return 0; }
static inline int IsKeyPressed(int k) { (void)k; return 0; }
static inline void InitWindow(int w, int h, const char* t) { (void)w;(void)h;(void)t; }
static inline void CloseWindow(void) {}
static inline void SetTargetFPS(int f) { (void)f; }
static inline void SetTraceLogLevel(int l) { (void)l; }
static inline void BeginDrawing(void) {}
static inline void EndDrawing(void) {}
static inline void ClearBackground(Color c) { (void)c; }
static inline void DrawText(const char* t, int x, int y, int sz, Color c) { (void)t;(void)x;(void)y;(void)sz;(void)c; }
static inline int MeasureText(const char* t, int sz) { (void)t;(void)sz; return 0; }
static inline void DrawRectangle(int x, int y, int w, int h, Color c) { (void)x;(void)y;(void)w;(void)h;(void)c; }
#endif
