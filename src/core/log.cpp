#include "core/log.h"

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace si {

namespace {

std::atomic<int> g_log_level{static_cast<int>(LogLevel::Warn)};
std::mutex g_log_mutex;
std::once_flag g_log_init_flag;

void init_log_level_from_env() {
    const char* env = std::getenv("SMOOTHINFER_LOG_LEVEL");
    if (!env) return;
    if (std::strcmp(env, "debug") == 0 || std::strcmp(env, "DEBUG") == 0) {
        g_log_level.store(static_cast<int>(LogLevel::Debug), std::memory_order_relaxed);
    } else if (std::strcmp(env, "info") == 0 || std::strcmp(env, "INFO") == 0) {
        g_log_level.store(static_cast<int>(LogLevel::Info), std::memory_order_relaxed);
    } else if (std::strcmp(env, "warn") == 0 || std::strcmp(env, "WARN") == 0) {
        g_log_level.store(static_cast<int>(LogLevel::Warn), std::memory_order_relaxed);
    } else if (std::strcmp(env, "error") == 0 || std::strcmp(env, "ERROR") == 0) {
        g_log_level.store(static_cast<int>(LogLevel::Error), std::memory_order_relaxed);
    }
}

const char* level_tag(LogLevel level) noexcept {
    switch (level) {
        case LogLevel::Error: return "ERROR";
        case LogLevel::Warn:  return "WARN ";
        case LogLevel::Info:  return "INFO ";
        case LogLevel::Debug: return "DEBUG";
    }
    return "INFO ";
}

const char* basename_only(const char* path) noexcept {
    if (!path) return "";
    const char* slash = std::strrchr(path, '/');
    return slash ? slash + 1 : path;
}

} // namespace

void set_log_level(LogLevel level) noexcept {
    std::call_once(g_log_init_flag, init_log_level_from_env);
    g_log_level.store(static_cast<int>(level), std::memory_order_relaxed);
}

LogLevel get_log_level() noexcept {
    std::call_once(g_log_init_flag, init_log_level_from_env);
    return static_cast<LogLevel>(g_log_level.load(std::memory_order_relaxed));
}

void log_message(LogLevel level, const char* file, int line, const char* fmt, ...) {
    std::call_once(g_log_init_flag, init_log_level_from_env);
    if (static_cast<int>(level) > g_log_level.load(std::memory_order_relaxed)) {
        return;
    }

    std::lock_guard<std::mutex> lock(g_log_mutex);
    std::fprintf(stderr, "[%s] %s:%d: ", level_tag(level), basename_only(file), line);
    va_list args;
    va_start(args, fmt);
    std::vfprintf(stderr, fmt, args);
    va_end(args);
    std::fputc('\n', stderr);
}

} // namespace si
