/**
 * @file    yolo26_cam_async.cpp
 * @brief   YOLO26 异步多线程摄像头检测 —— NPU 三核并行版
 * @note    与 yolo26_cam (同步版) 对比，本版利用 rknn_dup_context + ThreadPool
 *          将 NPU 三核心全部利用，帧率提升约 2~3x。
 *
 *          用法: ./yolo26_cam_async <model_file> [camera_device] [width] [height] [pool_size]
 *          示例: ./yolo26_cam_async weights/yolo26n-int.rknn /dev/video20 640 480 6
 */

#undef LOG_TAG
#define LOG_TAG "yolo26_cam_async"

#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/logger.hpp>

#include <chrono>
#include <string>
#include <atomic>
#include <csignal>

#include "pool/yolo26_pool.h"
#include "utils/logging.h"

/* ────────── 全局标志 ────────── */
static std::atomic<bool> g_running{true};

static void signal_handler(int /*signum*/)
{
    NN_LOG_INFO("Signal received, shutting down...");
    g_running.store(false);
}

/* ────────── 摄像头配置 ────────── */
struct CameraConfig
{
    int width      = 640;
    int height     = 480;
    int fourcc     = cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
    int fps        = 100;
    int bufferSize = 3;
};

static bool OpenCamera(cv::VideoCapture &cap, const std::string &device, const CameraConfig &cfg)
{
    cap.open(device, cv::CAP_V4L2);
    if (!cap.isOpened())
    {
        NN_LOG_ERROR("Cannot open: %s", device.c_str());
        return false;
    }

    cap.set(cv::CAP_PROP_FRAME_WIDTH,  cfg.width);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, cfg.height);
    cap.set(cv::CAP_PROP_FOURCC,       cfg.fourcc);
    cap.set(cv::CAP_PROP_FPS,          cfg.fps);
    cap.set(cv::CAP_PROP_BUFFERSIZE,   cfg.bufferSize);

    int w = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int h = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    double f = cap.get(cv::CAP_PROP_FPS);

    NN_LOG_INFO("Camera  : %s  %dx%d @ %.1f fps", device.c_str(), w, h, f);
    return true;
}

static void DrawHud(cv::Mat &frame, double fps, int objCount, int poolSize)
{
    const cv::Scalar green(0, 255, 0);
    const cv::Scalar red(0, 0, 255);
    const cv::Scalar white(255, 255, 255);

    // 半透明 HUD 背景
    cv::Mat overlay;
    frame.copyTo(overlay);
    cv::rectangle(overlay, cv::Rect(0, 0, 480, 110), cv::Scalar(0, 0, 0), cv::FILLED);
    cv::addWeighted(overlay, 0.35, frame, 0.65, 0, frame);

    cv::putText(frame, cv::format("FPS  : %.1f", fps),
                cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.7, green, 2);

    cv::putText(frame, cv::format("OBJS : %d", objCount),
                cv::Point(10, 60), cv::FONT_HERSHEY_SIMPLEX, 0.7,
                (objCount > 0) ? red : white, 2);

    cv::putText(frame, cv::format("MODE : ASYNC (NPU x%d)", poolSize),
                cv::Point(10, 90), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 165, 0), 2);

    cv::putText(frame, "[Q/ESC] exit",
                cv::Point(300, 90), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(180, 180, 180), 1);
}

/* ════════════════════════════════════════════
   MAIN
   ════════════════════════════════════════════ */
int main(int argc, char **argv)
{
    std::signal(SIGINT,  signal_handler);
    std::signal(SIGTERM, signal_handler);

    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_ERROR);

    if (argc < 2)
    {
        NN_LOG_ERROR("Usage: yolo26_cam_async <model> [device] [w] [h] [pool_size]");
        NN_LOG_ERROR("  Example: yolo26_cam_async weights/yolo26n-int.rknn /dev/video20 640 480 6");
        return -1;
    }

    const std::string modelPath(argv[1]);
    const std::string camDev((argc >= 3) ? argv[2] : "/dev/video20");
    int poolSize = (argc >= 6) ? std::atoi(argv[5]) : 6;

    CameraConfig cfg;
    if (argc >= 5)
    {
        cfg.width  = std::atoi(argv[3]);
        cfg.height = std::atoi(argv[4]);
    }

    /* ── ① 打开摄像头 ── */
    cv::VideoCapture cap;
    if (!OpenCamera(cap, camDev, cfg))
        return -1;

    /* ── ② 初始化多模型池 ── */
    NN_LOG_INFO("Model   : %s", modelPath.c_str());
    NN_LOG_INFO("Pool    : %d instance(s)", poolSize);

    Yolo26Pool pool(modelPath, poolSize);
    if (pool.Init() != 0)
    {
        NN_LOG_ERROR("Pool init failed!");
        cap.release();
        return -1;
    }
    NN_LOG_INFO("Pool initialized. Starting async detection...\n");

    /* ── ③ 主循环 ── */
    cv::Mat frame, result;
    int     frames        = 0;
    auto    fpsTimer      = std::chrono::steady_clock::now();
    float   displayFps    = 0.f;

    while (g_running.load())
    {
        // 采集
        if (!cap.read(frame) || frame.empty())
        {
            NN_LOG_WARNING("Read failed, retry...");
            cap.release();
            if (!OpenCamera(cap, camDev, cfg))
                break;
            continue;
        }

        // 提交到异步池 (非阻塞)
        pool.Put(frame);

        // 预热阶段: 前 poolSize 帧只提交, 不取结果
        if (frames >= poolSize)
        {
            pool.Get(result);
            cv::imshow("YOLO26 Async Detection", result);
        }

        frames++;

        // 帧率
        auto now     = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - fpsTimer).count();
        if (elapsed >= 1000)
        {
            displayFps = frames * 1000.f / static_cast<float>(elapsed);
        }

        int key = cv::waitKey(1) & 0xFF;
        if (key == 'q' || key == 'Q' || key == 27)
        {
            NN_LOG_INFO("User exit (key=0x%02X)", key);
            break;
        }
    }

    /* ── ④ 优雅关闭: 消费剩余结果 ── */
    NN_LOG_INFO("Draining remaining results...");
    while (pool.Get(result) == 0)
    {
        cv::imshow("YOLO26 Async Detection", result);
        cv::waitKey(1);
    }

    NN_LOG_INFO("Releasing resources...");
    cap.release();
    cv::destroyAllWindows();
    NN_LOG_INFO("Application exited normally. FPS: %.1f", displayFps);

    return 0;
}
