/**
 * @file    yolo26_cam.cpp
 * @brief   YOLO26 实时摄像头目标检测入口
 * @note    工业级模块化设计 —— 切换检测任务只需修改:
 *           1. weights/yolo26n-int.rknn   (模型文件)
 *           2. task/yolo26.cpp:8          (g_classes 类别名)
 *           3. process/postprocess.cpp:60 (class_num 类别数)
 *
 *         用法: ./yolo26_cam <model_file> [camera_device] [width] [height]
 *         示例: ./yolo26_cam weights/yolo26n-int.rknn /dev/video20 640 480
 */

#undef LOG_TAG
#define LOG_TAG "yolo26_cam"

#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/logger.hpp>

#include <chrono>
#include <string>
#include <vector>
#include <atomic>
#include <csignal>

#include "task/yolo26.h"
#include "utils/logging.h"
#include "draw/cv_draw.h"

/* ────────── 全局标志: 优雅退出 ────────── */
static std::atomic<bool> g_running{true};

static void signal_handler(int /*signum*/)
{
    NN_LOG_INFO("Signal received, shutting down...");
    g_running.store(false);
}

/* ────────── 摄像头配置 ────────── */
struct CameraConfig
{
    int width     = 640;
    int height    = 480;
    int fourcc    = cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
    int fps       = 100;
    int bufferSize = 3;
};

/* ────────── 打开摄像头 ────────── */
static bool OpenCamera(cv::VideoCapture &cap, const std::string &device, const CameraConfig &cfg)
{
    cap.open(device, cv::CAP_V4L2);
    if (!cap.isOpened())
    {
        NN_LOG_ERROR("Cannot open camera device: %s", device.c_str());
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

    NN_LOG_INFO("Camera  : %s  %dx%d @ %.1f fps  (MJPG)", device.c_str(), w, h, f);
    return true;
}

/* ────────── 绘制帧率 & 状态栏 ────────── */
static void DrawHud(cv::Mat &frame, double fps, int objCount)
{
    const cv::Scalar green(0, 255, 0);
    const cv::Scalar red(0, 0, 255);
    const cv::Scalar white(255, 255, 255);

    // 半透明 HUD 背景
    cv::Mat overlay;
    frame.copyTo(overlay);
    cv::rectangle(overlay, cv::Rect(0, 0, 420, 90), cv::Scalar(0, 0, 0), cv::FILLED);
    cv::addWeighted(overlay, 0.35, frame, 0.65, 0, frame);

    // FPS
    cv::putText(frame, cv::format("FPS  : %.1f", fps),
                cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.7, green, 2);

    // 检测目标数
    cv::putText(frame, cv::format("OBJS : %d", objCount),
                cv::Point(10, 60), cv::FONT_HERSHEY_SIMPLEX, 0.7,
                (objCount > 0) ? red : white, 2);

    // 退出提示
    cv::putText(frame, "[Q/ESC] exit",
                cv::Point(240, 60), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(180, 180, 180), 1);
}

/* ════════════════════════════════════════════
   MAIN
   ════════════════════════════════════════════ */
int main(int argc, char **argv)
{
    /* ── 注册信号处理 ── */
    std::signal(SIGINT,  signal_handler);
    std::signal(SIGTERM, signal_handler);

    /* ── 关闭 OpenCV 内部日志 (避免刷屏) ── */
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_ERROR);

    /* ── 参数解析 ── */
    if (argc < 2)
    {
        NN_LOG_ERROR("Usage: yolo26_cam <model_file> [camera_device] [width] [height]");
        NN_LOG_ERROR("  Example: yolo26_cam weights/yolo26n-int.rknn /dev/video20 640 480");
        return -1;
    }

    const std::string modelPath(argv[1]);
    const std::string camDev((argc >= 3) ? argv[2] : "/dev/video20");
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

    /* ── ② 加载模型 (一次) ── */
    NN_LOG_INFO("Model   : %s", modelPath.c_str());
    Yolo26 yolo;
    nn_error_e ret = yolo.LoadModel(modelPath.c_str());
    if (ret != NN_SUCCESS)
    {
        NN_LOG_ERROR("Failed to load model (err=%d)", ret);
        cap.release();
        return -1;
    }
    NN_LOG_INFO("Model loaded. Starting detection loop...\n");

    /* ── ③ 主循环 ── */
    cv::Mat       frame;
    std::vector<Detection> objects;

    auto fpsTimer    = std::chrono::steady_clock::now();
    int  frameCount  = 0;
    float displayFps = 0.f;

    while (g_running.load())
    {
        auto tick = std::chrono::steady_clock::now();

        // 采集一帧
        if (!cap.read(frame) || frame.empty())
        {
            NN_LOG_WARNING("Frame read failed, retrying...");
            // 尝试重连
            cap.release();
            if (!OpenCamera(cap, camDev, cfg))
            {
                NN_LOG_ERROR("Camera reconnect failed, exiting.");
                break;
            }
            continue;
        }

        // 推理 + 绘制
        objects.clear();
        yolo.Run(frame, objects);
        DrawDetections(frame, objects);

        // 帧率统计
        frameCount++;
        auto now     = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - fpsTimer).count();
        if (elapsed >= 1000)
        {
            displayFps = frameCount * 1000.f / static_cast<float>(elapsed);
            frameCount = 0;
            fpsTimer   = now;
        }

        DrawHud(frame, displayFps, static_cast<int>(objects.size()));

        /* ── 显示 ── */
        cv::imshow("YOLO26 Detection", frame);

        int key = cv::waitKey(1) & 0xFF;
        if (key == 'q' || key == 'Q' || key == 27)  // ESC
        {
            NN_LOG_INFO("User exit (key=0x%02X)", key);
            break;
        }
    }

    /* ── ④ 清理 ── */
    NN_LOG_INFO("Releasing resources...");
    cap.release();
    cv::destroyAllWindows();
    NN_LOG_INFO("Application exited normally.");

    return 0;
}
