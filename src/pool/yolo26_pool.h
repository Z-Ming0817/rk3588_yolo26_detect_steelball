/**
 * @file    yolo26_pool.h
 * @brief   YOLO26 多实例异步推理池
 * @note    主实例: rknn_init 完整加载 → 子实例: rknn_dup_context 复用权重
 *          NPU 三核轮询绑定 (Core 0/1/2, 取模分配) + dpool::ThreadPool 并行调度
 *          默认 6 实例 (每核 2 个), 可设 9/12 压满 NPU 至 90%+
 *
 *          用法:
 *            Yolo26Pool pool("weights/yolo26n-int.rknn", 6);
 *            pool.Init();
 *            while(cap.read(frame)) {
 *                pool.Put(frame);              // 非阻塞提交
 *                pool.Get(annotated);          // 阻塞取最早结果
 *                cv::imshow("Cam", annotated);
 *            }
 */

#ifndef RK3588_DEMO_YOLO26_POOL_H
#define RK3588_DEMO_YOLO26_POOL_H

#include "task/yolo26.h"
#include "draw/cv_draw.h"
#include "engine/rknn_engine.h"
#include "utils/thread_pool.h"
#include "utils/logging.h"

#include <opencv2/opencv.hpp>
#include <memory>
#include <mutex>
#include <queue>
#include <vector>
#include <string>

class Yolo26Pool
{
public:
    /**
     * @param modelPath   RKNN 模型文件路径
     * @param poolSize    实例数量 (默认 6 = 每核 2 实例, 可设 9/12 压满 NPU)
     */
    Yolo26Pool(const std::string &modelPath, int poolSize = 6);
    ~Yolo26Pool();

    /**
     * @brief 初始化池 (加载模型 → 创建线程池)
     * @return 0 成功, -1 失败
     */
    int Init();

    /**
     * @brief 提交一帧到异步推理队列 (非阻塞)
     * @param frame  输入帧 (浅拷贝, worker 内 deep clone)
     * @return 0 成功
     */
    int Put(const cv::Mat &frame);

    /**
     * @brief 获取最早的推理结果 (阻塞直到就绪)
     * @param annotated  [out] 已标注的帧
     * @return 0 成功, 1 队列空
     */
    int Get(cv::Mat &annotated);

    /** @brief 所有实例是否就绪 */
    bool Ready() const { return ready_; }

private:
    int NextModelId();

    int          poolSize_;
    std::string  modelPath_;
    bool         ready_;

    std::unique_ptr<dpool::ThreadPool>        threadPool_;
    std::vector<std::unique_ptr<Yolo26>>      models_;

    std::queue<std::future<cv::Mat>> futures_;   // 结果队列
    std::mutex                         queueMtx_;

    long long    nextModelId_;
    std::mutex   idMtx_;
};

/* ── 实现 (inline, header-only 模板池) ── */

inline Yolo26Pool::Yolo26Pool(const std::string &modelPath, int poolSize)
    : poolSize_(poolSize),
      modelPath_(modelPath),
      ready_(false),
      nextModelId_(0)
{
}

inline Yolo26Pool::~Yolo26Pool()
{
    // 消费掉所有未取出的结果, 等待线程完成
    while (!futures_.empty())
    {
        cv::Mat tmp;
        try { futures_.front().get(); }
        catch (...) {}
        futures_.pop();
    }
}

inline int Yolo26Pool::Init()
{
    if (poolSize_ < 1) poolSize_ = 1;

    /* ── 创建模型实例 ── */
    for (int i = 0; i < poolSize_; i++)
    {
        models_.push_back(std::make_unique<Yolo26>());
    }

    /* ── 主实例: rknn_init ── */
    NN_LOG_INFO("[POOL] Loading master model...");
    auto ret = models_[0]->LoadModel(modelPath_.c_str());
    if (ret != NN_SUCCESS)
    {
        NN_LOG_ERROR("[POOL] Master model load failed (err=%d)", ret);
        return -1;
    }
    NN_LOG_INFO("[POOL] Master model loaded (core=0)");

    /* ── 获取主实例的 rknn_context 供子实例复制 ── */
    for (int i = 1; i < poolSize_; i++)
    {
        NN_LOG_INFO("[POOL] Cloning slave model (core=%d)...", i);
        ret = models_[i]->LoadModelViaClone(models_[0]->GetRKNNContext(), i);
        if (ret != NN_SUCCESS)
        {
            NN_LOG_ERROR("[POOL] Slave model clone failed (id=%d, err=%d)", i, ret);
            return -1;
        }
    }

    /* ── 创建线程池 ── */
    threadPool_ = std::make_unique<dpool::ThreadPool>(poolSize_);

    ready_ = true;
    NN_LOG_INFO("[POOL] Ready. %d model(s) on 3 NPU core(s) (%d per core).",
                poolSize_, poolSize_ / 3);
    return 0;
}

inline int Yolo26Pool::NextModelId()
{
    std::lock_guard<std::mutex> lock(idMtx_);
    int id = nextModelId_ % poolSize_;
    nextModelId_++;
    return id;
}

inline int Yolo26Pool::Put(const cv::Mat &frame)
{
    if (!ready_) return -1;

    int modelId = NextModelId();

    // deep-copy 帧, 防止主线程同时写 frame
    cv::Mat frameCopy = frame.clone();

    auto future = threadPool_->submit(
        [this](int id, cv::Mat img) -> cv::Mat
        {
            std::vector<Detection> objects;
            models_[id]->Run(img, objects);
            DrawDetections(img, objects);
            // 轻量 HUD: 实例 id 和实际 NPU core
            cv::putText(img,
                        cv::format("Inst#%d @ NPU-C%d", id, id % 3),
                        cv::Point(img.cols - 230, 30),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6,
                        cv::Scalar(0, 255, 0), 2);
            return img;
        },
        modelId, std::move(frameCopy));

    {
        std::lock_guard<std::mutex> lock(queueMtx_);
        futures_.push(std::move(future));
    }

    return 0;
}

inline int Yolo26Pool::Get(cv::Mat &annotated)
{
    std::lock_guard<std::mutex> lock(queueMtx_);
    if (futures_.empty()) return 1;

    try
    {
        annotated = futures_.front().get();
    }
    catch (const std::exception &e)
    {
        NN_LOG_ERROR("[POOL] Get exception: %s", e.what());
        futures_.pop();
        return -1;
    }

    futures_.pop();
    return 0;
}

#endif // RK3588_DEMO_YOLO26_POOL_H
