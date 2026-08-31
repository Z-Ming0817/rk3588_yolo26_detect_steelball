#ifndef RK3588_DEMO_YOLO26_CUSTOM_H
#define RK3588_DEMO_YOLO26_CUSTOM_H

#include "engine/engine.h"

#include <memory>
#include <rknn_api.h>

#include <opencv2/opencv.hpp>
#include "process/preprocess.h"
#include "types/yolo_datatype.h"

class Yolo26
{
public:
    Yolo26();
    ~Yolo26();

    nn_error_e LoadModel(const char *model_path);

    /** @brief 从父 context 克隆 (多实例池专用) */
    nn_error_e LoadModelViaClone(rknn_context *parent_ctx, int core_mask);

    /** @brief 暴露 rknn_context 供池管理器复制用 */
    rknn_context *GetRKNNContext();

    nn_error_e Run(const cv::Mat &img, std::vector<Detection> &objects);

private:
    nn_error_e Preprocess(const cv::Mat &img, cv::Mat &image_letterbox);
    nn_error_e Inference();
    nn_error_e Postprocess(const cv::Mat &img, std::vector<Detection> &objects);

    /** @brief 从 engine 读取 shape 并分配输入/输出张量 */
    nn_error_e AllocTensors();

    bool ready_;
    LetterBoxInfo letterbox_info_;
    tensor_data_s input_tensor_;
    std::vector<tensor_data_s> output_tensors_;
    bool want_float_;
    std::vector<int32_t> out_zps_;
    std::vector<float> out_scales_;
    std::shared_ptr<NNEngine> engine_;
    int output_head_num_ = 6;
};

#endif // RK3588_DEMO_YOLO26_CUSTOM_H
