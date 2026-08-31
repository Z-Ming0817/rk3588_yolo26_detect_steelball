// 预处理

#include "preprocess.h"

#include <cstring>

#include "utils/logging.h"
#include "im2d.h"
#include "rga.h"

// opencv 版本的 letterbox
LetterBoxInfo letterbox(const cv::Mat &img, cv::Mat &img_letterbox, float wh_ratio)
{

    // img has to be 3 channels
    if (img.channels() != 3)
    {
        NN_LOG_ERROR("img has to be 3 channels");
        exit(-1);
    }
    float img_width = img.cols;
    float img_height = img.rows;

    int letterbox_width = 0;
    int letterbox_height = 0;

    LetterBoxInfo info;
    int padding_hor = 0;
    int padding_ver = 0;

    if (img_width / img_height > wh_ratio)
    {
        info.hor = false;
        letterbox_width = img_width;
        letterbox_height = img_width / wh_ratio;
        info.pad = (letterbox_height - img_height) / 2.f;
        padding_hor = 0;
        padding_ver = info.pad;
    }
    else
    {
        info.hor = true;
        letterbox_width = img_height * wh_ratio;
        letterbox_height = img_height;
        info.pad = (letterbox_width - img_width) / 2.f;
        padding_hor = info.pad;
        padding_ver = 0;
    }
    /*
     * Padding an image.
                                    dst_img
        --------------      ----------------------------
        |            |      |       top_border         |
        |  src_image |  =>  |                          |
        |            |      |      --------------      |
        --------------      |left_ |            |right_|
                            |border|  dst_rect  |border|
                            |      |            |      |
                            |      --------------      |
                            |       bottom_border      |
                            ----------------------------
     */
    // 使用cv::copyMakeBorder函数进行填充边界
    cv::copyMakeBorder(img, img_letterbox, padding_ver, padding_ver, padding_hor, padding_hor, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    return info;
}

// RGA 硬件加速: BGR→RGB + resize (零 CPU 开销)
void cvimg2tensor(const cv::Mat &img, uint32_t width, uint32_t height, tensor_data_s &tensor)
{
    if (img.channels() != 3)
    {
        NN_LOG_ERROR("img has to be 3 channels");
        exit(-1);
    }

    /* ── RGA 路径: BGR→RGB + resize 单次硬件调用 ── */
    rga_buffer_t src = wrapbuffer_virtualaddr((void *)img.data,
                                              img.cols, img.rows,
                                              RK_FORMAT_BGR_888);
    rga_buffer_t dst = wrapbuffer_virtualaddr((void *)tensor.data,
                                              (int)width, (int)height,
                                              RK_FORMAT_RGB_888);

    im_rect empty_rect;
    memset(&empty_rect, 0, sizeof(empty_rect));

    int ret = imcheck(src, dst, empty_rect, empty_rect);
    if (IM_STATUS_NOERROR == ret)
    {
        ret = imresize(src, dst);
        if (IM_STATUS_SUCCESS == ret || IM_STATUS_NOERROR == ret)
            return;  // RGA 成功
        NN_LOG_WARNING("RGA imresize failed (%s), fallback to OpenCV", imStrError((IM_STATUS)ret));
    }
    else
    {
        NN_LOG_WARNING("RGA imcheck failed (%s), fallback to OpenCV", imStrError((IM_STATUS)ret));
    }

    /* ── OpenCV 回退路径 ── */
    cv::Mat img_rgb;
    cv::cvtColor(img, img_rgb, cv::COLOR_BGR2RGB);
    cv::Mat img_resized;
    cv::resize(img_rgb, img_resized, cv::Size(width, height), 0, 0, cv::INTER_LINEAR);
    memcpy(tensor.data, img_resized.data, tensor.attr.size);
}
