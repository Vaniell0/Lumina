#include "lumina/neural/ops.hpp"

#include <cmath>
#include <algorithm>
#include <limits>

namespace lumina::neural {

Tensor conv2d(const Tensor& input, const ConvWeights& w) {
    const int oh = input.h;
    const int ow = input.w;
    Tensor output(w.out_channels, oh, ow);

    for (int oc = 0; oc < w.out_channels; ++oc) {
        float b = w.bias[oc];
        for (int y = 0; y < oh; ++y) {
            for (int x = 0; x < ow; ++x) {
                float sum = b;
                for (int ic = 0; ic < w.in_channels; ++ic) {
                    int kernel_base = (oc * w.in_channels + ic) * 9;
                    for (int ky = 0; ky < 3; ++ky) {
                        int iy = y + ky - 1; // pad=1
                        if (iy < 0 || iy >= input.h) continue;
                        for (int kx = 0; kx < 3; ++kx) {
                            int ix = x + kx - 1;
                            if (ix < 0 || ix >= input.w) continue;
                            sum += input.at(ic, iy, ix) *
                                   w.kernel[kernel_base + ky * 3 + kx];
                        }
                    }
                }
                output.at(oc, y, x) = sum;
            }
        }
    }

    return output;
}

Tensor conv1x1(const Tensor& input, const Conv1x1Weights& w) {
    Tensor output(w.out_channels, input.h, input.w);

    for (int oc = 0; oc < w.out_channels; ++oc) {
        float b = w.bias[oc];
        for (int y = 0; y < input.h; ++y) {
            for (int x = 0; x < input.w; ++x) {
                float sum = b;
                for (int ic = 0; ic < w.in_channels; ++ic) {
                    sum += input.at(ic, y, x) *
                           w.kernel[oc * w.in_channels + ic];
                }
                output.at(oc, y, x) = sum;
            }
        }
    }

    return output;
}

Tensor relu(const Tensor& x) {
    Tensor out = x;
    for (auto& v : out.data) {
        v = std::max(v, 0.0f);
    }
    return out;
}

Tensor sigmoid(const Tensor& x) {
    Tensor out = x;
    for (auto& v : out.data) {
        v = 1.0f / (1.0f + std::exp(-v));
    }
    return out;
}

Tensor tanh(const Tensor& x) {
    Tensor out = x;
    for (auto& v : out.data) {
        v = std::tanh(v);
    }
    return out;
}

Tensor batch_norm(const Tensor& x, const BNWeights& w) {
    Tensor out(x.c, x.h, x.w);

    for (int ch = 0; ch < x.c; ++ch) {
        float gamma = w.gamma[ch];
        float beta  = w.beta[ch];
        float mean  = w.mean[ch];
        float inv_std = 1.0f / std::sqrt(w.var[ch] + w.epsilon);

        const float* src = x.channel_ptr(ch);
        float* dst = out.channel_ptr(ch);
        int hw = x.h * x.w;

        for (int i = 0; i < hw; ++i) {
            dst[i] = gamma * (src[i] - mean) * inv_std + beta;
        }
    }

    return out;
}

Tensor max_pool2x2(const Tensor& x) {
    int oh = x.h / 2;
    int ow = x.w / 2;
    Tensor out(x.c, oh, ow);

    for (int ch = 0; ch < x.c; ++ch) {
        for (int y = 0; y < oh; ++y) {
            for (int xi = 0; xi < ow; ++xi) {
                int sy = y * 2;
                int sx = xi * 2;
                float mx = -std::numeric_limits<float>::infinity();
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        int iy = sy + dy;
                        int ix = sx + dx;
                        if (iy < x.h && ix < x.w) {
                            mx = std::max(mx, x.at(ch, iy, ix));
                        }
                    }
                }
                out.at(ch, y, xi) = mx;
            }
        }
    }

    return out;
}

Tensor upsample2x(const Tensor& x) {
    int oh = x.h * 2;
    int ow = x.w * 2;
    Tensor out(x.c, oh, ow);

    for (int ch = 0; ch < x.c; ++ch) {
        for (int y = 0; y < x.h; ++y) {
            for (int xi = 0; xi < x.w; ++xi) {
                float v = x.at(ch, y, xi);
                int dy = y * 2;
                int dx = xi * 2;
                out.at(ch, dy,     dx)     = v;
                out.at(ch, dy,     dx + 1) = v;
                out.at(ch, dy + 1, dx)     = v;
                out.at(ch, dy + 1, dx + 1) = v;
            }
        }
    }

    return out;
}

Tensor concat_channels(const Tensor& a, const Tensor& b) {
    assert(a.h == b.h && a.w == b.w);

    Tensor out(a.c + b.c, a.h, a.w);

    int hw = a.h * a.w;
    std::copy(a.data.begin(), a.data.end(), out.data.begin());
    std::copy(b.data.begin(), b.data.end(), out.data.begin() + a.c * hw);

    return out;
}

Tensor depthwise_conv3x3(const Tensor& input, const DWConvWeights& w) {
    Tensor output(w.channels, input.h, input.w);

    for (int ch = 0; ch < w.channels; ++ch) {
        float b = w.bias[ch];
        int kernel_base = ch * 9;
        for (int y = 0; y < input.h; ++y) {
            for (int x = 0; x < input.w; ++x) {
                float sum = b;
                for (int ky = 0; ky < 3; ++ky) {
                    int iy = y + ky - 1;
                    if (iy < 0 || iy >= input.h) continue;
                    for (int kx = 0; kx < 3; ++kx) {
                        int ix = x + kx - 1;
                        if (ix < 0 || ix >= input.w) continue;
                        sum += input.at(ch, iy, ix) *
                               w.kernel[kernel_base + ky * 3 + kx];
                    }
                }
                output.at(ch, y, x) = sum;
            }
        }
    }

    return output;
}

Tensor depthwise_conv3x3_dilated(const Tensor& input, const DWConvWeights& w, int dilation) {
    Tensor output(w.channels, input.h, input.w);

    for (int ch = 0; ch < w.channels; ++ch) {
        float b = w.bias[ch];
        int kernel_base = ch * 9;
        for (int y = 0; y < input.h; ++y) {
            for (int x = 0; x < input.w; ++x) {
                float sum = b;
                for (int ky = 0; ky < 3; ++ky) {
                    int iy = y + (ky - 1) * dilation;
                    if (iy < 0 || iy >= input.h) continue;
                    for (int kx = 0; kx < 3; ++kx) {
                        int ix = x + (kx - 1) * dilation;
                        if (ix < 0 || ix >= input.w) continue;
                        sum += input.at(ch, iy, ix) *
                               w.kernel[kernel_base + ky * 3 + kx];
                    }
                }
                output.at(ch, y, x) = sum;
            }
        }
    }

    return output;
}

Tensor add(const Tensor& a, const Tensor& b) {
    assert(a.c == b.c && a.h == b.h && a.w == b.w);
    Tensor out(a.c, a.h, a.w);
    for (int i = 0; i < a.size(); ++i) {
        out.data[i] = a.data[i] + b.data[i];
    }
    return out;
}

Tensor multiply(const Tensor& a, const Tensor& b) {
    assert(a.c == b.c && a.h == b.h && a.w == b.w);
    Tensor out(a.c, a.h, a.w);
    for (int i = 0; i < a.size(); ++i) {
        out.data[i] = a.data[i] * b.data[i];
    }
    return out;
}

Tensor scale_add(const Tensor& a, float s, const Tensor& b) {
    assert(a.c == b.c && a.h == b.h && a.w == b.w);
    Tensor out(a.c, a.h, a.w);
    for (int i = 0; i < a.size(); ++i) {
        out.data[i] = a.data[i] + s * b.data[i];
    }
    return out;
}

Tensor expand_channels(const Tensor& x, int n) {
    assert(x.c == 1);
    Tensor out(n, x.h, x.w);
    int hw = x.h * x.w;
    for (int ch = 0; ch < n; ++ch) {
        std::copy(x.data.begin(), x.data.end(), out.data.begin() + ch * hw);
    }
    return out;
}

Tensor global_avg_pool(const Tensor& x) {
    Tensor out(x.c, 1, 1);
    int hw = x.h * x.w;
    float inv_hw = 1.0f / static_cast<float>(hw);

    for (int ch = 0; ch < x.c; ++ch) {
        const float* src = x.channel_ptr(ch);
        float sum = 0.0f;
        for (int i = 0; i < hw; ++i) {
            sum += src[i];
        }
        out.at(ch, 0, 0) = sum * inv_hw;
    }

    return out;
}

Tensor fc(const Tensor& x, const FCWeights& w) {
    Tensor out(w.out_features, 1, 1);

    for (int o = 0; o < w.out_features; ++o) {
        float sum = w.bias[o];
        for (int i = 0; i < w.in_features; ++i) {
            sum += x.data[i] * w.weight[o * w.in_features + i];
        }
        out.data[o] = sum;
    }

    return out;
}

} // namespace lumina::neural
