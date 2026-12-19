#include "Detector.h"

#include <onnxruntime_cxx_api.h>
#ifdef _WIN32
#include <dml_provider_factory.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#pragma comment(lib, "dxgi.lib")
#endif

#include <QElapsedTimer>
#include <QPainter>

#include <algorithm>
#include <array>

#ifdef _WIN32
// Laptops usually list the integrated GPU first; pick the high-performance (discrete) adapter.
static int pickHighPerformanceAdapter(QString *name)
{
    using Microsoft::WRL::ComPtr;
    ComPtr<IDXGIFactory6> factory;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))))
        return 0;
    ComPtr<IDXGIAdapter1> preferred;
    if (FAILED(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&preferred))))
        return 0;
    DXGI_ADAPTER_DESC1 want{};
    preferred->GetDesc1(&want);
    if (name)
        *name = QString::fromWCharArray(want.Description);
    ComPtr<IDXGIAdapter1> a;
    for (UINT i = 0; factory->EnumAdapters1(i, &a) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 d{};
        a->GetDesc1(&d);
        if (d.AdapterLuid.LowPart == want.AdapterLuid.LowPart && d.AdapterLuid.HighPart == want.AdapterLuid.HighPart)
            return static_cast<int>(i);
    }
    return 0;
}
#endif

Detector::Detector() = default;
Detector::~Detector() = default;

bool Detector::load(const DetectorConfig &cfg, QString *error)
{
    m_cfg = cfg;
    m_session.reset();
    try {
        if (!m_env)
            m_env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "uav-detector");

        Ort::SessionOptions opts;
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        m_backend = "CPU";
#ifdef _WIN32
        if (cfg.useGpu) {
            // DirectML requires these two settings.
            opts.DisableMemPattern();
            opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
            QString gpuName;
            const int adapter = pickHighPerformanceAdapter(&gpuName);
            Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(opts, adapter));
            m_backend = QString("DirectML – %1").arg(gpuName.isEmpty() ? QString("GPU %1").arg(adapter) : gpuName);
        }
#endif
#ifdef _WIN32
        const std::wstring path = cfg.modelPath.toStdWString();
#else
        const std::string path = cfg.modelPath.toStdString();
#endif
        m_session = std::make_unique<Ort::Session>(*m_env, path.c_str(), opts);

        Ort::AllocatorWithDefaultOptions alloc;
        m_inputName = m_session->GetInputNameAllocated(0, alloc).get();
        m_outputName = m_session->GetOutputNameAllocated(0, alloc).get();
        auto shape = m_session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (shape.size() == 4 && shape[2] > 0 && shape[3] > 0) {
            m_inputH = static_cast<int>(shape[2]);
            m_inputW = static_cast<int>(shape[3]);
        }
        m_inputTensor.assign(static_cast<size_t>(3) * m_inputW * m_inputH, 0.f);
        return true;
    } catch (const Ort::Exception &e) {
        m_session.reset();
        if (error)
            *error = QString::fromUtf8(e.what());
        return false;
    }
}

void Detector::setThreshold(int classId, float value)
{
    if (classId >= 0 && classId < 2)
        m_cfg.classThresholds[classId] = value;
}

void Detector::letterbox(const QImage &src, float *dst, float &scale, int &padX, int &padY) const
{
    scale = std::min(static_cast<float>(m_inputW) / src.width(), static_cast<float>(m_inputH) / src.height());
    const int newW = qRound(src.width() * scale);
    const int newH = qRound(src.height() * scale);
    padX = (m_inputW - newW) / 2;
    padY = (m_inputH - newH) / 2;

    // Resize once (bilinear), then write straight into the CHW float tensor with gray (114) padding.
    QImage resized = (src.width() == newW && src.height() == newH)
                         ? src
                         : src.scaled(newW, newH, Qt::IgnoreAspectRatio, Qt::SmoothTransformation);
    if (resized.format() != QImage::Format_RGB888)
        resized = resized.convertToFormat(QImage::Format_RGB888);

    const size_t plane = static_cast<size_t>(m_inputW) * m_inputH;
    std::fill(dst, dst + 3 * plane, 114.f / 255.f);
    constexpr float inv = 1.f / 255.f;
    for (int y = 0; y < newH; ++y) {
        const uchar *row = resized.constScanLine(y);
        const size_t base = static_cast<size_t>(y + padY) * m_inputW + padX;
        float *r = dst + base, *g = dst + plane + base, *b = dst + 2 * plane + base;
        for (int x = 0; x < newW; ++x) {
            r[x] = row[3 * x] * inv;
            g[x] = row[3 * x + 1] * inv;
            b[x] = row[3 * x + 2] * inv;
        }
    }
}

float Detector::iou(const QRectF &a, const QRectF &b)
{
    const QRectF inter = a.intersected(b);
    const double i = inter.width() * inter.height();
    const double u = a.width() * a.height() + b.width() * b.height() - i;
    return u > 0 ? static_cast<float>(i / u) : 0.f;
}

QVector<Detection> Detector::detect(const QImage &frame, double *inferenceMs)
{
    QVector<Detection> result;
    if (!m_session || frame.isNull())
        return result;

    static const bool profile = qEnvironmentVariableIsSet("DET_PROFILE");
    QElapsedTimer ph; ph.start();
    float scale = 1.f;
    int padX = 0, padY = 0;
    letterbox(frame, m_inputTensor.data(), scale, padX, padY);

    const std::array<int64_t, 4> inShape{1, 3, m_inputH, m_inputW};
    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input = Ort::Value::CreateTensor<float>(mem, m_inputTensor.data(), m_inputTensor.size(),
                                                       inShape.data(), inShape.size());
    const char *inNames[] = {m_inputName.c_str()};
    const char *outNames[] = {m_outputName.c_str()};

    const double tPre = ph.nsecsElapsed() / 1e6;
    QElapsedTimer timer;
    timer.start();
    auto outputs = m_session->Run(Ort::RunOptions{nullptr}, inNames, &input, 1, outNames, 1);
    if (inferenceMs)
        *inferenceMs = timer.nsecsElapsed() / 1e6;

    const double tRun = ph.nsecsElapsed() / 1e6;
    // YOLOv8 output: [1, 4 + nc, N]
    auto info = outputs[0].GetTensorTypeAndShapeInfo();
    const auto shape = info.GetShape();
    if (shape.size() != 3)
        return result;
    const int channels = static_cast<int>(shape[1]);
    const int anchors = static_cast<int>(shape[2]);
    const int numClasses = channels - 4;
    const float *out = outputs[0].GetTensorData<float>();

    QVector<Detection> candidates;
    for (int a = 0; a < anchors; ++a) {
        int best = -1;
        float bestScore = 0.f;
        for (int c = 0; c < numClasses; ++c) {
            const float s = out[(4 + c) * anchors + a];
            if (s > bestScore) {
                bestScore = s;
                best = c;
            }
        }
        if (best < 0)
            continue;
        const float thr = best < 2 ? m_cfg.classThresholds[best] : 0.25f;
        if (bestScore < thr)
            continue;

        const float cx = out[0 * anchors + a];
        const float cy = out[1 * anchors + a];
        const float w = out[2 * anchors + a];
        const float h = out[3 * anchors + a];
        const float x1 = (cx - w / 2 - padX) / scale;
        const float y1 = (cy - h / 2 - padY) / scale;
        Detection d;
        d.classId = best;
        d.score = bestScore;
        d.box = QRectF(x1, y1, w / scale, h / scale).intersected(QRectF(0, 0, frame.width(), frame.height()));
        candidates.push_back(d);
    }

    // Class-wise non-maximum suppression
    std::sort(candidates.begin(), candidates.end(),
              [](const Detection &l, const Detection &r) { return l.score > r.score; });
    std::vector<bool> removed(candidates.size(), false);
    for (int i = 0; i < candidates.size(); ++i) {
        if (removed[i])
            continue;
        result.push_back(candidates[i]);
        for (int j = i + 1; j < candidates.size(); ++j) {
            if (!removed[j] && candidates[j].classId == candidates[i].classId &&
                iou(candidates[i].box, candidates[j].box) > m_cfg.nmsIou)
                removed[j] = true;
        }
    }
    if (profile)
        fprintf(stderr, "pre=%.2f run=%.2f post=%.2f\n", tPre, tRun - tPre, ph.nsecsElapsed() / 1e6 - tRun);
    return result;
}
